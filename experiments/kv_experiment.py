"""
Sweeps the KV cache pool size from large (plenty of headroom) to small (constant eviction pressure)
and measures how P99 latency degrades.

The goal is to find the utilization cliff point which is when the eviction behavior begins to hurt latency.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import asyncio
import time
import math
from dataclasses import dataclass
 
from engine import MockLLMEngine, Request
from metrics import MetricsCollector
from block_manager import BlockManager, BLOCK_SIZE
from scheduler import MemoryAwareContinuousBatchingScheduler

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("matplotlib not found — install with: pip install matplotlib")
    print("Tabular results will still be printed.\n")


# Define workload
def make_requests(n: int, prompt_len: int, output_len: int, seed: int = 42) -> list[Request]:
    """
    Generate N requests with fixed prompt and output lengths.
    Fixed lengths means blocks_per_request = ceil((prompt_len + output_len) / BLOCK_SIZE)
    """
    import random
    rng = random.Random(seed)
    requests = []
    for i in range(n):
        requests.append(Request(request_id=i + 1, prompt_len=prompt_len, output_len=output_len, arrival_time=time.monotonic()))
    return requests


def peak_blocks_needed(max_batch_size: int, prompt_len: int, output_len: int) -> int:
    """
    Calculate the absolute max blocks that could be consumed simultaneously aka when every slot in the batch is occupied by a request at max length.
    Use this as the 100% utilization baseline.
    """
    blocks_per_request = math.ceil((prompt_len + output_len) / BLOCK_SIZE)
    return max_batch_size * blocks_per_request


# Single sweep point
@dataclass
class SweepResult:
    target_utilization: float    # what we aimed for (pool_size / peak_blocks)
    actual_utilization: float    # peak utilization observed during run
    total_blocks: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_rps: float
    eviction_count: int
    total_requests: int
 
    def __str__(self):
        return (
            f"util={self.target_utilization*100:.0f}% | "
            f"blocks={self.total_blocks:4d} | "
            f"p50={self.p50_ms:6.0f}ms | "
            f"p95={self.p95_ms:6.0f}ms | "
            f"p99={self.p99_ms:6.0f}ms | "
            f"evictions={self.eviction_count:4d} | "
            f"tput={self.throughput_rps:.2f} req/s"
        )


async def run_sweep_point(
    target_utilization: float,
    peak_blocks: int,
    n_requests: int,
    prompt_len: int,
    output_len: int,
    max_batch_size: int,
    seed: int,
) -> SweepResult:
    """
    Run 1 benchmark at a specific KV cache utilization level. 
    At target_utilization=0.5 -> pool is 2x what's needed -> no pressure
    At target_utilization=0.9 -> pool is only 1.1x what's needed -> high pressure
    At target_utilization=1.0 -> pool exactly matches peak demand -> constant eviction
    """
    total_blocks = max(1, int(peak_blocks / target_utilization))
 
    engine = MockLLMEngine()
    queue = asyncio.Queue()
    bm = BlockManager(total_blocks=total_blocks)
    collector = MetricsCollector(
        scheduler_name=f"util={target_utilization:.0%}",
        max_batch_size=max_batch_size,
    )
 
    # Load requests into queue
    requests = make_requests(n_requests, prompt_len, output_len, seed)
    for req in requests:
        await queue.put(req)
 
    scheduler = MemoryAwareContinuousBatchingScheduler(
        engine=engine,
        queue=queue,
        collector=collector,
        total_requests=n_requests,
        max_batch_size=max_batch_size,
        block_manager=bm,
    )
 
    await scheduler.run()
    result = collector.finalize()
 
    # Compute actual peak utilization observed
    actual_util = bm.stats().used_blocks / total_blocks if total_blocks > 0 else 0.0
 
    return SweepResult(
        target_utilization=target_utilization,
        actual_utilization=actual_util,
        total_blocks=total_blocks,
        p50_ms=result.latency_p50_ms,
        p95_ms=result.latency_p95_ms,
        p99_ms=result.latency_p99_ms,
        throughput_rps=result.throughput_rps,
        eviction_count=scheduler.total_evictions,
        total_requests=n_requests,
    )


# Full sweep
async def run_utilization_sweep(
    utilization_levels: list[float],
    n_requests: int = 30,
    prompt_len: int = 32,
    output_len: int = 48,
    max_batch_size: int = 8,
    seed: int = 42,
) -> list[SweepResult]:
    """
    Sweep across utilization levels and collect P99 at each point
 
    Workload parameters:
    - prompt_len=32, output_len=48 -> 80 tokens/request
    - blocks_per_request = ceil(80/16) = 5 blocks
    - peak_blocks = 8 requests * 5 blocks = 40 blocks at full batch
 
    Utilization sweep controls total_blocks:
      50% util -> 80 blocks
      70% util -> 57 blocks
      80% util -> 50 blocks
      87% util -> 46 blocks
      90% util -> 44 blocks
      95% util -> 42 blocks (near-constant eviction)
    """
    peak_blocks = peak_blocks_needed(max_batch_size, prompt_len, output_len)
 
    print(f"\n{'='*65}")
    print(f"KV Cache Utilization Cliff")
    print(f"{'='*65}")
    print(f"Workload: {n_requests} requests, "
          f"prompt={prompt_len}, output={output_len} tokens")
    print(f"Block size: {BLOCK_SIZE} tokens/block")
    print(f"Blocks/req: {math.ceil((prompt_len+output_len)/BLOCK_SIZE)}")
    print(f"Batch size: {max_batch_size}")
    print(f"Peak blocks: {peak_blocks} (100% utilization baseline)")
    print(f"{'='*65}\n")
 
    results = []
 
    for util in utilization_levels:
        total_blocks = max(1, int(peak_blocks / util))
        print(f"Running util={util*100:.0f}% "
              f"(total_blocks={total_blocks})...", end="", flush=True)
 
        result = await run_sweep_point(
            target_utilization=util,
            peak_blocks=peak_blocks,
            n_requests=n_requests,
            prompt_len=prompt_len,
            output_len=output_len,
            max_batch_size=max_batch_size,
            seed=seed,
        )
        results.append(result)
        print(f" p99={result.p99_ms:.0f}ms, evictions={result.eviction_count}")
 
    return results


# Results table
def print_results_table(results: list[SweepResult]):
    col = 10
    headers = ["Util %", "Blocks", "P50 (ms)", "P95 (ms)",
               "P99 (ms)", "Evictions", "Tput r/s"]
 
    print(f"\n{'='*75}")
    print(f"  UTILIZATION CLIFF RESULTS")
    print(f"{'='*75}")
    print("  " + "".join(f"{h:>{col}}" for h in headers))
    print("  " + "─" * (col * len(headers)))
 
    baseline_p99 = results[0].p99_ms if results else 1.0
 
    for r in results:
        # Mark where P99 first exceeds 2x baseline
        knee_marker = "<- Knee" if r.p99_ms > baseline_p99 * 2 and \
                      results.index(r) > 0 and \
                      results[results.index(r)-1].p99_ms <= baseline_p99 * 2 \
                      else ""
        row = [
            f"{r.target_utilization*100:.0f}%",
            str(r.total_blocks),
            f"{r.p50_ms:.0f}",
            f"{r.p95_ms:.0f}",
            f"{r.p99_ms:.0f}",
            str(r.eviction_count),
            f"{r.throughput_rps:.2f}",
        ]
        print("  " + "".join(f"{v:>{col}}" for v in row) + knee_marker)
 
    print(f"{'='*75}")
 
    # Find and report the knee explicitly
    baseline = results[0].p99_ms
    knee = next(
        (r for r in results[1:] if r.p99_ms > baseline * 2),
        None
    )
    if knee:
        prev = results[results.index(knee) - 1]
        print(f"\nUtilization cliff identified:")
        print(f" P99 was {prev.p99_ms:.0f}ms at {prev.target_utilization*100:.0f}% utilization")
        print(f" P99 jumped to {knee.p99_ms:.0f}ms at {knee.target_utilization*100:.0f}% utilization")
        print(f" Knee: ~{prev.target_utilization*100:.0f}–{knee.target_utilization*100:.0f}% fill ratio")
    else:
        print(f"\n  No clear knee observed. Try higher utilization levels")
 
 
# Plot
def plot_utilization_cliff(results: list[SweepResult]):
    if not HAS_MATPLOTLIB:
        print("matplotlib not available")
        return

    pools = [r.total_blocks for r in results]
    utils = [r.target_utilization * 100 for r in results]
    p50s = [r.p50_ms for r in results]
    p95s = [r.p95_ms for r in results]
    p99s = [r.p99_ms for r in results]
    evics = [r.eviction_count for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "KV Cache Utilization Cliff\n"
        "How P99 latency degrades as the block pool shrinks",
        fontsize=13
    )

    ax1.plot(pools, p50s, "o-", color="steelblue", linewidth=2, label="P50")
    ax1.plot(pools, p95s, "s-", color="darkorange", linewidth=2, label="P95")
    ax1.plot(pools, p99s, "^-", color="crimson", linewidth=2.5, label="P99")

    baseline = results[0].p99_ms
    knee = next((r for r in results[1:] if r.p99_ms > baseline * 2), None)
    if knee:
        ax1.axvline(
            x=knee.total_blocks,
            color="red", linestyle="--", alpha=0.7,
            label=f"Knee (pool={knee.total_blocks}, ~{knee.target_utilization*100:.0f}% util)"
        )

    ax1.set_xlabel("KV Cache Pool Size (blocks)  ←  more pressure")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("P50 / P95 / P99 Latency vs Pool Size")
    ax1.invert_xaxis()
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax1b = ax1.twiny()
    ax1b.set_xlim(ax1.get_xlim())
    ax1b.set_xticks(pools)
    ax1b.set_xticklabels([f"{u:.0f}%" for u in utils], fontsize=7, rotation=45)
    ax1b.set_xlabel("Approximate utilization %")

    ax2.bar(pools, evics, color="darkorange", alpha=0.8, width=4.0)
    ax2.set_xlabel("KV Cache Pool Size (blocks)  ←  more pressure")
    ax2.set_ylabel("Total Evictions")
    ax2.set_title("Eviction Count vs Pool Size")
    ax2.invert_xaxis()
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("kv_utilization_cliff.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nPlot saved to kv_utilization_cliff.png")
 
 
# Main 
async def main():
    # Workload: variable output lengths (lognormal, mean=80, max=192 tokens) 
    import random
 
    N_REQUESTS = 30
    PROMPT_LEN = 32
    MEAN_OUTPUT = 80
    MAX_BATCH = 8
    SEED = 42
 
    # Variable output lengths using a lognormal distribution to create realistic concurrent pressure
    def make_varied_requests(seed):
        rng = random.Random(seed)
        reqs = []
        for i in range(N_REQUESTS):
            output_len = max(16, min(192, int(
                rng.lognormvariate(math.log(MEAN_OUTPUT), 0.5)
            )))
            reqs.append(Request(
                request_id=i + 1,
                prompt_len=PROMPT_LEN,
                output_len=output_len,
                arrival_time=time.monotonic(),
            ))
        return reqs
 
    # Pool sizes to sweep — from generous to tight
    # Determined empirically to bracket the cliff
    pool_sizes = [120, 100, 85, 75, 65, 58, 52, 48, 44]
 
    print(f"\n{'='*65}")
    print(f"  Extension B: KV Cache Utilization Cliff")
    print(f"{'='*65}")
    print(f"  Requests: {N_REQUESTS} (variable output, mean={MEAN_OUTPUT} tokens)")
    print(f"  Prompt len: {PROMPT_LEN} tokens")
    print(f"  Block size: {BLOCK_SIZE} tokens/block")
    print(f"  Batch size: {MAX_BATCH}")
    print(f"  Prefill: 0.5ms/token (recompute penalty)")
    print(f"  Pool sweep: {pool_sizes}")
    print(f"{'='*65}\n")
 
    results = []
 
    for total_blocks in pool_sizes:
        print(f"  pool={total_blocks:3d} blocks...", end="", flush=True)
 
        engine = MockLLMEngine(prefill_cost=0.0005, decode_cost=0.005)
        queue = asyncio.Queue()
        bm = BlockManager(total_blocks=total_blocks)
        collector = MetricsCollector(
            scheduler_name=f"pool={total_blocks}",
            max_batch_size=MAX_BATCH,
        )
 
        for req in make_varied_requests(SEED):
            await queue.put(req)
 
        scheduler = MemoryAwareContinuousBatchingScheduler(
            engine=engine,
            queue=queue,
            collector=collector,
            total_requests=N_REQUESTS,
            max_batch_size=MAX_BATCH,
            block_manager=bm,
        )
        await scheduler.run()
        result = collector.finalize()
 
        # Estimate utilization as used/total at peak
        peak_blocks = MAX_BATCH * math.ceil((PROMPT_LEN + MEAN_OUTPUT) / BLOCK_SIZE)
        target_util = peak_blocks / total_blocks
        actual_util = target_util
 
        sr = SweepResult(
            target_utilization=target_util,
            actual_utilization=actual_util,
            total_blocks=total_blocks,
            p50_ms=result.latency_p50_ms,
            p95_ms=result.latency_p95_ms,
            p99_ms=result.latency_p99_ms,
            throughput_rps=result.throughput_rps,
            eviction_count=scheduler.total_evictions,
            total_requests=N_REQUESTS,
        )
        results.append(sr)
        print(f" p99={sr.p99_ms:.0f}ms, evictions={sr.eviction_count}")
 
    print_results_table(results)
    plot_utilization_cliff(results)
 
 
if __name__ == "__main__":
    asyncio.run(main())