"""
Measures the latency tradeoff between 2 preemption strategies under mixed high/low priority traffic

Kill-and-recompute (KAR): evicts low-priority requests, reset to 0, and full prefill on restart
Checkpoint-and-resume (CAR): evict low-priority requests, save progress, and skip prefill on restart

Experiments:
1. Baseline vs KAR vs CAR at fixed 20% high-priority fraction to find how much preemption helps high-priority class
2. Sweep high-priority fraction (10% -> 50%) to find at what fraction does CAR overhead exceed KAR savings
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import asyncio
import time
import math
from dataclasses import dataclass
 
from engine import MockLLMEngine, RequestGenerator, Request, HIGH, LOW
from metrics import MetricsCollector
from scheduler import (
    ContinuousBatchingScheduler,
    PriorityPreemptiveScheduler,
)
 
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Results
@dataclass
class PriorityResult:
    strategy: str
    high_priority_fraction: float
    total_requests: int
    preemptions: int
 
    # high priority class metrics
    high_count: int
    high_p50_ms: float
    high_p99_ms: float
 
    # low priority class metrics
    low_count: int
    low_p50_ms: float
    low_p99_ms: float
 
    overall_p99_ms: float
    throughput_rps: float
 
    def __str__(self):
        return (
            f"{self.strategy:<28} | "
            f"preemptions={self.preemptions:3d} | "
            f"HIGH p99={self.high_p99_ms:6.0f}ms | "
            f"LOW p99={self.low_p99_ms:6.0f}ms | "
            f"tput={self.throughput_rps:.2f} req/s"
        )


async def run_priority_benchmark(
    strategy: str, n_requests: int, high_priority_fraction: float, 
    max_batch_size: int, seed: int) -> PriorityResult:
    """
    Run 1 benchmark with a specific strategy and priority mix
    so either baseline, kill_and_recompute, or checkpoint_and_resume
    """

    engine = MockLLMEngine()
    queue = asyncio.Queue()
    collector = MetricsCollector(
        scheduler_name=strategy,
        max_batch_size=max_batch_size,
    )

    # Generate mixed priority requests
    gen = RequestGenerator(seed=seed, high_priority_fraction=high_priority_fraction)
    for req in gen.generate_batch(n_requests):
        await queue.put(req)
    
    # Select scheduler
    if strategy == "baseline":
        scheduler = ContinuousBatchingScheduler(
            engine=engine,
            queue=queue,
            collector=collector,
            total_requests=n_requests,
            max_batch_size=max_batch_size,
        )
        preemptions = 0
    else:
        scheduler = PriorityPreemptiveScheduler(
            engine=engine,
            queue=queue,
            collector=collector,
            total_requests=n_requests,
            max_batch_size=max_batch_size,
            strategy=strategy,
        )
    
    await scheduler.run()
 
    result = collector.finalize()
    summary = collector.priority_summary()
 
    if strategy != "baseline":
        preemptions = scheduler.total_preemptions
 
    return PriorityResult(
        strategy=strategy,
        high_priority_fraction=high_priority_fraction,
        total_requests=n_requests,
        preemptions=preemptions,
        high_count=summary["HIGH"]["count"],
        high_p50_ms=summary["HIGH"]["p50"],
        high_p99_ms=summary["HIGH"]["p99"],
        low_count=summary["LOW"]["count"],
        low_p50_ms=summary["LOW"]["p50"],
        low_p99_ms=summary["LOW"]["p99"],
        overall_p99_ms=result.latency_p99_ms,
        throughput_rps=result.throughput_rps,
    )


# Experiment 1: baseline vs KAR vs CAR at fixed priority fraction
async def experiment_strategy_comparison(
    n_requests: int = 40,
    high_priority_fraction: float = 0.20,
    max_batch_size: int = 8,
    seed: int = 42,
):
    print(f"\n{'='*65}")
    print(f"  Experiment 1: Strategy Comparison")
    print(f"  ({high_priority_fraction*100:.0f}% HIGH priority, {n_requests} requests)")
    print(f"{'='*65}\n")
 
    strategies = [
        "baseline",
        PriorityPreemptiveScheduler.KILL_AND_RECOMPUTE,
        PriorityPreemptiveScheduler.CHECKPOINT_AND_RESUME,
    ]
 
    results = []
    for strategy in strategies:
        print(f"  Running {strategy}...", end="", flush=True)
        r = await run_priority_benchmark(
            strategy=strategy,
            n_requests=n_requests,
            high_priority_fraction=high_priority_fraction,
            max_batch_size=max_batch_size,
            seed=seed,
        )
        results.append(r)
        print(f" done")
 
    # Print comparison table
    col = 12
    print(f"\n  {'Strategy':<28}" +
          f"{'Preemptions':>{col}}" +
          f"{'HIGH p99':>{col}}" +
          f"{'LOW p99':>{col}}" +
          f"{'Overall p99':>{col}}" +
          f"{'Tput r/s':>{col}}")
    print(f"  {'─'*76}")
 
    baseline_high_p99 = results[0].high_p99_ms
    baseline_low_p99  = results[0].low_p99_ms
 
    for r in results:
        high_delta = f"({(r.high_p99_ms/baseline_high_p99 - 1)*100:+.0f}%)" if r.strategy != "baseline" else ""
        low_delta  = f"({(r.low_p99_ms/baseline_low_p99 - 1)*100:+.0f}%)" if r.strategy != "baseline" else ""
        print(f"  {r.strategy:<28}"
              f"{r.preemptions:>{col}}"
              f"{r.high_p99_ms:>{col-6}.0f}ms{high_delta:>6}"
              f"{r.low_p99_ms:>{col-6}.0f}ms{low_delta:>6}"
              f"{r.overall_p99_ms:>{col}.0f}"
              f"{r.throughput_rps:>{col}.2f}")
 
    print(f"\n  Key finding:")
    kar = results[1]
    car = results[2]
    print(f"  HIGH p99 improvement — KAR: {(1 - kar.high_p99_ms/baseline_high_p99)*100:.0f}% better, "
          f"CAR: {(1 - car.high_p99_ms/baseline_high_p99)*100:.0f}% better")
    print(f"  LOW p99 cost — KAR: {(kar.low_p99_ms/baseline_low_p99 - 1)*100:.0f}% worse,  "
          f"CAR: {(car.low_p99_ms/baseline_low_p99 - 1)*100:.0f}% worse")
 
    return results


# Experiment 2: tradeoff curve and sweep priority fraction
async def experiment_tradeoff_curve(
    fractions: list[float],
    n_requests: int = 40,
    max_batch_size: int = 8,
    seed: int = 42,
):
    print(f"\n{'='*65}")
    print(f"  Experiment 2: Tradeoff Curve")
    print(f"  Sweeping HIGH priority fraction: {[f'{f*100:.0f}%' for f in fractions]}")
    print(f"{'='*65}\n")
 
    kar_results = []
    car_results = []
 
    for frac in fractions:
        print(f"  fraction={frac*100:.0f}%...", end="", flush=True)
 
        kar = await run_priority_benchmark(
            strategy=PriorityPreemptiveScheduler.KILL_AND_RECOMPUTE,
            n_requests=n_requests,
            high_priority_fraction=frac,
            max_batch_size=max_batch_size,
            seed=seed,
        )
        car = await run_priority_benchmark(
            strategy=PriorityPreemptiveScheduler.CHECKPOINT_AND_RESUME,
            n_requests=n_requests,
            high_priority_fraction=frac,
            max_batch_size=max_batch_size,
            seed=seed,
        )
        kar_results.append(kar)
        car_results.append(car)
        print(f" KAR overall_p99={kar.overall_p99_ms:.0f}ms, "
              f"CAR overall_p99={car.overall_p99_ms:.0f}ms")
 
    # Print tradeoff table
    col = 12
    print(f"\n  {'Fraction':<12}" +
          f"{'KAR HIGH p99':>{col}}" +
          f"{'CAR HIGH p99':>{col}}" +
          f"{'KAR LOW p99':>{col}}" +
          f"{'CAR LOW p99':>{col}}" +
          f"{'KAR tput':>{col}}" +
          f"{'CAR tput':>{col}}")
    print(f"  {'─'*84}")
 
    crossover_fraction = None
    for kar, car in zip(kar_results, car_results):
        # CAR wins when its overall p99 < KAR overall p99
        winner = "CAR <-" if car.overall_p99_ms < kar.overall_p99_ms else "KAR <-"
        if car.overall_p99_ms >= kar.overall_p99_ms and crossover_fraction is None:
            if kar != kar_results[0]:
                crossover_fraction = kar.high_priority_fraction
 
        print(f"  {kar.high_priority_fraction*100:.0f}%{'':<10}"
              f"{kar.high_p99_ms:>{col}.0f}"
              f"{car.high_p99_ms:>{col}.0f}"
              f"{kar.low_p99_ms:>{col}.0f}"
              f"{car.low_p99_ms:>{col}.0f}"
              f"{kar.throughput_rps:>{col}.2f}"
              f"{car.throughput_rps:>{col}.2f}"
              f"  {winner}")
 
    if crossover_fraction:
        print(f"\n  Crossover: KAR becomes preferable at ~{crossover_fraction*100:.0f}% "
              f"high-priority fraction")
    else:
        print(f"\n  No crossover observed — CAR consistently better in this range")
 
    return kar_results, car_results


# Plots
def plot_tradeoff(
    fractions: list[float],
    kar_results: list[PriorityResult],
    car_results: list[PriorityResult],
):
    if not HAS_MATPLOTLIB:
        print("Skipping plot — matplotlib not available")
        return
 
    frac_pct = [f * 100 for f in fractions]
 
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Extension A: KAR vs CAR Preemption Tradeoff\n"
        "How HIGH/LOW latency changes with priority fraction",
        fontsize=12
    )
 
    # Plot 1: HIGH class P99
    axes[0].plot(frac_pct, [r.high_p99_ms for r in kar_results],
                 "o-", color="crimson", linewidth=2, label="KAR")
    axes[0].plot(frac_pct, [r.high_p99_ms for r in car_results],
                 "s-", color="steelblue", linewidth=2, label="CAR")
    axes[0].set_title("HIGH Priority P99")
    axes[0].set_xlabel("HIGH Priority Fraction %")
    axes[0].set_ylabel("P99 Latency (ms)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
 
    # Plot 2: LOW class P99
    axes[1].plot(frac_pct, [r.low_p99_ms for r in kar_results],
                 "o-", color="crimson", linewidth=2, label="KAR")
    axes[1].plot(frac_pct, [r.low_p99_ms for r in car_results],
                 "s-", color="steelblue", linewidth=2, label="CAR")
    axes[1].set_title("LOW Priority P99")
    axes[1].set_xlabel("HIGH Priority Fraction %")
    axes[1].set_ylabel("P99 Latency (ms)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
 
    # Plot 3: Overall P99 -- where the crossover happens
    axes[2].plot(frac_pct, [r.overall_p99_ms for r in kar_results],
                 "o-", color="crimson", linewidth=2, label="KAR")
    axes[2].plot(frac_pct, [r.overall_p99_ms for r in car_results],
                 "s-", color="steelblue", linewidth=2, label="CAR")
    axes[2].set_title("Overall P99 — Crossover Point")
    axes[2].set_xlabel("HIGH Priority Fraction %")
    axes[2].set_ylabel("P99 Latency (ms)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
 
    plt.tight_layout()
    plt.savefig("priority_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nPlot saved to priority_tradeoff.png")


# Main
async def main():
    N_REQUESTS = 20
    MAX_BATCH = 8
    SEED = 42
 
    # Experiment 1: direct strategy comparison at 20% high priority
    await experiment_strategy_comparison(
        n_requests=N_REQUESTS,
        high_priority_fraction=0.20,
        max_batch_size=MAX_BATCH,
        seed=SEED,
    )
 
    # Experiment 2: tradeoff curve across priority fractions
    fractions = [0.10, 0.20, 0.30, 0.40, 0.50]
    kar_results, car_results = await experiment_tradeoff_curve(
        fractions=fractions,
        n_requests=N_REQUESTS,
        max_batch_size=MAX_BATCH,
        seed=SEED,
    )
 
    plot_tradeoff(fractions, kar_results, car_results)
 
 
if __name__ == "__main__":
    asyncio.run(main())
 