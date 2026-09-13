"""
Runs two experiments against all 3 schedulers and prints results.
Experiment 1: vary the arrival rate (batch_size=8 is fixed)
Experiment 2: vary the batch size (rate=4.0 req/s is fixed)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import asyncio
from benchmark import run_benchmark
from scheduler import (
    NoBatchingScheduler,
    StaticBatchingScheduler,
    ContinuousBatchingScheduler,
)

def print_experiment_header(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")

def print_metric_table(param_label: str, param_vals: list, rows: dict[str, list], metric_label: str, fmt: str):
    col = 14
    print(f"\n  {metric_label}")
    print(f"  {'─'*(20 + col * len(param_vals))}")
    print(f"  {param_label:<20}" + "".join(f"{v:>{col}}" for v in param_vals))
    print(f"  {'─'*(20 + col * len(param_vals))}")
    for label, values in rows.items():
        formatted = [fmt.format(v) for v in values]
        print(f"  {label:<20}" + "".join(f"{v:>{col}}" for v in formatted))
 
 
def print_interpretation(points: list[str]):
    print(f"\n  Interpretation:")
    print(f"  {'─'*61}")
    for point in points:
        print(f"  * {point}")


# Experiment 1: vary the arrival rate
async def experiment_vary_rate(
    rates: list[float],
    batch_size: int = 8,
    total_requests: int = 40,
    seed: int = 42,
):
    print_experiment_header(
        f"Experiment 1: Vary Arrival Rate  (batch_size={batch_size} fixed)"
    )
 
    schedulers = {
        "No Batching": (NoBatchingScheduler, {}, 1),
        "Static": (StaticBatchingScheduler, {"batch_size": batch_size}, batch_size),
        "Continuous": (ContinuousBatchingScheduler, {"max_batch_size": batch_size}, batch_size),
    }
 
    # results[scheduler_name] = list of BenchmarkResult, one per rate
    results = {name: [] for name in schedulers}
 
    for rate in rates:
        print(f"\n  --- Arrival rate: {rate} req/s ---")
        for name, (cls, kwargs, max_bs) in schedulers.items():
            r = await run_benchmark(name, cls, kwargs, rate, total_requests, max_bs, seed)
            results[name].append(r)
 
    # Print tables
    print(f"\n{'─'*65}")
 
    print_metric_table(
        "Rate (req/s)", rates, 
        {name: [r.throughput_rps for r in results[name]] for name in schedulers},
        "Throughput (req/s)", "{:.2f}",
    )
    print_metric_table(
        "Rate (req/s)", rates,
        {name: [r.latency_p99_ms for r in results[name]] for name in schedulers},
        "P99 Latency (ms)", "{:.0f}",
    )
    print_metric_table(
        "Rate (req/s)", rates,
        {name: [r.ttft_mean_ms for r in results[name]] for name in schedulers},
        "TTFT Mean (ms)", "{:.0f}",
    )
    print_metric_table(
        "Rate (req/s)", rates,
        {name: [r.gpu_utilization_pct for r in results[name]] for name in schedulers},
        "GPU Util %", "{:.1f}",
    )
 
    # Compute key ratios for interpretation
    cb_p99_low = results["Continuous"][0].latency_p99_ms
    cb_p99_high = results["Continuous"][-1].latency_p99_ms
    st_p99_low = results["Static"][0].latency_p99_ms
    st_p99_high = results["Static"][-1].latency_p99_ms
 
    print_interpretation([
        f"No batching throughput is flat across all rates — bottlenecked by "
        f"sequential processing, not arrival rate.",
 
        f"Continuous batching P99 grew {cb_p99_high - cb_p99_low:.0f}ms from "
        f"{rates[0]} to {rates[-1]} req/s  "
        f"({cb_p99_low:.0f}ms → {cb_p99_high:.0f}ms). "
        f"Tail latency is nearly load-insensitive.",
 
        f"Static batching P99 grew {st_p99_high - st_p99_low:.0f}ms over the same range "
        f"({st_p99_low:.0f}ms → {st_p99_high:.0f}ms). "
        f"Convoy effect compounds under load.",
 
        f"TTFT is the starkest gap: continuous batching keeps requests "
        f"flowing into prefill immediately regardless of load.",
    ])


async def experiment_vary_batch_size(batch_sizes: list[int], rate: float = 4.0, total_requests: int = 40, seed: int = 42):
    print_experiment_header(
        f"Experiment 2: Vary Batch Size  (rate={rate} req/s fixed)"
    )
 
    # results[scheduler_name] = list of BenchmarkResult, one per batch size
    results_st = []
    results_cb = []
    results_no = []
 
    for bs in batch_sizes:
        print(f"\n  --- Batch size: {bs} ---")
        r_no = await run_benchmark("No Batching", NoBatchingScheduler, {}, rate, total_requests, 1, seed)
        r_st = await run_benchmark("Static", StaticBatchingScheduler, {"batch_size": bs}, rate, total_requests, bs, seed)
        r_cb = await run_benchmark("Continuous", ContinuousBatchingScheduler, {"max_batch_size": bs}, rate, total_requests, bs, seed)
        results_no.append(r_no)
        results_st.append(r_st)
        results_cb.append(r_cb)
 
    rows = {
        "No Batching": results_no,
        "Static": results_st,
        "Continuous": results_cb,
    }
 
    print(f"\n{'─'*65}")
 
    print_metric_table(
        "Batch Size", batch_sizes,
        {name: [r.throughput_rps for r in rows[name]] for name in rows},
        "Throughput (req/s)", "{:.2f}",
    )
    print_metric_table(
        "Batch Size", batch_sizes,
        {name: [r.latency_p99_ms for r in rows[name]] for name in rows},
        "P99 Latency (ms)", "{:.0f}",
    )
    print_metric_table(
        "Batch Size", batch_sizes,
        {name: [r.ttft_mean_ms for r in rows[name]] for name in rows},
        "TTFT Mean (ms)", "{:.0f}",
    )
    print_metric_table(
        "Batch Size", batch_sizes,
        {name: [r.gpu_utilization_pct for r in rows[name]] for name in rows},
        "GPU Util %", "{:.1f}",
    )
 
    # Compute key ratios for interpretation
    st_tput_small = results_st[0].throughput_rps
    st_tput_large = results_st[-1].throughput_rps
    cb_p99_small = results_cb[0].latency_p99_ms
    cb_p99_large = results_cb[-1].latency_p99_ms
    cb_ttft_small = results_cb[0].ttft_mean_ms
    cb_ttft_large = results_cb[-1].ttft_mean_ms
 
    print_interpretation([
        f"Static batching throughput scales consistently with batch size "
        f"({st_tput_small:.2f} → {st_tput_large:.2f} req/s), but GPU util "
        f"drops as larger batches increase convoy effect exposure.",
 
        f"Continuous batching hits diminishing returns — P99 flattens "
        f"({cb_p99_small:.0f}ms → {cb_p99_large:.0f}ms) once the batch is "
        f"large enough to absorb the arrival rate.",
 
        f"TTFT improves dramatically with larger batch sizes for continuous "
        f"batching ({cb_ttft_small:.0f}ms → {cb_ttft_large:.0f}ms) — more "
        f"slots means new requests get prefilled almost immediately.",
 
        f"No batching is completely insensitive to batch size — it ignores "
        f"the parameter entirely and always processes one request at a time.",
    ])


async def main():
    print("\n" + "="*65)
    print("  Mini Serving Benchmark — Experiments")
    print("="*65)
    print("  Comparing: No Batching & Static Batching & Continuous Batching")
    print("  Seed: 42 (same workload across all runs)")
 
    await experiment_vary_rate(
        rates=[1.0, 4.0, 8.0],
        batch_size=8,
        total_requests=40,
    )
 
    await experiment_vary_batch_size(
        batch_sizes=[2, 4, 8, 16],
        rate=4.0,
        total_requests=40,
    )
 
    print(f"\n{'='*65}")
    print("  DONE")
    print(f"{'='*65}\n")
 
 
if __name__ == "__main__":
    asyncio.run(main())