"""
Benchmark runner that wires together the client, engine, schedulers, and metrics collector.
Runs each scheduler against the same request distribution and prints a side-by-side comparison.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import asyncio
import time
from engine import MockLLMEngine, RequestGenerator
from metrics import MetricsCollector, BenchmarkResult, print_comparison
from scheduler import NoBatchingScheduler, StaticBatchingScheduler, ContinuousBatchingScheduler
from client import LoadGeneratorClient

# Single benchmark run
async def run_benchmark(
    scheduler_name: str, # just a label e.g. No Batching
    scheduler_cls,       # the actual class
    scheduler_kwargs: dict,
    rate_per_sec: float,
    total_requests: int,
    max_batch_size: int,
    seed: int,
) -> BenchmarkResult:
    """
    Run 1 complete benchmark by spinning up a client and scheduler concurrently, waiting for all requests to complete,
    and returning the metrics.
    """
    print(f"Running {scheduler_name}...", end="", flush=True)
    start = time.monotonic()

    # Setup
    # Fresh engine, queue, and collector for each run to prevent state leaking
    engine = MockLLMEngine()
    queue = asyncio.Queue()
    collector = MetricsCollector(
        scheduler_name=scheduler_name,
        max_batch_size=max_batch_size,
    )
 
    # Client generates requests with Poisson arrivals
    client = LoadGeneratorClient(queue=queue, rate_per_sec=rate_per_sec, total_requests=total_requests, seed=seed)

    # Scheduler consumes from the same shared queue
    # accept kwargs to be able to handle all 3 differentn schedulers
    scheduler = scheduler_cls(engine=engine, queue=queue, collector=collector, total_requests=total_requests, **scheduler_kwargs)

    # Run the client and scheduler concurrently
    # client fills the queue over time, scheduler drains it simultaneously
    await asyncio.gather(client.run(), scheduler.run())

    elapsed = time.monotonic() - start
    print(f" done in {elapsed:.1f}s")
 
    return collector.finalize()
 
async def main():
    # Tunable parameters
    total_requests = 80         # number of requests per scheduler
    rate_per_sec = 4.0          # avg client arrival rate (reqs/sec)
    batch_size = 8
    seed = 42

    print("\n" + "="*55)
    print("  LLM Serving Benchmark:")
    print("="*55)
    print(f"  Requests      : {total_requests}")
    print(f"  Arrival rate  : {rate_per_sec} req/s")
    print(f"  Batch size    : {batch_size}")
    print(f"  Seed          : {seed}")
    print("="*55 + "\n")
 
    results = []

    # Each scheduler gets its own run_benchmark run

    # No batching
    r1 = await run_benchmark(
        scheduler_name="No Batching",
        scheduler_cls=NoBatchingScheduler,
        scheduler_kwargs={},
        rate_per_sec=rate_per_sec,
        total_requests=total_requests,
        max_batch_size=1,
        seed=seed,
    )
    results.append(r1)

    # Static batching
    r2 = await run_benchmark(
        scheduler_name=f"Static (bs={batch_size})",
        scheduler_cls=StaticBatchingScheduler,
        scheduler_kwargs={"batch_size": batch_size},
        rate_per_sec=rate_per_sec,
        total_requests=total_requests,
        max_batch_size=batch_size,
        seed=seed,
    )
    results.append(r2)

    # Continuous batching
    r3 = await run_benchmark(
        scheduler_name=f"Continuous (bs={batch_size})",
        scheduler_cls=ContinuousBatchingScheduler,
        scheduler_kwargs={"max_batch_size": batch_size},
        rate_per_sec=rate_per_sec,
        total_requests=total_requests,
        max_batch_size=batch_size,
        seed=seed,
    )
    results.append(r3)

    print_comparison(results)

    # Print the qualitative interpretation
    no_batch_p99 = r1.latency_p99_ms
    static_p99 = r2.latency_p99_ms
    continuous_p99 = r3.latency_p99_ms

    print("  Interpretation:")
    print("  " + "-"*51)
    print(f"  Continuous vs No Batching  — throughput: "
          f"{r3.throughput_rps/r1.throughput_rps:.1f}x,  "
          f"p99 latency: {no_batch_p99/continuous_p99:.1f}x better")
    print(f"  Continuous vs Static       — throughput: "
          f"{r3.throughput_rps/r2.throughput_rps:.1f}x,  "
          f"p99 latency: {static_p99/continuous_p99:.1f}x better")
    print()

if __name__ == "__main__":
    asyncio.run(main())