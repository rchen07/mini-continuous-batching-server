"""
Metrics collector that tracks per-request latency, time to first token (TTFT), throughput, and GPU utilization
across a benchmark run.
Call record_completion() as each request finishes, record_decode_step() each decode step, and call summary() at the end.
"""

import time
import statistics
from dataclasses import dataclass, field
from typing import Optional
from engine import Request

__all__ = ["MetricsCollector", "BenchmarkResult"]


# Snapshot of a completed run where every field is computed once when the run finishes and never changes after
@dataclass
class BenchmarkResult:
    scheduler_name: str
    total_requests: int

    # Latency from arrival time to last token time in ms
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_mean_ms: float

    # Time to first token (arrival -> end of prefill) in ms
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_mean_ms: float

    throughput_rps: float # requests per second

    gpu_utilization_pct: float # % of decode steps where batch was full

    # Wall clock duration of the run
    total_wall_time_s: float

    def print_summary(self):
        print(f"\n{'='*55}")
        print(f"  {self.scheduler_name}")
        print(f"{'='*55}")
        print(f"  Requests completed : {self.total_requests}")
        print(f"  Wall time          : {self.total_wall_time_s:.2f}s")
        print(f"  Throughput         : {self.throughput_rps:.2f} req/s")
        print(f"  GPU utilization    : {self.gpu_utilization_pct:.1f}%")
        print(f"  {'─'*49}")
        print(f"  Latency (ms)       :  mean={self.latency_mean_ms:.0f}  "
              f"p50={self.latency_p50_ms:.0f}  "
              f"p95={self.latency_p95_ms:.0f}  "
              f"p99={self.latency_p99_ms:.0f}")
        print(f"  TTFT (ms)          :  mean={self.ttft_mean_ms:.0f}  "
              f"p50={self.ttft_p50_ms:.0f}  "
              f"p95={self.ttft_p95_ms:.0f}")
        print(f"{'='*55}")


class MetricsCollector:
    """
    Accumulates metrics during a benchmark run.

    Usage:
    collector = MetricsCollector(scheduler_name="Continuous", max_batch_size=8)
    # as requests finish:
    collector.record_completion(request)
    # each decode step:
    collector.record_decode_step(current_batch_size)
    # at the end:
    result = collector.finalize()
    result.print_summary()
    """

    def __init__(self, scheduler_name: str, max_batch_size: int):
        self.scheduler_name = scheduler_name
        self.max_batch_size = max_batch_size
 
        self._start_time: float = time.monotonic()

        # per-request tracking
        self._latencies_ms: list[float] = [] # e2e latency
        self._ttfts_ms: list[float] = [] # TTFT

        # per-prioirty-class tracking, tracks HIGH and LOW separately
        self._high_latencies_ms: list[float] = []
        self._low_latencies_ms: list[float] = []

        # GPU utilization tracking
        self._total_decode_steps: int = 0
        self._full_batch_steps: int = 0  # steps where batch == max_batch_size

    def record_completion(self, request: Request) -> None:
        """Call when a request finishes"""
        if request.latency is not None:
            lat_ms = request.latency * 1000
            self._latencies_ms.append(lat_ms)
            # track by priority class
            if request.priority == "HIGH":
                self._high_latencies_ms.append(lat_ms)
            else:
                self._low_latencies_ms.append(lat_ms)
        if request.time_to_first_token is not None:
            self._ttfts_ms.append(request.time_to_first_token * 1000)
    
    def record_decode_step(self, batch_size: int) -> None:
        """
        Call per decode step with the number of active requests, used to compute GPU utilization proxy
        """
        self._total_decode_steps += 1
        if batch_size >= self.max_batch_size:
            self._full_batch_steps += 1
    
    def priority_summary(self) -> dict:
        # Returns per-priority-class latency stats to measure the diff classes separately
        def stats(latencies):
            if not latencies:
                return {"count": 0, "mean": 0, "p50": 0, "p95": 0, "p99": 0}
            s = sorted(latencies)
            return {
                "count": len(s),
                "mean": statistics.mean(s),
                "p50": _percentile(s, 50),
                "p95": _percentile(s, 95),
                "p99": _percentile(s, 99),
            }
        return {
            "HIGH": stats(self._high_latencies_ms),
            "LOW": stats(self._low_latencies_ms),
        }

    def finalize(self) -> BenchmarkResult:
        """Compute all statistics and return an immutable BenchmarkResult"""
        wall_time = time.monotonic() - self._start_time
        n = len(self._latencies_ms)

        if n == 0:
            raise RuntimeError("No completed requests to finalize.")

        sorted_lat = sorted(self._latencies_ms)
        sorted_ttft = sorted(self._ttfts_ms) if self._ttfts_ms else [0.0]

        gpu_util = (100.0 * self._full_batch_steps / self._total_decode_steps if self._total_decode_steps > 0 else 0.0)

        return BenchmarkResult(
            scheduler_name=self.scheduler_name,
            total_requests=n,
            latency_p50_ms=_percentile(sorted_lat, 50),
            latency_p95_ms=_percentile(sorted_lat, 95),
            latency_p99_ms=_percentile(sorted_lat, 99),
            latency_mean_ms=statistics.mean(self._latencies_ms),
            ttft_p50_ms=_percentile(sorted_ttft, 50),
            ttft_p95_ms=_percentile(sorted_ttft, 95),
            ttft_mean_ms=statistics.mean(sorted_ttft),
            throughput_rps=n / wall_time if wall_time > 0 else 0.0,
            gpu_utilization_pct=gpu_util,
            total_wall_time_s=wall_time,
        )

def print_comparison(results: list[BenchmarkResult]) -> None:
    # Prints a side-by-side comparison table of multiple benchmark results
    col = 22
    num = 10

    header = f"{'Scheduler':<{col}}" + "".join(
        f"{r.scheduler_name:>{num}}" for r in results
    )
    divider = "─" * len(header)

    rows = [
        ("Requests", [f"{r.total_requests}" for r in results]),
        ("Throughput r/s",[f"{r.throughput_rps:.2f}" for r in results]),
        ("GPU util %", [f"{r.gpu_utilization_pct:.1f}" for r in results]),
        ("Latency mean (ms)", [f"{r.latency_mean_ms:.0f}" for r in results]),
        ("Latency p50 (ms)", [f"{r.latency_p50_ms:.0f}" for r in results]),
        ("Latency p95 (ms)", [f"{r.latency_p95_ms:.0f}" for r in results]),
        ("Latency p99 (ms)", [f"{r.latency_p99_ms:.0f}" for r in results]),
        ("TTFT mean (ms)", [f"{r.ttft_mean_ms:.0f}" for r in results]),
        ("TTFT p50 (ms)", [f"{r.ttft_p50_ms:.0f}" for r in results]),
        ("TTFT p95 (ms)", [f"{r.ttft_p95_ms:.0f}" for r in results]),
    ]

    print(f"\n{'='*len(header)}")
    print("  Benchmark Comparison")
    print(f"{'='*len(header)}")
    print(header)
    print(divider)
    for label, values in rows:
        print(f"{label:<{col}}" + "".join(f"{v:>{num}}" for v in values))
    print(f"{'='*len(header)}\n")

def _percentile(sorted_data: list[float], p: int) -> float:
    """
    Takes a sorted list and a percentile value to return the value at that rank
    """
    if not sorted_data:
        return 0.0
    n = len(sorted_data)
    # nearest rank: ceil(p/100 * n), 1-indexed
    idx = max(0, min(n - 1, int(p / 100 * n)))
    return sorted_data[idx]