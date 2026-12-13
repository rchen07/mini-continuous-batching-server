import asyncio
import json
import statistics
import time
from dataclasses import dataclass, asdict
from typing import Optional

from engine import Request
from engines.base import Engine
from engines.request import RealRequest
from metrics import MetricsCollector

# Data object describing 1 request in a trace file
@dataclass
class TraceEntry:
    arrival_time: float
    max_new_tokens: int
    prompt_len: Optional[int] = None
    prompt_text: Optional[str] = None
    session_id: Optional[str] = None

# Wraps any engine and silently records how long each decode_step call takes, 
# so that we can report the mean and p95 inter-token latency (ITL) for a trace run
class EngineTimingWrapper:
    def __init__(self, engine: Engine):
        self._engine = engine
        self.decode_step_durations_ms: list[float] = []

    async def prefill(self, request: Request) -> None:
        await self._engine.prefill(request)

    async def decode_step(self, requests: list[Request]) -> list[Request]:
        t0 = time.monotonic()
        result = await self._engine.decode_step(requests)
        self.decode_step_durations_ms.append((time.monotonic() - t0) * 1000)
        return result

# Give it a trace, a scheduler class, an engine, and an output file path
class TraceReplayer:
    def __init__(
        self,
        trace: list[TraceEntry],
        scheduler_cls: type,
        engine: Engine,
        output_path: str,
        slo_ms: float = 10_000.0,
        max_batch_size: int = 8,
        tokenizer=None,
        **scheduler_kwargs,
    ):
        self.trace = trace
        self.scheduler_cls = scheduler_cls
        self.engine = engine
        self.output_path = output_path
        self.slo_ms = slo_ms
        self.max_batch_size = max_batch_size
        self.tokenizer = tokenizer
        self.scheduler_kwargs = scheduler_kwargs

    # Calling run wraps the engine in a timing wrapper, spins up two concurrent coroutines
    # (one to feed the scheduler with requests from the trace, one to run the scheduler itself),
    # and then collects the metrics and writes them to the output file
    async def run(self) -> dict:
        wrapped = EngineTimingWrapper(self.engine)
        queue: asyncio.Queue = asyncio.Queue()
        collector = MetricsCollector(
            scheduler_name=self.scheduler_cls.__name__,
            max_batch_size=self.max_batch_size,
        )
        scheduler = self.scheduler_cls(
            engine=wrapped,
            queue=queue,
            collector=collector,
            total_requests=len(self.trace),
            **self.scheduler_kwargs,
        )

        sorted_trace = sorted(self.trace, key=lambda e: e.arrival_time)

        async def feeder() -> None:
            prev_arrival = 0.0
            for i, entry in enumerate(sorted_trace):
                gap = entry.arrival_time - prev_arrival
                if gap > 0:
                    await asyncio.sleep(gap)
                prev_arrival = entry.arrival_time

                if self.tokenizer is not None and entry.prompt_text is not None:
                    ids = self.tokenizer.encode(entry.prompt_text)
                    req = RealRequest(
                        request_id=i + 1,
                        prompt_ids=ids,
                        prompt_len=len(ids),
                        output_len=entry.max_new_tokens,
                        arrival_time=time.monotonic(),
                    )
                else:
                    req = Request(
                        request_id=i + 1,
                        prompt_len=entry.prompt_len or 1,
                        output_len=entry.max_new_tokens,
                        arrival_time=time.monotonic(),
                    )
                queue.put_nowait(req)

        await asyncio.gather(feeder(), scheduler.run())

        result = collector.finalize()
        durations = wrapped.decode_step_durations_ms
        itl_mean_ms = statistics.mean(durations) if durations else 0.0
        itl_p95_ms = _percentile(sorted(durations), 95) if durations else 0.0
        completed_in_slo = sum(1 for lat in collector._latencies_ms if lat <= self.slo_ms)
        goodput_rps = (
            completed_in_slo / result.total_wall_time_s
            if result.total_wall_time_s > 0
            else 0.0
        )

        metrics = {
            **asdict(result),
            "itl_mean_ms": itl_mean_ms,
            "itl_p95_ms": itl_p95_ms,
            "goodput_rps": goodput_rps,
            "slo_ms": self.slo_ms,
        }

        with open(self.output_path, "w") as f:
            json.dump(metrics, f, indent=2)

        return metrics

# Loads a trace file (JSONL) and returns a list of TraceEntry objects
def load_trace(path: str) -> list[TraceEntry]:
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(TraceEntry(**json.loads(line)))
    return entries


def _percentile(sorted_data: list[float], p: int) -> float:
    if not sorted_data:
        return 0.0
    n = len(sorted_data)
    idx = max(0, min(n - 1, -(-p * n // 100) - 1))
    return sorted_data[idx]
