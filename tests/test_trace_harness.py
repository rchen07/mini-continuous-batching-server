import json
import pathlib

from engine import MockLLMEngine
from scheduler import ContinuousBatchingScheduler
from engines.trace_harness import TraceEntry, TraceReplayer

# Smoke test that builds a 3-entry trace and runs it through 
# ContinuousBatchingScheduler on a zero-latency mock engine, then asserts
# that the output metrics file is valid JSON and contains the expected fields
async def test_harness_writes_valid_json(tmp_path):
    trace = [TraceEntry(arrival_time=0.0, prompt_len=10, max_new_tokens=3) for _ in range(3)]
    out = str(tmp_path / "metrics.json")
    await TraceReplayer(
        trace, ContinuousBatchingScheduler, MockLLMEngine(prefill_cost=0, decode_cost=0), out
    ).run()
    data = json.loads(pathlib.Path(out).read_text())
    assert data["total_requests"] == 3
    assert data["itl_mean_ms"] >= 0
    assert data["goodput_rps"] >= 0
