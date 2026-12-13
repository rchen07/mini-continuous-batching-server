import json
import pathlib

from engine import MockLLMEngine
from scheduler import ContinuousBatchingScheduler
from engines.trace_harness import TraceEntry, TraceReplayer, _percentile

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


def test_percentile_p95_of_20_samples():
    # 20 sorted values 1..20; p95 nearest-rank = index 18 (value 19), not index 19 (value 20)
    data = list(range(1, 21))  # [1, 2, ..., 20]
    assert _percentile(data, 95) == 19
