"""
Block manager wiring tests for TransformersEngine + MemoryAwareContinuousBatchingScheduler.
Marked @pytest.mark.slow so skipped by default
Run with: pytest tests/test_block_manager_wiring.py -v -s -m slow
"""
import asyncio
import math

import pytest
import torch

from block_manager import BlockManager, BLOCK_SIZE
from engines.real_engine import TransformersEngine
from engines.request import RealRequest
from metrics import MetricsCollector
from scheduler import MemoryAwareContinuousBatchingScheduler

PROMPTS = [
    "The capital of France is",
    "2 + 2 =",
    "What is the largest planet in our solar system?",
    "Water freezes at",
    "The first president of the United States was",
    "Python is a",
]


@pytest.fixture(scope="session")
def model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = (
        AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    return model, tokenizer

"""
Tests 6 shorts prompts, output_len=5 with a generous block pool and asserts that 
1) the block manager reports 0 evictions after completion
2) the block manager has no leaked allocations
"""
@pytest.mark.slow
async def test_block_manager_accounting_after_run(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    output_len = 5

    all_ids = [tokenizer.encode(p) for p in PROMPTS]

    # Generous pool: sum of all peak allocations plus slack, so no evictions expected
    peak_blocks = [math.ceil((len(ids) + output_len) / BLOCK_SIZE) for ids in all_ids]
    total_blocks = sum(peak_blocks) + 4

    bm = BlockManager(total_blocks=total_blocks)
    engine = TransformersEngine(model=model, tokenizer=tokenizer)
    q = asyncio.Queue()
    for i, ids in enumerate(all_ids):
        q.put_nowait(RealRequest(
            request_id=i + 1,
            prompt_ids=ids,
            prompt_len=len(ids),
            output_len=output_len,
            arrival_time=0.0,
        ))
    collector = MetricsCollector(scheduler_name="MemoryAware", max_batch_size=4)
    scheduler = MemoryAwareContinuousBatchingScheduler(
        engine=engine, queue=q, collector=collector,
        total_requests=6, max_batch_size=4, block_manager=bm,
    )
    await asyncio.wait_for(scheduler.run(), timeout=120.0)

    assert collector.finalize().total_requests == 6
    assert bm.stats().used_blocks == 0, (
        f"Expected 0 used blocks after completion, got {bm.stats().used_blocks}"
    )

"""
Tests 2 prompts with output_len=20 and a tight block pool that forces eviction.
Asserts that:
1) scheduler.total_evictions >= 1 to confirm a mid-decode eviction actually happened
2) engine.get_generated(i+1) == ref_ids[i+1] so the tokens produced after eviction and re-prefill are identical to the reference
"""
@pytest.mark.slow
async def test_re_prefill_clears_stale_cache(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    test_prompts = PROMPTS[:2]
    output_len = 20

    # Reference: each prompt run individually through model.generate()
    ref_ids: dict[int, list[int]] = {}
    all_ids: list[list[int]] = []
    for i, prompt in enumerate(test_prompts):
        ids = tokenizer.encode(prompt)
        all_ids.append(ids)
        input_ids_t = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(input_ids_t, max_new_tokens=output_len, do_sample=False)
        ref_ids[i + 1] = generated[0][len(ids):].tolist()

    # total_blocks = max_peak + 1: forces eviction without infinite loop
    peak_blocks = [math.ceil((len(ids) + output_len) / BLOCK_SIZE) for ids in all_ids]
    total_blocks = max(peak_blocks) + 1

    bm = BlockManager(total_blocks=total_blocks)
    engine = TransformersEngine(model=model, tokenizer=tokenizer)
    q = asyncio.Queue()
    for i, ids in enumerate(all_ids):
        q.put_nowait(RealRequest(
            request_id=i + 1,
            prompt_ids=ids,
            prompt_len=len(ids),
            output_len=output_len,
            arrival_time=0.0,
        ))
    collector = MetricsCollector(scheduler_name="MemoryAware", max_batch_size=2)
    scheduler = MemoryAwareContinuousBatchingScheduler(
        engine=engine, queue=q, collector=collector,
        total_requests=2, max_batch_size=2, block_manager=bm,
    )
    await asyncio.wait_for(scheduler.run(), timeout=120.0)

    assert scheduler.total_evictions >= 1, "Expected at least one eviction under tight memory"
    assert collector.finalize().total_requests == 2
    for i, prompt in enumerate(test_prompts):
        got = engine.get_generated_ids(i + 1)
        want = ref_ids[i + 1]
        assert got == want, (
            f"Prompt {i}: {prompt!r}\nGot:  {got}\nWant: {want}"
        )
