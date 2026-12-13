"""
Equivalence tests for TransformersEngine against Qwen3-0.6B.
Marked @pytest.mark.slow — skipped by default (see pytest.ini).
Run with: pytest tests/test_real_engine.py -v -s -m slow
"""
import asyncio

import pytest
import torch

from engines.real_engine import TransformersEngine
from engines.request import RealRequest
from metrics import MetricsCollector
from scheduler import NoBatchingScheduler, ContinuousBatchingScheduler

PROMPTS = [
    "The capital of France is",
    "2 + 2 =",
    "What is the largest planet in our solar system?",
    "Water freezes at",
    "The first president of the United States was",
    "Python is a",
    "The speed of light is approximately",
    "To be or not to be",
    "In the beginning",
    "The quick brown fox",
    "Once upon a time",
    "Artificial intelligence is",
    "The moon orbits",
    "Hello, my name is",
    "Machine learning models learn from",
    "The largest ocean on Earth is",
    "Gravity causes objects to",
    "A neural network consists of",
    "DNA stands for",
    "The sum of angles in a triangle is",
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


@pytest.mark.slow
async def test_single_request_matches_generate(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    for i, prompt in enumerate(PROMPTS):
        ids = tokenizer.encode(prompt)
        engine = TransformersEngine(model=model, tokenizer=tokenizer)
        req = RealRequest(
            request_id=i + 1,
            prompt_ids=ids,
            prompt_len=len(ids),
            output_len=10,
            arrival_time=0.0,
        )
        q = asyncio.Queue()
        q.put_nowait(req)
        collector = MetricsCollector(scheduler_name="NoBatching", max_batch_size=1)
        scheduler = NoBatchingScheduler(
            engine=engine, queue=q, collector=collector, total_requests=1
        )
        await scheduler.run()

        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(input_ids, max_new_tokens=10, do_sample=False)
        ref_ids = generated[0][len(ids) :].tolist()

        got_ids = engine.get_generated_ids(i + 1)
        assert got_ids == ref_ids, (
            f"Prompt {i}: {prompt!r}\nGot:  {got_ids}\nWant: {ref_ids}"
        )


@pytest.mark.slow
async def test_single_vs_batched_decode(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    test_prompts = PROMPTS[:5]
    output_len = 10

    # Reference: each prompt run individually through NoBatchingScheduler
    ref_ids: dict[int, list[int]] = {}
    for i, prompt in enumerate(test_prompts):
        ids = tokenizer.encode(prompt)
        engine = TransformersEngine(model=model, tokenizer=tokenizer)
        req = RealRequest(
            request_id=i + 1,
            prompt_ids=ids,
            prompt_len=len(ids),
            output_len=output_len,
            arrival_time=0.0,
        )
        q = asyncio.Queue()
        q.put_nowait(req)
        collector = MetricsCollector(scheduler_name="NoBatching", max_batch_size=1)
        scheduler = NoBatchingScheduler(
            engine=engine, queue=q, collector=collector, total_requests=1
        )
        await scheduler.run()
        ref_ids[i + 1] = engine.get_generated_ids(i + 1)

    # Batched: all 5 through ContinuousBatchingScheduler
    engine = TransformersEngine(model=model, tokenizer=tokenizer)
    q = asyncio.Queue()
    for i, prompt in enumerate(test_prompts):
        ids = tokenizer.encode(prompt)
        q.put_nowait(
            RealRequest(
                request_id=i + 1,
                prompt_ids=ids,
                prompt_len=len(ids),
                output_len=output_len,
                arrival_time=0.0,
            )
        )
    collector = MetricsCollector(scheduler_name="ContinuousBatching", max_batch_size=5)
    scheduler = ContinuousBatchingScheduler(
        engine=engine, queue=q, collector=collector,
        total_requests=5, max_batch_size=5,
    )
    await scheduler.run()

    for i, prompt in enumerate(test_prompts):
        got = engine.get_generated_ids(i + 1)
        want = ref_ids[i + 1]
        assert got == want, (
            f"Prompt {i}: {prompt!r}\nGot:  {got}\nWant: {want}"
        )
