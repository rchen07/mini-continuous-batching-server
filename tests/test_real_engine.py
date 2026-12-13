"""
Equivalence tests for TransformersEngine against Qwen3-0.6B.
Marked @pytest.mark.slow — skipped by default (see pytest.ini).
Run with: pytest tests/test_real_engine.py -v -s -m slow
"""
import asyncio
import math

import pytest
import torch

from block_manager import BlockManager, BLOCK_SIZE
from engines.real_engine import TransformersEngine
from engines.request import RealRequest
from metrics import MetricsCollector
from scheduler import NoBatchingScheduler, ContinuousBatchingScheduler, MemoryAwareContinuousBatchingScheduler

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

"""
Verifies if our engine which runs requests 1 at a time through NoBatchingScheduler produces the same
tokens as model.generate(). This would validate that our prefill/decode loop is fundamentall correct.
"""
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

"""
Verifies that our engine running multiple requests through ContinuousBatchingScheduler produces the same tokens as model.generate().
The would validate that our left-padding, attention masking, and KV cache stacking doesn't mess up the math.
"""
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

"""
Runs 5 prompts with varied output lengths through ContinuousBatchingScheduler(max_batch_size=3) 
and asserts that the generated tokens match the reference from model.generate().
"""
@pytest.mark.slow
async def test_mixed_length_requests_match_reference(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    test_prompts = PROMPTS[:5]
    output_lens = [5, 12, 3, 8, 15]

    # Reference: each prompt run individually through model.generate()
    ref_ids: dict[int, list[int]] = {}
    for i, (prompt, out_len) in enumerate(zip(test_prompts, output_lens)):
        ids = tokenizer.encode(prompt)
        input_ids_t = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(input_ids_t, max_new_tokens=out_len, do_sample=False)
        ref_ids[i + 1] = generated[0][len(ids):].tolist()

    # Batched: all 5 through ContinuousBatchingScheduler(max_batch_size=3)
    engine = TransformersEngine(model=model, tokenizer=tokenizer)
    q = asyncio.Queue()
    for i, (prompt, out_len) in enumerate(zip(test_prompts, output_lens)):
        ids = tokenizer.encode(prompt)
        q.put_nowait(RealRequest(
            request_id=i + 1,
            prompt_ids=ids,
            prompt_len=len(ids),
            output_len=out_len,
            arrival_time=0.0,
        ))
    collector = MetricsCollector(scheduler_name="ContinuousBatching", max_batch_size=3)
    scheduler = ContinuousBatchingScheduler(
        engine=engine, queue=q, collector=collector,
        total_requests=5, max_batch_size=3,
    )
    await scheduler.run()

    for i, prompt in enumerate(test_prompts):
        got = engine.get_generated_ids(i + 1)
        want = ref_ids[i + 1]
        assert got == want, (
            f"Prompt {i}: {prompt!r}\nGot:  {got}\nWant: {want}"
        )

"""
Guarantees that when a request generates an EOS token, our engine stops generating and returns the correct sequence length.
"""
@pytest.mark.slow
async def test_eos_stops_generation(model_and_tokenizer):
    # Use the chat template so Qwen3-0.6B ends its response with <|im_end|> (EOS 151645).
    # Without the template, raw completion mode rarely generates EOS within a short budget.
    model, tokenizer = model_and_tokenizer
    messages = [{"role": "user", "content": "What is 1+1? Answer in one word."}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(prompt_text)

    max_new_tokens = 50
    input_ids_t = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        generated = model.generate(input_ids_t, max_new_tokens=max_new_tokens, do_sample=False)
    ref = generated[0][len(ids):].tolist()

    if not (any(t in model.generation_config.eos_token_id for t in ref) and len(ref) < max_new_tokens):
        pytest.skip("Chat-template prompt did not generate EOS within 50 tokens")

    engine = TransformersEngine(model=model, tokenizer=tokenizer)
    req = RealRequest(
        request_id=1,
        prompt_ids=ids,
        prompt_len=len(ids),
        output_len=max_new_tokens,
        arrival_time=0.0,
    )
    q = asyncio.Queue()
    q.put_nowait(req)
    collector = MetricsCollector(scheduler_name="NoBatching", max_batch_size=1)
    scheduler = NoBatchingScheduler(engine=engine, queue=q, collector=collector, total_requests=1)
    await scheduler.run()

    got_ids = engine.get_generated_ids(1)
    assert got_ids[-1] in engine.eos_token_ids, (
        f"Last token {got_ids[-1]} not in EOS ids {engine.eos_token_ids}"
    )
    assert len(got_ids) < max_new_tokens, (
        f"Generated {len(got_ids)} tokens, expected < {max_new_tokens}"
    )

"""
Verifies that a request evicted mid-decode and re-prefilled from scratch still produces identical token outputs to a non-evicted reference run.
"""
@pytest.mark.slow
async def test_eviction_recompute_matches_reference(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    test_prompts = PROMPTS[:3]
    output_len = 20

    # Reference: each prompt run individually through model.generate()
    ref_ids: dict[int, list[int]] = {}
    all_prompt_ids: list[list[int]] = []
    for i, prompt in enumerate(test_prompts):
        ids = tokenizer.encode(prompt)
        all_prompt_ids.append(ids)
        input_ids_t = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(input_ids_t, max_new_tokens=output_len, do_sample=False)
        ref_ids[i + 1] = generated[0][len(ids):].tolist()

    # total_blocks = max_peak + 1: enough for one request to grow to its 2nd block while
    # another holds its 1st, triggering a mid-decode eviction without an infinite loop.
    # With max_peak = 2: two simultaneous requests need 2+2=4 blocks but only 3 exist.
    peak_blocks = [math.ceil((len(ids) + output_len) / BLOCK_SIZE) for ids in all_prompt_ids]
    total_blocks = max(peak_blocks) + 1

    bm = BlockManager(total_blocks=total_blocks)
    engine = TransformersEngine(model=model, tokenizer=tokenizer)
    q = asyncio.Queue()
    for i, ids in enumerate(all_prompt_ids):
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
        total_requests=3, max_batch_size=2, block_manager=bm,
    )
    await asyncio.wait_for(scheduler.run(), timeout=120.0)

    assert scheduler.total_evictions >= 1, "Expected at least one eviction under tight memory"
    assert collector.finalize().total_requests == 3
    for i, prompt in enumerate(test_prompts):
        got = engine.get_generated_ids(i + 1)
        want = ref_ids[i + 1]
        assert got == want, (
            f"Prompt {i}: {prompt!r}\nGot:  {got}\nWant: {want}"
        )
