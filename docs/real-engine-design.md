# Real Engine Design Note

## 1. How schedulers currently call the engine

Every scheduler calls exactly two async methods on its `engine` object:

```python
await engine.prefill(request)                    # → None
finished = await engine.decode_step([req, ...])  # → list[Request]
```

**`prefill(request)`** sets `request.start_time`, runs the prompt through the
model (or simulates it), and populates the KV cache.

**`decode_step(requests)`** advances every request one token, increments
`request.tokens_generated`, sets `request.finish_time` on requests that just
finished, and returns the finished list.

No scheduler reads engine internals, calls reset methods, or knows about
model weights. The two-method contract is the entire shared surface.

## 2. Proposed Engine interface

```python
# engines/base.py
from typing import Protocol, runtime_checkable
from engine import Request

@runtime_checkable
class Engine(Protocol):
    async def prefill(self, request: Request) -> None: ...
    async def decode_step(self, requests: list[Request]) -> list[Request]: ...
```

`MockLLMEngine` already satisfies this structurally — no changes to `engine.py`.

`RealRequest(Request)` adds one field for the real-engine path:

```python
# engines/request.py
@dataclass
class RealRequest(Request):
    prompt_ids: list[int] = field(default_factory=list)
```

Scheduler type hints say `engine: MockLLMEngine`, but Python does not enforce
type annotations at runtime, so both engine types work without touching
`scheduler.py`.

## 3. TransformersEngine design

**Prefill** (`Qwen/Qwen3-0.6B`, `torch.float32`, CPU):

- Run `model.forward(prompt_ids[:-1])` → stores `DynamicCache` keyed by
  `request_id`.
- Store `prompt_ids[-1]` as `_last_token` — the input to decode step 1.
- Edge case: `len(prompt_ids) == 1` → skip model call, store `None` as cache.

**Decode step** (batched):

Each step feeds `_last_token` as `input_ids`, left-pads per-request KV caches
to a common `max_L`, runs one batched forward, then slices the output back:

```
output_cache[layer][i, :, (max_L - L_i):, :]  →  per-request cache for step i+1
```

**EOS handling**: use `model.generation_config.eos_token_id` (may be int or
list); normalize to `set[int]`. When EOS is generated, set
`req.tokens_generated = req.output_len` to trigger `is_finished`.

## 4. Hard parts and known limitations

**DynamicCache manipulation** — the batched decode path constructs a
`DynamicCache` layer-by-layer by padding and stacking tensors. Exact attribute
names (`key_cache[layer]` vs `layers`) depend on the installed transformers
version and must be confirmed before coding.

**Near-tie argmax with padded KV** — left-padding adds zeros that can slightly
perturb attention and flip a greedy argmax on near-ties. Mitigated by running
in `torch.float32` on CPU. If a mismatch appears in equivalence tests, compare
logit top-1 margins before assuming a bug.

**Stale KV cache on eviction** — when `MemoryAwareContinuousBatchingScheduler`
evicts a request it resets `tokens_generated=0`, `start_time=None`,
`finish_time=None` on the `Request` object, but the engine's
`_cache[req_id]`, `_last_token[req_id]`, and `_generated_ids[req_id]` remain
in memory until `prefill()` is next called for that request — which overwrites
them. This is correct (re-prefill always wins) but wastes memory between
eviction and re-prefill. Phase 2 paged KV will fix this.

**CHECKPOINT_AND_RESUME not supported** — `PriorityPreemptiveScheduler` with
`strategy="checkpoint_and_resume"` saves `checkpoint_tokens`; the real engine
has no equivalent. Only KILL_AND_RECOMPUTE is exercised in Phase 1.
