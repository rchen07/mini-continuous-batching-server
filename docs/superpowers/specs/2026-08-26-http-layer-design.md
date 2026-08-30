# HTTP Layer Design

Piece 1 of 3 (HTTP → Docker → Kubernetes). Scope: turn the scheduler simulation
from a script that runs N requests and exits into a long-running service
reachable over HTTP.

## Goal

Expose `MemoryAwareContinuousBatchingScheduler` over HTTP so a client can
submit a request and poll for its completion, without modifying
`scheduler.py`, `engine.py`, or `block_manager.py` (additive layering,
per CLAUDE.md).

## Non-goals (explicitly out of scope for this piece)

- Docker, Kubernetes (pieces 2 and 3 — later).
- ConfigMap-style external configuration, multiple replicas, failure
  recovery / state persistence, prefill/decode disaggregation — all later
  work per project scope.
- Streaming token-by-token responses.
- Real model inference (engine stays mocked, per CLAUDE.md).

## Architecture

A FastAPI app, run via `uvicorn`, wraps the existing simulation:

- A `lifespan` hook runs once at startup: builds a single `asyncio.Queue`,
  `MockLLMEngine`, `MetricsCollector`, and
  `MemoryAwareContinuousBatchingScheduler(total_requests=float("inf"))`,
  stores them on `app.state`, and starts `scheduler.run()` as a background
  task via `asyncio.create_task` (not awaited — it runs for the life of the
  process).
- `total_requests=float("inf")` is the one behavioral change needed at the
  call site — schedulers currently stop after a fixed count; a service runs
  indefinitely instead.
- HTTP handlers never call the engine or block manager directly. They only
  `queue.put()` new requests and read fields off `Request` objects — the
  same interaction surface `client.py` already uses today.
- Request identity/state: `app.state.request_store: dict[int, Request]`.
  Because `Request` is a mutable dataclass and the scheduler mutates the
  same object in place as it moves through prefill/decode, storing a
  reference in this dict is sufficient for polling — no callbacks or
  notification mechanism needed. This is the existing `is_finished`-polling
  pattern CLAUDE.md already calls out as intentional, just read from an
  HTTP handler instead of a benchmark loop.
- Host binding: `0.0.0.0`, not `127.0.0.1` — required for the server to be
  reachable from outside its own process once containerized in piece 2.

## What disappears (not what becomes configurable)

`LoadGeneratorClient` and `rate_per_sec` are not part of the service —
real HTTP callers replace the simulated Poisson arrival process entirely.
`total_requests` is not a config knob either; it's a stopping condition
that no longer applies once the service runs indefinitely. Neither is
carried forward in any form.

## API surface

**`POST /requests`**
Body: `{"prompt_len": int}`. Server builds a full `Request` (id assigned,
`output_len` sampled server-side via `RequestGenerator`, same as today —
a real client doesn't know its own output length in advance either),
stores it in `request_store`, enqueues it, and returns immediately:
```
{"request_id": int}
```
`prompt_len` is the only per-request client input. Validated by FastAPI/
Pydantic (positive int) — invalid input returns 422 automatically.

**`GET /requests/{id}`**
Looks up `request_store[id]`. 404 if unknown. Otherwise returns status
derived from existing `Request` properties:
```
{
  "request_id": int,
  "status": "queued" | "running" | "done",
  "tokens_generated": int,
  "output_len": int,
  "ttft_ms": float | null,
  "latency_ms": float | null
}
```
`status` derivation: `queued` if `start_time is None`, `done` if
`is_finished`, else `running`.

**`GET /health`**
Liveness check — 200 if the process is up and the background scheduler
task hasn't died; 503 if the scheduler task raised and exited (a dead
scheduler means requests would queue forever with nothing draining them).
Also the endpoint a Kubernetes liveness probe will call in piece 3 — adding
it now is just "a real listening service has a health check," not scope
creep into piece 3's concerns.

## Data flow (end to end)

1. `POST /requests` handler builds a `Request`, stores it, `await
   queue.put(req)`, responds immediately. Non-blocking, O(1).
2. The background scheduler task — parked at `await queue.get()` if
   idle — wakes, prefills the request, and folds it into its active
   decode batch exactly as it does today in `benchmark.py`.
3. `GET /requests/{id}` reads current state off the same `Request` object
   the scheduler is mutating — safe with no locking because only one
   coroutine ever executes at a given instant (single-threaded event loop).

## Error handling

- Invalid `prompt_len` (missing, non-positive, wrong type) → 422, handled
  by FastAPI/Pydantic validation, no custom code needed.
- Unknown `request_id` on `GET` → 404.
- Background scheduler task dying → reflected via `GET /health` returning
  503 rather than the server silently accepting requests into a queue
  nothing drains.

## Testing plan

Run `uvicorn` locally; use `curl` to submit several requests and poll them
to completion. Confirm behavior matches what `benchmark.py` already
validates (prefill → decode → finish), observed through HTTP instead of
the in-process queue. No unit test suite exists in this repo today — this
piece follows that convention; validation is manual curl-driven, consistent
with how `benchmark.py`/`experiments.py` are validated today.

## Known limitation (accepted, not addressed here)

All state (`queue`, `request_store`, in-flight `Request`s) lives in process
memory only. A process restart loses everything — no persistence, no
history. This is a conscious omission, not an oversight; it becomes
relevant once Kubernetes can restart pods in piece 3, and is explicitly
out of scope for this piece per project scope (failure recovery is later
work).
