# HTTP Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the scheduler simulation into a long-running HTTP service — submit a request over HTTP, poll it to completion — without modifying `scheduler.py`, `engine.py`, or `block_manager.py`.

**Architecture:** A single-file FastAPI app (`server.py`) run via `uvicorn`. A `lifespan` hook builds one `asyncio.Queue`, `MockLLMEngine`, `MetricsCollector`, and `MemoryAwareContinuousBatchingScheduler(total_requests=float("inf"))`, and runs `scheduler.run()` as a background `asyncio.Task` for the life of the process. HTTP handlers only enqueue `Request` objects and read fields off them — the same interaction surface `client.py` already uses.

**Tech Stack:** FastAPI, uvicorn, Pydantic (installed transitively via FastAPI). Python 3.12, stdlib `asyncio`/`itertools` otherwise.

**Spec:** [docs/superpowers/specs/2026-08-26-http-layer-design.md](../specs/2026-08-26-http-layer-design.md)

## Global Constraints

- Never modify `scheduler.py`, `engine.py`, or `block_manager.py` — additive layering only, per CLAUDE.md.
- `total_requests=float("inf")` is the one behavioral change needed, and it happens at the `server.py` call site, not inside `scheduler.py`.
- Host binding is `0.0.0.0`, not `127.0.0.1` (piece 2 will containerize this; `127.0.0.1` would be unreachable from outside the container).
- No streaming token-by-token responses, no Docker/Kubernetes, no real model inference — all out of scope for this piece.
- No pytest suite for this piece — validation is manual `curl`, matching the spec's testing plan and the repo's existing no-unit-test convention (`benchmark.py`/`experiments.py` are validated the same way).
- Do not run `git` commands (add/commit) as part of executing this plan — the user runs those themselves. Stop at "ready to commit" and say so.

---

## File Structure

- **Create `requirements.txt`** — pins `fastapi` and `uvicorn[standard]`.
- **Create `server.py`** — the entire HTTP layer: lifespan hook, `POST /requests`, `GET /requests/{request_id}`, `GET /health`. Single file is appropriate here — the whole app is ~80 lines and every piece (lifespan, the two request-lifecycle endpoints, health) shares the same `app.state`, so splitting it would just add import indirection for no benefit at this size.

---

### Task 1: Install HTTP dependencies

**Files:**
- Create: `requirements.txt`

**Interfaces:**
- Produces: an importable `fastapi` and `uvicorn` in the project's venv, used by every later task.

- [ ] **Step 1: Write `requirements.txt`**

```
fastapi==0.115.*
uvicorn[standard]==0.32.*
```

- [ ] **Step 2: Create a venv and install**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- [ ] **Step 3: Verify the install**

```bash
python -c "import fastapi, uvicorn; print(fastapi.__version__, uvicorn.__version__)"
```

Expected: prints two version strings, no `ModuleNotFoundError`.

- [ ] **Step 4: Ready to commit**

Tell the user `requirements.txt` is ready to commit — do not run `git add`/`git commit` yourself (per Global Constraints).

---

### Task 2: FastAPI app skeleton — lifespan-managed scheduler + `GET /health`

**Files:**
- Create: `server.py`

**Interfaces:**
- Consumes: `MockLLMEngine` (`engine.py`), `MetricsCollector` (`metrics.py`), `MemoryAwareContinuousBatchingScheduler` (`scheduler.py`), `BlockManager` (`block_manager.py`) — all imported, none modified.
- Produces: module-level `app: FastAPI` with `app.state.queue: asyncio.Queue`, `app.state.request_store: dict[int, Request]`, `app.state.id_counter: itertools.count`, `app.state.generator: RequestGenerator`, `app.state.scheduler_task: asyncio.Task`. Later tasks (3, 4) add handlers to this same `app` and rely on these exact `app.state` attribute names.

- [ ] **Step 1: Write the app skeleton**

```python
"""
FastAPI HTTP layer wrapping MemoryAwareContinuousBatchingScheduler.
Turns the scheduler simulation into a long-running service reachable over HTTP.
See docs/superpowers/specs/2026-08-26-http-layer-design.md for the design.
"""
import asyncio
import itertools
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from block_manager import BlockManager
from engine import MockLLMEngine, Request, RequestGenerator
from metrics import MetricsCollector
from scheduler import MemoryAwareContinuousBatchingScheduler

MAX_BATCH_SIZE = 8
TOTAL_BLOCKS = 10_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    queue: asyncio.Queue = asyncio.Queue()
    engine = MockLLMEngine()
    collector = MetricsCollector(scheduler_name="http-service", max_batch_size=MAX_BATCH_SIZE)
    scheduler = MemoryAwareContinuousBatchingScheduler(
        engine=engine,
        queue=queue,
        collector=collector,
        total_requests=float("inf"),
        max_batch_size=MAX_BATCH_SIZE,
        block_manager=BlockManager(total_blocks=TOTAL_BLOCKS),
    )

    app.state.queue = queue
    app.state.request_store: dict[int, Request] = {}
    app.state.generator = RequestGenerator()
    app.state.id_counter = itertools.count(start=1)
    app.state.scheduler_task = asyncio.create_task(scheduler.run())

    yield

    app.state.scheduler_task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    task: asyncio.Task = app.state.scheduler_task
    if task.done():
        raise HTTPException(status_code=503, detail="scheduler task is not running")
    return {"status": "ok"}
```

- [ ] **Step 2: Start the server**

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Expected: starts cleanly, no tracebacks, log shows "Application startup complete."

- [ ] **Step 3: Curl the health check**

```bash
curl -i http://localhost:8000/health
```

Expected: `HTTP/1.1 200 OK` and body `{"status":"ok"}`.

- [ ] **Step 4: Stop the server** (Ctrl-C in the uvicorn terminal) and confirm it shuts down without a traceback (the `scheduler_task.cancel()` in the lifespan teardown should raise `asyncio.CancelledError` internally and exit quietly — a clean exit, not a hang, is what to check for).

- [ ] **Step 5: Ready to commit**

Tell the user `server.py` (skeleton + health check) is ready to commit.

---

### Task 3: `POST /requests`

**Files:**
- Modify: `server.py` (add Pydantic models + handler, after the `app = FastAPI(lifespan=lifespan)` line and before `GET /health`, or after it — placement relative to `/health` doesn't matter, both are route registrations on the same `app`)

**Interfaces:**
- Consumes: `app.state.queue`, `app.state.request_store`, `app.state.generator`, `app.state.id_counter` from Task 2.
- Produces: `POST /requests` route. Later tasks don't depend on new names here beyond the route existing.

- [ ] **Step 1: Add the request/response models and handler**

```python
from pydantic import BaseModel, Field


class SubmitRequestBody(BaseModel):
    prompt_len: int = Field(gt=0)


class SubmitRequestResponse(BaseModel):
    request_id: int


@app.post("/requests", response_model=SubmitRequestResponse)
async def submit_request(body: SubmitRequestBody) -> SubmitRequestResponse:
    req = Request(
        request_id=next(app.state.id_counter),
        prompt_len=body.prompt_len,
        output_len=app.state.generator.sample_output_len(),
    )
    app.state.request_store[req.request_id] = req
    await app.state.queue.put(req)
    return SubmitRequestResponse(request_id=req.request_id)
```

Add the `from pydantic import BaseModel, Field` import at the top of `server.py` alongside the existing imports.

- [ ] **Step 2: Start the server**

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

- [ ] **Step 3: Submit a request**

```bash
curl -i -X POST http://localhost:8000/requests \
  -H "Content-Type: application/json" \
  -d '{"prompt_len": 50}'
```

Expected: `HTTP/1.1 200 OK` and body `{"request_id":1}`.

- [ ] **Step 4: Submit a second request and confirm the id increments**

```bash
curl -s -X POST http://localhost:8000/requests -H "Content-Type: application/json" -d '{"prompt_len": 30}'
```

Expected: `{"request_id":2}`.

- [ ] **Step 5: Confirm validation rejects bad input**

```bash
curl -i -X POST http://localhost:8000/requests -H "Content-Type: application/json" -d '{"prompt_len": -5}'
curl -i -X POST http://localhost:8000/requests -H "Content-Type: application/json" -d '{}'
```

Expected: both return `HTTP/1.1 422 Unprocessable Entity`, no custom error-handling code needed (Pydantic's `Field(gt=0)` and required-field checks do this).

- [ ] **Step 6: Ready to commit**

Tell the user `POST /requests` is ready to commit.

---

### Task 4: `GET /requests/{request_id}`

**Files:**
- Modify: `server.py` (add response model + handler)

**Interfaces:**
- Consumes: `app.state.request_store` (Task 2), the `Request` dataclass's `start_time`, `is_finished`, `tokens_generated`, `output_len`, `time_to_first_token`, `latency` (all pre-existing on `engine.Request`, none added).

- [ ] **Step 1: Add the response model and handler**

```python
class RequestStatusResponse(BaseModel):
    request_id: int
    status: str
    tokens_generated: int
    output_len: int
    ttft_ms: float | None
    latency_ms: float | None


@app.get("/requests/{request_id}", response_model=RequestStatusResponse)
async def get_request(request_id: int) -> RequestStatusResponse:
    req = app.state.request_store.get(request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="request not found")

    if req.start_time is None:
        status = "queued"
    elif req.is_finished:
        status = "done"
    else:
        status = "running"

    ttft = req.time_to_first_token
    latency = req.latency

    return RequestStatusResponse(
        request_id=req.request_id,
        status=status,
        tokens_generated=req.tokens_generated,
        output_len=req.output_len,
        ttft_ms=ttft * 1000 if ttft is not None else None,
        latency_ms=latency * 1000 if latency is not None else None,
    )
```

- [ ] **Step 2: Start the server**

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

- [ ] **Step 3: Submit a request and immediately poll it**

```bash
curl -s -X POST http://localhost:8000/requests -H "Content-Type: application/json" -d '{"prompt_len": 50}'
curl -s http://localhost:8000/requests/1
```

Expected: second call returns `status` of `"queued"` or `"running"` (depending on scheduler timing — both are valid, `"queued"` only if polled before the scheduler's first loop iteration picks it up), `tokens_generated` low, `latency_ms: null`.

- [ ] **Step 4: Poll to completion**

```bash
while true; do
  s=$(curl -s http://localhost:8000/requests/1)
  echo "$s"
  echo "$s" | grep -q '"status":"done"' && break
  sleep 0.5
done
```

Expected: loop terminates, final line shows `"status":"done"`, non-null `ttft_ms` and `latency_ms`, `tokens_generated` equal to `output_len`.

- [ ] **Step 5: Confirm 404 for an unknown id**

```bash
curl -i http://localhost:8000/requests/99999
```

Expected: `HTTP/1.1 404 Not Found`.

- [ ] **Step 6: Ready to commit**

Tell the user `GET /requests/{request_id}` is ready to commit.

---

### Task 5: End-to-end validation with concurrent requests

**Files:** none (validation only, no new code)

**Interfaces:** none — this task exercises Tasks 2–4 together.

- [ ] **Step 1: Start the server**

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

- [ ] **Step 2: Submit several requests back-to-back**

```bash
for i in 1 2 3 4 5; do
  curl -s -X POST http://localhost:8000/requests -H "Content-Type: application/json" -d "{\"prompt_len\": $((i * 20))}"
  echo
done
```

Expected: five responses with `request_id` 1 through 5 (or continuing from wherever the counter left off if the server wasn't restarted since Task 4).

- [ ] **Step 3: Poll all of them concurrently until done**

```bash
for id in 1 2 3 4 5; do
  while true; do
    s=$(curl -s http://localhost:8000/requests/$id)
    echo "$s" | grep -q '"status":"done"' && { echo "req $id done: $s"; break; }
    sleep 0.5
  done
done
```

Expected: all five eventually report `"status":"done"` — confirms the scheduler is interleaving them (continuous batching), not processing strictly one-at-a-time, matching the behavior `benchmark.py` already validates for `MemoryAwareContinuousBatchingScheduler`.

- [ ] **Step 4: Confirm `/health` stays healthy throughout**

```bash
curl -i http://localhost:8000/health
```

Expected: `200 OK` at any point during or after the above.

- [ ] **Step 5: Ready to commit**

Tell the user the HTTP layer (`server.py`, `requirements.txt`) is fully validated and ready to commit. This closes out piece 1 of 3 (HTTP → Docker → Kubernetes) — Docker (piece 2) is next and needs its own spec/plan.

---

## Self-Review Notes

- **Spec coverage:** lifespan/background task (Task 2), `POST /requests` incl. validation (Task 3), `GET /requests/{id}` incl. status derivation and 404 (Task 4), `GET /health` incl. 503-on-dead-task (Task 2), `0.0.0.0` binding (Tasks 2–5 all curl `localhost` against a `0.0.0.0`-bound server), manual curl testing plan (every task), "what disappears" (no `LoadGeneratorClient`/`rate_per_sec`/`total_requests` param anywhere in `server.py`) — all covered. Known-limitation (in-memory-only state) needs no task; it's a documented non-goal, not a behavior to implement.
- **Naming collision flagged:** `engine.Request` and FastAPI's own `starlette.requests.Request` share a name. `server.py` never imports the latter — handlers close over the module-level `app` directly instead of taking a FastAPI `Request` parameter — so this is avoided by construction, not by aliasing.
- **Encapsulation:** request-id assignment uses a fresh `itertools.count()` in `server.py` rather than reaching into `RequestGenerator._counter` (a private attribute) — keeps `engine.py` untouched and doesn't couple `server.py` to `RequestGenerator`'s internals, only to its public `sample_output_len()`.
