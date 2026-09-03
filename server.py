"""
FastAPI HTTP layer wrapping MemoryAwareContinuousBatchingScheduler.
Turns the scheduler simulation into a long-running service reachable over HTTP.
See docs/superpowers/specs/2026-08-26-http-layer-design.md for the design.
"""
import asyncio
import itertools
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from block_manager import BlockManager
from engine import MockLLMEngine, Request, RequestGenerator
from metrics import MetricsCollector
from scheduler import MemoryAwareContinuousBatchingScheduler

import os
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "8"))
TOTAL_BLOCKS = int(os.environ.get("TOTAL_BLOCKS", "10000"))

# One-time setup code: essentially identical to run_benchmark()'s setup block but with inf requests instead of a number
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
    app.state.request_store: dict[int, Request] = {} # type: ignore     # this is how GET will look a request up later
    app.state.generator = RequestGenerator()                            # this is how POST will build new Request objects
    app.state.id_counter = itertools.count(start=1)                     
    app.state.scheduler_task = asyncio.create_task(scheduler.run())     # the background task itself

    yield

    app.state.scheduler_task.cancel()


app = FastAPI(lifespan=lifespan)

# defines what the caller must send in the POST body to create a new request (prompt length must be > 0)
class SubmitRequestBody(BaseModel):
    prompt_len: int = Field(gt=0)

# defines what the caller gets back; for now, we're only serializing the request_id in the response
class SubmitRequestResponse(BaseModel):
    request_id: int

# set up the POST endpoint to accept a request, create a Request object, and enqueue it for processing
@app.post("/requests", response_model=SubmitRequestResponse)
async def submit_request(body: SubmitRequestBody) -> SubmitRequestResponse:
    req = Request(
        request_id=next(app.state.id_counter),              # pulls the next int from itertools.count
        prompt_len=body.prompt_len,                         # uses the prompt length from the request body
        output_len=app.state.generator.sample_output_len(), # output length sampled from dist
    )
    app.state.request_store[req.request_id] = req           # store so GET can find it later
    await app.state.queue.put(req)                          # hand to scheduler
    return SubmitRequestResponse(request_id=req.request_id)

# defines what the caller gets back when they query the status of a request
# includes request_id, status, tokens_generated, output_len, and optional ttft_ms and latency_ms
class RequestStatusResponse(BaseModel):
    request_id: int
    status: str
    tokens_generated: int
    output_len: int
    ttft_ms: float | None
    latency_ms: float | None

# request_id: int in the signature tells FastAPI to extract the ID from the url and validate it's an integer
@app.get("/requests/{request_id}", response_model=RequestStatusResponse)
async def get_request(request_id: int) -> RequestStatusResponse:
    # look up the Request object by ID, and if it was never submitted, return a 404
    req = app.state.request_store.get(request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="request not found")

    # derive status purely from fields the scheduler is already maintaining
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


@app.get("/health")
async def health():
    task: asyncio.Task = app.state.scheduler_task
    if task.done():
        raise HTTPException(status_code=503, detail="scheduler task is not running")
    return {"status": "ok"}
