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


@app.get("/health")
async def health():
    task: asyncio.Task = app.state.scheduler_task
    if task.done():
        raise HTTPException(status_code=503, detail="scheduler task is not running")
    return {"status": "ok"}
