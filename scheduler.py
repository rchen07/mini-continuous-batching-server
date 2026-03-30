"""
Batching schedulers that share a common interface.
NoBatchingScheduler proceses 1 request at a time, fully sequentially.
StaticBatchingScheduler accumulates N requests and runs until all finish, then repeats.
ContinuousBatchingScheduler keeps a full running batch and swaps in new requests as slots open up.

All the schedulers accept an asyncio.Queue of Request objects from the client, use MockLLMEngine to simulate
prefill and decode, report into a MetricsCollector, and stop when they've processed a fixed # of requests.
"""

import asyncio
import time
from engine import Request, MockLLMEngine
from metrics import MetricsCollector

__all__ = [
    "NoBatchingScheduler",
    "StaticBatchingScheduler",
    "ContinuousBatchingScheduler",
]
 
# NoBatchingScheduler: process 1 request at a time, fully sequentially
class NoBatchingScheduler:
    """
    Timeline:
        [prefill req1][decode req1 ... done][prefill req2][decode req2 ... done]...
    Whenever there's queueing delay between requests, the GPU is idle.
    And decode isn't parallelized across requests.
    """
    def __init__(
        self, engine: MockLLMEngine, queue: asyncio.Queue, collector: MetricsCollector, total_requests: int,
    ):
        self.engine = engine
        self.queue = queue
        self.collector = collector
        self.total_requests = total_requests
    
    # Wait for a request, prefill it, then decode it one token at a time until is_finished
    async def run(self) -> None:
        completed = 0
 
        while completed < self.total_requests:
            # Block until a request is available
            req: Request = await self.queue.get()
 
            # Prefill
            await self.engine.prefill(req)
 
            # Decode one token at a time until finished
            while not req.is_finished:
                finished = await self.engine.decode_step([req])
                self.collector.record_decode_step(batch_size=1)
                for r in finished:
                    self.collector.record_completion(r)
                    completed += 1

class StaticBatchingScheduler:
    """
    Accumulates to batch_size # of requests, then runs them togheter until every request in the batch finishes.
    Timeline:
        [prefill batch1][decode batch1 ... until all done][prefill batch2]...
    The convoy effect states that fast requests finish early but their slots sit idle until the slowest request in the batch completes.
    """

    def __init__(
        self, engine: MockLLMEngine, queue: asyncio.Queue, collector: MetricsCollector, total_requests: int, batch_size: int = 8,
    ):
        self.engine = engine
        self.queue = queue
        self.collector = collector
        self.total_requests = total_requests
        self.batch_size = batch_size
    
    async def _collect_batch(self) -> list[Request]:
        """
        Assembles 1 batch from the queue. First blocks the scheduler until at least 1 request is available.
        Pull from the queue and take whatever is already waiting (non-blocking) to fill the batch.
        """
        batch = []
 
        # Always wait for at least one request
        batch.append(await self.queue.get())
 
        # Greedily fill the rest without blocking
        while len(batch) < self.batch_size:
            try:
                batch.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                break
 
        return batch
    
    async def run(self) -> None:
        completed = 0
 
        while completed < self.total_requests:
            # Collect a batch
            batch = await self._collect_batch()
 
            # Run prefill on all requests 1 by 1, each gets its start_time stamped and KV cache populated
            for req in batch:
                await self.engine.prefill(req)
 
            # Decode until every request in the batch is done. Convoy effect lives here.
            active = list(batch)
            while active:
                finished = await self.engine.decode_step(active)
                # Report actual batch size including idle slots
                self.collector.record_decode_step(batch_size=len(batch))
                for r in finished:
                    active.remove(r)
                    self.collector.record_completion(r)
                    completed += 1

class ContinuousBatchingScheduler:
    """
    Maintains a running batch up to max_batch_size requests.
    At every decode step, advance all active requests by 1 token, evict any that finished, and pull waiting requests from the queue
    to fill the freed slots. Then run prefill on any newly added requests before the next decode step.
    This will keep the batch full nearly every decode step and maximize GPU utilization and minimize tail latency.
    """

    def __init__(
        self, engine: MockLLMEngine, queue: asyncio.Queue, collector: MetricsCollector, total_requests: int, max_batch_size: int = 8,
    ):
        self.engine = engine
        self.queue = queue
        self.collector = collector
        self.total_requests = total_requests
        self.max_batch_size = max_batch_size

    async def _fill_slots(self, active: list[Request]) -> None:
        """
        Pull requests from the queue to fill available slots & run prefill on each one before adding it to the active batch.
        Uses get_nowait() so we never block the decode loop waiting for arrivals.
        """
        while len(active) < self.max_batch_size:
            try:
                req = self.queue.get_nowait()   #tries to pull a request from the queue without blocking
                await self.engine.prefill(req)  #prefill the new request before it joins the active batch
                active.append(req)
            except asyncio.QueueEmpty:
                break
    
    async def run(self) -> None:
        """
        Decode 1 step for every request, check which request finished, 
        fill out the freed slots by pulling from the queue and running its prefill then adding it to the batch, and repeat.
        """
        completed = 0
        active: list[Request] = []

        # Send the initial batch (block until we have at least 1 request)
        first = await self.queue.get()
        await self.engine.prefill(first)
        active.append(first)

        # Fill the remaining slots greedily
        await self._fill_slots(active)

        while completed < self.total_requests:
            # Decode one step across all active requests
            finished = await self.engine.decode_step(active)
            self.collector.record_decode_step(batch_size=len(active))

            # Evict finished requests
            for r in finished:
                active.remove(r)
                self.collector.record_completion(r)
                completed += 1
                if completed >= self.total_requests:
                    break
 
            # Fill freed slots immediately with waiting requests
            await self._fill_slots(active)