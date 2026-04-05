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
from block_manager import BlockManager

__all__ = [
    "NoBatchingScheduler",
    "StaticBatchingScheduler",
    "ContinuousBatchingScheduler",
    "MemoryAwareContinuousBatchingScheduler",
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

class MemoryAwareContinuousBatchingScheduler:
    """
    Continuous batching scheduler with a real memory constraint.
    Extends ContinuousBatchingScheduler by adding a block manager that conditionally admits
    requests based on available batch slots and tracks KV cache usage.
    
    The scheduler now makes the admission decision that vLLM makes about whether there's a free batch slot
    and whether the block manager has enough free blocks.

    When the block pool is exhausted, use LRU eviction. 
    """

    def __init__(
        self, engine: MockLLMEngine, queue: asyncio.Queue, collector: MetricsCollector, total_requests: int, max_batch_size: int = 8, block_manager: BlockManager = None,
    ):
        self.engine = engine
        self.queue = queue
        self.collector = collector
        self.total_requests = total_requests
        self.max_batch_size = max_batch_size
 
        # If no block manager provided, use a large pool that's effectively unlimited
        self.bm = block_manager or BlockManager(total_blocks=10_000)
 
        # Track evicted requests separately for requeueing
        self._requeue: list[Request] = []
 
        # Eviction tracking for analysis
        self.total_evictions = 0

    async def _try_admit(self, req: Request, active: list[Request]) -> bool:
        """
        Attempt to admit a new request into the active batch.
        First checks if there's a free batch slot, then checks if the block manager can allocate for the prompt,
        and if there's enough blocks, evict LRU requests until free. Then we run prefill and allocate initial blocks
        and add to the active batch.
        """

        # There needs to be a batch slot available
        if len(active) >= self.max_batch_size:
            return False
        
        # And enough blocks for the prompt
        blocks_for_prompt = self.bm.blocks_needed(
            tokens_generated=0,
            prompt_len=req.prompt_len,
        )

        if not self.bm.can_allocate(req.request_id, 0, req.prompt_len):
            # Not enough blocks -> evict LRU requests until we have room
            evicted_ids = self.bm.evict_until_free(blocks_for_prompt)
            self.total_evictions += len(evicted_ids)

            # Requeue evicted requests for kill-and-recompute
            for evicted_id in evicted_ids:
                evicted_req = next(
                    (r for r in active if r.request_id == evicted_id), None
                )
                if evicted_req is not None:
                    active.remove(evicted_req)
                    evicted_req.tokens_generated = 0
                    evicted_req.start_time = None
                    evicted_req.finish_time = None
                    self._requeue.append(evicted_req)

        # Check if eviction freed enough blocks
        if not self.bm.can_allocate(req.request_id, 0, req.prompt_len):
            # If still not enough, put the request back in the requeue
            self._requeue.append(req)
            return False
        
        # Prefill and allocate initial blocks
        await self.engine.prefill(req)
        self.bm.allocate(req.request_id, 0, req.prompt_len)
        active.append(req)
        return True
    

    async def _fill_slots(self, active: list[Request]) -> None:
        """
        First fill available batch slots from requeue list, then then main queue.
        Requeue gets priority b/c those requests were already in progress.
        """
        # Requeue first (previously evicted requests)
        while len(active) < self.max_batch_size and self._requeue:
            req = self._requeue.pop(0)
            await self._try_admit(req, active)
 
        # Then main queue
        while len(active) < self.max_batch_size:
            try:
                req = self.queue.get_nowait()
                await self._try_admit(req, active)
            except asyncio.QueueEmpty:
                break
 

    async def run(self) -> None:
        completed = 0
        active: list[Request] = []
 
        # Block until first request arrives
        first = await self.queue.get()
        await self._try_admit(first, active)
 
        # Fill remaining slots
        await self._fill_slots(active)
 
        while completed < self.total_requests:
            if not active:
                # No active requests: block for next arrival
                req = await self.queue.get()
                await self._try_admit(req, active)
                await self._fill_slots(active)
                continue
 
            # Decode 1 step across all active requests
            finished = await self.engine.decode_step(active)
            self.collector.record_decode_step(batch_size=len(active))
 
            # Update block allocations for all active requests
            # (new block needed every BLOCK_SIZE tokens)
            still_active = []
            for req in active:
                if req not in finished:
                    alloc_ok = self.bm.allocate(req.request_id, req.tokens_generated, req.prompt_len)
                    if not alloc_ok:
                        # Block allocation failed mid-decode, so evict this request and requeue
                        self.bm.free(req.request_id)
                        req.tokens_generated = 0
                        req.start_time = None
                        req.finish_time = None
                        self._requeue.append(req)
                        self.total_evictions += 1
                    else:
                        still_active.append(req)
 
            # Process finished requests
            for r in finished:
                self.bm.free(r.request_id)
                self.collector.record_completion(r)
                completed += 1
                if completed >= self.total_requests:
                    break
 
            # Rebuild active list without evicted requests
            active = still_active
 
            # Fill freed slots
            if completed < self.total_requests:
                await self._fill_slots(active)