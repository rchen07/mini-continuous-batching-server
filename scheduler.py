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
    "DisaggregatedScheduler",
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
            # Here prefill just runs prompt_ids[:-1] throuthe model and stores the resulting KV cache 
            # in self._cache[req_id] and stashes prompt_ids[-1] in self._last_token[req_id]
            await self.engine.prefill(req)
 
            # Decode one token at a time until finished
            # Feeds self._last_token[req_id] through the model with the stored cache, reads the token
            # via output.logits[0, -1].argmax(), appends it to self._generated_ids[req_id], and updates the cache.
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

class PriorityPreemptiveScheduler:
    """
    Continuous batching scheduler with priority-based preemption.
    When a high-priority reqeust arrives and all batch slots are occupied by low-priority reqs,
    the scheduler immediately preempts the lowest-priority running requests to make room.
    For preemption, we can either 1) requeue evicted reqs from scratch or 2) checkpoint it by saving the tokens
    generated and resuming from the checkpoint on the reschedule (skipping prefill and jumping to decode).
    
    For 1) killing and recomputing, this is faster eviction but evicted reqs pay full prefill penalty on restart
    For 2) checkpointing and resuming, this has slightly more overhead but evicted reqs loses no decode progress
    """

    KILL_AND_RECOMPUTE = "kill_and_recompute"
    CHECKPOINT_AND_RESUME = "checkpoint_and_resume"

    def __init__(self, engine: MockLLMEngine, queue: asyncio.Queue, collector: MetricsCollector, total_requests: int, max_batch_size: int = 8, strategy: str = "kill_and_recompute"):
        self.engine = engine
        self.queue = queue
        self.collector = collector
        self.total_requests = total_requests
        self.max_batch_size = max_batch_size
        self.strategy = strategy
 
        # Separate requeue lists for evicted requests
        # The high priority requeue gets priority over the low priority requeue
        self._high_requeue: list = []
        self._low_requeue: list = []
 
        # Stats
        self.total_preemptions = 0

    def _find_preemption_candidate(self, active: list) -> object:
        """
        Find the best low-priority candidate to preempt.
        Prefer the request that has generated the fewest tokens (least work lost under KAR, least resume overhead under CAR)
        """
        low_priority = [r for r in active if r.priority == "LOW"]
        if not low_priority:
            return None
        # Preempt the one that has done the least work
        return min(low_priority, key=lambda r: r.tokens_generated)

    def _preempt(self, req, active: list) -> None:
        # Evict a request from the active batch depending on the strategy
        active.remove(req)
        self.total_preemptions += 1
 
        if self.strategy == self.CHECKPOINT_AND_RESUME:
            # Save decode progress so that on a resume, skip prefill and jump to decode
            req.checkpoint_tokens = req.tokens_generated
            # Don't reset the tokens_generated, the resume will continue from here
            self._low_requeue.insert(0, req)
 
        else: # KILL_AND_RECOMPUTE
            # Reset all progress and restart from scratch
            req.tokens_generated = 0
            req.checkpoint_tokens = 0
            req.start_time = None
            req.finish_time = None
            self._low_requeue.insert(0, req)
    

    async def _admit(self, req, active: list) -> bool:
        """
        Admit a request into the active batch.
        For CAR resumed requests, skip prefill. For all others, run prefill first.
        """
        is_resuming = (
            self.strategy == self.CHECKPOINT_AND_RESUME
            and req.checkpoint_tokens > 0
        )
 
        if is_resuming:
            # Resume from checkpoint -> skip prefill entirely
            # tokens_generated already set to checkpoint value
            req.start_time = time.monotonic()
            active.append(req)
        else:
            # Fresh start -> run prefill
            await self.engine.prefill(req)
            active.append(req)
 
        return True
    

    async def _fill_slots(self, active: list, incoming_priority: str = None) -> None:
        """
        Fill available batch slots. Pull from the high-priority requeue first, low-priority requeue second, and main queue last
        If incoming_priority is high and batch is full of low requests, preempt a low request to make room.
        """
        # If a high request is waiting and batch is full of low, preempt
        if (incoming_priority == "HIGH"
                and len(active) >= self.max_batch_size):
            candidate = self._find_preemption_candidate(active)
            if candidate is not None:
                self._preempt(candidate, active)
 
        while len(active) < self.max_batch_size:
            req = None
 
            # Pull from requeues first, then main queue
            if self._high_requeue:
                req = self._high_requeue.pop(0)
            elif self._low_requeue:
                req = self._low_requeue.pop(0)
            else:
                try:
                    req = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
 
            # If incoming is high and slot just opened via preemption,
            # prioritize the high request over what we just pulled
            await self._admit(req, active)
    

    async def run(self) -> None:
        completed = 0
        active: list = []
 
        first = await self.queue.get()
        await self._admit(first, active)
        await self._fill_slots(active)
 
        while completed < self.total_requests:
            if not active:
                req = await self.queue.get()
                await self._admit(req, active)
                await self._fill_slots(active)
                continue
 
            # Decode one step
            finished = await self.engine.decode_step(active)
            self.collector.record_decode_step(batch_size=len(active))
 
            # Process finished requests
            for r in finished:
                active.remove(r)
                self.collector.record_completion(r)
                completed += 1
                if completed >= self.total_requests:
                    break
 
            if completed >= self.total_requests:
                break
 
            # Check if any high-priority requests are waiting
            # Peek at the queue without blocking
            next_priority = None
            try:
                peeked = self.queue.get_nowait()
                next_priority = peeked.priority
                # Put it back at the front
                temp = [peeked]
                while True:
                    try:
                        temp.append(self.queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                for r in temp:
                    await self.queue.put(r)
            except asyncio.QueueEmpty:
                pass
 
            # Fill freed slots, passing incoming priority for preemption check
            await self._fill_slots(active, incoming_priority=next_priority)


class DisaggregatedScheduler:
    """
    Prefill/decode disaggregated scheduler
    2 concurrent asyncio tasks share a handoff queue (_prefill_done).
    Prefill worker runs engine.prefill() independently. The decode worker
    never touches prefill. It just checks _prefill_done for ready-to-decode requests. 
    While a long prefill sleeps, decode steps for already-admitted requests continue running uninterrupted.
    """

    def __init__(
        self,
        engine: MockLLMEngine,
        queue: asyncio.Queue,
        collector: MetricsCollector,
        total_requests: int,
        max_batch_size: int = 8,
        block_manager: BlockManager = None,
    ):
        self.engine = engine
        self.queue = queue
        self.collector = collector
        self.total_requests = total_requests
        self.max_batch_size = max_batch_size
        self.bm = block_manager or BlockManager(total_blocks=10_000)
        # Handoff queue/channel between prefill and decoder workers: prefill worker producer, decode worker consumer
        # maxsize=max_batch_size provides natural backpressure when decode is saturated.
        self._prefill_done: asyncio.Queue = asyncio.Queue(maxsize=max_batch_size)
        # Owned by decode worker; prefill worker reads it only during eviction (safe: asyncio is single-threaded).
        self._active: list[Request] = []
        self.total_evictions = 0

    async def _prefill_worker(self) -> None:
        while True:
            req = await self.queue.get()

            # eviction path: only when the KV cache pool is exhausted and we need to free blocks for the prompt
            # we do LRU eviction, evicting requests that have already been prefilled and are mid-decode (not mid-prefill)
            # LRU policy picks the request whose last decode step was the longest ago
            blocks_for_prompt = self.bm.blocks_needed(tokens_generated=0, prompt_len=req.prompt_len)

            if not self.bm.can_allocate(req.request_id, 0, req.prompt_len):
                evicted_ids = self.bm.evict_until_free(blocks_for_prompt)
                self.total_evictions += len(evicted_ids)
                for evicted_id in evicted_ids:
                    # for evicted requests, its blocks are freed from the pool
                    # progress is completely reset, and it goes back into self.queue -> kill-and-recompute strategy
                    evicted_req = next(
                        (r for r in self._active if r.request_id == evicted_id), None
                    )
                    if evicted_req is not None:
                        self._active.remove(evicted_req)
                        evicted_req.tokens_generated = 0
                        evicted_req.start_time = None
                        evicted_req.finish_time = None
                        await self.queue.put(evicted_req)

            if not self.bm.can_allocate(req.request_id, 0, req.prompt_len):
                # if still not enough blocks after eviction, then we requeue and yield to avoid spinning
                await self.queue.put(req)
                await asyncio.sleep(0)
                continue

            await self.engine.prefill(req)
            self.bm.allocate(req.request_id, 0, req.prompt_len)
            await self._prefill_done.put(req)

    async def _decode_worker(self) -> None:
        completed = 0

        while completed < self.total_requests:
            # Drain _prefill_done to fill available slots
            while len(self._active) < self.max_batch_size:
                try:
                    req = self._prefill_done.get_nowait()
                    self._active.append(req)
                except asyncio.QueueEmpty:
                    break

            if not self._active:
                # No prefilled requests ready yet, so block until one arrives.
                req = await self._prefill_done.get()
                self._active.append(req)

            # Decode step for all active requests, 1 token for each request in the batch simultaneously.
            finished = await self.engine.decode_step(self._active)
            self.collector.record_decode_step(batch_size=len(self._active))

            still_active = []
            for req in self._active:
                if req not in finished:
                    # For every request that didn't finish, try to allocate the next block
                    alloc_ok = self.bm.allocate(req.request_id, req.tokens_generated, req.prompt_len)
                    if not alloc_ok:
                        # Mid-decode block allocation failure: reset and requeue
                        self.bm.free(req.request_id)
                        req.tokens_generated = 0
                        req.start_time = None
                        req.finish_time = None
                        await self.queue.put(req)
                        self.total_evictions += 1
                    else:
                        still_active.append(req)

            for r in finished:
                self.bm.free(r.request_id)
                self.collector.record_completion(r)
                completed += 1
                if completed >= self.total_requests:
                    break

            self._active = still_active

    async def run(self) -> None:
        # prefill_task runs forever until prefill_task.cancel() fires when the decode task finishes
        prefill_task = asyncio.create_task(self._prefill_worker())
        decode_task = asyncio.create_task(self._decode_worker())
        try:
            await decode_task
        finally:
            prefill_task.cancel()