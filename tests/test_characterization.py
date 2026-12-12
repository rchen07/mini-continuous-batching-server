"""
Characterization tests for all 6 schedulers on a zero-latency mock engine.

seed=42 values (discovered by running RequestGenerator(seed=42).generate_batch(5)):
  id=1  prompt=180  output=49   peak_blocks=15
  id=2  prompt=1024 output=20   peak_blocks=66
  id=3  prompt=67   output=177  peak_blocks=16
  id=4  prompt=282  output=167  peak_blocks=29
  id=5  prompt=382  output=547  peak_blocks=59
"""
import asyncio

from engine import MockLLMEngine, RequestGenerator
from metrics import MetricsCollector
from block_manager import BlockManager
from scheduler import (
    NoBatchingScheduler,
    StaticBatchingScheduler,
    ContinuousBatchingScheduler,
    MemoryAwareContinuousBatchingScheduler,
    PriorityPreemptiveScheduler,
    DisaggregatedScheduler,
)

# a dict passed to MockLLMEngine to disable all simulated latency, so that the tests run in ms instead of seconds
ZERO_ENGINE = dict(prefill_cost=0.0, decode_cost=0.0)

# creates an asyncio.Queue and stuffs n pre-generated requests into it before the scheduler even starts
# to control which requests exist without any real timing
def _queue_requests(gen, n):
    q = asyncio.Queue()
    for _ in range(n):
        q.put_nowait(gen.generate(arrival_time=0.0))
    return q

# wraps collector's record_completion method so that every time a request is completed, its request_id is appended to the order list
# to let us check whether the scheduler completed requests in the expected order (e.g. FIFO for NoBatchingScheduler)
def _spy_collector(collector):
    order = []
    original = collector.record_completion
    def spy(req):
        order.append(req.request_id)
        original(req)
    collector.record_completion = spy
    return order

# Runs 5 requests at a time and checks that all 5 finish
async def test_no_batching_completes_all():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 5)
    collector = MetricsCollector(scheduler_name="NoBatching", max_batch_size=1)
    scheduler = NoBatchingScheduler(engine=engine, queue=queue, collector=collector, total_requests=5)
    await scheduler.run()
    assert collector.finalize().total_requests == 5

# Same setup but attaches the spy, and it asserts that completions came out in order to prove the queue is truly FIFO
async def test_no_batching_fifo_order():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 5)
    collector = MetricsCollector(scheduler_name="NoBatching", max_batch_size=1)
    order = _spy_collector(collector)
    scheduler = NoBatchingScheduler(engine=engine, queue=queue, collector=collector, total_requests=5)
    await scheduler.run()
    assert order == [1, 2, 3, 4, 5]

# Runs 6 requests in fixed batches of 3 and verifies that batch boundaries don't lose any requests
async def test_static_batching_completes_all():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 6)
    collector = MetricsCollector(scheduler_name="StaticBatching", max_batch_size=3)
    scheduler = StaticBatchingScheduler(
        engine=engine, queue=queue, collector=collector, total_requests=6, batch_size=3
    )
    await scheduler.run()
    assert collector.finalize().total_requests == 6

# Runs 8 requests with up to 4 active at once and checks that all 8 finish, exercising the sliding-window batch logic
async def test_continuous_batching_completes_all():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 8)
    collector = MetricsCollector(scheduler_name="ContinuousBatching", max_batch_size=4)
    scheduler = ContinuousBatchingScheduler(
        engine=engine, queue=queue, collector=collector, total_requests=8, max_batch_size=4
    )
    await scheduler.run()
    assert collector.finalize().total_requests == 8

# Uses the spy to check that request 2 (output length 20) completes before request 5 (output length 547) 
# to prove that the scheduler is actually continuous and not just static batching
async def test_continuous_batching_shorter_first():
    # seed=42: id=2 output_len=20 (shortest), id=5 output_len=547 (longest)
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 5)
    collector = MetricsCollector(scheduler_name="ContinuousBatching", max_batch_size=4)
    order = _spy_collector(collector)
    scheduler = ContinuousBatchingScheduler(
        engine=engine, queue=queue, collector=collector, total_requests=5, max_batch_size=4
    )
    await scheduler.run()
    assert order.index(2) < order.index(5)

# Runs 5 requests with a 2625-block pool (generous) and checks all finish AND that the block manager recorded 0 evictions
async def test_memory_aware_no_eviction():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 5)
    bm = BlockManager(total_blocks=2625)
    collector = MetricsCollector(scheduler_name="MemoryAware", max_batch_size=8)
    scheduler = MemoryAwareContinuousBatchingScheduler(
        engine=engine, queue=queue, collector=collector, total_requests=5, block_manager=bm
    )
    await scheduler.run()
    assert collector.finalize().total_requests == 5
    assert bm.stats().eviction_count == 0

# Uses a tight 78-block pool and checks that all 3 requests still complete AND that scheduler.total_evictions >= 1
# to prove the scheduler actually preempted something under memory pressure and recovered correctly
async def test_memory_aware_eviction_occurs():
    # seed=42 first 3 requests: initial_blocks = 12, 64, 5 and peak_blocks = 15, 66, 16
    # total_blocks=78 = req2_initial(64) + req1_initial(12) + 2 slack
    #   -> both can be admitted simultaneously, but at peak req2(66)+req1(13)=79 > 78
    #   -> req2 is evicted when it needs its 66th block; re-admitted after; all 3 complete
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 3)
    bm = BlockManager(total_blocks=78)
    collector = MetricsCollector(scheduler_name="MemoryAware", max_batch_size=2)
    scheduler = MemoryAwareContinuousBatchingScheduler(
        engine=engine, queue=queue, collector=collector,
        total_requests=3, max_batch_size=2, block_manager=bm,
    )
    await asyncio.wait_for(scheduler.run(), timeout=60.0)
    assert collector.finalize().total_requests == 3
    # bm.eviction_count counts only admission-time evictions (evict_lru path);
    # mid-decode evictions (bm.free path) go to scheduler.total_evictions instead.
    assert scheduler.total_evictions >= 1

# Mixes ~50% HIGH priority requests into a 6-request run
# Checks that all 6 finish, confirming that priority-based preemption (kill and recompute) doesn't lose requests
async def test_priority_preemptive_completes_all():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42, high_priority_fraction=0.5)
    queue = _queue_requests(gen, 6)
    collector = MetricsCollector(scheduler_name="PriorityPreemptive", max_batch_size=4)
    scheduler = PriorityPreemptiveScheduler(
        engine=engine, queue=queue, collector=collector,
        total_requests=6, strategy="kill_and_recompute",
    )
    await scheduler.run()
    assert collector.finalize().total_requests == 6

# Runs 5 requests through the disaggregated scheduler and checks that all 5 finish
async def test_disaggregated_completes_all():
    engine = MockLLMEngine(**ZERO_ENGINE)
    gen = RequestGenerator(seed=42)
    queue = _queue_requests(gen, 5)
    bm = BlockManager(total_blocks=2625)
    collector = MetricsCollector(scheduler_name="Disaggregated", max_batch_size=8)
    scheduler = DisaggregatedScheduler(
        engine=engine, queue=queue, collector=collector,
        total_requests=5, block_manager=bm,
    )
    await scheduler.run()
    assert collector.finalize().total_requests == 5
