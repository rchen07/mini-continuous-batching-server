# Mini Continuous Batching Server

An LLM inference serving system built from scratch that implements and benchmarks three scheduling strategies (sequential, static batching, and continuous batching), then validates the theory against a real A100 running vLLM/Llama-2-7B.

## What it does

**Scheduler implementations** (`scheduler.py`):
- `NoBatchingScheduler` — processes one request at a time, fully sequential
- `StaticBatchingScheduler` — accumulates N requests and runs them until all finish, demonstrating the convoy effect
- `ContinuousBatchingScheduler` — keeps a full running batch and swaps in new requests as slots open
- `MemoryAwareContinuousBatchingScheduler` — adds a PagedAttention-style block manager with LRU eviction

**Mock engine** (`engine.py`): Simulates realistic prefill and decode latency using log-normal prompt length and heavy-tailed output distributions, without requiring a real GPU.

**Block manager** (`block_manager.py`): PagedAttention-style fixed pool of physical KV cache blocks with LRU eviction, block-level allocation tracking, and utilization snapshots.

**Benchmarking** (`benchmark.py`, `experiments.py`): Poisson arrival client, full metrics pipeline (TTFT, TPOT, P50/P99 latency, throughput), and sweep experiments varying arrival rate and batch size.

## Key results

**Convoy effect under load**: Under an 8x arrival rate increase, continuous batching P99 latency grew only 184ms while static batching P99 nearly doubled because the convoy effect compounds superlinearly with load.

**KV cache utilization cliff** (`kv_utilization_cliff.png`): Identified a utilization cliff at 108–117% fill ratio where P99 latency doubles, confirming that memory pressure is the primary driver of preemption decisions in production systems.

**Priority preemption** (`priority_tradeoff.png`): With high-priority fraction between 10–50%, P99 stayed flat under both kill-and-recompute and checkpoint-and-resume strategies.

**vLLM validation**: Ran vLLM with Llama-2-7B on an A100. 777 tokens/sec at batch size 16 vs 49 tokens/sec single-threaded, 76% prefix cache hit rate on repeated prompts, scheduler logs confirming the continuous batching loop matches the toy implementation.

![KV Utilization Cliff](kv_utilization_cliff.png)
![Priority Tradeoff](priority_tradeoff.png)

## Structure

```
scheduler.py          # All 4 scheduler implementations
engine.py             # Mock LLM engine with realistic latency distributions
block_manager.py      # PagedAttention-style KV cache block manager
metrics.py            # MetricsCollector: TTFT, TPOT, P50/P99, throughput
benchmark.py          # Single benchmark runner
experiments.py        # Sweep experiments: vary rate, vary batch size
client.py             # Poisson arrival load generator
kv_experiment.py      # KV cache utilization cliff experiments
priority_experiment.py # Priority preemption experiments
vllm.ipynb            # vLLM validation on real A100
```

## Running

```bash
pip install torch asyncio

# Run the three-scheduler comparison
python benchmark.py

# Sweep experiments (vary arrival rate and batch size)
python experiments.py

# KV cache utilization experiments
python kv_experiment.py

# Priority preemption experiments
python priority_experiment.py
```
