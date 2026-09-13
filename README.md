# Mini Continuous Batching Server

An LLM inference serving system built from scratch that implements and benchmarks scheduling strategies (sequential, static batching, continuous batching, memory-aware continuous batching, priority preemption, and prefill/decode disaggregation), then validates the theory against a real A100 running vLLM/Llama-2-7B.

## What it does

**Scheduler implementations** (`scheduler.py`):
- `NoBatchingScheduler` — processes one request at a time, fully sequential
- `StaticBatchingScheduler` — accumulates N requests and runs them until all finish, demonstrating the convoy effect
- `ContinuousBatchingScheduler` — keeps a full running batch and swaps in new requests as slots open
- `MemoryAwareContinuousBatchingScheduler` — adds a PagedAttention-style block manager with LRU eviction
- `PriorityPreemptiveScheduler` — priority-based preemption with kill-and-recompute or checkpoint-and-resume
- `DisaggregatedScheduler` — separates prefill and decode into concurrent asyncio workers with a handoff queue

**Mock engine** (`engine.py`): Simulates realistic prefill and decode latency using log-normal prompt length and heavy-tailed output distributions, without requiring a real GPU.

**Block manager** (`block_manager.py`): PagedAttention-style fixed pool of physical KV cache blocks with LRU eviction, block-level allocation tracking, and utilization snapshots.

**Benchmarking** (`benchmark.py`, `experiments.py`): Poisson arrival client, full metrics pipeline (TTFT, TPOT, P50/P99 latency, throughput), and sweep experiments varying arrival rate and batch size.

**HTTP serving layer** (`server.py`): FastAPI app exposing `POST /requests`, `GET /requests/{id}`, and `GET /health`. The scheduler runs as a background asyncio task. Request state is polled directly from the mutable `Request` dataclass without callbacks.

**Containerization**: Dockerfile using `python:3.12-slim` (no GPU deps). The layer order is optimized for cache efficiency during development.

**Kubernetes**: 3-replica Deployment with liveness/readiness probes, a NodePort Service, and a ConfigMap externalizing `MAX_BATCH_SIZE` and `TOTAL_BLOCKS`. I validated the K8s self-healing control loop by verifying that K8s would automatically start a replacement pod moments after one of the 3 running pods was forcibly killed.

**Prefill/decode disaggregation** (`DisaggregatedScheduler`): prefill and decode run as separate concurrent asyncio tasks sharing a bounded handoff queue. This eliminates the interference between compute-bound prefill and memory-bandwidth-bound decode that exists in mixed schedulers.

## Key results

**Convoy effect under load**: Under an 8x arrival rate increase, continuous batching P99 latency grew only 184ms while static batching P99 nearly doubled because the convoy effect compounds superlinearly with load.

**KV cache utilization cliff** (`kv_utilization_cliff.png`): Identified a utilization cliff at 108–117% fill ratio where P99 latency doubles, confirming that memory pressure is the primary driver of preemption decisions in production systems.

**Priority preemption** (`priority_tradeoff.png`): With high-priority fraction between 10–50%, P99 stayed flat under both kill-and-recompute and checkpoint-and-resume strategies.

**vLLM validation**: Ran vLLM with Llama-2-7B on an A100. 777 tokens/sec at batch size 16 vs 49 tokens/sec single-threaded, 76% prefix cache hit rate on repeated prompts, scheduler logs confirming the continuous batching loop matches the toy implementation.

![KV Utilization Cliff](experiments/kv_utilization_cliff.png)
![Priority Tradeoff](experiments/priority_tradeoff.png)

## Structure

```
server.py             # FastAPI HTTP server wrapping the scheduler
scheduler.py          # All scheduler implementations
engine.py             # Mock LLM engine with realistic latency distributions
block_manager.py      # PagedAttention-style KV cache block manager
metrics.py            # MetricsCollector: TTFT, TPOT, P50/P99, throughput
Dockerfile            # Containerization (python:3.12-slim, no GPU deps)
k8s/                  # Kubernetes manifests (Deployment, Service, ConfigMap)
experiments/
  benchmark.py        # Single benchmark runner
  experiments.py      # Sweep experiments: vary rate, vary batch size
  client.py           # Poisson arrival load generator
  kv_experiment.py    # KV cache utilization cliff experiments
  priority_experiment.py  # Priority preemption experiments
notebooks/
  vllm.ipynb          # vLLM validation on real A100
```

## Running

```bash
pip install fastapi uvicorn

# Start the HTTP server
uvicorn server:app --reload

# Run the three-scheduler comparison
python experiments/benchmark.py

# Sweep experiments (vary arrival rate and batch size)
python experiments/experiments.py

# KV cache utilization experiments
python experiments/kv_experiment.py

# Priority preemption experiments
python experiments/priority_experiment.py
```
