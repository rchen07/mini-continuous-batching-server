"""
This is the mock LLM engine that simulates prefill and decode latency without a real GPU.
Prefill: prompt_len * prefill_cost_per_token (parallelizable, but still takes time)
Decode: one step per output token, each taking decode_cost_per_token

Distributions based on realistic LLM serving workloads:
Prompt length: log-normal, mean ~200 tokens
Output length: heavy-tailed, mean ~200 tokens, some very long
"""
import asyncio
import random
import time
import math
from dataclasses import dataclass, field
from typing import Optional

# Timing constants (in seconds)
prefill_cost_per_token = 0.00005 # 0.05ms per prompt token
decode_cost_per_token = 0.005  # 5ms per decode step (memory-bandwidth bound)

# Priority levels
HIGH = "HIGH"
LOW = "LOW"

# Request dataclass
@dataclass
class Request:
    request_id: int
    prompt_len: int
    output_len: int # ground truth, not seen by scheduler

    priority: str = LOW # high priority reqs can preempt low priority reqs mid-decode

    # Timing: set by the system as the request moves through stages
    arrival_time: float = field(default_factory=time.monotonic)
    start_time: Optional[float] = None  # when prefill begins
    finish_time: Optional[float] = None

    # Decode progress: tracks how many tokens have been generated so far
    tokens_generated: int = 0

    # Saved progress for checkpoint-and-resume strategy
    checkpoint_tokens: int = 0

    @property
    def is_finished(self) -> bool:
        return self.tokens_generated >= self.output_len

    @property
    def latency(self) -> Optional[float]:
        # End-to-end latency measurement: from the arrival -> last token
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def time_to_first_token(self) -> Optional[float]:
        # TTFT: arrival -> end of prefill (first token)
        if self.start_time is None:
            return None
        return self.start_time - self.arrival_time

    def __repr__(self):
        status = "done" if self.is_finished else f"{self.tokens_generated}/{self.output_len}"
        return f"Request(id={self.request_id}, prompt={self.prompt_len}, output={self.output_len}, status={status})"


# Request generator that produces requests with realistic distributions

class RequestGenerator:
    """
    Generates requests with:
    Prompt lengths: log-normal (mu=5.0, sigma=0.8) -> mean ~200 tokens
    Output lengths: Heavy tail via log-normal (mu=4.5, sigma=1.2)
                    This gives most requests ~100 tokens but some up to 2000+
                    This distribution breaks FIFO batching -> more evidence/reasoning to use continuous batching
    """

    def __init__(self, seed: int = 42, high_priority_fraction: float = 0.0):
        self.rng = random.Random(seed)
        self._counter = 0
        self.high_priority_fraction = high_priority_fraction

    def sample_prompt_len(self) -> int:
        raw = self.rng.lognormvariate(mu=5.0, sigma=0.8)
        return max(16, min(int(raw), 1024))

    def sample_output_len(self) -> int:
        raw = self.rng.lognormvariate(mu=4.5, sigma=1.2)
        return max(1, min(int(raw), 2048))
    
    def sample_priority(self) -> str:
        return HIGH if self.rng.random() < self.high_priority_fraction else LOW

    def generate(self, arrival_time: Optional[float] = None) -> Request:
        self._counter += 1
        return Request(
            request_id=self._counter,
            prompt_len=self.sample_prompt_len(),
            output_len=self.sample_output_len(),
            priority=self.sample_priority(),
            arrival_time=arrival_time if arrival_time is not None else time.monotonic(),
        )

    def generate_batch(self, n: int, start_time: Optional[float] = None) -> list[Request]:
        t = start_time if start_time is not None else time.monotonic()
        return [self.generate(arrival_time=t) for _ in range(n)]


# Mock LLM Engine
class MockLLMEngine:
    """
    Simulates LLM inference timing.

    prefill(request): processes all prompt tokens, sets start_time
    decode_step(requests): advances all requests by one token

    Use asyncio.sleep to simulate real wall-clock latency to make the async scheduling behavior realistic.
    """

    def __init__(self, prefill_cost: float = prefill_cost_per_token, decode_cost: float = decode_cost_per_token,
    ):
        self.prefill_cost = prefill_cost
        self.decode_cost = decode_cost
        self.total_prefill_calls = 0
        self.total_decode_steps = 0

    async def prefill(self, request: Request) -> None:
        """
        Simulate prefill for a single request.
        Prefill is compute-bound and runs in parallel for all tokens in the prompt. 
        We model this as conusming wall-clock time equal to our analytical estimate of how long prefill takes on a real GPU
        """
        request.start_time = time.monotonic()
        latency = self.prefill_cost * request.prompt_len
        await asyncio.sleep(latency)
        self.total_prefill_calls += 1

    async def decode_step(self, requests: list[Request]) -> list[Request]:
        """
        Simulate one decode step for a batch of requests.

        In a real system, all requests in the batch decode in parallel. One GPU kernel handles the whole batch. 
        Model this as a single sleep of decode_cost_per_token (independent of batch size, since
        we're memory-bandwidth bound and assume batch fits in memory).

        Returns the list of requests that finished this step.
        """
        await asyncio.sleep(self.decode_cost)
        self.total_decode_steps += 1

        finished = []
        for req in requests:
            req.tokens_generated += 1
            if req.is_finished:
                req.finish_time = time.monotonic()
                finished.append(req)

        return finished

    def reset_stats(self):
        self.total_prefill_calls = 0
        self.total_decode_steps = 0