"""
This is the async load generator that simulates real traffic by generating requests with Poisson inter-arrival times
and pushing them into a shared asyncio.Queue that the scheduler reads from.
Poisson arrivals: time between consecutive requests is exponentially distributed with mean = 1/rate_per_sec.
It's the standard model for web traffic and matches LLM serving workloads as well.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import asyncio
import random
import time
from engine import Request, RequestGenerator
 
__all__ = ["LoadGeneratorClient"]
 
class LoadGeneratorClient:
    """
    Generates requests at a configurable average rate and pushes them into a shared queue for the scheduler to consume.

    queue: shared asyncio.Queue between client and scheduler
    rate_per_sec: avg # of requests to generate per second
    total_requests: just how many requests to generate
    seed: for reproducibility
    """

    def __init__(self, queue: asyncio.Queue, rate_per_sec: float, total_requests: int, seed: int=42):
        self.queue = queue
        self.rate_per_sec = rate_per_sec
        self.total_requests = total_requests
        self.generator = RequestGenerator(seed=seed)
        self._rng = random.Random(seed)

        # Diagnostics
        self.requests_sent: int = 0
        self.start_time: float = 0.0
    
    def _next_interarrival_delay(self) -> float:
        # Sample the wait time until the next request arrives using the Poisson distribution
        return self._rng.expovariate(self.rate_per_sec)

    async def run(self) -> None:
        """
        Generate the requests 1 by 1, sleeping between each arrival, and then pushing the request into the queue.
        Concurrently runs with the scheduler via asyncio.gather.
        The await asyncio.sleep yields control to the event loop, allowing the scheduler to keep decoding while we wait.
        """
        self.start_time = time.monotonic()

        for _ in range(self.total_requests):
            # wait for next arrival
            delay = self._next_interarrival_delay()
            await asyncio.sleep(delay)

            # Generate and enqueue the request
            req = self.generator.generate(arrival_time=time.monotonic())
            await self.queue.put(req)
            self.requests_sent += 1
    
    @property
    def actual_rate(self) -> float:
        """Actual achieved arrival rate over the run"""
        elapsed = time.monotonic() - self.start_time
        return self.requests_sent / elapsed if elapsed > 0 else 0.0