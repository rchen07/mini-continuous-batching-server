"""
PagedAttention style block manager that acts as the memory layer of the toy server.
Manages a fixed pool of physical KV cache blocks. 
Every block holds BLOCK_SIZE tokens worth of KV cache.
The core responsibilities are to:
    Allocate blocks to requests as they generate tokens
    Free blocks when requests complete
    Track block usage per request to decide when to evict
    Implement LRU eviction when the pool is exhausted
"""

from __future__ import annotations
 
import time
from dataclasses import dataclass, field
from typing import Optional
from collections import OrderedDict
 
__all__ = [
    "BlockManager",
    "BlockManagerStats",
    "BLOCK_SIZE",
]

# Number of tokens per physical block, vLLM default is 16
BLOCK_SIZE = 16

# Block manager state snapshot
@dataclass
class BlockManagerStats:
    total_blocks: int
    free_blocks: int
    used_blocks: int
    num_active_requests: int
    eviction_count: int
    utilization_pct: int

    def __str__(self):
        return (
            f"BlockManagerStats("
            f"total={self.total_blocks}, "
            f"free={self.free_blocks}, "
            f"used={self.used_blocks}, "
            f"util={self.utilization_pct:.1f}%, "
            f"evictions={self.eviction_count})"
        )

class BlockManager:
    """
    Manages a fixed pool of physical KV cache blocks.
    In PagedAttention, blocks are allocated incrementally on-demand as the sequence grows, 
    not pre-allocated as a contiguous chunk.
    When all the physical KV cache blocks in the fixed pool have been allocated, LRU selects
    the request that generated its last token least recently and frees all of its blocks.
    The evicted request is returned to the caller for requeueing (preemption approach that vLLM uses).
    """

    def __init__(self, total_blocks: int):
        self.total_blocks = total_blocks
        self._free_blocks = total_blocks

        # Maps request_id to number of blocks currently allocated
        self._allocations: dict[int, int] = {}

        # LRU tracker to map request_id to timestamp of last decode step
        # Maintain insertion order with an ordered dict
        self._lru: OrderedDict[int, float] = OrderedDict()

        # Eviction counter
        self.eviction_count = 0
    
    def blocks_needed(self, tokens_generated: int, prompt_len: int) -> int:
        # Computes how many total blocks a request neds given its current length
        # Unit of allocation is blocks, where 1 block = 16 tokens
        # Blocks needed = ceiling of total_tokens / BLOCK_SIZE
        total_tokens = prompt_len + tokens_generated
        return max(1, (total_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE)

    def can_allocate(self, request_id: int, tokens_generated: int, prompt_len: int) -> bool:
        """
        Computes how many blocks the request needs and how many it already has to determine
        whether the rest of the free pool can cover the difference
        """
        needed = self.blocks_needed(tokens_generated, prompt_len)
        current = self._allocations.get(request_id, 0)
        additional_needed = max(0, needed - current)
        return additional_needed <= self._free_blocks
    
    def allocate(self, request_id: int, tokens_generated: int, prompt_len: int) -> bool:
        """
        Allocates blocks for a request up to its current sequence length.
        Called during prefill and each decode step.
        Return bool for whether the allocation succeeded
        """
        needed = self.blocks_needed(tokens_generated, prompt_len)
        current = self._allocations.get(request_id, 0)
        additional = needed - current

        if additional <= 0:
            self._touch(request_id)
            return True

        if additional > self._free_blocks:
            return False
        
        # Allocate the new blocks
        self._allocations[request_id] = needed
        self._free_blocks -= additional
        self._touch(request_id)
        return True
    
    def free(self, request_id: int) -> None:
        # Frees all blocks held by a completed or evicted request
        if request_id in self._allocations:
            self._free_blocks += self._allocations.pop(request_id)
        if request_id in self._lru:
            del self._lru[request_id]
    
    def evict_lru(self) -> Optional[int]:
        """
        Evicts the LRU request and returns the evicted request_id or None if nothing to evict
        vLLM looks at blocks w/ a reference count = 0 and evicts the LRU block
        """
        if not self._lru:
            return None
        
        # LRU is first item in the OrderedDict
        lru_request_id, _ = next(iter(self._lru.items()))
        self.free(lru_request_id)
        self.eviction_count += 1
        return lru_request_id

    def evict_until_free(self, blocks_needed: int) -> list[int]:
        # Keeps evicting requests until we have enough free blocks. Returns a list of evicted req IDs for requeuing.
        evicted = []
        while self._free_blocks < blocks_needed and self._lru:
            evicted_lru = self.evict_lru()
            if evicted_lru is not None:
                evicted.append(evicted_lru)
        return evicted

    # Stats
    def stats(self) -> BlockManagerStats:
        used = self.total_blocks - self._free_blocks
        return BlockManagerStats(
            total_blocks=self.total_blocks,
            free_blocks=self._free_blocks,
            used_blocks=used,
            num_active_requests=len(self._allocations),
            eviction_count=self.eviction_count,
            utilization_pct=100.0 * used / self.total_blocks,
        )
    
    @property
    def utilization(self) -> float:
        # Current block pool utilization
        return (self.total_blocks - self._free_blocks) / self.total_blocks
 
    @property
    def free_blocks(self) -> int:
        return self._free_blocks
 
    def reset_stats(self) -> None:
        self.eviction_count = 0
    
    # Helper
    def _touch(self, request_id: int) -> None:
        # Update LRU timestamp for a request
        self._lru[request_id] = time.monotonic()
        self._lru.move_to_end(request_id)
 