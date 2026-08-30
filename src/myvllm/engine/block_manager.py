import xxhash
import numpy as np
from collections import deque

from myvllm.engine.sequence import Sequence

class Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.hash = -1 
        self.ref_count = 0
        self.token_ids = []


    def update(self, h: int, token_ids: list[int]):
        self.hash = h 
        self.token_ids = token_ids

    def reset(self):
        self.hash = -1
        # reset() is only reached via BlockManager._allocate_block, which takes the
        # block off the free list on behalf of exactly one sequence. Allocation is
        # therefore the first reference: leaving this at 0 makes the matching
        # deallocate() drive ref_count to -1, so the block is never freed.
        self.ref_count = 1
        self.token_ids = []

class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        # block_size: number of tokens per block
        self.block_size: int = block_size
        # list of all blocks
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # hash to block id: this is for prefix caching
        self.hash_to_block_id: dict[int, int] = {}
        # free block ids
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # used block ids
        self.used_block_ids: set[int] = set()

    # given token_ids, compute the hash value
    # use prefix_hash_value to compute the hash in a context-sensitive way
    def compute_hash(self, token_ids: list[int], prefix_hash_value: int) -> int:
        h = xxhash.xxh64()
        if prefix_hash_value != -1:
            h.update(prefix_hash_value.to_bytes(8, 'little'))
        h.update(np.array(token_ids, dtype=np.int32).tobytes())
        return h.intdigest()

    # move this block to used list
    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0, "Block is already allocated"
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int) -> None:
        assert self.blocks[block_id].ref_count == 0, "Block is still in use"
        block = self.blocks[block_id]
        # Clearing token_ids deliberately keeps the prefix cache scoped to blocks that
        # are still referenced: a freed block can no longer match in allocate(), so a
        # cache hit never spans a finished sequence.
        #
        # The kernel-level blocker for cross-sequence reuse is now gone: the unified
        # attention path gathers K/V through block_tables and carries absolute
        # positions on the context, which is exactly what a prefix-cache hit needs.
        # Enabling reuse is therefore a bookkeeping change here (keep token_ids,
        # manage ref_count and copy-on-write across sequences) rather than new kernel
        # work. Left disabled so it can be validated on its own.
        block.token_ids = []
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # whether we can allocate a block for this sequence
    def can_allocate(self, seq: Sequence) -> bool:
        """Whether the blocks for this sequence's *scheduled chunk* are available.

        Under chunked prefill only the tokens scheduled for this step need backing
        storage, so the requirement is the incremental block count rather than the
        whole sequence. A long prompt can therefore start streaming through the
        engine even when the KV cache could never hold all of it at once.
        """
        return len(self.free_block_ids) >= self.num_blocks_to_allocate(seq)

    def num_blocks_to_allocate(self, seq: Sequence) -> int:
        """New blocks required to cover computed + scheduled tokens."""
        # A partially filled trailing block is already owned by the sequence, so
        # only blocks past the end of the current table count as new.
        return max(0, seq.num_blocks_for_scheduled - len(seq.block_table))

    def allocate(self, seq: Sequence) -> None:
        """Grow the sequence's block table to cover its scheduled chunk.

        This is the single allocation entry point for every kind of scheduled work.
        A decode step is just `num_scheduled_tokens == 1`, for which
        `num_blocks_for_scheduled` equals `ceil(num_tokens / block_size)` -- exactly
        what the old `append()` computed -- so no separate decode path is needed.

        Called once per chunk, so this must be incremental and idempotent with
        respect to blocks already held. The prefix-cache lookup only runs on the
        first chunk: that is when the whole prompt is known to be uncomputed and a
        hit can still skip work, and it keeps the hash chain a single linear walk
        instead of something that has to be resumed across steps (the same reason
        vLLM does its lookup on the WAITING path only).
        """
        target_num_blocks = seq.num_blocks_for_scheduled
        first_chunk = not seq.block_table

        if first_chunk:
            self._allocate_with_prefix_cache(seq, target_num_blocks)
            return

        # Later chunks: the trailing block may be partial and simply grow into, so
        # it needs its contents refreshed rather than reallocating.
        self._finalize_trailing_block(seq)
        while len(seq.block_table) < target_num_blocks:
            block = self._allocate_block(self.free_block_ids[0])
            seq.block_table.append(block.block_id)
            self._finalize_trailing_block(seq)

    def _finalize_trailing_block(self, seq: Sequence) -> None:
        """Record token_ids/hash for the last block once it is full.

        Hashes are only meaningful for complete blocks, so a block that a chunk
        boundary left half-written stays at hash -1 until a later chunk fills it.
        """
        if not seq.block_table:
            return
        block_idx = len(seq.block_table) - 1
        filled = seq.num_computed_tokens + seq.num_scheduled_tokens - block_idx * self.block_size
        if filled < self.block_size:
            # Still partial: nothing stable to hash yet.
            return
        token_ids = seq.token_ids[block_idx * self.block_size:(block_idx + 1) * self.block_size]
        if len(token_ids) < self.block_size:
            return
        prefix_hash = -1 if block_idx == 0 else self.blocks[seq.block_table[block_idx - 1]].hash
        h = self.compute_hash(token_ids=token_ids, prefix_hash_value=prefix_hash)
        block = self.blocks[seq.block_table[block_idx]]
        block.update(h=h, token_ids=token_ids)
        self.hash_to_block_id[h] = block.block_id

    def _allocate_with_prefix_cache(self, seq: Sequence, target_num_blocks: int) -> None:
        h = -1
        # Tokens whose KV will exist in the cache once this step's forward pass runs.
        # A chunk boundary can land mid-block, and such a block must not be hashed:
        # `seq.block(i)` happily returns a full block slice for it (the prompt does
        # continue past the chunk), which would publish a hash for KV that was never
        # written and let a later sequence "hit" it.
        covered_tokens = seq.num_computed_tokens + seq.num_scheduled_tokens
        for i in range(target_num_blocks):
            no_cache_found = False

            token_ids = seq.block(i)
            is_complete = (i + 1) * self.block_size <= covered_tokens
            # only compute hash for full, fully-computed blocks; -1 otherwise
            h = (
                self.compute_hash(token_ids=token_ids, prefix_hash_value=h)
                if len(token_ids) == self.block_size and is_complete
                else -1
            )
            block_id = self.hash_to_block_id.get(h, -1)

            # if cache miss or hash collision
            if h == -1 or block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                no_cache_found = True

            if not no_cache_found:
                # update sequence information
                seq.num_cached_tokens += self.block_size # which == len(token_ids)
                # update block information, considering the edge case that the block is not allocated yet but with hash code
                if block_id not in self.used_block_ids:
                    # Unreachable while _deallocate_block clears token_ids: a freed
                    # block has token_ids == [] and fails the match above. Kept for
                    # when cross-sequence reuse is enabled.
                    block = self._allocate_block(block_id)
                else:
                    # update block information
                    block = self.blocks[self.hash_to_block_id[h]]
                    block.ref_count += 1
            else:
                # cache miss
                block = self._allocate_block(self.free_block_ids[0])
                if h != -1:
                    block.update(h=h, token_ids=token_ids)
                    self.hash_to_block_id[h] = block.block_id
            seq.block_table.append(block.block_id)
        
    def deallocate(self, seq: Sequence) -> None:
        # update block information
        for block_id in seq.block_table:
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        # update sequence information
        seq.block_table = []
        seq.num_cached_tokens = 0

    # NOTE: can_append()/append() used to sit here as the decode-only counterparts of
    # can_allocate()/allocate(). They are gone: under a unified batch decode is a
    # one-token chunk, so it flows through the same pair above. That also retires the
    # `num_tokens % block_size == 1` off-by-one that the old pair had to agree on.
