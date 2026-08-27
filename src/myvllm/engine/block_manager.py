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
        # The kernel-level blocker for cross-sequence reuse is now gone: chunked
        # prefill introduced a paged prefill path (cu_seqlens_q != cu_seqlens_k, K/V
        # gathered through block_tables) plus absolute positions carried on the
        # context, which is exactly what a prefix-cache hit needs. Enabling reuse is
        # therefore a bookkeeping change here (keep token_ids, manage ref_count and
        # copy-on-write across sequences) rather than new kernel work. Left disabled
        # so it can be validated on its own.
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

        Called once per prefill chunk, so this must be incremental and idempotent
        with respect to blocks already held. The prefix-cache lookup only runs on
        the first chunk: that is when the whole prompt is known to be uncomputed and
        a hit can still skip work, and it keeps the hash chain a single linear walk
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
        for i in range(target_num_blocks):
            no_cache_found = False

            token_ids = seq.block(i)
            # only compute hash for full blocks, always -1 for partial blocks
            h = self.compute_hash(token_ids=token_ids, prefix_hash_value=h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            
            # if cache miss or hash collision
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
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
                block.update(h=h, token_ids=token_ids)
                if h != -1:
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

    # this is to check whether we can append tokens to this sequence
    # when that token would require allocating a new block.
    def can_append(self, seq: Sequence) -> bool:
        # Called after the new token is already counted in seq.num_tokens, so the
        # condition must match append()'s allocation branch: a fresh block is only
        # needed when that token is the first of a new block (num_tokens % size == 1).
        # At num_tokens % size == 0 the token still fits in the block the sequence
        # already holds, and append() merely finalizes its hash.
        if seq.num_tokens % self.block_size == 1:
            return len(self.free_block_ids) > 0
        return True

    # this is the actual work to append tokens to this sequence
    # this is called when the new token has been added to the seq information
    # but no block in gpu has yet allocate for it
    def append(self, seq: Sequence) -> None:
        block_tables = seq.block_table
        last_block_for_seq_id = block_tables[-1]

        # if the last block is now full, compute hash
        if seq.num_tokens % self.block_size == 0:
            h = self.compute_hash(token_ids = seq.block(seq.num_blocks - 1), prefix_hash_value = -1 if len(block_tables) == 1 else self.blocks[block_tables[-2]].hash)
            block = self.blocks[last_block_for_seq_id]
            block.update(h=h, token_ids=seq.block(seq.num_blocks - 1))
            self.hash_to_block_id[h] = block.block_id
        # if one new block is needed
        elif seq.num_tokens % self.block_size == 1:
            # Previous block should be finalized
            assert self.blocks[last_block_for_seq_id].hash != -1
            block = self._allocate_block(self.free_block_ids[0])
            block_tables.append(block.block_id)
        # else, do nothing
        else:
            assert last_block_for_seq_id in self.used_block_ids, "Last block should be allocated"
            assert self.blocks[last_block_for_seq_id].hash == -1, "Last block should be partial block with hash -1"
