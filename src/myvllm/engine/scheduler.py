from collections import deque
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.engine.block_manager import BlockManager


class Scheduler:
    """Decides which tokens run in each engine step.

    Prefill and decode are still separate steps here (Phase A): a step is either a
    prefill batch or a decode batch, never a mix. What chunked prefill changes is
    that a prefill step no longer has to consume a whole prompt -- it consumes as
    many tokens as the token budget allows, and the rest continues in later steps.

    The state that makes this work lives on Sequence.num_computed_tokens; the
    scheduler's only job is to let it catch up with num_tokens.
    """

    def __init__(
        self,
        max_num_sequences: int,
        max_num_batched_tokens: int,
        max_cached_blocks: int,
        block_size: int,
        eos: int,
        enable_chunked_prefill: bool = True,
        long_prefill_token_threshold: int = 0,
    ):
        # block manager
        self.block_manager = BlockManager(max_cached_blocks, block_size)
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_sequences = max_num_sequences
        # When disabled the engine keeps the old all-or-nothing behaviour, which is
        # useful for A/B-ing the feature and for bisecting correctness problems.
        self.enable_chunked_prefill = enable_chunked_prefill
        # Optional per-sequence cap on prefill tokens per step. Without it one long
        # prompt can occupy the entire budget and starve everything behind it; with
        # it, several prompts make progress each step at some cost in efficiency.
        # 0 disables the cap.
        self.long_prefill_token_threshold = long_prefill_token_threshold
        # sequence queue
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.eos = eos


    def is_finished(self):
        return len(self.waiting) == 0 and len(self.running) == 0
    
    def add_sequence(self, sequence: Sequence):
        # With chunked prefill a prompt no longer needs to fit in the cache all at
        # once, but it must still be able to make progress: the cache has to hold at
        # least the blocks for one chunk. Only the impossible case is rejected here,
        # and only when chunking cannot help.
        capacity = len(self.block_manager.blocks)
        if not self.enable_chunked_prefill and sequence.num_blocks > capacity:
            raise ValueError(
                f"Sequence {sequence.seq_id} needs {sequence.num_blocks} blocks "
                f"({len(sequence)} tokens at block_size={self.block_manager.block_size}) "
                f"but the KV cache only holds {capacity}. "
                "Raise max_cached_blocks or block_size, shorten the prompt, or "
                "enable chunked prefill."
            )
        # Even chunked, the whole sequence's KV must eventually be resident, since
        # attention for the final chunk reads every earlier token.
        if sequence.num_blocks > capacity:
            raise ValueError(
                f"Sequence {sequence.seq_id} needs {sequence.num_blocks} blocks "
                f"({len(sequence)} tokens at block_size={self.block_manager.block_size}) "
                f"but the KV cache only holds {capacity}. Chunked prefill splits the "
                "compute, not the KV footprint: every token's KV must stay resident "
                "for later chunks to attend over. Raise max_cached_blocks or "
                "block_size, or shorten the prompt."
            )
        self.waiting.append(sequence)


    def _chunk_size(self, seq: Sequence, remaining_budget: int) -> int:
        """How many tokens of `seq` to compute in this step."""
        num_new_tokens = seq.num_uncomputed_tokens
        if 0 < self.long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = self.long_prefill_token_threshold
        return min(num_new_tokens, remaining_budget)


    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_sequences = []
        current_scheduled_tokens = 0
        # An empty schedule is only legitimate when this call freed blocks by
        # preempting, so the next call can make progress. See the guard below.
        preempted = False

        # Phase 1: continue in-flight prefills. A sequence whose prompt was only
        # partially computed already holds blocks and sits in `running`, but it has no
        # sampled token yet so it cannot decode -- if it were not picked up here it
        # would block the decode loop forever. Draining it first also frees its
        # blocks sooner and preserves arrival order against the waiting queue.
        #
        # schedule() has three phases, and a step is either a prefill step or a decode
        # step, never both (see the early return after phase 2):
        #   1. this loop      -- sequences in `running` that are mid-prefill
        #   2. `waiting` loop -- prompts that have not started
        #   3. `running` loop -- sequences that finished their prompt, i.e. decode
        # So skipping a decodable sequence here is not a loss: phase 3 schedules it as
        # soon as no prefill work remains. `continue` rather than `break` matters
        # because `running` interleaves the two kinds -- stopping at the first
        # decodable sequence would starve any in-flight prefill queued behind it.
        # (vLLM V1 uses `continue` in its RUNNING branch for the same reason.)
        for seq in self.running:
            if not seq.is_prefilling:
                continue
            if len(scheduled_sequences) >= self.max_num_sequences:
                break
            remaining_budget = self.max_num_batched_tokens - current_scheduled_tokens
            if remaining_budget <= 0:
                break
            num_new_tokens = self._chunk_size(seq, remaining_budget)
            if num_new_tokens <= 0:
                break
            seq.num_scheduled_tokens = num_new_tokens
            if not self.block_manager.can_allocate(seq):
                seq.num_scheduled_tokens = 0
                break
            self.block_manager.allocate(seq)
            scheduled_sequences.append(seq)
            current_scheduled_tokens += num_new_tokens

        # Phase 2: try schedule for prefilling from waiting queue if not exceeding limits
        while self.waiting and len(scheduled_sequences) < self.max_num_sequences:
            seq = self.waiting[0]
            remaining_budget = self.max_num_batched_tokens - current_scheduled_tokens
            if remaining_budget <= 0:
                break

            if self.enable_chunked_prefill:
                num_new_tokens = self._chunk_size(seq, remaining_budget)
                if num_new_tokens <= 0:
                    break
                # Publish the chunk size before asking the block manager anything:
                # both can_allocate and allocate size their work from it.
                seq.num_scheduled_tokens = num_new_tokens
                if not self.block_manager.can_allocate(seq):
                    seq.num_scheduled_tokens = 0
                    break
            else:
                # Legacy path: the prompt is scheduled whole or not at all.
                if seq.num_uncomputed_tokens > remaining_budget:
                    break
                seq.num_scheduled_tokens = seq.num_uncomputed_tokens
                if not self.block_manager.can_allocate(seq):
                    seq.num_scheduled_tokens = 0
                    break

            seq = self.waiting.popleft() # remove from waiting
            self.block_manager.allocate(seq)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            scheduled_sequences.append(seq)
            current_scheduled_tokens += seq.num_scheduled_tokens

        if scheduled_sequences:
            return scheduled_sequences, True
        
        # Phase 3: try schedule for completion from running queue. Only reached when
        # phases 1 and 2 scheduled nothing, i.e. there is no prefill work left, which
        # is what makes the `continue` in phase 1 safe.
        while self.running:
            seq = self.running.popleft()
            # A sequence still mid-prefill is not decodable: it has no sampled token,
            # so appending one would fabricate output from an incomplete prompt.
            # Reaching here means the in-flight prefill loop above could not allocate
            # blocks for it, i.e. the cache is full, so the way forward is to free
            # blocks by preempting someone else.
            if seq.is_prefilling:
                self.running.appendleft(seq)
                # Prefer a victim that is not this sequence, newest first: preempting
                # `seq` itself would drop the progress we are trying to extend and
                # could repeat forever. If it is the only running sequence there is
                # nothing to free and the prompt genuinely cannot fit, which the
                # no-progress guard below reports.
                victim = next((s for s in reversed(self.running) if s is not seq), None)
                if victim is None:
                    break
                self.preempt(victim)
                preempted = True
                break
            # use can_append to check whether we can append one more token
            if not self.block_manager.can_append(seq):
                preempted = True
                if self.running:
                    self.running.appendleft(seq)
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                if current_scheduled_tokens >= self.max_num_batched_tokens or len(scheduled_sequences) >= self.max_num_sequences:
                    self.running.appendleft(seq)
                    break
                # append one token
                self.block_manager.append(seq)
                seq.num_scheduled_tokens = 1
                scheduled_sequences.append(seq)
                current_scheduled_tokens += 1 # only one token for completion

        # re-add to running queue in the same order
        if scheduled_sequences:
            self.running.extendleft(reversed(scheduled_sequences))
        elif not preempted and (self.waiting or self.running):
            # Nothing was scheduled and nothing was preempted, so no engine state
            # changed: every later schedule() would take the same decisions and
            # LLMEngine.generate() would spin forever. Fail loudly instead.
            raise RuntimeError(
                "Scheduler made no progress: "
                f"{len(self.waiting)} waiting and {len(self.running)} running sequences, "
                f"{len(self.block_manager.free_block_ids)} of "
                f"{len(self.block_manager.blocks)} blocks free. "
                "This means either a sequence that cannot fit in the KV cache, or "
                "blocks leaked because their ref_count never returned to 0."
            )

        return scheduled_sequences, False


    def preempt(self, seq: Sequence) -> None:
        self.block_manager.deallocate(seq)
        # Drop prefill progress: the KV backing it lived in the blocks just freed, so
        # the sequence has to recompute from the start when it is rescheduled.
        seq.reset_computed()
        seq.status = SequenceStatus.WAITING
        if seq in self.running:
            self.running.remove(seq)
        self.waiting.appendleft(seq)


    # postprocess after generation to check whether sequences are finished
    # if finished, deallocate blocks
    def postprocess(self, seqs: list[Sequence], token_ids: list[int] | None) -> None:
        """Fold each sequence's scheduled chunk into its computed count.

        `token_ids` holds one entry per *sampled* sequence, not per scheduled
        sequence: intermediate prefill chunks produce no token. The two lists are
        zipped by walking the sampled ones in the same order the model runner
        selected them.
        """
        token_iter = iter(token_ids) if token_ids is not None else None

        for seq in seqs:
            num_scheduled = seq.num_scheduled_tokens
            sampled = seq.needs_sampling
            # Advance before handling the token so num_computed_tokens reflects the
            # work just done; the next schedule() can then immediately continue with
            # the following chunk.
            seq.num_computed_tokens += num_scheduled
            seq.num_scheduled_tokens = 0

            if not sampled:
                # Mid-prefill: KV was computed, no token emitted, nothing to check.
                continue

            if token_iter is None:
                continue
            token_id = next(token_iter)

            seq.append_token(token_id)
            # Check stopping conditions:
            # EOS token
            # Reached max_tokens limit (number of completion tokens)
            # Reached max_model_length limit (total sequence length including prompt)
            stop_due_to_eos = not seq.ignore_eos and token_id == self.eos
            stop_due_to_max_tokens = seq.num_completion_tokens >= seq.max_tokens
            stop_due_to_max_length = seq.max_model_length is not None and seq.num_tokens >= seq.max_model_length

            if stop_due_to_eos or stop_due_to_max_tokens or stop_due_to_max_length:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
