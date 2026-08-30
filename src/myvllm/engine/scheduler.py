from collections import deque
from dataclasses import dataclass, field

from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.engine.block_manager import BlockManager


@dataclass
class SchedulerOutput:
    """The flat batch specification for a single engine step.

    This replaces the old `(list[Sequence], is_prefill)` tuple. There is no phase
    flag because there is no phase: how much work a sequence does this step is
    carried entirely by `seq.num_scheduled_tokens`, and "decode" is just the case
    where that number happens to be 1.

    `sampled_seqs` is the single source of truth for output alignment. The sampler
    emits one token per entry, in this exact order, and both the temperature tensor
    and `postprocess` are built from this list -- previously each site re-derived
    the order by filtering on `needs_sampling`, so any divergence silently produced
    tokens on the wrong sequence.
    """

    # Sequences in the batch. The order here is the row order in the forward pass.
    seqs: list[Sequence] = field(default_factory=list)
    # Sequences that finish their scheduled work this step and therefore produce a
    # token. Intermediate prefill chunks are absent: they compute KV and nothing else.
    sampled_seqs: list[Sequence] = field(default_factory=list)
    # sum(seq.num_scheduled_tokens for seq in seqs), cached because postprocess()
    # zeroes num_scheduled_tokens.
    total_num_tokens: int = 0
    # Metrics only. A step may contain both; that is the whole point of a unified batch.
    num_prefill_tokens: int = 0
    num_decode_tokens: int = 0

    def __bool__(self) -> bool:
        return bool(self.seqs)

    def __len__(self) -> int:
        return len(self.seqs)


class Scheduler:
    """Decides how many tokens each sequence computes in the next step.

    Prefill and decode are *not* distinguished. Every scheduled sequence gets a
    token count, and a single step freely mixes a long prompt's chunk with the
    single decode tokens of sequences already generating -- the same unified-batch
    model vLLM V1 uses. Two consequences worth stating explicitly:

      - decode is never blocked by prefill, so inter-token latency stays flat even
        while a long prompt streams through in chunks;
      - the token budget actually gets filled, since decode tokens top up whatever
        the prefill chunks leave unused.

    All of this rests on one piece of state, `Sequence.num_computed_tokens`. The
    scheduler's only job is to let it catch up with `num_tokens`.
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
        # When disabled a prompt is still scheduled all-or-nothing, which is useful
        # for A/B-ing the feature and for bisecting correctness problems. Note this
        # only changes how big a chunk may be -- the batch stays unified either way,
        # so there is no second code path.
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
        # attention for the final chunk reads every earlier token. Chunking splits
        # the compute, not the memory footprint.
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

    def _num_new_tokens(self, seq: Sequence, remaining_budget: int) -> int:
        """How many tokens of `seq` to compute in this step.

        Uniform across prefill and decode: a decoding sequence has exactly one
        uncomputed token, so this returns 1 without needing to know that.
        """
        num_new_tokens = seq.num_uncomputed_tokens
        if not self.enable_chunked_prefill and num_new_tokens > remaining_budget:
            # All-or-nothing mode: refuse to split.
            return 0
        if 0 < self.long_prefill_token_threshold < num_new_tokens:
            num_new_tokens = self.long_prefill_token_threshold
        return min(num_new_tokens, remaining_budget)

    def _pick_victim(self, protected: set[int]) -> Sequence | None:
        """Newest running sequence that is safe to preempt, or None.

        Newest-first because it has the least accumulated work to lose. Sequences
        already placed in this step's batch are protected: preempting one would
        free the very blocks the batch is about to write into, and preempting the
        sequence we are currently trying to grow would drop the progress that the
        preemption is meant to extend (and could loop forever).
        """
        for seq in reversed(self.running):
            if seq.seq_id not in protected:
                return seq
        return None

    def schedule(self) -> SchedulerOutput:
        scheduled: list[Sequence] = []
        num_scheduled_tokens = 0
        # Sequences this call evicted. An empty schedule is only legitimate when it
        # freed blocks this way, so the next call can make progress (see the guard at
        # the end), and they must not be re-admitted below.
        preempted_seq_ids: set[int] = set()

        # Pass 1: sequences already admitted to the engine, in arrival order.
        # Both in-flight prefill chunks and decode tokens come from here, handled by
        # the same three lines -- that unification is the point of the rewrite.
        #
        # Iterate over a snapshot: preempting a victim mutates self.running.
        for seq in list(self.running):
            if seq.status is not SequenceStatus.RUNNING:
                # Preempted as a victim earlier in this very loop.
                continue
            if len(scheduled) >= self.max_num_sequences:
                break
            remaining_budget = self.max_num_batched_tokens - num_scheduled_tokens
            if remaining_budget <= 0:
                break
            num_new_tokens = self._num_new_tokens(seq, remaining_budget)
            if num_new_tokens <= 0:
                # Budget cannot fit even one token for this sequence; a later one
                # would fare no better.
                break

            # Publish the chunk size before asking the block manager anything: both
            # can_allocate() and allocate() size their work from it.
            seq.num_scheduled_tokens = num_new_tokens
            protected = {s.seq_id for s in scheduled}
            protected.add(seq.seq_id)
            allocatable = self.block_manager.can_allocate(seq)
            while not allocatable:
                victim = self._pick_victim(protected)
                if victim is None:
                    break
                self.preempt(victim)
                preempted_seq_ids.add(victim.seq_id)
                allocatable = self.block_manager.can_allocate(seq)
            if not allocatable:
                # Cache is full and nothing can be freed. Leave the sequence in
                # running untouched so it is retried once blocks come back.
                seq.num_scheduled_tokens = 0
                break

            self.block_manager.allocate(seq)
            scheduled.append(seq)
            num_scheduled_tokens += num_new_tokens

        # Pass 2: admit new prompts with whatever budget is left. Deliberately does
        # not preempt: evicting a sequence that is already generating in order to
        # start a new one trades finished work for unfinished work.
        while self.waiting and len(scheduled) < self.max_num_sequences:
            remaining_budget = self.max_num_batched_tokens - num_scheduled_tokens
            if remaining_budget <= 0:
                break
            seq = self.waiting[0]
            if seq.seq_id in preempted_seq_ids:
                # Evicted moments ago in pass 1. Re-admitting it here would hand back
                # the blocks the eviction just reclaimed and make the whole exercise
                # a no-op -- worse, it discarded its computed tokens on the way out.
                # It is at the head of a FIFO queue, so nothing behind it may jump it.
                break
            num_new_tokens = self._num_new_tokens(seq, remaining_budget)
            if num_new_tokens <= 0:
                break
            seq.num_scheduled_tokens = num_new_tokens
            if not self.block_manager.can_allocate(seq):
                seq.num_scheduled_tokens = 0
                break

            self.waiting.popleft()
            self.block_manager.allocate(seq)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            scheduled.append(seq)
            num_scheduled_tokens += num_new_tokens

        if not scheduled and not preempted_seq_ids and (self.waiting or self.running):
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

        # A sequence whose prompt was already fully computed before this step can
        # only be contributing decode tokens; everything else is prefill. Split for
        # metrics only -- nothing downstream branches on it.
        num_decode_tokens = sum(
            seq.num_scheduled_tokens
            for seq in scheduled
            if seq.num_computed_tokens >= seq.num_prompt_tokens
        )
        return SchedulerOutput(
            seqs=scheduled,
            sampled_seqs=[seq for seq in scheduled if seq.needs_sampling],
            total_num_tokens=num_scheduled_tokens,
            num_prefill_tokens=num_scheduled_tokens - num_decode_tokens,
            num_decode_tokens=num_decode_tokens,
        )

    def preempt(self, seq: Sequence) -> None:
        self.block_manager.deallocate(seq)
        # Drop prefill progress: the KV backing it lived in the blocks just freed, so
        # the sequence has to recompute from the start when it is rescheduled.
        seq.reset_computed()
        seq.status = SequenceStatus.WAITING
        if seq in self.running:
            self.running.remove(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, batch: SchedulerOutput, token_ids: list[int] | None) -> None:
        """Fold the batch's work into sequence state and apply stopping conditions.

        `token_ids` lines up with `batch.sampled_seqs`, one token each, and is None
        on worker ranks (only rank 0 samples).
        """
        # Advance first, for every scheduled sequence, so num_computed_tokens
        # reflects the work just done and the next schedule() can continue straight
        # into the following chunk.
        for seq in batch.seqs:
            seq.num_computed_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

        if token_ids is None:
            return
        if len(token_ids) != len(batch.sampled_seqs):
            raise ValueError(
                f"Sampler returned {len(token_ids)} tokens for "
                f"{len(batch.sampled_seqs)} sampled sequences. The logits_indices "
                "built by ModelRunner.prepare_inputs must match "
                "SchedulerOutput.sampled_seqs exactly."
            )

        for seq, token_id in zip(batch.sampled_seqs, token_ids):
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
