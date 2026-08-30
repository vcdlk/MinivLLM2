import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from unittest.mock import MagicMock
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus


def make_scheduler(
    max_num_batched_tokens=100,
    max_num_sequences=10,
    max_cached_blocks=100,
    block_size=4,
    long_prefill_token_threshold=0,
    enable_chunked_prefill=True,
):
    return Scheduler(
        max_num_sequences=max_num_sequences,
        max_num_batched_tokens=max_num_batched_tokens,
        max_cached_blocks=max_cached_blocks,
        block_size=block_size,
        eos=0,
        enable_chunked_prefill=enable_chunked_prefill,
        long_prefill_token_threshold=long_prefill_token_threshold,
    )


def make_seq(token_ids, block_size=4):
    return Sequence(token_ids, block_size=block_size)


def inject_running(scheduler: Scheduler, *seqs: Sequence):
    """Put sequences into running in the state a real decoding sequence is in.

    That state is: the prompt is fully computed and one token has already been
    sampled and appended, so exactly one token remains uncomputed. Under a unified
    batch the scheduler never consults a phase flag -- it asks how many uncomputed
    tokens a sequence has -- so getting this state right is what makes these
    sequences decode candidates.
    """
    for seq in seqs:
        seq.status = SequenceStatus.RUNNING
        seq.num_computed_tokens = seq.num_prompt_tokens
        seq.append_token(99)
        scheduler.running.append(seq)


def all_tracked(scheduler: Scheduler, scheduled: list[Sequence]) -> set:
    """Return the set of all sequences the scheduler currently knows about."""
    return set(scheduler.running) | set(scheduler.waiting) | set(scheduled)


def mock_block_manager(scheduler: Scheduler, can_allocate=True, block_size=4):
    """Replace the block manager so scheduling decisions can be tested in isolation."""
    mock = MagicMock()
    mock.block_size = block_size
    mock.blocks = [object()] * 1000
    mock.free_block_ids = []
    if isinstance(can_allocate, list):
        mock.can_allocate.side_effect = can_allocate
    else:
        mock.can_allocate.return_value = can_allocate
    mock.allocate.return_value = None
    mock.deallocate.return_value = None
    scheduler.block_manager = mock
    return mock


class TestTokenLimitBreak:
    """
    Setup: 3 decoding sequences in running, all allocatable.
           max_num_batched_tokens=2 -> only 2 tokens fit per step.
    Expected after schedule(): seq_c is still in running, i.e. deferred, not lost.
    """

    def _run(self, scheduler: Scheduler):
        seq_a = make_seq([1, 2, 3])
        seq_b = make_seq([4, 5, 6])
        seq_c = make_seq([7, 8, 9])
        inject_running(scheduler, seq_a, seq_b, seq_c)
        mock_block_manager(scheduler)

        batch = scheduler.schedule()
        return seq_a, seq_b, seq_c, batch

    def test_seq_count_is_correct(self):
        scheduler = make_scheduler(max_num_batched_tokens=2)
        seq_a, seq_b, seq_c, batch = self._run(scheduler)

        # Every scheduled sequence contributes exactly one token -> pure decode batch.
        assert [seq.num_scheduled_tokens for seq in batch.seqs] == [1, 1]
        assert batch.num_prefill_tokens == 0
        assert batch.num_decode_tokens == 2
        assert len(batch) == 2

        assert seq_c in scheduler.running, (
            "seq_c was dropped instead of being deferred to the next step"
        )

    def test_seq_count_limit_variant(self):
        """Same shape but triggered by max_num_sequences instead of token budget."""
        scheduler = make_scheduler(max_num_sequences=2, max_num_batched_tokens=100)
        seq_a, seq_b, seq_c, batch = self._run(scheduler)

        assert len(batch) == 2
        assert seq_c in scheduler.running

    def test_no_sequence_is_lost(self):
        """Total universe of sequences must be conserved."""
        scheduler = make_scheduler(max_num_batched_tokens=2)
        seq_a, seq_b, seq_c, batch = self._run(scheduler)

        tracked = all_tracked(scheduler, batch.seqs)
        for seq in (seq_a, seq_b, seq_c):
            assert seq in tracked, f"seq {seq.seq_id} disappeared from the scheduler"


class TestAllocationFailure:
    """
    Setup: 2 decoding sequences in running, can_allocate fails for the first.
    Expected: the scheduler frees blocks by preempting, and no sequence vanishes.
    """

    def _run(self, scheduler: Scheduler):
        seq_a = make_seq([1, 2, 3])
        seq_b = make_seq([4, 5, 6])
        inject_running(scheduler, seq_a, seq_b)
        # First probe for seq_a fails; after preempting a victim it succeeds.
        mock_block_manager(scheduler, can_allocate=[False, True, True, True, True])

        batch = scheduler.schedule()
        return seq_a, seq_b, batch

    def test_no_sequence_lost(self):
        scheduler = make_scheduler()
        seq_a, seq_b, batch = self._run(scheduler)

        tracked = all_tracked(scheduler, batch.seqs)
        assert seq_a in tracked, "seq_a disappeared"
        assert seq_b in tracked, "seq_b disappeared"

    def test_victim_is_not_the_growing_sequence(self):
        """seq_a is the one being extended, so it must not be its own victim."""
        scheduler = make_scheduler()
        seq_a, seq_b, batch = self._run(scheduler)

        assert seq_a not in scheduler.waiting
        assert seq_b in scheduler.waiting
        assert seq_b.status == SequenceStatus.WAITING
        # The victim's prefill progress is dropped so it recomputes when rescheduled.
        assert seq_b.num_computed_tokens == 0

    def test_preempt_only_seq_when_allocation_impossible(self):
        """running=[seq], can_allocate always False -> no victim, no progress made."""
        scheduler = make_scheduler()
        seq = make_seq([1, 2])
        inject_running(scheduler, seq)
        mock_block_manager(scheduler, can_allocate=False)

        # Nothing scheduled and nothing preempted means the engine cannot advance,
        # which the scheduler must report rather than silently spin.
        with pytest.raises(RuntimeError, match="no progress"):
            scheduler.schedule()


class TestSchedulerHappyPath:
    def test_new_prompt_is_admitted(self):
        scheduler = make_scheduler(max_num_batched_tokens=100, max_cached_blocks=50)
        seq = make_seq([1, 2, 3, 4])
        scheduler.add_sequence(seq)

        batch = scheduler.schedule()
        assert seq in batch.seqs
        assert seq in scheduler.running
        assert seq.num_scheduled_tokens == 4
        assert batch.num_prefill_tokens == 4
        assert batch.num_decode_tokens == 0
        # The prompt completes in one chunk, so it samples a token.
        assert batch.sampled_seqs == [seq]

    def test_all_running_seqs_scheduled_when_budget_allows(self):
        scheduler = make_scheduler(max_num_batched_tokens=10)
        seq_a = make_seq([1])
        seq_b = make_seq([2])
        inject_running(scheduler, seq_a, seq_b)
        mock_block_manager(scheduler)

        batch = scheduler.schedule()
        assert len(batch) == 2
        assert batch.total_num_tokens == 2
        # Both should still be in running after schedule()
        assert seq_a in scheduler.running
        assert seq_b in scheduler.running
        # Running order must be preserved: schedule() iterates a snapshot instead of
        # rotating the deque.
        assert list(scheduler.running) == [seq_a, seq_b]

    def test_token_budget_is_never_exceeded(self):
        scheduler = make_scheduler(max_num_batched_tokens=7, max_cached_blocks=100)
        for _ in range(4):
            scheduler.add_sequence(make_seq([1, 2, 3, 4]))

        batch = scheduler.schedule()
        assert batch.total_num_tokens <= 7
        assert sum(seq.num_scheduled_tokens for seq in batch.seqs) == batch.total_num_tokens


class TestChunkedPrefill:
    def test_long_prompt_is_split_across_steps(self):
        """num_computed_tokens must climb monotonically to num_prompt_tokens."""
        scheduler = make_scheduler(max_num_batched_tokens=4, max_cached_blocks=100)
        seq = make_seq([1] * 10)
        scheduler.add_sequence(seq)

        seen = []
        for _ in range(3):
            batch = scheduler.schedule()
            assert batch.seqs == [seq]
            assert batch.total_num_tokens <= 4
            seen.append(seq.num_scheduled_tokens)
            # Intermediate chunks must not sample: a token predicted from half a
            # prompt would be garbage.
            expected_sampled = seq.num_computed_tokens + seq.num_scheduled_tokens >= 10
            assert bool(batch.sampled_seqs) == expected_sampled
            scheduler.postprocess(batch, [7] if batch.sampled_seqs else None)

        assert seen == [4, 4, 2]
        assert seq.num_computed_tokens >= seq.num_prompt_tokens

    def test_chunk_capped_by_long_prefill_threshold(self):
        scheduler = make_scheduler(
            max_num_batched_tokens=100,
            max_cached_blocks=100,
            long_prefill_token_threshold=3,
        )
        seq = make_seq([1] * 10)
        scheduler.add_sequence(seq)

        batch = scheduler.schedule()
        assert seq.num_scheduled_tokens == 3
        assert not batch.sampled_seqs

    def test_disabled_chunked_prefill_is_all_or_nothing(self):
        scheduler = make_scheduler(
            max_num_batched_tokens=4,
            max_cached_blocks=100,
            enable_chunked_prefill=False,
        )
        seq = make_seq([1] * 10)
        scheduler.add_sequence(seq)

        # The prompt does not fit in the budget and must not be split, so nothing is
        # schedulable and the scheduler reports the stall.
        with pytest.raises(RuntimeError, match="no progress"):
            scheduler.schedule()


class TestUnifiedBatch:
    def test_prefill_chunk_and_decode_share_one_batch(self):
        """The whole point of the rewrite: decode is not blocked by prefill."""
        scheduler = make_scheduler(max_num_batched_tokens=10, max_cached_blocks=100)

        decode_a = make_seq([1, 2, 3])
        decode_b = make_seq([4, 5, 6])
        inject_running(scheduler, decode_a, decode_b)

        # A sequence part-way through its prompt, still in running.
        mid_prefill = make_seq([1] * 16)
        mid_prefill.status = SequenceStatus.RUNNING
        mid_prefill.num_computed_tokens = 4
        scheduler.running.append(mid_prefill)

        mock_block_manager(scheduler)
        batch = scheduler.schedule()

        assert set(batch.seqs) == {decode_a, decode_b, mid_prefill}
        assert decode_a.num_scheduled_tokens == 1
        assert decode_b.num_scheduled_tokens == 1
        # Remaining budget after the two decode tokens goes to the prompt chunk.
        assert mid_prefill.num_scheduled_tokens == 8
        assert batch.total_num_tokens == 10
        assert batch.num_decode_tokens == 2
        assert batch.num_prefill_tokens == 8
        # The chunk stops short of the prompt's end, so only the decoders sample.
        assert set(batch.sampled_seqs) == {decode_a, decode_b}

    def test_decode_is_scheduled_before_new_prompts(self):
        scheduler = make_scheduler(max_num_batched_tokens=3, max_cached_blocks=100)
        decode = make_seq([1, 2, 3])
        inject_running(scheduler, decode)
        waiting = make_seq([1] * 8)
        scheduler.add_sequence(waiting)

        batch = scheduler.schedule()
        assert decode in batch.seqs
        assert decode.num_scheduled_tokens == 1
        # The new prompt gets only the leftover budget.
        assert waiting.num_scheduled_tokens == 2
        assert batch.total_num_tokens == 3

    def test_postprocess_folds_every_scheduled_chunk(self):
        scheduler = make_scheduler(max_num_batched_tokens=100, max_cached_blocks=100)
        seq = make_seq([1, 2, 3, 4])
        scheduler.add_sequence(seq)

        batch = scheduler.schedule()
        scheduler.postprocess(batch, [42])

        assert seq.num_scheduled_tokens == 0
        assert seq.num_computed_tokens == 4
        assert seq.token_ids[-1] == 42

    def test_postprocess_rejects_misaligned_sampler_output(self):
        scheduler = make_scheduler(max_num_batched_tokens=100, max_cached_blocks=100)
        scheduler.add_sequence(make_seq([1, 2, 3, 4]))
        batch = scheduler.schedule()

        with pytest.raises(ValueError, match="sampled sequences"):
            scheduler.postprocess(batch, [1, 2])


class TestSequenceSerialization:
    """Tensor parallelism ships sequences to workers every step."""

    def test_worker_receives_the_scheduled_window(self):
        import pickle

        seq = make_seq(list(range(10)))
        seq.num_computed_tokens = 4
        seq.num_scheduled_tokens = 3
        seq.block_table = [0, 1, 2]

        restored = pickle.loads(pickle.dumps(seq))

        assert restored.seq_id == seq.seq_id
        assert restored.num_computed_tokens == 4
        assert restored.num_scheduled_tokens == 3
        # The window, not the whole prompt and not just the last token.
        assert restored.scheduled_token_ids == [4, 5, 6]
        assert restored.block_table == [0, 1, 2]

    def test_decode_window_is_the_single_new_token(self):
        import pickle

        seq = make_seq([1, 2, 3])
        seq.num_computed_tokens = 3
        seq.append_token(9)
        seq.num_scheduled_tokens = 1

        restored = pickle.loads(pickle.dumps(seq))
        assert restored.scheduled_token_ids == [9]
        assert restored.num_tokens == 4
