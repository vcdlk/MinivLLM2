# Scheduler Tests

## Setup

```bash
pip install pytest xxhash
```

## Run

All tests:
```bash
python3 -m pytest tests/test_scheduler.py -v
```

A specific class:
```bash
python3 -m pytest tests/test_scheduler.py::TestTokenLimitBreak -v
python3 -m pytest tests/test_scheduler.py::TestAllocationFailure -v
python3 -m pytest tests/test_scheduler.py::TestSchedulerHappyPath -v
python3 -m pytest tests/test_scheduler.py::TestChunkedPrefill -v
python3 -m pytest tests/test_scheduler.py::TestUnifiedBatch -v
python3 -m pytest tests/test_scheduler.py::TestSequenceSerialization -v
```

## What is being tested

`Scheduler.schedule()` returns a `SchedulerOutput` describing one **unified batch**.
There is no prefill/decode distinction: each sequence carries a
`num_scheduled_tokens`, and decode is simply the case where that number is 1. Tests
therefore assert on token counts and on `SchedulerOutput` fields rather than on a
phase flag.

Note `inject_running()` puts a sequence into the state a real decoding sequence is
in — prompt fully computed *and* one sampled token already appended, leaving exactly
one uncomputed token. That state, not a flag, is what makes it a decode candidate.

## Test Classes

### TestTokenLimitBreak

Guards against sequences being silently dropped when the token budget (or
sequence-count limit) is exhausted mid-loop.

Tests:
- `test_seq_count_is_correct` — only 2 sequences fit in a 2-token budget; `seq_c` must remain in `running`, and the batch must report 2 decode / 0 prefill tokens
- `test_seq_count_limit_variant` — same shape triggered by `max_num_sequences` instead of the token budget
- `test_no_sequence_is_lost` — total sequence conservation: every sequence must be in `running`, `waiting`, or the batch

### TestAllocationFailure

Guards the preemption path when `block_manager.can_allocate` fails.

Tests:
- `test_no_sequence_lost` — neither the growing sequence nor the victim may disappear
- `test_victim_is_not_the_growing_sequence` — the sequence being extended must not be its own victim; the victim lands in `waiting` with its computed progress reset
- `test_preempt_only_seq_when_allocation_impossible` — when there is no victim to free and nothing can be scheduled, the scheduler raises rather than letting `generate()` spin forever

### TestSchedulerHappyPath

Basic correctness under normal conditions.

Tests:
- `test_new_prompt_is_admitted` — a newly added prompt is scheduled whole, moved to `running`, and samples a token
- `test_all_running_seqs_scheduled_when_budget_allows` — all running sequences are scheduled, stay in `running`, and keep their relative order
- `test_token_budget_is_never_exceeded` — the sum of scheduled tokens respects `max_num_batched_tokens`

### TestChunkedPrefill

A prompt larger than the budget is split across steps.

Tests:
- `test_long_prompt_is_split_across_steps` — `num_computed_tokens` climbs monotonically to `num_prompt_tokens`, and intermediate chunks sample nothing
- `test_chunk_capped_by_long_prefill_threshold` — `long_prefill_token_threshold` bounds a single sequence's chunk
- `test_disabled_chunked_prefill_is_all_or_nothing` — with the feature off, a prompt that does not fit is not split

### TestUnifiedBatch

The behaviour the rewrite exists to produce.

Tests:
- `test_prefill_chunk_and_decode_share_one_batch` — a mid-prefill chunk and two decode tokens occupy the same batch, with the chunk absorbing the leftover budget
- `test_decode_is_scheduled_before_new_prompts` — running sequences get budget before new prompts are admitted
- `test_postprocess_folds_every_scheduled_chunk` — `postprocess` advances `num_computed_tokens` and clears `num_scheduled_tokens`
- `test_postprocess_rejects_misaligned_sampler_output` — a sampler result that does not match `sampled_seqs` is rejected instead of silently attributing tokens to the wrong sequence

### TestSequenceSerialization

Tensor parallelism ships sequences to worker ranks every step.

Tests:
- `test_worker_receives_the_scheduled_window` — the payload is the `[num_computed, +num_scheduled)` window, not the whole prompt and not just the last token
- `test_decode_window_is_the_single_new_token` — the degenerate one-token window round-trips correctly
