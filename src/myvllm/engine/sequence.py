from enum import Enum, auto
import math
from itertools import count 
from myvllm.sampling_parameters import SamplingParams
from copy import copy


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    counter = count()

    def __init__(self, token_ids: list[int], block_size: int = 256, sampling_params = SamplingParams()):
        self.block_size = block_size # number of tokens per block
        # record sequence id
        self.seq_id = next(Sequence.counter)
        # status
        self.status = SequenceStatus.WAITING
        # token ids, need copy so that it is a new list, won't be affected by outside changes
        self.token_ids = copy(token_ids)
        # last token
        self.last_token = self.token_ids[-1] if self.token_ids else None
        # num_tokens, num_prompt_tokens
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(self.token_ids)
        # num_cached_tokens = 0
        self.num_cached_tokens = 0
        # How many tokens of this sequence already have their KV written to the
        # paged cache. This is the single counter that makes chunked prefill work:
        # the scheduler's only job is to let num_computed_tokens catch up with
        # num_tokens, one chunk at a time. Prefix cache hits start it above 0,
        # and decode is just the special case of advancing it by 1.
        self.num_computed_tokens = 0
        # Tokens the scheduler handed to the model in the current step. Set by
        # Scheduler.schedule(), consumed by ModelRunner.prepare_* to slice the
        # right token window, then folded into num_computed_tokens.
        self.num_scheduled_tokens = 0
        # Only set on worker ranks, by __setstate__. Rank 0 owns the full token list
        # and slices it on demand; workers receive just this step's window, so they
        # must never index `token_ids` by absolute position. Access both cases
        # through the `scheduled_token_ids` property.
        self._scheduled_token_ids: list[int] | None = None
        # block_table
        self.block_table = []
        # sampling_params' related things
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.max_model_length = sampling_params.max_model_length

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, idx):
        return self.token_ids[idx]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        return int(math.ceil(self.num_cached_tokens / self.block_size))

    @property
    def num_uncomputed_tokens(self):
        """Tokens still waiting for a forward pass."""
        return self.num_tokens - self.num_computed_tokens

    @property
    def is_prefilling(self):
        """True while the prompt is not fully computed yet.

        Note this stays True for the *last* prefill chunk as well: at that point
        num_computed_tokens has not been advanced yet, so the sequence is still
        mid-prefill. It flips to False only after the scheduler folds the chunk
        into num_computed_tokens.
        """
        return self.num_computed_tokens < self.num_prompt_tokens

    @property
    def needs_sampling(self):
        """Whether the current step produces a token for this sequence.

        Only the chunk that consumes the tail of the sequence yields logits.
        Intermediate prefill chunks compute KV and nothing else, which is what
        lets a long prompt be split without emitting bogus tokens. Decode always
        satisfies this because it schedules exactly the one remaining token.
        """
        return self.num_computed_tokens + self.num_scheduled_tokens >= self.num_tokens

    @property
    def num_blocks(self):
        return int(math.ceil(self.num_tokens / self.block_size))

    @property
    def num_computed_blocks(self):
        """Blocks fully or partially backing the already-computed tokens."""
        return int(math.ceil(self.num_computed_tokens / self.block_size))

    @property
    def num_blocks_for_scheduled(self):
        """Blocks needed to hold computed tokens plus the scheduled chunk."""
        total = self.num_computed_tokens + self.num_scheduled_tokens
        return int(math.ceil(total / self.block_size))

    @property
    def scheduled_token_ids(self) -> list[int]:
        """The token window this step computes: [num_computed, +num_scheduled).

        The only sanctioned way for ModelRunner to obtain input ids. On rank 0 this
        slices the full token list; on worker ranks it returns the window shipped
        over shared memory, where absolute indexing into `token_ids` would be wrong.
        """
        if self._scheduled_token_ids is not None:
            return self._scheduled_token_ids
        start = self.num_computed_tokens
        return self.token_ids[start:start + self.num_scheduled_tokens]

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - max(self.num_blocks - 1, 0) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks, f"Block index {i} out of range [0, {self.num_blocks})"
        if i == self.num_blocks - 1:
            return self.token_ids[-self.last_block_num_tokens:]
        else:
            start_idx = i * self.block_size
            end_idx = start_idx + self.block_size
            return self.token_ids[start_idx : end_idx]

    def reset_computed(self):
        """Drop all prefill progress so the sequence recomputes from scratch.

        Called on preemption. Keeping partially-computed KV would require pinning
        the blocks that back it, which is exactly the memory the preemption is
        trying to reclaim, so the cheap and always-correct choice is to recompute.
        """
        self.num_computed_tokens = 0
        self.num_scheduled_tokens = 0

    def append_token(self, token_id):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1 

    # Serialization for tensor parallelism: rank-0 ships the scheduled sequences to
    # worker ranks through shared memory every step, so this must carry exactly the
    # fields ModelRunner.prepare_inputs reads -- and nothing more, since this is on
    # the per-step critical path.
    #
    # The payload is the *scheduled window*, not the token list. The old scheme
    # ("prefill ships everything, decode ships one token", selected by
    # num_completion_tokens == 0) cannot work under a unified batch: the window now
    # starts at num_computed_tokens, and a worker holding a one-element token_ids
    # list would slice an empty window and silently drop the sequence's input.
    # Shipping the window also bounds the message by the token budget instead of by
    # the longest prompt.
    def __getstate__(self):
        return (
            self.seq_id,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_computed_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            self.scheduled_token_ids,
        )

    def __setstate__(self, state):
        (
            self.seq_id,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_computed_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            self._scheduled_token_ids,
        ) = state
        # Workers never see the full history, only this step's window. Anything that
        # needs absolute indexing must go through scheduled_token_ids.
        self.token_ids = self._scheduled_token_ids
        self.last_token = self.token_ids[-1] if self.token_ids else None
