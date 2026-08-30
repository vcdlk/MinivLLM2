from dataclasses import dataclass
import torch


@dataclass
class Context:
    """Per-step batch metadata shared between ModelRunner and the layers.

    Field names follow vLLM V1's attention metadata. There is deliberately no
    prefill/decode flag: a step is described purely by how many query tokens each
    sequence contributes, so one set of fields covers prompt chunks, decode tokens,
    and any mixture of the two.

    The distinction that makes chunked prefill work is between the query range and
    the key range:

      - `query_start_loc` bounds only the tokens computed in this step
      - `seq_lens` gives, per sequence, every token whose KV lives in the paged
        cache (previously-computed chunks plus this one)

    K/V are therefore always gathered from the cache through `block_tables`, never
    read from the tensors passed into the forward pass.

    `max_query_len` is the one scalar the execution path keys on, and it is a
    derived quantity rather than a phase: when it equals 1 every sequence in the
    batch contributes a single token, which is the shape a CUDA-graph-captured
    decode kernel expects.
    """

    # (num_seqs + 1,) int32. Cumulative query offsets for this step's tokens.
    query_start_loc: torch.Tensor | None = None
    # (num_seqs,) int32. Cached length per sequence, including this step's tokens.
    seq_lens: torch.Tensor | None = None
    # Longest per-sequence query length in this batch. 1 <=> pure decode batch.
    max_query_len: int = 0
    # Longest per-sequence cached length in this batch.
    max_seq_len: int = 0
    # (total_num_tokens,) int64. Where each token's KV is written in the cache.
    slot_mapping: torch.Tensor | None = None
    # (num_seqs, max_num_blocks) int32. -1 marks padding.
    block_tables: torch.Tensor | None = None
    # (total_num_tokens,) int64. Absolute position of each token, so RoPE stays
    # correct across chunk boundaries. Precomputed once here rather than rebuilt
    # inside every decoder layer, which used to cost a device->host sync per layer.
    positions: torch.Tensor | None = None
    # Rows of the hidden-state tensor to project to logits, one per sequence that
    # produces a token this step. Intermediate prefill chunks are absent, which is
    # what lets a long prompt be split without emitting bogus tokens.
    logits_indices: torch.Tensor | None = None


_context = Context()


def get_context() -> Context:
    return _context


def reset_context():
    global _context
    _context = Context()


def set_context(
    *,
    query_start_loc: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    max_query_len: int = 0,
    max_seq_len: int = 0,
    slot_mapping: torch.Tensor | None = None,
    block_tables: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    logits_indices: torch.Tensor | None = None,
):
    """Install this step's metadata.

    Keyword-only on purpose: the previous version forwarded positional arguments
    into `Context(...)`, so adding or reordering a field silently mis-assigned
    every field after it.
    """
    global _context
    _context = Context(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        slot_mapping=slot_mapping,
        block_tables=block_tables,
        positions=positions,
        logits_indices=logits_indices,
    )
