from dataclasses import dataclass 
import torch 


@dataclass
class Context:
    """Per-step metadata shared between ModelRunner and the layers.

    The prefill fields describe a *chunk*, not necessarily a whole prompt. The
    distinction that makes chunked prefill work is between the query range and the
    key range:

      - cu_seqlens_q covers only the tokens computed in this step
      - cu_seqlens_k covers every token whose KV lives in the paged cache,
        i.e. previously-computed chunks plus this one

    When they differ, attention must read K/V through block_tables instead of from
    the tensors passed into this forward pass. `is_chunked_prefill` is the flag for
    exactly that.
    """
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # Absolute position of every token in this step, precomputed once by
    # ModelRunner. Previously each decoder layer rebuilt this from cu_seqlens_q,
    # which both forced a device->host sync per layer and hardcoded "positions
    # start at 0" -- wrong for any chunk after the first.
    positions: torch.Tensor | None = None
    # Rows of the hidden-state tensor that should be projected to logits. Only
    # sequences finishing their prompt in this step appear here, so intermediate
    # prefill chunks correctly produce no tokens.
    logits_indices: torch.Tensor | None = None
    # True when at least one sequence in this prefill batch carries KV from an
    # earlier step, meaning K/V must be gathered from the paged cache.
    is_chunked_prefill: bool = False

_context = Context()

def get_context() -> Context:
    return _context

def reset_context():
    global _context
    _context = Context()

def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    positions=None,
    logits_indices=None,
    is_chunked_prefill=False,
):
    global _context
    _context = Context(
        is_prefill,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        slot_mapping,
        context_lens,
        block_tables,
        positions,
        logits_indices,
        is_chunked_prefill,
    )
