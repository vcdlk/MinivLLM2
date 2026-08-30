import triton 
import triton.language as tl
from myvllm.utils import get_context
import torch
import torch.nn as nn

@triton.jit
def store_kvcache_kernel(
    key_ptr, # pointer to what we want to store
    value_ptr,
    k_cache_ptr, # pointer to where we want to store
    v_cache_ptr,
    slot_mapping_ptr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr
):
    """
    Store keys and values into paged KV cache.
    Each token is mapped to a slot via slot_mapping.
    Grid layout: (num_tokens, num_kv_heads)
    Cache layout: (num_blocks, block_size, num_kv_heads, head_dim)
    """
    # thread ID, in dimension 0
    token_idx = tl.program_id(0) # each GPU thread processes one token
    # slot ID, where in cache to store this token
    slot_idx = tl.load(slot_mapping_ptr + token_idx)
    
    if slot_idx == -1:
        return
    
    # Calculate which block and position within block
    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size
    
    # Process each head
    # program_id(0) = which token
    # program_id(1) = which head
    head_idx = tl.program_id(1)
    
    # it creates a vector [0, 1, ..., head_dim-1]
    # Load key and value for this token and head
    head_offsets = tl.arange(0, head_dim)
    # Input: (num_tokens, num_kv_heads, head_dim)
    # example: input_offset = 5 * (8 * 128) + 3 * 128 + [0, 1, 2, ..., 127]
    #         = 5120 + 384 + [0, 1, 2, ..., 127]
    #         = [5504, 5505, 5506, ..., 5631]
    input_offset = (token_idx * num_kv_heads * head_dim + # skip previous tokens
                    head_idx * head_dim + # skip previous heads
                    head_offsets)

    # Cache: (num_blocks, block_size, num_kv_heads, head_dim)
    cache_offset = (block_idx * block_size * num_kv_heads * head_dim + # skip previous blocks
                   block_offset * num_kv_heads * head_dim + # skip previous positions in block
                   head_idx * head_dim + # skip previous heads
                   head_offsets) 
    
    # load key and value value floats from the pointers's memory
    key = tl.load(key_ptr + input_offset)
    value = tl.load(value_ptr + input_offset)
    
    # store into cache
    tl.store(k_cache_ptr + cache_offset, key)
    tl.store(v_cache_ptr + cache_offset, value)


def store_kvcache(
    key: torch.Tensor, 
    value: torch.Tensor, 
    k_cache: torch.Tensor, 
    v_cache: torch.Tensor, 
    slot_mapping: torch.Tensor,
    block_size: int
):
    """
    Store key-value pairs into paged cache.
    
    Args:
        key: (num_tokens, num_kv_heads, head_dim)
        value: (num_tokens, num_kv_heads, head_dim)
        k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        slot_mapping: (num_tokens,) - maps each token to a cache slot
        block_size: number of tokens per block
    """
    num_tokens, num_kv_heads, head_dim = key.shape
    
    # Make contiguous if needed
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()
    
    assert k_cache.shape == v_cache.shape, "K and V cache shapes must match"
    assert slot_mapping.numel() == num_tokens, "Slot mapping size must match number of tokens"
    
    grid = (num_tokens, num_kv_heads)
    # launch num_tokens x num_kv_heads threads
    store_kvcache_kernel[grid](
        key, # tensors are automatically converted to pointers by triton
        value,
        k_cache,
        v_cache,
        slot_mapping,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size
    )


@triton.jit
def unified_paged_attention_kernel(
    Q, O,
    k_cache_ptr,
    v_cache_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    block_tables_ptr,
    scale,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    max_num_blocks: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Attention for a unified batch: varlen Q, K/V gathered from the paged cache.

    This is the one kernel the engine needs. Each sequence contributes an arbitrary
    number of query tokens -- a 512-token prompt chunk, the tail of a prompt, or a
    single decode token -- and they can all appear in the same launch.

    The two ranges are decoupled, which is what a non-first chunk requires:
      - Q is `query_len` tokens starting at query offset `query_start_loc[seq]`
      - K/V are `seq_len` tokens gathered from the cache via the block table,
        where seq_len = (already computed tokens) + query_len

    Causality is expressed in absolute positions. A query at batch-local row `m`
    sits at absolute position `q_pos_offset + m` where
    `q_pos_offset = seq_len - query_len`, i.e. the bottom-right aligned mask, so a
    chunk attends over all previously computed tokens plus its own causal prefix.
    For a single-token row it degenerates to "attend over everything cached",
    which is exactly decode.

    Structurally this is a varlen Q tiling combined with
    `paged_attention_decode_kernel`'s per-token block-table gather.
    """
    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    seq_idx = tl.program_id(2)

    kv_head_idx = off_h // (num_heads // num_kv_heads)

    # Query range for this sequence: only the tokens computed this step.
    q_start = tl.load(query_start_loc_ptr + seq_idx)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1)
    seqlen_q = q_end - q_start

    # Key range: everything in the cache for this sequence, including this chunk.
    seqlen_k = tl.load(seq_lens_ptr + seq_idx)

    if start_m * BLOCK_M >= seqlen_q:
        return

    # Absolute position of the first query row of this sequence. Non-zero exactly
    # when earlier chunks were already computed.
    q_pos_offset = seqlen_k - seqlen_q

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)

    mask_m = offs_m < seqlen_q
    q_ptrs = Q + (q_start + offs_m[:, None]) * num_heads * head_dim + off_h * head_dim + offs_d[None, :]
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1e10
    acc = tl.zeros([BLOCK_M, head_dim], dtype=tl.float32)

    # Absolute positions of this query tile, used for the causal mask.
    q_abs = q_pos_offset + offs_m

    num_kv_blocks = tl.cdiv(seqlen_k, BLOCK_N)
    for block_n in range(num_kv_blocks):
        offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # Resolve every key token through the block table independently, so a tile
        # may straddle several (non-adjacent) physical blocks.
        logical_block = offs_n // block_size
        offs_in_block = offs_n % block_size
        in_range = (offs_n < seqlen_k) & (logical_block < max_num_blocks)
        physical_block = tl.load(
            block_tables_ptr + seq_idx * max_num_blocks + logical_block,
            mask=in_range, other=-1)
        valid = in_range & (physical_block != -1)
        # Masked lanes still take part in address arithmetic; park them on block 0
        # so every computed offset stays inside the cache.
        physical_block = tl.where(valid, physical_block, 0).to(tl.int64)

        kv_offset = (physical_block * (block_size * num_kv_heads * head_dim)
                     + offs_in_block * (num_kv_heads * head_dim)
                     + kv_head_idx * head_dim)

        # K as (head_dim, BLOCK_N) for the dot product.
        k = tl.load(k_cache_ptr + kv_offset[None, :] + offs_d[:, None],
                    mask=valid[None, :], other=0.0)

        qk = tl.dot(q, k.to(q.dtype)) * scale

        # Causal in absolute positions, plus the validity mask.
        causal = q_abs[:, None] >= offs_n[None, :]
        qk = tl.where(causal & valid[None, :], qk, -1e10)

        m_ij = tl.max(qk, axis=1)
        m_i_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])

        acc = acc * alpha[:, None]

        v = tl.load(v_cache_ptr + kv_offset[:, None] + offs_d[None, :],
                    mask=valid[:, None], other=0.0)
        acc = acc + tl.dot(p.to(v.dtype), v)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_i_new

    # A fully masked row (possible only if seqlen_k were 0) would divide by zero.
    l_i = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_i[:, None]

    o_ptrs = O + (q_start + offs_m[:, None]) * num_heads * head_dim + off_h * head_dim + offs_d[None, :]
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=mask_m[:, None])


def unified_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_query_len: int,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
) -> torch.Tensor:
    """Attention over a unified batch. Q is this step's tokens, K/V come from cache.

    Handles any per-sequence query length, so prompt chunks and decode tokens can
    share one launch. `Attention.forward` routes single-token-only batches to
    `paged_attention_decode` instead, purely because a BLOCK_M-wide Q tile would
    waste most of its lanes there -- not because this kernel would be wrong.

    Args:
        q: (total_num_tokens, num_heads, head_dim) -- this step only
        k_cache / v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        query_start_loc: (num_seqs + 1,) query offsets for this step
        seq_lens: (num_seqs,) total cached length per sequence, including this step
        block_tables: (num_seqs, max_num_blocks)
    """
    q = q.contiguous()
    output = torch.empty_like(q)

    if head_dim <= 64:
        BLOCK_M = BLOCK_N = 64
    elif head_dim <= 128:
        BLOCK_M = BLOCK_N = 32
    else:
        BLOCK_M = BLOCK_N = 16

    num_seqs = query_start_loc.shape[0] - 1
    max_num_blocks = block_tables.shape[1]

    grid = (triton.cdiv(max_query_len, BLOCK_M), num_heads, num_seqs)
    unified_paged_attention_kernel[grid](
        q, output,
        k_cache, v_cache,
        query_start_loc,
        seq_lens,
        block_tables,
        scale,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        max_num_blocks=max_num_blocks,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return output


@triton.jit
def paged_attention_decode_kernel(
    output_ptr,
    query_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    max_num_blocks: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Paged attention for a batch where every sequence has exactly one query token.
    Processes KV cache in chunks.

    Correct for any single-query row, not just "decode": the query is treated as
    sitting at position seq_len - 1 and attends over the whole cached range, which
    is equally true of a one-token prompt chunk.

    The block table is gathered per token rather than per chunk, so a chunk may
    straddle any number of blocks and no relation between BLOCK_N and block_size
    is assumed. Each lane resolves its own token independently:

        token t  ->  block_tables[batch, t // block_size], slot t % block_size
    """
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    
    # Determine which KV head this query head uses (for GQA)
    kv_head_idx = head_idx // (num_heads // num_kv_heads)
    
    # Number of cached tokens for this sequence, including this step's token
    context_len = tl.load(seq_lens_ptr + batch_idx)
    
    # Load query: (batch_size, num_heads, head_dim)
    offs_d = tl.arange(0, head_dim)
    q_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    q = tl.load(query_ptr + q_offset)
    
    # Initialize accumulators
    acc = tl.zeros([head_dim], dtype=tl.float32)
    l_i = 0.0
    m_i = -1e10
    
    # Calculate total number of chunks to process
    max_chunks = tl.cdiv(max_num_blocks * block_size, BLOCK_N)
    
    # Process all tokens in chunks
    for chunk_idx in range(max_chunks):
        # Global token index for this chunk
        token_start = chunk_idx * BLOCK_N
        
        # Only process if within valid range
        if token_start < context_len:
            # Determine which tokens in this chunk are valid
            offs_n = token_start + tl.arange(0, BLOCK_N)
            logical_block = offs_n // block_size
            # physical_block * block_size already moves the base pointer to the
            # start of the block, so what is added is the offset *within* the
            # block, not the global token index.
            offs_in_block = offs_n % block_size

            in_range = (offs_n < context_len) & (logical_block < max_num_blocks)

            # One block-table entry per token: a chunk is free to span several
            # blocks, and those blocks need not be adjacent in the cache.
            physical_block = tl.load(
                block_tables_ptr + batch_idx * max_num_blocks + logical_block,
                mask=in_range, other=-1)
            valid = in_range & (physical_block != -1)
            # Masked-out lanes still take part in the address arithmetic, so give
            # them block 0 to keep every computed offset inside the cache.
            physical_block = tl.where(valid, physical_block, 0).to(tl.int64)

            # Cache: (num_blocks, block_size, num_kv_heads, head_dim)
            kv_offset = (physical_block[None, :] * (block_size * num_kv_heads * head_dim)
                         + offs_in_block[None, :] * (num_kv_heads * head_dim)
                         + kv_head_idx * head_dim
                         + offs_d[:, None])

            # Compute attention scores for this chunk
            k = tl.load(k_cache_ptr + kv_offset, mask=valid[None, :], other=0.0)
            k = tl.cast(k, tl.float32)
            score = tl.sum(q[:, None] * k, axis=0) * scale
            qk = tl.where(valid, score, -1e10)

            # Online softmax
            m_ij = tl.max(qk)
            m_i_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_i_new)
            p = tl.exp(qk - m_i_new)

            # Rescale accumulator
            acc = acc * alpha
            l_i = l_i * alpha

            # Accumulate weighted values
            v = tl.load(v_cache_ptr + kv_offset, mask=valid[None, :], other=0.0)
            v = tl.cast(v, tl.float32)
            weight = tl.where(valid, p, 0.0)
            acc = acc + tl.sum(weight[None, :] * v, axis=1)
            l_i = l_i + tl.sum(weight)

            m_i = m_i_new
    
    # Normalize
    output = acc / l_i
    
    # Store output
    output_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    tl.store(output_ptr + output_offset, output)


def paged_attention_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int
) -> torch.Tensor:
    """
    Fast path for a batch where every sequence contributes exactly one query token.
    
    Args:
        query: (batch_size, num_heads, head_dim)
        k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        block_tables: (batch_size, max_num_blocks)
        seq_lens: (batch_size,) cached length per sequence, including this token
        scale: attention scale factor
    
    Returns:
        output: (batch_size, num_heads, head_dim)
    """
    batch_size = query.shape[0]
    max_num_blocks = block_tables.shape[1]
    
    # Make contiguous
    query = query.contiguous()
    
    output = torch.empty_like(query)
    
    # Chunk size for processing KV tokens
    BLOCK_N = 64 if head_dim <= 128 else 32
    
    grid = (batch_size, num_heads)
    
    paged_attention_decode_kernel[grid](
        output,
        query,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        scale=scale,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        max_num_blocks=max_num_blocks,
        BLOCK_N=BLOCK_N,
    )
    
    return output


class Attention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float = 1.0,
        num_kv_heads: int = None,
        block_size: int = 16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.block_size = block_size
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        # Store current k, v into cache if cache is allocated
        if k_cache.numel() > 0 and v_cache.numel() > 0 and context.slot_mapping is not None:
            # Ensure k, v are in the right shape: (num_tokens, num_kv_heads, head_dim)
            if k.dim() == 4:
                # Batched: (B, N, num_kv_heads, head_dim) -> reshape to (B*N, num_kv_heads, head_dim)
                B, N, num_kv_heads, head_dim = k.shape
                k_to_store = k.reshape(B * N, num_kv_heads, head_dim).contiguous()
                v_to_store = v.reshape(B * N, num_kv_heads, head_dim).contiguous()
            else:
                # Already in correct shape (num_tokens, num_kv_heads, head_dim)
                k_to_store = k.contiguous()
                v_to_store = v.contiguous()
            
            store_kvcache(k_to_store, v_to_store, k_cache, v_cache, context.slot_mapping, self.block_size)

        scale = self.scale / (self.head_dim ** 0.5)

        # Both branches read K/V exclusively from the paged cache, which the
        # store_kvcache above just brought up to date. That is what makes a single
        # path correct for any mix of prompt chunks and decode tokens: the K/V handed
        # to this call are only the current step's slice, never the full history.
        if context.max_query_len == 1:
            # Fast path for a batch where every sequence contributes one query token.
            # Not a phase check -- it is a launch-shape check. One query per row lets
            # a cheaper kernel (and CUDA graph capture) be used; a BLOCK_M-wide tile
            # would waste most of its lanes here.
            o = paged_attention_decode(
                q,
                k_cache,
                v_cache,
                context.block_tables,
                context.seq_lens,
                scale,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.block_size
            )
        else:
            o = unified_paged_attention(
                q, k_cache, v_cache,
                query_start_loc=context.query_start_loc,
                seq_lens=context.seq_lens,
                block_tables=context.block_tables,
                max_query_len=context.max_query_len,
                scale=scale,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                block_size=self.block_size,
            )
        # (num_tokens, num_heads, head_dim) -> (num_tokens, num_heads * head_dim)
        return o.reshape(o.shape[0], self.num_heads * self.head_dim)


if __name__ == "__main__":
    # Example usage
    layer = Attention(num_heads=8, head_dim=64).cuda()
    B, N, D = 4, 1024, 512
    q = torch.randn(B, N, D).cuda()
    k = torch.randn(B, N, D).cuda()
    v = torch.randn(B, N, D).cuda()
    layer.k_cache = torch.zeros(B, N, D).cuda()
    layer.v_cache = torch.zeros(B, N, D).cuda()
    slot_mapping = torch.arange(N).cuda()

    for _ in range(10):  # Warm-up iterations
        _ = layer(q, k, v)

    import time
    times = []
    for _ in range(100):  # Timing iterations
        torch.cuda.synchronize()
        start_time = time.time()
        output_tensor = layer(q, k, v)
        torch.cuda.synchronize()
        end_time = time.time()
        times.append(end_time - start_time)
    avg_time = sum(times) / len(times)
    print(f"Average inference time over 100 runs: {avg_time * 1000:.4f} ms")