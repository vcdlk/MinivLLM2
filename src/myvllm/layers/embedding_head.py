import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
import os
import tempfile

from myvllm.utils import get_context, reset_context, set_context


# vocabparallelembedding
# shard over the number of vocab, not the embedding size

class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.tp_size = dist.get_world_size()
        self.tp_rank = dist.get_rank()

        # keep the original num_embeddings
        self.num_embeddings = num_embeddings
        # pad to make it divisible by tp_size
        self.padded_num_embeddings = (num_embeddings + self.tp_size - 1) // self.tp_size * self.tp_size
        # this is the num_embeddings per partition in this current GPU
        self.num_embeddings_per_partition = self.padded_num_embeddings // self.tp_size
        self.embedding_dim = embedding_dim

        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weights: torch.Tensor):
        param_data = param.data

        offset = self.tp_rank * self.num_embeddings_per_partition
        shard_size = self.num_embeddings_per_partition

        # calculate how much of the original vocab falls in this partition
        actual_start = min(offset, self.num_embeddings)
        actual_end = min(offset + shard_size, self.num_embeddings)
        actual_size = max(0, actual_end - actual_start)

        if actual_size > 0:
            # load the actual weights
            sharded_weights = loaded_weights.narrow(0, actual_start, actual_size)
            param_data[:actual_size].copy_(sharded_weights)

        # pad the rest with zeros if needed
        if actual_size < shard_size:
            param_data[actual_size:].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # mask for tokens in this partition's range and within original vocab size
        mask = (x >= self.tp_rank * self.num_embeddings_per_partition) & \
               (x < (self.tp_rank + 1) * self.num_embeddings_per_partition) & \
               (x < self.num_embeddings)
        x = mask * (x - self.tp_rank * self.num_embeddings_per_partition)
        output = F.embedding(x, self.weight)

        if dist.get_world_size() > 1:
            # need to mask again, otherwise the embedding for the out-of-range ids will be the embedding of id 0
            output = mask.unsqueeze(1) * output
            dist.all_reduce(output, op=dist.ReduceOp.SUM)
        return output

# weight tying with embedding layer
class ParallelLMHead(VocabParallelEmbedding):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)

    # x: [batch_size, seq_len, hidden_size]
    # weight: [vocab_size_per_partition, hidden_size]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.is_prefill:
            # Project only the rows that actually need a token sampled. Under
            # chunked prefill that is *not* every sequence's last row: a sequence
            # whose prompt is only partially computed must produce no token at all,
            # otherwise it would emit a prediction made from an incomplete prompt.
            #
            # ModelRunner supplies logits_indices for exactly the sequences finishing
            # their prompt this step. The cu_seqlens_q[1:] - 1 form is kept as the
            # fallback for one-shot prefill, where every sequence completes and the
            # two are equivalent.
            if context.logits_indices is not None:
                x = x[context.logits_indices].contiguous()
            else:
                # cu_seqlens_q = [0, 5, 8, 12]
                # last_indices = [5, 8, 12] - 1 = [4, 7, 11]
                last_token = context.cu_seqlens_q[1:] - 1  # exclude the first element which is 0
                x = x[last_token].contiguous()

        # logits: [batch_size, seq_len, vocab_size_per_partition]
        # F.linear automatically transpose the weight
        logits = torch.nn.functional.linear(x, self.weight)
        if self.tp_size > 1:
            # prepare for all_gather only for GPU 0 which is the main GPU
            all_logits = [torch.empty(logits.size(), device=logits.device) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            # dist.gather collects the logits from all GPUs to GPU 0
            dist.gather(logits, gather_list=all_logits, dst=0)
            # concatenate
            if self.tp_rank == 0:
                # [batch_size, seq_len, padded_vocab_size]
                logits = torch.cat(all_logits, dim=-1)
                # trim to original vocab size
                logits = logits[..., :self.num_embeddings]

        return logits


if __name__ == "__main__":
    """Small end-to-end example for the embedding and LM head layers.

    Run on one process:
        uv run python src/myvllm/layers/embedding_head.py

    Run with two GPUs to see vocabulary sharding:
        uv run torchrun --nproc_per_node=2 src/myvllm/layers/embedding_head.py
    """
    # These layers read the tensor-parallel rank and world size during
    # construction, so even the single-process example needs a process group.
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)

    standalone_init_file = None
    if not dist.is_initialized():
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            # torchrun supplies RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT.
            dist.init_process_group(backend=backend)
        else:
            # A file rendezvous avoids requiring a fixed TCP port for the
            # ordinary one-process example.
            fd, standalone_init_file = tempfile.mkstemp(
                prefix="myvllm-embedding-head-",
            )
            os.close(fd)
            dist.init_process_group(
                backend=backend,
                init_method=f"file://{standalone_init_file}",
                rank=0,
                world_size=1,
            )

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # A tiny deterministic vocabulary makes every lookup easy to inspect.
    # Token i owns row i in this full checkpoint-style weight matrix.
    vocab_size = 8
    hidden_size = 4
    full_weight = torch.arange(
        vocab_size * hidden_size,
        dtype=torch.float32,
        device=device,
    ).reshape(vocab_size, hidden_size)

    embedding = VocabParallelEmbedding(vocab_size, hidden_size).to(device)
    embedding.weight_loader(embedding.weight, full_weight)

    # Weight tying: input embedding and output LM head share one Parameter.
    lm_head = ParallelLMHead(vocab_size, hidden_size).to(device)
    lm_head.weight = embedding.weight

    token_ids = torch.tensor([0, 3, 5, 7], dtype=torch.long, device=device)
    hidden_states = embedding(token_ids)

    shard_start = rank * embedding.num_embeddings_per_partition
    shard_end = min(
        shard_start + embedding.num_embeddings_per_partition,
        vocab_size,
    )
    print(
        f"[rank {rank}/{world_size}] local vocabulary: "
        f"[{shard_start}, {shard_end}), weight shape={tuple(embedding.weight.shape)}"
    )

    if rank == 0:
        print("\nInput token ids:")
        print(token_ids.cpu())
        print("\nEmbedding output (the selected rows of full_weight):")
        print(hidden_states.cpu())

    # Decode mode: every input row represents one active sequence, so the LM
    # head computes logits for every row.
    reset_context()
    decode_logits = lm_head(hidden_states)
    if rank == 0:
        expected_decode_logits = F.linear(hidden_states, full_weight)
        print("\nDecode logits shape:", tuple(decode_logits.shape))
        print("Decode matches full F.linear:", torch.allclose(
            decode_logits,
            expected_decode_logits,
        ))
        print("Predicted token ids:", decode_logits.argmax(dim=-1).cpu())

    # Prefill mode: the flattened tensor represents two variable-length
    # sequences, [0:2) and [2:4). Only positions 1 and 3 are sent through the
    # expensive vocabulary projection.
    cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    set_context(is_prefill=True, cu_seqlens_q=cu_seqlens_q)
    prefill_logits = lm_head(hidden_states)
    if rank == 0:
        last_indices = cu_seqlens_q[1:] - 1
        expected_prefill_logits = F.linear(
            hidden_states[last_indices],
            full_weight,
        )
        print("\nPrefill sequence boundaries:", cu_seqlens_q.cpu())
        print("Selected last-token indices:", last_indices.cpu())
        print("Prefill logits shape:", tuple(prefill_logits.shape))
        print("Prefill matches full F.linear:", torch.allclose(
            prefill_logits,
            expected_prefill_logits,
        ))

    reset_context()
    dist.destroy_process_group()
    if standalone_init_file is not None and os.path.exists(standalone_init_file):
        os.unlink(standalone_init_file)
