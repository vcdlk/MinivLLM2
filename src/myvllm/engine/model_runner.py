import math
import torch
import pickle
import torch.distributed as dist
from pathlib import Path
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.models.llama import LlamaForCausalLM
from myvllm.layers.sampler import SamplerLayer
from myvllm.engine.sequence import Sequence
from myvllm.engine.scheduler import SchedulerOutput
from myvllm.utils import *

class ModelRunner:
    def __init__(self, config: dict, rank: int, event: Event | list[Event]):
        self.config = config
        self.event = event

        # set distributed config
        self.block_size = config['block_size']
        self.world_size = config['world_size']
        self.enforce_eager = config.get('enforce_eager', False)

        self.rank = rank
        dist.init_process_group('nccl', "tcp://localhost:12345", world_size=config['world_size'], rank=rank)
        torch.cuda.set_device(rank)

        # set model
        path_str = self.config['model_name_or_path']
        model_name = Path(path_str).name
        match model_name:
            case 'Qwen3-0.6B':
                self.model = Qwen3ForCausalLM(
                    vocab_size=config['vocab_size'],
                    hidden_size=config['hidden_size'],
                    num_heads=config['num_heads'],
                    head_dim=config['head_dim'],
                    scale=config['scale'],
                    num_kv_heads=config['num_kv_heads'],
                    rms_norm_epsilon=config['rms_norm_epsilon'],
                    qkv_bias=config['qkv_bias'],
                    base=config['base'],
                    max_position=config['max_position'],
                    intermediate_size=config['intermediate_size'],
                    ffn_bias=config['ffn_bias'],
                    num_layers=config['num_layers'],
                    tie_word_embeddings=config['tie_word_embeddings'],
                    block_size=self.block_size,
                )
            case 'Llama-3.2-1B-Instruct':
                self.model = LlamaForCausalLM(
                    vocab_size=config['vocab_size'],
                    hidden_size=config['hidden_size'],
                    head_dim=config['head_dim'],
                    num_qo_heads=config['num_qo_heads'],
                    num_kv_heads=config['num_kv_heads'],
                    has_attn_bias=config['has_attn_bias'],
                    rms_norm_epsilon=config['rms_norm_epsilon'],
                    rope_base=config['rope_base'],
                    max_position_embeddings=config['max_position_embeddings'],
                    intermediate_size=config['intermediate_size'],
                    ffn_bias=config['ffn_bias'],
                    num_layers=config['num_layers'],
                    block_size=self.block_size,
                    tie_word_embeddings=config['tie_word_embeddings'],
                )
            case _:
                raise Exception(f"Unsupported model: {config['model_name_or_path']}")

        # Load weights in GPU (model moved to GPU before loading weights)
        self.model = self.model.cuda(rank)

        # Load pretrained weights if model_name_or_path is provided
        if config.get('model_name_or_path'):
            from myvllm.utils.loader import load_weights_from_checkpoint
            load_weights_from_checkpoint(self.model, config['model_name_or_path'])

        # Load weights in CPU (move the model to GPU after loading weights)
        # self.model = self.model.cuda(rank)

        self.sampler = SamplerLayer()

        # Store default dtype before it's needed in allocate_kv_cache
        self.default_dtype = torch.get_default_dtype()

        # Debug flag for first decode step
        self._first_decode = False

        # warm up model so that we know peak memory usage
        self.warmup_model()
        # allocate kv cache
        self.allocate_kv_cache()
        # capture cuda graph for decoding
        if not self.enforce_eager:
            self.capture_cudagraph()

        torch.set_default_device(f'cuda:{rank}')
        torch.set_default_dtype(self.default_dtype)

        # IMPORTANT: Set up shared memory and barrier AFTER all model initialization
        # This ensures both ranks complete warmup/allocation before rank 1 enters its event loop
        if self.world_size > 1:
            # Synchronize before setting up shared memory
            dist.barrier()
            if self.rank == 0:
                # Try to clean up existing shared memory first
                try:
                    old_shm = SharedMemory(name='myvllm')
                    old_shm.close()
                    old_shm.unlink()
                except FileNotFoundError:
                    pass  # Doesn't exist, which is fine
                self.shm = SharedMemory(name='myvllm', create=True, size=2**20)
                # Barrier to ensure rank 1 waits until shared memory is created
                dist.barrier()
            else:
                # Wait for rank 0 to create shared memory
                dist.barrier()
                self.shm = SharedMemory(name='myvllm')
                # Don't call self.loop() here - let the spawning code handle it
                # Otherwise we'll be stuck in an infinite loop during __init__

    # only use read when rank != 0
    def read_shm(self):
        assert self.world_size > 1 and self.rank != 0, "read_shm can only be called when world_size > 1 and rank != 0"
        self.event.wait()
        n = int.from_bytes(self.shm.buf[:4], 'little') # read length
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    # only use write when rank == 0
    def write_shm(self, method_name: str, args: tuple):
        assert self.world_size > 1 and self.rank == 0, "write_shm can only be called when world_size > 1 and rank == 0"
        # encode the length first
        # Flatten: (method_name, args) where args is a tuple -> (method_name, *args)
        data = pickle.dumps((method_name, *args))
        n = len(data)
        self.shm.buf[:4] = n.to_bytes(4, 'little')
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    # close shared memory, destroy process group, delete graphs
    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs
            del self.graph_vars
        torch.cuda.synchronize()
        # Check if process group exists before destroying
        if dist.is_initialized():
            dist.destroy_process_group()
    
    # wait to read method and args from shared memory
    # execute the method with args
    # write results back to shared memory
    def loop(self):
        assert self.world_size > 1 and self.rank != 0, "loop can only be called when world_size > 1 and rank != 0"
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args) # Unpack args when calling
            if method_name == 'exit':
                self.exit()
                break

    # will be called by both rank == 0 and rank != 0
    # given method name and args from shared memory
    # execute the method and return results
    def call(self, method_name: str, *args: dict):
        if self.world_size > 1 and self.rank == 0: # will be called in main engine
            self.write_shm(method_name, args)
        method = getattr(self, method_name, None)
        if method:
            return method(*args)
        raise ValueError(f"Unknown method: {method_name}")

    def _install_kv_cache(self, num_blocks: int) -> torch.Tensor | None:
        """Allocate a paged KV cache of `num_blocks` and bind it to every attention layer.

        One giant pool split into blocks is the core of paged attention. Returns the
        backing tensor so the caller controls its lifetime; `num_blocks == 0` detaches
        the cache instead, releasing it once the caller drops its reference.
        """
        num_layers = self.config['num_layers']
        num_kv_heads = self.config['num_kv_heads'] // self.world_size
        head_dim = self.config['head_dim'] if 'head_dim' in self.config else self.config['hidden_size'] // self.config['num_heads']

        if num_blocks == 0:
            detached = torch.tensor([], device=f'cuda:{self.rank}')
            for module in self.model.modules():
                if hasattr(module, 'k_cache') and hasattr(module, 'v_cache'):
                    module.k_cache = detached
                    module.v_cache = detached
            return None

        # IMPORTANT: Use zeros() instead of empty() to avoid garbage values
        cache = torch.zeros(
            2, num_layers, num_blocks, self.block_size, num_kv_heads, head_dim,
            device=f'cuda:{self.rank}',
        )
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, 'k_cache') and hasattr(module, 'v_cache'):
                module.k_cache = cache[0, layer_id]
                module.v_cache = cache[1, layer_id]
                layer_id += 1
        return cache

    # cleanup memory
    # compute max number of sequence based on max token and max model length
    # run a full-width batch to warm up the model and observe peak memory
    # clear memory
    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_tokens = self.config['max_num_batched_tokens']
        max_model_length = self.config['max_model_length']
        batch_size = max(1, max_tokens // max_model_length)
        seqs = [Sequence(token_ids=[0]*max_model_length, block_size=self.config['block_size']) for _ in range(batch_size)]
        # prepare_inputs reads num_scheduled_tokens, which the scheduler normally
        # sets. Warmup builds sequences directly, so it has to schedule them itself:
        # the whole prompt in one chunk, matching the heaviest real prefill step.
        #
        # Warmup never touches the block manager, so hand out synthetic block tables.
        # They must not overlap: attention reads K/V back out of the cache through
        # them, so two sequences sharing a block would read each other's keys.
        blocks_per_seq = math.ceil(max_model_length / self.block_size)
        for i, seq in enumerate(seqs):
            seq.num_scheduled_tokens = len(seq)
            seq.block_table = list(range(i * blocks_per_seq, (i + 1) * blocks_per_seq))

        # The unified attention path always gathers K/V from the paged cache, so a
        # forward pass is impossible without one -- and the real cache cannot be sized
        # until this pass reports its peak memory. Stand up a throwaway cache just big
        # enough for this batch; it is freed before allocate_kv_cache() runs, and the
        # few blocks it occupied only make that sizing slightly more conservative.
        warmup_cache = self._install_kv_cache(batch_size * blocks_per_seq)
        try:
            num_tokens = sum(seq.num_scheduled_tokens for seq in seqs)
            self.run(SchedulerOutput(
                seqs=seqs,
                sampled_seqs=list(seqs),
                total_num_tokens=num_tokens,
                num_prefill_tokens=num_tokens,
            ))
        finally:
            self._install_kv_cache(0)
            del warmup_cache
        torch.cuda.empty_cache()

    # allocate kv cache memory blocks for model
    def allocate_kv_cache(self):
        # find all available memory
        free_mem, total_mem = torch.cuda.mem_get_info()
        total_free_mem = free_mem * self.config['gpu_memory_utilization']
        peak_mem_usage = torch.cuda.memory_stats()['allocated_bytes.all.peak']
        current_mem_usage = torch.cuda.memory_stats()['allocated_bytes.all.current']
        # reserve some room for peak memory usage during model execution
        available_mem = total_free_mem - (peak_mem_usage - current_mem_usage)
        
        # find parameters to compute kv cache size
        num_layers = self.config['num_layers']
        num_kv_heads = self.config['num_kv_heads'] // self.world_size
        head_dim = self.config['head_dim'] if 'head_dim' in self.config else self.config['hidden_size'] // self.config['num_heads']

        # check whether the current free memory can hold at least one block
        # compute the actual byte required of each block
        block_bytes = self.block_size * 2 * num_layers * num_kv_heads * head_dim * self.default_dtype.itemsize
        num_available_kv_blocks = int(available_mem // block_bytes)
        assert num_available_kv_blocks >= 1, f'Not enough memory to hold at least one block of KV cache on rank {self.rank}'
        
        # Synchronize max_cached_blocks across all ranks.
        # Each rank independently computed num_available_kv_blocks from its own
        # free GPU memory. Ranks may differ slightly: rank-0 carries extra overhead
        # (NCCL buffers, process-group state) so it often has less free memory than
        # workers. Without sync, the scheduler (which runs only on rank-0) would use
        # rank-0's local value and could allocate more blocks than some rank can hold,
        # causing an OOM on that rank during KV cache writes.
        if self.world_size > 1:
            print(f"[Rank {self.rank}] Local max_cached_blocks: {num_available_kv_blocks}")
            per_rank_max_blocks_tensor = torch.tensor(
                num_available_kv_blocks,
                dtype=torch.long,
                device=f'cuda:{self.rank}'
            )
            # all_reduce with MIN: every rank learns the most conservative limit,
            # i.e. the block count that even the most memory-constrained rank can serve.
            # This single agreed-upon value is then stored in config so the Scheduler
            # (initialized afterwards on rank-0) never allocates more blocks than any
            # rank can physically hold.
            dist.all_reduce(per_rank_max_blocks_tensor, op=dist.ReduceOp.MIN)
            self.config['max_cached_blocks'] = per_rank_max_blocks_tensor.item()
        else:
            # Single GPU: no cross-rank sync needed; use the local value directly.
            self.config['max_cached_blocks'] = num_available_kv_blocks
        if self.rank == 0:
            print(f"[Rank 0] Global max_cached_blocks (min): {self.config['max_cached_blocks']}")

        # Keep a reference on the runner: the layers hold views into this tensor, so
        # dropping it here would free the whole pool out from under them.
        self.kv_cache = self._install_kv_cache(self.config['max_cached_blocks'])

    # Build the metadata for one unified batch.
    #
    # There is a single input path because there is a single kind of batch: every
    # sequence contributes `num_scheduled_tokens` query tokens, whether that is a
    # 4096-token prompt chunk or one decode token, and a step freely mixes both.
    #
    # The essential split is query range vs. key range:
    #
    #   query_start_loc = [0, 3, 5, 9]
    #                     │  │  │  │
    #                     │  │  │  └─ end of seq3's chunk (row 9)
    #                     │  │  └──── end of seq2's chunk (row 5)
    #                     │  └─────── end of seq1's chunk (row 3)
    #                     └────────── start (row 0)
    #
    # bounds only *this step's* tokens, while seq_lens[i] counts every token of
    # sequence i whose KV is resident. K/V are therefore always gathered from the
    # paged cache through block_tables, never taken from the tensors flowing through
    # this forward pass.
    def prepare_inputs(self, batch: SchedulerOutput) -> torch.Tensor:
        # length: total tokens scheduled this step
        input_ids: list[int] = []
        # absolute position of each scheduled token, so RoPE is chunk-invariant
        positions: list[int] = []
        # length: total tokens scheduled this step
        slot_mappings: list[int] = []
        # length: num_seqs
        query_lens: list[int] = []
        # length: num_seqs -- cached length including this step's tokens
        seq_lens: list[int] = []
        # length: num_seqs + 1
        query_start_loc: list[int] = [0]
        # rows of the hidden state that should be projected to logits
        logits_indices: list[int] = []

        # Alignment with the sampler is driven by the scheduler's own list rather
        # than re-derived here, so the tokens coming back can never be attributed to
        # the wrong sequence.
        sampled_seq_ids = {seq.seq_id for seq in batch.sampled_seqs}

        for seq in batch.seqs:
            # Token window for this step: [start, end). num_computed_tokens covers
            # both prefix-cache hits and chunks already computed.
            start = seq.num_computed_tokens
            num_scheduled = seq.num_scheduled_tokens
            end = start + num_scheduled
            assert num_scheduled > 0, (
                f"Sequence {seq.seq_id} was placed in the batch with "
                "num_scheduled_tokens == 0"
            )

            input_ids.extend(seq.scheduled_token_ids)
            positions.extend(range(start, end))

            query_lens.append(num_scheduled)
            # Keys available to this chunk: everything computed so far plus itself.
            seq_lens.append(end)
            query_start_loc.append(query_start_loc[-1] + num_scheduled)

            if seq.seq_id in sampled_seq_ids:
                # The sequence's last query row is where its next token comes from.
                logits_indices.append(query_start_loc[-1] - 1)

            # Slot mapping addresses exactly the scheduled tokens: the cache slot for
            # absolute token position p is
            # block_table[p // block_size] * block_size + p % block_size.
            # One formula for prompt chunks and decode alike.
            for pos in range(start, end):
                block_id = seq.block_table[pos // self.block_size]
                slot_mappings.append(block_id * self.block_size + pos % self.block_size)

        assert len(input_ids) == query_start_loc[-1], (
            f"Collected {len(input_ids)} input ids for {query_start_loc[-1]} "
            "scheduled tokens. On worker ranks this means Sequence.__getstate__ "
            "shipped a window that disagrees with num_scheduled_tokens."
        )

        # Block tables are unconditional: the unified attention path always reads K/V
        # from the cache, so every sequence needs its mapping even on the first chunk.
        max_num_blocks = max(len(seq.block_table) for seq in batch.seqs)
        block_tables = [
            seq.block_table + [-1] * (max_num_blocks - len(seq.block_table))
            for seq in batch.seqs
        ]

        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)

        set_context(
            query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            max_query_len=max(query_lens),
            max_seq_len=max(seq_lens),
            slot_mapping=torch.tensor(slot_mappings, dtype=torch.long, pin_memory=True).cuda(non_blocking=True),
            block_tables=torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            positions=torch.tensor(positions, dtype=torch.long, pin_memory=True).cuda(non_blocking=True),
            logits_indices=torch.tensor(logits_indices, dtype=torch.long, pin_memory=True).cuda(non_blocking=True) if logits_indices else None,
        )
        return input_ids_tensor

    # prepare the temperature
    # Driven by the scheduler's sampled_seqs so it lines up row-for-row with the
    # logits the LM head kept via logits_indices.
    def prepare_sample(self, batch: SchedulerOutput) -> torch.Tensor:
        temperatures = [seq.temperature for seq in batch.sampled_seqs]
        return torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)

    def _decode_graph_for(self, batch_size: int):
        """Smallest captured graph that fits `batch_size`, or None.

        None also covers the case where max_num_sequences is not a size the capture
        loop produced, in which case eager execution is the correct fallback rather
        than a crash.
        """
        if self.enforce_eager:
            return None
        candidates = [bs for bs in self.graphs if bs >= batch_size]
        if not candidates:
            return None
        return self.graphs[min(candidates)]

    # A pure decode batch (one query token per sequence) replays a captured CUDA
    # graph; anything else runs eager.
    #
    # Note this is a kernel/launch shape decision, not a phase decision: the
    # condition is max_query_len == 1, a property of the batch that the scheduler
    # never has to reason about. Mixed batches lose the graph, which is the accepted
    # cost of letting decode ride along with prefill.
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor) -> torch.Tensor:
        context = get_context()
        num_seqs = context.seq_lens.size(0)
        graph = None
        if context.max_query_len == 1:
            graph = self._decode_graph_for(num_seqs)

        if graph is None:
            # Keep input_ids 1D (concatenated tokens); the varlen path indexes it
            # through query_start_loc.
            hidden_states = self.model(input_ids)
            return self.model.compute_logits(hidden_states)

        bs = num_seqs
        vars = self.graph_vars
        # copy input data into graph variables
        vars['input_ids'][:bs].copy_(input_ids)
        # Fill the *whole* buffer: the graph was captured at a padded batch size and
        # its store_kvcache launch covers every captured row. Leaving stale slots in
        # the padding rows would write garbage K/V over live sequences' cache; -1
        # makes the kernel skip them.
        vars['slot_mapping'].fill_(-1)
        vars['slot_mapping'][:bs].copy_(context.slot_mapping)
        vars['seq_lens'].zero_()
        vars['seq_lens'][:bs].copy_(context.seq_lens)
        # Positions must be refreshed too, since the captured graph reads this exact
        # buffer rather than recomputing anything.
        vars['positions'].zero_()
        vars['positions'][:bs].copy_(context.positions)
        vars['block_tables'][:bs, :context.block_tables.size(1)] = context.block_tables
        # replay the graph
        graph.replay()
        return self.model.compute_logits(vars['outputs'][:bs])

    # prepare inputs
    # run model
    # sample logits for the sequences that finished their scheduled work
    # reset context
    def run(self, batch: SchedulerOutput) -> list[int] | None:
        input_ids = self.prepare_inputs(batch)
        logits = self.run_model(input_ids)
        # only sample when rank == 0
        token_ids = None
        # A step made up entirely of intermediate prefill chunks samples nothing:
        # KV was computed, no sequence reached the end of its window.
        if self.rank == 0 and batch.sampled_seqs:
            token_ids = self.sampler(logits, self.prepare_sample(batch))
        reset_context()
        return token_ids

    # capture the CUDA graph:
    # pre-allocation at maximum sizes: allocated onece and reuse for all graphs
    # capture for different common batch sizes: [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
    # with torch.cuda.graph(graph, self.graph_pool):
    #        run model() and exact sequence of CUDA kernels for running self.model() will be captured
    # (later use graph.replay() to run the captured graph)
    @torch.inference_mode()
    def capture_cudagraph(self) -> None:
        max_bs = self.config['max_num_sequences']
        max_len = self.config['max_model_length']
        max_num_blocks = math.ceil(max_len / self.block_size)
        # for decoding, input is always of shape (batch_size, 1)
        input_ids = torch.zeros(max_bs, dtype=torch.long, device=f'cuda:{self.rank}')
        # for paged attention
        # where to write new KV values in the cache
        slot_mapping = torch.zeros(max_bs, dtype=torch.long, device=f'cuda:{self.rank}')
        # how many tokens each sequence has in the cache, including this step's one
        seq_lens = torch.zeros(max_bs, dtype=torch.int32, device=f'cuda:{self.rank}')
        # Position of the token being decoded, i.e. seq_lens - 1. This has to be a
        # persistent buffer baked into the graph: the decoder layers now read positions
        # off the context instead of deriving them, and a graph replay can only see
        # tensors that existed at capture time.
        positions = torch.zeros(max_bs, dtype=torch.long, device=f'cuda:{self.rank}')
        # where to read KV values in the cache
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32, device=f'cuda:{self.rank}')
        # self.model() returns hidden states; logits are computed after graph replay.
        outputs = torch.zeros(max_bs, self.config['hidden_size'], device=f'cuda:{self.rank}')

        # graphs to be captured for different batch sizes
        batch_sizes = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        batch_sizes = sorted({bs for bs in batch_sizes if bs <= max_bs})
        self.graphs = {}
        graph_pool = None

        for batch_size in reversed(batch_sizes):
            graph = torch.cuda.CUDAGraph()
            # A captured batch is by construction one query token per sequence, so
            # max_query_len is 1. logits_indices is irrelevant here: the LM head runs
            # outside the graph, on the hidden states it produces.
            set_context(
                slot_mapping=slot_mapping[:batch_size],
                seq_lens=seq_lens[:batch_size],
                max_query_len=1,
                block_tables=block_tables[:batch_size],
                positions=positions[:batch_size],
            )
            outputs[:batch_size] = self.model(input_ids[:batch_size])

            with torch.cuda.graph(graph, graph_pool):
                outputs[:batch_size] = self.model(input_ids[:batch_size])
            # The capture is finalized only after leaving the context manager.
            if graph_pool is None:
                graph_pool = graph.pool()
            # store the captured graph
            self.graphs[batch_size] = graph

            # make sure that the capture is done before resetting and next capture
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            block_tables=block_tables,
            outputs=outputs,
        )
