"""Temporary verification harness: chunked prefill must not change the output.

Runs one configuration per process (LLMEngine initialises a process group, so two
engines cannot share a process) and prints the generated token ids as JSON. The
caller diffs the JSON across modes.

Determinism comes from a near-zero temperature: the sampler has no greedy path, but
dividing the logits by 1e-4 makes softmax effectively one-hot, so the Gumbel noise
cannot change the argmax. Seeding would not work, because the two modes issue
different numbers of sampler calls.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from transformers import AutoTokenizer
from myvllm.engine.llm_engine import LLMEngine as LLM
from myvllm.sampling_parameters import SamplingParams

BASE_CONFIG = {
    'max_num_sequences': 16,
    'max_num_batched_tokens': 4096,
    'max_cached_blocks': 1024,
    'block_size': 16,
    'world_size': 1,
    'model_name_or_path': 'Qwen/Qwen3-0.6B',
    'enforce_eager': True,
    'vocab_size': 151936,
    'hidden_size': 1024,
    'num_heads': 16,
    'head_dim': 128,
    'num_kv_heads': 8,
    'intermediate_size': 3072,
    'num_layers': 28,
    'tie_word_embeddings': True,
    'base': 1000000,
    'rms_norm_epsilon': 1e-6,
    'qkv_bias': False,
    'scale': 1,
    'max_position': 32768,
    'ffn_bias': False,
    'max_model_length': 128,
    'gpu_memory_utilization': 0.9,
    'eos': 151645,
}

PROMPTS = [
    "Explain in detail why the sky appears blue during the day and red at sunset, "
    "covering Rayleigh scattering and the path length of light through the atmosphere.",
    "List the first ten prime numbers.",
    "Summarise the tradeoffs between chunked prefill and one-shot prefill in an "
    "inference engine, mentioning latency, throughput and memory.",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["whole", "chunked", "tiny-chunks"])
    parser.add_argument("--cudagraph", action="store_true")
    args = parser.parse_args()

    config = dict(BASE_CONFIG)
    if args.cudagraph:
        config['enforce_eager'] = False

    if args.mode == "whole":
        # Budget large enough that every prompt is prefilled in a single chunk.
        config['long_prefill_token_threshold'] = 0
    elif args.mode == "chunked":
        # Forces several chunks per prompt, and therefore batches that mix a chunk
        # with other sequences' decode tokens.
        config['long_prefill_token_threshold'] = 13
    else:
        # Pathological: chunks of 1 token. Every boundary case at once.
        config['long_prefill_token_threshold'] = 1

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name_or_path'], cache_dir=path)
    llm = LLM(config=config)

    sampling_params = SamplingParams(temperature=1e-4, max_tokens=24, max_model_length=128)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in PROMPTS
    ]
    outputs = llm.generate(prompts, sampling_params)
    print("RESULT_JSON:" + json.dumps(outputs['token_ids']))


if __name__ == "__main__":
    main()
