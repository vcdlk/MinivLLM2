import sys, os
from pathlib import Path
import torch.distributed as dist

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.engine.llm_engine import LLMEngine as LLM
from myvllm.sampling_parameters import SamplingParams

config = {
    'max_num_sequences': 16,
    'max_num_batched_tokens': 1024,
    'max_cached_blocks': 1024,
    'block_size': 256,
    'world_size': 1,
    'model_name_or_path': 'Qwen/Qwen3-0.6B',
    'enforce_eager': True,
    'vocab_size': 151936,  # Fixed: was 151643, HF model uses 151936
    'hidden_size': 1024,
    'num_heads': 16,
    'head_dim': 128,  # Fixed: was 64, should be 128 (hidden_size / num_heads for GQA output)
    'num_kv_heads': 8,
    'intermediate_size': 3072,
    'num_layers': 28,
    'tie_word_embeddings': True,
    'base': 1000000,  # Fixed: was 10000, HF uses rope_theta=1000000
    'rms_norm_epsilon': 1e-6,
    'qkv_bias': False,
    'scale': 1,
    'max_position': 32768, # should be >= max_model_length, max position index allowed in rotary embedding
    'ffn_bias': False,  # Fixed: HF Qwen3 doesn't use MLP bias
    'max_num_batch_tokens': 4096,
    'max_model_length': 128,
    'gpu_memory_utilization': 0.9,
    'eos': 151645,  # Fixed: should match tokenizer.eos_token_id
}

def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    model_name = config.get('model_name_or_path', 'Qwen/Qwen3-0.6B')
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=path)
    llm = LLM(config=config)
    
    # max_tokens is the max number of generated tokens
    # max_model_length is the max total length including prompt
    # both should be set in SamplingParams and help to determine when to stop generation
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256, max_model_length=128)
    long_promots = "Create a complete, polished, infinitely looping SVG animation of “a bald eagle riding a bicycle along a mountain road,” and output only the standalone SVG source code without explanations, JavaScript, external images, fonts, stylesheets, or third-party resources; use a 16:9 horizontal composition with , and construct the entire scene using native SVG elements such as path, circle, ellipse, rect, line, polygon, linearGradient, radialGradient, filter, clipPath, animate, and animateTransform; use a bright, humorous, energetic, and refined cartoon vector style; the main character should be an adult bald eagle shown in side view and facing right, with a layered white-feather head and neck, a dark brown, chestnut, and warm brown body and wings, a confident and lively expression, and a recognizable golden-yellow hooked beak; position the eagle on or immediately above the bicycle seat, extend one wing forward so it naturally grips the handlebar, and connect both golden-yellow legs to the pedals so the riding action is immediately understandable; draw a vivid red bicycle with two equally sized wheels, black tires, metallic rims, detailed spokes, hubs, a triangular frame, front fork, handlebar, saddle, chainring, cranks, and pedals; continuously rotate both wheels clockwise at the same speed, rotate the cranks and pedals in sync, and animate the eagles legs in opposite phases so that when one leg stretches forward and downward, the other bends backward and upward; keep each foot visually close to its pedal, and use compatible path d-value interpolation if necessary to create smooth leg bending with no visible jump between the last and first animation frames; add a subtle vertical body bounce of approximately 3 to 6 pixels synchronized with the pedaling rhythm, keep the eagle’s head relatively stable, and include a quick blink every few seconds to give the character more personality; create a sunny mountain-road background with a vertical sky gradient transitioning from light blue to nearly white, a soft pale-yellow sun with a radial glow in the upper-right corner, two or three layers of mountains using different brightness and saturation levels, and dark green pine-tree silhouettes in the foreground to establish depth; add two groups of soft white clouds drifting horizontally at different slow speeds to create a natural parallax effect; place a dark gray gradient road across the bottom of the composition with a light-colored edge line and white dashed lane markings; move the lane markings rapidly from right to left in a continuous loop to imply forward travel while keeping the bicycle centered; place a blurred, semi-transparent elliptical shadow beneath the bicycle and subtly animate its scale and opacity in response to the eagle’s vertical movement; use a pedaling cycle of approximately 1.15 seconds and synchronize the wheel rotation, crank rotation, legs, and body bounce; animate the clouds over approximately 25 to 35 seconds and trigger the blink every 4 to 6 seconds; set repeatCount=indefinite on every repeating animation and ensure that all motion is smooth, natural, and seamless; keep the eagle and bicycle near the visual center and large enough to dominate the scene, but do not allow the wheels, head, wings, or tail feathers to extend beyond the canvas; maintain convincing layer order, with the far wheel and far leg behind the body, the bicycle frame in the middle, and the near leg and forward wing in front; use rounded line caps, balanced outlines, restrained shadows, and small highlights to add dimensionality without making the illustration visually heavy; avoid expensive filters that could reduce browser performance; include title, desc, role, and aria-labelledby attributes for accessibility; organize reusable parts such as the wheel inside defs and instantiate them with g and use elements; add concise code comments identifying the sky, landscape, road, bicycle, bald eagle, pedals, and motion effects; ensure the finished SVG has harmonious colors, clean silhouettes, readable movement, a seamless loop, and works immediately in modern browsers without any external dependencies.Create a complete, polished, infinitely looping SVG animation of “a bald eagle riding a bicycle along a mountain road,” and output only the standalone SVG source code without explanations, JavaScript, external images, fonts, stylesheets, or third-party resources; use a 16:9 horizontal composition with , and construct the entire scene using native SVG elements such as path, circle, ellipse, rect, line, polygon, linearGradient, radialGradient, filter, clipPath, animate, and animateTransform; use a bright, humorous, energetic, and refined cartoon vector style; the main character should be an adult bald eagle shown in side view and facing right, with a layered white-feather head and neck, a dark brown, chestnut, and warm brown body and wings, a confident and lively expression, and a recognizable golden-yellow hooked beak; position the eagle on or immediately above the bicycle seat, extend one wing forward so it naturally grips the handlebar, and connect both golden-yellow legs to the pedals so the riding action is immediately understandable; draw a vivid red bicycle with two equally sized wheels, black tires, metallic rims, detailed spokes, hubs, a triangular frame, front fork, handlebar, saddle, chainring, cranks, and pedals; continuously rotate both wheels clockwise at the same speed, rotate the cranks and pedals in sync, and animate the eagles legs in opposite phases so that when one leg stretches forward and downward, the other bends backward and upward; keep each foot visually close to its pedal, and use compatible path d-value interpolation if necessary to create smooth leg bending with no visible jump between the last and first animation frames; add a subtle vertical body bounce of approximately 3 to 6 pixels synchronized with the pedaling rhythm, keep the eagle’s head relatively stable, and include a quick blink every few seconds to give the character more personality; create a sunny mountain-road background with a vertical sky gradient transitioning from light blue to nearly white, a soft pale-yellow sun with a radial glow in the upper-right corner, two or three layers of mountains using different brightness and saturation levels, and dark green pine-tree silhouettes in the foreground to establish depth; add two groups of soft white clouds drifting horizontally at different slow speeds to create a natural parallax effect; place a dark gray gradient road across the bottom of the composition with a light-colored edge line and white dashed lane markings; move the lane markings rapidly from right to left in a continuous loop to imply forward travel while keeping the bicycle centered; place a blurred, semi-transparent elliptical shadow beneath the bicycle and subtly animate its scale and opacity in response to the eagle’s vertical movement; use a pedaling cycle of approximately 1.15 seconds and synchronize the wheel rotation, crank rotation, legs, and body bounce; animate the clouds over approximately 25 to 35 seconds and trigger the blink every 4 to 6 seconds; set repeatCount=indefinite on every repeating animation and ensure that all motion is smooth, natural, and seamless; keep the eagle and bicycle near the visual center and large enough to dominate the scene, but do not allow the wheels, head, wings, or tail feathers to extend beyond the canvas; maintain convincing layer order, with the far wheel and far leg behind the body, the bicycle frame in the middle, and the near leg and forward wing in front; use rounded line caps, balanced outlines, restrained shadows, and small highlights to add dimensionality without making the illustration visually heavy; avoid expensive filters that could reduce browser performance; include title, desc, role, and aria-labelledby attributes for accessibility; organize reusable parts such as the wheel inside defs and instantiate them with g and use elements; add concise code comments identifying the sky, landscape, road, bicycle, bald eagle, pedals, and motion effects; ensure the finished SVG has harmonious colors, clean silhouettes, readable movement, a seamless loop, and works immediately in modern browsers without any external dependencies."
    prompts = [
        long_promots + "introduce yourself",# * 15,
        long_promots + "list all prime numbers within 100",# * 15,
        "give me your opinion on the impact of artificial intelligence on society",# * 15,
    ] #* 30
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    # outputs is a dict with 'text' and 'token_ids' keys
    generated_texts = outputs['text']

    for prompt, output in zip(prompts, generated_texts):
        print("\n")
        print(f"Prompt: {prompt}")
        print(f"Completion: {output}")


if __name__ == "__main__":
    main()