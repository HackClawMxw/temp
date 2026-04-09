#!/usr/bin/env python3
"""
TurboQuant minimal benchmark — based on proof.py but self-contained.

Demonstrates:
  1. Baseline vLLM generation
  2. TQ-enhanced generation + KV cache freeing
  3. Side-by-side comparison

Usage:
    # With 4 GPUs:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python run_tq_benchmark.py --model Qwen/Qwen3.5-27B

    # With 1 GPU:
    CUDA_VISIBLE_DEVICES=0 python run_tq_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --tp 1
"""
import argparse
import os
import subprocess
import sys
import time
import json

# Force single-process mode for TQ hooks to work
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    return [int(l.split(",")[1].strip()) for l in r.stdout.strip().split("\n") if l.strip()]


def run_baseline(model, tp, gpu_mem, max_len):
    """Phase 1: vanilla vLLM baseline."""
    from vllm import LLM, SamplingParams

    print(">>> Phase 1: Baseline vLLM ...", flush=True)
    llm = LLM(
        model=model, dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_len,
        tensor_parallel_size=tp,
        trust_remote_code=True, max_num_seqs=1,
    )
    blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
    vram_load = get_vram()

    t0 = time.perf_counter()
    out = llm.generate(
        ["Explain KV cache compression in LLM inference."],
        SamplingParams(temperature=0, max_tokens=128),
    )
    t1 = time.perf_counter()
    toks = len(out[0].outputs[0].token_ids)
    vram_gen = get_vram()

    print(f"  Blocks: {blocks}, Tokens: {toks}, "
          f"Speed: {toks / (t1 - t0):.1f} tok/s")

    return {
        "blocks": blocks, "toks": toks,
        "elapsed": round(t1 - t0, 3),
        "tps": round(toks / (t1 - t0), 1),
        "vram_load": vram_load, "vram_gen": vram_gen,
        "text": out[0].outputs[0].text[:200],
    }


def run_turboquant(model, tp, gpu_mem, max_len, key_bits, value_bits):
    """Phase 2: vLLM + TurboQuant."""
    from vllm import LLM, SamplingParams
    from turboquant.vllm_attn_backend import (
        install_turboquant_hooks, MODE_ACTIVE, free_kv_cache,
    )

    print(">>> Phase 2: TurboQuant ...", flush=True)
    llm = LLM(
        model=model, dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_len,
        tensor_parallel_size=tp,
        trust_remote_code=True, max_num_seqs=1,
    )
    blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks

    # Navigate to executor
    engine = llm.llm_engine
    core = getattr(engine, "engine_core", engine)
    inner = getattr(core, "engine_core", core)
    executor = inner.model_executor

    # Install TQ hooks on all workers
    def _install(worker):
        return len(install_turboquant_hooks(
            worker.model_runner,
            key_bits=key_bits, value_bits=value_bits,
            buffer_size=128, mode=MODE_ACTIVE,
        ))
    hooks = executor.collective_rpc(_install)
    print(f"  TQ hooks: {hooks[0]} layers ({key_bits}b key, {value_bits}b val)")

    # Generate
    t0 = time.perf_counter()
    out = llm.generate(
        ["Explain KV cache compression in LLM inference."],
        SamplingParams(temperature=0, max_tokens=128),
    )
    t1 = time.perf_counter()
    toks = len(out[0].outputs[0].token_ids)
    vram_gen = get_vram()

    # Free KV cache
    def _free(worker):
        return free_kv_cache(worker.model_runner)
    freed = executor.collective_rpc(_free)
    vram_freed = get_vram()

    freed_per = freed[0]
    freed_total = sum(freed)
    print(f"  Tokens: {toks}, Speed: {toks / (t1 - t0):.1f} tok/s")
    print(f"  Freed: {freed_total / 1e9:.1f} GB total ({freed_per / 1e6:.0f} MB/GPU)")

    return {
        "blocks": blocks, "hooks": hooks[0], "toks": toks,
        "elapsed": round(t1 - t0, 3),
        "tps": round(toks / (t1 - t0), 1),
        "vram_gen": vram_gen, "vram_freed": vram_freed,
        "freed_bytes": freed,
        "text": out[0].outputs[0].text[:200],
    }


def main():
    parser = argparse.ArgumentParser(description="TurboQuant Benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-27B")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--gpu-mem", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--key-bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--value-bits", type=int, default=2, choices=[2, 4])
    args = parser.parse_args()

    print(f"Model: {args.model}")
    print(f"TP={args.tp}, GPU_MEM={args.gpu_mem}, MAX_LEN={args.max_model_len}")
    print(f"TQ: {args.key_bits}-bit keys, {args.value_bits}-bit values\n")

    bl = run_baseline(args.model, args.tp, args.gpu_mem, args.max_model_len)
    del bl  # Free baseline LLM

    tq = run_turboquant(args.model, args.tp, args.gpu_mem, args.max_model_len,
                        args.key_bits, args.value_bits)

    # Summary
    n = args.tp
    freed_per = tq["freed_bytes"][0]
    freed_total = sum(tq["freed_bytes"])

    print()
    print("=" * 60)
    print(f"  BASELINE")
    print(f"    Blocks: {bl['blocks']}, Speed: {bl['tps']} tok/s")
    print(f"    VRAM/GPU: {bl['vram_gen'][:n]} MB")
    print()
    print(f"  TURBOQUANT ({args.key_bits}b key, {args.value_bits}b val, "
          f"{tq['hooks']} layers)")
    print(f"    Speed: {tq['tps']} tok/s ({tq['tps'] / bl['tps']:.2f}x)")
    print(f"    VRAM/GPU after gen:  {tq['vram_gen'][:n]} MB")
    print(f"    VRAM/GPU after free: {tq['vram_freed'][:n]} MB")
    print(f"    Freed: {freed_total / 1e9:.1f} GB ({freed_per / 1e6:.0f} MB/GPU)")
    print()
    print(f"  OUTPUT")
    print(f"    BL: {bl['text'][:120]}")
    print(f"    TQ: {tq['text'][:120]}")
    print("=" * 60)


if __name__ == "__main__":
    main()
