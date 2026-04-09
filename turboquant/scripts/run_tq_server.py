#!/usr/bin/env python3
"""
TurboQuant + vLLM OpenAI-compatible server.

Usage:
    python run_tq_server.py \
        --model Qwen/Qwen3.5-27B \
        --tensor-parallel-size 4 \
        --gpu-memory-utilization 0.90 \
        --max-model-len 131072 \
        --key-bits 3 --value-bits 2

    # Or inside Docker:
    docker run --gpus all -p 8000:8000 -v /path/to/models:/models \
        turboquant \
        --model /models/Qwen3.5-27B \
        --tensor-parallel-size 4
"""
import argparse
import os
import signal
import sys
import threading
import time
import logging

# Must be set BEFORE importing vllm
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import uvicorn
from vllm.entrypoints.openai.api_server import build_async_engine_client
from vllm import SamplingParams

logger = logging.getLogger("turboquant.server")


def install_tq_on_engine(engine, key_bits=3, value_bits=2, buffer_size=128,
                         mode="active", initial_layers_count=4):
    """Install TurboQuant hooks on a running vLLM engine."""
    from turboquant.vllm_attn_backend import (
        install_turboquant_hooks, MODE_ACTIVE, MODE_ACCUMULATE,
    )
    mode_map = {"active": MODE_ACTIVE, "accumulate": MODE_ACCUMULATE}
    tq_mode = mode_map.get(mode, MODE_ACTIVE)

    # Navigate to executor: engine -> engine_core -> model_executor
    core = getattr(engine, "engine_core", engine)
    inner = getattr(core, "engine_core", core)
    executor = inner.model_executor

    def _install(worker):
        return len(install_turboquant_hooks(
            worker.model_runner,
            key_bits=key_bits,
            value_bits=value_bits,
            buffer_size=buffer_size,
            mode=tq_mode,
            initial_layers_count=initial_layers_count,
        ))

    hooks = executor.collective_rpc(_install)
    logger.info(f"[TurboQuant] Installed on {hooks[0]} layers (mode={mode})")
    return hooks, executor


def main():
    parser = argparse.ArgumentParser(description="TurboQuant + vLLM Server")
    # TQ-specific args
    parser.add_argument("--key-bits", type=int, default=3, choices=[2, 3, 4],
                        help="Key quantization bits (default: 3)")
    parser.add_argument("--value-bits", type=int, default=2, choices=[2, 4],
                        help="Value quantization bits (default: 2)")
    parser.add_argument("--buffer-size", type=int, default=128,
                        help="Ring buffer size for recent tokens (default: 128)")
    parser.add_argument("--tq-mode", type=str, default="active",
                        choices=["active", "accumulate"],
                        help="TQ mode: active=hybrid decode, accumulate=capture only (default: active)")
    parser.add_argument("--initial-layers-count", type=int, default=4,
                        help="First N layers get higher bit key quant (default: 4)")
    # Standard vLLM args (forwarded)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--max-num-seqs", type=int, default=1)

    args, extra = parser.parse_known_args()

    # Build vLLM engine using offline API (simpler than patching the ASGI app)
    from vllm import LLM

    logger.info(f"Loading model: {args.model}")
    logger.info(f"TP={args.tensor_parallel_size}, max_len={args.max_model_len}, "
                f"dtype={args.dtype}, gpu_mem={args.gpu_memory_utilization}")

    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=args.trust_remote_code,
        max_num_seqs=args.max_num_seqs,
    )

    # Install TurboQuant
    engine = llm.llm_engine
    hooks, executor = install_tq_on_engine(
        engine,
        key_bits=args.key_bits,
        value_bits=args.value_bits,
        buffer_size=args.buffer_size,
        mode=args.tq_mode,
        initial_layers_count=args.initial_layers_count,
    )

    # Optionally free KV cache after install
    logger.info("[TurboQuant] Hooks installed. Server ready.")
    logger.info(f"[TurboQuant] Config: {args.key_bits}-bit keys, "
                f"{args.value_bits}-bit values, buffer={args.buffer_size}")

    # Simple interactive loop for testing
    print("\n" + "=" * 60)
    print("TurboQuant + vLLM Interactive Mode")
    print("Type a prompt and press Enter. Type 'quit' to exit.")
    print("Type 'free' to free KV cache and reclaim VRAM.")
    print("Type 'stats' to see TQ statistics.")
    print("=" * 60 + "\n")

    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not prompt:
            continue
        if prompt.lower() == "quit":
            break
        if prompt.lower() == "free":
            def _free(worker):
                from turboquant.vllm_attn_backend import free_kv_cache
                return free_kv_cache(worker.model_runner)
            freed = executor.collective_rpc(_free)
            total = sum(freed)
            print(f"  Freed {total / 1e9:.1f} GB across GPUs")
            continue
        if prompt.lower() == "stats":
            def _stats(worker):
                from turboquant.integration.vllm import get_stats
                return get_stats(worker.model_runner)
            stats = executor.collective_rpc(_stats)
            print(f"  {stats[0]}")
            continue

        t0 = time.perf_counter()
        out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=512))
        t1 = time.perf_counter()
        toks = len(out[0].outputs[0].token_ids)
        text = out[0].outputs[0].text
        print(f"\n{text}")
        print(f"\n  [{toks} tokens, {toks / (t1 - t0):.1f} tok/s]\n")

    logger.info("Shutting down...")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    main()
