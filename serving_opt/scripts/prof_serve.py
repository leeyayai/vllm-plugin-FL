"""Attribute the real decode step. Uses vLLM's own LLM class with the FL plugin
loaded, so the kernel mix is the shipped one (vendor flash_attn, FlagGems linear,
FlagGems rms_norm/rope/silu).

enforce_eager=True is required for per-kernel attribution: under FULL cudagraph
the profiler only sees one graph launch. Attention kernel time is graph-invariant,
so its absolute number transfers to the graph-mode step.
"""

import os

os.environ.setdefault("VLLM_PLUGINS", "fl")
os.environ.setdefault("PYTHONPATH", "/workspace/vllm-plugin-FL:/workspace/FlagGems/src")
# V1 puts the model in a child EngineCore process; the profiler in this process
# would only see IPC. In-process client keeps every kernel visible.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from torch.profiler import ProfilerActivity, profile

from vllm import LLM, SamplingParams

def main():
    N_SEQ = 64
    PROMPT_TOK = 4096
    OUT_TOK = 256

    llm = LLM(
        model="/workspace/MiniCPM5-2B",
        gpu_memory_utilization=0.85,
        max_model_len=131072,
        enforce_eager=True,
        disable_log_stats=True,
    )

    sp = SamplingParams(max_tokens=OUT_TOK, ignore_eos=True, temperature=1.0)
    word = "hello "
    prompts = [word * PROMPT_TOK] * N_SEQ

    print("warmup...")
    llm.generate(prompts, sp)
    torch.cuda.synchronize()

    print("profiling one full generate (prefill + decode)...")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        llm.generate(prompts, sp)
    torch.cuda.synchronize()

    print()
    print("=" * 100)
    print("TOP KERNELS BY CUDA TIME")
    print("=" * 100)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=45))

    print()
    print("=" * 100)
    print("KEY AGGREGATES")
    print("=" * 100)
    kt = prof.key_averages()
    tot = sum(getattr(e, "self_device_time_total", 0.0) or 0.0 for e in kt)
    print(f"total device time: {tot/1000:.1f} ms")
    if tot == 0:
        print("CUDA activity not captured by this torch build; fall back to mcTracer.")

    buckets = {
        "attention(flash)": ("flash", "fmha", "attention", "mha"),
        "gemm(linear/mm)": ("gemm", "matmul", "linear", "mm", "baddbmm", "addmm"),
        "rms_norm/layer_norm": ("rms_norm", "layer_norm", "layernorm"),
        "rotary": ("rotary", "rope"),
        "silu/act": ("silu", "swiglu", "gelu", "act_quant"),
        "softmax/sampler": ("softmax", "topk", "sort", "argmax", "multinomial", "sampl"),
        "memcpy/copy": ("copy", "memcpy", "elementwise"),
        "cache write(kv)": ("reshape_and_cache", "cache", "concat_and_cache"),
    }
    print()
    for name, keys in buckets.items():
        s = 0.0
        for ev in prof.key_averages():
            if any(k in ev.key.lower() for k in keys):
                s += getattr(ev, "self_device_time_total", 0.0) or 0.0
        if s > 0:
            print(f"  {name:<22} {s/1000:>9.2f} ms  ({s/tot*100:>5.1f}%)")


if __name__ == '__main__':
    main()
