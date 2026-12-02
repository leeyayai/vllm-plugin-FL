import os
import sys
from collections import Counter

sys.path[:0] = ["/workspace/vllm-plugin-FL", "/workspace/FlagGems/src"]
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import flag_gems.fused as fused
import vllm_fl
from vllm_fl.patches import rope_cache
from vllm import LLM, SamplingParams

counts = Counter()
shapes = Counter()
original_fused = fused.fused_rope_and_cache_flash
original_can_fuse = rope_cache._can_fuse


def counted_fused(*args, **kwargs):
    result = original_fused(*args, **kwargs)
    counts["fused_calls"] += 1
    shapes[tuple(args[0].shape)] += 1
    return result


def counted_can_fuse(*args, **kwargs):
    result = original_can_fuse(*args, **kwargs)
    counts[f"can_fuse_{result}"] += 1
    return result


fused.fused_rope_and_cache_flash = counted_fused
rope_cache._can_fuse = counted_can_fuse
print("PLUGIN", vllm_fl.__file__, flush=True)
print("FUSED_MODULE", fused.__file__, flush=True)

llm = LLM(
    model="/workspace/MiniCPM5-2B",
    enforce_eager=True,
    dtype="bfloat16",
    max_model_len=512,
    max_num_seqs=2,
    max_num_batched_tokens=512,
    gpu_memory_utilization=0.4,
    enable_prefix_caching=False,
    disable_log_stats=True,
)

from vllm_fl.dispatch.backends.vendor.metax.impl.attention import flash_attn

original_cache_write = flash_attn.reshape_and_cache_flash


def counted_cache_write(*args, **kwargs):
    counts["ordinary_cache_writes"] += 1
    if rope_cache._FUSED_CACHE_LAYER.get() is not None:
        counts["duplicate_cache_writes"] += 1
    return original_cache_write(*args, **kwargs)


flash_attn.reshape_and_cache_flash = counted_cache_write
counts.clear()
shapes.clear()
outputs = llm.generate(
    ["The capital of France is", "Calculate 2 + 3. The answer is"],
    SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
)
torch.cuda.synchronize()
print("PATCH_INSTALLED", rope_cache._PATCH_INSTALLED, flush=True)
print("COUNTS", dict(counts), flush=True)
print("FUSED_SHAPES", dict(shapes), flush=True)
print("OUTPUTS", [output.outputs[0].text for output in outputs], flush=True)
assert rope_cache._PATCH_INSTALLED
assert counts["fused_calls"] > 0, "Model generation never reached fused RoPE/cache"
assert counts["duplicate_cache_writes"] == 0
print("PASS: real model generation reached fusion without duplicate cache writes", flush=True)