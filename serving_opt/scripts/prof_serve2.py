"""S12: same in-situ profile, but with 64 DISTINCT prompts.

S11 used 64 identical prompts, so prefix caching collapsed prefill to one copy and
attention re-read the same KV blocks from L2 -- the attention number was invalid.
Random prompt_token_ids removes both effects and matches the real 4K case
(64 distinct 4096-token prompts, decode up to 4352 kv_len).
"""

import os

os.environ.setdefault("VLLM_PLUGINS", "fl")
os.environ.setdefault("PYTHONPATH", "/workspace/vllm-plugin-FL:/workspace/FlagGems/src")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from torch.profiler import ProfilerActivity, profile

from vllm import LLM, SamplingParams


def main():
    N_SEQ = 64
    PROMPT_TOK = 4096
    OUT_TOK = 128

    llm = LLM(
        model="/workspace/MiniCPM5-2B",
        gpu_memory_utilization=0.85,
        max_model_len=131072,
        enforce_eager=True,
        disable_log_stats=True,
    )

    gen = torch.Generator().manual_seed(0)
    prompt_ids = [{"prompt_token_ids": ids} for ids in torch.randint(100, 130000, (N_SEQ, PROMPT_TOK), generator=gen).tolist()]

    sp = SamplingParams(max_tokens=OUT_TOK, ignore_eos=True, temperature=1.0)

    print("warmup...", flush=True)
    llm.generate(prompt_ids, sampling_params=sp, use_tqdm=False)
    torch.cuda.synchronize()

    print("profiling...", flush=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        llm.generate(prompt_ids, sampling_params=sp, use_tqdm=False)
    torch.cuda.synchronize()

    ka = prof.key_averages()
    tot = sum(getattr(e, "self_device_time_total", 0.0) or 0.0 for e in ka)
    print()
    print("=" * 96)
    print(f"Self CUDA total: {tot/1000:.1f} ms")
    print("=" * 96)
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))

    # step count from the per-layer attention call count
    att = next((e for e in ka if "unified_attention" in e.key), None)
    steps = (att.count // 42) if att else 0
    print(f"attention calls={att.count if att else 0} -> steps={steps}")
    if steps:
        print(f"per-step Self CUDA: {tot/steps/1000:.2f} ms")
        for e in sorted(ka, key=lambda x: -(getattr(x, "self_device_time_total", 0.0) or 0.0))[:14]:
            t = getattr(e, "self_device_time_total", 0.0) or 0.0
            if t <= 0:
                continue
            print(f"  {e.key[:52]:<52} {t/steps/1000:>8.3f} ms/step  "
                  f"({t/tot*100:>5.1f}%)  n={e.count}  avg={t/e.count:>7.1f}us")


if __name__ == "__main__":
    main()
