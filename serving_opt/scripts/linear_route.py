"""Which kernel does F.linear actually reach in each dispatch mode?

Enumerate the three states the serving stack can be in:
  off       -- flag_gems not enabled at all
  nolinear  -- what VLLM_FL_FLAGOS_BLACKLIST_APPEND=linear produced in S07
  on        -- normal metax serving (linear blacklist = metax.yaml flagos_blacklist)

`linear` and `addmm` are separate entries in _FULL_CONFIG, so excluding `linear`
leaves FlagGems' addmm registered -- and aten::linear is a CompositeImplicitAutograd
op that decomposes to addmm. Printing the top kernels shows which one won.
"""

import sys

import torch

MODES = {
    "off": None,
    "nolinear": ["masked_fill", "masked_fill_", "linear"],
    "on": ["masked_fill", "masked_fill_"],
}
SHAPES = [(64, 2048), (64, 6144), (2048, 6144), (2048, 2048)]
K = 2048
ITERS = 50


def main():
    mode = sys.argv[1]
    unused = MODES[mode]
    if unused is not None:
        import flag_gems

        flag_gems.enable(unused=unused)
    from torch.profiler import ProfilerActivity, profile

    print(f"mode={mode} unused={unused}")
    for M, N in SHAPES:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(N, device="cuda", dtype=torch.bfloat16)

        for _ in range(10):
            torch.nn.functional.linear(x, w, b)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(ITERS):
                torch.nn.functional.linear(x, w, b)
        torch.cuda.synchronize()

        ka = prof.key_averages()
        tot = sum(e.self_device_time_total or 0.0 for e in ka)
        top = sorted(ka, key=lambda e: -(e.self_device_time_total or 0.0))[:3]
        names = " | ".join(f"{e.key[:44]} x{e.count}" for e in top if e.self_device_time_total)
        print(f"  M={M:>5} N={N:>6}  {tot / ITERS:8.1f} us/call   {names}")
        del x, w, b


if __name__ == "__main__":
    main()
