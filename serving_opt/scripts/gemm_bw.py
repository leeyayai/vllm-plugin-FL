"""S13': shape-exact GEMM achieved-bandwidth sweep for the serving shapes.

Question: 9.625 ms/step reading 5.034 GB = 523 GB/s, vs 1513 GB/s read roofline.
Is that the ceiling for these shapes, or is linear.py leaving something on the table?

No CUDAGraph replay timing (S09 was discredited by that). Plain eager loop,
sync-bracketed events, median of per-iteration times.
"""

import torch
import triton  # noqa: F401
from torch.profiler import ProfilerActivity, profile

from flag_gems.ops.linear import linear as gems_linear
from flag_gems.runtime import get_tuned_config

M_LIST = [64, 256, 2048, 4096]
K = 2048
N_LIST = [(2048, "qkv/o"), (6144, "mlp"), (130560, "lm_head")]

WARMUP = 10
ITERS = 50

# real decode step from the in-situ profile (S11): 169 linear calls, 9.625 ms total
IN_SITU_CALL_US = 9.625e3 / 169


def time_fn(fn, iters=ITERS):
    """GPU-only time per call.

    A bare event bracket around a single call measures max(CPU launch, GPU work),
    so at M=64 the Python/launch overhead dominates and the number is fiction --
    the same trap that invalidated S09. Batching `iters` calls inside one bracket
    would fix the overlap but hide per-call cost; instead read the profiler's
    self device time, which is exactly what the in-situ attribution used.
    """
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    total_us = sum(getattr(e, "self_device_time_total", 0.0) or 0.0
                   for e in prof.key_averages())
    return total_us / iters


def main():
    torch.manual_seed(0)
    print(f"tuned config for 'linear': {len(get_tuned_config('linear'))} entries")
    print()

    hdr = (f"{'M':>5} {'N':>7} {'shape':<7} | "
           f"{'gems us':>8} {'GB/s':>7} {'TF/s':>6} | "
           f"{'aten us':>8} {'GB/s':>7} {'TF/s':>6} | {'gems/aten':>9}")
    print(hdr)
    print("-" * len(hdr))

    for M in M_LIST:
        for N, tag in N_LIST:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
            wt = w.t()
            nbytes = (N * K + M * K + M * N) * 2
            nflop = 2 * M * N * K

            t_g = time_fn(lambda: gems_linear(x, w))
            t_a = time_fn(lambda: torch.nn.functional.linear(x, w))
            t_m = time_fn(lambda: torch.mm(x, wt))

            def row(t):
                return (f"{t:8.1f} {nbytes / t / 1e3:7.0f} {nflop / t / 1e6:6.1f}")

            flag = "" if t_g <= t_a else "  SLOWER"
            print(f"{M:>5} {N:>7} {tag:<7} | {row(t_g)} | {row(t_a)} | "
                  f"{t_a / t_g:8.2f}x{flag}")

            if N == 6144:
                print(f"{'':>5} {'':>7} {'mm only':<7} | {row(t_m)}")
            del x, w, wt
        print()

    print(f"in-situ reference: {IN_SITU_CALL_US:.1f} us/call "
          f"({9.625e3 / 169:.1f} us avg across 169 calls/step)")


if __name__ == "__main__":
    main()
