"""Decode/prefill-shape op cost breakdown for MiniCPM5-2B on MetaX C500.

Measures ACHIEVED TIME, not just traffic share:
  - rms_norm      (grid = M blocks, BLOCK_SIZE = 2048, one CTA per row)
  - rotary_embedding (grid = M blocks, serial loop over heads, q read twice)
  - silu_and_mul  (pointwise)
  - F.linear      -> hijacked by flag_gems.ops.linear (no split-K)
  - torch.mm      -> aten/mcblas, same math, for A/B

Each op timed eager (Python launch included) and inside a CUDA graph
(launch overhead removed -> pure GPU kernel time).
"""

import torch
import torch.nn.functional as F
import triton

torch.manual_seed(0)
dev = "cuda"
L = 42
H, I, V = 2048, 6144, 130560
HQ, HKV, D = 16, 2, 128
bf16 = torch.bfloat16

import flag_gems

flag_gems.enable()
from flag_gems.ops.rms_norm import rms_norm_forward


def timeit(fn, iters=200, warmup=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1000.0


def graph_timeit(fn, iters=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return timeit(lambda: g.replay(), iters=iters, warmup=50)


def band(nbytes, us):
    return nbytes / (us * 1e-6) / 1e9 if us > 0 else 0.0


print(f"device={torch.cuda.get_device_name(0)} triton={triton.__version__}")
print(f"SMs={torch.cuda.get_device_properties(0).multi_processor_count}")
print()

for M in (64, 2048):
    print("=" * 92)
    print(f"### M = {M}")
    rows = []

    # ---- rms_norm: 2 calls per layer (input_norm + post_attention_norm) ----
    x = torch.randn(M, H, device=dev, dtype=bf16)
    w = torch.randn(H, device=dev, dtype=bf16)
    fn = lambda: rms_norm_forward(x, (H,), w, 1e-6)
    e, g = timeit(fn), graph_timeit(fn)
    nb = M * H * 2 * 2 + H * 2
    rows.append(("rms_norm", 2 * e, 2 * g, 2 * nb, "grid=%d (SMs=104)" % M))

    # ---- silu_and_mul ----
    xs = torch.randn(M, 2 * I, device=dev, dtype=bf16)
    x1, x2 = xs[..., :I].contiguous(), xs[..., I:].contiguous()
    fn = lambda: flag_gems.silu_and_mul(x1, x2)
    e, g = timeit(fn), graph_timeit(fn)
    nb = M * 2 * I * 2 + M * I * 2
    rows.append(("silu_and_mul", e, g, nb, "pointwise"))

    # ---- rotary ----
    q = torch.randn(M, HQ, D, device=dev, dtype=bf16)
    k = torch.randn(M, HKV, D, device=dev, dtype=bf16)
    cos = torch.randn(M, D // 2, device=dev, dtype=bf16)
    sin = torch.randn(M, D // 2, device=dev, dtype=bf16)
    pid = torch.arange(M, device=dev, dtype=torch.int32)
    fn = lambda: flag_gems.apply_rotary_pos_emb(q, k, cos, sin, pid, False, False)
    e, g = timeit(fn), graph_timeit(fn)
    qkb = (M * HQ * D + M * HKV * D) * 2
    rows.append(("rotary_embedding", e, g, qkb * 1 + qkb, "grid=%d, serial 18 heads" % M))

    small_e = sum(r[1] for r in rows)
    small_g = sum(r[2] for r in rows)

    gemms = []
    shapes = [
        ("qkv_proj",  (H, HQ * D + 2 * HKV * D)),
        ("o_proj",    (H, H)),
        ("gate_up",   (H, 2 * I)),
        ("down_proj", (I, H)),
    ]
    for name, (K, N) in shapes:
        a = torch.randn(M, K, device=dev, dtype=bf16)
        wt = torch.randn(N, K, device=dev, dtype=bf16)
        fn_gems = lambda a=a, wt=wt: F.linear(a, wt)
        fn_aten = lambda a=a, wt=wt: torch.mm(a, wt.t())
        ge, gg = timeit(fn_gems, iters=100), graph_timeit(fn_gems, iters=50)
        ae, ag = timeit(fn_aten, iters=100), graph_timeit(fn_aten, iters=50)
        nb = M * K * 2 + K * N * 2 + M * N * 2
        gemms.append((name, ge, gg, ae, ag, nb))
    gem_g = sum(r[2] for r in gemms)

    a = torch.randn(M, H, device=dev, dtype=bf16)
    wt = torch.randn(V, H, device=dev, dtype=bf16)
    lm_ge, lm_gg = timeit(lambda: F.linear(a, wt), iters=50), graph_timeit(lambda: F.linear(a, wt), iters=30)
    lm_ae, lm_ag = timeit(lambda: torch.mm(a, wt.t()), iters=50), graph_timeit(lambda: torch.mm(a, wt.t()), iters=30)
    lmnb = M * H * 2 + H * V * 2 + M * V * 2

    print(f"{'op':<17}{'eager':>9}{'graph':>9}{'MB':>8}{'GB/s':>8}   note")
    for name, e, g, nb, note in rows:
        print(f"{name:<17}{e:>8.1f}u{g:>8.1f}u{nb/1e6:>8.2f}{band(nb,g):>8.0f}   {note}")
    print()
    print(f"{'GEMM':<17}{'gems_e':>8}{'gems_g':>8}{'aten_e':>8}{'aten_g':>8}{'MB':>7}   speedup(aten/gems)")
    for name, ge, gg, ae, ag, nb in gemms:
        print(f"{name:<17}{ge:>7.1f}u{gg:>7.1f}u{ae:>7.1f}u{ag:>7.1f}u{nb/1e6:>7.1f}"
              f"   graph {ag/gg:>5.2f}x  eager {ae/ge:>5.2f}x")
    print(f"{'lm_head':<17}{lm_ge:>7.1f}u{lm_gg:>7.1f}u{lm_ae:>7.1f}u{lm_ag:>7.1f}u{lmnb/1e6:>7.1f}"
          f"   graph {lm_ag/lm_gg:>5.2f}x  eager {lm_ae/lm_ge:>5.2f}x")

    print()
    print(f"  small ops (graph) : {small_g:>8.1f} us   eager {small_e:>8.1f} us")
    print(f"  4 GEMMs  (graph)  : {gem_g:>8.1f} us")
    print(f"  per layer (graph) : {small_g+gem_g:>8.1f} us")
    print(f"  x{L} layers          : {(small_g+gem_g)*L/1000:>8.2f} ms  |  small ops x{L} = {small_g*L/1000:.2f} ms")
    print(f"  small op share    : {small_g/(small_g+gem_g)*100:>8.1f} %  (time, not traffic)")
    print()
