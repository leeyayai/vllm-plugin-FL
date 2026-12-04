#!/usr/bin/env python3
"""Verify Length-Adaptive Pyramid Prefill v2 on C500:
1) Standard multi-prefill invariants (decode + sink + local + per-req tails).
2) Reviewer adversarial test: 1 long prefill (1500) + 25 short prefills (40 each)
   where mandatory tokens (>600) exceed nominal 8% budget (200) -> ZERO tails dropped!
3) Patch registration + 4K/8K C500 speedup benchmark."""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm_fl.patches.llama_pyramid_prefill import (
    _select_kept_indices,
    apply_llama_pyramid_prefill_patch,
)


def test_selection_invariants():
    device = torch.device("cuda")
    h_q, h_kv, head_dim = 16, 2, 128

    # Case A: 64 decode + 2 prefill requests of 4096 each
    D, P = 64, 8192
    q = torch.randn((D + P, h_q * head_dim), dtype=torch.bfloat16, device=device)
    k = torch.randn((D + P, h_kv * head_dim), dtype=torch.bfloat16, device=device)
    q_start = torch.tensor([0] + list(range(1, D + 1)) + [D + 4096, D + 8192], dtype=torch.int32, device=device)

    prev_kept = None
    prev_set = None
    for ratio in (0.50, 0.25, 0.12, 0.08):
        # Change q/k randomly at each stage to prove previously pruned tokens can NEVER re-enter
        q_stage = torch.randn_like(q)
        k_stage = torch.randn_like(k)
        kept = _select_kept_indices(q_stage, k_stage, head_dim, D, P, 2, ratio, q_start, prev_kept_idx=prev_kept)
        kept_set = set(kept.cpu().tolist())
        assert all(i in kept_set for i in range(D)), "Decode token dropped!"
        assert all(D + i in kept_set for i in range(64)), "Sink token dropped!"
        assert all(D + P - 1 - i in kept_set for i in range(192)), "Local token dropped!"
        assert all(D + 4096 - 1 - i in kept_set for i in range(16)), "Req-1 tail dropped!"
        assert torch.all(kept[1:] > kept[:-1]), "kept_idx not strictly sorted!"
        if prev_set is not None:
            assert kept_set.issubset(prev_set), f"Monotonic nesting violated at ratio={ratio}!"
        prev_kept = kept
        prev_set = kept_set
    print("TEST 1A (2-prefill + 64-decode invariants + strict monotonic nesting 50->25->12->8%): PASS!")

    # Case B: Reviewer adversarial overflow test:
    # 1 long prefill (1500 tok) + 25 short prefills (40 tok each) = 26 prefills, P=2500
    # Nominal 8% budget = 200, but mandatory sink+local+26*16 > 600 -> ALL 26 tails MUST survive!
    D2 = 16
    lens = [1500] + [40] * 25
    P2 = sum(lens)
    q2 = torch.randn((D2 + P2, h_q * head_dim), dtype=torch.bfloat16, device=device)
    k2 = torch.randn((D2 + P2, h_kv * head_dim), dtype=torch.bfloat16, device=device)
    locs = [0] + list(range(1, D2 + 1))
    cur = D2
    req_ends = []
    for L in lens:
        cur += L
        locs.append(cur)
        req_ends.append(cur)
    q_start2 = torch.tensor(locs, dtype=torch.int32, device=device)

    kept2 = _select_kept_indices(q2, k2, head_dim, D2, P2, len(lens), 0.08, q_start2)
    kept2_set = set(kept2.cpu().tolist())
    assert all(i in kept2_set for i in range(D2)), "Adv: decode token dropped!"
    assert all(D2 + i in kept2_set for i in range(64)), "Adv: sink dropped!"
    assert all(D2 + P2 - 1 - i in kept2_set for i in range(192)), "Adv: local dropped!"
    for r_idx, end_pos in enumerate(req_ends):
        assert all(end_pos - 1 - j in kept2_set for j in range(16)), f"Adv: req {r_idx} tail dropped!"
    print(f"TEST 1B (adversarial 26-prefill overflow test, kept={kept2.numel()}/{D2+P2}, ZERO tails dropped): PASS!")


def test_patch_and_bench():
    assert apply_llama_pyramid_prefill_patch(), "Failed to apply LlamaForCausalLM patch!"
    print("TEST 2 (LlamaForCausalLM.forward patch registration): PASS!")

    device = torch.device("cuda")
    H, I = 2048, 6144
    o_proj = nn.Linear(H, H, bias=False, dtype=torch.bfloat16, device=device)
    gate_up = nn.Linear(H, 2 * I, bias=False, dtype=torch.bfloat16, device=device)
    down = nn.Linear(I, H, bias=False, dtype=torch.bfloat16, device=device)

    def run_block(x):
        y = o_proj(x)
        gu = gate_up(y)
        g, u = gu.chunk(2, dim=-1)
        return down(F.silu(g) * u)

    for M_name, M, stages in (
        ("4K chunk (M=4096, 12x100+12x45+18x20)", 4096, [(12, 1.0), (12, 0.45), (18, 0.20)]),
        ("8K chunk (M=8192, 8x100+8x50+8x25+8x12+10x8)", 8192, [(8, 1.0), (8, 0.50), (8, 0.25), (8, 0.12), (10, 0.08)]),
    ):
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        xs = {r: x[: max(256, int(M * r))].contiguous() for _, r in stages}
        for _ in range(3):
            run_block(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(42):
            run_block(x)
        torch.cuda.synchronize()
        dense_ms = (time.perf_counter() - t0) * 1e3

        for _, r in stages:
            run_block(xs[r])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for n_layers, r in stages:
            for _ in range(n_layers):
                run_block(xs[r])
        torch.cuda.synchronize()
        pyr_ms = (time.perf_counter() - t0) * 1e3
        print(f"BENCH {M_name}: Dense={dense_ms:.1f} ms -> Pyramid={pyr_ms:.1f} ms (saved {dense_ms - pyr_ms:.1f} ms, {dense_ms/pyr_ms:.2f}x)")


if __name__ == "__main__":
    test_selection_invariants()
    test_patch_and_bench()
