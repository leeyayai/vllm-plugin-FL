#!/usr/bin/env python3
"""Verify bit-exact equivalence between _quest_select_compact_kernel and torch.topk
on adversarial wide-span, tied, negative, subnormal, and anchor-heavy score distributions,
plus measure C500 kernel latency."""
import time
import torch
from vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops.quest_page_select import (
    _quest_select_compact_kernel,
    PASSTHROUGH_PAGES,
)


def run_kernel(scores: torch.Tensor, bt: torch.Tensor, seq_lens: torch.Tensor, k_budget: int):
    B, score_cols = scores.shape
    block_cols = 1024 if score_cols <= 1024 else 2048
    compact_bt = torch.zeros((B, PASSTHROUGH_PAGES), dtype=torch.int32, device=scores.device)
    compact_lens = torch.zeros((B,), dtype=torch.int32, device=scores.device)
    _quest_select_compact_kernel[(B,)](
        scores, bt, seq_lens, compact_bt, compact_lens,
        scores.stride(0), bt.stride(0), compact_bt.stride(0),
        score_cols,
        K_BUDGET=k_budget,
        PASSTHROUGH_P=PASSTHROUGH_PAGES,
        PAGE_SIZE=16,
        BLOCK_COLS=block_cols,
        num_warps=4,
    )
    return compact_bt, compact_lens


def ref_select(scores: torch.Tensor, bt: torch.Tensor, seq_lens: torch.Tensor, k_budget: int):
    B = scores.shape[0]
    out_sets = []
    for b in range(B):
        sl = int(seq_lens[b].item())
        n_pages = (sl + 15) // 16
        if n_pages <= PASSTHROUGH_PAGES:
            out_sets.append(bt[b, :n_pages].tolist())
            continue
        valid_scores = scores[b, : n_pages - 1].float().cpu()
        # Stable descending sort: higher score first, smaller page index on ties
        order = sorted(range(n_pages - 1), key=lambda i: (-float(valid_scores[i]), i))
        chosen = sorted(order[: k_budget - 1])
        chosen_blks = [int(bt[b, i].item()) for i in chosen] + [int(bt[b, n_pages - 1].item())]
        out_sets.append(chosen_blks)
    return out_sets


def main():
    device = torch.device("cuda")
    score_cols = 1088
    B = 8
    bt = torch.arange(B * score_cols, dtype=torch.int32, device=device).view(B, score_cols)
    seq_lens = torch.tensor([16384, 16384, 16384, 16384, 16384, 16384, 4096, 5120], dtype=torch.int32, device=device)

    for k_budget in (128, 256):
        scores = torch.full((B, score_cols), -1e30, dtype=torch.float32, device=device)
        # Case 0: Reviewer's exact adversarial case (many 0, one 0.001 late, batch of 1e10)
        scores[0, :1023] = 0.0
        scores[0, : k_budget - 2] = 1e10
        scores[0, 950] = 0.001

        # Case 1: Extreme span (-1e10 .. 1e20) + subnormals + -0.0/+0.0 + ties
        scores[1, :1023] = -1e10
        scores[1, 10:30] = -0.0
        scores[1, 30:50] = +0.0
        scores[1, 600] = 1e-38
        scores[1, 700] = -1e-38
        scores[1, :4] = 1e20
        scores[1, 1007:1023] = 1e20
        scores[1, 400:420] = 1e19

        # Case 2: All ties
        scores[2, :1023] = -3.14159

        # Case 3: More 1e19 + 1e20 anchors than K_BUDGET (1e20 must strictly beat 1e19)
        scores[3, :1023] = 0.0
        scores[3, 10:400] = 1e19
        scores[3, :4] = 1e20
        scores[3, 1007:1023] = 1e20

        # Case 4-5: Random wide-span log-uniform with injected ties
        g = torch.Generator(device="cpu").manual_seed(1234 + k_budget)
        for b in (4, 5):
            exps = torch.empty(1023).uniform_(-20, 15, generator=g)
            signs = torch.where(torch.rand(1023, generator=g) > 0.5, 1.0, -1.0)
            vals = (signs * (10.0 ** exps)).float()
            vals[::5] = vals[0]
            scores[b, :1023] = vals.to(device)

        # Case 6-7: Short/medium passthrough (4096, 5120 -> exact lossless)
        scores[6, :255] = torch.randn(255, device=device)
        scores[7, :319] = torch.randn(319, device=device)

        cbt, clens = run_kernel(scores, bt, seq_lens, k_budget)
        torch.cuda.synchronize()
        ref = ref_select(scores, bt, seq_lens, k_budget)

        for b in range(B):
            sl = int(seq_lens[b].item())
            n_pages = (sl + 15) // 16
            expected_len = sl if n_pages <= PASSTHROUGH_PAGES else (k_budget - 1) * 16 + ((sl - 1) % 16 + 1)
            assert int(clens[b].item()) == expected_len, f"len mismatch b={b}"
            got_n = n_pages if n_pages <= PASSTHROUGH_PAGES else k_budget
            got = cbt[b, :got_n].cpu().tolist()
            assert got == ref[b], f"FAIL K={k_budget} b={b}: got[:10]={got[:10]} ref[:10]={ref[b][:10]}"
        print(f"K_BUDGET={k_budget}: ALL 8 cases (adversarial 0/0.001/1e10, ties, anchors, passthrough) EXACT MATCH!")

    # Quick C500 latency benchmark (B=64, 16K)
    B_bench = 64
    sc_b = torch.randn((B_bench, score_cols), dtype=torch.float32, device=device)
    bt_b = torch.arange(B_bench * score_cols, dtype=torch.int32, device=device).view(B_bench, score_cols)
    sl_16k = torch.full((B_bench,), 16384, dtype=torch.int32, device=device)
    sl_4k = torch.full((B_bench,), 4096, dtype=torch.int32, device=device)
    for label, sl in (("16K (radix-32)", sl_16k), ("4K (fast-exit)", sl_4k)):
        for _ in range(10):
            run_kernel(sc_b, bt_b, sl, 128)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            run_kernel(sc_b, bt_b, sl, 128)
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / iters
        print(f"Latency B=64 {label}: {us:.2f} us/layer ({us * 36 / 1000:.3f} ms / 36 layers)")


if __name__ == "__main__":
    main()
