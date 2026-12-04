#!/usr/bin/env python3
"""Pytest-compatible correctness tests + manual C500 benchmark for 16K Chunk-2
Page-Summary Sparse Prefill."""
import time
import torch
from vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops.quest_page_select import (
    QuestPageSummaryState,
)


def test_chunk2_prefix_alignment_and_anchors():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    num_blocks, page_sz, h_q, h_kv, head_dim = 1100, 16, 16, 2, 128
    kc = torch.randn((num_blocks, page_sz, h_kv, head_dim), dtype=torch.bfloat16, device=device)

    for layer_idx, expected_k_pref in ((10, 128), (30, 64)):
        st = QuestPageSummaryState(layer_idx, num_blocks, h_kv, head_dim, page_sz, device)
        slots = torch.arange(1024 * page_sz, dtype=torch.int64, device=device)
        st.update(kc, slots, is_pure_decode=False)

        bt = torch.arange(1024, dtype=torch.int32, device=device).unsqueeze(0)
        # Defensive short-chunk guard (q_len < 32 must safely return None)
        q_short = torch.randn((8, h_q, head_dim), dtype=torch.bfloat16, device=device)
        assert st.select_prefill_prefix_compact(q_short, bt, 8, 8200) is None

        # Test aligned (8192) AND unaligned (8132 -> shared boundary page 508)
        for q_len, k_len in ((8192, 16384), (8252, 16384), (8131, 16262)):
            prefix_len = k_len - q_len
            n_pure = prefix_len // page_sz
            n_tot = (k_len + page_sz - 1) // page_sz
            q = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=device)
            res = st.select_prefill_prefix_compact(q, bt, q_len, k_len)
            assert res is not None
            cbt, ccu, new_k = res

            expected_new_k = k_len - (n_pure - expected_k_pref) * page_sz
            assert new_k == expected_new_k, f"new_k mismatch: {new_k} vs {expected_new_k}"
            assert int(ccu[0].item()) == 0 and int(ccu[1].item()) == expected_new_k
            assert torch.equal(cbt[0, expected_k_pref:], bt[0, n_pure:n_tot]), "Suffix pages corrupted!"
            pref_sel = set(cbt[0, :expected_k_pref].cpu().tolist())
            assert all(i in pref_sel for i in range(4)), "Sink page dropped!"
            assert all(i in pref_sel for i in range(n_pure - st.prefill_local_pages, n_pure)), "Local page dropped!"


def bench_varying_prefix():
    import flag_gems
    from vllm_fl.utils import get_flag_gems_whitelist_blacklist

    _, bl = get_flag_gems_whitelist_blacklist()
    flag_gems.enable(unused=bl or [])

    device = torch.device("cuda")
    num_blocks, page_sz, h_q, h_kv, head_dim = 1100, 16, 16, 2, 128
    kc = torch.randn((num_blocks, page_sz, h_kv, head_dim), dtype=torch.bfloat16, device=device)
    st = QuestPageSummaryState(10, num_blocks, h_kv, head_dim, page_sz, device)
    st.update(kc, torch.arange(1024 * page_sz, dtype=torch.int64, device=device), is_pure_decode=False)
    bt = torch.arange(1024, dtype=torch.int32, device=device).unsqueeze(0)
    for k_len in (16384, 16383, 16382, 16381):
        q_len = 8192
        q = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st.select_prefill_prefix_compact(q, bt, q_len, k_len)
        torch.cuda.synchronize()
        print(f"Varying prefix={k_len - q_len}: {(time.perf_counter() - t0)*1e3:.2f} ms")


if __name__ == "__main__":
    test_chunk2_prefix_alignment_and_anchors()
    print("TEST 1 (aligned + unaligned + short-chunk guard): PASS!")
    bench_varying_prefix()
