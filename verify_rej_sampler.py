import time
import torch
from flag_gems.fused.top_p_mask import top_p_mask_, top_p_sample_rej_fused
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

def _kl(emp, ref):
    nz = ref > 0
    return (emp[nz] * (emp[nz].clamp_min(1e-9).log() - ref[nz].log())).sum().item()

def test_kl_distribution_equivalence():
    N = 20000
    # Case 1: distinct logits, p=0.85
    logits_1d = torch.tensor([2.5, 2.0, 1.5, 1.0, 0.2, -1.0, -3.0, -5.0], dtype=torch.bfloat16, device="cuda")
    p_val = 0.85
    ref_masked = apply_top_k_top_p_pytorch(logits_1d.unsqueeze(0).clone(), None, torch.tensor([p_val], device="cuda"))
    ref_probs = torch.softmax(ref_masked.float(), dim=-1).squeeze(0).cpu()
    samples = top_p_sample_rej_fused(logits_1d.unsqueeze(0).expand(N, -1).contiguous(), torch.full((N,), p_val, device="cuda"), block_v=4)
    counts = torch.bincount(samples.cpu(), minlength=logits_1d.shape[0]).float()
    assert counts[ref_probs == 0].sum().item() == 0
    kl = _kl(counts / N, ref_probs)
    print(f"Case 1 (distinct, p=0.85): KL={kl:.6f}")
    assert kl < 0.005

    # Case 2: retry-threshold case [0.65, 0.16, 0.14, 0.05], p=0.8
    probs_2 = torch.tensor([0.65, 0.16, 0.14, 0.05], dtype=torch.float32, device="cuda")
    logits_2 = probs_2.log()
    samples_2 = top_p_sample_rej_fused(logits_2.unsqueeze(0).expand(N, -1).contiguous(), torch.full((N,), 0.8, device="cuda"), block_v=2)
    counts_2 = torch.bincount(samples_2.cpu(), minlength=4).float()
    assert counts_2[2:].sum().item() == 0, f"Sampled tail in Case 2: {counts_2}"
    kl_2 = _kl(counts_2 / N, torch.tensor([0.65 / 0.81, 0.16 / 0.81, 0.0, 0.0]))
    print(f"Case 2 (retry threshold, p=0.8): KL={kl_2:.6f}, tail_draws=0")
    assert kl_2 < 0.005

    # Case 3: all-equal ties [2.0]*4, p=0.5 -> must match [0.5, 0.5, 0, 0]
    logits_3 = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.bfloat16, device="cuda")
    samples_3 = top_p_sample_rej_fused(logits_3.unsqueeze(0).expand(N, -1).contiguous(), torch.full((N,), 0.5, device="cuda"), block_v=2)
    counts_3 = torch.bincount(samples_3.cpu(), minlength=4).float()
    assert counts_3[2:].sum().item() == 0, f"Sampled tied tail in Case 3: {counts_3}"
    kl_3 = _kl(counts_3 / N, torch.tensor([0.5, 0.5, 0.0, 0.0]))
    print(f"Case 3 (all-equal ties, p=0.5): counts={counts_3.tolist()}, KL={kl_3:.6f}")
    assert kl_3 < 0.005

    # Case 4: max_rounds=1 forced fallback on [2.0]*4, p=0.5 -> still exact [0.5, 0.5, 0, 0]!
    samples_4 = top_p_sample_rej_fused(logits_3.unsqueeze(0).expand(N, -1).contiguous(), torch.full((N,), 0.5, device="cuda"), block_v=2, max_rounds=1)
    counts_4 = torch.bincount(samples_4.cpu(), minlength=4).float()
    assert counts_4[2:].sum().item() == 0, f"Sampled tied tail in Case 4: {counts_4}"
    kl_4 = _kl(counts_4 / N, torch.tensor([0.5, 0.5, 0.0, 0.0]))
    print(f"Case 4 (max_rounds=1 fallback, p=0.5): counts={counts_4.tolist()}, KL={kl_4:.6f}")
    assert kl_4 < 0.005

    # Case 5: 8 equal logits, small p=0.25, default max_rounds=4 -> exact [0.5, 0.5, 0..0]
    logits_5 = torch.tensor([2.0]*8, dtype=torch.bfloat16, device="cuda")
    samples_5 = top_p_sample_rej_fused(logits_5.unsqueeze(0).expand(N, -1).contiguous(), torch.full((N,), 0.25, device="cuda"), block_v=4)
    counts_5 = torch.bincount(samples_5.cpu(), minlength=8).float()
    assert counts_5[2:].sum().item() == 0, f"Sampled tied tail in Case 5: {counts_5}"
    kl_5 = _kl(counts_5 / N, torch.tensor([0.5, 0.5] + [0.0]*6))
    print(f"Case 5 (8 equal logits, p=0.25): counts={counts_5.tolist()}, KL={kl_5:.6f}")
    assert kl_5 < 0.005

def test_bench_rej_vs_3step():
    torch.manual_seed(0)
    B, V = 64, 130560
    logits = torch.randn(B, V, dtype=torch.bfloat16, device="cuda") * 2.0
    p = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")

    def run_3step(x):
        top_p_mask_(x, p)
        probs = torch.softmax(x, dim=-1, dtype=torch.float32)
        q = torch.empty_like(probs).exponential_(1.0)
        return probs.div_(q).argmax(dim=-1)

    for _ in range(5):
        run_3step(logits.clone())
        top_p_sample_rej_fused(logits, p)
    torch.cuda.synchronize()

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        run_3step(logits.clone())
    torch.cuda.synchronize()
    ms_3step = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        top_p_sample_rej_fused(logits, p)
    torch.cuda.synchronize()
    ms_rej = (time.perf_counter() - t0) * 1000 / iters

    print(f"[64, 130560] 3-step (top_p_mask_ + softmax + exp/argmax): {ms_3step:.3f} ms/call")
    print(f"[64, 130560] top_p_sample_rej_fused (exact fallback):    {ms_rej:.3f} ms/call")

if __name__ == "__main__":
    test_kl_distribution_equivalence()
    test_bench_rej_vs_3step()
