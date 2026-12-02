import time
import math
import torch
from flag_gems.fused.top_p_mask import top_p_mask_, top_p_sample_fused
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

def test_kl_distribution_equivalence():
    # Small vocab exact distribution check via 20,000 Monte Carlo draws
    logits_1d = torch.tensor([2.5, 2.0, 1.5, 1.0, 0.2, -1.0, -3.0, -5.0], dtype=torch.bfloat16, device="cuda")
    p_val = 0.85
    ref_masked = apply_top_k_top_p_pytorch(logits_1d.unsqueeze(0).clone(), None, torch.tensor([p_val], device="cuda"))
    ref_probs = torch.softmax(ref_masked.float(), dim=-1).squeeze(0).cpu()

    N = 20000
    batch_logits = logits_1d.unsqueeze(0).expand(N, -1).contiguous()
    p_t = torch.full((N,), p_val, dtype=torch.float32, device="cuda")
    samples = top_p_sample_fused(batch_logits, p_t, block_v=4)  # also tests multi-chunk!
    counts = torch.bincount(samples.cpu(), minlength=logits_1d.shape[0]).float()
    emp_probs = counts / N

    # Support check: zero draws on masked tokens
    masked_draws = counts[ref_probs == 0].sum().item()
    assert masked_draws == 0, f"Sampled masked tokens: {masked_draws}"

    # KL(emp || ref)
    nz = ref_probs > 0
    kl = (emp_probs[nz] * (emp_probs[nz].clamp_min(1e-9).log() - ref_probs[nz].log())).sum().item()
    print(f"MC Distribution Equivalence (N={N}, multi-chunk): KL={kl:.6f}, masked_draws={masked_draws}")
    assert kl < 0.005, f"KL too high: {kl}"

def test_bench_fused_vs_3step():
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
        top_p_sample_fused(logits, p)
    torch.cuda.synchronize()

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        run_3step(logits.clone())
    torch.cuda.synchronize()
    ms_3step = (time.perf_counter() - t0) * 1000 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        top_p_sample_fused(logits, p)
    torch.cuda.synchronize()
    ms_fused = (time.perf_counter() - t0) * 1000 / iters

    print(f"[64, 130560] 3-step (top_p_mask_ + softmax + exp/argmax): {ms_3step:.3f} ms/call")
    print(f"[64, 130560] top_p_sample_fused:                         {ms_fused:.3f} ms/call")

if __name__ == "__main__":
    test_kl_distribution_equivalence()
    test_bench_fused_vs_3step()
