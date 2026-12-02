import time
import torch
from flag_gems.fused.top_p_mask import top_p_mask_
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

def test_tie_break():
    for dtype in (torch.bfloat16, torch.float32):
        # Case 1: tie at boundary (bcc636d case)
        x = torch.tensor([[2.0, 2.0, 0.0, 0.0]], dtype=dtype, device="cuda")
        p = torch.tensor([0.3], dtype=torch.float32, device="cuda")
        ref = apply_top_k_top_p_pytorch(x.clone(), None, p)
        out = top_p_mask_(x.clone(), p)
        assert torch.equal(torch.isfinite(out), torch.isfinite(ref)), f"mask mismatch {dtype}: {out} vs {ref}"
        # Case 2: p=0.0
        p0 = torch.tensor([0.0], dtype=torch.float32, device="cuda")
        ref0 = apply_top_k_top_p_pytorch(x.clone(), None, p0)
        out0 = top_p_mask_(x.clone(), p0)
        assert torch.equal(torch.isfinite(out0), torch.isfinite(ref0)), f"p=0 mismatch {dtype}"
    print("Tie-break & p=0 checks PASSED!")

def test_real_shape_equiv_and_bench():
    torch.manual_seed(0)
    B, V = 64, 130560
    logits = torch.randn(B, V, dtype=torch.bfloat16, device="cuda") * 2.0
    p = torch.full((B,), 0.95, dtype=torch.float32, device="cuda")
    ref = apply_top_k_top_p_pytorch(logits.clone(), None, p)
    out = top_p_mask_(logits.clone(), p)
    ref_mask = torch.isfinite(ref)
    out_mask = torch.isfinite(out)
    mismatch = (ref_mask != out_mask).sum().item()
    print(f"Real shape [64, 130560] bf16 mask mismatches: {mismatch} / {B*V}")

    # Benchmark
    for _ in range(5):
        top_p_mask_(logits.clone(), p)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        top_p_mask_(logits.clone(), p)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / iters
    print(f"top_p_mask_ [64, 130560] avg latency: {ms:.3f} ms/call")

if __name__ == "__main__":
    test_tie_break()
    test_real_shape_equiv_and_bench()
