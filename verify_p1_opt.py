#!/usr/bin/env python3
"""Verify P1 optimizations on C500: direct_out numerical equivalence + lm_head NN top-1/top-5."""
import torch
import torch.nn.functional as F
from vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils import (
    flash_attn_varlen_func,
    flash_attn_varlen_func_out,
    flash_attn_with_kvcache,
    flash_attn_with_kvcache_out,
)

torch.manual_seed(42)
device = "cuda"
dtype = torch.bfloat16

print("=== 1. Verify flash_attn_varlen_func_out (Prefill M=2048) ===")
q = torch.randn(2048, 16, 128, device=device, dtype=dtype)
num_blocks, block_size, num_kv_heads, head_dim = 64, 16, 2, 128
k_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype)
v_cache = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device=device, dtype=dtype)
cu_q = torch.tensor([0, 2048], device=device, dtype=torch.int32)
cu_k = torch.tensor([0, 2048], device=device, dtype=torch.int32)
block_table = torch.arange(128, device=device, dtype=torch.int32).clamp(max=num_blocks - 1).unsqueeze(0)

ref_p = flash_attn_varlen_func(
    q=q, k=k_cache, v=v_cache, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
    max_seqlen_q=2048, max_seqlen_k=2048, causal=True, block_table=block_table,
)
out_p = torch.empty_like(ref_p)
flash_attn_varlen_func_out(
    q=q, k=k_cache, v=v_cache, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
    max_seqlen_q=2048, max_seqlen_k=2048, out=out_p, causal=True, block_table=block_table,
)
print("prefill max_abs_diff:", (out_p - ref_p).abs().max().item(), "allclose:", torch.allclose(out_p, ref_p, atol=1e-2, rtol=1e-2))

print("=== 2. Verify flash_attn_with_kvcache_out (Decode B=64) ===")
qd = torch.randn(64, 1, 16, 128, device=device, dtype=dtype)
bt_d = torch.randint(0, num_blocks, (64, 16), device=device, dtype=torch.int32)
seq_d = torch.full((64,), 256, device=device, dtype=torch.int32)
ref_d = flash_attn_with_kvcache(q=qd, k_cache=k_cache, v_cache=v_cache, block_table=bt_d, cache_seqlens=seq_d, causal=True)
out_d = torch.empty_like(ref_d)
flash_attn_with_kvcache_out(q=qd, k_cache=k_cache, v_cache=v_cache, out=out_d, block_table=bt_d, cache_seqlens=seq_d, causal=True)
print("decode max_abs_diff:", (out_d - ref_d).abs().max().item(), "allclose:", torch.allclose(out_d, ref_d, atol=1e-2, rtol=1e-2))

print("=== 3. Verify lm_head NN (M=64, N=130560, K=2048) greedy top-1 / top-5 ===")
x = torch.randn(64, 2048, device=device, dtype=dtype) * 0.02
w_nt = torch.randn(130560, 2048, device=device, dtype=dtype) * 0.02
w_nn = w_nt.t().contiguous()
logits_ref = F.linear(x, w_nt)
logits_nn = torch.mm(x, w_nn)
max_diff = (logits_nn - logits_ref).abs().max().item()
top1_match = (logits_nn.argmax(dim=-1) == logits_ref.argmax(dim=-1)).float().mean().item()
top5_ref = logits_ref.topk(5, dim=-1).indices
top5_nn = logits_nn.topk(5, dim=-1).indices
top5_match = (top5_nn == top5_ref).all(dim=-1).float().mean().item()
print(f"lm_head max_abs_diff={max_diff:.6f}, top1_match={top1_match*100:.1f}%, top5_exact_match={top5_match*100:.1f}%")
