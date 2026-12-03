import inspect
import time
import torch
from vllm import _custom_ops as ops
from flag_gems.modules.rotary_embedding import gems_rope_forward
from vllm_fl.dispatch.backends.vendor.metax.impl.rotary_embedding import rotary_embedding_maca


def ref_rope_fp32(q, k, cos_sin_cache, positions, is_neox=True):
    """Exact FP32 reference RoPE matching vLLM cos_sin_cache layout."""
    q_f = q.float()
    k_f = k.float()
    head_size = q_f.shape[-1]
    cos, sin = cos_sin_cache.float().chunk(2, dim=-1)
    c = cos[positions].unsqueeze(1)
    s = sin[positions].unsqueeze(1)
    if is_neox:
        q1, q2 = q_f.chunk(2, dim=-1)
        k1, k2 = k_f.chunk(2, dim=-1)
        q_out = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1)
        k_out = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1)
    else:
        q1, q2 = q_f[..., ::2], q_f[..., 1::2]
        k1, k2 = k_f[..., ::2], k_f[..., 1::2]
        q_out = torch.stack([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1).flatten(-2)
        k_out = torch.stack([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1).flatten(-2)
    return q_out, k_out


def main():
    print("vllm._custom_ops.rotary_embedding signature:", inspect.signature(ops.rotary_embedding))
    print("vllm._custom_ops.reshape_and_cache_flash signature:", inspect.signature(ops.reshape_and_cache_flash))

    torch.manual_seed(0)
    head_size = 128
    block_size = 16
    max_pos = 16384
    num_blocks = 256
    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")

    for dtype in (torch.bfloat16, torch.float16):
        cos_sin_cache = torch.randn(max_pos, head_size, dtype=dtype, device="cuda")
        cos, sin = cos_sin_cache.chunk(2, dim=-1)

        for M, n_q, n_kv in [(1, 16, 2), (64, 16, 2), (2048, 16, 2), (64, 32, 8)]:
            q = torch.randn(M, n_q, head_size, dtype=dtype, device="cuda")
            k = torch.randn(M, n_kv, head_size, dtype=dtype, device="cuda")
            v = torch.randn(M, n_kv, head_size, dtype=dtype, device="cuda")
            positions = torch.randint(0, max_pos, (M,), dtype=torch.long, device="cuda")
            slot_mapping = torch.arange(M, dtype=torch.long, device="cuda")
            if M >= 4:
                slot_mapping[-2:] = -1  # test CUDAGraph padding slots

            q_ref, k_ref = ref_rope_fp32(q, k, cos_sin_cache, positions, is_neox=True)

            # 1) Current FlagGems path
            q_fg, k_fg = gems_rope_forward(q.clone(), k.clone(), cos, sin, position_ids=positions, rotary_interleaved=False, inplace=True)
            kc_fg = torch.full((num_blocks, block_size, n_kv, head_size), -99.0, dtype=dtype, device="cuda")
            vc_fg = torch.full((num_blocks, block_size, n_kv, head_size), -99.0, dtype=dtype, device="cuda")
            ops.reshape_and_cache_flash(k_fg, v, kc_fg, vc_fg, slot_mapping, "auto", k_scale, v_scale)

            # 2) Native vllm._custom_ops.rotary_embedding path
            q_nat = q.clone().view(M, n_q * head_size)
            k_nat = k.clone().view(M, n_kv * head_size)
            ops.rotary_embedding(positions, q_nat, k_nat, head_size, cos_sin_cache, True)
            q_nat = q_nat.view(M, n_q, head_size)
            k_nat = k_nat.view(M, n_kv, head_size)
            kc_nat = torch.full((num_blocks, block_size, n_kv, head_size), -99.0, dtype=dtype, device="cuda")
            vc_nat = torch.full((num_blocks, block_size, n_kv, head_size), -99.0, dtype=dtype, device="cuda")
            ops.reshape_and_cache_flash(k_nat, v, kc_nat, vc_nat, slot_mapping, "auto", k_scale, v_scale)

            # Check untouched KV slots are strictly unchanged
            valid_slots = slot_mapping[slot_mapping >= 0]
            touched = torch.zeros(num_blocks * block_size, dtype=torch.bool, device="cuda")
            touched[valid_slots] = True
            kc_nat_flat = kc_nat.view(-1, n_kv, head_size)
            assert (kc_nat_flat[~touched] == -99.0).all().item(), "Untouched KV slots modified!"

            err_fg = max((q_fg.float() - q_ref).abs().max().item(), (k_fg.float() - k_ref).abs().max().item())
            err_nat = max((q_nat.float() - q_ref).abs().max().item(), (k_nat.float() - k_ref).abs().max().item())
            print(f"[{dtype} M={M:4d} Q={n_q:2d} KV={n_kv}] err_vs_fp32: flagos={err_fg:.5f}, native={err_nat:.5f}")

    # Test if current rotary_embedding_maca wrapper works as-is
    try:
        q_t = torch.randn(64, 16, head_size, dtype=torch.bfloat16, device="cuda")
        k_t = torch.randn(64, 2, head_size, dtype=torch.bfloat16, device="cuda")
        cs_t = torch.randn(max_pos, head_size, dtype=torch.bfloat16, device="cuda")
        c_t, s_t = cs_t.chunk(2, dim=-1)
        pos_t = torch.arange(64, dtype=torch.long, device="cuda")
        rotary_embedding_maca(None, q_t, k_t, c_t, s_t, pos_t, False, True)
        print("rotary_embedding_maca wrapper: OK as-is")
    except Exception as e:
        print(f"rotary_embedding_maca wrapper FAILED as-is: {type(e).__name__}: {e}")

    # Latency benchmark on MiniCPM5-2B shapes (Q=16, KV=2, head=128, bf16)
    print("\n=== Latency Benchmark (MiniCPM5-2B: Q=16, KV=2, head=128, bf16) ===")
    cs = torch.randn(max_pos, head_size, dtype=torch.bfloat16, device="cuda")
    cos, sin = cs.chunk(2, dim=-1)
    kc = torch.empty((num_blocks, block_size, 2, head_size), dtype=torch.bfloat16, device="cuda")
    vc = torch.empty((num_blocks, block_size, 2, head_size), dtype=torch.bfloat16, device="cuda")

    for M in (64, 2048):
        q = torch.randn(M, 16, head_size, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(M, 2, head_size, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(M, 2, head_size, dtype=torch.bfloat16, device="cuda")
        pos = torch.arange(M, dtype=torch.long, device="cuda")
        slots = torch.arange(M, dtype=torch.long, device="cuda")

        def run_flagos():
            qf, kf = gems_rope_forward(q, k, cos, sin, position_ids=pos, rotary_interleaved=False, inplace=False)
            ops.reshape_and_cache_flash(kf, v, kc, vc, slots, "auto", k_scale, v_scale)

        def run_native():
            qn = q.view(M, 16 * head_size)
            kn = k.view(M, 2 * head_size)
            ops.rotary_embedding(pos, qn, kn, head_size, cs, True)
            ops.reshape_and_cache_flash(k, v, kc, vc, slots, "auto", k_scale, v_scale)

        def run_cache_only():
            ops.reshape_and_cache_flash(k, v, kc, vc, slots, "auto", k_scale, v_scale)

        for fn in (run_flagos, run_native, run_cache_only):
            for _ in range(10):
                fn()
        torch.cuda.synchronize()

        iters = 200
        res = []
        for name, fn in [("flagos_rope+cache", run_flagos), ("native_rope+cache", run_native), ("cache_only", run_cache_only)]:
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) * 1e6 / iters
            res.append((name, us))
        print(f"M={M:4d}: " + " | ".join(f"{n}={u:.1f} us (x42={u*42/1000:.2f} ms)" for n, u in res))


if __name__ == "__main__":
    main()
