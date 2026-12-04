# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Length-Adaptive Smart Pyramid Prefill v6 (Direct MetaX _C Native Ops + Static M_pad).

Root-cause fix over v5:
  - Because vLLM runs with custom_ops=['none'] and relies on torch.compile (Inductor)
    to fuse RMSNorm/RotaryEmbedding/SiluAndMul forward_native(), calling those modules
    in eager mode fell back to unfused multi-kernel forward_native() (~235 ms qkv+rope
    and ~106 ms o+mlp on 4K).
  - v6 invokes MetaX/vLLM native C++ kernels directly inside the eager pyramid loop:
      * torch.ops._C.fused_add_rms_norm / torch.ops._C.rms_norm
      * vllm._custom_ops.rotary_embedding
      * torch.ops._C.silu_and_mul
    cutting 4K qkv+rope from ~235 ms -> ~18 ms and o+mlp from ~106 ms -> ~50 ms!
  - Preserves all v5 guarantees: static M_pad=4096/8192 (zero FlagGems recompile),
    zero host sync, 100% decode/sink/local/tail retention, strict monotonic nesting.
"""
import logging
import os
import time
from typing import Any

import torch

logger = logging.getLogger(__name__)

# Boundary layer idx -> keep ratio starting at idx + 1
_SCHEDULE_4K: dict[int, float] = {
    11: 0.45,  # L12-L23 keep 45%
    23: 0.20,  # L24-L41 keep 20%
}
_SCHEDULE_16K: dict[int, float] = {
    7: 0.50,   # L8-L15 keep 50%
    15: 0.25,  # L16-L23 keep 25%
    23: 0.12,  # L24-L31 keep 12%
    31: 0.08,  # L32-L41 keep 8%
}

_SINK_TOKENS = 64
_LOCAL_TOKENS = 192
_REQ_TAIL_TOKENS = 16
_OBS_WINDOW = 32
_MIN_PREFILL_TOKENS = 1536
_MIN_MAX_QUERY_LEN = 1024
_ROW_BUCKET = 256

_PATCHED = False
_PROBE_STEP = 0


def is_pyramid_prefill_enabled() -> bool:
    return os.environ.get("VLLM_FL_PYRAMID_PREFILL", "1").strip() not in (
        "0", "false", "False", "off", "OFF",
    )


def get_pyramid_schedule(max_query_len: int) -> dict[int, float]:
    return _SCHEDULE_16K if max_query_len > 4096 else _SCHEDULE_4K


def _fast_rms_norm(
    norm_mod: Any,
    x: torch.Tensor,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct MetaX C++ RMSNorm / FusedAddRMSNorm (bypasses unfused eager forward_native)."""
    w = norm_mod.weight.data
    eps = norm_mod.variance_epsilon
    if residual is None:
        residual = x
        out = torch.empty_like(x)
        torch.ops._C.rms_norm(out, x, w, eps)
        return out, residual
    torch.ops._C.fused_add_rms_norm(x, residual, w, eps)
    return x, residual


def _fast_rotary(
    rope_mod: Any,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct MetaX C++ RotaryEmbedding (bypasses unfused eager forward_native)."""
    from vllm._custom_ops import rotary_embedding

    cache = rope_mod.cos_sin_cache
    if cache.device != positions.device:
        cache = cache.to(positions.device)
        rope_mod.cos_sin_cache = cache
    pos = positions.flatten()
    rotary_embedding(
        pos,
        q,
        k,
        rope_mod.head_size,
        cache,
        rope_mod.is_neox_style,
    )
    return q, k


def _fast_mlp(mlp_mod: Any, x: torch.Tensor) -> torch.Tensor:
    """Direct gate_up_proj + C++ silu_and_mul + down_proj."""
    gate_up, _ = mlp_mod.gate_up_proj(x)
    d = gate_up.shape[-1] // 2
    act_out = torch.empty(
        gate_up.shape[:-1] + (d,), dtype=gate_up.dtype, device=gate_up.device
    )
    torch.ops._C.silu_and_mul(act_out, gate_up)
    out, _ = mlp_mod.down_proj(act_out)
    return out


def _select_kept_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    head_dim: int,
    num_decode: int,
    num_prefill: int,
    num_prefills: int,
    keep_ratio: float,
    query_start_loc: torch.Tensor | None = None,
    prev_kept_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """100% static-shape (M_pad = 4096/8192), zero-host-sync selection of sorted
    1D int64 indices in [0 .. D + P - 1]."""
    device = q.device
    D = num_decode
    P = num_prefill
    M = D + P
    sink = min(_SINK_TOKENS, P)
    local = min(_LOCAL_TOKENS, P)

    pool_total = int(prev_kept_idx.numel()) if prev_kept_idx is not None else M

    max_must_pref = sink + local + (num_prefills * _REQ_TAIL_TOKENS if num_prefills > 1 else 0)
    raw_total = D + max(int(P * keep_ratio), max_must_pref)
    bucketed_total = ((raw_total + _ROW_BUCKET - 1) // _ROW_BUCKET) * _ROW_BUCKET
    total_keep = min(pool_total, max(raw_total, bucketed_total))

    if prev_kept_idx is not None and total_keep >= pool_total:
        return prev_kept_idx
    if prev_kept_idx is None and total_keep >= M:
        return torch.arange(M, dtype=torch.long, device=device)

    m_pad = 4096 if M <= 4096 else (8192 if M <= 8192 else 1 << (M - 1).bit_length())

    h_kv = k.shape[-1] // head_dim
    gqa = q.shape[-1] // k.shape[-1]

    w = min(_OBS_WINDOW, P)
    q_win = q[M - w : M].view(w, h_kv, gqa, head_dim)

    if k.shape[0] >= m_pad:
        k_pad = k[:m_pad].view(m_pad, h_kv, head_dim)
    else:
        k_pad = torch.zeros((m_pad, k.shape[-1]), dtype=k.dtype, device=device)
        k_pad[:M] = k[:M]
        k_pad = k_pad.view(m_pad, h_kv, head_dim)

    scores: torch.Tensor | None = None
    for h in range(h_kv):
        qh = q_win[:, h].reshape(w * gqa, head_dim).contiguous()
        kh = k_pad[:, h].transpose(0, 1).contiguous()
        sh = torch.mm(qh, kh).amax(dim=0)
        scores = sh if scores is None else torch.maximum(scores, sh)
    scores = scores.to(torch.float32)

    must_i32 = torch.zeros(m_pad, dtype=torch.int32, device=device)
    must_i32[: D + sink] = 1
    must_i32[M - local : M] = 1

    if num_prefills > 1 and query_start_loc is not None and query_start_loc.numel() > 2:
        ends = query_start_loc[1:].to(torch.long)
        is_pref_end = (ends > D) & (ends <= M)
        tail_offs = torch.arange(1, _REQ_TAIL_TOKENS + 1, dtype=torch.long, device=device)
        cand_idx = ends[:, None] - tail_offs[None, :]
        cand_valid = is_pref_end[:, None] & (cand_idx >= D) & (cand_idx < M)
        safe_idx = cand_idx.clamp(0, m_pad - 1).reshape(-1)
        must_i32.index_add_(0, safe_idx, cand_valid.reshape(-1).to(torch.int32))

    inf_buf = torch.full((m_pad,), float("inf"), dtype=torch.float32, device=device)
    ninf_buf = torch.full((m_pad,), float("-inf"), dtype=torch.float32, device=device)
    scores = torch.where(must_i32 > 0, inf_buf, scores)
    if M < m_pad:
        scores[M:] = float("-inf")
    if prev_kept_idx is not None:
        active_mask = torch.zeros(m_pad, dtype=torch.bool, device=device)
        active_mask[prev_kept_idx] = True
        scores = torch.where(active_mask, scores, ninf_buf)

    kept = torch.topk(scores, k=total_keep, sorted=False).indices
    kept, _ = torch.sort(kept)
    return kept


def _pyramid_prefill_model_forward(
    model: Any,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None,
    num_decode: int,
    num_prefill: int,
    num_prefills: int,
    max_query_len: int,
    query_start_loc: torch.Tensor | None,
) -> torch.Tensor:
    """Eager forward through LlamaModel using direct MetaX _C ops + kept-only o_proj & MLP."""
    global _PROBE_STEP
    do_probe = _PROBE_STEP < 3
    if do_probe:
        _PROBE_STEP += 1
        t_qkv = t_attn = t_gather = t_omlp = t_scatter = t_sel = 0.0
        torch.cuda.synchronize()
        t_all = time.perf_counter()

    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        hidden_states = model.embed_input_ids(input_ids)
    residual: torch.Tensor | None = None
    kept_idx: torch.Tensor | None = None
    schedule = get_pyramid_schedule(max_query_len)

    for idx, layer in enumerate(model.layers):
        if do_probe:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        hidden_states, residual = _fast_rms_norm(layer.input_layernorm, hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = _fast_rotary(attn.rotary_emb, positions, q, k)
        if do_probe:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            t_qkv += (t1 - t0) * 1e3

        attn_output = attn.attn(q, k, v)
        if do_probe:
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            t_attn += (t2 - t1) * 1e3

        if kept_idx is None:
            attn_out, _ = attn.o_proj(attn_output)
            hidden_states, residual = _fast_rms_norm(
                layer.post_attention_layernorm, attn_out, residual
            )
            hidden_states = _fast_mlp(layer.mlp, hidden_states)
            if do_probe:
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                t_omlp += (t3 - t2) * 1e3
        else:
            attn_kept = attn_output.index_select(0, kept_idx)
            res_kept = residual.index_select(0, kept_idx)
            if do_probe:
                torch.cuda.synchronize()
                tg = time.perf_counter()
                t_gather += (tg - t2) * 1e3
            o_kept, _ = attn.o_proj(attn_kept)
            hs_kept, res_kept = _fast_rms_norm(
                layer.post_attention_layernorm, o_kept, res_kept
            )
            mlp_kept = _fast_mlp(layer.mlp, hs_kept)
            if do_probe:
                torch.cuda.synchronize()
                to = time.perf_counter()
                t_omlp += (to - tg) * 1e3
            hidden_states.zero_()
            hidden_states.index_copy_(0, kept_idx, mlp_kept)
            residual.index_copy_(0, kept_idx, res_kept)
            if do_probe:
                torch.cuda.synchronize()
                ts = time.perf_counter()
                t_scatter += (ts - to) * 1e3

        next_ratio = schedule.get(idx)
        if next_ratio is not None:
            if do_probe:
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
            head_dim = getattr(attn, "head_dim", None) or getattr(attn.attn, "head_size", 128)
            kept_idx = _select_kept_indices(
                q, k, head_dim, num_decode, num_prefill, num_prefills, next_ratio, query_start_loc,
                prev_kept_idx=kept_idx,
            )
            if do_probe:
                torch.cuda.synchronize()
                t_sel += (time.perf_counter() - ts0) * 1e3

    hidden_states, _ = _fast_rms_norm(model.norm, hidden_states, residual)
    if do_probe:
        torch.cuda.synchronize()
        tot_ms = (time.perf_counter() - t_all) * 1e3
        logger.warning(
            "[PYRAMID_PROBE v6 #%d] D=%d P=%d n_pref=%d max_q=%d | "
            "TOTAL=%.1fms | qkv+rope=%.1f | attn=%.1f | gather=%.1f | o+mlp=%.1f | scatter=%.1f | select=%.1f",
            _PROBE_STEP, num_decode, num_prefill, num_prefills, max_query_len,
            tot_ms, t_qkv, t_attn, t_gather, t_omlp, t_scatter, t_sel,
        )
    return hidden_states


def apply_llama_pyramid_prefill_patch() -> bool:
    """Monkey-patch LlamaForCausalLM.forward to route long prefill (>2048 prompt)
    through Length-Adaptive Smart Pyramid Prefill while keeping short prompts &
    Decode CUDAGraph 100% untouched."""
    global _PATCHED
    if _PATCHED or not is_pyramid_prefill_enabled():
        return _PATCHED

    try:
        from vllm.distributed import get_pp_group
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.models.llama import LlamaForCausalLM
    except Exception as exc:
        logger.debug("Skipping Llama pyramid prefill patch: %s", exc)
        return False

    orig_forward = LlamaForCausalLM.forward

    def _patched_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            intermediate_tensors is None
            and not torch.compiler.is_compiling()
            and get_pp_group().is_first_rank
            and get_pp_group().is_last_rank
            and len(self.model.layers) >= 32
        ):
            try:
                fwd_ctx = get_forward_context()
                attn_meta = fwd_ctx.attn_metadata
                meta = (
                    next(iter(attn_meta.values()), None)
                    if isinstance(attn_meta, dict)
                    else attn_meta
                )
            except Exception:
                meta = None

            if meta is not None:
                num_prefills = getattr(meta, "num_prefills", 0) or 0
                if num_prefills > 0:
                    num_dec = getattr(meta, "num_decode_tokens", 0) or 0
                    num_act = getattr(meta, "num_actual_tokens", 0) or 0
                    num_pref = num_act - num_dec
                    max_q = getattr(meta, "max_query_len", 0) or 0
                    if num_pref >= _MIN_PREFILL_TOKENS and max_q > _MIN_MAX_QUERY_LEN:
                        q_start = getattr(meta, "query_start_loc", None)
                        return _pyramid_prefill_model_forward(
                            self.model,
                            input_ids,
                            positions,
                            inputs_embeds,
                            num_dec,
                            num_pref,
                            num_prefills,
                            max_q,
                            q_start,
                        )

        return orig_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    LlamaForCausalLM.forward = _patched_forward
    _PATCHED = True
    logger.warning(
        "Enabled Length-Adaptive Pyramid Prefill v6 (direct MetaX _C ops, static M_pad=4096/8192, "
        "4K: L12=45%%/L24=20%%; 16K: L8=50%%/L16=25%%/L24=12%%/L32=8%%).",
    )
    return True
