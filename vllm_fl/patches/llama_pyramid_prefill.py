# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Length-Adaptive Smart Pyramid Prefill v4 (kept-only o_proj + MLP) for LlamaForCausalLM.

Fixes v3 per-step FlagGems/Triton autotune stalls:
  - Uses 2D torch.mm (routed directly to mcBLAS, zero Triton autotune) instead of torch.bmm.
  - Pads scores to static bucket P_pad (4096 / 8192) before topk so topk/sort never
    re-autotunes on varying P = 4096 - D.
  - Rounds total kept rows (D + effective_keep) up to a multiple of 256 so o_proj /
    post_attention_layernorm / mlp / index_select / index_copy_ only ever see <= 6
    static row counts across the entire 4K + 16K run (zero per-step recompilation).
  - Preserves all v3 correctness guarantees: zero host sync (.tolist()/.item()),
    100% retention of all decode + sink + local + per-request tail tokens, and strict
    monotonic nesting across stages (S4 <= S3 <= S2 <= S1).
"""
import logging
import os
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


def is_pyramid_prefill_enabled() -> bool:
    return os.environ.get("VLLM_FL_PYRAMID_PREFILL", "1").strip() not in (
        "0", "false", "False", "off", "OFF",
    )


def get_pyramid_schedule(max_query_len: int) -> dict[int, float]:
    return _SCHEDULE_16K if max_query_len > 4096 else _SCHEDULE_4K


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
    """Zero-host-sync, static-bucketed selection of sorted 1D int64 indices in [0 .. D + P - 1]."""
    device = q.device
    P = num_prefill
    D = num_decode
    sink = min(_SINK_TOKENS, P)
    local = min(_LOCAL_TOKENS, P)

    prev_pref: torch.Tensor | None = None
    pool_size = P
    if prev_kept_idx is not None:
        prev_pref = prev_kept_idx[D:] - D
        pool_size = int(prev_pref.numel())

    # Round total kept rows (D + effective_keep) up to a multiple of _ROW_BUCKET (256)
    # so downstream o_proj / layernorm / mlp / index ops hit only a handful of static shapes.
    max_must = sink + local + (num_prefills * _REQ_TAIL_TOKENS if num_prefills > 1 else 0)
    raw_pref_keep = max(int(P * keep_ratio), max_must)
    desired_total = ((D + raw_pref_keep + _ROW_BUCKET - 1) // _ROW_BUCKET) * _ROW_BUCKET
    effective_keep = min(pool_size, max(raw_pref_keep, desired_total - D))

    if prev_kept_idx is not None and effective_keep >= pool_size:
        return prev_kept_idx
    if prev_kept_idx is None and effective_keep >= P:
        return torch.arange(D + P, dtype=torch.long, device=device)

    h_kv = k.shape[-1] // head_dim
    gqa = q.shape[-1] // k.shape[-1]

    q_pref = q[D : D + P].view(P, h_kv, gqa, head_dim)
    k_pref = k[D : D + P].view(P, h_kv, head_dim)

    w = min(_OBS_WINDOW, P)
    q_win = q_pref[P - w : P]  # [w, h_kv, gqa, head_dim]

    # Use 2D torch.mm (mcBLAS, zero FlagGems bmm Triton autotune) over H_KV=2 heads
    scores: torch.Tensor | None = None
    for h in range(h_kv):
        qh = q_win[:, h].reshape(w * gqa, head_dim).contiguous()
        kh = k_pref[:, h].transpose(0, 1).contiguous()
        sh = torch.mm(qh, kh).amax(dim=0)  # [P]
        scores = sh if scores is None else torch.maximum(scores, sh)
    scores = scores.to(torch.float32)

    # Build mandatory keep mask 100% on GPU (zero .tolist() / .item() host sync)
    must_i32 = torch.zeros(P, dtype=torch.int32, device=device)
    must_i32[:sink] = 1
    must_i32[P - local :] = 1

    if num_prefills > 1 and query_start_loc is not None and query_start_loc.numel() > 2:
        ends = query_start_loc[1:].to(torch.long) - D
        is_pref_end = (ends > 0) & (ends <= P)
        tail_offs = torch.arange(1, _REQ_TAIL_TOKENS + 1, dtype=torch.long, device=device)
        cand_idx = ends[:, None] - tail_offs[None, :]
        cand_valid = is_pref_end[:, None] & (cand_idx >= 0) & (cand_idx < P)
        safe_idx = cand_idx.clamp(0, P - 1).reshape(-1)
        must_i32.index_add_(0, safe_idx, cand_valid.reshape(-1).to(torch.int32))

    scores = torch.where(must_i32 > 0, torch.full_like(scores, float("inf")), scores)
    if prev_pref is not None:
        active_mask = torch.zeros(P, dtype=torch.bool, device=device)
        active_mask[prev_pref] = True
        scores = torch.where(active_mask, scores, torch.full_like(scores, float("-inf")))

    # Pad scores to fixed power-of-2 bucket (4096 / 8192 / next_pow2) so topk never
    # triggers per-step Triton autotuning on varying P = 4096 - D.
    p_pad = 4096 if P <= 4096 else (8192 if P <= 8192 else 1 << (P - 1).bit_length())
    if p_pad > P:
        scores_pad = torch.full((p_pad,), float("-inf"), dtype=torch.float32, device=device)
        scores_pad[:P] = scores
    else:
        scores_pad = scores

    # Because effective_keep <= pool_size <= P and all padded entries are -inf,
    # topk indices are strictly in [0, P - 1].
    top_pref = torch.topk(scores_pad, k=effective_keep, sorted=False).indices + D
    if D > 0:
        dec_idx = torch.arange(D, dtype=torch.long, device=device)
        kept = torch.cat([dec_idx, top_pref], dim=0)
    else:
        kept = top_pref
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
    """Eager forward through LlamaModel with length-adaptive kept-only o_proj + MLP."""
    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        hidden_states = model.embed_input_ids(input_ids)
    residual = None
    kept_idx: torch.Tensor | None = None
    schedule = get_pyramid_schedule(max_query_len)

    for idx, layer in enumerate(model.layers):
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = attn.rotary_emb(positions, q, k)
        attn_output = attn.attn(q, k, v)

        if kept_idx is None:
            attn_out, _ = attn.o_proj(attn_output)
            hidden_states, residual = layer.post_attention_layernorm(attn_out, residual)
            hidden_states = layer.mlp(hidden_states)
        else:
            attn_kept = attn_output.index_select(0, kept_idx)
            res_kept = residual.index_select(0, kept_idx)
            o_kept, _ = attn.o_proj(attn_kept)
            hs_kept, res_kept = layer.post_attention_layernorm(o_kept, res_kept)
            mlp_kept = layer.mlp(hs_kept)
            hidden_states.zero_()
            hidden_states.index_copy_(0, kept_idx, mlp_kept)
            residual.index_copy_(0, kept_idx, res_kept)

        next_ratio = schedule.get(idx)
        if next_ratio is not None:
            head_dim = getattr(attn, "head_dim", None) or getattr(attn.attn, "head_size", 128)
            kept_idx = _select_kept_indices(
                q, k, head_dim, num_decode, num_prefill, num_prefills, next_ratio, query_start_loc,
                prev_kept_idx=kept_idx,
            )

    hidden_states, _ = model.norm(hidden_states, residual)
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
        "Enabled Length-Adaptive Pyramid Prefill v4 (4K: L12=45%%/L24=20%%; "
        "16K: L8=50%%/L16=25%%/L24=12%%/L32=8%%; 256-bucketed, mcBLAS mm, zero host sync).",
    )
    return True
