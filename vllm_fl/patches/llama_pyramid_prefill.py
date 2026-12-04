# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Length-Adaptive Smart Pyramid Prefill (kept-only o_proj + MLP) for LlamaForCausalLM.

Design:
  - Triggers ONLY on long prefill steps (num_prefills > 0, num_prefill_tokens >= 1536,
    max_query_len > 1024):
      * Pure Decode (FULL CUDAGraph) takes the 100% untouched compiled path.
      * Short prompts (e.g. math_500 max 272 tok) take the 100% untouched path (0 accuracy impact).
      * Length-adaptive pyramid schedules:
          - 4K bucket (max_q <= 4096): L12=45%, L24=20% (higher retention for dense 4K prompts).
          - 16K+ bucket (max_q > 4096): L8=50%, L16=25%, L24=12%, L32=8% (smooth 4-stage decay).
  - Keeps QKV + Attention full so every KV cache slot is written cleanly (zero stale-KV holes,
    100% compatible with Quest v5_fast4k Decode).
  - Zero GPU-to-CPU sync (.tolist()/.item() eliminated completely) and mathematically
    guarantees every Decode token, Sink (64), Local (192), and every prefill request's
    last 16 tokens are retained even in heavy multi-prefill batches.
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
    """Zero-host-sync selection of sorted 1D int64 indices in [0 .. D + P - 1].
    Guarantees:
      - 100% retention of all decode tokens, Sink (64), Local (192), and
        the last 16 tokens of every prefill request in multi-prefill batches.
      - Strict monotonic nesting: when prev_kept_idx is provided, candidates are
        restricted to prev_kept_idx so previously pruned tokens are NEVER re-selected."""
    device = q.device
    P = num_prefill
    D = num_decode
    sink = min(_SINK_TOKENS, P)
    local = min(_LOCAL_TOKENS, P)

    prev_pref: torch.Tensor | None = None
    pool_size = P
    if prev_kept_idx is not None:
        # kept_idx is sorted with all D decode tokens [0..D-1] at positions [0..D-1]
        prev_pref = prev_kept_idx[D:] - D
        pool_size = int(prev_pref.numel())

    # Pure-Python upper bound on mandatory prefill tokens (zero GPU sync):
    # guarantees effective_keep >= actual count of must_keep tokens so topk NEVER
    # drops any mandatory sink, local, or per-request tail token.
    max_must = sink + local + (num_prefills * _REQ_TAIL_TOKENS if num_prefills > 1 else 0)
    effective_keep = min(pool_size, max(int(P * keep_ratio), max_must))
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
    q_mat = q_win.permute(1, 0, 2, 3).reshape(h_kv, w * gqa, head_dim)
    k_mat = k_pref.permute(1, 2, 0)
    scores = torch.bmm(q_mat, k_mat).amax(dim=(0, 1)).to(torch.float32)  # [P]

    # Build mandatory keep mask 100% on GPU (zero .tolist() / .item() host sync)
    must_i32 = torch.zeros(P, dtype=torch.int32, device=device)
    must_i32[:sink] = 1
    must_i32[P - local :] = 1

    if num_prefills > 1 and query_start_loc is not None and query_start_loc.numel() > 2:
        ends = query_start_loc[1:].to(torch.long) - D  # [num_reqs]
        is_pref_end = (ends > 0) & (ends <= P)
        tail_offs = torch.arange(1, _REQ_TAIL_TOKENS + 1, dtype=torch.long, device=device)
        cand_idx = ends[:, None] - tail_offs[None, :]  # [num_reqs, 16]
        cand_valid = is_pref_end[:, None] & (cand_idx >= 0) & (cand_idx < P)
        safe_idx = cand_idx.clamp(0, P - 1).reshape(-1)
        must_i32.index_add_(0, safe_idx, cand_valid.reshape(-1).to(torch.int32))

    scores = torch.where(must_i32 > 0, torch.full_like(scores, float("inf")), scores)
    if prev_pref is not None:
        active_mask = torch.zeros(P, dtype=torch.bool, device=device)
        active_mask[prev_pref] = True
        scores = torch.where(active_mask, scores, torch.full_like(scores, float("-inf")))

    top_pref = torch.topk(scores, k=effective_keep, sorted=False).indices + D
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
        # 1. Input LayerNorm
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        # 2. QKV + RoPE + Attention (full tokens -> clean hole-free KV cache)
        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = attn.rotary_emb(positions, q, k)
        attn_output = attn.attn(q, k, v)

        # 3. o_proj + post_attention_layernorm + MLP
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

        # 4. At pyramid boundary layers, compute kept_idx for next stage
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
        "Enabled Length-Adaptive Pyramid Prefill (4K: L12=45%%/L24=20%%; "
        "16K: L8=50%%/L16=25%%/L24=12%%/L32=8%%) for LlamaForCausalLM "
        "(prefill >= %d tok, max_q > %d, zero host sync).",
        _MIN_PREFILL_TOKENS,
        _MIN_MAX_QUERY_LEN,
    )
    return True
