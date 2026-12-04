# SPDX-License-Identifier: Apache-2.0
"""
Quest Page-Summary Sparse Page Selection for MetaX C500.
Keeps native BF16 KV Cache intact and feeds a compact_block_table into native
1.40 TB/s BF16 flash_attn_with_kvcache.
100% FULL CUDAGraph compatible (zero host sync, static shapes, exact lossless
passthrough whenever seq_len <= k_budget * page_size).
"""
import os
import re
import torch
import triton
import triton.language as tl

MAX_QUEST_PAGES = 1088  # covers up to 17,408 tokens at page_size=16 (16K + 1K gen)


def is_quest_enabled() -> bool:
    return os.environ.get("VLLM_FL_QUEST_SPARSE", "1").strip() not in ("0", "false", "False")


def parse_layer_idx(layer: torch.nn.Module | None, fallback_idx: int) -> int:
    if layer is not None:
        name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None) or ""
        m = re.search(r"layers\.(\d+)\.", str(name))
        if m:
            return int(m.group(1))
    return fallback_idx


def get_pyramid_k_budget(layer_idx: int, page_size: int) -> int:
    """Return compact page budget for layer_idx (0 means dense full attention)."""
    if page_size != 16:
        return 0
    if layer_idx < 6:
        return 0        # L0-L5: dense full attention for rock-solid early features
    if layer_idx < 24:
        return 256      # L6-L23: 4,096 tokens (100% lossless on 4K)
    return 128          # L24-L41: 2,048 tokens (deep layers highly sparse)


@triton.jit
def _mark_block_max_off_kernel(
    slot_map_ptr,      # [N] int64
    block_max_off_ptr, # [num_blocks] int32 (initialized to -1)
    num_tokens,
    PAGE_SIZE: tl.constexpr,
):
    """Pass 1: record the maximum slot offset written to each physical block."""
    tok = tl.program_id(0)
    if tok >= num_tokens:
        return
    slot = tl.load(slot_map_ptr + tok)
    if slot < 0:
        return
    blk = (slot // PAGE_SIZE).to(tl.int64)
    off = (slot % PAGE_SIZE).to(tl.int32)
    tl.atomic_max(block_max_off_ptr + blk, off)


@triton.jit
def _update_page_summary_kernel(
    key_cache_ptr,     # [num_blocks, PAGE_SIZE, H_KV, D] bf16
    k_min_ptr,         # [num_blocks, H_KV, D] bf16
    k_max_ptr,         # [num_blocks, H_KV, D] bf16
    page_valid_ptr,    # [num_blocks] int8
    slot_map_ptr,      # [N] int64
    block_max_off_ptr, # [num_blocks] int32
    num_tokens,
    stride_cb, stride_cs, stride_ch,
    stride_sb, stride_sh,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Pass 2: only the unique thread holding max_off for each physical block
    reduces key_cache[blk, 0..off] and resets block_max_off[blk] to -1.
    100% race-free even when same-block slots are non-adjacent in slot_mapping.
    """
    tok = tl.program_id(0)
    if tok >= num_tokens:
        return
    slot = tl.load(slot_map_ptr + tok)
    if slot < 0:
        return

    blk = (slot // PAGE_SIZE).to(tl.int64)
    off = (slot % PAGE_SIZE).to(tl.int32)
    if off != tl.load(block_max_off_ptr + blk):
        return

    s_offs = tl.arange(0, PAGE_SIZE)
    s_mask = s_offs <= off
    d_offs = tl.arange(0, HEAD_DIM)

    for h in tl.static_range(0, H_KV):
        base_c = blk * stride_cb + h * stride_ch
        vals = tl.load(
            key_cache_ptr + base_c + s_offs[:, None] * stride_cs + d_offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        v_min = tl.min(tl.where(s_mask[:, None], vals, 1e30), axis=0)
        v_max = tl.max(tl.where(s_mask[:, None], vals, -1e30), axis=0)

        base_s = blk * stride_sb + h * stride_sh
        tl.store(k_min_ptr + base_s + d_offs, v_min.to(tl.bfloat16))
        tl.store(k_max_ptr + base_s + d_offs, v_max.to(tl.bfloat16))

    tl.store(page_valid_ptr + blk, 1)
    tl.store(block_max_off_ptr + blk, -1)


@triton.jit
def _quest_score_pages_fused_kernel(
    q_ptr,          # [B, H_KV, GQA, D] bf16
    k_min_ptr,      # [num_blocks, H_KV, D] bf16
    k_max_ptr,      # [num_blocks, H_KV, D] bf16
    page_valid_ptr, # [num_blocks] int8
    bt_ptr,         # [B, max_bt_pages] int32
    seq_lens_ptr,   # [B] int32
    scores_ptr,     # [B, score_cols] float32
    stride_qb, stride_qh, stride_qg,
    stride_kb, stride_kh,
    stride_bt_b,
    stride_sc_b,
    score_cols,
    K_BUDGET: tl.constexpr,
    SINK_PAGES: tl.constexpr,
    LOCAL_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GQA: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    b = tl.program_id(0)
    p_tile = tl.program_id(1)

    seq_len = tl.load(seq_lens_ptr + b)
    n_pages = tl.cdiv(seq_len, PAGE_SIZE)

    p_offs = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
    col_mask = p_offs < score_cols

    # Fast exit for short sequences (<= K_BUDGET pages): no scoring needed
    if n_pages <= K_BUDGET:
        tl.store(scores_ptr + b * stride_sc_b + p_offs, -1e30, mask=col_mask)
        return

    p_valid = (p_offs < n_pages) & col_mask
    blk_ids = tl.load(bt_ptr + b * stride_bt_b + p_offs, mask=p_valid, other=0)

    d_offs = tl.arange(0, HEAD_DIM)
    g_offs = tl.arange(0, 16)
    g_mask = g_offs < GQA

    page_score = tl.full((BLOCK_P,), -1e30, dtype=tl.float32)

    for h in tl.static_range(0, H_KV):
        q = tl.load(
            q_ptr + b * stride_qb + h * stride_qh + g_offs[:, None] * stride_qg + d_offs[None, :],
            mask=g_mask[:, None], other=0.0,
        ).to(tl.float32)
        qp = tl.maximum(q, 0.0).to(tl.bfloat16)
        qn = tl.minimum(q, 0.0).to(tl.bfloat16)

        kmin = tl.load(
            k_min_ptr + blk_ids[:, None] * stride_kb + h * stride_kh + d_offs[None, :],
            mask=p_valid[:, None], other=0.0,
        ).to(tl.bfloat16)
        kmax = tl.load(
            k_max_ptr + blk_ids[:, None] * stride_kb + h * stride_kh + d_offs[None, :],
            mask=p_valid[:, None], other=0.0,
        ).to(tl.bfloat16)

        ub = tl.dot(kmax, tl.trans(qp)) + tl.dot(kmin, tl.trans(qn))
        ub = tl.where(g_mask[None, :], ub, -1e30)
        page_score = tl.maximum(page_score, tl.max(ub, axis=1))

    # Conservatively retain any page whose summary was not written via reshape_and_cache_flash
    # (e.g., externally loaded KV via offload/KV connector) so it is never silently scored as 0
    summary_ok = tl.load(page_valid_ptr + blk_ids, mask=p_valid, other=0) != 0
    page_score = tl.where(summary_ok, page_score, 1e19)

    is_last = p_offs == (n_pages - 1)
    is_anchor = (p_offs < SINK_PAGES) | ((p_offs >= (n_pages - LOCAL_PAGES)) & (~is_last))
    page_score = tl.where(is_anchor, 1e20, page_score)
    page_score = tl.where(p_valid & (~is_last), page_score, -1e30)

    tl.store(scores_ptr + b * stride_sc_b + p_offs, page_score, mask=col_mask)


@triton.jit
def _gather_compact_bt_kernel(
    bt_ptr,           # [B, max_bt_pages] int32
    top_idx_ptr,      # [B, K_BUDGET - 1] int64
    seq_lens_ptr,     # [B] int32
    compact_bt_ptr,   # [B, K_BUDGET] int32
    compact_lens_ptr, # [B] int32
    stride_bt_b,
    stride_ti_b,
    stride_cbt_b,
    K_BUDGET: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-kernel fused gather + last-page pinning + exact lossless short-seq passthrough."""
    b = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + b)
    n_pages = tl.cdiv(seq_len, PAGE_SIZE)

    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < K_BUDGET

    if n_pages <= K_BUDGET:
        # Exact lossless passthrough for short sequences (e.g. <= 4K / <= 2K)
        valid = k_offs < n_pages
        blks = tl.load(bt_ptr + b * stride_bt_b + k_offs, mask=valid, other=0)
        tl.store(compact_bt_ptr + b * stride_cbt_b + k_offs, blks, mask=k_mask)
        tl.store(compact_lens_ptr + b, seq_len)
    else:
        # Sparse compact selection: first K_BUDGET-1 from topk, last slot pinned to n_pages - 1
        is_last = k_offs == (K_BUDGET - 1)
        ti_mask = k_offs < (K_BUDGET - 1)
        idx = tl.load(top_idx_ptr + b * stride_ti_b + k_offs, mask=ti_mask, other=0)
        src_p = tl.where(is_last, n_pages - 1, idx)
        blks = tl.load(bt_ptr + b * stride_bt_b + src_p, mask=k_mask, other=0)
        tl.store(compact_bt_ptr + b * stride_cbt_b + k_offs, blks, mask=k_mask)
        last_rem = ((seq_len - 1) % PAGE_SIZE) + 1
        tl.store(compact_lens_ptr + b, (K_BUDGET - 1) * PAGE_SIZE + last_rem)


class QuestPageSummaryState:
    """Per-layer page summary cache + reusable static CUDAGraph-safe workspaces."""

    def __init__(self, layer_idx: int, num_blocks: int, num_kv_heads: int, head_size: int, page_size: int, device: torch.device):
        self.layer_idx = layer_idx
        self.k_budget = get_pyramid_k_budget(layer_idx, page_size)
        self.page_size = page_size
        self.sink_pages = 4
        self.local_pages = 32 if self.k_budget >= 256 else 16
        self.k_min = torch.zeros((num_blocks, num_kv_heads, head_size), dtype=torch.bfloat16, device=device)
        self.k_max = torch.zeros((num_blocks, num_kv_heads, head_size), dtype=torch.bfloat16, device=device)
        self._page_valid = torch.zeros((num_blocks,), dtype=torch.int8, device=device)
        self._block_max_off = torch.full((num_blocks,), -1, dtype=torch.int32, device=device)
        # Shared workspace buffers keyed by (B, score_cols) so FULL CUDAGraph sees static addresses
        self._workspaces: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def update(self, key_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        num_tokens = slot_mapping.shape[0]
        if num_tokens <= 0:
            return
        _mark_block_max_off_kernel[(num_tokens,)](
            slot_mapping, self._block_max_off, num_tokens,
            PAGE_SIZE=self.page_size, num_warps=1,
        )
        _update_page_summary_kernel[(num_tokens,)](
            key_cache, self.k_min, self.k_max, self._page_valid, slot_mapping, self._block_max_off, num_tokens,
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
            self.k_min.stride(0), self.k_min.stride(1),
            H_KV=key_cache.shape[2],
            HEAD_DIM=key_cache.shape[3],
            PAGE_SIZE=self.page_size,
            num_warps=2,
        )

    def select_compact(
        self,
        decode_query: torch.Tensor,  # [B, 1, H_Q, D] or [B, H_Q, D]
        decode_bt: torch.Tensor,     # [B, max_bt_pages] int32
        decode_seq_lens: torch.Tensor,  # [B] int32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if decode_query.ndim == 4:
            q = decode_query[:, 0]
        else:
            q = decode_query
        B, H_Q, D = q.shape
        H_KV = self.k_min.shape[1]
        GQA = H_Q // H_KV
        score_cols = min(decode_bt.shape[1], MAX_QUEST_PAGES)

        ws_key = (B, score_cols)
        ws = self._workspaces.get(ws_key)
        if ws is None:
            scores_buf = torch.empty((B, score_cols), dtype=torch.float32, device=q.device)
            compact_bt = torch.empty((B, self.k_budget), dtype=torch.int32, device=q.device)
            compact_lens = torch.empty((B,), dtype=torch.int32, device=q.device)
            ws = (scores_buf, compact_bt, compact_lens)
            self._workspaces[ws_key] = ws
        else:
            scores_buf, compact_bt, compact_lens = ws

        q4 = q.view(B, H_KV, GQA, D)
        BLOCK_P = 32
        _quest_score_pages_fused_kernel[(B, triton.cdiv(score_cols, BLOCK_P))](
            q4, self.k_min, self.k_max, self._page_valid, decode_bt, decode_seq_lens, scores_buf,
            q4.stride(0), q4.stride(1), q4.stride(2),
            self.k_min.stride(0), self.k_min.stride(1),
            decode_bt.stride(0), scores_buf.stride(0),
            score_cols,
            K_BUDGET=self.k_budget,
            SINK_PAGES=self.sink_pages,
            LOCAL_PAGES=self.local_pages,
            PAGE_SIZE=self.page_size,
            GQA=GQA,
            H_KV=H_KV,
            HEAD_DIM=D,
            BLOCK_P=BLOCK_P,
            num_warps=4,
        )

        top_idx = torch.topk(scores_buf, k=self.k_budget - 1, dim=-1, sorted=False).indices
        BLOCK_K = triton.next_power_of_2(self.k_budget)
        _gather_compact_bt_kernel[(B,)](
            decode_bt, top_idx, decode_seq_lens, compact_bt, compact_lens,
            decode_bt.stride(0), top_idx.stride(0), compact_bt.stride(0),
            K_BUDGET=self.k_budget,
            PAGE_SIZE=self.page_size,
            BLOCK_K=BLOCK_K,
            num_warps=2,
        )
        return compact_bt, compact_lens
