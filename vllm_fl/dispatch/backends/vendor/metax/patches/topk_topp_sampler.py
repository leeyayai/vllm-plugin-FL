# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

# vLLM's Triton topk_topp kernel fails to compile on MetaX
# (PassManager::run failed in ttgir stage). Route sampling through
# FlagGems' sort-free top_p_mask_ (for pure top-p) and topk-pruned
# filtering (when top-k is specified), with PyTorch fallback.

import torch
import vllm.v1.sample.ops.topk_topp_sampler as topk_topp_sampler

try:
    from flag_gems.fused.top_p_mask import top_p_mask_ as _flaggems_top_p_mask_
except ImportError:
    _flaggems_top_p_mask_ = None


def _apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Mask out logits below the k-th largest value without full-vocab sort."""
    vocab_size = logits.shape[-1]
    no_top_k_mask = k == vocab_size
    safe_k = k.masked_fill(no_top_k_mask, 1)
    max_k = int(safe_k.max().item())
    if max_k >= vocab_size:
        return logits
    topk_vals, _ = torch.topk(logits, max_k, dim=-1, largest=True, sorted=True)
    thresholds = topk_vals.gather(-1, (safe_k - 1).unsqueeze(-1))
    thresholds = thresholds.masked_fill(no_top_k_mask.unsqueeze(-1), -float("inf"))
    return logits.masked_fill_(logits < thresholds, -float("inf"))


def _apply_top_k_top_p_metax(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    if p is None and k is None:
        return logits

    # 1. Pure top-p: use FlagGems sort-free binary-search top_p_mask_
    if k is None and p is not None:
        if _flaggems_top_p_mask_ is not None and logits.ndim == 2 and logits.is_cuda:
            return _flaggems_top_p_mask_(logits, p)
        return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    # 2. Pure top-k: topk threshold masking without full sort
    if p is None and k is not None:
        return _apply_top_k_only(logits, k)

    # 3. top-k + top-p: prune to [B, max_k] first, then filter small candidate set
    vocab_size = logits.shape[-1]
    no_top_k_mask = k == vocab_size
    if no_top_k_mask.any():
        if _flaggems_top_p_mask_ is not None and logits.ndim == 2 and logits.is_cuda:
            _apply_top_k_only(logits, k)
            return _flaggems_top_p_mask_(logits, p)
        return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    max_k = int(k.max().item())
    if max_k >= vocab_size:
        if _flaggems_top_p_mask_ is not None and logits.ndim == 2 and logits.is_cuda:
            return _flaggems_top_p_mask_(logits, p)
        return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    topk_vals, topk_idx = torch.topk(logits, max_k, dim=-1, largest=True, sorted=True)
    topk_vals = topk_topp_sampler.apply_top_k_top_p_pytorch(topk_vals, k, p)
    logits.fill_(-float("inf"))
    logits.scatter_(-1, topk_idx, topk_vals)
    return logits


# Replace the dispatch function with the MetaX-optimized path
topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p_metax