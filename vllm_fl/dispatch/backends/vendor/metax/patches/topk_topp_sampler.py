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
    """Mask out logits below the k-th largest value without host synchronization."""
    sorted_logits = torch.sort(logits, dim=-1, descending=True).values
    thresholds = sorted_logits.gather(-1, (k - 1).unsqueeze(-1))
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

    # 2. Pure top-k: sort with a fixed output shape, then gather on device
    if p is None and k is not None:
        return _apply_top_k_only(logits, k)

    # 3. Mixed top-k/top-p: dynamic max_k would require a GPU-to-host sync.
    return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)


# Replace the dispatch function with the MetaX-optimized path
topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p_metax