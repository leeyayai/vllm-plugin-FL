# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import torch
import vllm.v1.sample.ops.topk_topp_sampler as topk_topp_sampler

try:
    from flag_gems.fused.top_p_mask import (
        top_p_mask_ as _flaggems_top_p_mask_,
        top_p_sample_fused as _flaggems_top_p_sample_fused_,
    )
except ImportError:
    _flaggems_top_p_mask_ = None
    _flaggems_top_p_sample_fused_ = None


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

    if k is None and p is not None:
        if _flaggems_top_p_mask_ is not None and logits.ndim == 2 and logits.is_cuda:
            return _flaggems_top_p_mask_(logits, p)
        return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)

    if p is None and k is not None:
        return _apply_top_k_only(logits, k)

    return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)


topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p_metax

# Fused top-p + Gumbel-Max sampling hook on TopKTopPSampler
_TopKTopPSampler = getattr(topk_topp_sampler, "TopKTopPSampler", None)
if _TopKTopPSampler is not None and _flaggems_top_p_sample_fused_ is not None:
    _orig_forward_cuda = getattr(_TopKTopPSampler, "forward_cuda", None)
    _orig_forward_native = getattr(_TopKTopPSampler, "forward_native", None)

    def _can_use_fused(self, logits, generators, k, p):
        return (
            k is None
            and p is not None
            and not generators
            and logits.ndim == 2
            and logits.is_cuda
            and getattr(self, "logprobs_mode", "raw_logits") in ("raw_logits", "raw_logprobs")
        )

    if _orig_forward_cuda is not None:
        def _fused_forward_cuda(self, logits, generators, k, p):
            if _can_use_fused(self, logits, generators, k, p):
                return _flaggems_top_p_sample_fused_(logits, p)
            return _orig_forward_cuda(self, logits, generators, k, p)
        _TopKTopPSampler.forward_cuda = _fused_forward_cuda

    if _orig_forward_native is not None:
        def _fused_forward_native(self, logits, generators, k, p):
            if _can_use_fused(self, logits, generators, k, p):
                return _flaggems_top_p_sample_fused_(logits, p)
            return _orig_forward_native(self, logits, generators, k, p)
        _TopKTopPSampler.forward_native = _fused_forward_native
