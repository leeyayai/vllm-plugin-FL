# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems activation operator implementations.
"""

# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems activation operator implementations.
"""

from __future__ import annotations

import torch


def silu_and_mul_flaggems(obj, x: torch.Tensor) -> torch.Tensor:
    """
    SiLU activation followed by element-wise multiplication using FlagGems.

    Args:
        obj: The calling obj (for interface consistency)
        x: Input tensor of shape [..., 2*d]

    Returns:
        Output tensor of shape [..., d]

    Dispatches between two FlagGems backends:
      - Gradient needed (training): split x into (gate, up) and go through
        gems_silu_and_mul, which is backed by torch.autograd.Function and
        has a real backward.
      - No gradient needed (decode/serving, under torch.no_grad() /
        torch.inference_mode(), or x.requires_grad is False): call
        gems_silu_and_mul_fused directly on the un-split x -- one kernel
        launch, no Python-level x1/x2 slicing, no autograd bookkeeping.

    This keeps the call site unchanged for every caller; which path runs is
    decided by the ambient grad-mode, not by which function happens to be
    wired in here.
    """
    from flag_gems.modules.activation import gems_silu_and_mul, gems_silu_and_mul_fused

    if torch.is_grad_enabled() and x.requires_grad:
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        return gems_silu_and_mul(x1, x2)

    return gems_silu_and_mul_fused(x)


def gelu_and_mul_flaggems(obj, x: torch.Tensor) -> torch.Tensor:
    """
    GELU activation followed by element-wise multiplication using FlagGems.

    Args:
        obj: The calling obj (for interface consistency)
        x: Input tensor of shape [..., 2*d]

    Returns:
        Output tensor of shape [..., d]

    Note: unlike silu_and_mul_flaggems above, there is currently no fused,
    un-split, inference-only kernel for gelu_and_mul, so this still always
    splits x into (x1, x2) and goes through the one differentiable path. If
    a fused gelu_and_mul kernel is added later, mirror the same
    is_grad_enabled()/requires_grad dispatch here for consistency.
    """
    from flag_gems.fused import gelu_and_mul

    approximate = getattr(obj, "approximate", "none") if obj is not None else "none"
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return gelu_and_mul(x1, x2, approximate)
