# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.attention.backends.fa_utils import logger
from vllm.platforms import current_platform


if current_platform.is_out_of_tree():
    from vllm import _custom_ops as ops
    from vllm.logger import init_logger as _init_logger
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401

    _logger = _init_logger(__name__)

    class _dummy_ops:
        @staticmethod
        def get_scheduler_metadata(*args, **kwargs) -> None:
            _logger.warning_once(
                "get_scheduler_metadata is not implemented for maca ops, returning None."
            )
            return None

    get_scheduler_metadata = _dummy_ops.get_scheduler_metadata
    reshape_and_cache_flash = ops.reshape_and_cache_flash


def get_flash_attn_version(
    requires_alibi: bool = False,
    head_size: int | None = None,
    head_size_v: int | None = None,
    has_sinks: bool = False,
) -> int | None:
    logger.info_once(
        "Using Maca version of flash attention, which only supports version 2."
    )

    # Note: In maca this need to be None since
    # metax flash_attn api does not have parameter
    # for `fa_version`.
    return 2


def is_fa_version_supported(fa_version: int) -> bool:
    return fa_version == 2


def flash_attn_supports_fp8() -> bool:
    logger.info_once(
        "Using Maca version of flash attention, which does not support FP8"
    )
    return False


def flash_attn_supports_quant_query_input() -> bool:
    return False


def flash_attn_supports_sinks() -> bool:
    # maca fa2 supports sinks
    return True


def flash_attn_supports_mla():
    return False


def is_flash_attn_varlen_func_available() -> bool:
    return True


# ---------------------------------------------------------------------------
# Direct-out wrappers (avoid extra output allocation + aten::copy_ per layer)
# ---------------------------------------------------------------------------
try:
    _flash_attn_cuda = flash_attn_varlen_func.__globals__.get("flash_attn_cuda")
except Exception:
    _flash_attn_cuda = None


def flash_attn_varlen_func_out(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    out,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    softcap=0.0,
    block_table=None,
    s_aux=None,
):
    if _flash_attn_cuda is None or out is None or out.stride(-1) != 1:
        res = flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            softcap=softcap,
            block_table=block_table,
            s_aux=s_aux,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    res = _flash_attn_cuda.varlen_fwd(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        None,
        block_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        0.0,
        softmax_scale,
        False,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        False,
        None,
        s_aux,
        False,
    )
    return res[0]


def flash_attn_with_kvcache_out(
    q,
    k_cache,
    v_cache,
    out,
    cache_seqlens=None,
    block_table=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    num_splits=0,
    softcap=0.0,
    s_aux=None,
):
    if (
        _flash_attn_cuda is None
        or out is None
        or out.stride(-1) != 1
        or k_cache.stride(-1) != 1
        or v_cache.stride(-1) != 1
    ):
        res = flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            num_splits=num_splits,
            softcap=softcap,
            s_aux=s_aux,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    if q.stride(-1) != 1:
        q = q.contiguous()
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        import torch
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
    if cache_seqlens is not None and cache_seqlens.stride(-1) != 1:
        cache_seqlens = cache_seqlens.contiguous()
    if block_table is not None and block_table.stride(-1) != 1:
        block_table = block_table.contiguous()

    res = _flash_attn_cuda.fwd_kvcache(
        q,
        k_cache,
        v_cache,
        None,
        None,
        cache_seqlens,
        None,
        None,
        None,
        None,
        block_table,
        alibi_slopes,
        out,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        True,
        num_splits,
        s_aux,
    )
    return res[0]
