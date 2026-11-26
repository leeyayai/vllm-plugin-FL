# SPDX-License-Identifier: Apache-2.0
"""Small-batch RoPE and paged KV-cache fusion for MetaX attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_cache_kernel(
    query,
    key,
    value,
    cos,
    sin,
    positions,
    slots,
    key_cache,
    value_cache,
    query_row,
    key_row,
    value_row,
    positions_stride,
    slots_stride,
    cache_block_stride,
    cache_token_stride,
    cache_head_stride,
    cos_row_stride,
    sin_row_stride,
    query_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_cache_tokens: tl.constexpr,
    cache_block_size: tl.constexpr,
    interleaved: tl.constexpr,
    width: tl.constexpr,
):
    token = tl.program_id(0)
    head_group = tl.program_id(1)
    column = tl.arange(0, width)
    mask = column < head_dim // 2

    position = tl.load(positions + token * positions_stride)
    cosine = tl.load(cos + position * cos_row_stride + column, mask, 0).to(tl.float32)
    sine = tl.load(sin + position * sin_row_stride + column, mask, 0).to(tl.float32)

    if interleaved:
        first_column = column * 2
        second_column = first_column + 1
    else:
        first_column = column
        second_column = column + head_dim // 2

    if head_group < query_heads:
        source = query + token * query_row + head_group * head_dim
        first = tl.load(source + first_column, mask, 0).to(tl.float32)
        second = tl.load(source + second_column, mask, 0).to(tl.float32)
        tl.store(source + first_column, first * cosine - second * sine, mask)
        tl.store(source + second_column, second * cosine + first * sine, mask)
    else:
        kv_head = head_group - query_heads
        source = key + token * key_row + kv_head * head_dim
        first = tl.load(source + first_column, mask, 0).to(tl.float32)
        second = tl.load(source + second_column, mask, 0).to(tl.float32)
        rotated_first = (first * cosine - second * sine).to(key.dtype.element_ty)
        rotated_second = (second * cosine + first * sine).to(key.dtype.element_ty)
        tl.store(source + first_column, rotated_first, mask)
        tl.store(source + second_column, rotated_second, mask)

        if token < num_cache_tokens:
            slot = tl.load(slots + token * slots_stride)
            if slot >= 0:
                cache_block = slot // cache_block_size
                cache_token = slot % cache_block_size
                destination = (
                    cache_block * cache_block_stride
                    + cache_token * cache_token_stride
                    + kv_head * cache_head_stride
                )
                value_source = value + token * value_row + kv_head * head_dim
                value_first = tl.load(value_source + first_column, mask, 0)
                value_second = tl.load(value_source + second_column, mask, 0)
                tl.store(key_cache + destination + first_column, rotated_first, mask)
                tl.store(key_cache + destination + second_column, rotated_second, mask)
                tl.store(value_cache + destination + first_column, value_first, mask)
                tl.store(value_cache + destination + second_column, value_second, mask)


def fused_rope_and_cache(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    interleaved: bool = False,
) -> None:
    """Rotate Q/K in place and write rotated K plus V to the paged cache."""
    if query.ndim != 3 or key.ndim != 3 or value.shape != key.shape:
        raise ValueError("Q, K, and V must be 3-D tensors with matching K/V shapes")
    if positions.numel() != query.shape[0] or slot_mapping.numel() > query.shape[0]:
        raise ValueError("Positions must cover Q/K and slots cannot exceed token rows")
    if query.shape[-1] != key.shape[-1] or cos.shape[-1] * 2 != key.shape[-1]:
        raise ValueError("Only full-dimension RoPE is supported")
    if key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        raise ValueError("KV caches must have matching [blocks, block, heads, dim] views")
    if key_cache.shape[1] <= 0 or key_cache.shape[-2:] != key.shape[-2:]:
        raise ValueError("KV-cache dimensions do not match K/V")
    tensors = (query, key, value, cos, sin, positions, slot_mapping, key_cache, value_cache)
    if any(t.device != query.device for t in tensors):
        raise ValueError("All fused RoPE/cache tensors must be on the same device")
    if any(t.dtype != query.dtype for t in (key, value, key_cache, value_cache)):
        raise ValueError("Q/K/V and cache dtypes must match")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported fused RoPE/cache dtype: {query.dtype}")
    if any(t.stride(-1) != 1 for t in (query, key, value, cos, sin, key_cache, value_cache)):
        raise ValueError("The innermost Q/K/V, RoPE, and cache dimensions must be contiguous")

    token_count, query_heads, head_dim = query.shape
    kv_heads = key.shape[1]
    _rope_cache_kernel[(token_count, query_heads + kv_heads)](
        query,
        key,
        value,
        cos,
        sin,
        positions,
        slot_mapping,
        key_cache,
        value_cache,
        query.stride(0),
        key.stride(0),
        value.stride(0),
        positions.stride(0),
        slot_mapping.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        cos.stride(0),
        sin.stride(0),
        query_heads,
        kv_heads,
        head_dim,
        slot_mapping.numel(),
        key_cache.shape[1],
        interleaved,
        triton.next_power_of_2(head_dim // 2),
        num_warps=4,
    )