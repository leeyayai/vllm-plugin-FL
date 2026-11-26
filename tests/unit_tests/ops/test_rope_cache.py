# Copyright (c) 2026 BAAI. All rights reserved.

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.metax.impl.attention.rope_cache import (
    fused_rope_and_cache,
)


def _rope_reference(x, cos, sin, positions):
    half = x.shape[-1] // 2
    first = x[..., :half].float()
    second = x[..., half:].float()
    cosine = cos[positions].unsqueeze(1)
    sine = sin[positions].unsqueeze(1)
    return torch.cat(
        (first * cosine - second * sine, second * cosine + first * sine), dim=-1
    ).to(x.dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_fused_rope_and_cache_handles_slots_and_layout(layout):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")

    device = "cuda"
    token_count, query_heads, kv_heads, head_dim = 3, 16, 2, 128
    block_size, num_blocks = 16, 2
    dtype = torch.bfloat16

    query = torch.randn(token_count, query_heads, head_dim, device=device, dtype=dtype)
    key = torch.randn(token_count, kv_heads, head_dim, device=device, dtype=dtype)
    value = torch.randn_like(key)
    original_query = query.clone()
    original_key = key.clone()
    original_value = value.clone()

    cos = torch.randn(8, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn_like(cos)
    positions = torch.tensor([2, 4, 1], device=device, dtype=torch.int32)
    slots = torch.tensor([0, -1], device=device, dtype=torch.int32)

    sentinel = 7.0
    if layout == "NHD":
        key_cache = torch.full(
            (num_blocks, block_size, kv_heads, head_dim),
            sentinel,
            device=device,
            dtype=dtype,
        )
        value_cache = torch.full_like(key_cache, sentinel)
    else:
        key_cache = torch.full(
            (num_blocks, kv_heads, block_size, head_dim),
            sentinel,
            device=device,
            dtype=dtype,
        ).permute(0, 2, 1, 3)
        value_cache = torch.full(
            (num_blocks, kv_heads, block_size, head_dim),
            sentinel,
            device=device,
            dtype=dtype,
        ).permute(0, 2, 1, 3)

    expected_query = _rope_reference(original_query, cos, sin, positions)
    expected_key = _rope_reference(original_key, cos, sin, positions)
    expected_key_cache = key_cache.clone()
    expected_value_cache = value_cache.clone()
    for token, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, offset = divmod(slot, block_size)
        expected_key_cache[block, offset].copy_(expected_key[token])
        expected_value_cache[block, offset].copy_(original_value[token])

    fused_rope_and_cache(
        query,
        key,
        value,
        cos,
        sin,
        positions,
        slots,
        key_cache,
        value_cache,
    )

    torch.testing.assert_close(query, expected_query)
    torch.testing.assert_close(key, expected_key)
    torch.testing.assert_close(key_cache, expected_key_cache)
    torch.testing.assert_close(value_cache, expected_value_cache)