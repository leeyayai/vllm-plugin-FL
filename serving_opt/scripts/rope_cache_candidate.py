import torch
import triton
import triton.language as tl


@triton.jit
def rope_cache_kernel(
    query, key, value, cos, sin, positions, slots, key_cache, value_cache,
    query_row: tl.constexpr, key_row: tl.constexpr, value_row: tl.constexpr,
    cache_block: tl.constexpr, cache_token: tl.constexpr, cache_head: tl.constexpr,
    cos_row: tl.constexpr, sin_row: tl.constexpr,
    query_heads: tl.constexpr, kv_heads: tl.constexpr, head_dim: tl.constexpr,
    block_size: tl.constexpr, interleaved: tl.constexpr,
    width: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    column = tl.arange(0, width)
    mask = column < head_dim // 2
    position = tl.load(positions + token)
    if interleaved:
        first_column = column * 2
        second_column = first_column + 1
    else:
        first_column = column
        second_column = column + head_dim // 2
    cosine = tl.load(cos + position * cos_row + column, mask, 0).to(tl.float32)
    sine = tl.load(sin + position * sin_row + column, mask, 0).to(tl.float32)
    if head < query_heads:
        source = query + token * query_row + head * head_dim
        first = tl.load(source + first_column, mask, 0).to(tl.float32)
        second = tl.load(source + second_column, mask, 0).to(tl.float32)
        first_result = (first * cosine - second * sine).to(query.dtype.element_ty)
        second_result = (second * cosine + first * sine).to(query.dtype.element_ty)
        tl.store(source + first_column, first_result, mask)
        tl.store(source + second_column, second_result, mask)
    else:
        kv_head = head - query_heads
        source = key + token * key_row + kv_head * head_dim
        first = tl.load(source + first_column, mask, 0).to(tl.float32)
        second = tl.load(source + second_column, mask, 0).to(tl.float32)
        first_result = (first * cosine - second * sine).to(key.dtype.element_ty)
        second_result = (second * cosine + first * sine).to(key.dtype.element_ty)
        tl.store(source + first_column, first_result, mask)
        tl.store(source + second_column, second_result, mask)
        slot = tl.load(slots + token)
        if slot >= 0:
            destination = (slot // block_size * cache_block
                           + slot % block_size * cache_token
                           + kv_head * cache_head)
            payload_first = tl.load(value + token * value_row + kv_head * head_dim + first_column, mask, 0)
            payload_second = tl.load(value + token * value_row + kv_head * head_dim + second_column, mask, 0)
            tl.store(key_cache + destination + first_column, first_result, mask)
            tl.store(key_cache + destination + second_column, second_result, mask)
            tl.store(value_cache + destination + first_column, payload_first, mask)
            tl.store(value_cache + destination + second_column, payload_second, mask)


def fused_rope_cache(query, key, value, cos, sin, positions, slots,
                     key_cache, value_cache, interleaved=False):
    assert query.dtype == key.dtype == value.dtype == key_cache.dtype == value_cache.dtype
    assert query.dtype in (torch.bfloat16, torch.float16, torch.float32)
    assert query.ndim == key.ndim == value.ndim == 3
    assert key.shape == value.shape
    assert query.shape[0] == key.shape[0] == positions.numel() == slots.numel()
    assert query.shape[2] == key.shape[2] and key.shape[2] % 2 == 0
    assert key_cache.shape == value_cache.shape and key_cache.ndim == 4
    assert key_cache.shape[2:] == key.shape[1:]
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(-1) == 1
    assert positions.is_contiguous() and slots.is_contiguous()
    assert cos.stride(-1) == sin.stride(-1) == 1
    for tensor in (query, key, value):
        assert tensor.stride(-1) == 1 and tensor.stride(-2) == tensor.shape[-1]
    rope_cache_kernel[(query.shape[0], query.shape[1] + key.shape[1])](
        query, key, value, cos, sin, positions, slots, key_cache, value_cache,
        query.stride(0), key.stride(0), value.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        cos.stride(0), sin.stride(0), query.shape[1], key.shape[1], key.shape[2],
        key_cache.shape[1], interleaved, triton.next_power_of_2(key.shape[2] // 2),
        num_warps=4,
    )