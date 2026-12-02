import json
import statistics

import torch

from flag_gems.fused.rotary_embedding import apply_rotary_pos_emb
from rope_cache_candidate import fused_rope_cache
from vllm import _custom_ops as ops


def reference_rope(tensor, cos, sin, positions, interleaved):
    original = tensor.float()
    if interleaved:
        paired = original.reshape(*original.shape[:-1], -1, 2)
        rotated = torch.stack((-paired[..., 1], paired[..., 0]), -1).flatten(-2)
        cosine = cos[positions].repeat_interleave(2, -1)[:, None].float()
        sine = sin[positions].repeat_interleave(2, -1)[:, None].float()
    else:
        first, second = original.chunk(2, -1)
        rotated = torch.cat((-second, first), -1)
        cosine = cos[positions].repeat(1, 2)[:, None].float()
        sine = sin[positions].repeat(1, 2)[:, None].float()
    return (original * cosine + rotated * sine).to(tensor.dtype)


def make_case(tokens, interleaved=False, layout='NHD'):
    packed = torch.randn(tokens, 20, 128, device='cuda', dtype=torch.bfloat16)
    query, key, value = packed[:, :16], packed[:, 16:18], packed[:, 18:]
    angles = torch.randn(8192, 64, device='cuda')
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    positions = torch.randint(0, 8192, (tokens,), device='cuda')
    blocks = (tokens + 15) // 16 + 2
    slots = torch.randperm((blocks - 1) * 16, device='cuda')[:tokens]
    slots[::11] = -1
    shape = (blocks, 16, 2, 128) if layout == 'NHD' else (blocks, 2, 16, 128)
    key_cache = torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
    value_cache = torch.zeros_like(key_cache)
    if layout == 'HND':
        key_cache = key_cache.transpose(1, 2)
        value_cache = value_cache.transpose(1, 2)
    return query, key, value, cos, sin, positions, slots, key_cache, value_cache, interleaved


def check(tokens, interleaved, layout):
    args = make_case(tokens, interleaved, layout)
    query, key, value, cos, sin, positions, slots, key_cache, value_cache, _ = args
    expected_query = reference_rope(query, cos, sin, positions, interleaved)
    expected_key = reference_rope(key, cos, sin, positions, interleaved)
    expected_key_cache = torch.zeros_like(key_cache)
    expected_value_cache = torch.zeros_like(value_cache)
    valid = slots >= 0
    expected_key_cache[slots[valid] // 16, slots[valid] % 16] = expected_key[valid]
    expected_value_cache[slots[valid] // 16, slots[valid] % 16] = value[valid]
    original_value = value.clone()
    fused_rope_cache(*args)
    torch.cuda.synchronize()
    for actual, expected in ((query, expected_query), (key, expected_key),
                             (key_cache, expected_key_cache),
                             (value_cache, expected_value_cache), (value, original_value)):
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-2)


def graph_samples(function, repetitions=128):
    for _ in range(5):
        function()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repetitions):
            function()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repetitions)
    return samples


def main():
    torch.manual_seed(2026)
    for tokens in (1, 17, 64, 256):
        for interleaved in (False, True):
            for layout in ('NHD', 'HND'):
                check(tokens, interleaved, layout)
    print('correctness: PASS (16 bf16 cases, packed QKV, negative slots, NHD/HND)', flush=True)
    scale = torch.ones((), device='cuda')
    results = []
    for tokens in (1, 17, 64, 256, 2048):
        args = make_case(tokens)
        query, key, value, cos, sin, positions, slots, key_cache, value_cache, _ = args

        def baseline():
            apply_rotary_pos_emb(query, key, cos, sin, positions, False, True)
            ops.reshape_and_cache_flash(key, value, key_cache, value_cache,
                                        slots, 'auto', scale, scale)

        def candidate():
            fused_rope_cache(*args)

        baseline_samples = graph_samples(baseline)
        candidate_samples = graph_samples(candidate)
        baseline_us = statistics.median(baseline_samples)
        candidate_us = statistics.median(candidate_samples)
        result = dict(tokens=tokens, baseline_us=baseline_us, candidate_us=candidate_us,
                      speedup=baseline_us / candidate_us,
                      baseline_samples=baseline_samples, candidate_samples=candidate_samples)
        results.append(result)
        print(json.dumps(result), flush=True)
    print('RESULT_JSON=' + json.dumps(results), flush=True)


if __name__ == '__main__':
    main()