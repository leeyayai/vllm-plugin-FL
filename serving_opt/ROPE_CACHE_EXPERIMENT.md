# RoPE + KV Cache Experiment

Date: 2026-11-24. Device: MetaX C500. PyTorch: 2.8.0+metax3.7.0.7.

## Scope

Isolated prototype in scripts/rope_cache_candidate.py; default FlagGems and
vLLM serving paths are unchanged. The kernel updates Q and K in place and
writes rotated K and original V directly to cache. It retains K writeback
for compatibility rather than assuming K has no subsequent consumers.
Grid: (tokens, query_heads + kv_heads), with one rotary pair owned by one
lane. This combines fusion and head parallelism; their contributions have
not been separated.

The existing RoPE interface does not receive cache or slot_mapping. The
MetaX attention backend owns cache writes. Production integration therefore
requires an explicit shared boundary, not simply swapping the RoPE wrapper.

## Correctness

Command: python /workspace/benchmark_results/serving_opt/scripts/bench_rope_cache.py

PASS: 16 bf16 cases, tokens in {1,17,64,256}, both interleaved and
non-interleaved RoPE, NHD/HND cache strides, packed non-contiguous Q/K/V
views, shuffled unique valid slots and negative slots. Compared with fp32
PyTorch rotary mathematics, cast to bf16; atol=0.02, rtol=0.01.
Checked Q, K, both entire caches (including untouched entries), and V.

Initial compile failed on mixed branch types; fixed by explicit output casts.
Initial random test failed because in-place partner loads could race with
stores. Fixed by loading and updating both paired elements in the same lane.
The complete random suite then passed. An identity-only check was insufficient.

Not validated: fp16/fp32 despite prototype accepting them, partial rotary,
quantized caches, overlapping valid slots, arbitrary overlapping Q/K storage,
noncontiguous position/slot arrays, real model output or serving graph capture.
Inputs must satisfy position and slot bounds. This is not a public API.

## Timing

Baseline: FlagGems apply_rotary_pos_emb(..., inplace=True) followed by
vLLM _custom_ops.reshape_and_cache_flash(..., 'auto').
Candidate: fused_rope_cache. Both use bf16, HQ=16, HKV=2, D=128,
block_size=16, NHD, packed QKV, non-interleaved RoPE.
Shapes are synthetic probes anchored to decode M=64, not traced prefill shapes.

Each CUDA graph contains 128 consecutive calls. Five eager warmups and one
graph warmup precede seven CUDA-event samples; report median per call.
Repeated calls mutate the same Q/K buffers; this is a hot-buffer throughput
microbenchmark, not a production cache-streaming or model correctness test.
Baseline then candidate order is fixed; randomized A/B confirmation is pending.

| Tokens | Baseline us | Candidate us | Baseline / candidate |
| --- | --- | --- | --- |
| 1 | 9.774 | 2.580 | 3.788 |
| 17 | 11.488 | 4.684 | 2.453 |
| 64 | 11.764 | 7.444 | 1.580 |
| 256 | 13.996 | 19.108 | 0.732 |
| 2048 | 51.802 | 119.962 | 0.432 |

M=64 sample ranges: baseline 11.754-11.856 us; candidate 7.424-7.498 us.
The observed local saving is 4.320 us per call, approximately 0.181 ms
for 42 layers if transferable. This is NOT a measured end-to-end saving.

## Decision

Keep isolated, do not promote. Small-token performance is promising, but
large-token performance regresses severely. No frozen 4K/16K serving A/B
was run: the candidate is not wired into the model/attention boundary.
Next gate: isolate head parallelism from fusion, alternate A/B order, and
establish a decode-only integration with original-path fallback before
running serving correctness and frozen throughput benchmarks.