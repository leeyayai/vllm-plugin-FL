# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_neox_kernel(
    q_ptr,  # (T, QH, D) contiguous last dim
    k_ptr,  # (T, KH, D) contiguous last dim
    cos_ptr,  # (MAX_POS, D // 2)
    sin_ptr,  # (MAX_POS, D // 2)
    pos_ptr,  # (T,)
    q_stride_t,  # 跨越一个 Token 需要跳过多少元素。q.stride(0),
    q_stride_h,  # 跨越一个 Head 需要跳过多少元素。q.stride(1),
    k_stride_t,
    k_stride_h,
    p_stride_t,
    cs_stride_t,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PADDED_HALF: tl.constexpr,
    NUM_Q_SPLIT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0) 
    sp = tl.program_id(1) # 处理第t个token的sp头

    pos = tl.load(pos_ptr + t * p_stride_t)
    cs = pos * cs_stride_t

    # cos/sin are only HALF_DIM wide; the previous kernel loaded all of
    # HALF_DIM*2 lanes and repaired the duplicated half with a select.
    d = tl.arange(0, PADDED_HALF)
    dmask = d < HALF_DIM
    cos = tl.load(cos_ptr + cs + d, mask=dmask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + cs + d, mask=dmask, other=0.0).to(tl.float32)

    h = tl.arange(0, BLOCK_H) # 

    # One program per (token, head block): decode with 64 tokens now runs
    # NUM_Q_SPLIT+1 blocks per token instead of a single block that walked
    # every head serially.
    if sp < NUM_Q_SPLIT: #grid = (num_tokens, num_split + 1)，前 num_split 个 Program 负责处理 Q，最后额外的 1 个 Program 负责处理 K
        head = sp * BLOCK_H + h
        m = (head < NUM_Q_HEADS)[:, None] & dmask[None, :]
        base = q_ptr + t * q_stride_t + head[:, None] * q_stride_h + d[None, :]
        lo = tl.load(base, mask=m, other=0.0).to(tl.float32)
        hi = tl.load(base + HALF_DIM, mask=m, other=0.0).to(tl.float32)
        tl.store(base, (lo * cos - hi * sin).to(q_ptr.dtype.element_ty), mask=m) # 计算
        tl.store(
            base + HALF_DIM,
            (hi * cos + lo * sin).to(q_ptr.dtype.element_ty),
            mask=m,
        )
    else:
        m = (h < NUM_K_HEADS)[:, None] & dmask[None, :]
        base = k_ptr + t * k_stride_t + h[:, None] * k_stride_h + d[None, :]
        lo = tl.load(base, mask=m, other=0.0).to(tl.float32)
        hi = tl.load(base + HALF_DIM, mask=m, other=0.0).to(tl.float32)
        tl.store(base, (lo * cos - hi * sin).to(k_ptr.dtype.element_ty), mask=m)
        tl.store(
            base + HALF_DIM,
            (hi * cos + lo * sin).to(k_ptr.dtype.element_ty),
            mask=m,
        )

# 条件不满足时，调用 vLLM 原生算子
def _rope_fallback(query, key, cos, sin, position_ids, rotary_interleaved):
    from vllm._custom_ops import rotary_embedding

    rotary_embedding(position_ids, query, key, cos, sin, rotary_interleaved)
    return query, key

# 判断输入条件、调整并行参数、启动 Triton Kernel
def rotary_embedding_maca(
    obj,
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_interleaved: bool = False,
    inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对半旋转编码 -- 在atten之前对Q，K做norm和RoPE
    Apply rotary position embedding (rotate-half / NeoX style) in place.

    Heads are split across programs and both halves of each head are loaded
    from one contiguous row, so the kernel stops being a 1-block-per-token
    serial walk over every head. #cos/sin 的访存减半
    """
    half = cos.shape[-1]
    head_dim = 2 * half # 维数
    if (
        position_ids is None
        or rotary_interleaved
        or not inplace
        or head_dim != half * 2
        or query.stride(-1) != 1
        or key.stride(-1) != 1
        or query.shape[-1] % head_dim
        or key.shape[-1] % head_dim
        or half & (half - 1)
    ):
        return _rope_fallback(
            query, key, cos, sin, position_ids, rotary_interleaved
        )

    # 根据输入 Q/K 的形状和 GPU 的 SM 数量，决定 RoPE Kernel 如何切分 Head，
    # 以及每个 Triton Program 一次处理多少个 Head。
    q = query.view(-1, query.shape[-1] // head_dim, head_dim)
    # 变换形状[64, 2048]->[64, 16, 128],Triton Kernel按照Token → Head → Dimension的结构进行访问。
    k = key.view(-1, key.shape[-1] // head_dim, head_dim)
    num_tokens, q_heads, _ = q.shape # 根据 Token 数量和 Head 数量，决定 Triton Kernel 的并行粒度
    k_heads = k.shape[1]
    pos = position_ids.view(-1)

    # Small batches (decode) want many small head blocks to fill the SMs; decode阶段填满SM
    # long batches (prefill) want fewer, fatter blocks.
    # 获取当前 GPU 的 SM（Streaming Multiprocessor）数量。
    # Program：Triton 的逻辑执行单元。根据 GPU 的计算资源决定每个 Program 处理多少个 Head
    # CTA：CUDA 的线程块概念。
    # SM：GPU 的物理计算单元。
    n_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    block_h = 4 if num_tokens < 8 * n_sms else min(16, q_heads)
    block_h = max(block_h, triton.next_power_of_2(k_heads))
    block_h = min(block_h, triton.next_power_of_2(q_heads)) # 4，一个 Q Program 处理 4 个 Head。
    num_split = triton.cdiv(q_heads, block_h)  #向上取整 ， 计算 Q 需要拆成多少组
    # num_split 是把 Q 的所有 Head 分成多少组，而 K 在这份代码里没有拆成多组，而是交给一个额外的 Program 处理。

    # 上面decode阶段，num_tokens小，num_split + 1要大一点，因此block_h取小一点（num_split/block_h向上取整）
    _rope_neox_kernel[(num_tokens, num_split + 1)]( # 线程数num_tokens * num_split + 1
        q,
        k,
        cos,
        sin,
        pos,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        pos.stride(0),
        cos.stride(0),
        q_heads,
        k_heads,
        half,
        triton.next_power_of_2(half),
        num_split,
        block_h,
        num_warps=1 if block_h * half <= 512 else 4,
    )
    return query, key

    # Grid，一次 Kernel 启动的所有 CTA，[(num_tokens, num_split + 1)]一个num_tokens*（num_split + 1）的二维grid
    # CTA / Block，一个任务组，由一个 SM 调度执行
    # SM，GPU 的计算单元
    # Warp，CTA 内的线程组

    # grid = (16, 32, 8)第 0 维：16 个 Program，第 1 维：32 个 Program，第 2 维：8 个 Program
    # [(num_tokens, num_split + 1)] 
    # t = tl.program_id(0) -- 0
    # sp = tl.program_id(1) --1 表示：处理第 0 个 Token 的第 1 个 Head 分块。

    #  为什么 Q 拆成多个 Program，而 K 不拆？
    # Q Head 数量较多，拆成多个 Program，提高并行度。K Head 数量较少，一个 Program 就能覆盖。
    # Q/K 共用同一个 BLOCK_H。


