# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.activation import (
    SiluAndMul,
    GeluAndMul,
)

# Outputs per program along the last dim. d=6144 -> 6 programs per row, so a
# 64-row decode batch still spreads over every SM instead of running 64 CTAs.
_SILU_BLOCK = 1024


@triton.jit
def _silu_and_mul_kernel(
    x_ptr,  # (M, 2N) contiguous, gate half first  指向形状为 [M, 2N] 的连续输入
    out_ptr,  # (M, N)  指向 [M, N] 输出
    N,  # N 是输出宽度
    BLOCK: tl.constexpr,  # 是每个 program 负责的列数。
):

    # Grid（整个任务）
    # ├── CTA/Block #1 (SM0)
    # │     ├── Warp 0: thread 0~31
    # │     ├── Warp 1: thread 32~63
    # │     ├── Warp 2: thread 64~95
    # │     └── Warp 3: thread 96~127
    # ├── CTA/Block #2 (SM1)
    # │     └── ...
    # └── CTA/Block #N (SM...)
    # 一个 Block 就是一个 CTA（Cooperative Thread Array），Grid 是"所有 CTA 的集合"
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < N

    # Both halves live in the same contiguous row, so these are two ordinary
    # coalesced streams rather than two strided slice walks.内存必须是标准的行连续排布
    base = x_ptr + row * (2 * N)  # 计算当前行的起始地址，x_ptr：输入 Tensor 的首地址，row：当前处理第几行
    a = tl.load(base + col, mask=mask, other=0.0).to(tl.float32) # 从当前行读取前半部分的数据，转换tl.float32
    b = tl.load(base + N + col, mask=mask, other=0.0).to(tl.float32)
    # 让 SiLU 的中间计算使用 FP32 精度，减少 FP16/BF16 低精度计算带来的数值误差。

    y = (a / (1.0 + tl.exp(-a))) * b # 执行前半部分silu + 后半部分  --  计算
    tl.store(out_ptr + row * N + col, y.to(out_ptr.dtype.element_ty), mask=mask) # 计算输出位置out_ptr + row * N + col
    # y.to(out_ptr.dtype.element_ty)：将 FP32 结果转换为输出 Tensor 的数据类型。
    # mask=mask：只写入有效位置。


def silu_and_mul_maca(obj, x: torch.Tensor) -> torch.Tensor:
    """
    SiLU activation followed by element-wise multiplication.

    Reads the [..., 2*d] buffer directly through a single Triton kernel: no
    Python side slicing, no strided half-views, one launch.

    Args:
        obj: The calling obj (for interface consistency)
        x: Input tensor of shape [..., 2*d] 输入 x 最后一维是 2N（gate 和 up 拼在一起

    Returns:
        Output tensor of shape [..., d]
    """
    d = x.shape[-1] // 2
    if x.shape[-1] != 2 * d or not x.is_contiguous():  # 内存不连续回退走vllm一套
        return SiluAndMul().forward_cuda(x)

    rows = x.numel() // (2 * d)
    out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
    # (rows, cdiv(d, BLOCK)) 整体是 Grid 的形状，总共启动的 CTA 数量 = 两维相乘
    # rows=64、N=6144、BLOCK=1024，那就是 64 × 6 = 384 个 CTA，每一个 CTA 对应一个 (row, col_block) 坐标：
    # row = tl.program_id(0)   # 我是这 384 个 CTA 里，第几个"行坐标"
    # col块号 = tl.program_id(1)  # 我是第几个"列坐标"
    # BLOCK=1024 不是"一个 Block 里有多少线程"，是"每个 CTA 负责处理多少个数据元素（列）
    _silu_and_mul_kernel[(rows, triton.cdiv(d, _SILU_BLOCK))](
        x, out, d, _SILU_BLOCK, num_warps=4
    )
    return out


def gelu_and_mul_maca(obj, x: torch.Tensor) -> torch.Tensor:
    """
    GELU activation followed by element-wise multiplication using CUDA.

    Uses vLLM's optimized CUDA kernel when available.

    Args:
        obj: The calling obj (for interface consistency)
        x: Input tensor of shape [..., 2*d]

    Returns:
        Output tensor of shape [..., d]
    """
    act_fn = GeluAndMul()
    return act_fn.forward_cuda(x)
