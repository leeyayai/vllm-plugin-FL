# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch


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
    Apply rotary position embedding using vLLM's native MACA/CUDA C++ kernel.
    """
    from vllm._custom_ops import rotary_embedding

    if not inplace:
        query = query.clone()
        if key is not None:
            key = key.clone()

    head_size = query.shape[-1]
    if obj is not None and getattr(obj, "cos_sin_cache", None) is not None:
        if getattr(obj, "rotary_dim", head_size) != getattr(obj, "head_size", head_size):
            raise NotImplementedError("Partial rotary falls back to next backend")
        cos_sin_cache = obj.cos_sin_cache
    else:
        cos_sin_cache = torch.cat((cos, sin), dim=-1)

    num_tokens = position_ids.shape[0]
    q_shape = query.shape
    q_2d = query.reshape(num_tokens, -1)
    if key is not None:
        k_shape = key.shape
        k_2d = key.reshape(num_tokens, -1)
    else:
        k_2d = None

    rotary_embedding(
        position_ids,
        q_2d,
        k_2d,
        head_size,
        cos_sin_cache,
        not rotary_interleaved,
    )
    query = q_2d.view(q_shape)
    if key is not None:
        key = k_2d.view(k_shape)
    return query, key
