# Copyright (c) 2026 BAAI. All rights reserved.
"""Explicit FlagGems RoPE and KV-cache fusion for model attention."""

from __future__ import annotations

import contextvars
import logging
from contextlib import contextmanager
from functools import wraps
from importlib import import_module

import torch

from vllm.v1.attention.backend import AttentionType
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

logger = logging.getLogger(__name__)

_PATCH_INSTALLED = False
_FUSED_CACHE_LAYER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "vllm_fl_fused_rope_cache_layer", default=None
)
_EMPTY_DEPENDENCIES: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_OP_NAME = "metax_fused_rope_cache_update"


def is_fused_cache_write(layer_name: str) -> bool:
    return _FUSED_CACHE_LAYER.get() == layer_name


@contextmanager
def _fused_cache_write_scope(layer_name: str):
    token = _FUSED_CACHE_LAYER.set(layer_name)
    try:
        yield
    finally:
        _FUSED_CACHE_LAYER.reset(token)


def _empty_dependency(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    dependency = _EMPTY_DEPENDENCIES.get(key)
    if dependency is None:
        dependency = torch.empty(0, device=device, dtype=dtype)
        _EMPTY_DEPENDENCIES[key] = dependency
    return dependency


def _fused_rope_cache_update(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool,
    layer_name: LayerNameType,
) -> torch.Tensor:
    from vllm.model_executor.layers.attention.attention import get_attention_context

    from flag_gems.fused import fused_rope_and_cache_flash

    resolved_name = _resolve_layer_name(layer_name)
    _, _, kv_cache, slot_mapping = get_attention_context(resolved_name)
    if kv_cache is None or slot_mapping is None:
        raise RuntimeError("Fused RoPE/cache update requires an active KV cache")

    key_cache, value_cache = kv_cache.unbind(0)
    fused_rope_and_cache_flash(
        query,
        key,
        value,
        key_cache,
        value_cache,
        cos,
        sin,
        positions.flatten(),
        slot_mapping,
        rotary_interleaved=not is_neox_style,
    )
    return _empty_dependency(query.device, query.dtype)


def _fused_rope_cache_update_fake(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return torch.empty(0, device=query.device, dtype=query.dtype)


def _can_fuse(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if positions.numel() == 0:
        return False
    if not positions.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if q.dtype != k.dtype or k.dtype != v.dtype:
        return False
    if not (positions.device == q.device == k.device == v.device):
        return False
    if positions.numel() != q.shape[0] or q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False

    attn = self.attn
    if (
        attn.kv_cache_dtype != "auto"
        or attn.calculate_kv_scales
        or attn.kv_sharing_target_layer_name is not None
        or attn.head_size_v != attn.head_size
        or getattr(attn.impl, "dcp_world_size", 1) != 1
        or attn.impl.attn_type != AttentionType.DECODER
        or type(attn.impl).__module__
        != "vllm_fl.dispatch.backends.vendor.metax.impl.attention.flash_attn"
    ):
        return False

    rope = self.rotary_emb
    if not getattr(rope, "is_neox_style", False):
        return False
    if getattr(rope, "rotary_dim", attn.head_size) != attn.head_size:
        return False

    try:
        from vllm.model_executor.layers.attention.attention import get_attention_context

        metadata, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
    except Exception:
        return False

    return (
        metadata is not None
        and kv_cache is not None
        and kv_cache.ndim == 5
        and kv_cache.shape[0] == 2
        and kv_cache.dtype == k.dtype
        and kv_cache.device == k.device
        and kv_cache.shape[-2:] == (attn.num_kv_heads, attn.head_size)
        and kv_cache.stride(-1) == 1
        and kv_cache.stride(-2) == attn.head_size
        and kv_cache.stride(-3) == attn.num_kv_heads * attn.head_size
        and slot_mapping is not None
        and slot_mapping.is_contiguous()
        and slot_mapping.device == k.device
        and slot_mapping.numel() == positions.numel()
        and getattr(metadata, "num_actual_tokens", positions.numel()) == positions.numel()
        and not getattr(metadata, "use_cascade", False)
    )


def _get_cos_sin(rope, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(rope, "_get_cos_sin"):
        return rope._get_cos_sin(device)
    rope.cos_sin_cache = rope.cos_sin_cache.to(device)
    return rope.cos_sin_cache.chunk(2, dim=-1)


def _make_forward(original_forward):
    from vllm.model_executor.layers.attention.attention import (
        unified_attention_with_output,
    )

    @wraps(original_forward)
    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.shape[0] == 0
            or not _can_fuse(self, positions, hidden_states, hidden_states, hidden_states)
        ):
            return original_forward(self, positions, hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if not _can_fuse(self, positions, q, k, v):
            return original_forward(self, positions, hidden_states)

        rope = self.rotary_emb
        cos, sin = _get_cos_sin(rope, positions.device)
        attn = self.attn
        num_tokens = q.shape[0]
        q = q.view(num_tokens, attn.num_heads, attn.head_size)
        k = k.view(num_tokens, attn.num_kv_heads, attn.head_size)
        v = v.view(num_tokens, attn.num_kv_heads, attn.head_size_v)
        output_shape = (num_tokens, attn.num_heads, attn.head_size_v)
        attn_output = torch.empty(output_shape, dtype=q.dtype, device=q.device)
        layer_name = attn.layer_name

        if attn.use_direct_call:
            dependency = _fused_rope_cache_update(
                positions, q, k, v, cos, sin, rope.is_neox_style, layer_name
            )
            with _fused_cache_write_scope(layer_name):
                unified_attention_with_output(
                    q,
                    k,
                    v,
                    attn_output,
                    layer_name,
                    kv_cache_dummy_dep=dependency,
                )
        else:
            encoded_name = _encode_layer_name(layer_name)
            dependency = torch.ops.vllm.metax_fused_rope_cache_update(
                positions,
                q,
                k,
                v,
                cos,
                sin,
                rope.is_neox_style,
                encoded_name,
            )
            with _fused_cache_write_scope(layer_name):
                torch.ops.vllm.unified_attention_with_output(
                    q,
                    k,
                    v,
                    attn_output,
                    encoded_name,
                    kv_cache_dummy_dep=dependency,
                )

        output, _ = self.o_proj(attn_output.reshape(num_tokens, -1))
        return output

    forward._vllm_fl_rope_cache_patch = True
    return forward


def apply_rope_cache_patch() -> bool:
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return True

    from vllm.platforms import current_platform

    if current_platform.vendor_name != "metax":
        return False

    attention_classes = []
    for module_name, class_name in (
        ("llama", "LlamaAttention"),
        ("minicpm", "MiniCPMAttention"),
    ):
        try:
            module = import_module(f"vllm.model_executor.models.{module_name}")
            attention_classes.append(getattr(module, class_name))
        except (ImportError, AttributeError) as exc:
            logger.debug("Cannot install fused RoPE/cache for %s: %s", class_name, exc)
    if not attention_classes:
        return False

    if not hasattr(torch.ops.vllm, _OP_NAME):
        direct_register_custom_op(
            op_name=_OP_NAME,
            op_func=_fused_rope_cache_update,
            fake_impl=_fused_rope_cache_update_fake,
            mutates_args=["query"],
        )

    for attention_class in attention_classes:
        if not getattr(attention_class.forward, "_vllm_fl_rope_cache_patch", False):
            attention_class.forward = _make_forward(attention_class.forward)
    _PATCH_INSTALLED = True
    logger.info("Installed explicit FlagGems RoPE/KV-cache path for %s", ", ".join(
        attention_class.__name__ for attention_class in attention_classes
    ))
    return True