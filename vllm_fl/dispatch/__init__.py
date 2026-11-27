# Copyright (c) 2026 BAAI. All rights reserved.

"""
Dispatch mechanism for vllm-plugin-FL.

This module provides a flexible operator dispatch system that allows
selecting between different backend implementations (FlagGems, PyTorch, etc.)
based on availability and policy configuration.

Usage:
    from vllm_fl.dispatch import get_default_manager, call_op

    # Call an operator through the dispatch system
    result = call_op("silu_and_mul", x)

    # Or use the manager directly
    manager = get_default_manager()
    fn = manager.resolve("rms_norm")
    result = fn(x, residual, weight, epsilon)

Environment Variables:
    VLLM_FL_CONFIG: Path to YAML configuration file (highest priority, overrides env vars)
    VLLM_FL_PREFER: Preferred backend ("flagos", "vendor", "reference")
    VLLM_FL_STRICT: Strict mode: "1" = fail immediately on error (no fallback), "0" = try fallback (default)
    VLLM_FL_DENY_VENDORS: Comma-separated list of denied vendors
    VLLM_FL_ALLOW_VENDORS: Comma-separated list of allowed vendors
    VLLM_FL_PER_OP: Per-operator order (format: op1=a|b|c;op2=x|y)
    VLLM_FL_PLUGIN_MODULES: Comma-separated list of plugin modules to load
    VLLM_FL_LOG_LEVEL: Log level for dispatch module (DEBUG, INFO, WARNING, ERROR)
    VLLM_FL_DISPATCH_DEBUG: Enable debug printing ("1" or "0", default: "0")
        When enabled, prints:
        - Detailed list of registered operators and implementations at initialization
        - Selected backend for each operator call

Configuration File (YAML):
    When VLLM_FL_CONFIG is set, the dispatch system loads configuration from the
    specified YAML file. Example:

        # vllm_fl_dispatch.yaml

        # Preferred backend type: flagos, vendor, or reference
        prefer: vendor

        # Strict mode:
        #   true  = fail immediately on error, no fallback
        #   false = try next backend on failure (default)
        strict: true

        # Vendor whitelist (optional)
        allow_vendors:
          - cuda

        # Vendor blacklist (optional)
        deny_vendors:
          - ascend

        # Per-operator backend selection order (optional)
        # Only the backends listed will be tried, in the specified order.
        # If you only list 2 options, only those 2 will be attempted.
        #
        # Supported tokens:
        #   - flagos        : FlagOS default implementation
        #   - reference     : PyTorch reference implementation
        #   - vendor        : Any available vendor backend (auto-detect)
        #   - vendor:cuda   : Only CUDA vendor backend
        #   - vendor:ascend : Only Ascend vendor backend
        op_backends:
          rms_norm:
            - vendor        # Try any available vendor first
            - flagos        # Then try flagos
            # reference not listed, so it won't be used

          silu_and_mul:
            - vendor:cuda   # Only try CUDA, not other vendors
            - flagos
            - reference
"""

import os

from .types import OpImpl, BackendImplKind, BackendPriority, match_token
from .registry import OpRegistry, OpRegistrySnapshot
from .policy import (
    SelectionPolicy,
    PolicyManager,
    get_policy,
    get_policy_epoch,
    set_global_policy,
    reset_global_policy,
    policy_context,
    policy_from_config,
    with_strict_mode,
    with_preference,
    with_allowed_vendors,
    with_denied_vendors,
    PREFER_DEFAULT,
    PREFER_VENDOR,
    PREFER_REFERENCE,
)
from .manager import OpManager, get_default_manager, reset_default_manager
from .ops import VLLMFLBackendBase
from .discovery import (
    discover_plugins,
    get_discovered_plugins,
    clear_discovered_plugins,
    PLUGIN_GROUP,
    PLUGIN_MODULES_ENV,
)
from .logger_manager import get_logger, set_log_level
from .io_dumper import (
    enable_io_dump,
    disable_io_dump,
    io_dump_step,
    is_dump_enabled,
)
from .io_common import list_model_layers, register_tensor_stat, tensor_stats


def call_op(op_name: str, *args, **kwargs): 
    # 对默认算子管理器 OpManager 的简单封装，方便外部调用。
    """
    Convenience function to call an operator through the default manager.

    Args:
        op_name: Name of the operator
        *args, **kwargs: Arguments passed to the operator

    Returns:
        Result from the operator implementation
    """
    return get_default_manager().call(op_name, *args, **kwargs)


def resolve_op(op_name: str):
    # 对默认算子管理器 OpManager 的简单封装，方便外部调用。
    """
    Convenience function to resolve an operator through the default manager.

    Args:
        op_name: Name of the operator

    Returns:
        Callable implementation function
    """
    return get_default_manager().resolve(op_name)


# Fast-path opt-out: set VLLM_FL_OP_FAST_PATH=0 to disable per-op fn caching
# in hot OOT layers and route every call back through OpManager.call.
_OP_FAST_PATH_ENABLED = os.environ.get("VLLM_FL_OP_FAST_PATH", "1") == "1"
# 默认开启 fast-path，第一次调用时找到算子应该使用哪个实现，后面直接使用找到的实现，避免每次都重新查找。


class CachedOp:
    """Resolve an op once at the call site and refresh on policy changes.

    OpManager.call preserves fallback and IO-dump hooks, but it also pays the
    manager/fallback path on every invocation. Hot layer paths can use CachedOp
    to call the resolved implementation directly after the first lookup.

    The cache is invalidated by both OpManager.policy_epoch and
    PolicyManager.policy_epoch. The latter matters for policy_context() and
    set_global_policy(), which can change the effective backend without
    touching the OpManager instance.

    Cache refresh is best-effort under concurrent calls. If another thread
    changes policy at the same time, a call may observe the previous impl once
    before the next epoch check refreshes it.
    """

    # -----------------CachedOp 就像一个算子实现的缓存器----------------------------
    # -------------本质就是 绕过 mgr.call()，直接调用缓存的实现。---------------------
    # - 第一次调用：查找算子实现，并缓存。
    # - 后续调用：直接使用缓存，减少重复查找。
    # - 策略变化：重新查找，更新缓存。

    __slots__ = (  # __slots__ ：这个类只有这几个属性，减少对象额外的内存开销。
        "_op_name",  # 算子名称
        "_impl", # 	缓存找到的算子实现，初始为空
        "_use_manager_call", # 是否需要通过 OpManager 调用
        "_manager_id",  # 	记录当前使用的是哪个 OpManager
        "_manager_epoch", # 记录 OpManager 的策略版本
        "_policy_epoch", #记录全局策略版本
    ) 

    def __init__(self, op_name: str) -> None:
        self._op_name = op_name
        self._impl = None
        self._use_manager_call = False
        self._manager_id = -1
        self._manager_epoch = -1
        self._policy_epoch = -1

    def __call__(self, *args, **kwargs):
        # CachedOp 最核心的部分：决定算子是直接调用缓存的实现，还是通过 OpManager 调用。
        mgr = get_default_manager() # 获取当前默认的算子管理器，后面通过它查找和调用算子。
        # mgr.call(self._op_name, *args, **kwargs)  这个才是调用算子的实际实现。
        # CachedOp只是一个缓存

        if not _OP_FAST_PATH_ENABLED: # 没有开启快速调用功能。
            return mgr.call(self._op_name, *args, **kwargs)

        if is_dump_enabled(): # 开启了 dump（记录算子输入输出）功能。
            return mgr.call(self._op_name, *args, **kwargs)

        # 两种情况，不开启缓存，也就是不用CachedOp功能

        manager_epoch = mgr.policy_epoch # 获取当前算子管理器的策略版本。
        manager_id = id(mgr) # 获取当前算子管理器的 id。
        policy_epoch = get_policy_epoch() # 获取全局策略版本。
        if (
            self._manager_id != manager_id
            or self._manager_epoch != manager_epoch
            or self._policy_epoch != policy_epoch
        ):  # 如果管理器变了，或者策略版本变了，就清空之前的缓存。
            self._impl = None
            self._use_manager_call = False

        if self._use_manager_call: # 判断是否需要走管理器调用
            return mgr.call(self._op_name, *args, **kwargs)  # 如果之前直接调用算子失败过，就不再直接调用，改为走 mgr.call()。

        impl = self._impl
        if (
            impl is None
            or self._manager_id != manager_id
            or self._manager_epoch != manager_epoch
            or self._policy_epoch != policy_epoch
        ):  # 如果缓存为空，或者缓存已经过期，就重新查找。
            impl = mgr._resolve_impl(self._op_name) # 找到当前应该使用的算子实现。
            mgr._record_first_use(self._op_name, impl) # 记录算子第一次使用的信息。
            self._impl = impl
            # resolve() can initialize the manager and bump its epoch.
            # 上面找到了，这里更新算子管理器的信息
            self._manager_id = manager_id
            self._manager_epoch = mgr.policy_epoch
            self._policy_epoch = get_policy_epoch()

        try:  # 尝试调用缓存的实现。快速路径的核心，不再经过 mgr.call()，而是直接调用找到的算子函数。
            return impl.fn(*args, **kwargs) # impl = mgr._resolve_impl(self._op_name)当前应该使用的算子实现
        except Exception: # 如果缓存的实现调用失败，就清空缓存，改为通过 OpManager 调用。
            self._impl = None
            if get_policy().strict:
                raise
            mgr._mark_failed_impl(self._op_name, impl.impl_id)
            self._use_manager_call = True
            return mgr.call(self._op_name, *args, **kwargs) # 通过 OpManager 调用


__all__ = [ # __all__ 的作用是：规定这个 Python 模块使用 from xxx import * 时，允许导出哪些名称。
        # from vllm_fl.dispatch import * 就会导出下面这些模块
    # Types  算子实现相关的数据类型、优先级等
    "OpImpl",
    "BackendImplKind",
    "BackendPriority",
    "match_token",
    # Registry  	算子注册表，管理注册的算子
    "OpRegistry",
    "OpRegistrySnapshot",
    # Policy  算子选择策略，决定使用哪个后端
    "SelectionPolicy",
    "PolicyManager",
    "get_policy",
    "get_policy_epoch",
    "set_global_policy",
    "reset_global_policy",
    "policy_context",
    "policy_from_config",
    "with_strict_mode",
    "with_preference",
    "with_allowed_vendors",
    "with_denied_vendors",
    "PREFER_DEFAULT",
    "PREFER_VENDOR",
    "PREFER_REFERENCE",
    # Manager  算子管理器，负责查找和调用算子
    "OpManager",
    "get_default_manager",
    "reset_default_manager",
    # Backend base  	后端基类，供不同硬件后端继承
    "VLLMFLBackendBase",
    # Plugin discovery  发现和管理插件
    "discover_plugins",
    "get_discovered_plugins",
    "clear_discovered_plugins",
    "PLUGIN_GROUP",
    "PLUGIN_MODULES_ENV",
    # Logging  日志管理
    "get_logger",
    "set_log_level",
    # IO Dump  记录算子的输入输出
    "enable_io_dump",
    "disable_io_dump",
    "io_dump_step",
    "list_model_layers",
    "register_tensor_stat",
    "tensor_stats",
    # Convenience functions  方便外部使用的调用接口
    "call_op",
    "resolve_op",
    "CachedOp",
]
