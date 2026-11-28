# Copyright (c) 2026 BAAI. All rights reserved.

"""
Core operator dispatch manager.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Set, Tuple

from .registry import OpRegistry
from .policy import SelectionPolicy, get_policy
from .types import OpImpl, BackendImplKind, match_token
from .io_dumper import (
    dump_before,
    dump_after,
    dump_cleanup,
    is_dump_enabled,
)
from .io_common import make_module_tag, make_op_tag, next_exec_order


logger = logging.getLogger(__name__)

# Debug printing control
_DISPATCH_DEBUG = os.getenv("VLLM_FL_DISPATCH_DEBUG", "0") == "1"
# 控制调试信息，以及把实际使用过的算子记录到 FlagGems 的日志文件中。
# 从环境变量读取 VLLM_FL_DISPATCH_DEBUG，默认关闭调试信息。设置为 "1"：开启调试。

# Record which dispatch-level ops are used into the FlagGems oplist file,
# 定义记录用的变量，确保线程安全。
_FLAGOS_OPLIST_LOCK = threading.Lock() # 线程锁，防止多个线程同时写记录。
_RECORDED_FLAGOS_OPS: Set[Tuple[str, str]] = set()  # (op_name, impl_id)
# 集合，保存已经记录过的算子。算子实现是有id的，如：("silu_and_mul", "fl_silu_and_mul")


def _record_default_flagos_op(op_name: str, impl: OpImpl) -> None:
    """Record dispatch-level op usage into the FlagGems oplist file.
      记录算子使用情况，把当前使用的算子及其具体实现记录到 FlagGems 的日志文件中。

    Writes through the FlagGems logger's file handlers directly so that the
    record goes via the same file descriptor that FlagGems itself uses.  This
    avoids a file-position race between two independent file descriptors (the
    old ``open(path, "a+")`` approach vs FlagGems' ``FileHandler(mode="w")``)
    that caused dispatch entries to be silently overwritten in short-lived
    processes such as offline inference.
    """
    key = (op_name, impl.impl_id)
    with _FLAGOS_OPLIST_LOCK:  # 加锁,推理中可能有多个线程同时调用算子，记录一次即可。
        # 为什么记录一次就行？
        #  (op_name, impl.impl_id) ，这里的key是包括：算子实现id的
        # 如果服务运行期间没有切换算子策略，那么通常使用的实现不会变化。
        # 如果发生了策略切换，或者重新选择了后端，就可能使用新的实现。
        if key in _RECORDED_FLAGOS_OPS:  # 如果已经记录过，就直接返回。
            return
        try:
            fg_logger = logging.getLogger("flag_gems") # 找到 FlagGems 的日志处理器
            line = (
                f"[DEBUG] vllm_fl.dispatch.ops.{op_name}: {impl.impl_id}"
            ) # 
            # Write directly through each FlagGems-owned FileHandler so
            # that the file position stays synchronised with FlagGems'
            # own writes.  Using ``logger.debug()`` would prepend an
            # unwanted ``[DEBUG] flag_gems.<funcName>:`` prefix added by
            # the handler's formatter.
            for handler in fg_logger.handlers:  # 遍历 FlagGems 的所有日志处理器
                if (
                    isinstance(handler, logging.FileHandler) # 只选择 FlagGems 自己管理的文件日志处理器。
                    and getattr(handler, "_flaggems_owned", False)
                ):
                    handler.stream.write(line + "\n")
                    handler.stream.flush()
            _RECORDED_FLAGOS_OPS.add(key)
        except Exception:
            # Never break inference/serving due to diagnostics I/O.
            return


@dataclass  # 定义 OpManager 的状态
class _OpManagerState:
    """Internal state for OpManager."""
    init_pid: int = -1  # 初始化时的进程 ID
    initialized: bool = False # 	是否已经初始化
    policy_epoch: int = 0 # 当前策略版本号

# ----------------------------算子管理器--------------------------------
class OpManager: 
    """
    Main manager for operator dispatching and selection.
    管理有哪些算子实现、应该选择哪个实现、缓存选择结果，以及处理失败的实现。
    Responsibilities:
    - Lazy initialization and plugin discovery
    - Multi-process safety (PID detection + at_fork)
    - Policy-based operator selection
    - Dispatch caching with invalidation
    """
    # ----------------------------初始化管理器-----------------------------
    def __init__(self, registry: Optional[OpRegistry] = None) -> None:
        self._lock = threading.RLock()  # 线程锁，防止多个线程同时写状态。
        self._registry = registry or OpRegistry() # 算子注册表，保存有哪些算子实现。
        self._state = _OpManagerState() # 保存管理器的运行状态，例如是否初始化、当前策略版本。
        # Cache for resolve(): (op_name, policy, epoch) -> chosen impl.
        # 缓存已经选好的算子实现。silu_and_mul -> FlagGems实现
        self._dispatch_cache: Dict[Tuple[str, "SelectionPolicy", int], OpImpl] = {}
        # Cache for resolve_candidates(): (op_name, policy, epoch) -> ordered impls.
        self._candidates_cache: Dict[ # 缓存算子的候选实现列表。
            #silu_and_mul:
                # 1. FlagGems实现
                # 2. Triton实现
                # 3. PyTorch实现
            Tuple[str, "SelectionPolicy", int], list[OpImpl]
        ] = {}
        # 记录每个算子最近使用的是哪个实现。
        self._called_ops: Dict[str, str] = {}  # Map op_name -> last_used_impl_id
        # 记录哪些实现执行失败过
        self._failed_impls: Dict[str, Set[str]] = {}  # Map op_name -> set of failed impl_ids

        # Register at_fork handler for multi-process safety 多进程使用
        try:
            # 注册 at_fork 处理函数，用于在子进程创建后重置状态。self._reset_after_fork
            os.register_at_fork(after_in_child=self._reset_after_fork)
        except AttributeError:
            # os.register_at_fork not available (Windows)
            pass

    @property
    def registry(self) -> OpRegistry:
        """Get the underlying operator registry."""
        return self._registry  # _registry,
    # 通过manager.registry使用，@property 的作用是让你像访问属性一样调用它，不需要写括号。

    @property
    def policy_epoch(self) -> int:
        """Current manager policy epoch used to invalidate dispatch caches."""
        return self._state.policy_epoch  # _state.policy_epoch

    def _reset_after_fork(self) -> None:  # 多进程使用，重置
        """Reset state after process fork."""
        with self._lock:
            self._state.initialized = False
            self._state.init_pid = -1
            self._state.policy_epoch += 1
            self._dispatch_cache.clear()
            self._candidates_cache.clear()
            self._called_ops.clear()
            self._failed_impls.clear()
            logger.debug("OpManager reset after fork")

    def bump_policy_epoch(self) -> None:  # 策略发生变化时，清理缓存
        """
        Increment policy epoch to invalidate dispatch cache.

        Call this when policy changes at runtime.
        """
        with self._lock:
            self._state.policy_epoch += 1  # 策略版本号增加，无效缓存
            self._dispatch_cache.clear()  # 清理缓存，使所有缓存的实现都无效
            self._candidates_cache.clear()  # 清理缓存，使所有缓存的候选实现都无效
            self._failed_impls.clear()  # 清理缓存，使所有缓存的失败实现都无效
            logger.debug(f"Policy epoch bumped to {self._state.policy_epoch}")

    def clear_failed_impls(self, op_name: Optional[str] = None) -> None:  # 清理失败的实现缓存
        """
        Clear the failed implementations cache.

        This allows previously failed implementations to be retried.

        Args:
            op_name: If specified, only clear failed impls for this operator.
                     If None, clear all failed impls.
        """
        with self._lock:
            if op_name is None:
                self._failed_impls.clear()
                logger.debug("Cleared all failed implementations cache")
            elif op_name in self._failed_impls:
                del self._failed_impls[op_name]
                logger.debug(f"Cleared failed implementations cache for op '{op_name}'")

    def get_failed_impls(self, op_name: Optional[str] = None) -> Dict[str, Set[str]]:  # 获取失败的实现缓存
        """
        Get the failed implementations cache.

        Args:
            op_name: If specified, return failed impls only for this operator.

        Returns:
            Dict mapping op_name to set of failed impl_ids.
        """
        with self._lock:
            if op_name is None:
                return {k: v.copy() for k, v in self._failed_impls.items()}
            elif op_name in self._failed_impls:
                return {op_name: self._failed_impls[op_name].copy()}
            else:
                return {}

    # -----------------------确保 OpManager 在当前进程中完成初始化，并注册内置算子---------------------
    def ensure_initialized(self) -> None: # 确保 OpManager 在当前进程中完成初始化，并注册内置算子
        """
        Ensure the manager is initialized in the current process.

        Performs:
        1. PID check (multi-process safety)
        2. Register built-in operator implementations
        """
        with self._lock:  # 加锁，然后获取当前进程的 PID（进程 ID）
            pid = os.getpid()

            # Check if already initialized in this process
            if self._state.initialized and self._state.init_pid == pid: # 是否初始化过
                return
            # 如果已经初始化，而且 PID 一样，就直接返回，不再重复初始化。
            # 为什么还要检查 PID？
            # 因为 vLLM 可能使用多进程。父进程初始化过，不代表子进程也完成了初始化。

            logger.debug(f"Initializing OpManager in PID {pid}")

            # Mark as initialized
            self._state.initialized = True
            self._state.init_pid = pid

            # ---------------------注册内置算子----------------
            # Register built-in operators
            # 导入 builtin_ops，然后调用 register_builtins()，把项目自带的算子实现注册到 Registry 中
            # silu_and_mul:
            #     FlagGems 实现
            #     PyTorch 实现

            # gelu_and_mul:
            #     FlagGems 实现
            #     PyTorch 实现
            from . import builtin_ops  
            builtin_ops.register_builtins(self._registry)  # 

            # 因为注册了新的算子实现 清理缓存 Invalidate cache
            self._state.policy_epoch += 1
            self._dispatch_cache.clear()
            self._candidates_cache.clear()

            # 统计注册情况 Print initialization summary
            snap = self._registry.snapshot()
            total_ops = len(snap.impls_by_op) # 总算子数
            total_impls = sum(len(impls) for impls in snap.impls_by_op.values()) # 总实现数

            logger.info(f"OpManager initialized: {total_ops} ops with {total_impls} implementations")

            # Group implementations by kind for summary 按实现类型统计数量
            vendor_count = sum(1 for impls in snap.impls_by_op.values() # 统计厂商提供的算子实现数量
                             for impl in impls if impl.kind == BackendImplKind.VENDOR)
            reference_count = sum(1 for impls in snap.impls_by_op.values()
                                for impl in impls if impl.kind == BackendImplKind.REFERENCE)
            default_count = sum(1 for impls in snap.impls_by_op.values()
                              for impl in impls if impl.kind == BackendImplKind.DEFAULT)

            logger.debug(f"  Vendor: {vendor_count}, Default: {default_count}, Reference: {reference_count}")

            # Print detailed operator list if debug is enabled
            if _DISPATCH_DEBUG:# 如果开启了调试模式，就打印每种算子具体注册了哪些实现。
                self._print_registered_operators()

    def _print_registered_operators(self) -> None: # 打印注册的算子和实现
        """Print detailed list of registered operators and their implementations."""
        snap = self._registry.snapshot()

        logger.info("\n" + "="*80)
        logger.info("VLLM-FL Dispatch: Registered Operators")
        logger.info("="*80)

        # Sort operators by name for consistent output
        sorted_ops = sorted(snap.impls_by_op.items())

        for op_name, impls in sorted_ops:
            logger.info(f"\n[Operator: {op_name}]")
            # Sort implementations by priority (highest first)
            sorted_impls = sorted(impls, key=lambda x: (x.priority, x.impl_id), reverse=True)

            for impl in sorted_impls:
                available = "✓" if impl.is_available() else "✗"
                vendor_info = f", vendor={impl.vendor}" if impl.vendor else ""
                logger.info(f"  {available} {impl.impl_id} (kind={impl.kind.value}, priority={impl.priority}{vendor_info})")

        logger.info("\n" + "="*80 + "\n")

    # -----------------------检查算子实现是否符合策略的供应商过滤---------------------
    def _matches_vendor_filters(self, impl: OpImpl, policy: SelectionPolicy) -> bool:
        """Check if implementation matches policy vendor filters."""
        if impl.kind != BackendImplKind.VENDOR:
            return True

        if impl.vendor is None:
            return False

        # Check deny list
        if impl.vendor in policy.deny_vendors:
            return False

        # Check allow list (if specified)
        if policy.allow_vendors is not None and impl.vendor not in policy.allow_vendors:
            return False

        return True

    # -----------------------获取默认选择顺序---------------------
    def _default_order(self, policy: SelectionPolicy) -> list[str]:
        """Get default selection order based on policy."""
        return policy.get_default_order()

    # -----------------------记录首次使用算子实现---------------------
    def _record_first_use(self, op_name: str, impl: OpImpl) -> None:
        """Log and record the selected implementation when it changes."""
        impl_id = impl.impl_id
        last_impl_id = self._called_ops.get(op_name)

        if last_impl_id == impl_id:
            return

        with self._lock:
            last_impl_id = self._called_ops.get(op_name)
            if last_impl_id == impl_id:
                return

            if last_impl_id is None:
                logger.info(
                    f"Op '{op_name}' using '{impl_id}' "
                    f"(kind={impl.kind.value}, vendor={impl.vendor})"
                )
            else:
                logger.info(
                    f"Op '{op_name}' switched from '{last_impl_id}' to '{impl_id}' "
                    f"(kind={impl.kind.value}, vendor={impl.vendor})"
                )

            if impl.kind == BackendImplKind.DEFAULT:
                _record_default_flagos_op(op_name, impl)

            self._called_ops[op_name] = impl_id

    # -----------------------记录算子实现失败失败---------------------
    def _mark_failed_impl(self, op_name: str, impl_id: str) -> None:
        """Remember that an implementation failed for fallback selection."""
        with self._lock:
            if op_name not in self._failed_impls:
                self._failed_impls[op_name] = set()
            self._failed_impls[op_name].add(impl_id)

    # -----------------------重点：根据策略选择算子实现---------------------
    def _resolve_impl(self, op_name: str) -> OpImpl:
        """Resolve and cache the best implementation for an operator."""
        self.ensure_initialized()

        policy = get_policy()
        epoch = self._state.policy_epoch

        cache_key = (op_name, policy, epoch)
        cached = self._dispatch_cache.get(cache_key)
        if cached is not None: # 如果缓存中已经有了，就直接返回
            return cached

        candidates = self._compute_candidates(op_name, policy) # 筛选出真正可用的算子实现
        order = policy.per_op_order_dict.get(op_name) or self._default_order(policy)

        chosen: Optional[OpImpl] = None
        for token in order:
            matches = [c for c in candidates if match_token(c, token)]
            if not matches:
                continue

            matches.sort(key=lambda x: (x.priority, x.impl_id), reverse=True)
            chosen = matches[0]
            break

        if chosen is None:
            if policy.strict:
                raise RuntimeError(
                    f"No implementation available for op='{op_name}' under strict policy. "
                    f"Candidates: {[c.impl_id for c in candidates]}"
                )
            raise RuntimeError(
                f"No implementation selected for op='{op_name}'. "
                f"Candidates: {[c.impl_id for c in candidates]}, Order: {order}"
            )

        self._dispatch_cache[cache_key] = chosen

        if _DISPATCH_DEBUG:
            vendor_info = f", vendor={chosen.vendor}" if chosen.vendor else ""
            logger.debug(
                f"[DISPATCH] Op '{op_name}' -> '{chosen.impl_id}' "
                f"(kind={chosen.kind.value}{vendor_info})"
            )

        return chosen

    def _compute_candidates(self, op_name: str, policy: SelectionPolicy) -> list[OpImpl]:
        """Build the filtered candidate list for an op without ordering."""
        snap = self._registry.snapshot()
        candidates = list(snap.impls_by_op.get(op_name, []))
        candidates = [c for c in candidates if self._matches_vendor_filters(c, policy)]

        available: list[OpImpl] = []
        for c in candidates:
            try:
                if c.is_available():
                    available.append(c)
                else:
                    logger.debug(
                        f"Implementation {c.impl_id} not available for op={op_name}"
                    )
            except Exception as e:
                logger.warning(f"Error checking availability of {c.impl_id}: {e}")
                continue

        if not available:
            raise RuntimeError(
                f"No available implementation for op='{op_name}'. "
                f"Registered: {[impl.impl_id for impl in snap.impls_by_op.get(op_name, [])]}"
            )

        return available

    def resolve(self, op_name: str) -> Callable:
        """
        Resolve and return the best implementation for an operator.

        Selection process:
        1. Check dispatch cache
        2. Get all registered implementations
        3. Filter by policy (vendor allow/deny)
        4. Filter by availability (is_available())
        5. Select best match using per-op order or default order
        6. Cache the result

        Args:
            op_name: Name of the operator to resolve

        Returns:
            Callable implementation function

        Raises:
            RuntimeError: If no implementation found
        """
        return self._resolve_impl(op_name).fn

    def resolve_candidates(self, op_name: str) -> list[OpImpl]:
        """
        Resolve and return all available implementations for an operator,
        sorted by priority (highest first).

        This is similar to resolve() but returns all viable candidates
        instead of just the best one. Useful for fallback mechanisms.

        Args:
            op_name: Name of the operator to resolve

        Returns:
            List of OpImpl sorted by priority (highest first)

        Raises:
            RuntimeError: If no implementation found
        """
        self.ensure_initialized()

        policy = get_policy()
        epoch = self._state.policy_epoch
        cache_key = (op_name, policy, epoch)
        cached = self._candidates_cache.get(cache_key)
        if cached is not None:
            return cached

        candidates = self._compute_candidates(op_name, policy)
        order = policy.per_op_order_dict.get(op_name) or self._default_order(policy)

        sorted_candidates: list[OpImpl] = []
        for token in order:
            matches = [c for c in candidates if match_token(c, token)]
            if matches:
                matches.sort(key=lambda x: (x.priority, x.impl_id), reverse=True)
                sorted_candidates.extend(matches)

        seen = set()
        unique_candidates: list[OpImpl] = []
        for c in sorted_candidates:
            if c.impl_id not in seen:
                seen.add(c.impl_id)
                unique_candidates.append(c)

        if not unique_candidates:
            raise RuntimeError(
                f"No implementation selected for op='{op_name}'. "
                f"Candidates: {[c.impl_id for c in candidates]}, Order: {order}"
            )

        self._candidates_cache[cache_key] = unique_candidates
        return unique_candidates

    def _call_with_hooks(self, op_name: str, fn, args: tuple, kwargs: dict):
        """Call fn, wrapping with IO dump hooks only when enabled.

        A single execution-order number is allocated so that log lines
        and dump files can be correlated.  If ``fn`` raises, any dump
        pairing pushed by ``dump_before`` is cleaned up to keep the
        thread-local stack consistent.

        Hook failures are logged and swallowed so that diagnostic hooks
        never break the dispatched operator call.
        """
        do_dump = is_dump_enabled()

        if not do_dump:
            return fn(*args, **kwargs)

        order = next_exec_order()
        module_tag = make_module_tag()
        op_tag = make_op_tag(op_name)

        try:
            dump_before(op_name, args, kwargs, exec_order=order,
                        module_tag=module_tag, op_tag=op_tag)
        except Exception as e:
            logger.debug(f"dump_before hook failed for '{op_name}': {e}")

        try:
            result = fn(*args, **kwargs)
        except Exception:
            try:
                dump_cleanup(op_name)
            except Exception:
                pass
            raise

        try:
            dump_after(op_name, args, result)
        except Exception as e:
            logger.debug(f"dump_after hook failed for '{op_name}': {e}")

        return result

    # -----------------------重点：根据策略选择算子实现---------------------  
    #   _resolve_impl()，它负责选择使用哪个算子实现；而这里的 call() 负责执行算子，并在执行失败时尝试其他实现。
    def call(self, op_name: str, *args, **kwargs):
        """
        Resolve and call an operator implementation with optional fallback support.

        Behavior is controlled by the active policy's strict flag (VLLM_FL_STRICT):
          - VLLM_FL_STRICT=0 (default): fallback mode — if the primary implementation
            fails, the system automatically tries the next available implementation.
          - VLLM_FL_STRICT=1: strict mode — fail immediately on the first error,
            no fallback is attempted.

        Logs on first call or when the implementation changes (e.g., backend switch).

        Args:
            op_name: Name of the operator
            *args, **kwargs: Arguments passed to the implementation

        Returns:
            Result from the implementation

        Raises:
            RuntimeError: If all implementations fail (fallback mode) or
                         if the primary implementation fails (strict mode)
        """
        enable_fallback = not get_policy().strict

        if not enable_fallback:
            impl = self._resolve_impl(op_name)
            self._record_first_use(op_name, impl)

            return self._call_with_hooks(op_name, impl.fn, args, kwargs)
        candidates = self.resolve_candidates(op_name) # 筛选出真正可用的算子实现
        last_error = None

        # Get failed implementations for this op (skip them)
        failed_impl_ids = self._failed_impls.get(op_name, set())

        # Filter out failed implementations
        available_candidates = [
            impl for impl in candidates if impl.impl_id not in failed_impl_ids
        ]

        if not available_candidates:
            # All implementations have failed before, raise error
            raise RuntimeError(
                f"All implementations for op='{op_name}' have failed previously. "
                f"Failed impl_ids: {failed_impl_ids}"
            )

        for idx, impl in enumerate(available_candidates):
            try:
                # Log primary implementation or fallback attempts
                if idx == 0:
                    # Primary implementation
                    self._record_first_use(op_name, impl)
                else:
                    # Always log fallback attempts (these are important runtime events)
                    logger.info(
                        f"Op '{op_name}' fallback to '{impl.impl_id}' "
                        f"(kind={impl.kind.value}, vendor={impl.vendor})"
                    )

                result = self._call_with_hooks(op_name, impl.fn, args, kwargs)

                # Update tracked impl_id on success (for fallback case)
                if idx > 0:
                    with self._lock:
                        self._called_ops[op_name] = impl.impl_id
                if impl.kind == BackendImplKind.DEFAULT:
                    _record_default_flagos_op(op_name, impl)

                return result

            except Exception as e:
                last_error = e
                # Mark this implementation as failed
                self._mark_failed_impl(op_name, impl.impl_id)

                if idx < len(available_candidates) - 1:
                    # Not the last candidate, log warning and try next
                    logger.warning(
                        f"Implementation '{impl.impl_id}' failed for op '{op_name}': {e}"
                    )
                else:
                    # Last candidate failed, log error
                    logger.error(
                        f"Last implementation '{impl.impl_id}' failed for op '{op_name}': {e}"
                    )

        # All implementations failed
        raise RuntimeError(
            f"All {len(available_candidates)} implementation(s) failed for op='{op_name}'. "
            f"Last error: {last_error}"
        ) from last_error

    def get_selected_impl_id(self, op_name: str) -> str:
        """
        Get the impl_id of the currently selected implementation.

        Args:
            op_name: Name of the operator

        Returns:
            Implementation ID string
        """
        return self._resolve_impl(op_name).impl_id


# Global default instance  # 管理一个全局默认的 OpManager，保证整个程序默认使用同一个管理器。
_default_manager: Optional[OpManager] = None  # 保存默认的 OpManager，初始为 None，表示还没有创建。
# 线程锁，防止多个线程同时创建管理器。
_manager_lock = threading.RLock()


def get_default_manager() -> OpManager: # 获取默认管理器
    """Get or create the global default OpManager instance."""
    global _default_manager # 全局默认管理器
    # 单例模式，确保全局只有一个默认 OpManager 实例。
    # 加global，确保在函数内部可以修改全局变量。

    if _default_manager is None:
        with _manager_lock: # A 发现管理器不存在，进入加锁。 
            if _default_manager is None: # 检查是否还是 None，防止其他线程已经创建了。
                _default_manager = OpManager() # 没有才创建

    #  单例模式：要检查两次
    # 假设线程 A 和线程 B 同时调用：
    # - A 发现管理器不存在，进入加锁。
    # - B 也发现管理器不存在，但需要等待 A 释放锁。
    # - A 创建管理器并释放锁。
    # - B 获得锁，再检查一次，发现已经创建，就不再创建。

    return _default_manager


def reset_default_manager() -> None: # 重置默认管理器
    """Reset the global default OpManager (useful for testing)."""
    global _default_manager

    with _manager_lock: # 加锁后，把默认管理器重新设置为 None。
        _default_manager = None
