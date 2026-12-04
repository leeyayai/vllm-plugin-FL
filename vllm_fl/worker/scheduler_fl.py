# Copyright (c) 2025 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-FL project

from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler as _AsyncScheduler

logger = init_logger(__name__)


class _MTPStructuredOutputManager:
    """Batch xGrammar mask filling for MTP=1 without modifying vLLM."""

    def __init__(self, base_manager: Any):
        import xgrammar as xgr

        self._base = base_manager
        self._batch_matcher = xgr.BatchGrammarMatcher(max_threads=8)
        self._logged_active = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def grammar_bitmask(
        self,
        requests: dict[str, Any],
        structured_output_request_ids: list[str],
        scheduled_spec_decode_tokens: dict[str, list[int]],
    ):
        base = self._base
        if (
            base.vllm_config.num_speculative_tokens != 1
            or len(structured_output_request_ids) <= 1
            or any(
                base._get_reasoner(requests[req_id]) is not None
                for req_id in structured_output_request_ids
            )
        ):
            return base.grammar_bitmask(
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        if not self._logged_active:
            logger.warning(
                "Using plugin-native xGrammar batch mask filling for MTP=1."
            )
            self._logged_active = True

        if base._grammar_bitmask is None:
            if base.backend is None:
                return base.grammar_bitmask(
                    requests,
                    structured_output_request_ids,
                    scheduled_spec_decode_tokens,
                )
            max_batch_size = base.vllm_config.scheduler_config.max_num_seqs
            base._grammar_bitmask = base.backend.allocate_token_bitmask(
                max_batch_size * 2
            )

        cumulative_index = 0
        current_rows: list[tuple[Any, int, bool]] = []
        bonus_rows: list[tuple[Any, int, bool]] = []
        states: list[tuple[Any, str, list[int] | tuple[int, ...]]] = []

        for req_id in structured_output_request_ids:
            structured_request = requests[req_id].structured_output_request
            assert structured_request is not None
            grammar = structured_request.grammar
            assert grammar is not None
            req_tokens = scheduled_spec_decode_tokens.get(req_id, ())
            assert len(req_tokens) <= 1, req_tokens

            if req_tokens:
                current_rows.append((grammar, cumulative_index, True))
                cumulative_index += 1
            bonus_rows.append((grammar, cumulative_index, True))
            cumulative_index += 1
            states.append((grammar, req_id, req_tokens))

        def batch_fill(rows: list[tuple[Any, int, bool]]) -> bool:
            matchers = []
            indices = []
            for grammar, index, apply_bitmask in rows:
                if apply_bitmask and not grammar.is_terminated():
                    matcher = getattr(grammar, "matcher", None)
                    if matcher is None:
                        return False
                    matchers.append(matcher)
                    indices.append(index)
                else:
                    base._grammar_bitmask[index].fill_(base._full_mask)
            if matchers:
                self._batch_matcher.batch_fill_next_token_bitmask(
                    matchers, base._grammar_bitmask, indices
                )
            return True

        if not batch_fill(current_rows):
            return base.grammar_bitmask(
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        advanced_grammars = []
        for grammar, req_id, req_tokens in states:
            if req_tokens and req_tokens[0] != -1 and not grammar.is_terminated():
                accepted = grammar.accept_tokens(req_id, [req_tokens[0]])
                assert accepted, (
                    req_tokens[0],
                    req_id,
                    scheduled_spec_decode_tokens,
                )
                advanced_grammars.append(grammar)

        if not batch_fill(bonus_rows):
            for grammar in advanced_grammars:
                grammar.rollback(1)
            return base.grammar_bitmask(
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        for grammar in advanced_grammars:
            grammar.rollback(1)

        bitmask_tensor = base._grammar_bitmask
        if cumulative_index < bitmask_tensor.shape[0]:
            bitmask_tensor = bitmask_tensor[:cumulative_index]
        return bitmask_tensor.numpy()


class AsyncSchedulerFL(_AsyncScheduler):
    """vLLM async scheduler with plugin-owned MTP xGrammar batching and
    multi-signal adaptive prefill token budget (prompt length + queue/decode
    pressure + KV cache usage safety valve).
    """

    def __init__(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config")
        manager = kwargs.get("structured_output_manager")
        if (
            vllm_config is not None
            and vllm_config.num_speculative_tokens == 1
            and manager is not None
        ):
            kwargs["structured_output_manager"] = _MTPStructuredOutputManager(manager)
            logger.warning(
                "Enabled plugin-native xGrammar batch mask filling for MTP=1 "
                "(max_threads=8)."
            )
        super().__init__(*args, **kwargs)
        self._base_max_num_scheduled_tokens = getattr(
            self, "max_num_scheduled_tokens", None
        )

    def _compute_adaptive_budget(self, base_budget: int) -> int:
        # 1. Inspect active running decode/prefill requests
        n_decode = 0
        max_prompt = 0
        for req in self.running:
            prompt_len = getattr(req, "num_prompt_tokens", 0) or 0
            computed = getattr(req, "num_computed_tokens", 0) or 0
            if computed < prompt_len:
                if prompt_len > max_prompt:
                    max_prompt = prompt_len
            else:
                n_decode += 1

        # 2. Peek first few waiting requests (O(1))
        n_waiting = len(self.waiting) if self.waiting is not None else 0
        if n_waiting > 0:
            try:
                checked = 0
                for req in self.waiting:
                    prompt_len = getattr(req, "num_prompt_tokens", 0) or 0
                    if prompt_len > max_prompt:
                        max_prompt = prompt_len
                    checked += 1
                    if checked >= 4:
                        break
            except Exception:
                pass

        # Pure decode step: no prefill work pending
        if max_prompt == 0:
            return base_budget

        # 3. Multi-signal budget selection (prompt length + decode/queue pressure)
        if max_prompt > 4096:
            # Long context (e.g. 16K): open full ceiling to saturate Prefill/Mixed & cut TTFT
            target = base_budget
        elif max_prompt > 2048:
            # Medium context (e.g. 4K): 4096 on ramp-up/deep queue, 2048 under high decode + shallow queue
            if n_decode < 16 or n_waiting >= 16:
                target = min(base_budget, 4096)
            else:
                target = min(base_budget, 2048)
        else:
            # Short context (<= 2K): keep compact for minimal TTFT & ITL
            target = min(base_budget, 2048)

        # 4. KV cache high-watermark safety valve (prevent OOM / preemption)
        kv_usage = float(getattr(self.kv_cache_manager, "usage", 0.0) or 0.0)
        if kv_usage >= 0.97:
            target = min(target, 2048)
        elif kv_usage >= 0.95:
            target = min(target, 4096)

        min_decode_floor = max(len(self.running), 1)
        return min(max(target, min_decode_floor), base_budget)

    def schedule(self, *args, **kwargs):
        base_budget = self._base_max_num_scheduled_tokens
        if base_budget is None or base_budget <= 2048:
            return super().schedule(*args, **kwargs)

        step_budget = self._compute_adaptive_budget(base_budget)
        self.max_num_scheduled_tokens = step_budget
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = base_budget
