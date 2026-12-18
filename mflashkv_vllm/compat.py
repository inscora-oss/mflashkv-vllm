# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors
"""Guarded compatibility patches for vLLM / ReVolta offloading scheduler bugs.

Two interacting bugs in ``OffloadingConnectorScheduler`` + ``TieringOffloadingManager``
can cause cold session restores from any secondary tier (``mflashkv``, ``fs``,
``revolta_fs``) to fail and fall back to a full cold prefill on long multi-turn
hybrid (attention + Mamba/GDN/SWA) conversations:

1. ``OffloadingConnectorScheduler._sliding_window_lookup`` treats a deferred
   lookup (``result is None``) as ``result = False``, resetting
   ``consecutive_hits = 0``. With ``TieringOffloadingManager``, ``None`` already
   means a confirmed secondary-tier hit whose primary CPU slot has been reserved
   and queued for promotion. Treating it as ``False`` forces the loop to scan
   all the way back to index 0, promoting every historical Mamba/SWA/draft
   checkpoint on NVMe instead of only the trailing ``sliding_window_size``
   blocks.

2. If promotions saturate the primary CPU pool during ``_lookup()``, a later KV
   group sees ``primary_tier.prepare_write() -> None`` -> ``lookup() -> False``
   and returns ``0``, causing ``_lookup()`` to return ``0`` (hard miss) while
   leaving all already-queued promotions in
   ``TieringOffloadingManager._pending_load_submissions`` to execute in
   ``take_events()`` and pin the CPU pool for wasted NVMe reads.

Every patch here is guarded by explicit skip checks (opt-out env var,
idempotency flag, parameter-signature verification, and AST inspection of the
target method). Once upstream vLLM / ReVolta fixes either behavior — or if the
method signature changes — the corresponding patch skips itself cleanly.
"""

from __future__ import annotations

import ast
import functools
import inspect
import logging
import os
import textwrap
from collections.abc import Iterable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

DISABLE_SCHEDULER_PATCH_ENV = "MFLASHKV_DISABLE_SCHEDULER_PATCH"
_PATCHED_ATTR = "_mflashkv_patched"
_ORIG_ATTR = "_mflashkv_orig"

_EXPECTED_SW_PARAMS = ("self", "keys", "sliding_window_size", "req_context")


def _is_patch_disabled() -> bool:
    val = os.environ.get(DISABLE_SCHEDULER_PATCH_ENV, "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _is_none_comparison(test: ast.expr) -> str | None:
    """Return variable name if ``test`` is ``<var> is None`` or ``None is <var>``."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return None
    if not isinstance(test.ops[0], ast.Is) or len(test.comparators) != 1:
        return None
    left = test.left
    right = test.comparators[0]
    if (
        isinstance(left, ast.Name)
        and isinstance(right, ast.Constant)
        and right.value is None
    ):
        return left.id
    if (
        isinstance(right, ast.Name)
        and isinstance(left, ast.Constant)
        and left.value is None
    ):
        return right.id
    return None


def _assigns_bool_constant(stmts: list[ast.stmt], var_name: str, value: bool) -> bool:
    for stmt in stmts:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is value
            and any(
                isinstance(t, ast.Name) and t.id == var_name for t in stmt.targets
            )
        ):
            return True
    return False


def _has_lookup_call(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "lookup"
        ):
            return True
    return False


def _needs_sliding_window_patch(func: Any) -> tuple[bool, str]:
    """Check whether ``_sliding_window_lookup`` matches the known buggy form."""
    if getattr(func, _PATCHED_ATTR, False):
        return False, "already patched"

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        return False, f"could not inspect signature ({exc})"

    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    required_kwonly = [
        p
        for p in sig.parameters.values()
        if p.kind is inspect.Parameter.KEYWORD_ONLY
        and p.default is inspect.Parameter.empty
    ]
    param_names = tuple(p.name for p in positional)
    if param_names != _EXPECTED_SW_PARAMS or required_kwonly:
        return False, f"unexpected signature {sig}"

    try:
        src = inspect.getsource(func)
    except (OSError, TypeError) as exc:
        return False, f"source unavailable ({exc})"

    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError as exc:
        return False, f"could not parse source ({exc})"

    if not _has_lookup_call(tree):
        return False, "unexpected body (no manager.lookup call)"

    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        var_name = _is_none_comparison(node.test)
        if var_name is None:
            continue
        if _assigns_bool_constant(node.body, var_name, False):
            return True, f"detected `{var_name} is None` -> `{var_name} = False` bug"

    return False, "upstream already handles deferred hits"


def _needs_lookup_rollback_patch(
    func: Any, tiering_cls: type[Any] | None
) -> tuple[bool, str]:
    """Check whether ``_lookup`` needs orphaned-promotion cancellation on ``0``."""
    if getattr(func, _PATCHED_ATTR, False):
        return False, "already patched"

    if tiering_cls is None or not hasattr(tiering_cls, "_flush_pending_promotions"):
        return False, "TieringOffloadingManager has no deferred promotion queue"

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        return False, f"could not inspect signature ({exc})"

    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if (
        len(positional) < 2
        or positional[0].name != "self"
        or positional[1].name != "req_status"
    ):
        return False, f"unexpected signature {sig}"

    try:
        src = inspect.getsource(func)
    except (OSError, TypeError) as exc:
        return False, f"source unavailable ({exc})"

    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError as exc:
        return False, f"could not parse source ({exc})"

    has_return_zero = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Constant)
            and node.value.value == 0
            and not isinstance(node.value.value, bool)
        ):
            has_return_zero = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr.lower()
            if "promotion" in attr and any(
                verb in attr for verb in ("cancel", "abort", "discard", "rollback")
            ):
                return False, f"upstream _lookup already calls {node.func.attr}()"

    if not has_return_zero:
        return False, "unexpected body (no `return 0` path)"

    return True, "detected `return 0` without pending-promotion rollback"


def _iter_tiering_managers(manager: Any) -> Iterable[Any]:
    """Yield every tiering manager (flat or nested inside a grouped manager)."""
    seen: set[int] = set()
    stack: list[Any] = [manager]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        yield cur
        sub_managers = getattr(cur, "managers", None)
        if isinstance(sub_managers, dict):
            stack.extend(sub_managers.values())


def _cancel_pending_promotions(manager: Any, req_status: Any) -> int:
    """Release tentative CPU slots for unsubmitted promotions of ``req_status``.

    Only touches ``_pending_load_submissions`` (promotions queued during the
    current engine step that have not yet been submitted to any secondary tier
    worker thread). Already in-flight jobs in ``_transfer_jobs`` are untouched.
    """
    req_context = getattr(req_status, "req_context", None)
    req_id = getattr(req_context, "req_id", None)
    if manager is None or req_id is None:
        return 0

    cancelled = 0
    for sub in _iter_tiering_managers(manager):
        pending_by_tier = getattr(sub, "_pending_load_submissions", None)
        primary = getattr(sub, "primary_tier", None)
        complete_write = getattr(primary, "complete_write", None)
        if not isinstance(pending_by_tier, dict) or not callable(complete_write):
            continue
        for pending_by_ctx in pending_by_tier.values():
            if not isinstance(pending_by_ctx, dict):
                continue
            entry = pending_by_ctx.pop(req_id, None)
            if entry is None:
                continue
            keys = getattr(entry, "keys", None)
            entry_ctx = getattr(entry, "req_context", req_context)
            if keys:
                complete_write(keys, entry_ctx, False)
                cancelled += len(keys)

    if cancelled:
        logger.debug(
            "mflashkv compat: cancelled %d orphaned pending promotion(s) for "
            "request %s after _lookup() returned 0.",
            cancelled,
            req_id,
        )
    return cancelled


def _make_patched_sliding_window_lookup(orig: Any) -> Any:
    @functools.wraps(orig)
    def _patched_sliding_window_lookup(
        self: Any,
        keys: Sequence[Any],
        sliding_window_size: int,
        req_context: Any,
    ) -> int | None:
        defer_lookup = False
        consecutive_hits = 0
        for idx in range(len(keys) - 1, -1, -1):
            result = self.manager.lookup(keys[idx], req_context)
            if result is None:
                defer_lookup = True
                # Treat deferred hits (e.g. secondary-tier promotions) as
                # tentative hits so we only promote the trailing window instead
                # of scanning back to index 0 and saturating the primary tier.
                result = True
            if not result:
                consecutive_hits = 0
            else:
                consecutive_hits += 1
                if consecutive_hits == sliding_window_size:
                    return idx + sliding_window_size if not defer_lookup else None
        return consecutive_hits if not defer_lookup else None

    setattr(_patched_sliding_window_lookup, _PATCHED_ATTR, True)
    setattr(_patched_sliding_window_lookup, _ORIG_ATTR, orig)
    return _patched_sliding_window_lookup


def _make_patched_lookup(orig: Any) -> Any:
    @functools.wraps(orig)
    def _patched_lookup(
        self: Any, req_status: Any, *args: Any, **kwargs: Any
    ) -> int | None:
        result = orig(self, req_status, *args, **kwargs)
        if result == 0 and not isinstance(result, bool):
            _cancel_pending_promotions(getattr(self, "manager", None), req_status)
        return result

    setattr(_patched_lookup, _PATCHED_ATTR, True)
    setattr(_patched_lookup, _ORIG_ATTR, orig)
    return _patched_lookup


def apply_scheduler_compat_patches(
    *,
    scheduler_cls: type[Any] | None = None,
    tiering_cls: type[Any] | None = None,
) -> dict[str, str]:
    """Apply guarded compatibility patches to ``OffloadingConnectorScheduler``.

    Returns a status dict mapping each patch name to ``"applied"`` or
    ``"skipped: <reason>"``. Never raises on import or version mismatches.
    """
    if _is_patch_disabled():
        reason = f"skipped: disabled by {DISABLE_SCHEDULER_PATCH_ENV}"
        logger.info("mflashkv compat: %s.", reason)
        return {
            "sliding_window_lookup": reason,
            "lookup_rollback": reason,
        }

    if scheduler_cls is None:
        try:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
                OffloadingConnectorScheduler,
            )

            scheduler_cls = OffloadingConnectorScheduler
        except ImportError:
            reason = "skipped: OffloadingConnectorScheduler unavailable"
            logger.debug("mflashkv compat: %s.", reason)
            return {
                "sliding_window_lookup": reason,
                "lookup_rollback": reason,
            }

    if tiering_cls is None:
        try:
            from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

            tiering_cls = TieringOffloadingManager
        except ImportError:
            tiering_cls = None

    results: dict[str, str] = {}

    # 1. Patch _sliding_window_lookup if the deferred-hit miss bug is present.
    orig_sw = getattr(scheduler_cls, "_sliding_window_lookup", None)
    if orig_sw is None:
        reason = "skipped: _sliding_window_lookup not found"
        logger.debug("mflashkv compat: %s.", reason)
        results["sliding_window_lookup"] = reason
    else:
        should_patch, detail = _needs_sliding_window_patch(orig_sw)
        if should_patch:
            scheduler_cls._sliding_window_lookup = (  # type: ignore[attr-defined]
                _make_patched_sliding_window_lookup(orig_sw)
            )
            logger.info(
                "mflashkv compat: patched OffloadingConnectorScheduler."
                "_sliding_window_lookup (%s).",
                detail,
            )
            results["sliding_window_lookup"] = "applied"
        else:
            log_fn = (
                logger.warning
                if detail.startswith("unexpected")
                else logger.info
                if detail.startswith("upstream")
                else logger.debug
            )
            log_fn(
                "mflashkv compat: skipped _sliding_window_lookup patch (%s).",
                detail,
            )
            results["sliding_window_lookup"] = f"skipped: {detail}"

    # 2. Patch _lookup to cancel orphaned pending promotions when it returns 0.
    orig_lookup = getattr(scheduler_cls, "_lookup", None)
    if orig_lookup is None:
        reason = "skipped: _lookup not found"
        logger.debug("mflashkv compat: %s.", reason)
        results["lookup_rollback"] = reason
    else:
        should_patch, detail = _needs_lookup_rollback_patch(orig_lookup, tiering_cls)
        if should_patch:
            scheduler_cls._lookup = _make_patched_lookup(  # type: ignore[attr-defined]
                orig_lookup
            )
            logger.info(
                "mflashkv compat: patched OffloadingConnectorScheduler._lookup "
                "for orphaned-promotion rollback (%s).",
                detail,
            )
            results["lookup_rollback"] = "applied"
        else:
            log_fn = (
                logger.warning
                if detail.startswith("unexpected")
                else logger.info
                if detail.startswith("upstream")
                else logger.debug
            )
            log_fn(
                "mflashkv compat: skipped _lookup rollback patch (%s).",
                detail,
            )
            results["lookup_rollback"] = f"skipped: {detail}"

    return results
