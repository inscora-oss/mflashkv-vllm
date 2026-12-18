# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors
"""Tests for guarded OffloadingConnectorScheduler compatibility patches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest

from mflashkv_vllm import compat
from mflashkv_vllm.compat import (
    DISABLE_SCHEDULER_PATCH_ENV,
    apply_scheduler_compat_patches,
)


@dataclass
class _ReqCtx:
    req_id: str


@dataclass
class _ReqStatus:
    req_context: _ReqCtx


@dataclass
class _PendingPromotion:
    keys: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    req_context: Any = None


class _FakePrimaryTier:
    def __init__(self) -> None:
        self.completed_writes: list[tuple[list[int], Any, bool]] = []

    def complete_write(
        self, keys: list[int], req_context: Any, success: bool = True
    ) -> None:
        self.completed_writes.append((list(keys), req_context, success))


class _FakeTieringManager:
    def __init__(self) -> None:
        self.primary_tier = _FakePrimaryTier()
        self._pending_load_submissions: dict[Any, dict[str, _PendingPromotion]] = {}

    def _flush_pending_promotions(self) -> None:
        pass


class _FakeGroupedManager:
    def __init__(self, managers: dict[int, _FakeTieringManager]) -> None:
        self.managers = managers


def _make_buggy_scheduler_cls() -> type[Any]:
    """Fresh class mirroring vLLM/ReVolta's buggy _sliding_window_lookup + _lookup."""

    class _BuggyScheduler:
        def __init__(self, manager: Any, lookup_ret: int | None = 0) -> None:
            self.manager = manager
            self._lookup_ret = lookup_ret

        def _sliding_window_lookup(
            self,
            keys: Sequence[int],
            sliding_window_size: int,
            req_context: Any,
        ) -> int | None:
            defer_lookup = False
            consecutive_hits = 0
            for idx in range(len(keys) - 1, -1, -1):
                result = self.manager.lookup(keys[idx], req_context)
                if result is None:
                    defer_lookup = True
                    result = False
                if not result:
                    consecutive_hits = 0
                else:
                    consecutive_hits += 1
                    if consecutive_hits == sliding_window_size:
                        return idx + sliding_window_size if not defer_lookup else None
            return consecutive_hits if not defer_lookup else None

        def _lookup(
            self, req_status: Any, shrink: Any = None, hit_cap: Any = None
        ) -> int | None:
            if self._lookup_ret == 0:
                return 0
            return self._lookup_ret

    return _BuggyScheduler


def test_sliding_window_patch_stops_after_trailing_window() -> None:
    cls = _make_buggy_scheduler_cls()
    status = apply_scheduler_compat_patches(
        scheduler_cls=cls, tiering_cls=_FakeTieringManager
    )
    assert status == {
        "sliding_window_lookup": "applied",
        "lookup_rollback": "applied",
    }

    # Mamba/GDN (sliding_window_size=1): 74 keys all cold on SSD (lookup -> None).
    # Patched lookup must only probe/promote the single trailing key (index 73).
    probed: list[int] = []

    class _ColdManager:
        def lookup(self, key: int, req_context: Any) -> bool | None:
            probed.append(key)
            return None

    sched = cls(_ColdManager())
    keys = list(range(74))
    assert sched._sliding_window_lookup(keys, 1, _ReqCtx("r1")) is None
    assert probed == [73]

    # SWA / DFlash (sliding_window_size=4): 149 keys all cold on SSD.
    # Must only promote the trailing 4 blocks (148, 147, 146, 145).
    probed.clear()
    keys_swa = list(range(149))
    assert sched._sliding_window_lookup(keys_swa, 4, _ReqCtx("r2")) is None
    assert probed == [148, 147, 146, 145]


def test_sliding_window_patch_handles_ready_hits_and_gaps() -> None:
    cls = _make_buggy_scheduler_cls()
    apply_scheduler_compat_patches(scheduler_cls=cls, tiering_cls=_FakeTieringManager)

    # Gap at index 2 (False), cold hits at 3, 1, 0, window=2 -> stops at index 0.
    state: dict[int, bool | None] = {0: None, 1: None, 2: False, 3: None, 4: False}
    probed: list[int] = []

    class _GapManager:
        def lookup(self, key: int, req_context: Any) -> bool | None:
            probed.append(key)
            return state[key]

    sched = cls(_GapManager())
    assert sched._sliding_window_lookup([0, 1, 2, 3, 4], 2, _ReqCtx("r1")) is None
    assert probed == [4, 3, 2, 1, 0]

    # Once promoted to ready (True), returns end index = 0 + 2 = 2.
    state[0] = True
    state[1] = True
    state[3] = True
    probed.clear()
    assert sched._sliding_window_lookup([0, 1, 2, 3, 4], 2, _ReqCtx("r1")) == 2

    # Short prefix (len < sliding_window_size): still returns None when deferred,
    # and hit count when ready.
    state_short: dict[int, bool | None] = {0: None, 1: None}

    class _ShortManager:
        def lookup(self, key: int, req_context: Any) -> bool | None:
            return state_short[key]

    sched_short = cls(_ShortManager())
    assert sched_short._sliding_window_lookup([0, 1], 4, _ReqCtx("r2")) is None
    state_short[0] = True
    state_short[1] = True
    assert sched_short._sliding_window_lookup([0, 1], 4, _ReqCtx("r2")) == 2


def test_lookup_rollback_cancels_orphaned_promotions_only_for_aborted_request() -> None:
    cls = _make_buggy_scheduler_cls()
    apply_scheduler_compat_patches(scheduler_cls=cls, tiering_cls=_FakeTieringManager)

    mgr = _FakeTieringManager()
    tier = object()
    ctx1 = _ReqCtx("req-1")
    ctx2 = _ReqCtx("req-2")
    mgr._pending_load_submissions[tier] = {
        "req-1": _PendingPromotion(
            keys=[10, 11, 12], block_ids=[0, 1, 2], req_context=ctx1
        ),
        "req-2": _PendingPromotion(keys=[20], block_ids=[3], req_context=ctx2),
    }

    # When _lookup returns None (deferred), nothing is cancelled.
    sched_defer = cls(mgr, lookup_ret=None)
    assert sched_defer._lookup(_ReqStatus(ctx1)) is None
    assert "req-1" in mgr._pending_load_submissions[tier]
    assert mgr.primary_tier.completed_writes == []

    # When _lookup returns > 0 (hit), nothing is cancelled.
    sched_hit = cls(mgr, lookup_ret=1664)
    assert sched_hit._lookup(_ReqStatus(ctx1)) == 1664
    assert "req-1" in mgr._pending_load_submissions[tier]
    assert mgr.primary_tier.completed_writes == []

    # When _lookup returns 0, req-1's pending promotions are rolled back;
    # req-2 is untouched.
    sched_miss = cls(mgr, lookup_ret=0)
    assert sched_miss._lookup(_ReqStatus(ctx1), shrink=None, hit_cap=None) == 0
    assert "req-1" not in mgr._pending_load_submissions[tier]
    assert "req-2" in mgr._pending_load_submissions[tier]
    assert mgr.primary_tier.completed_writes == [([10, 11, 12], ctx1, False)]


def test_lookup_rollback_handles_grouped_tiering_manager() -> None:
    cls = _make_buggy_scheduler_cls()
    apply_scheduler_compat_patches(scheduler_cls=cls, tiering_cls=_FakeTieringManager)

    m0 = _FakeTieringManager()
    m1 = _FakeTieringManager()
    ctx = _ReqCtx("req-grouped")
    m0._pending_load_submissions["t0"] = {
        "req-grouped": _PendingPromotion(keys=[1, 2], block_ids=[0, 1], req_context=ctx)
    }
    m1._pending_load_submissions["t1"] = {
        "req-grouped": _PendingPromotion(keys=[3], block_ids=[0], req_context=ctx)
    }
    grouped = _FakeGroupedManager({0: m0, 1: m1})

    sched = cls(grouped, lookup_ret=0)
    assert sched._lookup(_ReqStatus(ctx)) == 0
    assert m0._pending_load_submissions["t0"] == {}
    assert m1._pending_load_submissions["t1"] == {}
    assert m0.primary_tier.completed_writes == [([1, 2], ctx, False)]
    assert m1.primary_tier.completed_writes == [([3], ctx, False)]


def test_skip_checks_env_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DISABLE_SCHEDULER_PATCH_ENV, "1")
    cls = _make_buggy_scheduler_cls()
    orig_sw = cls._sliding_window_lookup
    orig_lookup = cls._lookup

    status = apply_scheduler_compat_patches(
        scheduler_cls=cls, tiering_cls=_FakeTieringManager
    )
    assert status["sliding_window_lookup"].startswith("skipped: disabled")
    assert status["lookup_rollback"].startswith("skipped: disabled")
    assert cls._sliding_window_lookup is orig_sw
    assert cls._lookup is orig_lookup


def test_skip_checks_idempotent() -> None:
    cls = _make_buggy_scheduler_cls()
    first = apply_scheduler_compat_patches(
        scheduler_cls=cls, tiering_cls=_FakeTieringManager
    )
    assert first == {
        "sliding_window_lookup": "applied",
        "lookup_rollback": "applied",
    }
    patched_sw = cls._sliding_window_lookup
    patched_lookup = cls._lookup

    second = apply_scheduler_compat_patches(
        scheduler_cls=cls, tiering_cls=_FakeTieringManager
    )
    assert second == {
        "sliding_window_lookup": "skipped: already patched",
        "lookup_rollback": "skipped: already patched",
    }
    assert cls._sliding_window_lookup is patched_sw
    assert cls._lookup is patched_lookup


def test_skip_checks_upstream_already_fixed() -> None:
    class _FixedScheduler:
        def _sliding_window_lookup(
            self,
            keys: Sequence[int],
            sliding_window_size: int,
            req_context: Any,
        ) -> int | None:
            defer_lookup = False
            consecutive_hits = 0
            for idx in range(len(keys) - 1, -1, -1):
                result = self.manager.lookup(keys[idx], req_context)
                if result is None:
                    defer_lookup = True
                    result = True
                if not result:
                    consecutive_hits = 0
                else:
                    consecutive_hits += 1
                    if consecutive_hits == sliding_window_size:
                        return idx + sliding_window_size if not defer_lookup else None
            return consecutive_hits if not defer_lookup else None

        def _lookup(self, req_status: Any) -> int | None:
            self.manager.cancel_pending_promotions(req_status.req_context)
            return 0

    orig_sw = _FixedScheduler._sliding_window_lookup
    orig_lookup = _FixedScheduler._lookup

    status = apply_scheduler_compat_patches(
        scheduler_cls=_FixedScheduler, tiering_cls=_FakeTieringManager
    )
    assert status["sliding_window_lookup"].startswith("skipped: upstream")
    assert status["lookup_rollback"].startswith("skipped: upstream")
    assert _FixedScheduler._sliding_window_lookup is orig_sw
    assert _FixedScheduler._lookup is orig_lookup


def test_skip_checks_unexpected_signature_and_no_queue() -> None:
    class _RefactoredScheduler:
        def _sliding_window_lookup(
            self,
            keys: Sequence[int],
            window: int,
            ctx: Any,
            extra_flag: bool,
        ) -> int | None:
            return 0

        def _lookup(self, request_id: str) -> int | None:
            return 0

    class _NoQueueTiering:
        pass

    orig_sw = _RefactoredScheduler._sliding_window_lookup
    orig_lookup = _RefactoredScheduler._lookup

    status = apply_scheduler_compat_patches(
        scheduler_cls=_RefactoredScheduler, tiering_cls=_FakeTieringManager
    )
    assert status["sliding_window_lookup"].startswith("skipped: unexpected signature")
    assert status["lookup_rollback"].startswith("skipped: unexpected signature")
    assert _RefactoredScheduler._sliding_window_lookup is orig_sw
    assert _RefactoredScheduler._lookup is orig_lookup

    cls = _make_buggy_scheduler_cls()
    status_no_q = apply_scheduler_compat_patches(
        scheduler_cls=cls, tiering_cls=_NoQueueTiering
    )
    assert status_no_q["sliding_window_lookup"] == "applied"
    assert status_no_q["lookup_rollback"].startswith(
        "skipped: TieringOffloadingManager has no deferred promotion queue"
    )


def test_real_vllm_scheduler_patch_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compat patch cleanly inspects/patches the installed vLLM/ReVolta class."""
    scheduler_mod = pytest.importorskip(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"
    )
    sched_cls = scheduler_mod.OffloadingConnectorScheduler

    # Undo any patch applied by earlier test fixtures so we test from pristine state.
    orig_sw = getattr(sched_cls._sliding_window_lookup, compat._ORIG_ATTR, None)
    if orig_sw is not None:
        monkeypatch.setattr(sched_cls, "_sliding_window_lookup", orig_sw)
    orig_lookup = getattr(sched_cls._lookup, compat._ORIG_ATTR, None)
    if orig_lookup is not None:
        monkeypatch.setattr(sched_cls, "_lookup", orig_lookup)

    # Restore original methods automatically after this test.
    monkeypatch.setattr(
        sched_cls, "_sliding_window_lookup", sched_cls._sliding_window_lookup
    )
    monkeypatch.setattr(sched_cls, "_lookup", sched_cls._lookup)

    status = apply_scheduler_compat_patches()
    assert status["sliding_window_lookup"] in (
        "applied",
        "skipped: upstream already handles deferred hits",
    )
    assert status["lookup_rollback"] == "applied" or status[
        "lookup_rollback"
    ].startswith("skipped: upstream")
