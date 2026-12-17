# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors
"""Tests for vLLM / ReVolta plugin discovery and registration."""

from __future__ import annotations

import builtins
from importlib.metadata import entry_points

import pytest
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

import mflashkv_vllm
from mflashkv_vllm.manager import MFlashKVTierManager


def test_register_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    registry_copy = dict(SecondaryTierFactory._registry)
    registry_copy.pop("mflashkv", None)
    monkeypatch.setattr(SecondaryTierFactory, "_registry", registry_copy)

    mflashkv_vllm.register()
    assert "mflashkv" in SecondaryTierFactory._registry
    assert SecondaryTierFactory._registry["mflashkv"]() is MFlashKVTierManager

    # Calling register() again (e.g. across reloads or tests) must not raise.
    mflashkv_vllm.register()
    assert SecondaryTierFactory._registry["mflashkv"]() is MFlashKVTierManager


def test_register_handles_missing_tiering_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "vllm.v1.kv_offload.tiering.factory":
            raise ImportError("simulated vLLM build without tiering factory")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    mflashkv_vllm.register()


def test_general_plugin_entry_point_when_installed() -> None:
    eps = [
        ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "mflashkv"
    ]
    if not eps:
        pytest.skip("mflashkv-vllm package metadata not installed in this environment")
    assert len(eps) == 1
    assert eps[0].value == "mflashkv_vllm:register"
    assert eps[0].load() is mflashkv_vllm.register
