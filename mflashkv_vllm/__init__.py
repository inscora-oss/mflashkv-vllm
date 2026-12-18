# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors
"""vLLM / ReVolta general plugin registering the MFlashKV raw-NVMe KV tier."""

from __future__ import annotations

import logging

__version__ = "0.1.0"

logger = logging.getLogger(__name__)


def register() -> None:
    """Register the ``mflashkv`` secondary tier with ``SecondaryTierFactory``.

    Loaded automatically by vLLM / ReVolta via the ``vllm.general_plugins``
    entry point in every engine process before the scheduler constructs
    secondary KV-offload tiers. Safe to invoke multiple times.
    """
    try:
        from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    except ImportError:
        logger.debug(
            "vllm.v1.kv_offload.tiering.factory is not available in this "
            "environment; skipping mflashkv secondary-tier registration."
        )
        return

    if "mflashkv" in SecondaryTierFactory._registry:
        logger.debug("mflashkv secondary tier is already registered.")
    else:
        SecondaryTierFactory.register_tier(
            "mflashkv",
            "mflashkv_vllm.manager",
            "MFlashKVTierManager",
        )
        logger.info("Registered mflashkv raw-NVMe secondary KV-offload tier plugin.")

    from mflashkv_vllm.compat import apply_scheduler_compat_patches

    apply_scheduler_compat_patches()


__all__ = ["__version__", "register"]
