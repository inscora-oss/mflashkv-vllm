# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors

MFLASHKV_ROOT ?= ../MFlashKV-PLE-sm70
CUDA_HOME     ?= /usr/local/cuda
ARCH          ?= sm_70
DEPTH         ?= 256
PREFIX        ?= /usr/local
PYTHON        ?= python3

.PHONY: bridge bundle-bridge install-bridge test lint clean

bridge:
	$(MAKE) -C csrc/mflashkv \
		MFLASHKV_ROOT="$(abspath $(MFLASHKV_ROOT))" \
		CUDA_HOME="$(CUDA_HOME)" \
		ARCH="$(ARCH)" \
		DEPTH="$(DEPTH)"

# Copy the compiled bridge into the Python package directory so `pip install .`
# bundles libmflashkv_bridge.so alongside mflashkv_vllm.
bundle-bridge: bridge
	cp csrc/mflashkv/libmflashkv_bridge.so mflashkv_vllm/libmflashkv_bridge.so

install-bridge: bridge
	install -m 0755 csrc/mflashkv/libmflashkv_bridge.so "$(PREFIX)/lib/libmflashkv_bridge.so"
	ldconfig

test:
	CUDA_VISIBLE_DEVICES= VLLM_TARGET_DEVICE=cpu TRITON_INTERPRET=1 HF_HUB_OFFLINE=1 \
		$(PYTHON) -m pytest -q

lint:
	ruff check mflashkv_vllm tests
	ruff format --check mflashkv_vllm tests

clean:
	$(MAKE) -C csrc/mflashkv clean
	rm -f mflashkv_vllm/libmflashkv_bridge.so
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
