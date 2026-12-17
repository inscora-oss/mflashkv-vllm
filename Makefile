# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors

BACKEND   ?= auto
DEPTH     ?= 256
CUDA_HOME ?= /usr/local/cuda
ROCM_PATH ?= /opt/rocm
PREFIX    ?= /usr/local
PYTHON    ?= python3

ifeq ($(BACKEND),auto)
  ifneq ($(filter gfx% native,$(firstword $(ARCH))),)
    RESOLVED_BACKEND := hip
  else ifneq ($(filter sm_%,$(firstword $(ARCH))),)
    RESOLVED_BACKEND := cuda
  else ifeq ($(shell test -f "$(MFLASHKV_ROOT)/include/mflashkv/hip.hpp" && ! test -d "$(MFLASHKV_ROOT)/build/cuda-local" && echo 1),1)
    RESOLVED_BACKEND := hip
  else
    RESOLVED_BACKEND := cuda
  endif
else
  RESOLVED_BACKEND := $(BACKEND)
endif

ifeq ($(RESOLVED_BACKEND),hip)
  MFLASHKV_ROOT ?= ../MFlashKV-PLE-RDNA
  ARCH          ?= native
else ifeq ($(RESOLVED_BACKEND),cuda)
  MFLASHKV_ROOT ?= ../MFlashKV-PLE-sm70-plus
  ARCH          ?= sm_70
else
  $(error Unsupported BACKEND '$(RESOLVED_BACKEND)'. Expected 'cuda', 'hip', or 'auto')
endif

.PHONY: bridge bundle-bridge install-bridge test lint clean

bridge:
	$(MAKE) -C csrc/mflashkv \
		BACKEND="$(RESOLVED_BACKEND)" \
		MFLASHKV_ROOT="$(abspath $(MFLASHKV_ROOT))" \
		CUDA_HOME="$(CUDA_HOME)" \
		ROCM_PATH="$(ROCM_PATH)" \
		ARCH="$(ARCH)" \
		DEPTH="$(DEPTH)" \
		$(if $(HIPCC),HIPCC="$(HIPCC)") \
		$(if $(MFLASHKV_LIB),MFLASHKV_LIB="$(abspath $(MFLASHKV_LIB))")

# Copy the compiled bridge into the Python package directory so `pip install .`
# bundles libmflashkv_bridge.so alongside mflashkv_vllm.
bundle-bridge: bridge
	cp csrc/mflashkv/libmflashkv_bridge.so mflashkv_vllm/libmflashkv_bridge.so

install-bridge: bridge
	install -m 0755 csrc/mflashkv/libmflashkv_bridge.so "$(PREFIX)/lib/libmflashkv_bridge.so"
	ldconfig

test:
	CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
		VLLM_TARGET_DEVICE=cpu TRITON_INTERPRET=1 HF_HUB_OFFLINE=1 \
		$(PYTHON) -m pytest -q

lint:
	ruff check mflashkv_vllm tests
	ruff format --check mflashkv_vllm tests

clean:
	$(MAKE) -C csrc/mflashkv clean
	rm -f mflashkv_vllm/libmflashkv_bridge.so
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
