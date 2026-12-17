# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors
#
# Build libmflashkv_bridge.so against either:
#   - CUDA: https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus (SM70-SM90+)
#   - HIP:  https://github.com/inscora-oss/MFlashKV-PLE-RDNA (AMD RDNA2/3/3.5/4)
#
# Examples:
#   # NVIDIA CUDA (Volta / Ampere / Ada / Hopper):
#   make -C csrc/mflashkv BACKEND=cuda MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70-plus ARCH=sm_70 DEPTH=256
#
#   # AMD ROCm / HIP (RDNA2 / RDNA3 / RDNA3.5 / RDNA4):
#   make -C csrc/mflashkv BACKEND=hip MFLASHKV_ROOT=/path/to/MFlashKV-PLE-RDNA ARCH=gfx1201 DEPTH=256
#   make -C csrc/mflashkv BACKEND=hip MFLASHKV_ROOT=/path/to/MFlashKV-PLE-RDNA \
#       ARCH="gfx12-generic gfx11-generic gfx10-3-generic" DEPTH=256

BACKEND ?= auto
DEPTH   ?= 256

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

empty :=
space := $(empty) $(empty)

TARGET := libmflashkv_bridge.so
OBJ    := mflashkv_bridge_$(RESOLVED_BACKEND).o

ifeq ($(RESOLVED_BACKEND),cuda)
  MFLASHKV_ROOT ?= ../../../MFlashKV-PLE-sm70-plus
  CUDA_HOME     ?= /usr/local/cuda
  ARCH          ?= sm_70
  ARCH_DIR      := $(subst $(space),+,$(strip $(ARCH)))
  MFLASHKV_LIB  ?= $(MFLASHKV_ROOT)/build/cuda-local/$(ARCH_DIR)/d$(DEPTH)/libmflashkv_cuda.a
  CXX           ?= g++

  CPPFLAGS := -DMFLASHKV_IO_DEPTH=$(DEPTH) \
              -DMFLASHKV_CUDA_LOCAL_ONLY \
              -I"$(MFLASHKV_ROOT)/include" \
              -I"$(CUDA_HOME)/include"
  CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fPIC
  LDFLAGS  := -L"$(CUDA_HOME)/lib64" -L"$(CUDA_HOME)/lib64/stubs" \
              -Wl,-rpath,"$(CUDA_HOME)/lib64" \
              -lcudart -lcuda

  COMPILE_CMD = $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
  LINK_CMD    = $(CXX) -shared $(OBJ) "$(MFLASHKV_LIB)" $(LDFLAGS) -o $@
else ifeq ($(RESOLVED_BACKEND),hip)
  MFLASHKV_ROOT ?= ../../../MFlashKV-PLE-RDNA
  ROCM_PATH     ?= /opt/rocm
  HIPCC         ?= $(if $(shell test -x "$(ROCM_PATH)/bin/hipcc" && echo 1),$(ROCM_PATH)/bin/hipcc,hipcc)
  ARCH          ?= native
  ARCH_DIR      := $(subst $(space),+,$(strip $(ARCH)))
  MFLASHKV_LIB  ?= $(MFLASHKV_ROOT)/build/hip-local/$(ARCH_DIR)/d$(DEPTH)/libmflashkv_hip.a
  ARCH_FLAGS    := $(addprefix --offload-arch=,$(ARCH))
  ROCM_LIB_DIR  := $(if $(shell test -d "$(ROCM_PATH)/lib" && echo 1),$(ROCM_PATH)/lib,)

  CPPFLAGS := -DMFLASHKV_BACKEND_HIP \
              -DMFLASHKV_IO_DEPTH=$(DEPTH) \
              -DMFLASHKV_HIP_LOCAL_ONLY \
              -I"$(MFLASHKV_ROOT)/include"
  HIPFLAGS := -x hip -std=c++17 -O3 -Wall -Wextra -fPIC $(ARCH_FLAGS)
  LDFLAGS  := -lamdhip64 -lpthread
  ifneq ($(ROCM_LIB_DIR),)
    LDFLAGS := -L"$(ROCM_LIB_DIR)" -Wl,-rpath,"$(ROCM_LIB_DIR)" $(LDFLAGS)
  endif

  COMPILE_CMD = "$(HIPCC)" $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
  LINK_CMD    = "$(HIPCC)" -shared $(ARCH_FLAGS) $(OBJ) "$(MFLASHKV_LIB)" $(LDFLAGS) -o $@
else
  $(error Unsupported BACKEND '$(RESOLVED_BACKEND)'. Expected 'cuda', 'hip', or 'auto')
endif

.PHONY: all clean

all: $(TARGET)

$(OBJ): mflashkv_bridge.cc mflashkv_bridge.h
	$(COMPILE_CMD)

$(TARGET): $(OBJ)
	@test -f "$(MFLASHKV_LIB)" || { \
		echo "Error: MFLASHKV_LIB not found: $(MFLASHKV_LIB)" >&2; \
		echo "Build $(RESOLVED_BACKEND)-local in $(MFLASHKV_ROOT) first (ARCH='$(ARCH)' DEPTH=$(DEPTH))." >&2; \
		exit 1; \
	}
	$(LINK_CMD)

clean:
	rm -f $(TARGET) mflashkv_bridge_*.o mflashkv_bridge.o
