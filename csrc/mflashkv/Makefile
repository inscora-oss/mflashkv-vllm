# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Inscora and contributors
#
# Build libmflashkv_bridge.so against a built MFlashKV-PLE-sm70 checkout
# (https://github.com/inscora-oss/MFlashKV-PLE-sm70, MIT-licensed fork of
# MiniMax-AI/MFlashKV).
#
# Example:
#   make -C csrc/mflashkv MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70 ARCH=sm_70 DEPTH=256
#   sudo install -m 0755 csrc/mflashkv/libmflashkv_bridge.so /usr/local/lib/ && sudo ldconfig

MFLASHKV_ROOT ?= ../../../MFlashKV-PLE-sm70
CUDA_HOME     ?= /usr/local/cuda
ARCH          ?= sm_70
DEPTH         ?= 256
MFLASHKV_LIB  ?= $(MFLASHKV_ROOT)/build/cuda-local/$(ARCH)/d$(DEPTH)/libmflashkv_cuda.a
CXX           ?= g++

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fPIC \
            -DMFLASHKV_IO_DEPTH=$(DEPTH) \
            -DMFLASHKV_CUDA_LOCAL_ONLY \
            -I$(MFLASHKV_ROOT)/include \
            -I$(CUDA_HOME)/include

LDFLAGS  := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs \
            -Wl,-rpath,$(CUDA_HOME)/lib64 \
            -lcudart -lcuda

TARGET := libmflashkv_bridge.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): mflashkv_bridge.cc mflashkv_bridge.h $(MFLASHKV_LIB)
	$(CXX) $(CXXFLAGS) -shared mflashkv_bridge.cc $(MFLASHKV_LIB) $(LDFLAGS) -o $@

clean:
	rm -f $(TARGET)
