// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// C ABI bridge wrapping MFlashKV local NVMe transport for both:
//   - NVIDIA CUDA (https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus)
//   - AMD ROCm/HIP (https://github.com/inscora-oss/MFlashKV-PLE-RDNA)
// Both forked from MiniMax-AI/MFlashKV under the MIT license.
#include "mflashkv_bridge.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

#if defined(MFLASHKV_BACKEND_HIP)
#include <hip/hip_runtime.h>

#include "mflashkv/hip.hpp"
#else
#include <cuda_runtime.h>

#include "mflashkv/cuda.hpp"
#endif

namespace {

using namespace mflashkv;

#if defined(MFLASHKV_BACKEND_HIP)
using namespace mflashkv::hip;
using GpuStream = hipStream_t;
using GpuError = hipError_t;
using GpuMemcpyKind = hipMemcpyKind;
constexpr GpuError kGpuSuccess = hipSuccess;
constexpr GpuMemcpyKind kGpuMemcpyH2D = hipMemcpyHostToDevice;
constexpr GpuMemcpyKind kGpuMemcpyD2H = hipMemcpyDeviceToHost;
constexpr const char* kBackendName = "hip";

inline GpuError gpu_set_device(int dev) { return hipSetDevice(dev); }

template <typename T>
inline GpuError gpu_malloc(T** ptr, size_t bytes) {
  return hipMalloc(reinterpret_cast<void**>(ptr), bytes);
}

inline GpuError gpu_free(void* ptr) { return hipFree(ptr); }

template <typename T>
inline GpuError gpu_host_alloc(T** ptr, size_t bytes) {
  return hipHostMalloc(reinterpret_cast<void**>(ptr), bytes,
                       hipHostMallocDefault);
}

inline GpuError gpu_host_free(void* ptr) { return hipHostFree(ptr); }

inline GpuError gpu_stream_create(GpuStream* stream) {
  return hipStreamCreateWithFlags(stream, hipStreamNonBlocking);
}

inline GpuError gpu_stream_destroy(GpuStream stream) {
  return hipStreamDestroy(stream);
}

inline GpuError gpu_stream_synchronize(GpuStream stream) {
  return hipStreamSynchronize(stream);
}

inline GpuError gpu_memcpy_async(void* dst, const void* src, size_t bytes,
                                 GpuMemcpyKind kind, GpuStream stream) {
  return hipMemcpyAsync(dst, src, bytes, kind, stream);
}
#else
using namespace mflashkv::cuda;
using GpuStream = cudaStream_t;
using GpuError = cudaError_t;
using GpuMemcpyKind = cudaMemcpyKind;
constexpr GpuError kGpuSuccess = cudaSuccess;
constexpr GpuMemcpyKind kGpuMemcpyH2D = cudaMemcpyHostToDevice;
constexpr GpuMemcpyKind kGpuMemcpyD2H = cudaMemcpyDeviceToHost;
constexpr const char* kBackendName = "cuda";

inline GpuError gpu_set_device(int dev) { return cudaSetDevice(dev); }

template <typename T>
inline GpuError gpu_malloc(T** ptr, size_t bytes) {
  return cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
}

inline GpuError gpu_free(void* ptr) { return cudaFree(ptr); }

template <typename T>
inline GpuError gpu_host_alloc(T** ptr, size_t bytes) {
  return cudaHostAlloc(reinterpret_cast<void**>(ptr), bytes,
                       cudaHostAllocDefault);
}

inline GpuError gpu_host_free(void* ptr) { return cudaFreeHost(ptr); }

inline GpuError gpu_stream_create(GpuStream* stream) {
  return cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
}

inline GpuError gpu_stream_destroy(GpuStream stream) {
  return cudaStreamDestroy(stream);
}

inline GpuError gpu_stream_synchronize(GpuStream stream) {
  return cudaStreamSynchronize(stream);
}

inline GpuError gpu_memcpy_async(void* dst, const void* src, size_t bytes,
                                 GpuMemcpyKind kind, GpuStream stream) {
  return cudaMemcpyAsync(dst, src, bytes, kind, stream);
}
#endif

struct BridgeHandle {
  int gpu = 0;
  uint32_t chunk_blocks = 32;
  IoLink link{};
  GpuStream own_stream = nullptr;
  std::mutex mu;

  SlabRequest* d_reqs = nullptr;
  uint32_t req_cap = 0;
  SlabBatch* d_batch = nullptr;
  IoStatus* d_res = nullptr;

  uint8_t* d_stage = nullptr;
  uint8_t* h_stage = nullptr;
  size_t stage_bytes = 0;

  std::chrono::steady_clock::time_point async_t0{};
  bool async_pending = false;
  Operation async_op = Operation::Read;

  MFlashKVStats stats{};

  int ensure_req_cap(uint32_t n) {
    if (n <= req_cap) return 0;
    if (d_reqs) {
      (void)gpu_free(d_reqs);
      d_reqs = nullptr;
      req_cap = 0;
    }
    const uint32_t next_cap = n < 64u ? 64u : n;
    if (gpu_malloc(&d_reqs, next_cap * sizeof(SlabRequest)) != kGpuSuccess)
      return -ENOMEM;
    req_cap = next_cap;
    return 0;
  }

  int ensure_stage(size_t bytes) {
    if (bytes <= stage_bytes) return 0;
    if (d_stage) {
      (void)gpu_free(d_stage);
      d_stage = nullptr;
    }
    if (h_stage) {
      (void)gpu_host_free(h_stage);
      h_stage = nullptr;
    }
    stage_bytes = 0;
    if (gpu_malloc(&d_stage, bytes) != kGpuSuccess) return -ENOMEM;
    if (gpu_host_alloc(&h_stage, bytes) != kGpuSuccess) {
      (void)gpu_free(d_stage);
      d_stage = nullptr;
      return -ENOMEM;
    }
    stage_bytes = bytes;
    return 0;
  }
};

static int run_slabs_impl(BridgeHandle* h, const uint64_t* first_blocks,
                          const uint32_t* block_counts,
                          const uint64_t* gpu_ptrs, uint32_t num_slabs,
                          void* raw_stream, Operation op, bool fua, bool sync) {
  if (!h || !num_slabs || !first_blocks || !block_counts || !gpu_ptrs)
    return -EINVAL;
  if (gpu_set_device(h->gpu) != kGpuSuccess) return -EIO;
  if (int rc = h->ensure_req_cap(num_slabs)) return rc;

  std::vector<SlabRequest> h_reqs(num_slabs);
  uint64_t total_blocks = 0;
  for (uint32_t i = 0; i < num_slabs; ++i) {
    h_reqs[i] = {
        first_blocks[i], block_counts[i], 0u,
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(gpu_ptrs[i]))};
    total_blocks += block_counts[i];
  }

  GpuStream stream =
      raw_stream ? reinterpret_cast<GpuStream>(raw_stream) : h->own_stream;
  SlabBatch h_batch{h->link.device, h->d_reqs, num_slabs, h->chunk_blocks,
                    h->d_res};

  const auto t0 = std::chrono::steady_clock::now();
  if (gpu_memcpy_async(h->d_reqs, h_reqs.data(),
                       num_slabs * sizeof(SlabRequest), kGpuMemcpyH2D,
                       stream) != kGpuSuccess)
    return -EIO;
  if (gpu_memcpy_async(h->d_batch, &h_batch, sizeof(SlabBatch), kGpuMemcpyH2D,
                       stream) != kGpuSuccess)
    return -EIO;

  const int rc = run_slab_batches(h->d_batch, 1u, stream, op, fua);
  if (rc) return rc;

  if (sync) {
    IoStatus h_res{};
    if (gpu_memcpy_async(&h_res, h->d_res, sizeof(IoStatus), kGpuMemcpyD2H,
                         stream) != kGpuSuccess)
      return -EIO;
    if (gpu_stream_synchronize(stream) != kGpuSuccess) return -EIO;
    if (h_res.code != IoCode::Success) {
      std::fprintf(
          stderr, "mflashkv_bridge: slab I/O failed code=%u sct=%u sc=%u\n",
          static_cast<unsigned>(h_res.code), h_res.nvme_sct, h_res.nvme_sc);
      return -EIO;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    if (op == Operation::Read)
      h->stats.total_read_ns += elapsed_ns;
    else
      h->stats.total_write_ns += elapsed_ns;
    h->async_pending = false;
  } else {
    h->async_t0 = t0;
    h->async_op = op;
    h->async_pending = true;
  }

  ++h->stats.batches_submitted;
  if (op == Operation::Read) {
    h->stats.blocks_read += total_blocks;
    h->stats.bytes_read += total_blocks * kBlockBytes;
  } else {
    h->stats.blocks_written += total_blocks;
    h->stats.bytes_written += total_blocks * kBlockBytes;
  }
  return 0;
}

}  // namespace

extern "C" {

void* mflashkv_bridge_open(int gpu, uint32_t target_index, uint32_t qid,
                           const char* device_path, uint32_t chunk_blocks) {
  auto* h = new (std::nothrow) BridgeHandle();
  if (!h) return nullptr;
  h->gpu = gpu;
  h->chunk_blocks = chunk_blocks ? chunk_blocks : 32u;

  if (gpu_set_device(gpu) != kGpuSuccess) {
    delete h;
    return nullptr;
  }

  LocalLinkOptions opt;
  opt.gpu = gpu;
  opt.index = target_index;
  opt.qid = qid;
  opt.target_device =
      (device_path && *device_path) ? device_path : "/dev/mflashkv_target";

  const int rc = open_local_link(opt, &h->link);
  if (rc) {
    std::fprintf(stderr,
                 "mflashkv_bridge_open: open_local_link failed: %d (%s)\n", rc,
                 std::strerror(-rc));
    delete h;
    return nullptr;
  }

  if (gpu_stream_create(&h->own_stream) != kGpuSuccess ||
      gpu_malloc(&h->d_batch, sizeof(SlabBatch)) != kGpuSuccess ||
      gpu_malloc(&h->d_res, sizeof(IoStatus)) != kGpuSuccess ||
      h->ensure_req_cap(64u) != 0) {
    (void)mflashkv_bridge_close(h);
    return nullptr;
  }

  h->stats.block_count = h->link.remote.nvme.block_count;
  h->stats.depth = h->link.remote.nvme.depth;
  h->stats.chunk_blocks = h->chunk_blocks;
  return h;
}

int mflashkv_bridge_close(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return 0;
  (void)gpu_set_device(h->gpu);
  if (h->own_stream) {
    (void)gpu_stream_synchronize(h->own_stream);
    (void)gpu_stream_destroy(h->own_stream);
    h->own_stream = nullptr;
  }
  if (h->d_stage) (void)gpu_free(h->d_stage);
  if (h->h_stage) (void)gpu_host_free(h->h_stage);
  if (h->d_reqs) (void)gpu_free(h->d_reqs);
  if (h->d_batch) (void)gpu_free(h->d_batch);
  if (h->d_res) (void)gpu_free(h->d_res);
  const int rc = close_link(&h->link);
  delete h;
  return rc;
}

int mflashkv_bridge_read_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                   const uint32_t* block_counts,
                                   const uint64_t* gpu_ptrs, uint32_t num_slabs,
                                   void* gpu_stream, int sync) {
  return run_slabs_impl(static_cast<BridgeHandle*>(handle), first_blocks,
                        block_counts, gpu_ptrs, num_slabs, gpu_stream,
                        Operation::Read, false, sync != 0);
}

int mflashkv_bridge_sync_stream(void* handle, void* gpu_stream) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return -EINVAL;
  if (!h->async_pending) return 0;
  if (gpu_set_device(h->gpu) != kGpuSuccess) return -EIO;
  GpuStream stream =
      gpu_stream ? reinterpret_cast<GpuStream>(gpu_stream) : h->own_stream;
  IoStatus h_res{};
  if (gpu_memcpy_async(&h_res, h->d_res, sizeof(IoStatus), kGpuMemcpyD2H,
                       stream) != kGpuSuccess)
    return -EIO;
  if (gpu_stream_synchronize(stream) != kGpuSuccess) return -EIO;
  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t elapsed_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - h->async_t0)
          .count());
  if (h->async_op == Operation::Read)
    h->stats.total_read_ns += elapsed_ns;
  else
    h->stats.total_write_ns += elapsed_ns;
  h->async_pending = false;
  if (h_res.code != IoCode::Success) {
    std::fprintf(
        stderr, "mflashkv_bridge: async slab I/O failed code=%u sct=%u sc=%u\n",
        static_cast<unsigned>(h_res.code), h_res.nvme_sct, h_res.nvme_sc);
    return -EIO;
  }
  return 0;
}

int mflashkv_bridge_write_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                    const uint32_t* block_counts,
                                    const uint64_t* gpu_ptrs,
                                    uint32_t num_slabs, void* gpu_stream,
                                    int fua, int sync) {
  return run_slabs_impl(static_cast<BridgeHandle*>(handle), first_blocks,
                        block_counts, gpu_ptrs, num_slabs, gpu_stream,
                        Operation::Write, fua != 0, sync != 0);
}

int mflashkv_bridge_read_host(void* handle, uint64_t first_block,
                              uint32_t block_count, void* host_dst) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !block_count || !host_dst) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  if (gpu_set_device(h->gpu) != kGpuSuccess) return -EIO;
  constexpr uint32_t kMaxStageBlocks = 1024u;  // 4 MiB VRAM cap per queue
  const uint32_t stage_blocks =
      block_count < kMaxStageBlocks ? block_count : kMaxStageBlocks;
  if (int rc = h->ensure_stage(static_cast<size_t>(stage_blocks) * kBlockBytes))
    return rc;
  const uint64_t gpu_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->d_stage));
  uint8_t* dst = static_cast<uint8_t*>(host_dst);
  uint32_t done = 0;
  while (done < block_count) {
    const uint32_t n = (block_count - done) < kMaxStageBlocks
                           ? (block_count - done)
                           : kMaxStageBlocks;
    const uint64_t lba = first_block + done;
    const int rc = run_slabs_impl(h, &lba, &n, &gpu_ptr, 1u, h->own_stream,
                                  Operation::Read, false, true);
    if (rc) return rc;
    const size_t bytes = static_cast<size_t>(n) * kBlockBytes;
    if (gpu_memcpy_async(h->h_stage, h->d_stage, bytes, kGpuMemcpyD2H,
                         h->own_stream) != kGpuSuccess ||
        gpu_stream_synchronize(h->own_stream) != kGpuSuccess)
      return -EIO;
    std::memcpy(dst + static_cast<size_t>(done) * kBlockBytes, h->h_stage,
                bytes);
    done += n;
  }
  return 0;
}

int mflashkv_bridge_write_host(void* handle, uint64_t first_block,
                               uint32_t block_count, const void* host_src,
                               int fua) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !block_count || !host_src) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  if (gpu_set_device(h->gpu) != kGpuSuccess) return -EIO;
  constexpr uint32_t kMaxStageBlocks = 1024u;  // 4 MiB VRAM cap per queue
  const uint32_t stage_blocks =
      block_count < kMaxStageBlocks ? block_count : kMaxStageBlocks;
  if (int rc = h->ensure_stage(static_cast<size_t>(stage_blocks) * kBlockBytes))
    return rc;
  const uint64_t gpu_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->d_stage));
  const uint8_t* src = static_cast<const uint8_t*>(host_src);
  uint32_t done = 0;
  while (done < block_count) {
    const uint32_t n = (block_count - done) < kMaxStageBlocks
                           ? (block_count - done)
                           : kMaxStageBlocks;
    const size_t bytes = static_cast<size_t>(n) * kBlockBytes;
    std::memcpy(h->h_stage, src + static_cast<size_t>(done) * kBlockBytes,
                bytes);
    if (gpu_memcpy_async(h->d_stage, h->h_stage, bytes, kGpuMemcpyH2D,
                         h->own_stream) != kGpuSuccess)
      return -EIO;
    const uint64_t lba = first_block + done;
    const int rc = run_slabs_impl(h, &lba, &n, &gpu_ptr, 1u, h->own_stream,
                                  Operation::Write, fua != 0, true);
    if (rc) return rc;
    done += n;
  }
  return 0;
}

int mflashkv_bridge_get_stats(void* handle, MFlashKVStats* out) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !out) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  *out = h->stats;
  return 0;
}

void mflashkv_bridge_reset_stats(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return;
  std::lock_guard<std::mutex> lock(h->mu);
  const uint64_t blocks = h->stats.block_count;
  const uint32_t depth = h->stats.depth;
  const uint32_t chunk = h->stats.chunk_blocks;
  std::memset(&h->stats, 0, sizeof(h->stats));
  h->stats.block_count = blocks;
  h->stats.depth = depth;
  h->stats.chunk_blocks = chunk;
}

const char* mflashkv_bridge_backend(void) { return kBackendName; }

}  // extern "C"
