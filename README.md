# mflashkv-vllm

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-007EC6.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)
[![CUDA: SM70–SM90+](https://img.shields.io/badge/CUDA-SM70--SM90%2B-4C7100.svg)](#1-build-the-c-abi-bridge-libmflashkv_bridgeso)
[![ROCm/HIP: RDNA2–4](https://img.shields.io/badge/ROCm%2FHIP-RDNA2--4-ED1C24.svg)](#1-build-the-c-abi-bridge-libmflashkv_bridgeso)

**`mflashkv-vllm`** is an out-of-tree `vllm.general_plugins` plugin that adds a **GPU-initiated raw-NVMe cold KV-cache secondary tier** (`type: "mflashkv"`) to [ReVolta](https://github.com/Leonccaa/ReVolta) and [vLLM](https://github.com/vllm-project/vllm) builds (including ROCm forks such as Radiance) that provide `TieringOffloadingSpec` / `SecondaryTierFactory` — without requiring a fork of the engine.

It wraps **MiniMax-AI's [MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** (MIT) via a single backend-agnostic C ABI bridge (`libmflashkv_bridge.so`) supporting both:
- **NVIDIA CUDA (`SM70–SM90+`):** [inscora-oss/MFlashKV-PLE-sm70-plus](https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus) (MIT)
- **AMD ROCm / HIP (`RDNA 2 / 3 / 3.5 / 4`):** [inscora-oss/MFlashKV-PLE-RDNA](https://github.com/inscora-oss/MFlashKV-PLE-RDNA) (MIT)

---

> [!CAUTION]
> **Raw-NVMe data destruction warning:** The `mflashkv` tier writes raw 4 KiB blocks directly to the target NVMe namespace starting at `base_lba` (**`0` by default**). This **immediately destroys whatever is stored there, including any GPT/MBR partition table and filesystems**. Always dedicate a spare NVMe drive with no valuable data, or configure a verified non-overlapping `base_lba` offset (for example, `base_lba: 16777216` when sharing a drive with a 64 GiB Partition A).

---

## How It Works

1. **Zero-patch plugin discovery:** Installing `mflashkv-vllm` registers a `vllm.general_plugins` entry point (`mflashkv = "mflashkv_vllm:register"`). vLLM / ReVolta calls `load_general_plugins()` in the engine core process before the scheduler builds secondary tiers, registering `"mflashkv"` with `SecondaryTierFactory`.
2. **Process-wide device pool & disjoint LBA arenas (`_MFlashKVDevicePool`):** Opens one or more raw-NVMe queue handles (`base_qid..base_qid+num_queues-1`) on `/dev/mflashkv_target` and partitions `max_size_bytes` across every KV group (attention and recurrent/Mamba/GDN state) into non-overlapping, 4 KiB-aligned contiguous LBA arenas.
3. **Stream-ordered pinned host staging (`csrc/mflashkv/mflashkv_bridge.cc`):** Transfers KV pages between the CPU offload pool and raw NVMe LBAs using per-queue 4 MiB pinned host staging buffers (`cudaHostAlloc` / `hipHostMalloc`) and strictly stream-ordered async transfers (`cudaMemcpyAsync` / `hipMemcpyAsync`) on a dedicated non-blocking GPU stream (`own_stream`), driving `mflashkv::cuda::run_slab_batches()` or `mflashkv::hip::run_slab_batches()` without racing concurrent inference kernels.
4. **Load-priority scheduling, integrity & metrics:** Uses `DualQueueThreadPool` (prioritizing prefix restores over background evictions), exact LRU eviction with pinned-slot and retired-slot safety, optional CRC32C verification (`verify_crc: true`), non-blocking store backpressure, periodic `SSD tier stats (mflashkv)` logs, and `_bytes` / `max_size_bytes` reporting for `ssd_snapshot()` metrics.

---

## Compatibility & Limitations

- **Engine compatibility:** Works with [ReVolta](https://github.com/Leonccaa/ReVolta) and vLLM / ROCm vLLM builds that provide `vllm.v1.kv_offload.tiering.factory.SecondaryTierFactory` (`TieringOffloadingSpec`).
- **Regular CPU offload pool only (not unified host KV):** With ReVolta's unified host KV layout (`main_kv_placement: "host"`), only the `fs` and `revolta_fs` SSD tiers are accepted and any other secondary tier is rejected at startup. Use `mflashkv` with the regular VRAM main KV cache + CPU offload pool (`cpu_bytes_to_use > 0`), as shown in the configuration example below.
- **`VLLM_PLUGINS` environment variable:** When `VLLM_PLUGINS` is unset, vLLM/ReVolta automatically loads all installed `vllm.general_plugins` entry points (including `mflashkv`). If you set `VLLM_PLUGINS`, you **must** include `mflashkv` in the comma-separated list (e.g. `VLLM_PLUGINS=mflashkv`).
- **Internal interface stability:** `vllm.v1.kv_offload.tiering` is an internal vLLM/ReVolta interface rather than a versioned stable plugin API, so upstream refactors may require updating `mflashkv-vllm`.
- **Volatile index across restarts:** The block-hash-to-LBA index lives in host RAM (matching the CPU offload tier's lifecycle) and resets on server restart.
- **GPU architectures:**
  - **NVIDIA CUDA (`BACKEND=cuda`):** Built against [MFlashKV-PLE-sm70-plus](https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus) (`sm_70` Volta V100 through `sm_90+` Hopper, including `sm_80` Ampere and `sm_89` Ada). Live end-to-end validation has been performed on 4× NVIDIA Tesla V100-PCIE-32GB (SM70).
  - **AMD ROCm / HIP (`BACKEND=hip`):** Built against [MFlashKV-PLE-RDNA](https://github.com/inscora-oss/MFlashKV-PLE-RDNA) covering **RDNA 4** (`gfx1201`, `gfx1200`, `gfx12-generic`), **RDNA 3.5** (`gfx1151`, `gfx1150`), **RDNA 3** (`gfx1100`–`gfx1103`, `gfx11-generic`), **RDNA 2** (`gfx1030`–`gfx1036`, `gfx10-3-generic`), and experimental **RDNA 1** (`gfx1010`–`gfx1012`).

---

## Prerequisites

1. **Dedicated raw NVMe SSD** unbound from the Linux `nvme` driver and bound to **`mflashkv_target.ko`** (exposing `/dev/mflashkv_target`):
   - **NVIDIA CUDA:** Follow the [Quick User Guide in MFlashKV-PLE-sm70-plus](https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus#quick-user-guide-normal-nvme-hardware).
   - **AMD RDNA:** Follow the [RDNA Build Guide in MFlashKV-PLE-RDNA](https://github.com/inscora-oss/MFlashKV-PLE-RDNA/blob/main/docs/RDNA_BUILD_GUIDE.md) (`make target TRANSPORT=local`, then load with `shadow_db=1 enable_hmb=1 queue_count=8 queue_depth=256`).
2. **Built MFlashKV local initiator static library:**

   **Option 1 — NVIDIA CUDA (`MFlashKV-PLE-sm70-plus`):**
   ```sh
   git clone https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus.git
   cd MFlashKV-PLE-sm70-plus
   # Set ARCH to match your GPU: sm_70 (V100), sm_80 (A100), sm_89 (L40S), sm_90 (H100)
   make -j cuda-local ARCH=sm_70 DEPTH=256
   ```

   **Option 2 — AMD ROCm / HIP (`MFlashKV-PLE-RDNA`):**
   ```sh
   git clone https://github.com/inscora-oss/MFlashKV-PLE-RDNA.git
   cd MFlashKV-PLE-RDNA
   # Exact GPU target (e.g. gfx1201 for R9700 / RX 9070 XT, gfx1100 for RX 7900 XTX, gfx1030 for RX 6800/6900)
   make -j hip-local ARCH=gfx1201 DEPTH=256

   # Or universal multi-RDNA fat binary (RDNA 4 + RDNA 3/3.5 + RDNA 2):
   make -j hip-local ARCH="gfx12-generic gfx11-generic gfx10-3-generic" DEPTH=256
   ```

---

## Installation

### 1. Build the C ABI bridge (`libmflashkv_bridge.so`)

Build `libmflashkv_bridge.so` inside the same OS + CUDA/ROCm runtime environment as your vLLM/ReVolta installation so `libstdc++` and `libcudart` / `libamdhip64` match. The `Makefile` auto-detects `BACKEND=hip` vs `BACKEND=cuda` from `ARCH` (`gfx*`/`native` vs `sm_*`) or `MFLASHKV_ROOT`, or you can set `BACKEND` explicitly.

#### NVIDIA CUDA (`MFlashKV-PLE-sm70-plus`)

```sh
git clone https://github.com/inscora-oss/mflashkv-vllm.git
cd mflashkv-vllm

# Option A: install system-wide into /usr/local/lib/libmflashkv_bridge.so
make bridge BACKEND=cuda MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70-plus ARCH=sm_70 DEPTH=256
sudo make install-bridge

# Option B: bundle libmflashkv_bridge.so directly inside the Python package
make bundle-bridge BACKEND=cuda MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70-plus ARCH=sm_70 DEPTH=256
```

#### AMD ROCm / HIP (`MFlashKV-PLE-RDNA`)

```sh
git clone https://github.com/inscora-oss/mflashkv-vllm.git
cd mflashkv-vllm

# Single RDNA target (e.g. RDNA 4 gfx1201, RDNA 3.5 gfx1151, RDNA 3 gfx1100, RDNA 2 gfx1030)
make bundle-bridge BACKEND=hip MFLASHKV_ROOT=/path/to/MFlashKV-PLE-RDNA ARCH=gfx1201 DEPTH=256

# Or universal multi-RDNA fat binary:
make bundle-bridge BACKEND=hip MFLASHKV_ROOT=/path/to/MFlashKV-PLE-RDNA \
  ARCH="gfx12-generic gfx11-generic gfx10-3-generic" DEPTH=256

# If hipcc or ROCm lives outside /opt/rocm, pass ROCM_PATH and/or HIPCC:
# make bundle-bridge BACKEND=hip ROCM_PATH=/opt/rocm HIPCC=/path/to/hipcc \
#   MFLASHKV_ROOT=/path/to/MFlashKV-PLE-RDNA ARCH=gfx1201 DEPTH=256
```

Use `make bridge ... && sudo make install-bridge` instead of `bundle-bridge` if you prefer installing into `/usr/local/lib/libmflashkv_bridge.so`.

### 2. Install the Python plugin next to ReVolta / vLLM

```sh
pip install --no-build-isolation --no-deps .
```

Verify that vLLM / ReVolta discovers and registers the plugin:

```sh
python3 -c '
from vllm.plugins import load_general_plugins
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
load_general_plugins()
print("Registered tiers:", sorted(SecondaryTierFactory._registry))
'
# Expected output includes: 'mflashkv'
```

### 3. Docker container privileges

When running ReVolta or vLLM inside Docker, pass the target device, raw I/O capability, and unlimited memlock (alongside `--gpus all` on CUDA or `--device /dev/kfd --device /dev/dri` on ROCm):

```sh
docker run ... \
  --device /dev/mflashkv_target:/dev/mflashkv_target \
  --cap-add SYS_RAWIO \
  --ulimit memlock=-1 \
  ...
```

---

## Configuration

Enable the tier in `--kv-transfer-config` using `OffloadingConnector` and `TieringOffloadingSpec` with a regular CPU offload pool (`cpu_bytes_to_use > 0`):

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "TieringOffloadingSpec",
    "cpu_bytes_to_use": 8589934592,
    "eviction_policy": "lru",
    "demote_superseded_states": true,
    "mamba_state_slots_reference_tokens": 65536,
    "secondary_tiers": [
      {
        "type": "mflashkv",
        "device": "/dev/mflashkv_target",
        "target_index": 0,
        "gpu": 0,
        "base_qid": 1,
        "num_queues": 2,
        "base_lba": 0,
        "max_size_bytes": 375809638400,
        "verify_crc": true
      }
    ]
  }
}
```

### Parameter Reference

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `type` | `str` | *(required)* | Must be `"mflashkv"`. |
| `max_size_bytes` | `int` | *(required)* | Total raw-NVMe capacity budget in bytes across all KV groups (must be `>= 1`). |
| `device` | `str` | `"/dev/mflashkv_target"` | Path to the MFlashKV kernel target character device. |
| `target_index` | `int` | `0` | Controller index registered with `mflashkv_target.ko`. |
| `gpu` | `int` | `0` | CUDA or HIP device ordinal that submits NVMe I/O for this tier (can be placed on a secondary GPU or RDNA iGPU, e.g. `gpu: 1`). |
| `base_qid` | `int` | `1` | First NVMe I/O queue ID claimed by the pool (`>= 1`). Must not overlap QIDs claimed by other consumers (e.g. PLE offload on QID `1` → use `base_qid: 2`). |
| `num_queues` | `int` | `2` | Number of concurrent NVMe queue handles (`base_qid .. base_qid + num_queues - 1`). |
| `base_lba` | `int` | `0` | Starting 4 KiB block LBA on the raw namespace. **Destructive from `base_lba` onward.** Set e.g. `16777216` (64 GiB offset) when sharing a drive with another raw partition. |
| `chunk_blocks` | `int` | `32` | Maximum 4 KiB blocks per NVMe slab command (`32` = 128 KiB). |
| `n_read_threads` | `int` | `4` | Load-priority worker threads in `DualQueueThreadPool`. |
| `n_write_threads` | `int` | `4` | Store-priority worker threads in `DualQueueThreadPool`. |
| `max_inflight_stores` | `int` | `256` | Non-blocking store backpressure cap (skips background demotions above this threshold so decode never stalls). |
| `verify_crc` | `bool` | `true` | Validate CRC32C on every restored block and quarantine any corrupted slot. |
| `fua` | `bool` | `false` | Set NVMe Force Unit Access bit on writes. |
| `bridge_lib` | `str \| null` | `null` | Explicit path to `libmflashkv_bridge.so`. Search order: `bridge_lib` → `$MFLASHKV_BRIDGE_LIB` → bundled `mflashkv_vllm/libmflashkv_bridge.so` → `/usr/local/lib/libmflashkv_bridge.so` → `csrc/mflashkv/libmflashkv_bridge.so` → dynamic linker path. |

---

## Benchmarks (4× Tesla V100 32GB PCIe · SM70)

**Testbed:** `4× NVIDIA Tesla V100-PCIE-32GB (SM70, TP=4) · 64 GB System RAM · MAXIO MAP1202 512 GB DRAM-less PCIe Gen3 NVMe (/dev/mflashkv_target) · ReVolta · Qwen3.8-Flash-Next FP4-Local + DFlash2`

**Live Benchmark Config:** `max-model-len=131072`, `gpu-memory-utilization=0.86` (`304,231` GPU KV tokens), `cpu_bytes_to_use=2 GiB` (`166,400` CPU KV tokens; `470,631` combined GPU+CPU ceiling), `type="mflashkv"`, `max_size_bytes=350 GiB` (`29,184,896` NVMe KV tokens), `qids=[2, 3]`, `verify_crc=true`, `temperature=0`, `enable_thinking=False`. Six unique ~95K-token filler prompts (~570K unique tokens > 470.6K GPU+CPU total) were run before each restore to guarantee complete VRAM and host-RAM eviction.

### Cold Prefill vs. MFlashKV Raw-NVMe Restore

| Prompt | External Prefix Hits | Cold TTFT | Cold Prefill | NVMe Restore TTFT | TTFT Speedup | Bit-for-Bit Greedy |
| --- | --- | --- | --- | --- | --- | --- |
| **16,383 tok** | 14,976 tok | 4.61 s | 3,554 tok/s | **0.65 s** | **7.1×** | Match |
| **32,755 tok** | 31,616 tok | 10.77 s | 3,041 tok/s | **0.67 s** | **16.0×** | Match |
| **65,504 tok** | 64,896 tok | 20.03 s | 3,270 tok/s | **0.73 s** | **27.5×** | Match |
| **123,276 tok** | 123,136 tok | 38.08 s | 3,237 tok/s | **1.06 s** | **36.0×** | Match |

### Multi-Thread >VRAM Snap-Back (4 Evicted ~95K-Token Threads)

| Thread | Prompt Length | External Prefix Hits | Cold TTFT | NVMe Snap-Back TTFT | TTFT Speedup |
| --- | --- | --- | --- | --- | --- |
| **Thread 1** | 94,910 tok | 94,848 tok | 26.32 s | **0.92 s** | **28.6×** |
| **Thread 2** | 95,096 tok | 94,848 tok | 26.24 s | **1.01 s** | **26.0×** |
| **Thread 3** | 94,930 tok | 94,848 tok | 26.21 s | **0.95 s** | **27.6×** |
| **Thread 4** | 94,914 tok | 94,848 tok | 26.17 s | **0.95 s** | **27.5×** |

- **Sustained NVMe read bandwidth:** `1.675 GB/s` on a DRAM-less PCIe Gen3 consumer drive, **`0` CRC32C mismatches**, **`0` I/O errors**, **100% bit-for-bit greedy match**.
- **512K production capacity** (`gpu-memory-utilization=0.95`, `cpu_bytes_to_use=8 GiB`, `max_size_bytes=350 GiB`): `1,250,108` GPU KV tokens + **`29,184,896` NVMe KV tokens** (`349.99 GiB`, ~290 warm 100K-token agent threads or ~57 full 512K threads).

---

## Scheduler Compatibility Patches

At registration time, `mflashkv_vllm.register()` inspects `OffloadingConnectorScheduler` and applies two guarded, self-disabling compatibility patches when the underlying vLLM / ReVolta build exhibits them:

1. **Sliding-window / Mamba cold promotion stop (`_sliding_window_lookup`):** Upstream treats a deferred lookup (`None`, which `TieringOffloadingManager` returns once a secondary-tier promotion is queued) as `False`, causing `_sliding_window_lookup` to scan all the way back to block `0` and promote every historical Mamba/SWA/draft block from NVMe into CPU. On long multi-turn conversations this saturates the primary CPU tier and aborts the restore to `0` hits. The patch treats `None` as a tentative hit so only the trailing `sliding_window_size` blocks are promoted.
2. **Orphaned-promotion rollback (`_lookup`):** If `_lookup()` still returns `0` (e.g. primary CPU tier saturated by a prompt larger than `cpu_bytes_to_use`), any unsubmitted promotions queued for that request in `TieringOffloadingManager._pending_load_submissions` are rolled back immediately instead of executing wasted NVMe reads.

Both patches verify parameter signatures and inspect the target AST before patching, and skip cleanly if upstream has already fixed or refactored the method. Set `MFLASHKV_DISABLE_SCHEDULER_PATCH=1` to opt out completely.

---

## Development & Tests

CPU-only unit tests use an in-memory mock bridge and require no GPU or NVMe device:

```sh
make test
```

## Attribution & License

- Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- Built on **MiniMax-AI's [MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** (MIT) via [inscora-oss/MFlashKV-PLE-sm70-plus](https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus) (MIT, CUDA) and [inscora-oss/MFlashKV-PLE-RDNA](https://github.com/inscora-oss/MFlashKV-PLE-RDNA) (MIT, ROCm/HIP), and the secondary KV-tiering interfaces of [vLLM](https://github.com/vllm-project/vllm) and [ReVolta](https://github.com/Leonccaa/ReVolta) (Apache-2.0).
