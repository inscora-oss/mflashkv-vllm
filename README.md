# mflashkv-vllm

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-007EC6.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)
[![CUDA: SM70–SM90+](https://img.shields.io/badge/CUDA-SM70--SM90%2B-4C7100.svg)](#building-the-bridge)

**`mflashkv-vllm`** is an out-of-tree `vllm.general_plugins` plugin that adds a **GPU-initiated raw-NVMe cold KV-cache secondary tier** (`type: "mflashkv"`) to [ReVolta](https://github.com/Leonccaa/ReVolta) and [vLLM](https://github.com/vllm-project/vllm) builds that provide `TieringOffloadingSpec` / `SecondaryTierFactory` — without requiring a fork of either engine.

It wraps [inscora-oss/MFlashKV-PLE-sm70](https://github.com/inscora-oss/MFlashKV-PLE-sm70) (MIT), an SM70–SM90+ and consumer/DRAM-less NVMe port of **MiniMax-AI's [MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** (MIT), behind a thin C ABI bridge (`libmflashkv_bridge.so`).

---

> [!CAUTION]
> **Raw-NVMe data destruction warning:** The `mflashkv` tier writes raw 4 KiB blocks directly to the target NVMe namespace starting at `base_lba` (**`0` by default**). This **immediately destroys whatever is stored there, including any GPT/MBR partition table and filesystems**. Always dedicate a spare NVMe drive with no valuable data, or configure a verified non-overlapping `base_lba` offset (for example, `base_lba: 16777216` when sharing a drive with a 64 GiB Partition A).

---

## How It Works

1. **Zero-patch plugin discovery:** Installing `mflashkv-vllm` registers a `vllm.general_plugins` entry point (`mflashkv = "mflashkv_vllm:register"`). vLLM / ReVolta calls `load_general_plugins()` in the engine core process before the scheduler builds secondary tiers, registering `"mflashkv"` with `SecondaryTierFactory`.
2. **Process-wide device pool & disjoint LBA arenas (`_MFlashKVDevicePool`):** Opens one or more raw-NVMe queue handles (`base_qid..base_qid+num_queues-1`) on `/dev/mflashkv_target` and partitions `max_size_bytes` across every KV group (attention and recurrent/Mamba/GDN state) into non-overlapping, 4 KiB-aligned contiguous LBA arenas.
3. **Stream-ordered pinned host staging (`csrc/mflashkv/mflashkv_bridge.cc`):** Transfers KV pages between ReVolta/vLLM's CPU offload pool and raw NVMe LBAs using per-queue 4 MiB pinned host staging buffers (`cudaHostAlloc`) and strictly stream-ordered `cudaMemcpyAsync` on a dedicated non-blocking CUDA stream (`own_stream`), driving `mflashkv::cuda::run_slab_batches()` without racing concurrent inference kernels.
4. **Load-priority scheduling, integrity & metrics:** Uses `DualQueueThreadPool` (prioritizing prefix restores over background evictions), exact LRU eviction with pinned-slot and retired-slot safety, optional CRC32C verification (`verify_crc: true`), non-blocking store backpressure, periodic `SSD tier stats (mflashkv)` logs, and `_bytes` / `max_size_bytes` reporting for ReVolta's `ssd_snapshot()` metrics.

---

## Compatibility & Limitations

- **Engine compatibility:** Works with [ReVolta](https://github.com/Leonccaa/ReVolta) and vLLM builds that provide `vllm.v1.kv_offload.tiering.factory.SecondaryTierFactory` (`TieringOffloadingSpec`).
- **Regular CPU offload pool only (not unified host KV):** With ReVolta's unified host KV layout (`main_kv_placement: "host"`), only the `fs` and `revolta_fs` SSD tiers are accepted and any other secondary tier is rejected at startup. Use `mflashkv` with the regular VRAM main KV cache + CPU offload pool (`cpu_bytes_to_use > 0`), as shown in the configuration example below.
- **`VLLM_PLUGINS` environment variable:** When `VLLM_PLUGINS` is unset, vLLM/ReVolta automatically loads all installed `vllm.general_plugins` entry points (including `mflashkv`). If you set `VLLM_PLUGINS`, you **must** include `mflashkv` in the comma-separated list (e.g. `VLLM_PLUGINS=mflashkv`).
- **Internal interface stability:** `vllm.v1.kv_offload.tiering` is an internal vLLM/ReVolta interface rather than a versioned stable plugin API, so upstream refactors may require updating `mflashkv-vllm`.
- **Volatile index across restarts:** The block-hash-to-LBA index lives in host RAM (matching the CPU offload tier's lifecycle) and resets on server restart.
- **GPU architectures:** Built against `MFlashKV-PLE-sm70` (`sm_70` Volta V100 through `sm_90+` Hopper, including `sm_80` Ampere and `sm_89` Ada). Live end-to-end validation has been performed on 4× NVIDIA Tesla V100-PCIE-32GB (SM70).

---

## Prerequisites

1. **Dedicated raw NVMe SSD** unbound from the Linux `nvme` driver and bound to **`mflashkv_target.ko`** from [inscora-oss/MFlashKV-PLE-sm70](https://github.com/inscora-oss/MFlashKV-PLE-sm70) (exposing `/dev/mflashkv_target`).
   - Follow the [Quick User Guide in MFlashKV-PLE-sm70](https://github.com/inscora-oss/MFlashKV-PLE-sm70#quick-user-guide-normal-nvme-hardware) to unbind the drive, build `mflashkv_target.ko`, and load it with `queue_count`, `queue_depth=256`, and (for consumer / DRAM-less drives) `shadow_db=1` / `enable_hmb=1`.
2. **Built `libmflashkv_cuda.a`** from `MFlashKV-PLE-sm70`:
   ```sh
   git clone https://github.com/inscora-oss/MFlashKV-PLE-sm70.git
   cd MFlashKV-PLE-sm70
   # Set ARCH to match your GPU: sm_70 (V100), sm_80 (A100), sm_89 (L40S), sm_90 (H100)
   make -j cuda-local ARCH=sm_70 DEPTH=256
   ```

---

## Installation

### 1. Build the C ABI bridge (`libmflashkv_bridge.so`)

Build `libmflashkv_bridge.so` against your `MFlashKV-PLE-sm70` checkout (inside the same OS/CUDA environment as your vLLM/ReVolta runtime so `libstdc++` and `libcudart` match):

```sh
git clone https://github.com/inscora-oss/mflashkv-vllm.git
cd mflashkv-vllm

# Option A: install system-wide into /usr/local/lib/libmflashkv_bridge.so
make bridge MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70 ARCH=sm_70 DEPTH=256
sudo make install-bridge

# Option B: bundle libmflashkv_bridge.so directly inside the Python package
make bundle-bridge MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70 ARCH=sm_70 DEPTH=256
```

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

When running ReVolta or vLLM inside Docker, pass the target device, raw I/O capability, and unlimited memlock:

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
| `gpu` | `int` | `0` | CUDA device ordinal that submits NVMe I/O for this tier (can be placed on a secondary GPU, e.g. `gpu: 1`). |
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

## Development & Tests

CPU-only unit tests use an in-memory mock bridge and require no GPU or NVMe device:

```sh
make test
```

## Attribution & License

- Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- Built on **MiniMax-AI's [MFlashKV](https://github.com/MiniMax-AI/MFlashKV)** (MIT) via [inscora-oss/MFlashKV-PLE-sm70](https://github.com/inscora-oss/MFlashKV-PLE-sm70) (MIT) and the secondary KV-tiering interfaces of [vLLM](https://github.com/vllm-project/vllm) and [ReVolta](https://github.com/Leonccaa/ReVolta) (Apache-2.0).
