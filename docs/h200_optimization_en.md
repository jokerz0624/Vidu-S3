# Vidu-S3 H200 / SM90 Realtime Inference Optimization Log

[中文版本](h200_optimization_cn.md)

## Background & Motivation

Upstream Vidu-S3 is architected for realtime streaming on **8 consumer / mid-memory GPUs**: a **4+4 disjoint pipeline** (4 GPUs dedicated to Backbone, 4 GPUs dedicated to Refiner + VAE + T5Gemma), groupwise INT8 quantization, SageAttention, and a 75%-pruned `LightVAE` decoder to fit within the realtime latency budget.

This optimization series targets **NVIDIA H200 / SM90 (140 GiB HBM3e, high-bandwidth NVLink, native Hopper FP8 & FA3)**, aiming for high-quality, reproducible realtime streaming on **4 GPUs — and even 2 GPUs**:
- **Realtime budget**: Avatar streaming at `768 × 1376 @ 24 FPS` outputs 12 frames (0.5 s) per steady chunk, requiring end-to-end chunk latency **< 500 ms**.
- **Strategy**: Leverage H200's ample HBM and Hopper compute to first achieve **4-GPU BF16 and 2-GPU FP8 realtime**, then restore the full-capacity `Wan2.2_VAE.pth` decoder for superior visual detail and optimize it into **4-GPU HD realtime**.

### Test Environment & Protocol

- **Hardware**: 4 × NVIDIA L20X SM90 (H200-class architecture, 143.7 GiB HBM3e/GPU, NV18 NVLink, Driver `550.127.08`).
- **Software**: Python 3.14.10, PyTorch 2.11.0+cu130, Triton 3.6.0, NCCL 2.28.9, FlashAttention-3.
- **Workload**: Avatar Mini (3-step Backbone `384×688` → 1-step Refiner `768×1376`) and Pro (29-layer MoE Backbone + Refiner).
- **Timing scope**: Monotonic wall time on rank 0 across steady chunks (excluding warmup/compilation), covering audio conditioning, Backbone, Refiner, VAE decode, IPC, and last-frame feedback encoding; excluding H.264 encoding and network playback.

---

## Upstream Inference Architecture & 4-GPU Baseline

Key characteristics of the upstream preset (`configs/engine/avatar_mini_infer.yaml`):
1. **Parallelism**: 8-GPU 4+4 disjoint pipeline; naively shrinking it to 4 GPUs yields a **2+2 split (`split2x2`)**.
2. **Compute & Attention**: Quantized checkpoints use groupwise INT8 (`Int8Linear`, dynamic per-step activation quantization + Triton INT8 GEMM) and SageAttention, without `torch.compile` or caption caching.
3. **Video Decode**: Defaults to 75%-pruned `LightVAE` running a Python per-frame temporal decode loop — trading fine high-frequency detail for lower decode latency.

Baseline measurements of the upstream **2+2 split on 4 × SM90**:

| Baseline | Layout | Precision | Decoder | Backbone (3 steps) | Refiner (1 step) | VAE Decode | Bottleneck | Net VRAM/GPU | 4-GPU Realtime |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Base-A** | `split2x2` (2+2) | INT8 | LightVAE | 443.5 ms | **542.0 ms** | 55.1 ms | **> 542 ms** | ~35 GiB | No |
| **Base-B** | `split2x2` (2+2) | INT8 | Full Wan2.2 | 443.5 ms | **542.0 ms** | ~250.0 ms | **> 792 ms** | ~38 GiB | No |

> **Core bottleneck**: 2-GPU Refiner alone takes **542.0 ms**, already exceeding the 500 ms realtime budget — making realtime impossible even with pipeline overlap. Meanwhile, 140 GiB H200 HBM is largely underutilized; the true bottleneck is per-stage compute parallelism.

---

## Commit 1: 4-GPU & 2-GPU Shared Serial Layouts (`split2x2` → `serial4` / `serial2`)

### Design & Rationale
- A single 140 GiB H200 easily holds Backbone + Refiner + VAE + T5Gemma simultaneously, removing the memory constraint that forced 2+2 splitting.
- Switch to **shared serial execution (`shared_gpus: true`, `serial_stages: true`)**: Backbone and Refiner share all 4 GPUs (`serial4`) or 2 GPUs (`serial2`) and run strictly serially per chunk (`Backbone → CUDA sync + Gloo barrier → Refiner → VAE → feedback encode`), eliminating cross-stage contention.
- Scale cleanly down to 2-GPU `serial2`: add T5Gemma PP2 (`pipeline_parallel_size: 2`), replace hardcoded 4-GPU assumptions in `front.py`, and add configurable `single_image_encode_max_pixels` (with OOM-safe tiled fallback) in `Wan2_2_VAE` so 2-GPU feedback encoding stays on the fast direct path.

### Measured Results (4 × SM90, Upstream INT8 Checkpoint)

| Metric | Base-A (`split2x2`) | Commit 1 (`serial4`) | Delta |
| :--- | ---: | ---: | ---: |
| **Backbone (3 steps)** | 443.5 ms | **276.2 ms** | **-37.7%** |
| **Refiner (1 step)** | 542.0 ms | **272.3 ms** | **-49.8%** |
| **Est. Total (LightVAE / Wan2.2)** | > 542 / > 792 ms | ≈ 632 / ≈ 827 ms | Breaks the 542 ms Refiner wall |
| **Quality Loss** | — | **0 (mathematically equivalent)** | Lossless |
| **Realtime (4-GPU / 2-GPU)** | No / No | No / No | Unlocks kernel & compile speedups |

- **Added configs**: [avatar_mini_serial4.yaml](../configs/engine/avatar_mini_serial4.yaml), [avatar_mini_serial2.yaml](../configs/engine/avatar_mini_serial2.yaml) (YAML: `shared_gpus`, `serial_stages`, `split_gpus`, `text_encoder.pipeline_parallel_size`, `lightvae.single_image_encode_max_pixels`).

---

## Commit 2: BF16 MLP Dequantization, FlashAttention-3, and Static Caption Caching

### Design & Rationale
1. **BF16 MLP dequantization (`bf16_mlps: true`)**: Upstream Mini INT8 MLPs dynamically quantize activations every step into Triton groupwise GEMMs. With ample H200 HBM, dequantizing MLP weights once at load time into BF16 `nn.Linear` unlocks cuBLAS BF16 Tensor Cores and removes per-step quantization overhead.
2. **Hopper FlashAttention-3 (`VIDU_ATTENTION_BACKEND=fa3`)**: Replaces SageAttention with native SM90 FA3 for fast, full-precision BF16 attention.
3. **Cross-chunk caption caching (`cache_caption: true`)**: While the prompt is unchanged across streaming chunks, all 24 layers' caption QKV, attention output, and MLP output are invariant; caching them eliminates redundant text compute and auto-invalidates on prompt change or `reset()`.

### Measured Results (4 × SM90, `serial4`, Uncompiled)

| Module | Commit 1 (`serial4` INT8) | Commit 2 (`BF16 MLP + FA3 + cache_caption`) | Delta |
| :--- | ---: | ---: | ---: |
| **Backbone (3 steps)** | 276.2 ms | **181.4 ms** | **-34.3%** |
| **Refiner (1 step)** | 272.3 ms | **217.7 ms** | **-20.0%** |
| **Est. Total (baseline LightVAE)** | ≈ 632 ms | **≈ 481 ms** | Enters the 500 ms threshold |
| **Quality Loss** | — | **Algorithmically lossless (> 60 dB; `cache_caption` bit-exact)** | Lossless |

- **Added switches**: Env `VIDU_ATTENTION_BACKEND=fa3`; YAML `transformer.bf16_mlps`, `refiner.bf16_mlps`, `transformer.cache_caption`.

---

## Commit 3: `LightVAE` Streaming Decode Acceleration (`temporal_channels_last` + `torch.compile`) — [First 4-GPU BF16 Realtime]

> [!IMPORTANT]
> **Milestone: First 4-GPU Realtime Configuration (Mini BF16 + LightVAE)**  
> End-to-end steady chunk latency reaches **`461.6 ms`** mean (`467.8 ms` P90, 84/84 chunks strictly `< 500 ms`, `+38.4 ms` headroom) — achieving stable 4-GPU realtime without FP8 quantization.

### Design & Rationale
- Upstream `decode_streaming_chunk` loops over the 3 steady temporal latent steps one by one in Python.
- `lightvae.optimization: compile_temporal_channels_last` combines three clean wins: (1) batch all 3 steady temporal steps into one `decoder(...)` call; (2) enable the B2 layout (native spatial padding and `channels_last_3d` weights/activations on `CausalConv3d`, native BF16 `Upsample`) with cuDNN benchmark, eliminating 2-GPU/4-GPU non-deterministic Inductor drift on steady full-cache spatial-only `F.pad` while further reducing decode latency; (3) apply `torch.compile(mode="default")` only to the steady `T=3` path (`_stream_steady_decoder`), keeping post-reset `chunk 0` (`4×T=1`) eager across both 4-GPU and 2-GPU layouts to prevent first-chunk color corruption with zero steady-state slowdown.

### Measured Results (4 × SM90)

| Scope / Mode | Latency (Mean / P90) | vs Baseline LightVAE | Notes |
| :--- | ---: | ---: | :--- |
| Isolated: baseline `LightVAE` | 55.05 / 54.94 ms | Baseline | — |
| Isolated: `temporal_channels_last` | 41.15 / 41.69 ms | -25.2% | Temporal batch + NHWC |
| Isolated: **`compile_temporal_channels_last`** | **34.66 / 34.51 ms** | **-37.0%** | + Inductor fusion |
| **End-to-end (4-GPU BF16 + LightVAE, uncompiled DiT)** | **461.6 / 467.8 ms** | **84/84 < 500 ms** | VAE 36.1 ms, net peak **62.0 GiB**/GPU |

- **Quality**: **62.74 dB** PSNR vs uncompiled LightVAE (algorithmically lossless).
- **Added switch**: YAML `lightvae.optimization: baseline | temporal_channels_last | compile_temporal_channels_last`.

---

## Commit 4: Steady-State DiT `torch.compile`, Role-Isolated Cache, NCCL Guard & Dynamic Prompts — [4-GPU BF16 Realtime with ~100 ms Margin]

> [!IMPORTANT]
> **Milestone: Comfortable 4-GPU BF16 Realtime Margin (Mini BF16 + LightVAE)**  
> End-to-end latency drops to **`403.1 ms`** mean (`415.0 ms` P90, 84/84 chunks `< 500 ms`, **`+96.9 ms`** headroom) while preserving full BF16 precision and zero-recompile live prompt switching.

### Design & Rationale
1. **Steady compilation**: Compile Mini Backbone once the rolling KV window stabilizes (`max-autotune-no-cudagraphs`); warm up compiled Refiner before native CUDA Graph capture.
2. **Zero-recompile dynamic prompts**: Mark each layer's caption KV length dynamic (`2 .. max_len`); verified 100% graph reuse across live 19–530 token prompt switches.
3. **Role-isolated compile cache (`compile_cache.py`)**: Persist snapshots per role/rank. Backbone fingerprints only Transformer sources while Front also fingerprints VAE sources, preventing VAE changes from invalidating Backbone caches.
4. **NCCL compatibility guard (`nccl_compat.py`)**: Automatically sets `NCCL_GRAPH_REGISTER=0` on NCCL `< 2.32.3` to avoid CUDA Graph IPC registration issues.

### Measured Results (4 × SM90, `serial4`, BF16 MLP + LightVAE)

| Module | Commit 3 (Uncompiled DiT) | Commit 4 (Compiled) | Delta |
| :--- | ---: | ---: | ---: |
| **Backbone (3 steps)** | 181.4 ms | **156.7 ms** | **-13.6%** |
| **Refiner (1 step)** | 217.7 ms | **181.9 ms** | **-16.4%** |
| **LightVAE / Other** | 36.1 / 26.5 ms | 36.5 / 27.9 ms | — |
| **Total Mean / P90** | 461.6 / 467.8 ms | **403.1 / 415.0 ms** | **-12.7% (+96.9 ms headroom, 84/84 < 500 ms)** |
| **Net Peak VRAM/GPU** | 62.0 GiB | **61.3 GiB** | Slightly lower |

- **Quality**: Algorithmically lossless (full BF16 computation preserved).
- **Added switches**: YAML `transformer.compile_model`, `refiner.compile_model`, `compile_mode`; Env `VIDU_COMPILE_CACHE`, `VIDU_COMPILE_ARTIFACT_DIR`, `NCCL_GRAPH_REGISTER`.

---

## Commit 5: Native FP8 Video Projections for Avatar Mini — [First 2-GPU Realtime]

> [!IMPORTANT]
> **Milestone: First 2-GPU Realtime Configuration (Mini FP8 + LightVAE)**  
> - **2-GPU `serial2` realtime**: **`467.8 ms`** mean (`472.7 ms` P90, 168/168 chunks `< 500 ms`, **1.07× realtime**) — only **2 × H200** needed;  
> - **4-GPU `serial4` ultra-low latency**: drops to **`292.1 ms`** mean (`296.1 ms` P90, **1.71× realtime**, **`+207.9 ms`** headroom), creating ample budget to restore the full Wan2.2 VAE.

### Design & Rationale
- Enable native Hopper SM90 E4M3 FP8 Tensor Cores (`FP8VideoLinear`) with **per-output-channel weight scales + Triton per-token activation quantization → BF16 output**.
- **Selective quantization for fidelity**: Convert only video MLP and video self-attention `x_qkv`/`x_proj`, leaving audio, text, and modulation layers untouched to avoid the quality degradation of blanket FP8.

### Measured Results (SM90, Mini FP8 + FA3 + Compile + LightVAE)

| Layout | Backbone | Refiner | LightVAE | Other | Total Mean / P90 | < 500 ms | Realtime | Net Peak/GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **4-GPU `serial4`** | 128.9 ms | 98.5 ms | 36.7 ms | 28.1 ms | **292.1 / 296.1 ms** | 84/84 | **1.71×** | 61.6 GiB |
| **2-GPU `serial2`** | 193.6 ms | 185.0 ms | 60.3 ms | 28.9 ms | **467.8 / 472.7 ms** | 168/168 | **1.07×** | 62.6 GiB |

- **Quality**: Against BF16 (both decoded with full Wan2.2 VAE, 145 frames), selective FP8 achieves **38.61 dB PSNR / 0.9828 SSIM** with sharp fine details.
- **Added configs**: [avatar_mini_serial4_fp8.yaml](../configs/engine/avatar_mini_serial4_fp8.yaml), [avatar_mini_serial2_fp8.yaml](../configs/engine/avatar_mini_serial2_fp8.yaml) (YAML: `transformer.fp8_video`, `refiner.fp8_video`).

---

## Commit 6: Native FP8 MoE Projections & Steady Block Compilation for Avatar Pro — [First 4-GPU Pro Realtime]

> [!IMPORTANT]
> **Milestone: First 4-GPU Realtime Configuration for Avatar Pro (29-Layer MoE)**  
> 4-GPU `serial4` reaches **`471.3 ms`** mean (`475.4 ms` P90, 168/168 chunks `< 500 ms`, **1.06× realtime**, `+28.7 ms` headroom), bringing the flagship MoE backbone into stable 4-GPU realtime.

### Design & Rationale
- From the official Pro BF16 checkpoint (29 layers, 256-expert MoE), convert video attention, shared video MLPs, and MoE expert weights to native E4M3 FP8 (`FP8GroupedVideoLinear`, per-expert per-channel scales, Triton grouped FP8 GEMM preserving exact routing order); keep router, audio, and text layers at original precision.
- Enable per-block compilation once the rolling window and condition caches stabilize.

### Measured Results (4 × SM90, `serial4`, Pro FP8 + FA3 + Block Compile + LightVAE)

| Profile | Backbone (MoE) | Refiner | LightVAE | Other | Total Mean / P90 | < 500 ms | Realtime | Net Peak/GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **4-GPU Pro FP8** | **305.3 ms** | 98.7 ms | 39.1 ms | 28.3 ms | **471.3 / 475.4 ms** | **168/168** | **1.06×** | **67.0 GiB** |

- *(Pro supports 1-GPU or TP4; 2-GPU realtime targets Mini.)*
- **Added config**: [avatar_pro_serial4_fp8.yaml](../configs/engine/avatar_pro_serial4_fp8.yaml) (YAML: `transformer.gemm_backend: bf16` + `transformer.fp8_video: true` + `transformer.compile_model: true`).

---

## Commit 7: Restore Full Wan2.2 VAE Decoder with B2 Layout & Whole-Graph Compilation — [First 4-GPU Full-VAE HD Realtime]

> [!IMPORTANT]
> **Milestone: First 4-GPU HD Realtime with Full `Wan2.2_VAE.pth` (`halo=4`)**  
> 4-GPU FP8 + full `Wan2.2_VAE.pth` reaches **`387.8 ms`** mean (`382.4 ms` P90, **`+112.2 ms`** headroom) — delivering full unpruned VAE sharpness in realtime on 4 × H200.

### Why Restore the Original Full Wan2.2 VAE?
- Upstream adopted the 75%-pruned `LightVAE` primarily as a **speed compromise to meet realtime targets on 8 consumer GPUs**.
- In our side-by-side visual and quantitative tests, **the original full-capacity `Wan2.2_VAE.pth` looks noticeably sharper**: `LightVAE` drops to **36.28 dB** avg (**35.41 dB** worst frame) with visible smudging on fine hair, knitwear texture, and microphone mesh.
- With 4-GPU FP8 Backbone + Refiner already down to **~225 ms**, we have ~275 ms left in the 500 ms budget — enough to bring back full `Wan2.2_VAE.pth` and optimize its execution into realtime.

### Design & Rationale
1. **B2 layout & temporal batching**: Native spatial padding, `channels_last_3d` Conv3d weights/activations, native BF16 nearest-neighbor upsampling, and 3-step steady temporal batching.
2. **Whole-graph compilation (49 graphs → 2 whole graphs)**: In `Resample.forward`, `feat_cache[idx] == "Rep"` triggered Dynamo graph break `GB0208` (tensor vs. string comparison), exhausting `recompile_limit=8` and forcing eager fallback. Checking `isinstance(..., str)` first collapses steady decoding into **2 whole graphs** under the default limit.
3. **Compact causal cache (`_cache_tail`)**: TorchInductor can elide a default 2-frame `.clone()` into a view, pinning the full 12-frame activation buffer in VRAM. Explicitly cloning into a compact memory format eliminates this memory bloat.

### Measured Results (4 × SM90, Full `Wan2.2_VAE.pth`, `halo=4`)

| Metric | Baseline Wan2.2 | B2 Layout | B2 + Whole-Graph (This Commit) | Total Delta |
| :--- | ---: | ---: | ---: | ---: |
| **Isolated Decode Mean** | ~250.0 ms | 187.5 ms | **131.4 ms** | **-47.5%** |
| **End-to-end (4-GPU FP8 + Wan2.2 `halo=4`)** | — | — | **387.8 / 382.4 ms** (VAE 123.5 ms) | **+112.2 ms headroom** |
| **Net Peak VRAM/GPU** | — | — | **60.6 GiB** | On par with LightVAE |
| **Quality Fidelity** | Reference | — | **58.85 dB** (vs FP32, algorithmically lossless) | Full HD detail restored |

- **Added switches**: YAML `video_vae.decoder: light | wan22`, `video_vae.optimization: baseline | compile_steady_temporal_channels_last`.

---

## Commit 8: Balanced `halo=3` Sharding for Full Wan2.2 & Realtime Summary — [Final 4-GPU HD Realtime + BF16 Full-VAE Mean Realtime]

> [!IMPORTANT]
> **Milestone: Final 4-GPU HD Realtime (`+123–131 ms` Margin) & 4-GPU BF16 Full-VAE Mean Realtime**  
> - **4-GPU FP8 + Full Wan2.2 (`halo=3`)**: **`368.5–377.0 ms`** mean (`378.0 ms` P90, **1.33–1.36× realtime**) — recommended default balancing peak visual detail and generous latency headroom;  
> - **4-GPU BF16 MLP + Full Wan2.2 (`halo=3`, CPU text)**: **`487.8 ms`** mean (`493.5 ms` P90, `+12.2 ms` headroom), crossing the 500 ms mean realtime threshold without FP8 quantization.

### Design & Rationale
- In distributed spatial decoding, `halo` sets the latent overlap rows decoded per rank. At `1376 px` height (86 latent rows across 4 GPUs), `halo=4` produces uneven shard heights (`[25, 28, 28, 25]`).
- Lowering the default `decode_halo` to **3** balances all 4 ranks to exactly **`[26, 26, 26, 26]`**, cutting decode latency and saving ~**1.25 GiB** reserved decoder VRAM. `VIDU_WAN22_DECODE_HALO=4` restores `halo=4` anytime, and Front's compile-cache fingerprint tracks `halo` without invalidating Backbone caches.

### Measured Results (4 × SM90, Full `Wan2.2_VAE.pth`, `halo=3`)

| Metric | `halo=4` (Commit 7) | `halo=3` (Commit 8) | Delta |
| :--- | ---: | ---: | :--- |
| **Isolated / Pipeline Decode** | 131.4 ms / 123.5 ms | **122.3 ms / 115.0–117.5 ms** | **-8 to -9 ms (-51%–53% vs baseline)** |
| **End-to-end 4-GPU FP8 Mean / P90** | 387.8 / 382.4 ms | **368.5–377.0 / 378.0 ms** | **+123–131 ms headroom (1.33–1.36× realtime)** |
| **Net Peak VRAM/GPU** | 60.6 GiB | **59.8 GiB** | -0.7 GiB |
| **Seam Quality (`halo=3` vs `halo=4`)** | Reference | **56.76 dB / SSIM 0.99905** | ±16 px seam 53.02 dB, 0.06 gray-level step, imperceptible |

- **Additional Full Wan2.2 (`halo=3`) boundary checks**:
  - **4-GPU BF16 MLP + Full Wan2.2 `halo=3`** *(CPU text encoding)*: Backbone `157.6 ms` + Refiner `182.4 ms` + VAE `117.2 ms` + Other `30.6 ms` = **`487.8 ms`** (P90 `493.5 ms`, `59.9 GiB`/GPU — meets mean realtime).
  - **2-GPU FP8 + Full Wan2.2 `halo=3`** *(CPU text encoding)*: VAE `272.3 ms`, Total **`684.0 ms`** (not realtime — use `LightVAE` for 2-GPU realtime).
- **Added config**: [avatar_mini_serial4_fp8_wan22.yaml](../configs/engine/avatar_mini_serial4_fp8_wan22.yaml); Env `VIDU_WAN22_DECODE_HALO` (default `3`, set `4` to restore).

---

## Commit 9: Static Avatar KV Slots (`avatar_fast_kv`) & Steady 3-Step CUDA Graph (`avatar_cuda_graph`) for Mini Backbone

### Design & Rationale
1. **Static contiguous KV slots (`transformer.avatar_fast_kv: true`)**: Before the 3-step denoising loop, assemble reference, rolling video history (rotated in place with `r_embed` bias via `apply_rotary(..., add_bias=, out=)`), audio, and caption K/V into per-layer reusable buffers `_avatar_static_kv_bufs`. Inside each denoising step, a zero-graph-break custom op `vidu::avatar_slot_attention` overwrites only the current-chunk slice, eliminating 72 per-chunk history `torch.cat` calls and 48 redundant history RoPE recomputations for both BF16 and FP8 Mini backbones.
2. **Dynamic prompts & single-entry 3-step CUDA Graph (`transformer.avatar_cuda_graph: true`)**: Marks dim 0 of prepared K/V buffers dynamic (`prefix_len + 1 .. prefix_len + max_caption`) for zero-recompile live prompt switching, and captures the full 3-step denoising loop into one CUDA Graph once the rolling window is full. Keeps only one active graph entry, synchronizing and releasing the previous graph cleanly on prompt-length reallocation, `reset()`, or `release()`.

### Measured Results (SM90, Avatar Mini FP8 + FA3 + `torch.compile(max-autotune-no-cudagraphs)`)

| Backbone Mode | 4-GPU Mean / P90 (ms) | 4-GPU Delta (Speedup) | 2-GPU Mean / P90 (ms) | 2-GPU Delta (Speedup) | Fidelity (`cos_sim`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Baseline (no `avatar_fast_kv`)** | 122.41 / 123.33 | Baseline | 189.88 / 196.20 | Baseline | Reference |
| `avatar_fast_kv: true` (no graph) | 115.21 / 116.99 | `-7.20 ms` (`1.062×`) | 174.33 / 174.69 | `-15.55 ms` (`1.089×`) | `0.9994` |
| **`avatar_fast_kv + avatar_cuda_graph`** | **112.22 / 112.73** | **`-10.19 ms` (`-8.3%` / `1.091×`)** | **172.74 / 173.39** | **`-17.14 ms` (`-9.0%` / `1.099×`)** | **`0.9994` (lossless)** |

- **Quality**: Algorithmically lossless (`cos ≥ 0.9994` across steady chunks, live prompt switches, and session resets).
- **Added switches**: YAML `transformer.avatar_fast_kv` (default `false`) and `transformer.avatar_cuda_graph` (default `false`, requires `avatar_fast_kv`); enabled in `avatar_mini_serial4_fp8_wan22.yaml`, `avatar_mini_serial4_fp8.yaml`, and `avatar_mini_serial2_fp8.yaml`.

---

## Commit 10: Wan2.2 / LightVAE Triton Fast Path & Stateful Steady `T=3` CUDA Graph — [4-GPU HD Lossless at 348.5 ms]

> [!IMPORTANT]
> **Milestone: 4-GPU Full Wan2.2 HD Realtime Drops to `348.48 ms` (`+151.5 ms` Headroom, `1.44×` Realtime, Pure Lossless)**  
> Combining Commit 9 (`avatar_fast_kv + avatar_cuda_graph`) with `fastpath_graph` reduces 4-GPU HD end-to-end latency from `368.5–377.0 ms` to **`348.48 ms`** mean (`347.46 ms` median, `353.18 ms` P90) with zero additional quality loss, while slashing VAE warmup from `31–96 s` to **`< 1.2 s`**.

### Design & Rationale
1. **Six `channels_last_3d` / `NHWC` Triton kernels (`engine/video_vae/wvae/wan_fastpath.py`)**:
   - Fuse `RMS_norm + SiLU + causal history concat/zero-pad + next 2-frame cache write` (and upstream `conv1.bias`) into a single kernel (`norm_act_cat_time_cl`);
   - Fuse `conv2.bias + shortcut.bias + residual` (`add_bias_residual_cl`), bandwidth-bound 2× nearest upsampling (`upsample2x_nhwc`), and bit-exact `DupUp3D` residual add + upsampler bias (`dup_up3d_add_cl`), using zero-copy `as_strided` transitions between `channels_last_3d` and `NHWC`.
2. **Stateful steady `T=3` CUDA Graph (`fastpath_graph`)**:
   - Tracks only the active causal cache slots (`count_conv3d(decoder)` minus the two `1×1×1` `ResidualBlock.shortcut` convs that never write `feat_cache`, i.e., 32 active slots out of 34), avoiding false negatives from the two trailing `None` entries;
   - Reuses the captured graph across sessions and wires `WVAEProcessor.sleep()` / `release()` to release graph state safely and `resume()` to restore channels-last weight layouts.

### Measured Results (SM90, `768×1376`, 12 frames = 500 ms realtime budget)

| Decoder & Layout | Compiled Baseline (Mean / Warmup) | **`fastpath_graph` (Mean / Warmup)** | Delta (Speedup) | Fidelity |
| :--- | ---: | ---: | ---: | :---: |
| **4-GPU Full Wan2.2 (`halo=3`)** | 121.65 ms / 39.6 s | **107.02 ms / 0.7 s** | **`-14.63 ms` (`1.137×`)** | Lossless (`cos ≥ 0.998`) |
| **2-GPU LightVAE** | 23.45 ms / 33.6 s | **18.19 ms / 0.12 s** | **`-5.26 ms` (`1.289×`)** | Lossless (`cos ≥ 0.998`) |
| **4-GPU HD End-to-End (C9 + C10, lossless)** | 368.5–377.0 ms | **348.48 ms** (med 347.46 / P90 353.18) | **`+151.5 ms` headroom (1.44× realtime)** | Backbone `114.8` + Refiner `98.8` + VAE `107.0` + Other `27.9` |

- **Added switches**: YAML `video_vae.optimization` and `lightvae.optimization` add `fastpath_eager` and `fastpath_graph` (engine default remains `baseline`); enabled as `fastpath_graph` in `avatar_mini_serial4_fp8_wan22.yaml`, `avatar_mini_serial4_fp8.yaml`, and `avatar_mini_serial2_fp8.yaml`.

---

## Commit 11: Minimal Refiner-Only Per-Head FP8 FlashAttention-3 — [2-GPU Realtime at 386.2 ms]

> [!IMPORTANT]
> **Milestone: 2-GPU `serial2` Realtime Drops to `386.17 ms` (`+113.8 ms` Headroom, `1.30×` Realtime)**  
> Stacking minimal per-head FP8 FA3 on the 2-GPU Refiner on top of Commits 9–10 expands 2-GPU realtime headroom from `+32.2 ms` to **`+113.8 ms`** (mean `386.17 ms`, median `385.42 ms`, P90 `387.13 ms`), while keeping 4-GPU HD configs pure lossless and maintaining **39.35 dB PSNR / 0.9914 SSIM** on 12 s real-video evaluation.

### Design & Rationale
- **Refiner-only scoping**: Backbone sequences are short and see negligible speedup from FP8 attention, whereas Refiner (`16,539 tokens`) gains substantially on Hopper SM90.
- **Minimal zero-graph-break integration (`engine/transformer/triton_ops/fa3_quantize.py`)**: Two-pass Triton `quantize_per_head` dynamically quantizes Q/K/V to E4M3 FP8 and invokes standard FA3 (`splits=1`, no Hadamard kernel or custom splits FA3 wheel needed) inside `@torch.library.custom_op("vidu::fa3_fp8_fast_nhd")` with `register_fake`, maintaining `graph_breaks={}` under `torch.compile(max-autotune-no-cudagraphs)` and native Refiner CUDA Graphs.
- **Quality trade-off**: Across 12 s (289 frames / 24 closed-loop chunks) real-video evaluation against BF16 FA3, Hadamard rotation added only `+0.15 dB` over per-head FP8 (`39.50` vs `39.35 dB`), so the minimalist zero-dependency path was chosen.

### Measured Results (2 × SM90, `serial2`, Mini FP8 + FA3 + LightVAE `fastpath_graph`)

| Metric (Steady chunks 8..23) | Prior 2-GPU Baseline (C5) | **C9 + C10 + C11 (This Commit)** | Delta |
| :--- | ---: | ---: | ---: |
| **Backbone (3 steps, Opt 3b)** | 193.6 ms | **173.55 ms** (med 173.13) | **`-20.1 ms`** |
| **Refiner (1 step, minimal FP8 FA3)** | 185.0 ms | **167.31 ms** (med 167.42) | **`-17.7 ms`** |
| **LightVAE (`fastpath_graph`)** | 60.3 ms *(old baseline)* | **18.19 ms** (med 18.19) | **`-42.1 ms`** *(`-5.26 ms` vs B2 baseline)* |
| **Other fixed pipeline overhead** | 28.9 ms | **27.11 ms** | — |
| **Total Mean / Median / P90** | 467.8 / — / 472.7 ms | **386.17 / 385.42 / 387.13 ms** | **`-81.6 ms` (`+113.8 ms` headroom, `1.30×` realtime)** |
| **Quality (12 s closed-loop vs BF16 FA3)** | Reference | **39.35 dB PSNR / 0.9914 SSIM** | Visually near-indistinguishable |

- **Added switch**: YAML `refiner.fp8_attention` (default `false`, requires `VIDU_ATTENTION_BACKEND=fa3`); enabled only in `avatar_mini_serial2_fp8.yaml`, while 4-GPU configs remain `false` (lossless).

---

## Commit 12: Fixed-Capacity Static KV + FA3 `cache_seqlens` & Cross-Session Graph Reuse — [Zero Recaptures Across Live Variable-Length Prompts]

> [!IMPORTANT]
> **Eliminates Backbone CUDA Graph recapture spikes on frequent live prompt switches (blink / VAD / action updates) and cross-session `ch=6` restarts**  
> Upgrades Commit 9's tight static KV buffers to **fixed-capacity buffers + a 1-element GPU `int32` tensor `valid_kv_len` + FA3 `flash_attn_with_kvcache(..., cache_seqlens=valid_kv_len)`**, while preserving the captured steady-state graph across `reset()`:
> - **2-GPU `serial2`**: Post-reset `ch=6` drops from **`1,121.5 ms` to `393.6 ms` (`-727.9 ms`)**; 6 consecutive different-length prompt switches (`481–614` tokens) run with **`1` total capture (`0` recaptures)** at **`414.8–419.4 ms`/chunk** (steady median `390.9 ms`).
> - **4-GPU `serial4` (Full Wan2.2)**: Post-reset `ch=6` drops from **`585.6 ms` to `348.5 ms` (`-237.1 ms`)**; 6 consecutive different-length switches run with **`1` total capture (`0` recaptures)** at **`373.8–416.7 ms`/chunk** (steady median **`350.8 ms`** / P90 `354.2 ms`).

### Design & Rationale
1. **Fixed-capacity static KV + hardware `cache_seqlens`**: At steady `full_window`, pre-allocates `_avatar_static_kv_bufs` with an initial `1024`-token caption capacity (growing by powers of two only if a prompt exceeds capacity, synchronizing and retiring the old graph first). Each chunk overwrites the active caption slice in place and updates `_avatar_valid_kv_len.fill_(valid_len)`. `vidu::avatar_slot_attention` invokes `flash_attn_with_kvcache(..., cache_seqlens=valid_kv_len, causal=False, num_splits=1)`, attending strictly over `[0 : valid_kv_len]` — bit-exact (`max_abs_diff = 0.0`) even when unused tail slots are poisoned with `NaN`.
2. **Cross-session graph persistence**: Pre-steady chunks (`ch=0..5`) use transient buffers so they never clobber the persistent steady-state KV buffers; `reset()` clears only per-session state while keeping the static buffers and captured graph alive until `release()` (matching `ViduS3DenseRefiner` and `Wan2.2 fastpath_graph`).
3. **Automatic fallback for slim FA3 builds**: `fa3_supports_varlen()` inspects `flash_attn_config` (`FLASHATTENTION_DISABLE_VARLEN`) and falls back transparently to the tight-allocation path on wheels built without varlen support. Build FA3 with `FLASH_ATTENTION_DISABLE_VARLEN=FALSE` to activate the zero-recapture path.

### Measured Results (SM90 Full 24-Layer Service, 3 Sessions / 76 Chunks + 12 Multi-Length Prompt Switches)

| Layout (Full 24-Layer, 6 Caption Lengths `481–614`) | Post-Reset `ch=6` (Old → New) | 6 Consecutive Switch Chunks | Steady Median / P90 | Total Captures (Recaptures) | Fidelity (NaN-Tail Test) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **2-GPU `serial2` (LightVAE + Refiner FP8)** | `1,121.5 →` **`393.6 ms`** | **`414.8–419.4 ms`** | **`390.9 / 397.5 ms`** | **`1` (`0` recaptures)** | **`max_abs_diff = 0.0`** |
| **4-GPU `serial4` (Full Wan2.2 `halo=3`)** | `585.6 →` **`348.5 ms`** | **`373.8–416.7 ms`** | **`350.8 / 354.2 ms`** | **`1` (`0` recaptures)** | **`max_abs_diff = 0.0`** |

- **Pure CUDA Graph replay attention delta (72 calls = 24 layers × 3 steps vs tight `flash_attn_func`)**: **`+0.194 ms/chunk`** on 2-GPU (`H=16`), **`+0.442 ms/chunk`** on 4-GPU (`H=8`).

---

## Realtime-Capable Deployment Matrix (H200 / SM90)

| Recommended Use | Model | GPUs | Precision | Decoder | Total Mean / P90 | Headroom | Net VRAM/GPU | Quality Profile | Config |
| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Best Quality + Speed** | Mini | **4** | FP8 | **Full Wan2.2 (`halo=3`, `fastpath_graph`)** | **348.5 / 353.2 ms** | **+151.5 ms** | 59.8 GiB | Sharp HD detail (pure lossless C9+C10) | `avatar_mini_serial4_fp8_wan22.yaml` |
| Conservative Seam Margin | Mini | **4** | FP8 | Full Wan2.2 (`halo=4`) | **387.8 / 382.4 ms** | +112.2 ms | 60.6 GiB | Visually identical to `halo=3` | Same + `VIDU_WAN22_DECODE_HALO=4` |
| 4-GPU Pure BF16 HD | Mini | **4** | BF16 MLP | Full Wan2.2 (`halo=3`) | **487.8 / 493.5 ms** | +12.2 ms | 59.9 GiB | No FP8 + Full VAE *(CPU text)* | Disable `fp8_video` |
| Lowest Latency | Mini | **4** | FP8 | LightVAE | **292.1 / 296.1 ms** | **+207.9 ms** | 61.6 GiB | 1.71× realtime, softer fine detail | `avatar_mini_serial4_fp8.yaml` |
| 4-GPU BF16 Safe Margin | Mini | **4** | BF16 MLP | LightVAE | **403.1 / 415.0 ms** | +96.9 ms | 61.3 GiB | No FP8 loss | `avatar_mini_serial4.yaml` *(C2–C4 on)* |
| **Minimum GPUs (2-GPU)** | Mini | **2** | FP8 + Refiner FP8 Attn | LightVAE (`fastpath_graph`) | **386.2 / 387.1 ms** | **+113.8 ms** | 62.6 GiB | 2-GPU `1.30×` realtime (39.35 dB PSNR) | `avatar_mini_serial2_fp8.yaml` |
| **Flagship Pro Model** | Pro (MoE) | **4** | FP8 | LightVAE | **471.3 / 475.4 ms** | +28.7 ms | 67.0 GiB | 29-layer MoE backbone | `avatar_pro_serial4_fp8.yaml` |

---

## Configuration & Environment Variable Quick Reference

| Type | Name | Default / Values | Purpose | Commit |
| :--- | :--- | :--- | :--- | :---: |
| Env | `VIDU_ATTENTION_BACKEND` | `sage` *(default)* / `fa3` | Enable Hopper SM90 FlashAttention-3 | C2 |
| Env | `VIDU_COMPILE_CACHE` | `1` *(default)* / `0` | Persist role-isolated compile snapshots | C4 |
| Env | `VIDU_COMPILE_ARTIFACT_DIR` | `~/.cache/vidu-s3/torch-compile-artifacts` | Snapshot directory | C4 |
| Env | `NCCL_GRAPH_REGISTER` | Auto `0` on `< 2.32.3` | Prevent NCCL / Refiner CUDA Graph IPC errors | C4 |
| Env | `VIDU_WAN22_DECODE_HALO` | `3` *(default)* / `4` | Set Wan2.2 spatial decode overlap in latent rows | C8 |
| YAML | `shared_gpus` / `serial_stages` | `false` / `true` | Enable 4-GPU / 2-GPU shared serial execution | C1 |
| YAML | `transformer.bf16_mlps` / `refiner.bf16_mlps` | `false` / `true` | Dequantize INT8 MLPs to BF16 at load time | C2 |
| YAML | `transformer.cache_caption` | `false` / `true` | Cache 24-layer caption projections across chunks | C2 |
| YAML | `lightvae.optimization` | `baseline` / `compile_temporal_channels_last` / `fastpath_eager` / `fastpath_graph` | LightVAE temporal batching, steady compile, or Triton fast path + CUDA Graph | C3 / C10 |
| YAML | `transformer.compile_model` / `refiner.compile_model` | `false` / `true` | Compile steady DiT & Refiner | C4 / C6 |
| YAML | `transformer.fp8_video` / `refiner.fp8_video` | `false` / `true` | Enable native E4M3 FP8 video projections (incl. Pro MoE) | C5 / C6 |
| YAML | `video_vae.decoder` / `video_vae.optimization` | `light` or `wan22` / `compile_steady_temporal_channels_last` / `fastpath_eager` / `fastpath_graph` | Select and accelerate full Wan2.2 decoder | C7 / C10 |
| YAML | `transformer.avatar_fast_kv` / `transformer.avatar_cuda_graph` | `false` / `true` | Enable static Avatar KV slots and 3-step steady CUDA Graph on Mini backbone | C9 |
| YAML | `refiner.fp8_attention` | `false` / `true` | Enable minimal Refiner-only per-head FP8 FA3 attention (requires `fa3`) | C11 |

### Quick Launch (Recommended: 4-GPU FP8 + Full Wan2.2 HD Realtime)

```bash
VIDU_ATTENTION_BACKEND=fa3 python -m engine.apps.video_server   --config configs/engine/avatar_mini_serial4_fp8_wan22.yaml
```
*(Prefix with `VIDU_WAN22_DECODE_HALO=4` to restore `halo=4`.)*
