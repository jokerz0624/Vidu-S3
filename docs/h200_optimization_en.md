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
