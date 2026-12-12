# Vidu-S3 H200 / SM90 实时推理性能优化记录

[English Version](h200_optimization_en.md)

## 背景与目标

官方 Vidu-S3 的实时流式推理方案面向 **8 张消费级/中小显存显卡**设计：通过 **4+4 拆分流水线**（Backbone 独占 4 卡，Refiner + VAE + T5Gemma 独占另外 4 卡）、分组 INT8 量化、SageAttention 以及 75% 剪枝的 `LightVAE` 将单块延迟压进实时预算。

本系列优化面向 **NVIDIA H200 / SM90（140 GiB HBM3e + 高速 NVLink + 原生 Hopper FP8 / FA3）**，目标是在 **4 卡甚至 2 卡**上跑通高质量、可复现的实时流式推理：
- **实时预算**：Avatar 流式输出 `768 × 1376 @ 24 FPS`，稳态每 chunk 生成 12 帧（0.5 s），要求整块端到端耗时 **< 500 ms**。
- **核心思路**：充分利用 H200 的大显存与 Hopper 算力，先通过架构与算子优化打穿 **4 卡 BF16 / 2 卡 FP8 实时**，再恢复原版全容量 `Wan2.2_VAE.pth` 拿回高清画质并实现 **4 卡全容量 VAE 实时**。

### 测试环境与统一口径

- **硬件**：4 × NVIDIA L20X SM90（H200 级架构，每卡 143.7 GiB HBM3e，NV18 NVLink，驱动 `550.127.08`）。
- **软件**：Python 3.14.10、PyTorch 2.11.0+cu130、Triton 3.6.0、NCCL 2.28.9、FlashAttention-3。
- **任务**：Avatar Mini（Backbone 3 步 `384×688` → Refiner 1 步 `768×1376`）及 Pro（29 层 MoE Backbone + Refiner）。
- **计时口径**：在 rank 0 用单调时钟统计稳态 chunk（跳过预热与首次编译），包含音频特征、Backbone、Refiner、VAE 解码、跨进程通信与末帧反馈编码，不含 H.264 编码与网络播放。

---

## 原版推理实现与 4 卡基线实测

官方默认配置（`configs/engine/avatar_mini_infer.yaml`）的核心推理特征：
1. **并行策略**：8 卡 4+4 独立分组流水线并行；直接缩减到 4 卡时，传统拆分方式为 **2+2（`split2x2`）**。
2. **计算与注意力**：量化版权重采用分组 INT8（`Int8Linear`，每步动态量化激活 + Triton INT8 GEMM），默认 SageAttention，未启用 `torch.compile` 与静态提示词缓存。
3. **视频解码**：默认采用 75% 通道剪枝的 `LightVAE`（按时间步逐帧循环解码），以牺牲部分高频细节换取低解码耗时。

在 **4 × SM90 上直接跑原版 2+2 拆分** 的基线实测如下：

| 基线配置 | 并行策略 | 精度 | 解码器 | Backbone (3 步) | Refiner (1 步) | VAE 解码 | 整块瓶颈 | 单卡净显存 | 4 卡实时 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Base-A** | `split2x2` (2+2) | INT8 | LightVAE | 443.5 ms | **542.0 ms** | 55.1 ms | **> 542 ms** | ~35 GiB | 否 |
| **Base-B** | `split2x2` (2+2) | INT8 | 原版 Wan2.2 | 443.5 ms | **542.0 ms** | ~250.0 ms | **> 792 ms** | ~38 GiB | 否 |

> **关键瓶颈**：2 卡 Refiner 单独就需要 **542.0 ms**，已超过 500 ms 实时上限——即使做流水线重叠也绝对无法实时；而 140 GiB H200 显存远未用满，真正缺的是单阶段算力并发度。

---

## Commit 1：4 卡 / 2 卡共享串行并行策略（`split2x2` → `serial4` / `serial2`）

### 思路与原理
- 140 GiB H200 单卡足以同时常驻 Backbone + Refiner + VAE + T5Gemma 全套权重，不再需要为迁就显存做 2+2 拆卡。
- 改为 **同组共享串行（`shared_gpus: true` + `serial_stages: true`）**：Backbone 与 Refiner 共享全部 4 卡（`serial4`）或 2 卡（`serial2`），每个 chunk 内按 `Backbone → CUDA 同步 + Gloo barrier → Refiner → VAE → 反馈编码` 严格串行，消除跨阶段显存与算力争抢。
- 向下兼容 2 卡 `serial2`：将 `T5GemmaTextEncoder` 扩展支持 PP2（`pipeline_parallel_size: 2`），移除 `front.py` 中硬编码的 4 卡假设，并在 `Wan2_2_VAE` 中开放 `single_image_encode_max_pixels`（含 OOM 自动回退分块）避免 2 卡单帧反馈编码退化为慢速分块路径。

### 实测数据（4 × SM90，原版 INT8 权重）

| 指标 | Base-A (`split2x2`) | Commit 1 (`serial4`) | 变化 |
| :--- | ---: | ---: | ---: |
| **Backbone (3 步)** | 443.5 ms | **276.2 ms** | **-37.7%** |
| **Refiner (1 步)** | 542.0 ms | **272.3 ms** | **-49.8%** |
| **整块估计（配 LightVAE / Wan2.2）** | > 542 / > 792 ms | ≈ 632 / ≈ 827 ms | 打穿 Refiner 500 ms 硬墙 |
| **画质损失** | — | **0（计算完全等价）** | 无损 |
| **能否实时（4 卡 / 2 卡）** | 否 / 否 | 否 / 否 | 为后续优化打开空间 |

- **新增配置**：[avatar_mini_serial4.yaml](../configs/engine/avatar_mini_serial4.yaml)、[avatar_mini_serial2.yaml](../configs/engine/avatar_mini_serial2.yaml)（YAML：`shared_gpus`、`serial_stages`、`split_gpus`、`text_encoder.pipeline_parallel_size`、`lightvae.single_image_encode_max_pixels`）。

---

## Commit 2：BF16 MLP 反量化 + FlashAttention-3 + 静态提示词缓存

### 思路与原理
1. **BF16 MLP 反量化（`bf16_mlps: true`）**：官方 Mini INT8 MLP 每步都要动态量化激活并走 Triton 分组 GEMM。H200 显存充裕，加载时一次性将 MLP 权重反量化为 BF16 `nn.Linear`，直走 cuBLAS BF16 Tensor Core，省掉动态量化与小 tile 调度开销。
2. **Hopper FlashAttention-3（`VIDU_ATTENTION_BACKEND=fa3`）**：替换 SageAttention，直接调用 SM90 原生 FA3，在 BF16 精度下兼具高吞吐与数值保真。
3. **跨 Chunk 静态提示词缓存（`cache_caption: true`）**：流式生成中 prompt 不变时，24 层文本分支的 QKV、注意力输出与 MLP 输出完全不变，跨 chunk 直接复用，prompt 变更或 `reset()` 时自动失效。

### 实测数据（4 × SM90，`serial4`，未编译）

| 模块 | Commit 1 (`serial4` INT8) | Commit 2 (`BF16 MLP + FA3 + cache_caption`) | 降幅 |
| :--- | ---: | ---: | ---: |
| **Backbone (3 步)** | 276.2 ms | **181.4 ms** | **-34.3%** |
| **Refiner (1 步)** | 272.3 ms | **217.7 ms** | **-20.0%** |
| **整块估计（配未优化 LightVAE）** | ≈ 632 ms | **≈ 481 ms** | 进入 500 ms 边缘 |
| **画质损失** | — | **算法无损（> 60 dB，`cache_caption` 逐位一致）** | 无损 |

- **新增开关**：环境变量 `VIDU_ATTENTION_BACKEND=fa3`；YAML：`transformer.bf16_mlps`、`refiner.bf16_mlps`、`transformer.cache_caption`。

---

## Commit 3：`LightVAE` 流式解码加速（时间批处理 + `channels_last_3d` + `torch.compile`）——【首次达成 4 卡 BF16 实时】

> [!IMPORTANT]
> **里程碑：首次跨过 4 卡实时门槛（Mini BF16 + LightVAE）**  
> 端到端稳态均值 **`461.6 ms`**（P90 `467.8 ms`，84/84 块严格 `< 500 ms`，余量 `+38.4 ms`），在不引入 FP8 量化的前提下首次在 4 张 H200 上实现稳定实时流式推理。

### 思路与原理
- 原版 `decode_streaming_chunk` 在稳态块（3 个 latent 时间步）仍用 Python 循环逐帧调用 3 次解码器。
- 新增 `lightvae.optimization: compile_temporal_channels_last`，合并三项优化：① 稳态 3 个时间步一次性批处理送入解码器，减少 3× 调度与缓存读写；② 所有 `Conv3d` 权重预转为 `channels_last_3d`（NDHWC）并启用 cuDNN benchmark；③ 使用 `torch.compile(mode="default")` 融合算子。

### 实测数据（4 × SM90）

| 阶段 / 配置 | 耗时（均值 / P90） | 相对原版 LightVAE 降幅 | 说明 |
| :--- | ---: | ---: | :--- |
| 单模块：原版 `LightVAE` (`baseline`) | 55.05 / 54.94 ms | 基线 | — |
| 单模块：`temporal_channels_last` | 41.15 / 41.69 ms | -25.2% | 去 Python 循环 + NHWC |
| 单模块：**`compile_temporal_channels_last`** | **34.66 / 34.51 ms** | **-37.0%** | 再叠加 Inductor 融合 |
| **端到端（4 卡 BF16 + LightVAE，未编 DiT）** | **461.6 / 467.8 ms** | **84/84 块 < 500 ms** | VAE 36.1 ms，单卡净峰值 **62.0 GiB** |

- **画质损失**：相对未编译 LightVAE PSNR **62.74 dB**（算法无损）。
- **新增开关**：YAML `lightvae.optimization: baseline | temporal_channels_last | compile_temporal_channels_last`。

---

## Commit 4：DiT 稳态编译、分角色缓存、NCCL 护栏与动态提示词——【4 卡 BF16 充裕实时】

> [!IMPORTANT]
> **里程碑：4 卡 BF16 实时安全余量突破 ~100 ms（Mini BF16 + LightVAE）**  
> 端到端均值压至 **`403.1 ms`**（P90 `415.0 ms`，84/84 块 `< 500 ms`，余量 **`+96.9 ms`**），兼顾 BF16 无损精度与动态 prompt 在线切换零重编译。

### 思路与原理
1. **稳态编译**：Backbone 等滚动 KV 窗口填满后再触发 `torch.compile`（默认 `max-autotune-no-cudagraphs`）；Refiner 先编译预热再捕获原生 CUDA Graph。
2. **动态提示词零重编译**：将各层 caption KV 序列长度标记为动态维（`2 .. max_len`），实测提示词在 19–530 token 间在线切换时 100% 复用已有计算图，零重编。
3. **分角色持久化缓存（`compile_cache.py`）**：按角色与 rank 持久化编译产物；Backbone 仅对 Transformer 源码取指纹，Front 额外纳入 VAE 源码，避免改 VAE 牵连 Backbone 重编。
4. **NCCL 兼容护栏（`nccl_compat.py`）**：对 NCCL `< 2.32.3` 自动设置 `NCCL_GRAPH_REGISTER=0`，规避 CUDA Graph IPC 映射异常。

### 实测数据（4 × SM90，`serial4`，BF16 MLP + LightVAE）

| 模块 | Commit 3（未编 DiT） | Commit 4（稳态编译） | 变化 |
| :--- | ---: | ---: | ---: |
| **Backbone (3 步)** | 181.4 ms | **156.7 ms** | **-13.6%** |
| **Refiner (1 步)** | 217.7 ms | **181.9 ms** | **-16.4%** |
| **LightVAE / Other** | 36.1 / 26.5 ms | 36.5 / 27.9 ms | — |
| **整块均值 / P90** | 461.6 / 467.8 ms | **403.1 / 415.0 ms** | **-12.7%（+96.9 ms 余量，84/84 达标）** |
| **单卡净显存峰值** | 62.0 GiB | **61.3 GiB** | 持平略降 |

- **画质损失**：算法无损，保留 BF16 计算精度。
- **新增开关**：YAML `transformer.compile_model` / `refiner.compile_model` / `compile_mode`；环境变量 `VIDU_COMPILE_CACHE`、`VIDU_COMPILE_ARTIFACT_DIR`、`NCCL_GRAPH_REGISTER`。

---

## Commit 5：Avatar Mini 原生 FP8 视频投影——【首次达成 2 卡实时】

> [!IMPORTANT]
> **里程碑：首次跨过 2 卡实时门槛（Mini FP8 + LightVAE）**  
> - **2 卡 `serial2` 实时**：端到端 **`467.8 ms`**（P90 `472.7 ms`，168/168 块 `< 500 ms`，**1.07× 实时**），仅需 2 张 H200 即可稳定实时推理；  
> - **4 卡 `serial4` 极致低延迟**：端到端压至 **`292.1 ms`**（P90 `296.1 ms`，**1.71× 实时**，余量 **`+207.9 ms`**），为恢复原版全容量 Wan2.2 VAE 腾出充足预算。

### 思路与原理
- 在 Hopper SM90 上启用原生 E4M3 FP8 Tensor Core（`FP8VideoLinear`），采用 **按输出通道权重量化 + Triton 按 token 激活量化 → BF16 输出**。
- **选择性量化保画质**：仅转换视频分支的 MLP 与自注意力 `x_qkv`、`x_proj`；音频、文本与调制层保持原精度，避免全量 FP8 导致的明显画质退化。

### 实测数据（SM90，Mini FP8 + FA3 + 编译 + LightVAE）

| 布局 | Backbone | Refiner | LightVAE | Other | 整块均值 / P90 | 达标块数 | 实时倍率 | 单卡净峰值 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **4 卡 `serial4`** | 128.9 ms | 98.5 ms | 36.7 ms | 28.1 ms | **292.1 / 296.1 ms** | 84/84 | **1.71×** | 61.6 GiB |
| **2 卡 `serial2`** | 193.6 ms | 185.0 ms | 60.3 ms | 28.9 ms | **467.8 / 472.7 ms** | 168/168 | **1.07×** | 62.6 GiB |

- **画质损失**：同用原版 Wan2.2 解码器对比 BF16（145 帧），平均 **PSNR 38.61 dB、SSIM 0.9828**，人物发丝与衣物质感保持锐利。
- **新增配置**：[avatar_mini_serial4_fp8.yaml](../configs/engine/avatar_mini_serial4_fp8.yaml)、[avatar_mini_serial2_fp8.yaml](../configs/engine/avatar_mini_serial2_fp8.yaml)（YAML：`transformer.fp8_video`、`refiner.fp8_video`）。

---

## Commit 6：Avatar Pro 原生 FP8 MoE 与稳态块级编译——【首次达成 Pro 4 卡实时】

> [!IMPORTANT]
> **里程碑：首次跨过 Avatar Pro（29 层 MoE）4 卡实时门槛**  
> 4 卡 `serial4` 端到端 **`471.3 ms`**（P90 `475.4 ms`，168/168 块 `< 500 ms`，**1.06× 实时**，余量 `+28.7 ms`），让大模型 Pro 版本首次在 4 张 H200 上实现稳定实时推理。

### 思路与原理
- 基于官方 Pro BF16 权重（29 层、256 专家 MoE），将视频注意力、共享 MLP 及 MoE 专家矩阵转为原生 E4M3 FP8（`FP8GroupedVideoLinear`，按专家和输出通道缩放，Triton 分组 FP8 GEMM 保持原路由顺序）；路由器、音频与文本路径保持原精度。
- 滚动窗口与条件缓存稳定后，按 Transformer 块开启稳态编译，兼顾编译速度与算子融合收益。

### 实测数据（4 × SM90，`serial4`，Pro FP8 + FA3 + 块级编译 + LightVAE）

| 模块 | Backbone (MoE) | Refiner | LightVAE | Other | 整块均值 / P90 | 达标块数 | 实时倍率 | 单卡净峰值 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **4 卡 Pro FP8** | **305.3 ms** | 98.7 ms | 39.1 ms | 28.3 ms | **471.3 / 475.4 ms** | **168/168** | **1.06×** | **67.0 GiB** |

- *(Pro 仅支持 1 卡或 4 卡 TP，2 卡实时面向 Mini。)*
- **新增配置**：[avatar_pro_serial4_fp8.yaml](../configs/engine/avatar_pro_serial4_fp8.yaml)（YAML：`transformer.gemm_backend: bf16` + `transformer.fp8_video: true` + `transformer.compile_model: true`）。

---

## Commit 7：恢复原版 Wan2.2 VAE 高清解码与整图编译优化——【首次达成 4 卡原版 VAE 高清实时】

> [!IMPORTANT]
> **里程碑：首次在「原版全容量 Wan2.2 VAE」下跨过 4 卡高清实时门槛（`halo=4`）**  
> 4 卡 FP8 + 原版 `Wan2.2_VAE.pth` 端到端 **`387.8 ms`**（P90 `382.4 ms`，余量 **`+112.2 ms`**），无需再向剪枝 LightVAE 妥协画质即可稳定实时推理。

### 为什么要换回原版 Wan2.2 VAE？
- 原项目默认采用 75% 剪枝的 `LightVAE`，本质上是 **8 张消费卡环境下为了压进实时预算而做的画质妥协**。
- 在我们的同源对比实测中，**原版全容量 `Wan2.2_VAE.pth` 的实际观感明显更佳**：`LightVAE` 相对原版平均 PSNR 仅 **36.28 dB**（最差帧 **35.41 dB**），在发丝、针织毛衣纹理和麦克风网罩等高频区域存在明显涂抹感；而原版 VAE 细节锐利通透。
- 经过前面几步优化，4 卡 FP8 下 Backbone + Refiner 已压到 **~225 ms**，距离 500 ms 预算还有 ~275 ms 余量——完全有条件把原版 `Wan2.2_VAE.pth` 拿回来，并通过深度优化解码执行将其压进实时区间。

### 实现思路与原理
1. **B2 布局与时间批处理**：改用原生空间 padding、`channels_last_3d` 权重/激活、原生 BF16 最近邻上采样，以及稳态 3 时间步一次送入解码器。
2. **消除断图（49 碎图 → 2 整图）**：`Resample.forward` 中原有的 `feat_cache[idx] == "Rep"` 会让 Dynamo 因“张量与字符串比较”触发 `GB0208` 断图并击穿 `recompile_limit=8`，导致稳态解码退回 Eager。改为先判断 `isinstance(..., str)` 后，稳态解码合并为 **2 张整图**，无需调高 `recompile_limit`。
3. **修复编译期因果缓存显存膨胀（`_cache_tail`）**：TorchInductor 会将默认的 2 帧切片 `.clone()` 折叠为视图，导致缓存一直钉住整段 12 帧的底层大张量。显式克隆到紧凑内存布局后彻底释放多余显存。

### 实测数据（4 × SM90，原版 `Wan2.2_VAE.pth`，`halo=4`）

| 指标 | 原版 Wan2.2 未优化 | B2 布局优化 | B2 + 整图编译（本提交） | 累计变化 |
| :--- | ---: | ---: | ---: | ---: |
| **单模块解码均值** | ~250.0 ms | 187.5 ms | **131.4 ms** | **-47.5%** |
| **端到端（4 卡 FP8 + Wan2.2 `halo=4`）** | — | — | **387.8 / 382.4 ms**（VAE 123.5 ms） | **+112.2 ms 余量** |
| **整机单卡净显存峰值** | — | — | **60.6 GiB** | 与 LightVAE 持平 |
| **画质保真度** | 基准 | — | **58.85 dB**（相对 FP32，算法无损） | 完整恢复高清细节 |

- **新增开关**：YAML `video_vae.decoder: light | wan22`、`video_vae.optimization: baseline | compile_steady_temporal_channels_last`。
