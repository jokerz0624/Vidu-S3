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
- 新增 `lightvae.optimization: compile_temporal_channels_last`，合并三项优化：① 稳态 3 个时间步一次性批处理送入解码器，减少 3× 调度与缓存读写；② 同步启用 B2 布局（`CausalConv3d` 原生空间 padding + `channels_last_3d` 权重/激活、原生 BF16 `Upsample`）与 cuDNN benchmark，消除稳态 `T=3` 满缓存后纯空间 `F.pad + channels_last_3d` 在 Inductor 下的 2 卡/4 卡非确定性数值漂移并进一步降耗时；③ 仅对稳态 `T=3` 路径（`_stream_steady_decoder`）启用 `torch.compile(mode="default")` 融合算子，首播及切参考图后的 `chunk 0`（`4×T=1` 缓存重置路径）在 4 卡与 2 卡下统一保留 Eager，避免首块 Inductor 数值色偏且稳态零掉速。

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

---

## Commit 8：Wan2.2 默认均衡切分（`halo=3`）与全配置实时总览——【4 卡高清实时最终形态 + BF16 原版 VAE 跨入实时线】

> [!IMPORTANT]
> **里程碑：4 卡高清实时余量推高至 `+123–131 ms`；4 卡纯 BF16 + 原版 Wan2.2 均值亦跨入实时门槛**  
> - **4 卡 FP8 + 原版 Wan2.2（`halo=3`）**：端到端 **`368.5–377.0 ms`**（P90 `378.0 ms`，**1.33–1.36× 实时**），画质与速度兼得的最佳推荐配置；  
> - **4 卡纯 BF16 MLP + 原版 Wan2.2（`halo=3`，CPU 文本）**：均值 **`487.8 ms`**（P90 `493.5 ms`，余量 `+12.2 ms`），均值吞吐首次达到无 FP8 + 原版 VAE 4 卡实时线。

### 思路与原理
- 分布式空间解码中，`halo` 控制每张卡向相邻分片多解码的 latent 重叠行数。在 `1376 px` 高度（86 行 latent）做 4 卡切分时，原版 `halo=4` 导致各卡负载不均（`[25, 28, 28, 25]`）。
- 将默认 `decode_halo` 调整为 **3** 后，4 卡实际解码高度精确均衡为 **`[26, 26, 26, 26]`**，同时降低约 **1.25 GiB** 解码保留显存；提供环境变量 `VIDU_WAN22_DECODE_HALO=4` 随时一键切回 `halo=4`，并将 `halo` 写入 Front 编译缓存指纹（不牵连 Backbone 重编）。

### 实测数据（4 × SM90，原版 `Wan2.2_VAE.pth`，`halo=3`）

| 对比项 | `halo=4` (Commit 7) | `halo=3` (Commit 8) | 变化 |
| :--- | ---: | ---: | :--- |
| **单模块解码 / 流水线实测** | 131.4 ms / 123.5 ms | **122.3 ms / 115.0–117.5 ms** | **再降 ~8–9 ms（较原版累计 -51%～53%）** |
| **端到端 4 卡 FP8 均值 / P90** | 387.8 / 382.4 ms | **368.5–377.0 / 378.0 ms** | **+123～131 ms 余量（1.33–1.36× 实时）** |
| **整机单卡净显存峰值** | 60.6 GiB | **59.8 GiB** | 降低 ~0.7 GiB |
| **接缝画质（`halo=3` vs `halo=4`）** | 基准 | 整帧 **56.76 dB / SSIM 0.99905** | 接缝 ±16 px 53.02 dB，行亮度跳变 0.06 灰阶，肉眼不可见 |

- **补充实测（原版 Wan2.2 `halo=3` 的精度与卡数边界）**：
  - **4 卡纯 BF16 MLP + 原版 Wan2.2 `halo=3`** *(T5Gemma 放 CPU)*：Backbone `157.6 ms` + Refiner `182.4 ms` + VAE `117.2 ms` + Other `30.6 ms` = **`487.8 ms`**（P90 `493.5 ms`，单卡净峰值 `59.9 GiB`，均值跨入 500 ms 实时线）。
  - **2 卡 FP8 + 原版 Wan2.2 `halo=3`** *(T5Gemma 放 CPU)*：VAE `272.3 ms`，整块 **`684.0 ms`**（无法实时，2 卡实时场景请使用 `LightVAE`）。
- **新增配置**：[avatar_mini_serial4_fp8_wan22.yaml](../configs/engine/avatar_mini_serial4_fp8_wan22.yaml)；环境变量 `VIDU_WAN22_DECODE_HALO`（默认 `3`，可设 `4`）。

---

## Commit 9：Avatar Mini Backbone 静态 KV 槽位（`avatar_fast_kv`）与稳态 3 步 CUDA Graph（`avatar_cuda_graph`）

### 思路与原理
1. **静态连续 KV 槽位（`transformer.avatar_fast_kv: true`）**：在进入 3 步去噪循环前，将 reference、滚动历史视频 KV（原地叠加 RoPE + `r_embed` 偏置，由 `apply_rotary(..., add_bias=, out=)` 单核写入）、audio 与 caption KV 一次性装入每层预分配的连续缓冲区 `_avatar_static_kv_bufs`；去噪步内通过零断图自定义算子 `vidu::avatar_slot_attention` 直接覆写当前帧槽位，彻底省去每 chunk 72 次历史 KV `torch.cat` 与 48 次冗余历史 RoPE 重算，并同时支持 BF16 与 FP8 路径。
2. **动态提示词与单活项 3 步 CUDA Graph（`transformer.avatar_cuda_graph: true`）**：继续沿用 dim-0 动态标记（`prefix_len + 1 .. prefix_len + max_caption`）保证切 prompt 零重编译；在满历史窗口稳态下将 3 步去噪循环整图捕获并回放。仅保留单一活跃图槽位，当提示词长度变更导致静态 KV 缓冲区重分配，或会话 `reset()` / `release()` 时，先同步再释放旧图，避免显存泄漏。

### 实测数据（SM90，Avatar Mini FP8 + FA3 + `torch.compile(max-autotune-no-cudagraphs)`）

| Backbone 配置 | 4 卡 Mean / P90 (ms) | 4 卡变化（加速比） | 2 卡 Mean / P90 (ms) | 2 卡变化（加速比） | 精度 (`cos_sim`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Baseline（无 `avatar_fast_kv`）** | 122.41 / 123.33 | 基准 | 189.88 / 196.20 | 基准 | 基准 |
| `avatar_fast_kv: true`（无图） | 115.21 / 116.99 | `-7.20 ms` (`1.062×`) | 174.33 / 174.69 | `-15.55 ms` (`1.089×`) | `0.9994` |
| **`avatar_fast_kv + avatar_cuda_graph`** | **112.22 / 112.73** | **`-10.19 ms` (`-8.3%` / `1.091×`)** | **172.74 / 173.39** | **`-17.14 ms` (`-9.0%` / `1.099×`)** | **`0.9994`（纯无损）** |

- **画质损失**：算法无损（含动态切 prompt 与 `reset()` 复现均 `cos ≥ 0.9994`）。
- **新增开关**：YAML `transformer.avatar_fast_kv`（默认 `false`）、`transformer.avatar_cuda_graph`（默认 `false`，依赖 `avatar_fast_kv`）；已在 `avatar_mini_serial4_fp8_wan22.yaml`、`avatar_mini_serial4_fp8.yaml`、`avatar_mini_serial2_fp8.yaml` 中默认开启。

---

## Commit 10：Wan2.2 / LightVAE Triton FastPath 与有状态稳态 `T=3` CUDA Graph——【4 卡高清纯无损压入 348.5 ms】

> [!IMPORTANT]
> **里程碑：4 卡全容量 Wan2.2 高清直播纯无损再提速至 `348.48 ms`（`+151.5 ms` 余量，`1.44×` 实时）**  
> 叠加 Commit 9（Backbone `avatar_fast_kv + avatar_cuda_graph`）与本提交（`fastpath_graph`），在**零额外画质损失**的前提下将 4 卡高清整块耗时从 `368.5–377.0 ms` 压至 **`348.48 ms`**（中位 `347.46 ms`，P90 `353.18 ms`），并把 VAE 冷编译热身从 `31–96 s` 砍至 **`< 1.2 s`**。

### 思路与原理
1. **6 个 `channels_last_3d` / `NHWC` Triton 融合核（`engine/video_vae/wvae/wan_fastpath.py`）**：
   - 将 `RMS_norm + SiLU + 因果历史帧拼接/零填充 + 下一轮 2 帧缓存写回` 合并为单核（`norm_act_cat_time_cl`），同时吸收上游 `conv1.bias`；
   - 将 `conv2.bias + shortcut.bias + residual` 合并为 `add_bias_residual_cl`，将 2× 最近邻上采样写为带宽打满的 `upsample2x_nhwc`，并将 `DupUp3D` 上采样残差与 `Resample` 偏置合并为逐 bit 精确的 `dup_up3d_add_cl`；
   - 通过零拷贝 `as_strided` 在 `channels_last_3d` 与 `NHWC` 间直接切换。
2. **有状态稳态 `T=3` CUDA Graph（`fastpath_graph`）**：
   - 仅按解码器实际写缓存的有效槽位（`count_conv3d(decoder)` 扣除 2 个不写缓存的 `1×1×1` `ResidualBlock.shortcut`，共 32 槽）判断稳态就绪，解决 `clear_decoder_cache()` 末尾 2 个恒为 `None` 槽位导致稳态图无法触发的问题；
   - 捕获后跨会话零拷贝复用，并在 `WVAEProcessor.sleep()` / `release()` 同步释放图、在 `resume()` 恢复 `channels_last_3d` / `channels_last` 布局。

### 实测数据（SM90，`768×1376`，12 帧 = 500 ms 实时预算）

| 解码器 & 布局 | 原编译基线（均值 / 热身） | **`fastpath_graph` 实测（均值 / 热身）** | 变化（加速比） | 精度 |
| :--- | ---: | ---: | ---: | :---: |
| **4 卡 Full Wan2.2 (`halo=3`)** | 121.65 ms / 39.6 s | **107.02 ms / 0.7 s** | **`-14.63 ms` (`1.137×`)** | 无损 (`cos ≥ 0.998`) |
| **2 卡 LightVAE** | 23.45 ms / 33.6 s | **18.19 ms / 0.12 s** | **`-5.26 ms` (`1.289×`)** | 无损 (`cos ≥ 0.998`) |
| **4 卡高清全链路（C9 + C10，纯无损）** | 368.5–377.0 ms | **348.48 ms**（中位 347.46 / P90 353.18） | **`+151.5 ms` 余量（1.44× 实时）** | Backbone `114.8` + Refiner `98.8` + VAE `107.0` + Other `27.9` |

- **新增开关**：YAML `video_vae.optimization` / `lightvae.optimization` 新增 `fastpath_eager` 与 `fastpath_graph`（代码默认仍为 `baseline`）；已在 `avatar_mini_serial4_fp8_wan22.yaml`、`avatar_mini_serial4_fp8.yaml`、`avatar_mini_serial2_fp8.yaml` 中启用 `fastpath_graph`。

---

## Commit 11：Refiner 极简 Per-Head FP8 FlashAttention-3——【2 卡实时压入 386.2 ms，余量翻倍+】

> [!IMPORTANT]
> **里程碑：2 卡 `serial2` 实时稳态压至 `386.17 ms`（P90 `387.13 ms`，`+113.8 ms` 余量，`1.30×` 实时）**  
> 在 Commit 9 + Commit 10 的无损加速基础上，仅对 2 卡方案的 Refiner 开启极简 per-head FP8 FA3（4 卡高清配置保持关闭以维持纯无损），2 卡整块实时余量从 `+32.2 ms` 扩大到 **`+113.8 ms`**（抗抖动余量提升 3.5×），同时保持 12 秒真实视频 **PSNR `39.35 dB` / SSIM `0.9914`**。

### 思路与原理
- **按角色精准启用（仅 Refiner）**：Backbone 序列较短，FP8 注意力几乎无净收益；仅 Refiner（`16,539 tokens`）在 Hopper SM90 上收益显著。
- **极简零断图接入（`engine/transformer/triton_ops/fa3_quantize.py`）**：使用 2-pass Triton `quantize_per_head` 将 Q/K/V 按 head 动态量化为 E4M3 FP8 并直接调用标准 FA3（`splits=1`，不引入 Hadamard 核，不依赖重编 `splits` 版 FA3 wheel），封装为 `@torch.library.custom_op("vidu::fa3_fp8_fast_nhd")` + `register_fake`，在 `torch.compile(max-autotune-no-cudagraphs)` 与 Refiner 原生 CUDA Graph 下零断图（`graph_breaks={}`）。
- **画质取舍验证**：12 秒 289 帧闭环数字人实测表明，在 per-head 量化口径下 Hadamard 相对极简 Naive 仅高 `+0.15 dB`（`39.50 vs 39.35 dB`），肉眼几乎不可分辨，因此工程上优先采用最简洁、零额外依赖的实现。

### 实测数据（2 × SM90，`serial2`，Mini FP8 + FA3 + LightVAE `fastpath_graph`）

| 指标（chunks 8..23 稳态） | 原 2 卡基线（C5） | **C9 + C10 + C11（本提交）** | 变化 |
| :--- | ---: | ---: | ---: |
| **Backbone (3 步, Opt 3b)** | 193.6 ms | **173.55 ms**（中位 173.13） | **`-20.1 ms`** |
| **Refiner (1 步, 极简 FP8 FA3)** | 185.0 ms | **167.31 ms**（中位 167.42） | **`-17.7 ms`** |
| **LightVAE (`fastpath_graph`)** | 60.3 ms *(旧基线)* | **18.19 ms**（中位 18.19） | **`-42.1 ms`** *(较 B2 新基线 `-5.26 ms`)* |
| **非核心链路固定开销** | 28.9 ms | **27.11 ms** | — |
| **整块均值 / 中位 / P90** | 467.8 / — / 472.7 ms | **386.17 / 385.42 / 387.13 ms** | **`-81.6 ms`（`+113.8 ms` 余量，`1.30×` 实时）** |
| **画质（12s 真实闭环 vs BF16 FA3）** | 基准 | **PSNR `39.35 dB` / SSIM `0.9914`** | 肉眼基本不可分辨 |

- **新增开关**：YAML `refiner.fp8_attention`（默认 `false`，需 `VIDU_ATTENTION_BACKEND=fa3`）；仅在 `avatar_mini_serial2_fp8.yaml` 中默认开启，4 卡配置保持 `false`（纯无损）。

---

## Commit 12：固定容量静态 KV + FA3 `cache_seqlens` 与跨会话图复用——【高频变长 Prompt 零重捕】

> [!IMPORTANT]
> **根治直播高频变长 Prompt（眨眼 / VAD / 动作切换）与跨会话 `ch=6` 的 Backbone CUDA Graph 重捕尖峰**  
> 在原 Commit 9 的单槽位静态 KV 基础上，改为 **固定容量静态缓冲 + GPU `int32` 标量张量 `valid_kv_len` + FA3 `flash_attn_with_kvcache(..., cache_seqlens=valid_kv_len)`**，并让稳态图跨 `reset()` 复用：
> - **2 卡 `serial2`**：`ch=6` 跨会话首次稳态从 **`1,121.5 ms` 降至 `393.6 ms`（`-727.9 ms`）**；连续 6 块不同长度 Prompt 切换（`481–614` token）全程 **`1` 次捕获（0 次重捕）**、单块稳定在 **`414.8–419.4 ms`**（稳态中位 `390.9 ms`）。
> - **4 卡 `serial4`（全容量 Wan2.2）**：`ch=6` 跨会话首次稳态从 **`585.6 ms` 降至 `348.5 ms`（`-237.1 ms`）**；连续 6 块不同长度切换全程 **`1` 次捕获（0 次重捕）**、单块 **`373.8–416.7 ms`**（稳态中位 **`350.8 ms`** / P90 `354.2 ms`）。

### 思路与原理
1. **固定容量静态 KV + FA3 硬件 `cache_seqlens`**：稳态 `full_window` 下默认按 `1024` caption token 预分配 `_avatar_static_kv_bufs`（若超 `1024` 再按 2 倍幂安全扩容并在重分配前同步释放旧图）；每块仅原地覆写有效 caption 并 `.fill_(valid_len)` 更新 GPU `int32` 标量张量 `_avatar_valid_kv_len`。`vidu::avatar_slot_attention` 通过 `flash_attn_with_kvcache(..., cache_seqlens=valid_kv_len, causal=False, num_splits=1)` 让硬件仅计算 `[0 : valid_kv_len]` 有效前缀，尾部空闲槽位哪怕灌满 `NaN` 亦严格逐 bit 一致（`max_abs_diff = 0.0`）。
2. **跨会话/热切形象复用稳态图**：前 6 块非稳态（`ch=0..5`）改用临时缓冲，不再覆盖稳态静态缓冲；`reset()` 仅重置会话状态，保留静态 KV 与已捕获图（与 `ViduS3DenseRefiner` 及 `Wan2.2 fastpath_graph` 生命周期一致，`release()` 时统一释放）。
3. **自动兼容无 varlen 编译的精简 FA3 wheel**：通过 `fa3_supports_varlen()` 检测 `flash_attn_config` 中的 `FLASHATTENTION_DISABLE_VARLEN`，不支持时自动平滑回退到原紧分配路径（不报错）；若需启用零重捕路径，编译 FA3 时保持 `FLASH_ATTENTION_DISABLE_VARLEN=FALSE` 即可。

### 实测数据（SM90 完整 24 层全链路，3 会话共 76 块 + 12 次多长度 Prompt 切换）

| 配置（全链路 24 层，6 种长度 `481–614` token） | `ch=6` 跨会话（旧 → 新） | 连续 6 块变长切换单块耗时 | 稳态中位 / P90 | 总捕获次数（重捕） | 精度（NaN 尾压测） |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **2 卡 `serial2` (LightVAE + Refiner FP8)** | `1,121.5 →` **`393.6 ms`** | **`414.8–419.4 ms`** | **`390.9 / 397.5 ms`** | **`1`（0 重捕）** | **`max_abs_diff = 0.0`** |
| **4 卡 `serial4` (Full Wan2.2 `halo=3`)** | `585.6 →` **`348.5 ms`** | **`373.8–416.7 ms`** | **`350.8 / 354.2 ms`** | **`1`（0 重捕）** | **`max_abs_diff = 0.0`** |

- **纯 CUDA Graph Replay 72 次注意力净开销**（`24 层 × 3 步`，对比原紧分配 `flash_attn_func`）：2 卡（`H=16`）仅 **`+0.194 ms/块`**，4 卡（`H=8`）仅 **`+0.442 ms/块`**。

---

## 所有可实时配置总览（H200 / SM90）

| 推荐场景 | 模型 | 卡数 | 精度 | 解码器 | 整块均值 / P90 | 实时余量 | 单卡净显存 | 画质定位 | 配置文件 |
| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **画质 + 速度首选** | Mini | **4** | FP8 | **原版 Wan2.2 (`halo=3`, `fastpath_graph`)** | **348.5 / 353.2 ms** | **+151.5 ms** | 59.8 GiB | 高清锐利，纯无损叠加 C9+C10 | `avatar_mini_serial4_fp8_wan22.yaml` |
| 保守零接缝余量 | Mini | **4** | FP8 | 原版 Wan2.2 (`halo=4`) | **387.8 / 382.4 ms** | +112.2 ms | 60.6 GiB | 与 `halo=3` 肉眼一致 | 同上 + `VIDU_WAN22_DECODE_HALO=4` |
| 4 卡纯 BF16 高清 | Mini | **4** | BF16 MLP | 原版 Wan2.2 (`halo=3`) | **487.8 / 493.5 ms** | +12.2 ms | 59.9 GiB | 无 FP8 损失 + 原版 VAE *(CPU 文本)* | 关闭 `fp8_video` |
| 极致低延迟 | Mini | **4** | FP8 | LightVAE | **292.1 / 296.1 ms** | **+207.9 ms** | 61.6 GiB | 1.71× 实时，高频略软 | `avatar_mini_serial4_fp8.yaml` |
| 4 卡纯 BF16 稳妥实时 | Mini | **4** | BF16 MLP | LightVAE | **403.1 / 415.0 ms** | +96.9 ms | 61.3 GiB | 无 FP8 损失 | `avatar_mini_serial4.yaml` *(开 C2–C4)* |
| **最低卡数（2 卡实时）** | Mini | **2** | FP8 + Refiner FP8 Attn | LightVAE (`fastpath_graph`) | **386.2 / 387.1 ms** | **+113.8 ms** | 62.6 GiB | 2 卡 `1.30×` 实时（PSNR `39.35 dB`） | `avatar_mini_serial2_fp8.yaml` |
| **大模型 Pro 实时** | Pro (MoE) | **4** | FP8 | LightVAE | **471.3 / 475.4 ms** | +28.7 ms | 67.0 GiB | 29 层 MoE 主干 | `avatar_pro_serial4_fp8.yaml` |

---

## 环境变量与关键开关速查

| 类型 | 名称 | 默认值 / 可选值 | 作用 | 引入 Commit |
| :--- | :--- | :--- | :--- | :---: |
| Env | `VIDU_ATTENTION_BACKEND` | `sage` *(默认)* / `fa3` | 启用 Hopper SM90 FlashAttention-3 | C2 |
| Env | `VIDU_COMPILE_CACHE` | `1` *(默认)* / `0` | 开启/关闭分角色编译缓存持久化 | C4 |
| Env | `VIDU_COMPILE_ARTIFACT_DIR` | `~/.cache/vidu-s3/torch-compile-artifacts` | 指定编译缓存目录 | C4 |
| Env | `NCCL_GRAPH_REGISTER` | `< 2.32.3` 自动设 `0` | 避免旧版 NCCL 与 Refiner CUDA Graph 冲突 | C4 |
| Env | `VIDU_WAN22_DECODE_HALO` | `3` *(默认)* / `4` | 调整原版 Wan2.2 解码空间重叠宽度 | C8 |
| YAML | `shared_gpus` / `serial_stages` | `false` / `true` | 开启 4 卡 / 2 卡共享串行调度 | C1 |
| YAML | `transformer.bf16_mlps` / `refiner.bf16_mlps` | `false` / `true` | 启动时反量化 INT8 MLP 为 BF16 | C2 |
| YAML | `transformer.cache_caption` | `false` / `true` | 跨 chunk 缓存 24 层文本分支 | C2 |
| YAML | `lightvae.optimization` | `baseline` / `compile_temporal_channels_last` / `fastpath_eager` / `fastpath_graph` | LightVAE 时间批处理、稳态编译或 Triton FastPath + 稳态 CUDA Graph | C3 / C10 |
| YAML | `transformer.compile_model` / `refiner.compile_model` | `false` / `true` | 开启稳态 DiT 与 Refiner 编译 | C4 / C6 |
| YAML | `transformer.fp8_video` / `refiner.fp8_video` | `false` / `true` | 开启原生 E4M3 FP8 视频投影（含 Pro MoE） | C5 / C6 |
| YAML | `video_vae.decoder` / `video_vae.optimization` | `light` 或 `wan22` / `compile_steady_temporal_channels_last` / `fastpath_eager` / `fastpath_graph` | 切换并加速原版 Wan2.2 解码器 | C7 / C10 |
| YAML | `transformer.avatar_fast_kv` / `transformer.avatar_cuda_graph` | `false` / `true` | 开启 Mini Backbone 静态 KV 槽位与 3 步稳态 CUDA Graph | C9 |
| YAML | `refiner.fp8_attention` | `false` / `true` | 仅对 Refiner 开启极简 per-head FP8 FA3 注意力（需 `fa3`） | C11 |

### 快速启动（推荐：4 卡 FP8 + 原版 Wan2.2 高清实时）

```bash
VIDU_ATTENTION_BACKEND=fa3 python -m engine.apps.video_server   --config configs/engine/avatar_mini_serial4_fp8_wan22.yaml
```
*(如需切回 `halo=4`，在命令前追加 `VIDU_WAN22_DECODE_HALO=4` 即可。)*
