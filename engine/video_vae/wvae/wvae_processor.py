from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .light_wan2_2 import LightWan2_2_VAE
from .wan2_2 import CausalConv3d, Upsample, Wan2_2_VAE


_LIGHT_VAE_OPTIMIZATIONS = (
    "baseline",
    "temporal_channels_last",
    "compile_temporal_channels_last",
    "fastpath_eager",
    "fastpath_graph",
)


_WAN22_STEADY_OPTIMIZATION = "compile_steady_temporal_channels_last"
_WAN22_OPTIMIZATIONS = (
    "baseline",
    _WAN22_STEADY_OPTIMIZATION,
    "fastpath_eager",
    "fastpath_graph",
)
_FASTPATH_OPTIMIZATIONS = ("fastpath_eager", "fastpath_graph")


def resolve_wvae_torch_dtype(dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    name = str(dtype).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    if name in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(f"Unsupported WVAE dtype={dtype!r}; expected fp16/bf16/fp32")


class WVAEProcessor:
    """Multi-rank Wan2.2 VAE: encode, streaming decode, optional LightVAE decoder.

    The ranks form one SP group (the default process group); ``parallel=True``
    makes the VAE all-gather latents/frames across it.
    """

    def __init__(
        self,
        modelPath: str,
        *,
        encoder_only: bool = False,
        parallel: bool = True,
        use_light_decoder: bool = False,
        studentPath: str | None = None,
        pruning_rate: float | None = None,
        use_ema: bool = True,
        decoder_only: bool | None = None,
        dtype=None,
        single_frame_conv2d: bool = False,
        single_image_encode_max_pixels: int | None = None,
        optimization: str = "baseline",
    ) -> None:
        self.modelPath = Path(modelPath)
        self.encoder_only = encoder_only
        self.use_light_decoder = use_light_decoder
        self.studentPath = Path(studentPath) if studentPath is not None else None
        self.pruning_rate = pruning_rate
        self.use_ema = use_ema
        self.decoder_only = (not encoder_only) if decoder_only is None else decoder_only
        self.dtype = resolve_wvae_torch_dtype(dtype if dtype is not None else "fp16")
        self.single_frame_conv2d = bool(single_frame_conv2d)
        self.single_image_encode_max_pixels = single_image_encode_max_pixels
        if use_light_decoder:
            if optimization not in _LIGHT_VAE_OPTIMIZATIONS:
                raise ValueError(f"Unsupported LightVAE optimization: {optimization!r}")
        elif optimization not in _WAN22_OPTIMIZATIONS:
            raise ValueError(f"Unsupported Wan2.2 VAE optimization: {optimization!r}")
        elif encoder_only and optimization != "baseline":
            raise ValueError("Wan2.2 VAE decoder optimization requires encoder_only=False")
        self.optimization = optimization
        if self.use_light_decoder:
            if encoder_only:
                raise ValueError("use_light_decoder needs encoder_only=False")
            if self.studentPath is None or self.pruning_rate is None:
                raise ValueError("use_light_decoder needs studentPath and pruning_rate")
        self.model = None
        self.device = None
        self.parallel = parallel
        self._host_px = None

    def _build_model(self, dtype: torch.dtype, dev: torch.device, parallel: bool):
        if self.use_light_decoder:
            return LightWan2_2_VAE(
                vae_path=str(self.modelPath),
                student_ckpt=str(self.studentPath),
                pruning_rate=self.pruning_rate,
                use_ema=self.use_ema,
                decoder_only=self.decoder_only,
                dtype=dtype,
                device=dev,
                parallel=parallel,
                use_2d_split=False,
                use_tiling=True,
                single_frame_conv2d=self.single_frame_conv2d,
                single_image_encode_max_pixels=self.single_image_encode_max_pixels,
            ).to(dev)
        return Wan2_2_VAE(
            vae_path=str(self.modelPath),
            encoder_only=self.encoder_only,
            dtype=dtype,
            device=dev,
            parallel=parallel,
            use_2d_split=False,
            use_tiling=True,
            single_frame_conv2d=self.single_frame_conv2d,
            single_image_encode_max_pixels=self.single_image_encode_max_pixels,
        ).to(dev)

    def initialize(self, dtype=None) -> None:
        if dtype is not None:
            self.dtype = resolve_wvae_torch_dtype(dtype)
        if not dist.is_initialized():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", device_id=torch.device(local_rank))
        self.device = f"cuda:{int(os.environ.get('LOCAL_RANK', dist.get_rank()))}"
        self.model = self._build_model(self.dtype, torch.device(self.device), self.parallel)
        if not self.use_light_decoder and not self.encoder_only and dist.get_rank() == 0:
            print(f"Wan2.2 VAE decode_halo={self.model.decode_halo}", flush=True)
        if self.optimization in _FASTPATH_OPTIMIZATIONS:
            from .wan_fastpath import apply_wan_fastpath

            apply_wan_fastpath(self.model.model, use_cuda_graph=self.optimization == "fastpath_graph")
        elif self.optimization != "baseline":
            model = self.model.model
            decoder = model.decoder
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 10
            compiled = self.optimization in (
                _WAN22_STEADY_OPTIMIZATION,
                "compile_temporal_channels_last",
            )
            for module in decoder.modules():
                if compiled and isinstance(module, CausalConv3d):
                    module.enable_native_spatial_padding_and_channels_last()
                elif isinstance(module, torch.nn.Conv3d):
                    module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last_3d)
                elif compiled and isinstance(module, Upsample):
                    module._native_bf16 = True
            model.stream_temporal_batch = True
            # Keep post-reset single-frame decode eager across all world sizes; compile steady T=3 only.
            if compiled:
                model._stream_steady_decoder = torch.compile(decoder.forward, mode="default")

    def sleep(self) -> None:
        start = time.time()
        if self.model is not None and self.optimization in _FASTPATH_OPTIMIZATIONS:
            from .wan_fastpath import reset_wan_fastpath_graph

            reset_wan_fastpath_graph(self.model.model)
        self.model.to(torch.device("cpu"))
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"WVAE sleep: {time.time() - start:.2f}s")

    def resume(self) -> None:
        start = time.time()
        torch.cuda.empty_cache()
        self.model.to(self.device)
        if self.model is not None and self.optimization in _FASTPATH_OPTIMIZATIONS:
            from .wan_fastpath import ensure_wan_fastpath_layouts

            ensure_wan_fastpath_layouts(self.model.model)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"WVAE resume: {time.time() - start:.2f}s")

    def encode_only(self, data):
        latent = self.model.encode(data)
        if torch.is_tensor(latent) and latent.ndim == 5:
            return latent.permute(0, 2, 1, 3, 4).contiguous()
        if torch.is_tensor(latent) and latent.ndim == 4:
            return latent.permute(1, 0, 2, 3).contiguous()
        return latent

    @torch.no_grad()
    def encode_single_image(self, image: torch.Tensor) -> torch.Tensor:
        if self.use_light_decoder and self.decoder_only:
            raise RuntimeError("feedback image encoding needs decoder_only=False")
        if image.ndim == 4:
            image = image.unsqueeze(2)
        if image.ndim != 5 or image.shape[:3] != (1, 3, 1):
            raise ValueError("image must be [1,3,H,W] or [1,3,1,H,W]")
        encoder = self.model.model
        previous = getattr(encoder, "_single_image_encode", False)
        encoder._single_image_encode = True
        try:
            return self.encode_only(image)
        finally:
            encoder._single_image_encode = previous
            encoder.clear_encoder_cache()

    def streaming_decode_chunk(self, latent_chunk, repeat_first_frame=False, user_resolution=None):
        target_hw = None
        if user_resolution is not None:
            width, height = (int(v) for v in user_resolution)
            if width <= 0 or height <= 0 or width % 2 or height % 2:
                raise ValueError("user_resolution must be positive even [W, H]")
            target_hw = (height, width)
        frames = self.model.streaming_decode_chunk(
            latent_chunk.to(self.device), repeat_first_frame=repeat_first_frame
        )
        if target_hw is not None and frames.shape[-2:] != target_hw:
            frames = F.interpolate(frames, size=target_hw, mode="bilinear", align_corners=False)
        return frames

    def diff_to_uint8_pixels(self, diff, *, out: memoryview | None = None):
        px = 0.5 * (diff + 1)
        px = px.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)
        px = px.permute(0, 2, 3, 1).contiguous()
        n = px.numel()
        if self._host_px is None or self._host_px.numel() < n:
            self._host_px = torch.empty(n, dtype=torch.uint8, device="cpu", pin_memory=True)
        self._host_px[:n].copy_(px.view(-1), non_blocking=True)
        torch.cuda.current_stream().synchronize()
        view = np.frombuffer(self._host_px.numpy(), dtype=np.uint8)[:n]
        if out is not None:
            out[:] = view
            return None
        return torch.from_numpy(view.reshape(tuple(px.shape))).clone().numpy()

    def streaming_decode_finish(self) -> None:
        self.model.streaming_decode_finish()
        if self._host_px is not None:
            torch.cuda.current_stream().synchronize()
            self._host_px = None

    def release(self) -> None:
        if self.model is not None and self.optimization in _FASTPATH_OPTIMIZATIONS:
            from .wan_fastpath import reset_wan_fastpath_graph

            reset_wan_fastpath_graph(self.model.model)
        torch.cuda.synchronize()
        del self.model
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
