from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn

from ..base import ViduS3AvatarBackboneRequest, ViduS3BackboneOutput, ViduS3EditingBackboneRequest
from ..modules.attention import fa3_supports_varlen
from ..modules.dense import (
    ChunkKV, DenseBlock, EditingAttentionStage, EditingConditions, EditingPositions, FinalLayer, KV, RMSNorm,
)
from ..modules.layers import CaptionEmbedding, TimestepEmbedding, renoise_avatar_head, validate_i0_renoise_t
from ..parallel import gather_sequence, sequence_counts, split_sequence
from ..triton_ops.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .weights import load_weights, resolve_checkpoint


HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3
AVATAR_KV_CAPTION_INIT_CAPACITY = 1024


class EditingGraphInputs(NamedTuple):
    video: Tensor
    source: Tensor
    pos: EditingPositions
    layers: tuple[EditingAttentionStage, ...]


EditingGraphLayout = tuple[tuple[int, int], tuple[tuple[tuple[torch.Size, tuple[int, ...]], ...], ...]]


class EditingGraph(NamedTuple):
    layout: EditingGraphLayout
    graph: torch.cuda.CUDAGraph
    inputs: EditingGraphInputs
    output: Tensor
    current: list[KV]


class AvatarDenoiseGraph(NamedTuple):
    key: tuple
    graph: torch.cuda.CUDAGraph
    video: Tensor
    rope: object  # Keep the capture's read-only RotaryPhases alive.
    output: Tensor
    current: list[KV]


class ViduS3DenseBackbone(nn.Module):
    """Vidu S3 Mini Avatar and Editing. Checkpoint dimensions and stream options stay separate."""

    KIND = "mini"
    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"
    num_chunks = 0

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        i0_renoise_t: float | None = 0.0,
        sink_clean: bool | None = None,
        cp_group: dist.ProcessGroup | None = None,
        bf16_mlps: bool = False,
        cache_caption: bool = False,
        fp8_video: bool = False,
        avatar_fast_kv: bool = False,
        avatar_cuda_graph: bool = False,
        compile_model: bool = False,
        compile_mode: str = "max-autotune-no-cudagraphs",
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.i0_renoise_t = validate_i0_renoise_t(i0_renoise_t) if avatar else 0.0
        if sink_clean is None:
            sink_clean = avatar
        if not isinstance(sink_clean, bool):
            raise ValueError("sink_clean must be boolean")
        self.sink_clean = sink_clean
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Mini gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        self.task, self.gemm_backend = task, gemm_backend
        self.editing_graph: EditingGraph | None = None
        self._avatar_denoise_graph: AvatarDenoiseGraph | None = None
        self._avatar_graph_stream: torch.cuda.Stream | None = None
        avatar_fa3_nccl = (
            avatar and bf16_mlps
            and os.environ.get("VIDU_ATTENTION_BACKEND", "sage") == "fa3"
            and os.environ.get("VIDU_SEQUENCE_BACKEND", "nccl") == "nccl"
        )
        self.avatar_fast_kv = bool(avatar_fast_kv) and avatar_fa3_nccl
        self.avatar_cuda_graph = bool(avatar_cuda_graph) and self.avatar_fast_kv
        self._avatar_varlen_kv = self.avatar_fast_kv and fa3_supports_varlen()
        self._avatar_static_kv_bufs: tuple[KV, ...] = ()
        self._avatar_static_kv_prefix_len: int | None = None
        self._avatar_static_kv_caption_cap: int = 0
        self._avatar_valid_kv_len: Tensor | None = None
        self.cache_caption = bool(cache_caption)
        self._caption_cache_prompt = None
        self.compile_mode = compile_mode if compile_model and avatar else None
        self._compiled_avatar_forward = None
        self._avatar_compile_layout = None
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device or "cuda")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Mini requires BF16 activations")
        self.dtype = torch.bfloat16
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        if (len(self.timesteps) < 2 or self.timesteps[0] != 0 or self.timesteps[-1] != 1
                or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        sink_frame_num = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        kv_cache_max_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = BODY_FRAMES if avatar else 1
        if (not 1 <= sink_frame_num < kv_cache_max_frames
                or (sink_frame_num - 1) % chunk_frames
                or (kv_cache_max_frames - sink_frame_num) % chunk_frames):
            raise ValueError("KV cache must retain the head plus whole chunks, with a nonempty rolling window")
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames

        if path is None:
            raise ValueError("Mini requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        self.cp_group = cp_group = cp_group if cp_size > 1 else None
        reference_embeddings = 0
        if avatar:
            self.dac_channels = config["dac_channels"]
            self.speech_channels = config["speech_channels"]
            reference_embeddings = config.get("reference_embeddings", 0)
            if reference_embeddings and reference_embeddings < 4:
                raise ValueError("Avatar identity embeddings must cover the main video and three references")
            self.rope_interpolate_factor = config["rope_interpolate_factor"]
            if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
                raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=self.dtype), RMSNorm(hidden, dtype=self.dtype),
            )
            if avatar:
                self.a_embed = nn.Sequential(
                    nn.Linear(self.dac_channels + self.speech_channels, hidden, dtype=self.dtype),
                    RMSNorm(hidden, dtype=self.dtype),
                )
            self.c_embed = CaptionEmbedding(
                config["text_dim"], hidden, config["caption_length"], dtype=self.dtype, buffer_dtype=self.dtype,
            )
            self.timestep_embed = TimestepEmbedding(hidden, fp32_silu=avatar, dtype=self.dtype)
            self.vidu_blocks = nn.ModuleList(
                DenseBlock(
                    hidden, heads, ffn, avatar=avatar, last=i == depth - 1, quantized=gemm_backend == "int8",
                    dtype=self.dtype, cp_group=cp_group,
                    reference_embeddings=reference_embeddings,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"], dtype=self.dtype)
        unused_checkpoint_keys = set()
        if not avatar:
            # Some Mini Editing exports retain the dormant audio branch.
            audio_parameters = (
                "a_adamod.modulate_proj.bias", "a_adamod.modulate_proj.weight",
                "a_mlp.linear_fc1.weight", "a_mlp.linear_fc1.weight_scale",
                "a_mlp.linear_fc2.weight", "a_mlp.linear_fc2.weight_scale",
                "self_attention.a_qkv.weight", "self_attention.a_qkv.weight_scale",
                "self_attention.a_proj.weight", "self_attention.a_proj.weight_scale",
                "self_attention.a_q_layernorm.weight", "self_attention.a_k_layernorm.weight",
            )
            unused_checkpoint_keys.update(("a_embed.0.bias", "a_embed.0.weight", "a_embed.1.weight"))
            unused_checkpoint_keys.update(
                f"vidu_blocks.{index}.{name}" for index in range(depth) for name in audio_parameters
            )
        load_weights(self, self.path, unused_checkpoint_keys=unused_checkpoint_keys)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            schedule = (*self.timesteps, self.i0_renoise_t) if self.i0_renoise_t else self.timesteps
            embeddings = tuple(self.timestep_embed(torch.tensor([time], dtype=self.dtype, device="cpu"))
                               for time in schedule)
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.to(device=self.device).eval().requires_grad_(False)
        if bf16_mlps:
            from ..modules.inference_optimization import use_bf16_mlps

            count = use_bf16_mlps(self)
            torch.cuda.empty_cache()
            print(f"{self.KIND}: converted {count} MLP projections to dequantized BF16", flush=True)
        if fp8_video:
            from ..modules.inference_optimization import use_fp8_video_projections

            use_fp8_video_projections(self)
        self.reset()

    @classmethod
    def from_config(cls, config: dict, task: str = "avatar") -> ViduS3DenseBackbone:
        options = dict(config)
        for key in ("role", "variant"):
            options.pop(key, None)
        return cls(task=task, **options)

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def infer(self, request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest) -> ViduS3BackboneOutput:
        if self.task == "editing":
            return self.infer_editing(request)
        prefill = request.mode == "prefill"
        channels = self.patch_embed[0].in_features
        head_dim = self.patch_embed[0].out_features // self.num_heads
        pending_i0 = None if prefill else self.pending_i0_video_kv
        if prefill:
            head = request.cond_video_latent
            grid = tuple(size // 16 for size in request.resolution)
            if head is None or head.shape != (1, channels, 1, *grid) or min(grid) < 1:
                raise ValueError(f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]")
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            chunk, frames, cache = 0, 1, ()
        else:
            grid, generator = self.grid, self.generator
            if generator is None:
                raise RuntimeError("Mini Avatar requires a prefill before decode")
            chunk, frames, cache = self.chunk_index, BODY_FRAMES, self.cache
            if pending_i0 is not None and chunk == self.sink_chunks + self.window_chunks:
                cache = (ChunkKV(pending_i0, cache[0].audio), *cache[1:])
                pending_i0 = None

        caption = self.prepare_caption(request, prefill)
        dac, audio = self.prepare_audio(request, chunk)
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, ref_grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            ref_grids.append(tuple(ref.shape[2:]))
            refs.append(ref[0, :, 0].flatten(1).T.to(self.device, self.dtype))
        ref_rope = video_rotary(ref_grids, 0, head_dim, self.device, mode="exp2", pinned=True) if refs else None
        reference_ids = torch.tensor(
            [index for index, shape in enumerate(ref_grids, 1) for _ in range(math.prod(shape))],
            device=self.device, dtype=torch.long,
        )

        height, width = grid
        history_frames = sum(len(part.video[0].key) for part in cache) // (height * width)
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, self.device, mode="exp2")
        video_rope = video_rotary([(frames, height, width)], history_frames, head_dim, self.device, mode="exp2")
        audio_rope = temporal_rotary(
            history_audio, len(dac), head_dim // 4, self.device,
            mode="exp2", interpolation=self.rope_interpolate_factor,
        )
        audio_history_rope = temporal_rotary(
            0, history_audio, head_dim // 4, self.device, mode="exp2", interpolation=self.rope_interpolate_factor,
        )

        conditions, new_audio = self.prepare_conditions(
            caption, audio, refs, cache, audio_rope, audio_history_rope, ref_rope, reference_ids,
        )

        current_start = None
        valid_kv_len = None
        if self.avatar_fast_kv:
            conditions, current_start, valid_kv_len = self.prepare_avatar_kv(conditions, cache, video_rope, history_rope)

        if prefill:
            head_tokens = head[0, :, 0].flatten(1).T
            video = split_sequence(head_tokens.to(self.device, self.dtype), self.cp_group)
            _, new_video = self(
                video, 0, conditions, cache, video_rope, history_rope,
                write=True, current_start=current_start, valid_kv_len=valid_kv_len,
            )
            if self.i0_renoise_t:
                noisy = renoise_avatar_head(
                    head_tokens.to(self.device, torch.float32), self.i0_renoise_t, request.seed,
                ).to(self.dtype)
                _, pending_i0 = self(
                    split_sequence(noisy, self.cp_group), len(self.timesteps), conditions, cache,
                    video_rope, history_rope, write=True, current_start=current_start, valid_kv_len=valid_kv_len,
                )
        else:
            video = torch.randn((frames * height * width, channels), generator=generator, device="cpu", dtype=torch.float32)
            video = video.to(self.device, self.dtype).float()
            video = split_sequence(video, self.cp_group)
            clean_sink = self.sink_clean and chunk < self.sink_chunks
            video, new_video = self.avatar_denoise(
                video, conditions, cache, video_rope, history_rope, clean_sink,
                current_start=current_start, valid_kv_len=valid_kv_len,
            )

        cache = (*cache, ChunkKV(new_video, new_audio))
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[:self.sink_chunks] + cache[-self.window_chunks:]
        self.cache, self.chunk_index = cache, chunk + 1
        self.pending_i0_video_kv = pending_i0
        self.grid, self.prompt, self.generator = grid, caption, generator
        video = gather_sequence(video, sequence_counts(frames * height * width, self.cp_group), self.cp_group)
        video = video.reshape(frames, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return ViduS3BackboneOutput(video, dac.T.unsqueeze(0).contiguous())

    def prepare_conditions(
        self, caption, audio, refs, cache, audio_rope, audio_history_rope, ref_rope, reference_ids,
    ):
        caption_hit = self.cache_caption and caption is self._caption_cache_prompt
        if self.avatar_fast_kv:
            if not caption_hit:
                self._caption_cache_prompt = None
        elif self.cache_caption and not caption_hit:
            for block in self.vidu_blocks:
                block.cache_caption = block.self_attention.cache_caption = True
                block._cached_caption_output = None
                block.self_attention._cached_caption = None
            self._caption_cache_prompt = caption
        caption_counts = sequence_counts(len(caption), self.cp_group)
        caption_tokens = (None if self.avatar_fast_kv and caption_hit
                          else self.c_embed(split_sequence(caption, self.cp_group)))
        audio_tokens = self.a_embed(audio if self.avatar_fast_kv else split_sequence(audio, self.cp_group))
        reference_tokens = self.patch_embed(split_sequence(torch.cat(refs), self.cp_group)) if refs else None
        conditions, new_audio = [], []
        for i, block in enumerate(self.vidu_blocks):
            caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = block.prepare_conditions(
                caption_tokens, audio_tokens, reference_tokens,
                [part.audio[i] for part in cache], audio_rope, audio_history_rope, ref_rope, reference_ids, caption_counts,
                avatar_fast_kv=self.avatar_fast_kv, cache_caption=self.cache_caption,
            )
            conditions.append(condition)
            new_audio.append(raw_audio)
        if self.avatar_fast_kv and self.cache_caption:
            self._caption_cache_prompt = caption
        return conditions, new_audio

    @staticmethod
    def _avatar_caption_capacity(caption_len: int, max_caption: int) -> int:
        target = max(AVATAR_KV_CAPTION_INIT_CAPACITY, 1 << (caption_len - 1).bit_length())
        return min(max_caption, target)

    def _clear_avatar_static_kv(self) -> None:
        self._clear_avatar_denoise_graph()
        self._avatar_static_kv_bufs = ()
        self._avatar_static_kv_prefix_len = None
        self._avatar_static_kv_caption_cap = 0
        self._avatar_valid_kv_len = None

    def prepare_avatar_kv(self, conditions, cache, video_rope, history_rope):
        reference = conditions[0].reference
        reference_tokens = 0 if reference is None else len(reference.key)
        history_tokens = len(history_rope.cos)
        current_start = reference_tokens + history_tokens
        current_end = current_start + len(video_rope.cos)
        prefix_len = current_end + len(conditions[0].audio.key)
        caption_len = len(conditions[0].caption.key)
        valid_len = prefix_len + caption_len
        full_window = len(cache) == self.sink_chunks + self.window_chunks
        use_varlen = full_window and getattr(self, "_avatar_varlen_kv", False)
        head_shape = conditions[0].caption.key.shape[1:]
        cap_dtype = conditions[0].caption.key.dtype
        cap_device = conditions[0].caption.key.device

        if full_window:
            max_caption = len(self.c_embed.y_embedding)
            if not 1 <= caption_len <= max_caption:
                raise ValueError("Prepared Avatar K/V shape is outside the caption capacity")
            existing = getattr(self, "_avatar_static_kv_bufs", ())
            same_meta = (
                len(existing) == len(self.vidu_blocks)
                and getattr(self, "_avatar_static_kv_prefix_len", None) == prefix_len
                and existing[0].key.shape[1:] == head_shape
                and existing[0].key.dtype == cap_dtype
                and existing[0].key.device == cap_device
            )
            if use_varlen:
                reusable = same_meta and getattr(self, "_avatar_static_kv_caption_cap", 0) >= caption_len
                target_cap = (
                    self._avatar_static_kv_caption_cap
                    if reusable else self._avatar_caption_capacity(caption_len, max_caption)
                )
            else:
                reusable = same_meta and len(existing[0].key) == valid_len
                target_cap = caption_len

            if reusable:
                buffers = existing
            else:
                # Release any live CUDA Graph before freeing old KV buffer pointers.
                self._clear_avatar_denoise_graph()
                alloc_shape = (prefix_len + target_cap, *head_shape)
                buffers = tuple(
                    KV(cond.caption.key.new_empty(alloc_shape), cond.caption.value.new_empty(alloc_shape))
                    for cond in conditions
                )
                if self.compile_mode is not None:
                    min_len = prefix_len + 1
                    max_len = prefix_len + max_caption
                    for kv in buffers:
                        self._mark_avatar_kv_dynamic(kv, min_len, max_len)
                self._avatar_static_kv_bufs = buffers
                self._avatar_static_kv_prefix_len = prefix_len
                self._avatar_static_kv_caption_cap = target_cap
        else:
            # Keep pre-steady buffers transient so chunks 0..5 never clobber the persistent steady-state graph.
            alloc_shape = (valid_len, *head_shape)
            buffers = tuple(
                KV(cond.caption.key.new_empty(alloc_shape), cond.caption.value.new_empty(alloc_shape))
                for cond in conditions
            )

        for i, (block, cond, kv) in enumerate(zip(self.vidu_blocks, conditions, buffers)):
            if cond.reference is not None:
                kv.key[:reference_tokens].copy_(cond.reference.key)
                kv.value[:reference_tokens].copy_(cond.reference.value)
            offset = reference_tokens
            for chunk in cache:
                raw = chunk.video[i]
                end = offset + len(raw.key)
                kv.key[offset:end].copy_(raw.key)
                kv.value[offset:end].copy_(raw.value)
                offset = end
            if history_tokens:
                history = kv.key[reference_tokens:current_start]
                embedding = block.self_attention.r_embed
                bias = None if embedding is None else embedding.weight[0]
                apply_rotary(history, history_rope, add_bias=bias, out=history)
            kv.key[current_end:prefix_len].copy_(cond.audio.key)
            kv.value[current_end:prefix_len].copy_(cond.audio.value)
            kv.key[prefix_len:valid_len].copy_(cond.caption.key)
            kv.value[prefix_len:valid_len].copy_(cond.caption.value)

        if use_varlen:
            valid_kv_len = getattr(self, "_avatar_valid_kv_len", None)
            if valid_kv_len is None or valid_kv_len.device != cap_device:
                valid_kv_len = torch.tensor([valid_len], device=cap_device, dtype=torch.int32)
                self._avatar_valid_kv_len = valid_kv_len
            else:
                valid_kv_len.fill_(valid_len)
            return buffers, current_start, valid_kv_len
        return buffers, current_start, None

    @staticmethod
    def _mark_avatar_kv_dynamic(kv: KV, min_len: int, max_len: int) -> None:
        for tensor in kv:
            if 0 not in getattr(tensor, "_dynamo_dynamic_indices", ()):
                torch._dynamo.mark_dynamic(tensor, 0, min=min_len, max=max_len)

    def infer_editing(self, request: ViduS3EditingBackboneRequest) -> ViduS3BackboneOutput:
        prefill = request.mode == "prefill"
        chunk = 0 if prefill else self.chunk_index
        if not prefill and self.generator is None:
            raise RuntimeError("Mini Editing requires a prefill before decode")

        channels = self.patch_embed[0].in_features
        source = request.source_latent
        if source.ndim != 5 or source.shape[:2] != (1, channels) or min(source.shape[2:]) < 1:
            raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
        source_frames, height, width = source.shape[2:]
        grid = (height, width)
        if not prefill and grid != self.grid:
            raise ValueError("source_latent spatial size cannot change without reset")
        index = 0 if source_frames == 1 else chunk
        source = source[0, :, index].flatten(1).T.to(self.device, self.dtype)

        head_dim = self.patch_embed[0].out_features // self.num_heads
        if prefill:
            references = request.reference_latents
            if not 1 <= len(references) <= 2:
                raise ValueError("Mini Editing requires one or two reference latents on prefill")
            ref_grids = []
            for reference in references:
                if reference.ndim != 5 or reference.shape[:3] != (1, channels, 1) or min(reference.shape[-2:]) < 1:
                    raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
                ref_grids.append(tuple(reference.shape[2:]))
            caption = self.prepare_caption(request, prefill=True)
            # Each reference starts at T=0 with its own spatial grid. Both use segment 2.
            reference_rope = video_rotary(
                ref_grids, 0, head_dim, self.device, mode="pow", pinned=len(references) > 1,
            )
            reference_segment = temporal_rotary(2, 1, head_dim, self.device, mode="pow", dtype=self.dtype)
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.reset()
            reference = references[0][0, :, 0].flatten(1).T.to(self.device, self.dtype)
            if len(references) == 2:
                reference = torch.cat((reference, references[1][0, :, 0].flatten(1).T.to(self.device, self.dtype)))
            reference = self.patch_embed(reference)
            caption = self.c_embed(caption)
            conditions = []
            for block in self.vidu_blocks:
                reference, caption, condition = block.prefill_editing(reference, caption, reference_rope, reference_segment)
                conditions.append(condition)
            self.static_conditions = tuple(conditions)
            if self.editing_graph is not None and self.editing_graph.layout != self.editing_graph_layout(grid):
                self.editing_graph = None
        else:
            # Publish the advanced RNG together with the successful chunk's KV.
            generator = self.generator.clone_state()

        cache = self.editing_cache
        sink_count = min(self.sink_chunks, len(cache))
        use_graph = (
            not prefill and len(cache) == self.sink_chunks + self.window_chunks and self.device.type == "cuda"
            and (self.cp_group is None or dist.get_backend(self.cp_group) == "nccl")
        )
        entry = self.editing_graph if use_graph else None
        if entry is None:
            source_segment = temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=self.dtype)
            pos = EditingPositions(
                video_rotary([(1, height, width)], len(cache), head_dim, self.device, mode="pow"),
                video_rotary([(len(cache) - sink_count, height, width)], sink_count, head_dim, self.device, mode="pow"),
                source_segment, sink_count,
            )
        else:
            pos = entry.inputs.pos

        video = torch.randn((height * width, channels), generator=generator, device="cpu", dtype=torch.float32).to(self.device)
        if use_graph:
            video, current = self.replay_editing_graph(video, source, pos, cache, entry)
        else:
            video, current = self.editing_denoise(video, source, pos, cache, cache_sink=chunk < self.sink_chunks)
        cache = (*cache, current)
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[:self.sink_chunks] + cache[-self.window_chunks:]
        self.editing_cache, self.chunk_index = cache, chunk + 1
        self.grid, self.generator = grid, generator
        return ViduS3BackboneOutput(video.T.reshape(1, channels, 1, height, width).contiguous())

    def forward(self, video, step: int, conditions, cache, video_rope, history_rope, *, write: bool,
                current_start: int | None = None, valid_kv_len: Tensor | None = None):
        full_window = len(cache) == self.sink_chunks + self.window_chunks
        if current_start is not None:
            if self.compile_mode is not None and full_window:
                current_end = current_start + len(video_rope.cos)
                if all(kv.key.shape == kv.value.shape and len(kv.key) > current_end for kv in conditions):
                    layout = (
                        video.shape, video.dtype, video.device, current_start, len(conditions),
                        tuple((kv.key.shape[1:], kv.key.dtype, kv.key.device) for kv in conditions),
                        valid_kv_len is not None,
                    )
                    if getattr(self, "_avatar_compile_layout", None) is None:
                        self._avatar_compile_layout = layout
                    if layout == self._avatar_compile_layout:
                        if self._compiled_avatar_forward is None:
                            from torch._inductor import config as inductor_config, list_mode_options

                            if (inductor_config.triton.cudagraphs
                                    or list_mode_options(self.compile_mode).get("triton.cudagraphs")):
                                raise ValueError("Avatar fast KV requires a compile mode with CUDA Graphs disabled")
                            self._compiled_avatar_forward = torch.compile(
                                self.forward_avatar_prepared, mode=self.compile_mode, dynamic=False, fullgraph=True,
                            )
                        return self._compiled_avatar_forward(
                            video, step, conditions, video_rope, current_start, valid_kv_len, write=write,
                        )
            return self.forward_avatar_prepared(
                video, step, conditions, video_rope, current_start, valid_kv_len, write=write,
            )
        forward = self.forward_avatar
        if self.compile_mode is not None and full_window:
            c_len = len(conditions[0].caption.key)
            c_max = len(self.c_embed.y_embedding)
            if not 1 <= c_len <= c_max:
                raise ValueError("Prompt length is outside the checkpoint's caption capacity")
            if c_len >= 2:
                for cond in conditions:
                    self._mark_avatar_kv_dynamic(cond.caption, 2, c_max)
            if self._compiled_avatar_forward is None:
                self._compiled_avatar_forward = torch.compile(
                    self.forward_avatar, mode=self.compile_mode, dynamic=False,
                )
            forward = self._compiled_avatar_forward
        return forward(video, step, conditions, cache, video_rope, history_rope, write=write)

    def forward_avatar_prepared(self, video, step: int, prepared_kv: tuple[KV, ...], video_rope, current_start: int,
                                valid_kv_len: Tensor | None = None, *, write: bool):
        video = self.patch_embed(video)
        saved = []
        for block, kv in zip(self.vidu_blocks, prepared_kv):
            video, raw = block(
                video, step, kv, (), video_rope, None, current_start=current_start, valid_kv_len=valid_kv_len,
            )
            if write:
                saved.append(raw)
        return self.final_layer(video, step), saved

    def forward_avatar(self, video, step, conditions, cache, video_rope, history_rope, *, write):
        video = self.patch_embed(video)
        saved = []
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            video, kv = block(video, step, condition, [part.video[i] for part in cache], video_rope, history_rope)
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def editing_step(self, video, source, step, pos, cache, *, cache_sink, write, layers=None):
        video = self.patch_embed(split_sequence(video, self.cp_group))
        source = self.patch_embed(split_sequence(source, self.cp_group))
        saved = []
        for i, block in enumerate(self.vidu_blocks):
            if layers is None:
                conditions, history, stage = self.static_conditions[i], [part[i] for part in cache], None
            else:
                conditions, history, stage = None, [], layers[i]
            video, source, video_kv = block.forward_editing(
                video, source, step, conditions, history, pos, cache_sink=cache_sink, stage=stage,
            )
            if write:
                saved.append(video_kv)
        video = gather_sequence(video, sequence_counts(pos.video.cos.shape[0], self.cp_group), self.cp_group)
        return self.final_layer(video, step).float(), saved

    def editing_denoise(self, video, source, pos, cache, *, cache_sink, layers=None):
        for step in range(len(self.timesteps) - 1, 0, -1):
            s, t = self.timesteps[step - 1], self.timesteps[step]
            velocity, current = self.editing_step(
                video.to(self.dtype), source, step, pos, cache, cache_sink=cache_sink, write=step == 1, layers=layers,
            )
            video = video + velocity * (s - t)
        return video, current

    def editing_graph_layout(self, grid: tuple[int, int]) -> EditingGraphLayout:
        return grid, tuple(tuple((t.shape, t.stride()) for kv in cond for t in kv) for cond in self.static_conditions)

    def replay_editing_graph(self, video, source, pos, cache, entry):
        if entry is None:
            n_video = len(video) + len(source) + sum(len(part[0].key) for part in cache)
            layers = tuple(EditingAttentionStage.allocate(cond, n_video) for cond in self.static_conditions)
            inputs = EditingGraphInputs(torch.empty_like(video), torch.empty_like(source), pos, layers)
        else:
            inputs = entry.inputs
        inputs.video.copy_(video)
        inputs.source.copy_(source)
        for i, (layer, cond) in enumerate(zip(inputs.layers, self.static_conditions, strict=True)):
            layer.refresh([part[i] for part in cache], cond, pos)
        if entry is None:
            # No per-chunk state is committed by warmup or capture.
            args = inputs.video, inputs.source, pos, ()
            with torch.cuda.device(video.device):
                caller = torch.cuda.current_stream()
                side = torch.cuda.Stream()
                side.wait_stream(caller)
                with torch.cuda.stream(side):
                    self.editing_denoise(*args, cache_sink=False, layers=inputs.layers)
                caller.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    output, current = self.editing_denoise(*args, cache_sink=False, layers=inputs.layers)
            entry = self.editing_graph = EditingGraph(
                self.editing_graph_layout(self.grid), graph, inputs, output, current,
            )
        entry.graph.replay()
        # Neither the returned video nor the cache may alias a later replay's writes.
        current = [KV(kv.key.clone(), kv.value.clone()) for kv in entry.current]
        return entry.output.clone(), current

    def _avatar_denoise_body(self, video, conditions, cache, video_rope, history_rope, clean_sink, current_start,
                             valid_kv_len=None):
        for step in range(len(self.timesteps) - 1, 0, -1):
            s, t = self.timesteps[step - 1], self.timesteps[step]
            velocity, new_video = self(
                video.to(self.dtype), step, conditions, cache, video_rope, history_rope,
                write=not clean_sink and step == 1, current_start=current_start, valid_kv_len=valid_kv_len,
            )
            video = video + velocity * (s - t)
        video = video.to(self.dtype)
        if clean_sink:
            _, new_video = self(
                video, 0, conditions, cache, video_rope, history_rope,
                write=True, current_start=current_start, valid_kv_len=valid_kv_len,
            )
        return video, new_video

    def _clear_avatar_denoise_graph(self) -> None:
        if getattr(self, "_avatar_denoise_graph", None) is not None:
            torch.cuda.synchronize(self.device)
            self._avatar_denoise_graph = None

    def avatar_denoise(self, video, conditions, cache, video_rope, history_rope, clean_sink=False, *,
                       current_start=None, valid_kv_len=None):
        full_window = len(cache) == self.sink_chunks + self.window_chunks
        if getattr(self, "avatar_cuda_graph", False) and current_start is not None and full_window and not clean_sink:
            kv_ptrs = tuple((kv.key.data_ptr(), kv.value.data_ptr()) for kv in conditions)
            valid_len_ptr = None if valid_kv_len is None else valid_kv_len.data_ptr()
            key = (
                video.shape, video.dtype, self.grid, current_start,
                len(history_rope.cos), len(conditions[0].key), tuple(conditions[0].key.shape[1:]),
                video_rope.cos.shape, kv_ptrs, valid_len_ptr,
            )
            entry = getattr(self, "_avatar_denoise_graph", None)
            if entry is None or entry.key != key:
                self._clear_avatar_denoise_graph()
                static_video = torch.empty_like(video)
                static_video.copy_(video)
                static_rope = (
                    RotaryPhases(video_rope.cos.clone(), video_rope.sin.clone(), video_rope.widths)
                    if hasattr(video_rope, "sin") else video_rope
                )
                with torch.cuda.device(video.device):
                    caller = torch.cuda.current_stream(video.device)
                    if getattr(self, "_avatar_graph_stream", None) is None:
                        self._avatar_graph_stream = torch.cuda.Stream(device=video.device)
                    stream = self._avatar_graph_stream
                    stream.wait_stream(caller)
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            self._avatar_denoise_body(
                                static_video, conditions, cache, static_rope, history_rope,
                                False, current_start, valid_kv_len,
                            )
                    caller.wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        out_video, out_new_kv = self._avatar_denoise_body(
                            static_video, conditions, cache, static_rope, history_rope,
                            False, current_start, valid_kv_len,
                        )
                entry = self._avatar_denoise_graph = AvatarDenoiseGraph(
                    key, graph, static_video, static_rope, out_video, out_new_kv,
                )
            entry.video.copy_(video)
            if hasattr(video_rope, "sin"):
                entry.rope.cos.copy_(video_rope.cos)
                entry.rope.sin.copy_(video_rope.sin)
            entry.graph.replay()
            return entry.output.clone(), [KV(kv.key.clone(), kv.value.clone()) for kv in entry.current]
        return self._avatar_denoise_body(
            video, conditions, cache, video_rope, history_rope, clean_sink, current_start, valid_kv_len,
        )

    def reset(self) -> None:
        self._caption_cache_prompt = None
        if self.vidu_blocks is not None:
            for block in self.vidu_blocks:
                block._cached_caption_output = None
                block.self_attention._cached_caption = None
        self.cache: tuple[ChunkKV, ...] = ()
        self.pending_i0_video_kv: list[KV] | None = None
        self.editing_cache: tuple[list[KV], ...] = ()
        self.static_conditions: tuple[EditingConditions, ...] = ()
        self.chunk_index = 0
        self.grid = self.prompt = self.generator = None

    def release(self) -> None:
        self.editing_graph = None
        self._clear_avatar_static_kv()
        self._avatar_graph_stream = None
        if self.task == "avatar":
            self.a_embed = None
        self.patch_embed = self.c_embed = self.timestep_embed = None
        self.vidu_blocks = self.final_layer = None
        self.path = None
        self.reset()

    def prepare_caption(self, request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest, prefill: bool) -> Tensor:
        prompt, mask = request.prompt, request.prompt_mask
        if prompt is None:
            if not prefill and mask is None:
                return self.prompt
            raise ValueError("Mini requires a prompt on prefill and whenever a mask is supplied")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(f"Mini prompt must have shape [1,T,{text_dim}] or [T,{text_dim}]")
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError("Prompt length is outside the checkpoint's caption capacity")
        return prompt.to(self.device, self.dtype, copy=True)

    def prepare_audio(self, request: ViduS3AvatarBackboneRequest, chunk: int) -> tuple[Tensor, Tensor]:
        features = []
        for value, channels in ((request.audio_ref, self.dac_channels), (request.speech_cond, self.speech_channels)):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
            features.append(value[0].T)
        dac, speech = features
        if len(dac) != len(speech):
            raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
        count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        if len(dac) != count:
            start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
            if (len(dac) - HEAD_AUDIO) % BODY_AUDIO or len(dac) < start + count:
                raise ValueError(f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline")
            dac, speech = dac[start:start + count], speech[start:start + count]
        dac = dac.to(self.device, self.dtype)
        return dac, torch.cat((dac, speech.to(self.device, self.dtype)), dim=-1)
