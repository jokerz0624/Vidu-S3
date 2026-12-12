"""Opt-in inference optimizations for H200 / SM90 deployments."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .quantized import Int8Linear


def _dequantize_int8_weight(module: Int8Linear) -> Tensor:
    rows, columns = module.weight.shape
    groups = module.weight_scale.shape[1]
    grouped = module.weight.reshape(rows, groups, columns // groups).float()
    weight = grouped * module.weight_scale[:, :, None]
    return weight.reshape(rows, columns).to(torch.bfloat16)


def use_bf16_mlps(model: nn.Module) -> int:
    """Dequantize stored W8 MLP weights once so MLP projections run on cuBLAS BF16 Tensor Cores.

    Retains the original checkpoint group scales while avoiding per-step A8
    dynamic quantization and small-tile Triton INT8 GEMM overhead.
    """
    converted = 0
    for name, module in tuple(model.named_modules()):
        if not isinstance(module, Int8Linear) or "_mlp." not in name:
            continue
        rows, columns = module.weight.shape
        dense_weight = _dequantize_int8_weight(module)
        with torch.device("meta"):
            dense = nn.Linear(columns, rows, bias=module.bias is not None, dtype=torch.bfloat16)
        dense.weight = nn.Parameter(dense_weight, requires_grad=False)
        if module.bias is not None:
            dense.bias = nn.Parameter(module.bias.detach().to(torch.bfloat16), requires_grad=False)
        parent_name, _, child_name = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child_name, dense)
        converted += 1
    return converted


class FP8VideoLinear(nn.Module):
    """Store E4M3 weights with one FP32 scale per output channel."""

    def __init__(self, weight: Tensor, bias: Tensor | None = None):
        super().__init__()
        weight = weight.detach()
        if weight.is_cuda:
            from ..triton_ops.fp8_rows import quantize_rows

            quantized, scale = quantize_rows(weight.to(torch.bfloat16))
        else:
            values = weight.float()
            scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
            quantized = (values / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.register_buffer("fp8_weight", quantized)
        self.register_buffer("fp8_scale", scale)
        self.register_buffer("bias", None if bias is None else bias.detach().to(torch.bfloat16))

    def forward(self, x: Tensor) -> Tensor:
        from ..triton_ops.fp8_rows import quantize_rows

        shape = x.shape
        rows = x.reshape(-1, shape[-1]).to(torch.bfloat16)
        quantized, scale = quantize_rows(rows)
        output = torch._scaled_mm(
            quantized, self.fp8_weight.t(), scale_a=scale, scale_b=self.fp8_scale.t(),
            out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*shape[:-1], self.fp8_weight.shape[0]).to(x.dtype)


def _is_video_projection(name: str) -> bool:
    parts = name.split(".")
    return "x_mlp" in parts[:-1] or parts[-2:] in (
        ["self_attention", "x_qkv"], ["self_attention", "x_proj"],
    )


def use_fp8_video_projections(model: nn.Module) -> int:
    """Quantize video MLP and self-attention projections, preserving audio, text, and modulation."""
    converted = 0
    for name, module in tuple(model.named_modules()):
        if not _is_video_projection(name) or not isinstance(module, (Int8Linear, nn.Linear)):
            continue
        weight = _dequantize_int8_weight(module) if isinstance(module, Int8Linear) else module.weight
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, FP8VideoLinear(weight, module.bias))
        converted += 1
    return converted


class FP8GroupedVideoLinear(nn.Module):
    """Store E4M3 expert weights with a scale per expert and output channel."""

    def __init__(self, weight: Tensor):
        super().__init__()
        weight = weight.detach()
        experts, _, channels = weight.shape
        quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
        scales = torch.empty((experts, channels), dtype=torch.float32, device=weight.device)
        # Convert one expert at a time to bound the temporary FP32 allocation.
        for expert, source in enumerate(weight):
            values = source.float()
            scale = values.abs().amax(dim=0).clamp_min(1e-8) / 448.0
            quantized[expert].copy_((values / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            scales[expert].copy_(scale)
        self.register_buffer("fp8_weight", quantized)
        self.register_buffer("fp8_scale", scales)

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from ..triton_ops.fp8_moe import grouped_fp8_linear

        return grouped_fp8_linear(x, self.fp8_weight, self.fp8_scale, routing, gather=gather)


def use_pro_fp8_video_projections(model: nn.Module) -> dict[str, int]:
    """Quantize Pro's BF16 video projections and experts, retaining BF16 routers."""
    from .moe import GroupedBF16Linear

    counts = {"linear": 0, "expert": 0}
    for name, module in tuple(model.named_modules()):
        if not _is_video_projection(name) or "router" in name.split("."):
            continue
        if isinstance(module, GroupedBF16Linear):
            replacement = FP8GroupedVideoLinear(module.weight)
            counts["expert"] += 1
        elif isinstance(module, nn.Linear):
            replacement = FP8VideoLinear(module.weight, module.bias)
            counts["linear"] += 1
        else:
            continue
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, replacement)
    return counts
