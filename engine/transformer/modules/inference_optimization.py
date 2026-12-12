"""Opt-in inference optimizations for H200 / SM90 deployments."""
from __future__ import annotations

import torch
from torch import nn

from .quantized import Int8Linear


def use_bf16_mlps(model: nn.Module) -> int:
    """Dequantize stored W8 MLP weights once so MLP projections run on cuBLAS BF16 Tensor Cores.

    Retains the original checkpoint group scales while avoiding per-step A8
    dynamic quantization and small-tile Triton INT8 GEMM overhead.
    """
    converted = 0
    for name, module in tuple(model.named_modules()):
        if not isinstance(module, Int8Linear) or "_mlp." not in name:
            continue
        weight = module.weight
        rows, columns = weight.shape
        groups = module.weight_scale.shape[1]
        group_size = columns // groups
        dense_weight = (
            weight.reshape(rows, groups, group_size).float() * module.weight_scale[:, :, None]
        ).reshape(rows, columns).to(torch.bfloat16)
        with torch.device("meta"):
            dense = nn.Linear(columns, rows, bias=module.bias is not None, dtype=torch.bfloat16)
        dense.weight = nn.Parameter(dense_weight, requires_grad=False)
        if module.bias is not None:
            dense.bias = nn.Parameter(module.bias.detach().to(torch.bfloat16), requires_grad=False)
        parent_name, _, child_name = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child_name, dense)
        converted += 1
    return converted
