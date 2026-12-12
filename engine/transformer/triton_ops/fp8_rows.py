"""Per-row E4M3 quantization for row-scaled FP8 GEMMs."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _quantize_rows(
    X, QUANTIZED, SCALES, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    offsets = row * WIDTH + columns
    values = tl.load(X + offsets, columns < WIDTH, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0), 1e-6) / 448.0
    quantized = tl.clamp(values / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(QUANTIZED + offsets, quantized, columns < WIDTH)
    tl.store(SCALES + row, scale)


def quantize_rows(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return contiguous quantized rows and a column of FP32 scales."""
    if x.ndim != 2 or not x.is_cuda:
        raise ValueError("FP8 row quantization requires a CUDA matrix")
    x = x.contiguous()
    rows, width = x.shape
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    if rows:
        with torch.cuda.device(x.device):
            _quantize_rows[(rows,)](
                x, quantized, scales, width, triton.next_power_of_2(width), num_warps=4,
            )
    return quantized, scales
