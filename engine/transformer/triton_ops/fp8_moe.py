"""FP8 expert GEMMs in the existing Pro dispatch order."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from .moe import ExpertRouting, expert_tile_rows


@triton.jit
def _quantize_routed_rows(
    X, TOKENS, QUANTIZED, SCALES, K: tl.constexpr, GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(TOKENS + row) if GATHER else row
    columns = tl.arange(0, BLOCK)
    values = tl.load(
        X + source.to(tl.int64) * K + columns, columns < K, other=0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0), 1e-8) / 448.0
    quantized = tl.clamp(values / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(
        QUANTIZED + row.to(tl.int64) * K + columns, quantized, columns < K,
    )
    tl.store(SCALES + row, scale)


@triton.jit
def _grouped_matmul(
    X, X_SCALES, WEIGHT, WEIGHT_SCALES, OUTPUT, ROW_OFFSETS, TILE_OFFSETS,
    EXPERTS: tl.constexpr, K: tl.constexpr, N: tl.constexpr, STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        # Find the expert owning this tile, skipping experts with no routes.
        low, high = 0, EXPERTS
        for _ in tl.static_range(STEPS):
            middle = (low + high) // 2
            right = tl.load(TILE_OFFSETS + middle) <= tile
            low = tl.where(right, middle, low)
            high = tl.where(right, high, middle)
        expert = low.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first = tl.load(ROW_OFFSETS + expert)
        last = tl.load(ROW_OFFSETS + expert + 1)
        rows = first + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        column_tile = tl.program_id(0 if BLOCK_M == 64 else 1)
        columns = column_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        lanes = tl.arange(0, BLOCK_K)
        accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
        for start in range(0, K, BLOCK_K):
            channels = start + lanes
            x = tl.load(
                X + rows[:, None].to(tl.int64) * K + channels[None, :],
                (rows[:, None] < last) & (channels[None, :] < K), other=0.0,
            )
            weight = tl.load(
                WEIGHT + (expert * K + channels[:, None]) * N + columns[None, :],
                (channels[:, None] < K) & (columns[None, :] < N), other=0.0,
            )
            accumulator = tl.dot(x, weight, accumulator)
        x_scale = tl.load(X_SCALES + rows, rows < last, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + expert * N + columns, columns < N, other=0,
        )
        tl.store(
            OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
            accumulator * x_scale[:, None] * weight_scale[None, :],
            (rows[:, None] < last) & (columns[None, :] < N),
        )


def grouped_fp8_linear(
    x: Tensor, weight: Tensor, scale: Tensor, routing: ExpertRouting, *,
    gather: bool = False,
) -> Tensor:
    """Quantize and multiply routed rows, returning outputs in dispatch order."""
    experts, width, channels = weight.shape
    if x.shape[-1] != width:
        raise ValueError(f"Expected {width} input channels, got {x.shape[-1]}")
    rows = routing.token_indices.numel()
    output = x.new_empty((rows, channels))
    if not rows:
        return output

    x = x.contiguous()
    quantized = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    row_scale = torch.empty(rows, dtype=torch.float32, device=x.device)
    block_m = expert_tile_rows(rows, experts)
    tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
    column_tiles = triton.cdiv(channels, 64)
    grid = (column_tiles, tiles) if block_m == 64 else (tiles, column_tiles)
    with torch.cuda.device(x.device):
        _quantize_routed_rows[(rows,)](
            x, routing.token_indices, quantized, row_scale, width, gather,
            triton.next_power_of_2(width), num_warps=8 if width >= 8192 else 4,
        )
        _grouped_matmul[grid](
            quantized, row_scale, weight, scale, output, routing.row_offsets,
            routing.tile_offsets, experts, width, channels, experts.bit_length(),
            block_m, 64, 128, num_warps=4, num_stages=3,
        )
    return output
