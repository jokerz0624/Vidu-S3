"""Two-pass per-head FP8 quantization and FA3 custom op for Refiner inference."""
import torch
import triton
import triton.language as tl


@triton.jit
def _head_amax(
    X, P, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
    BLOCKS: tl.constexpr, T: tl.constexpr, C: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    rows = block * T + tl.arange(0, T)
    cols = tl.arange(0, C)
    x = tl.load(
        X + batch * S0 + rows[:, None] * S1 + head * S2 + cols[None, :] * S3,
        (rows[:, None] < N) & (cols[None, :] < D),
        other=0,
    ).to(tl.float32)
    maximum = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
    tl.store(P + (batch * H + head) * BLOCKS + block, maximum)


@triton.jit
def _quantize(
    X, P, Y, S, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
    BLOCKS: tl.constexpr, R: tl.constexpr, T: tl.constexpr, C: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    chunks = tl.arange(0, R)
    parts = tl.load(P + (batch * H + head) * BLOCKS + chunks, chunks < BLOCKS, other=0)
    scale = tl.maximum(tl.max(parts, axis=0), 1e-6) / 448.0
    if block == 0:
        tl.store(S + batch * H + head, scale)
    rows = block * T + tl.arange(0, T)
    cols = tl.arange(0, C)
    valid = (rows[:, None] < N) & (cols[None, :] < D)
    x = tl.load(
        X + batch * S0 + rows[:, None] * S1 + head * S2 + cols[None, :] * S3,
        valid,
        other=0,
    ).to(tl.float32)
    y = tl.minimum(tl.maximum(tl.div_rn(x, scale), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Y + ((batch * N + rows[:, None]) * H + head) * D + cols[None, :], y, valid)


def quantize_per_head(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 4 or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected CUDA BF16/FP16 [B,N,H,D]")
    b, n, h, d = x.shape
    t = 64
    blocks = triton.cdiv(n, t)
    partial = torch.empty((b, h, blocks), device=x.device, dtype=torch.float32)
    scale = torch.empty((b, h), device=x.device, dtype=torch.float32)
    out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    grid = (blocks, h, b)
    _head_amax[grid](x, partial, n, h, d, *x.stride(), blocks, t, triton.next_power_of_2(d), num_warps=4)
    _quantize[grid](
        x, partial, out, scale, n, h, d, *x.stride(),
        blocks, triton.next_power_of_2(blocks), t, triton.next_power_of_2(d), num_warps=4,
    )
    return out, scale


@torch.library.custom_op("vidu::fa3_fp8_fast_nhd", mutates_args=(), device_types="cuda")
def fa3_fp8_fast_nhd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    from flash_attn_3.flash_attn_interface import flash_attn_func as fa3

    qf, qs = quantize_per_head(q)
    kf, ks = quantize_per_head(k)
    vf, vs = quantize_per_head(v)
    return fa3(qf, kf, vf, causal=False, q_descale=qs, k_descale=ks, v_descale=vs)


@fa3_fp8_fast_nhd.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return q.new_empty(q.shape, dtype=torch.bfloat16)
