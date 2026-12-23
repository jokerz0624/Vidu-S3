"""Wan2.2 / LightVAE channels_last_3d Triton fast path and steady T=3 CUDA Graph."""
from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

CACHE_T = 2
_TILE_ELEMENTS = 4096
_NUM_WARPS = 4
_PLANE_BLOCK = 4096


@triton.jit
def _normalize_cl(x, gamma, scale, eps, DTYPE: tl.constexpr, SILU: tl.constexpr):
    denom = tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), eps)
    inv_norm = 1.0 / denom
    v = x * inv_norm[:, None] * (gamma * scale)[None, :]
    if SILU:
        v = v / (1.0 + tl.exp(-v))
    return v.to(DTYPE)


@triton.jit
def _rms_norm_cl_kernel(
    X, GAMMA, BIAS, OUT,
    rows, scale, eps,
    C: tl.constexpr, BLOCK_C: tl.constexpr,
    SILU: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    col = tl.arange(0, BLOCK_C)
    row_mask = row < rows
    col_mask = col < C
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = row[:, None] * C + col[None, :]
    dtype = X.dtype.element_ty
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + col, mask=col_mask, other=0.0).to(tl.float32)
        x = (x + bias[None, :]).to(dtype).to(tl.float32)
    gamma = tl.load(GAMMA + col, mask=col_mask, other=0.0).to(tl.float32)
    v = _normalize_cl(x, gamma, scale, eps, dtype, SILU)
    tl.store(OUT + offsets, v, mask=mask)


@triton.jit
def _norm_cl_cat_time_kernel(
    X, GAMMA, BIAS, CACHE, OUT, KEEP,
    scale, eps, S, K0, K2,
    C: tl.constexpr, T: tl.constexpr, PAD: tl.constexpr, TC: tl.constexpr, TK: tl.constexpr,
    SILU: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_P: tl.constexpr,
):
    plane = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    c = tl.arange(0, BLOCK_C)
    mask = (row[:, None] < S) & (c[None, :] < C)
    frame = plane % (PAD + T)
    b = plane // (PAD + T)
    offset = row[:, None] * C + c[None, :]
    dtype = X.dtype.element_ty
    value = tl.full((BLOCK_P, BLOCK_C), 0, dtype)
    if frame >= PAD:
        x = tl.load(X + (b * T + frame - PAD) * S * C + offset, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(BIAS + c, mask=c < C, other=0.0).to(tl.float32)
            x = (x + bias[None, :]).to(dtype).to(tl.float32)
        gamma = tl.load(GAMMA + c, mask=c < C, other=0.0).to(tl.float32)
        value = _normalize_cl(x, gamma, scale, eps, dtype, SILU)
    elif TC > 0:
        cached_frame = frame - (PAD - TC)
        if cached_frame >= 0:
            value = tl.load(CACHE + b * K0 + cached_frame * K2 + offset, mask=mask, other=0.0)
    tl.store(OUT + plane * S * C + offset, value, mask=mask)
    if frame >= PAD + T - TK:
        keep_plane = b * TK + frame - (PAD + T - TK)
        tl.store(KEEP + keep_plane * S * C + offset, value, mask=mask)


@triton.jit
def _cat_time_cl_kernel(
    X, CACHE, OUT, KEEP,
    plane_size, blocks_per_plane, out_frames, cache_frames, zero_front_frames,
    keep_start, keep_frames,
    stride_x_batch, stride_x_frame,
    stride_c_batch, stride_c_frame,
    HAS_CACHE: tl.constexpr, HAS_KEEP: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    plane = pid // blocks_per_plane
    offsets = (pid % blocks_per_plane) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < plane_size
    frame = plane % out_frames
    batch = plane // out_frames
    src_frame = frame - zero_front_frames
    values = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    if src_frame >= cache_frames:
        values = tl.load(
            X + batch * stride_x_batch + (src_frame - cache_frames) * stride_x_frame + offsets,
            mask=mask,
            other=0,
        )
    elif HAS_CACHE and src_frame >= 0:
        values = tl.load(
            CACHE + batch * stride_c_batch + src_frame * stride_c_frame + offsets,
            mask=mask,
            other=0,
        )
    tl.store(OUT + plane * plane_size + offsets, values, mask=mask)
    if HAS_KEEP and frame >= keep_start:
        keep_plane = batch * keep_frames + (frame - keep_start)
        tl.store(KEEP + keep_plane * plane_size + offsets, values, mask=mask)


@triton.jit
def _add_bias_residual_cl_kernel(
    X, BX, H, BH, OUT,
    total, channels,
    HAS_BX: tl.constexpr, HAS_BH: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offsets < total
    ch = offsets % channels
    dtype = X.dtype.element_ty
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_BX:
        bx = tl.load(BX + ch, mask=mask, other=0.0).to(tl.float32)
        x = (x + bx).to(dtype).to(tl.float32)
    h = tl.load(H + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_BH:
        bh = tl.load(BH + ch, mask=mask, other=0.0).to(tl.float32)
        h = (h + bh).to(dtype).to(tl.float32)
    tl.store(OUT + offsets, (x + h).to(dtype), mask=mask)


@triton.jit
def _upsample2x_nhwc_kernel(
    X, OUT, channels, height, width, width_blocks,
    stride_x_b, stride_x_h, stride_x_w,
    BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    wb = pid % width_blocks
    rest = pid // width_blocks
    in_h = rest % height
    batch = rest // height
    cols = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    x_row = batch * stride_x_b + in_h * stride_x_h
    out_row_stride = (2 * width).to(tl.int64) * channels
    top = 2 * in_h
    left = 2 * cols
    batch_off = batch * 2 * height * out_row_stride
    for c0 in range(0, channels, BLOCK_C):
        chans = c0 + tl.arange(0, BLOCK_C)
        mask = (cols < width)[:, None] & (chans < channels)[None, :]
        vals = tl.load(X + x_row + cols[:, None] * stride_x_w + chans[None, :], mask=mask, other=0)
        first = batch_off + top * out_row_stride + left[:, None] * channels + chans[None, :]
        dx = channels
        dy = out_row_stride
        tl.store(OUT + first, vals, mask=mask)
        tl.store(OUT + first + dx, vals, mask=mask)
        tl.store(OUT + first + dy, vals, mask=mask)
        tl.store(OUT + first + dy + dx, vals, mask=mask)


@triton.jit
def _dup_up3d_add_cl_kernel(
    MAIN, SRC, BIAS, OUT,
    out_c, out_t, out_h, out_w, width_blocks, frame_offset,
    sm_b, sm_t, sm_h, sm_w,
    ss_b, ss_t, ss_h, ss_w,
    FT: tl.constexpr, FS: tl.constexpr, REPEATS: tl.constexpr,
    HAS_BIAS: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    wb = pid % width_blocks
    rest = pid // width_blocks
    oh = rest % out_h
    rest = rest // out_h
    ot = rest % out_t
    b = rest // out_t
    ut = ot + frame_offset
    st = ut // FT
    tr = ut % FT
    sh = oh // FS
    hr = oh % FS
    cols = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < out_w
    scols = cols // FS
    wr = cols % FS
    mp = b * sm_b + ot * sm_t + oh * sm_h + cols * sm_w
    sp = b * ss_b + st * ss_t + sh * ss_h + scols * ss_w
    dtype = MAIN.dtype.element_ty
    for c0 in range(0, out_c, BLOCK_C):
        ch = c0 + tl.arange(0, BLOCK_C)
        cm = ch < out_c
        mask = col_mask[:, None] & cm[None, :]
        offs = mp[:, None] + ch[None, :]
        m = tl.load(MAIN + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bi = tl.load(BIAS + ch, mask=cm, other=0.0).to(tl.float32)
            m = (m + bi[None, :]).to(dtype).to(tl.float32)
        sch = (((ch[None, :] * FT + tr) * FS + hr) * FS + wr[:, None]) // REPEATS
        s = tl.load(SRC + sp[:, None] + sch, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + offs, (m + s).to(dtype), mask=mask)


def rms_norm_cl(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    silu: bool = False,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    c = x.shape[1]
    if x.ndim == 5:
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        out = torch.empty_like(x)
        x_rows = x.permute(0, 2, 3, 4, 1).reshape(-1, c)
        o_rows = out.permute(0, 2, 3, 4, 1).reshape(-1, c)
    else:
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        out = torch.empty_like(x)
        x_rows = x.permute(0, 2, 3, 1).reshape(-1, c)
        o_rows = out.permute(0, 2, 3, 1).reshape(-1, c)
    rows = x_rows.shape[0]
    block_c = triton.next_power_of_2(c)
    block_p = max(1, _TILE_ELEMENTS // block_c)
    _rms_norm_cl_kernel[(triton.cdiv(rows, block_p),)](
        x_rows,
        gamma.reshape(-1).contiguous(),
        x_rows if bias is None else bias.contiguous(),
        o_rows,
        rows,
        float(scale),
        1e-12,
        C=c,
        BLOCK_C=block_c,
        SILU=silu,
        HAS_BIAS=bias is not None,
        BLOCK_P=block_p,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def norm_act_cat_time_cl(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    cache: torch.Tensor | None,
    pad_front: int,
    *,
    silu: bool = True,
    bias: torch.Tensor | None = None,
):
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        x = x.contiguous(memory_format=torch.channels_last_3d)
    b, c, t, h, w = x.shape
    tc = 0
    k0 = k2 = 0
    if cache is not None:
        if not cache.is_contiguous(memory_format=torch.channels_last_3d):
            cache = cache.contiguous(memory_format=torch.channels_last_3d)
        tc = cache.shape[2]
        k0, k2 = cache.stride(0), cache.stride(2)
    out_t = pad_front + t
    keep_t = min(CACHE_T, tc + t)
    block_c = triton.next_power_of_2(c)
    block_p = max(1, _TILE_ELEMENTS // block_c)
    tiles = triton.cdiv(h * w, block_p)
    out = torch.empty((b, c, out_t, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    keep = torch.empty((b, c, keep_t, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    _norm_cl_cat_time_kernel[(b * out_t, tiles)](
        x,
        gamma.reshape(-1).contiguous(),
        x if bias is None else bias.contiguous(),
        x if cache is None else cache,
        out,
        keep,
        float(scale),
        1e-12,
        h * w,
        k0,
        k2,
        C=c,
        T=t,
        PAD=pad_front,
        TC=tc,
        TK=keep_t,
        SILU=silu,
        HAS_BIAS=bias is not None,
        BLOCK_C=block_c,
        BLOCK_P=block_p,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out, keep


def cat_time_cl(x: torch.Tensor, cache: torch.Tensor | None, pad_front: int, keep_frames: int = CACHE_T):
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        x = x.contiguous(memory_format=torch.channels_last_3d)
    b, c, t, h, w = x.shape
    tc = 0
    sc0 = sc2 = 0
    if cache is not None:
        if not cache.is_contiguous(memory_format=torch.channels_last_3d):
            cache = cache.contiguous(memory_format=torch.channels_last_3d)
        tc = cache.shape[2]
        sc0, sc2 = cache.stride(0), cache.stride(2)
    out_t = pad_front + t
    zf = pad_front - tc
    kt = min(keep_frames, tc + t)
    plane_size = h * w * c
    bpp = triton.cdiv(plane_size, _PLANE_BLOCK)
    out = torch.empty((b, c, out_t, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    keep = torch.empty((b, c, kt, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    _cat_time_cl_kernel[(b * out_t * bpp,)](
        x,
        x if cache is None else cache,
        out,
        keep,
        plane_size,
        bpp,
        out_t,
        tc,
        zf,
        out_t - kt,
        kt,
        x.stride(0),
        x.stride(2),
        sc0,
        sc2,
        HAS_CACHE=cache is not None,
        HAS_KEEP=kt > 0,
        BLOCK=_PLANE_BLOCK,
        num_warps=8,
    )
    return out, keep


def add_bias_residual_cl(
    x: torch.Tensor,
    bx: torch.Tensor | None,
    h: torch.Tensor,
    bh: torch.Tensor | None,
) -> torch.Tensor:
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        x = x.contiguous(memory_format=torch.channels_last_3d)
    if not h.is_contiguous(memory_format=torch.channels_last_3d):
        h = h.contiguous(memory_format=torch.channels_last_3d)
    out = torch.empty_like(x)
    total = x.numel()
    _add_bias_residual_cl_kernel[(triton.cdiv(total, 512),)](
        x,
        x if bx is None else bx.contiguous(),
        h,
        h if bh is None else bh.contiguous(),
        out,
        total,
        x.shape[1],
        HAS_BX=bx is not None,
        HAS_BH=bh is not None,
        BLOCK=512,
        enable_fp_fusion=False,
    )
    return out


def upsample2x_nhwc(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous(memory_format=torch.channels_last)
    b, c, h, w = x.shape
    out = torch.empty((b, c, h * 2, w * 2), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    block_c = min(triton.next_power_of_2(c), 1024)
    block_w = max(1, 2048 // block_c)
    wb = triton.cdiv(w, block_w)
    _upsample2x_nhwc_kernel[(b * h * wb,)](
        x,
        out,
        c,
        h,
        w,
        wb,
        x.stride(0),
        x.stride(2),
        x.stride(3),
        BLOCK_W=block_w,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def dup_up3d_add_cl(
    main: torch.Tensor,
    src: torch.Tensor,
    ft: int,
    fs: int,
    repeats: int,
    first_chunk: bool,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if not main.is_contiguous(memory_format=torch.channels_last_3d):
        main = main.contiguous(memory_format=torch.channels_last_3d)
    if not src.is_contiguous(memory_format=torch.channels_last_3d):
        src = src.contiguous(memory_format=torch.channels_last_3d)
    out = torch.empty_like(main)
    b, oc, ot, oh, ow = main.shape
    fo = ft - 1 if first_chunk else 0
    block_c = min(triton.next_power_of_2(oc), 1024)
    block_w = max(1, _TILE_ELEMENTS // block_c)
    wb = triton.cdiv(ow, block_w)
    _dup_up3d_add_cl_kernel[(b * ot * oh * wb,)](
        main,
        src,
        main if bias is None else bias.contiguous(),
        out,
        oc,
        ot,
        oh,
        ow,
        wb,
        fo,
        main.stride(0),
        main.stride(2),
        main.stride(3),
        main.stride(4),
        src.stride(0),
        src.stride(2),
        src.stride(3),
        src.stride(4),
        FT=ft,
        FS=fs,
        REPEATS=repeats,
        HAS_BIAS=bias is not None,
        BLOCK_W=block_w,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def _conv3d_sp(conv, x, bias):
    return F.conv3d(x, conv.weight, bias, conv.stride, conv.padding, conv.dilation, conv.groups)


def ensure_wan_fastpath_layouts(wan_vae_model) -> None:
    """Ensure decoder weights stay channels_last_3d / channels_last (e.g. after sleep/resume)."""
    from .wan2_2 import CausalConv3d

    decoder = wan_vae_model.decoder
    for m in decoder.modules():
        if isinstance(m, CausalConv3d):
            m.enable_native_spatial_padding_and_channels_last()
        elif isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last_3d)
        elif isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)


def reset_wan_fastpath_graph(wan_vae_model) -> None:
    """Release any captured steady-state decoder CUDA Graph safely before device moves or teardown."""
    state = getattr(wan_vae_model, "_fastpath_graph_state", None)
    if state is None:
        return
    if state.get("graph") is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    for key in ("graph", "key", "in_x", "in_cache", "out_y", "out_cache"):
        if key in state:
            state[key] = None


def apply_wan_fastpath(wan_vae_model, *, use_cuda_graph: bool = False) -> None:
    """Patch WanVAE_.decoder with channels_last_3d Triton fast path and optional steady T=3 CUDA Graph."""
    from .wan2_2 import AttentionBlock, CausalConv3d, Resample, ResidualBlock, Up_ResidualBlock

    decoder = wan_vae_model.decoder
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 10
    ensure_wan_fastpath_layouts(wan_vae_model)

    def fast_resblock_forward(self, x, feat_cache=None, feat_idx=[0]):
        if isinstance(self.shortcut, CausalConv3d):
            h = _conv3d_sp(self.shortcut, x, None)
            bh = self.shortcut.bias
        else:
            h = x
            bh = None
        norm1, act1, conv1, norm2, act2, dropout, conv2 = self.residual
        if feat_cache is not None:
            idx1 = feat_idx[0]
            c1 = feat_cache[idx1] if isinstance(feat_cache[idx1], torch.Tensor) else None
            in1, keep1 = norm_act_cat_time_cl(x, norm1.gamma, norm1.scale, c1, conv1._padding[4], silu=True, bias=None)
            feat_cache[idx1] = keep1
            feat_idx[0] += 1
            y = _conv3d_sp(conv1, in1, None)

            idx2 = feat_idx[0]
            c2 = feat_cache[idx2] if isinstance(feat_cache[idx2], torch.Tensor) else None
            in2, keep2 = norm_act_cat_time_cl(y, norm2.gamma, norm2.scale, c2, conv2._padding[4], silu=True, bias=conv1.bias)
            feat_cache[idx2] = keep2
            feat_idx[0] += 1
            out = _conv3d_sp(conv2, in2, None)
            return add_bias_residual_cl(out, conv2.bias, h, bh)
        y = _conv3d_sp(conv1, rms_norm_cl(x, norm1.gamma, norm1.scale, silu=True), None)
        y = rms_norm_cl(y, norm2.gamma, norm2.scale, silu=True, bias=conv1.bias)
        out = _conv3d_sp(conv2, y, None)
        return add_bias_residual_cl(out, conv2.bias, h, bh)

    def fast_resample_forward(self, x, feat_cache=None, feat_idx=[0], return_bias: bool = False):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                is_rep = isinstance(feat_cache[idx], str) and feat_cache[idx] == "Rep"
                prev = None if is_rep else feat_cache[idx]
                in_t, keep_t = cat_time_cl(x, prev, self.time_conv._padding[4], keep_frames=CACHE_T)
                if keep_t.shape[2] < CACHE_T and is_rep:
                    keep_t = torch.cat([torch.zeros_like(keep_t), keep_t], dim=2).contiguous(
                        memory_format=torch.channels_last_3d
                    )
                x = _conv3d_sp(self.time_conv, in_t, self.time_conv.bias)
                feat_cache[idx] = keep_t
                feat_idx[0] += 1
                out_t = torch.empty((b, c, t * 2, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
                out_t[:, :, 0::2].copy_(x[:, :c])
                out_t[:, :, 1::2].copy_(x[:, c:])
                x = out_t
        t = x.shape[2]
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        x2d = x.as_strided((b * t, c, h, w), (h * w * c, 1, w * c, c))
        pending_bias = None
        if isinstance(self.resample, nn.Sequential) and len(self.resample) == 2 and isinstance(self.resample[1], nn.Conv2d):
            up_x = upsample2x_nhwc(x2d)
            conv2d = self.resample[1]
            if return_bias and conv2d.bias is not None:
                x2d = F.conv2d(up_x, conv2d.weight, None, conv2d.stride, conv2d.padding, conv2d.dilation, conv2d.groups)
                pending_bias = conv2d.bias
            else:
                x2d = F.conv2d(up_x, conv2d.weight, conv2d.bias, conv2d.stride, conv2d.padding, conv2d.dilation, conv2d.groups)
        else:
            x2d = self.resample(x2d)
        _, c2, h2, w2 = x2d.shape
        if not x2d.is_contiguous(memory_format=torch.channels_last):
            x2d = x2d.contiguous(memory_format=torch.channels_last)
        x = x2d.as_strided((b, c2, t, h2, w2), (t * h2 * w2 * c2, 1, h2 * w2 * c2, w2 * c2, c2))
        return (x, pending_bias) if return_bias else x

    def fast_up_resblock_forward(self, x, feat_cache=None, feat_idx=[0], first_chunk: bool = False):
        src = x
        x_main = x
        pending_bias = None
        for idx_m, module in enumerate(self.upsamples):
            if self.avg_shortcut is not None and idx_m == len(self.upsamples) - 1 and isinstance(module, Resample):
                x_main, pending_bias = module(x_main, feat_cache, feat_idx, return_bias=True)
            else:
                x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            sc = self.avg_shortcut
            return dup_up3d_add_cl(x_main, src, sc.factor_t, sc.factor_s, sc.repeats, first_chunk, bias=pending_bias)
        return x_main

    def fast_attn_forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        x2d = x.as_strided((b * t, c, h, w), (h * w * c, 1, w * c, c))
        x2d = rms_norm_cl(x2d, self.norm.gamma, self.norm.scale, silu=False)
        qkv = self.to_qkv(x2d)
        q, k, v = qkv.permute(0, 2, 3, 1).reshape(b * t, 1, h * w, 3 * c).chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.squeeze(1).reshape(b * t, h, w, c).permute(0, 3, 1, 2)
        out = self.proj(out)
        if not out.is_contiguous(memory_format=torch.channels_last):
            out = out.contiguous(memory_format=torch.channels_last)
        out5d = out.as_strided((b, c, t, h, w), (t * h * w * c, 1, h * w * c, w * c, c))
        return out5d + identity

    def fast_decoder_forward(self, x, feat_cache=None, feat_idx=[0], first_chunk: bool = False):
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        if feat_cache is not None:
            idx = feat_idx[0]
            prev = feat_cache[idx] if isinstance(feat_cache[idx], torch.Tensor) else None
            in0, keep0 = cat_time_cl(x, prev, self.conv1._padding[4], keep_frames=CACHE_T)
            x = _conv3d_sp(self.conv1, in0, self.conv1.bias)
            feat_cache[idx] = keep0
            feat_idx[0] += 1
        else:
            x = _conv3d_sp(self.conv1, x, self.conv1.bias)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, ResidualBlock) and feat_cache is not None else layer(x)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk) if feat_cache is not None else layer(x)
        h_norm, h_act, h_conv = self.head
        if feat_cache is not None:
            idx = feat_idx[0]
            prev = feat_cache[idx] if isinstance(feat_cache[idx], torch.Tensor) else None
            inh, keeph = norm_act_cat_time_cl(x, h_norm.gamma, h_norm.scale, prev, h_conv._padding[4], silu=True, bias=None)
            feat_cache[idx] = keeph
            feat_idx[0] += 1
            x = _conv3d_sp(h_conv, inh, h_conv.bias)
        else:
            x = _conv3d_sp(h_conv, rms_norm_cl(x, h_norm.gamma, h_norm.scale, silu=True), h_conv.bias)
        return x

    for m in decoder.modules():
        if isinstance(m, ResidualBlock):
            m.forward = types.MethodType(fast_resblock_forward, m)
        elif isinstance(m, Resample):
            m.forward = types.MethodType(fast_resample_forward, m)
        elif isinstance(m, Up_ResidualBlock):
            m.forward = types.MethodType(fast_up_resblock_forward, m)
        elif isinstance(m, AttentionBlock):
            m.forward = types.MethodType(fast_attn_forward, m)
    decoder.forward = types.MethodType(fast_decoder_forward, decoder)
    wan_vae_model.stream_temporal_batch = True

    from .wan2_2 import count_conv3d

    shortcut_convs = sum(
        1 for m in decoder.modules() if isinstance(m, ResidualBlock) and isinstance(m.shortcut, CausalConv3d)
    )
    active_slots = max(0, count_conv3d(decoder) - shortcut_convs)
    state = {
        "graph": None,
        "key": None,
        "in_x": None,
        "in_cache": None,
        "out_y": None,
        "out_cache": None,
        "active_slots": active_slots,
    }
    wan_vae_model._fastpath_graph_state = state

    if use_cuda_graph:
        def graphed_steady_decoder(x, feat_cache=None, feat_idx=[0], first_chunk: bool = False):
            n_slots = state["active_slots"]
            ready = (
                not first_chunk
                and feat_cache is not None
                and n_slots is not None
                and 0 < n_slots <= len(feat_cache)
                and all(isinstance(c, torch.Tensor) and c.shape[2] == CACHE_T for c in feat_cache[:n_slots])
            )
            if not ready:
                out = decoder.forward(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
                if feat_cache is not None and feat_idx[0] > 0:
                    state["active_slots"] = feat_idx[0]
                return out
            active = feat_cache[:n_slots]
            key = (tuple(x.shape), x.dtype, x.device, tuple(tuple(c.shape) for c in active))
            if state["graph"] is None or state["key"] != key:
                if state["graph"] is not None:
                    torch.cuda.synchronize(x.device)
                    for k in ("graph", "key", "in_x", "in_cache", "out_y", "out_cache"):
                        state[k] = None
                in_x = x.contiguous(memory_format=torch.channels_last_3d).clone()
                in_cache = [c.contiguous(memory_format=torch.channels_last_3d).clone() for c in active]
                for _ in range(2):
                    tmp_cache = [c.clone() for c in in_cache]
                    _ = decoder.forward(in_x, feat_cache=tmp_cache, feat_idx=[0], first_chunk=False)
                torch.cuda.synchronize(x.device)
                g = torch.cuda.CUDAGraph()
                work_cache = list(in_cache)
                with torch.cuda.graph(g):
                    out_y = decoder.forward(in_x, feat_cache=work_cache, feat_idx=[0], first_chunk=False)
                    for dst, src in zip(in_cache, work_cache):
                        dst.copy_(src)
                state.update(graph=g, key=key, in_x=in_x, in_cache=in_cache, out_y=out_y, out_cache=work_cache)
            state["in_x"].copy_(x)
            for i, (dst, src) in enumerate(zip(state["in_cache"], active)):
                if src is not dst:
                    dst.copy_(src)
                feat_cache[i] = dst
            feat_idx[0] = n_slots
            state["graph"].replay()
            return state["out_y"]

        wan_vae_model._stream_steady_decoder = graphed_steady_decoder
    else:
        wan_vae_model._stream_steady_decoder = None
