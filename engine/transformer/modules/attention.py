"""Attention for Avatar and Refiner, with optional FlashAttention-3 on Hopper (SM90)."""

import os

import torch
from flash_attn import flash_attn_func
from sageattention import sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp8_cuda_sm90
from torch import Tensor

_FA3_KVCACHE_FN = None


def fa3_supports_varlen() -> bool:
    """Return True when the active FA3 backend was compiled with varlen/seqused_k support."""
    if os.environ.get("VIDU_ATTENTION_BACKEND", "sage") != "fa3":
        return False
    try:
        import flash_attn_config

        if flash_attn_config.CONFIG.get("build_flags", {}).get("FLASHATTENTION_DISABLE_VARLEN", False):
            return False
    except ImportError:
        pass
    try:
        from flash_attn_3.flash_attn_interface import flash_attn_with_kvcache

        return callable(flash_attn_with_kvcache)
    except ImportError:
        return False


def fa3_kvcache_attention(q: Tensor, k_cache: Tensor, v_cache: Tensor, cache_seqlens: Tensor) -> Tensor:
    """Run FA3 non-causal attention over the valid prefix [0 : cache_seqlens] of fixed-capacity KV buffers."""
    global _FA3_KVCACHE_FN
    if _FA3_KVCACHE_FN is None:
        from flash_attn_3.flash_attn_interface import flash_attn_with_kvcache

        _FA3_KVCACHE_FN = flash_attn_with_kvcache
    return _FA3_KVCACHE_FN(
        q, k_cache, v_cache, cache_seqlens=cache_seqlens, causal=False, num_splits=1,
    )


def sage_attention(q: Tensor, k: Tensor, v: Tensor, *, tensor_layout: str = "NHD") -> Tensor:
    backend = os.environ.get("VIDU_ATTENTION_BACKEND", "sage")
    if backend == "fa3":
        from flash_attn_3.flash_attn_interface import flash_attn_func as fa3

        if tensor_layout == "HND":
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        elif tensor_layout != "NHD":
            raise ValueError(f"Invalid attention tensor layout: {tensor_layout}")
        out = fa3(q, k, v, causal=False)
        return out.transpose(1, 2) if tensor_layout == "HND" else out
    if backend != "sage":
        raise ValueError(f"Unknown attention backend: {backend!r} (expected 'sage' or 'fa3')")
    capability = torch.cuda.get_device_capability(q.device)
    with torch.cuda.device(q.device):
        if capability == (9, 0):
            return sageattn_qk_int8_pv_fp8_cuda_sm90(
                q, k, v, tensor_layout=tensor_layout, is_causal=False,
                qk_quant_gran="per_thread", pv_accum_dtype="fp32+fp32", smooth_k=True,
            )
        if capability in ((8, 9), (12, 0), (12, 1)):
            # Sage's supported Blackwell quantizer uses per-warp Q/K blocks.
            granularity = "per_thread" if capability == (8, 9) else "per_warp"
            return sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, tensor_layout=tensor_layout, is_causal=False,
                qk_quant_gran=granularity, pv_accum_dtype="fp32+fp32", smooth_k=True, smooth_v=False,
            )
        if capability in ((10, 0), (10, 3)):
            if tensor_layout == "NHD":
                return flash_attn_func(q, k, v, causal=False)
            if tensor_layout == "HND":
                result = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False)
                return result.transpose(1, 2)
            raise ValueError(f"Invalid attention tensor layout: {tensor_layout}")
    raise NotImplementedError(f"Avatar and Refiner attention is unavailable for SM{capability[0]}{capability[1]}")
