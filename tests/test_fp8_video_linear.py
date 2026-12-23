"""Check FP8 projection selection and weight conversion on CPU."""

import torch
from torch import nn

from engine.transformer.modules.inference_optimization import (
    FP8GroupedVideoLinear,
    FP8VideoLinear,
    use_fp8_video_projections,
    use_pro_fp8_video_projections,
)
from engine.transformer.modules.moe import GroupedBF16Linear
from engine.transformer.modules.quantized import Int8Linear
from engine.transformer.modules.refiner import RefinerAttention


def _block():
    block = nn.Module()
    block.x_mlp = nn.Sequential(nn.Linear(64, 4), nn.Linear(4, 64))
    block.a_mlp = nn.Sequential(nn.Linear(64, 4))
    block.c_mlp = nn.Sequential(nn.Linear(64, 4))
    block.modulation = nn.Linear(64, 4)
    block.self_attention = nn.Module()
    for branch in ("x", "a", "c"):
        setattr(block.self_attention, f"{branch}_qkv", Int8Linear(64, 192))
        setattr(block.self_attention, f"{branch}_proj", nn.Linear(64, 64))
    block.self_attention.x_qkv.weight.fill_(2)
    block.self_attention.x_qkv.weight_scale.fill_(0.25)
    return block


def test_mini_quantizes_only_video_projections():
    model = nn.Sequential(_block())
    expected = {"0.x_mlp.0", "0.x_mlp.1", "0.self_attention.x_qkv", "0.self_attention.x_proj"}
    original = dict(model.named_modules())
    assert use_fp8_video_projections(model) == len(expected)
    for name, module in model.named_modules():
        if name in expected:
            assert isinstance(module, FP8VideoLinear)
        else:
            assert module is original[name]
    projection = model[0].self_attention.x_qkv
    reconstructed = projection.fp8_weight.float() * projection.fp8_scale
    torch.testing.assert_close(reconstructed, torch.full((192, 64), 0.5))
    assert use_fp8_video_projections(model) == 0


def test_fp8_cpu_weight_construction():
    weight = torch.tensor([[3.0, -1.5, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
    bias = torch.tensor([1.0, -2.0], requires_grad=True)
    module = FP8VideoLinear(weight, bias)
    assert module.fp8_weight.dtype == torch.float8_e4m3fn
    assert module.fp8_scale.dtype == torch.float32
    assert module.fp8_scale.shape == (2, 1)
    assert torch.all(module.fp8_scale > 0)
    torch.testing.assert_close(module.fp8_weight.float() * module.fp8_scale, weight.detach())
    torch.testing.assert_close(module.bias, bias.detach().bfloat16())
    assert not list(module.parameters())
    assert all(not buffer.requires_grad for buffer in module.buffers())


def test_refiner_fp8_projections_use_sequence_layout(monkeypatch):
    attention = RefinerAttention(64, 1, avatar=False, quantized=True, quantized_cp_rank=0)
    attention.x_qkv = FP8VideoLinear(torch.ones(192, 64))
    attention.x_proj = FP8VideoLinear(torch.ones(64, 64))

    def forward(module, inputs):
        weight = module.fp8_weight.float() * module.fp8_scale
        return torch.nn.functional.linear(inputs, weight)

    monkeypatch.setattr(FP8VideoLinear, "forward", forward)
    x = torch.ones(2, 3, 64)
    qkv = attention.project_qkv(x, attention.x_qkv, (3,))
    assert qkv.shape == (3, 1, 2, 3, 64)
    out = attention.project_output(qkv[..., 0, :], attention.x_proj, (3,))
    torch.testing.assert_close(out, torch.full_like(x, 64 * 64))


def test_pro_quantizes_video_experts_and_preserves_routing():
    block = _block()
    block.self_attention.x_qkv = nn.Linear(64, 192)
    block.x_mlp.experts = GroupedBF16Linear(2, 4, 3)
    block.x_mlp.router = nn.Sequential(nn.Linear(4, 2))
    block.a_mlp.experts = GroupedBF16Linear(2, 4, 3)
    with torch.no_grad():
        block.x_mlp.experts.weight.fill_(2)
    model = nn.Sequential(block)
    original = dict(model.named_modules())
    assert use_pro_fp8_video_projections(model) == {"linear": 4, "expert": 1}
    dense = {"0.x_mlp.0", "0.x_mlp.1", "0.self_attention.x_qkv", "0.self_attention.x_proj"}
    for name, module in model.named_modules():
        if name == "0.x_mlp.experts":
            assert isinstance(module, FP8GroupedVideoLinear)
        elif name in dense:
            assert isinstance(module, FP8VideoLinear)
        else:
            assert module is original[name]
    experts = block.x_mlp.experts
    assert experts.fp8_scale.shape == (2, 3)
    restored = experts.fp8_weight.float() * experts.fp8_scale[:, None, :]
    torch.testing.assert_close(restored, torch.full((2, 4, 3), 2.0))


def test_refiner_fp8_attention_dispatch_and_meta_contract(monkeypatch):
    from types import SimpleNamespace

    from engine.transformer.modules import refiner as refiner_mod
    from engine.transformer.modules.refiner import RefinerBlock
    from engine.transformer.triton_ops.fa3_quantize import fa3_fp8_fast_nhd

    default_block = RefinerBlock(64, 2, 128, avatar=False, quantized=False)
    assert default_block.self_attention.fp8_attention is False

    fp8_block = RefinerBlock(64, 2, 128, avatar=False, quantized=False, fp8_attention=True)
    attn = fp8_block.self_attention
    assert attn.fp8_attention is True

    calls = []

    def fake_fa3_fp8(q, k, v):
        calls.append((q.shape, k.shape, v.shape))
        return q.to(torch.bfloat16)

    monkeypatch.setattr(refiner_mod, "fa3_fp8_fast_nhd", fake_fa3_fp8)
    monkeypatch.setattr(refiner_mod, "apply_rotary", lambda x, rope, output_dtype=None: x.to(output_dtype or x.dtype))
    monkeypatch.setattr(refiner_mod, "sage_attention", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected sage_attention")))

    video = torch.randn(1, 5, 64, dtype=torch.bfloat16)
    rope = SimpleNamespace(cos=torch.zeros(5, 16))
    out, audio_out = attn(video, None, rope, None)
    assert audio_out is None
    assert out.shape == (1, 5, 64)
    # Transposed from HND [B=1, H=2, N=5, D=32] to NHD [B=1, N=5, H=2, D=32].
    assert calls == [((1, 5, 2, 32), (1, 5, 2, 32), (1, 5, 2, 32))]

    # Verify the custom_op fake kernel preserves shape and produces BF16 on meta tensors.
    q_meta = torch.empty((1, 5, 2, 32), device="meta", dtype=torch.float16)
    out_meta = fa3_fp8_fast_nhd(q_meta, q_meta, q_meta)
    assert out_meta.shape == (1, 5, 2, 32)
    assert out_meta.dtype == torch.bfloat16
