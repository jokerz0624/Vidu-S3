"""CPU regressions for the full Wan2.2 streaming decoder."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from engine.video_vae.wvae.wan2_2 import (
    CausalConv3d,
    Resample,
    Upsample,
    WAN22_DECODE_HALO_ENV,
    Wan2_2_VAE,
    WanVAE_,
    _cache_tail,
    resolve_wan22_decode_halo,
)
from engine.video_vae.wvae.wvae_processor import WVAEProcessor


@pytest.mark.parametrize("right", [1, 2])
def test_native_padding_preserves_temporal_context(right):
    x = torch.randn(1, 2, 3, 5, 7)
    conv = CausalConv3d(2, 4, 3, padding=(1, 1, 2))
    conv._padding = (2, right, 1, 1, 2, 0)
    caches = (None, x[:, :, :1], x[:, :, :2], x)
    expected = [conv(x, cache) for cache in caches]

    conv.enable_native_spatial_padding_and_channels_last()
    conv.enable_native_spatial_padding_and_channels_last()

    assert conv.padding == ((0, 1, 2) if right == 2 else (0, 0, 0))
    assert conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
    for cache, reference in zip(caches, expected):
        torch.testing.assert_close(conv(x, cache), reference)


def test_cached_conv_skips_empty_padding_and_uses_channels_last():
    conv = CausalConv3d(2, 4, 3, padding=1)
    x = torch.randn(1, 2, 3, 5, 7)
    cache = x[:, :, :2]
    expected = conv(x, cache)
    conv.enable_native_spatial_padding_and_channels_last()

    with (
        patch("torch.nn.functional.pad", side_effect=AssertionError("unexpected padding")),
        patch.object(nn.Conv3d, "forward", wraps=nn.Conv3d.forward.__get__(conv)) as forward,
    ):
        torch.testing.assert_close(conv(x, cache), expected)
        assert forward.call_args.args[0].is_contiguous(memory_format=torch.channels_last_3d)


def test_single_image_conv2d_keeps_native_spatial_padding():
    conv = CausalConv3d(2, 4, 3, padding=(1, 1, 2))
    x = torch.randn(1, 2, 1, 5, 7)
    expected = conv(x)
    conv.enable_native_spatial_padding_and_channels_last()
    conv._single_image_conv2d = True
    torch.testing.assert_close(conv(x), expected)


def test_upsample_preserves_bf16_without_cast():
    upsample = Upsample(scale_factor=2, mode="nearest-exact")
    x = torch.randn(2, 3, 4, 5, dtype=torch.bfloat16)
    with patch.object(nn.Upsample, "forward", wraps=nn.Upsample.forward.__get__(upsample)) as forward:
        expected = upsample(x)
        assert forward.call_args.args[0].dtype == torch.float32
        upsample._native_bf16 = True
        torch.testing.assert_close(upsample(x), expected, rtol=0, atol=0)
        assert forward.call_args.args[0] is x


@torch.no_grad()
def test_resample_cache_transitions_compile_as_full_graph(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_is_compiled", lambda: False)
    monkeypatch.setattr(torch._C, "_ensureCUDADeviceGuardSet", lambda: None)

    resample = Resample(1, mode="upsample3d")
    # Emit the previous and current frames and perform identity spatial convolution.
    resample.time_conv.weight.zero_()
    resample.time_conv.weight[0, 0, 1, 0, 0] = 1
    resample.time_conv.weight[1, 0, 2, 0, 0] = 1
    resample.time_conv.bias.zero_()
    resample.resample[1].weight.zero_()
    resample.resample[1].weight[0, 0, 1, 1] = 1
    resample.resample[1].bias.zero_()
    compiled = torch.compile(resample, backend="eager", fullgraph=True)
    frame = torch.arange(1, 7, dtype=torch.float32).reshape(1, 1, 1, 2, 3)
    cache = [None]
    for index, expected_frames in enumerate(((1,), (0, 2), (2, 3)), start=1):
        feature_index = [0]
        actual = compiled(index * frame, cache, feature_index)
        expected = torch.cat([value * frame for value in expected_frames], dim=2)
        torch.testing.assert_close(actual, expected.repeat_interleave(2, 3).repeat_interleave(2, 4))
        assert feature_index == [1]
        if index == 1:
            assert cache[0] == "Rep"
        else:
            expected_cache = torch.cat([value * frame for value in expected_frames], dim=2)
            torch.testing.assert_close(cache[0], expected_cache)


@pytest.mark.parametrize(
    "light, optimization, world_size",
    [
        (False, "baseline", 4),
        (True, "baseline", 4),
        (True, "temporal_channels_last", 4),
        (True, "compile_temporal_channels_last", 4),
        (True, "compile_temporal_channels_last", 2),
        (False, "compile_steady_temporal_channels_last", 4),
    ],
)
def test_processor_enables_b2_for_compiled_decoders(light, optimization, world_size, capsys):
    optimized = optimization != "baseline"
    compiled = optimization in (
        "compile_steady_temporal_channels_last",
        "compile_temporal_channels_last",
    )
    b2 = compiled
    conv = CausalConv3d(2, 4, 3, padding=1)
    plain = nn.Conv3d(4, 4, 3)
    upsample = Upsample(scale_factor=2)
    encoder = CausalConv3d(2, 4, 3, padding=1)
    decoder = nn.Sequential(conv, plain, upsample)
    original_forward = decoder.forward
    model = SimpleNamespace(decoder=decoder, encoder=encoder, stream_temporal_batch=False)
    processor = WVAEProcessor(
        "wan.pth", use_light_decoder=light, studentPath="light.safetensors",
        pruning_rate=0.75, optimization=optimization,
    )
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch.object(processor, "_build_model", return_value=SimpleNamespace(model=model, decode_halo=3)),
        patch.object(torch.backends, "cudnn", SimpleNamespace(benchmark=False, benchmark_limit=0)),
        patch("torch.compile") as compile_model,
    ):
        processor.initialize()
        assert torch.backends.cudnn.benchmark is optimized

    assert ("Wan2.2 VAE decode_halo=3" in capsys.readouterr().out) is not light
    assert model.stream_temporal_batch is optimized
    assert conv.padding == ((0, 1, 1) if b2 else (0, 0, 0))
    assert getattr(conv, "_channels_last_3d_activation", False) is b2
    assert upsample._native_bf16 is b2
    assert encoder.padding == (0, 0, 0)
    assert not encoder.weight.is_contiguous(memory_format=torch.channels_last_3d)
    for layer in (conv, plain):
        assert layer.weight.is_contiguous(memory_format=torch.channels_last_3d) is optimized
    if compiled:
        compile_model.assert_called_once_with(original_forward, mode="default")
        assert model._stream_steady_decoder is compile_model.return_value
        assert decoder.forward == original_forward
    else:
        compile_model.assert_not_called()


def test_only_three_frame_steady_chunk_uses_compiled_decoder():
    calls = []

    class Decoder(nn.Module):
        def forward(self, x, *, feat_cache, feat_idx, first_chunk):
            calls.append(("eager", x.shape[2], first_chunk))
            return x

    def steady(x, *, feat_cache, feat_idx, first_chunk):
        calls.append(("compiled", x.shape[2], first_chunk))
        return x

    model = WanVAE_.__new__(WanVAE_)
    nn.Module.__init__(model)
    model.decoder = Decoder()
    model.conv2 = nn.Identity()
    model.stream_temporal_batch = True
    model._stream_steady_decoder = steady
    model.decode_streaming_init((0, 1))
    for frames in (1, 2, 3):
        assert model.decode_streaming_chunk(torch.ones(1, 12, frames, 2, 2)).shape[2] == frames
    assert calls == [("eager", 1, True), ("eager", 2, False), ("compiled", 3, False)]


def test_front_selects_decoder_without_resolving_light_weights(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    from engine.runtime import front

    monkeypatch.setattr(front, "_resolve", lambda path, filename, subfolder=None: f"{path}/{filename}")
    video = {"path": "wan", "dtype": "bf16", "optimization": "compile_steady_temporal_channels_last"}
    full = front._build_video_vae({"video_vae": dict(video, decoder="wan22")})
    assert full.modelPath.name == "Wan2.2_VAE.pth"
    assert full.optimization == "compile_steady_temporal_channels_last"
    assert not full.use_light_decoder
    assert not full.decoder_only
    light = {"path": "student", "filename": "decoder.safetensors", "pruning_rate": 0.75,
             "use_ema": True, "dtype": "bf16"}
    default = front._build_video_vae({"video_vae": video, "lightvae": light})
    assert default.use_light_decoder
    assert default.optimization == "baseline"
    assert default.studentPath.name == "decoder.safetensors"


def test_decode_halo_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv(WAN22_DECODE_HALO_ENV, raising=False)
    assert resolve_wan22_decode_halo() == 3
    monkeypatch.setenv(WAN22_DECODE_HALO_ENV, " \t ")
    assert resolve_wan22_decode_halo() == 3
    monkeypatch.setenv(WAN22_DECODE_HALO_ENV, " 4 ")
    assert resolve_wan22_decode_halo() == 4

    with patch("engine.video_vae.wvae.wan2_2._video_vae", return_value=nn.Identity()):
        assert Wan2_2_VAE(device="cpu").decode_halo == 4
        assert Wan2_2_VAE(device="cpu", decode_halo=0).decode_halo == 0

    monkeypatch.setenv(WAN22_DECODE_HALO_ENV, "invalid")
    assert resolve_wan22_decode_halo(3) == 3


@pytest.mark.parametrize("value", ["-1", "abc", "3.5", "1_0"])
def test_decode_halo_rejects_invalid_environment(monkeypatch, value):
    monkeypatch.setenv(WAN22_DECODE_HALO_ENV, value)
    with pytest.raises(ValueError, match=WAN22_DECODE_HALO_ENV):
        resolve_wan22_decode_halo()


@pytest.mark.parametrize("value", [True, -1, 3.5, "4"])
def test_decode_halo_rejects_invalid_override(value):
    with pytest.raises(ValueError, match="decode_halo"):
        resolve_wan22_decode_halo(value)


def test_balanced_decode_slice_respects_halo(monkeypatch):
    monkeypatch.delenv(WAN22_DECODE_HALO_ENV, raising=False)
    with patch("engine.video_vae.wvae.wan2_2._video_vae", return_value=nn.Identity()):
        vae = Wan2_2_VAE(device="cpu")

    def lengths(halo=None):
        cuts = [vae._dist_decode_slice(86, 4, rank, halo=halo, balance=True) for rank in range(4)]
        assert sum(cut[2] for cut in cuts) == 86
        return [end - start for _, _, _, _, start, end in cuts]

    assert lengths() == [26, 26, 26, 26]
    assert lengths(4) == [27, 28, 28, 27]


@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last_3d])
def test_compiled_cache_tail_releases_full_chunk(layout, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    @torch.compile(fullgraph=True)
    def cached(x):
        return _cache_tail(x.relu())

    x = torch.randn(1, 8, 12, 5, 7).contiguous(memory_format=layout)
    tail = cached(x)
    torch.testing.assert_close(tail, x.relu()[:, :, -2:])
    assert tail.is_contiguous(memory_format=layout)
    assert tail.untyped_storage().nbytes() == tail.numel() * tail.element_size()


@pytest.mark.parametrize("light", [False, True])
@pytest.mark.parametrize("optimization", ["fastpath_eager", "fastpath_graph"])
def test_processor_wires_wan_fastpath_and_lifecycle_hooks(light, optimization):
    inner = SimpleNamespace(decoder=nn.Sequential(), encoder=nn.Sequential(), stream_temporal_batch=False)
    wrapper = SimpleNamespace(model=inner, decode_halo=3, to=lambda device: wrapper)
    processor = WVAEProcessor(
        "wan.pth",
        use_light_decoder=light,
        studentPath="light.safetensors",
        pruning_rate=0.75,
        optimization=optimization,
    )
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=0),
        patch.object(processor, "_build_model", return_value=wrapper),
        patch("engine.video_vae.wvae.wan_fastpath.apply_wan_fastpath") as apply_fp,
        patch("engine.video_vae.wvae.wan_fastpath.reset_wan_fastpath_graph") as reset_fp,
        patch("engine.video_vae.wvae.wan_fastpath.ensure_wan_fastpath_layouts") as ensure_fp,
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.synchronize"),
    ):
        processor.initialize()
        apply_fp.assert_called_once_with(inner, use_cuda_graph=(optimization == "fastpath_graph"))

        processor.sleep()
        reset_fp.assert_called_once_with(inner)

        processor.resume()
        ensure_fp.assert_called_once_with(inner)

        processor.release()
        assert reset_fp.call_count == 2


def test_wan22_encoder_only_rejects_fastpath():
    for opt in ("fastpath_eager", "fastpath_graph"):
        with pytest.raises(ValueError, match="encoder_only=False"):
            WVAEProcessor("wan.pth", encoder_only=True, optimization=opt)


def test_fastpath_active_slots_ignores_shortcut_convs_for_cuda_graph():
    from contextlib import nullcontext

    from engine.video_vae.wvae.wan2_2 import Decoder3d, count_conv3d
    from engine.video_vae.wvae.wan_fastpath import apply_wan_fastpath, reset_wan_fastpath_graph

    decoder = Decoder3d(dim=8, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1, temperal_upsample=[False, True, True])
    total = count_conv3d(decoder)
    assert total > 0

    wan_model = SimpleNamespace(decoder=decoder, stream_temporal_batch=False)
    with patch.object(torch.backends, "cudnn", SimpleNamespace(benchmark=False, benchmark_limit=0)):
        apply_wan_fastpath(wan_model, use_cuda_graph=True)

    active = wan_model._fastpath_graph_state["active_slots"]
    # Decoder3d has two 1x1x1 ResidualBlock.shortcut CausalConv3d modules that never write feat_cache.
    assert active == total - 2
    assert callable(wan_model._stream_steady_decoder)

    # Simulate steady T=3 call where slots 0..active-1 hold T=2 caches and trailing shortcut slots stay None.
    replays = []

    class FakeGraph:
        def replay(self):
            replays.append(1)

    def fake_decoder_forward(x, feat_cache=None, feat_idx=[0], first_chunk=False):
        feat_idx[0] = active
        return x

    decoder.forward = fake_decoder_forward
    feat_cache = [torch.zeros((1, 4, 2, 2, 2)) for _ in range(active)] + [None, None]
    feat_idx = [0]
    x = torch.zeros((1, 4, 3, 2, 2))
    with (
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.CUDAGraph", FakeGraph),
        patch("torch.cuda.graph", return_value=nullcontext()),
        patch("torch.cuda.is_available", return_value=False),
    ):
        wan_model._stream_steady_decoder(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=False)
        assert wan_model._fastpath_graph_state["graph"] is not None
        assert len(replays) == 1
        assert feat_idx == [active]
        reset_wan_fastpath_graph(wan_model)
        assert wan_model._fastpath_graph_state["graph"] is None
        assert wan_model._fastpath_graph_state["active_slots"] == active
