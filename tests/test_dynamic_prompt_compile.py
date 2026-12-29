"""Exercise Mini's steady-state prompt-length guards on CPU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from engine.transformer.models.dense_backbone import ViduS3DenseBackbone
from engine.transformer.modules.dense import ChunkKV, Conditions, KV


def _kv(length):
    return KV(torch.randn(length, 2, 4), torch.randn(length, 2, 4))


def _attention(video, step, conditions, cache, video_rope, history_rope, *, write):
    cond = conditions[0]
    key = torch.cat((video, cond.audio.key, cond.caption.key)).transpose(0, 1)
    value = torch.cat((video, cond.audio.value, cond.caption.value)).transpose(0, 1)
    return scaled_dot_product_attention(video.transpose(0, 1)[None], key[None], value[None])


@pytest.fixture
def backbone():
    model = ViduS3DenseBackbone.__new__(ViduS3DenseBackbone)
    nn.Module.__init__(model)
    model.c_embed = SimpleNamespace(y_embedding=torch.empty(4096, 1))
    model.sink_chunks, model.window_chunks = 0, 1
    model.compile_mode = "default"
    model._compiled_avatar_forward = None
    model.forward_avatar = _attention
    return model


def test_marks_each_caption_once_at_steady_state(backbone):
    conditions = [Conditions(None, _kv(3), _kv(19)) for _ in range(2)]
    video = torch.randn(5, 2, 4)
    with (
        patch("torch.compile", return_value=_attention) as compile_model,
        patch("torch._dynamo.mark_dynamic", wraps=torch._dynamo.mark_dynamic) as mark,
    ):
        backbone(video, 1, conditions, (), None, None, write=False)
        compile_model.assert_not_called()
        mark.assert_not_called()
        for _ in range(2):
            backbone(video, 1, conditions, (None,), None, None, write=False)
        compile_model.assert_called_once_with(_attention, mode="default", dynamic=False)
        assert mark.call_count == 4
    for cond in conditions:
        for tensor in cond.caption:
            assert tensor._dynamo_dynamic_indices == {0}
            assert {(r.dim, r.min, r.max) for r in tensor._dynamo_dynamic_range} == {(0, 2, 4096)}


def test_reuses_graph_across_prompt_lengths(backbone, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_is_compiled", lambda: False)
    monkeypatch.setattr(torch._C, "_ensureCUDADeviceGuardSet", lambda: None)
    graphs = []

    def compile_graph(graph, inputs):
        graphs.append(graph)
        return torch._inductor.compile(graph, inputs)

    backbone._compiled_avatar_forward = torch.compile(
        _attention, backend=compile_graph, dynamic=False, fullgraph=True,
    )
    video = torch.randn(5, 2, 4)
    audio = _kv(3)

    def check(length):
        args = (video, 1, [Conditions(None, audio, _kv(length))], (None,), None, None)
        torch.testing.assert_close(backbone(*args, write=False), _attention(*args, write=False))

    with torch.compiler.config.patch(force_disable_caches=True):
        check(417)
        with torch.compiler.set_stance("fail_on_recompile"):
            for length in (19, 418, 430, 530, 2, 4096, 417):
                check(length)
    assert len(graphs) == 1


def test_prepare_avatar_kv_reuses_buffers_and_marks_dynamic(backbone):
    backbone.vidu_blocks = [SimpleNamespace(self_attention=SimpleNamespace(r_embed=None))]
    backbone._avatar_varlen_kv = False
    backbone._avatar_static_kv_bufs = ()
    backbone._avatar_static_kv_prefix_len = None
    backbone._avatar_static_kv_caption_cap = 0
    backbone._avatar_valid_kv_len = None
    video_rope = SimpleNamespace(cos=torch.zeros(5, 2))
    history_rope = SimpleNamespace(cos=torch.zeros(4, 2))
    cache = (ChunkKV([_kv(4)], [_kv(3)]),)
    cond_a = [Conditions(None, _kv(3), _kv(19))]
    cond_a2 = [Conditions(None, _kv(3), _kv(19))]
    cond_b = [Conditions(None, _kv(3), _kv(31))]

    with patch("engine.transformer.models.dense_backbone.apply_rotary", side_effect=lambda x, *a, **kw: x):
        bufs_1, start_1, vlen_1 = backbone.prepare_avatar_kv(cond_a, cache, video_rope, history_rope)
        bufs_2, start_2, vlen_2 = backbone.prepare_avatar_kv(cond_a2, cache, video_rope, history_rope)
        bufs_3, start_3, vlen_3 = backbone.prepare_avatar_kv(cond_b, cache, video_rope, history_rope)

    assert start_1 == start_2 == start_3 == 4
    assert vlen_1 is vlen_2 is vlen_3 is None
    # Non-varlen fallback: same caption length reuses static buffers; different length reallocates.
    assert bufs_1[0].key.data_ptr() == bufs_2[0].key.data_ptr()
    assert bufs_1[0].value.data_ptr() == bufs_2[0].value.data_ptr()
    assert bufs_3[0].key.data_ptr() != bufs_1[0].key.data_ptr()
    assert bufs_3[0].key.shape[0] == 4 + 5 + 3 + 31
    for kv in (bufs_1[0], bufs_3[0]):
        for tensor in kv:
            assert tensor._dynamo_dynamic_indices == {0}
            assert {(r.dim, r.min, r.max) for r in tensor._dynamo_dynamic_range} == {(0, 13, 12 + 4096)}


def test_prepare_avatar_kv_varlen_fixed_capacity_and_growth(backbone):
    backbone.vidu_blocks = [SimpleNamespace(self_attention=SimpleNamespace(r_embed=None))]
    backbone.device = torch.device("cpu")
    backbone._avatar_varlen_kv = True
    backbone._avatar_static_kv_bufs = ()
    backbone._avatar_static_kv_prefix_len = None
    backbone._avatar_static_kv_caption_cap = 0
    backbone._avatar_valid_kv_len = None
    backbone._avatar_denoise_graph = None
    video_rope = SimpleNamespace(cos=torch.zeros(5, 2))
    history_rope = SimpleNamespace(cos=torch.zeros(4, 2))
    cache = (ChunkKV([_kv(4)], [_kv(3)]),)

    with patch("engine.transformer.models.dense_backbone.apply_rotary", side_effect=lambda x, *a, **kw: x):
        # Multiple prompt lengths within initial capacity (1024) reuse the exact same buffer and valid_kv_len ptr.
        bufs_1, start_1, vlen_1 = backbone.prepare_avatar_kv(
            [Conditions(None, _kv(3), _kv(469))], cache, video_rope, history_rope,
        )
        ptr_k, ptr_v, ptr_len = bufs_1[0].key.data_ptr(), bufs_1[0].value.data_ptr(), vlen_1.data_ptr()
        assert start_1 == 4
        assert bufs_1[0].key.shape[0] == 12 + 1024
        assert vlen_1.dtype == torch.int32 and vlen_1.tolist() == [12 + 469]

        for clen in (486, 469, 19, 1024, 1, 530):
            cond = [Conditions(None, _kv(3), _kv(clen))]
            bufs, start, vlen = backbone.prepare_avatar_kv(cond, cache, video_rope, history_rope)
            assert start == 4
            assert bufs[0].key.data_ptr() == ptr_k
            assert bufs[0].value.data_ptr() == ptr_v
            assert vlen.data_ptr() == ptr_len
            assert vlen.tolist() == [12 + clen]
            torch.testing.assert_close(bufs[0].key[12:12 + clen], cond[0].caption.key)
            torch.testing.assert_close(bufs[0].value[12:12 + clen], cond[0].caption.value)

        # Transient pre-steady chunks (not full_window) never clobber the persistent steady-state buffers.
        pre_bufs, _, pre_vlen = backbone.prepare_avatar_kv(
            [Conditions(None, _kv(3), _kv(19))], (), video_rope, SimpleNamespace(cos=torch.zeros(0, 2)),
        )
        assert pre_vlen is None
        assert pre_bufs[0].key.data_ptr() != ptr_k
        assert backbone._avatar_static_kv_bufs[0].key.data_ptr() == ptr_k

        # Exceeding 1024 grows capacity cleanly to 2048.
        bufs_big, _, vlen_big = backbone.prepare_avatar_kv(
            [Conditions(None, _kv(3), _kv(1500))], cache, video_rope, history_rope,
        )
        assert bufs_big[0].key.shape[0] == 12 + 2048
        assert bufs_big[0].key.data_ptr() != ptr_k
        assert vlen_big.data_ptr() == ptr_len
        assert vlen_big.tolist() == [12 + 1500]


def test_avatar_denoise_cuda_graph_zero_recapture_across_prompts_and_reset(backbone):
    backbone.device = torch.device("cpu")
    backbone.dtype = torch.float32
    backbone.timesteps = (0.0, 0.5, 1.0)
    backbone.grid = (2, 2)
    backbone.task = "avatar"
    backbone.avatar_cuda_graph = True
    backbone._avatar_varlen_kv = True
    backbone._avatar_denoise_graph = None
    backbone._avatar_graph_stream = None
    backbone._avatar_static_kv_bufs = ()
    backbone._avatar_static_kv_prefix_len = None
    backbone._avatar_static_kv_caption_cap = 0
    backbone._avatar_valid_kv_len = None
    backbone.vidu_blocks = [SimpleNamespace(self_attention=SimpleNamespace(r_embed=None))]

    events = []

    class FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, other):
            pass

    class FakeGraph:
        def __init__(self):
            self.replays = 0
            events.append("new_graph")

        def replay(self):
            self.replays += 1
            events.append("replay")

    def fake_body(video, conditions, cache, video_rope, history_rope, clean_sink, current_start, valid_kv_len=None):
        events.append(("body", len(conditions[0].key), None if valid_kv_len is None else int(valid_kv_len.item())))
        return video + 1.0, [KV(torch.ones(2, 2, 4), torch.full((2, 2, 4), 2.0))]

    backbone._avatar_denoise_body = fake_body
    video = torch.zeros(5, 4)
    video_rope = SimpleNamespace(cos=torch.zeros(5, 2))
    history_rope = SimpleNamespace(cos=torch.zeros(4, 2))
    cache = (ChunkKV([_kv(4)], [_kv(3)]),)
    syncs = []

    with (
        patch("engine.transformer.models.dense_backbone.apply_rotary", side_effect=lambda x, *a, **kw: x),
        patch("torch.cuda.device", return_value=nullcontext()),
        patch("torch.cuda.current_stream", return_value=FakeStream()),
        patch("torch.cuda.Stream", FakeStream),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch("torch.cuda.CUDAGraph", FakeGraph),
        patch("torch.cuda.graph", return_value=nullcontext()),
        patch("torch.cuda.synchronize", side_effect=lambda dev=None: syncs.append(dev)),
    ):
        # Capture once at first steady prompt length (469).
        bufs, start, vlen = backbone.prepare_avatar_kv([Conditions(None, _kv(3), _kv(469))], cache, video_rope, history_rope)
        out1, kv1 = backbone.avatar_denoise(video, bufs, cache, video_rope, history_rope, current_start=start, valid_kv_len=vlen)
        g1 = backbone._avatar_denoise_graph.graph
        assert out1.data_ptr() != backbone._avatar_denoise_graph.output.data_ptr()
        assert kv1[0].key.data_ptr() != backbone._avatar_denoise_graph.current[0].key.data_ptr()

        # Rapid blink / VAD / action prompt length switching: ZERO recaptures!
        for clen in (486, 469, 312, 486, 469, 19, 1024):
            bufs, start, vlen = backbone.prepare_avatar_kv([Conditions(None, _kv(3), _kv(clen))], cache, video_rope, history_rope)
            backbone.avatar_denoise(video, bufs, cache, video_rope, history_rope, current_start=start, valid_kv_len=vlen)
            assert backbone._avatar_denoise_graph.graph is g1
        assert g1.replays == 8
        assert len(syncs) == 0

        # Across session reset() + transient pre-steady chunk, returning to full_window STILL reuses g1 (0 recaptures)!
        backbone.reset()
        backbone.grid = (2, 2)
        assert backbone._avatar_denoise_graph.graph is g1
        backbone.prepare_avatar_kv([Conditions(None, _kv(3), _kv(19))], (), video_rope, SimpleNamespace(cos=torch.zeros(0, 2)))
        bufs, start, vlen = backbone.prepare_avatar_kv([Conditions(None, _kv(3), _kv(469))], cache, video_rope, history_rope)
        backbone.avatar_denoise(video, bufs, cache, video_rope, history_rope, current_start=start, valid_kv_len=vlen)
        assert backbone._avatar_denoise_graph.graph is g1
        assert g1.replays == 9
        assert len(syncs) == 0

        # Growing beyond 1024 synchronizes, retires g1, and captures once at capacity 2048.
        bufs, start, vlen = backbone.prepare_avatar_kv([Conditions(None, _kv(3), _kv(1500))], cache, video_rope, history_rope)
        assert backbone._avatar_denoise_graph is None
        assert len(syncs) == 1
        backbone.avatar_denoise(video, bufs, cache, video_rope, history_rope, current_start=start, valid_kv_len=vlen)
        g2 = backbone._avatar_denoise_graph.graph
        assert g2 is not g1 and g2.replays == 1

        # release() synchronizes and frees both graph and static KV buffers.
        backbone.release()
        assert backbone._avatar_denoise_graph is None
        assert backbone._avatar_static_kv_bufs == ()
        assert backbone._avatar_valid_kv_len is None
        assert len(syncs) == 2
