"""Exercise Mini's steady-state prompt-length guards on CPU."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from engine.transformer.models.dense_backbone import ViduS3DenseBackbone
from engine.transformer.modules.dense import Conditions, KV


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
