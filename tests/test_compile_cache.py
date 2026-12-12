"""Exercise compiler artifact merging and identity without CUDA."""

import pytest
from torch.compiler._cache import (
    CacheArtifactFactory,
    CacheArtifactManager,
    _deserialize_single_cache,
    _serialize_single_cache,
)
from torch.utils._appending_byte_serializer import AppendingByteSerializer

from engine.runtime import compile_cache, nccl_compat
from engine.runtime.compile_cache import CompileArtifactCache


def _bundle(*groups):
    CacheArtifactManager._ensure_cache_artifacts_registered()
    writer = AppendingByteSerializer(serialize_fn=_serialize_single_cache)
    for kind, entries in groups:
        artifacts = [CacheArtifactFactory.create(kind, key, value) for key, value in entries]
        writer.extend([(kind, artifacts)])
    return writer.to_bytes()


def _contents(data):
    entries = AppendingByteSerializer.to_list(data, deserialize_fn=_deserialize_single_cache)
    return {
        kind: [(artifact.key, artifact.content) for artifact in artifacts]
        for kind, artifacts in entries
    }


@pytest.fixture
def cache_environment(tmp_path, monkeypatch):
    from torch import cuda, distributed

    monkeypatch.setenv("VIDU_COMPILE_CACHE", "1")
    monkeypatch.setenv("VIDU_COMPILE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.delenv("VIDU_ATTENTION_BACKEND", raising=False)
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(cuda, "get_device_capability", lambda: (9, 0))
    return dict(transformer={}, refiner={}, lightvae={}, video_vae={})


def test_role_identity_tracks_relevant_sources(tmp_path, monkeypatch, cache_environment):
    engine = tmp_path / "engine"
    monkeypatch.setattr(compile_cache, "__file__", str(engine / "runtime" / "compile_cache.py"))
    for name in ("transformer", "video_vae"):
        directory = engine / name
        directory.mkdir(parents=True)
        (directory / "model.py").write_text("# original\n")

    def paths():
        return tuple(CompileArtifactCache(role, cache_environment).path for role in ("backbone", "front"))

    backbone, front = paths()
    (engine / "video_vae" / "model.py").write_text("# changed VAE\n")
    assert paths()[0] == backbone
    assert paths()[1] != front
    cache_environment["lightvae"]["optimization"] = "temporal_channels_last"
    updated = paths()
    assert updated[0] == backbone
    (engine / "transformer" / "model.py").write_text("# changed transformer\n")
    assert all(a != b for a, b in zip(paths(), updated))

    updated = paths()
    monkeypatch.setenv("VIDU_ATTENTION_BACKEND", "fa3")
    assert all(a != b for a, b in zip(paths(), updated))
    for role in ("backbone", "front"):
        identity = CompileArtifactCache(role, cache_environment).identity
        assert identity["attention_backend"] == "fa3"
        assert identity["dynamic_caption_strategy"] == "mark_dynamic_v1"


def test_snapshot_retains_graph_variants_and_latest_autotuning(monkeypatch, cache_environment):
    cache = CompileArtifactCache("front", cache_environment)
    kinds = ("inductor", "aot_autograd", "autotune")
    first = _bundle(*[(kind, [("shared", b"old")]) for kind in kinds])
    updated = _bundle(*[(kind, [("shared", b"old"), ("shared", b"new")]) for kind in kinds])
    exports = iter((first, updated, updated))
    monkeypatch.setattr(compile_cache.torch.compiler, "save_cache_artifacts", lambda: (next(exports), None))
    for _ in range(3):
        cache.save()
    assert _contents(cache.path.read_bytes()) == {
        "inductor": [("shared", b"old"), ("shared", b"new")],
        "aot_autograd": [("shared", b"old"), ("shared", b"new")],
        "autotune": [("shared", b"new")],
    }
    loaded = []

    def load_artifacts(data):
        loaded.append(data)
        return True

    monkeypatch.setattr(compile_cache.torch.compiler, "load_cache_artifacts", load_artifacts)
    CompileArtifactCache("front", cache_environment)
    assert loaded == [cache.path.read_bytes()]


def test_disabled_cache_skips_runtime_identity(monkeypatch):
    monkeypatch.setenv("VIDU_COMPILE_CACHE", "0")
    cache = CompileArtifactCache("backbone", {})
    cache.save()
    assert not cache.enabled


@pytest.mark.parametrize("version, expected", [(22800, "0"), (23202, "0"), (23203, None)])
def test_nccl_registration_guard(monkeypatch, version, expected):
    monkeypatch.delenv("NCCL_GRAPH_REGISTER", raising=False)
    monkeypatch.setattr(nccl_compat, "_runtime_nccl_version", lambda: version)
    nccl_compat.configure_nccl_graph_registration()
    assert nccl_compat.os.environ.get("NCCL_GRAPH_REGISTER") == expected


def test_decode_halo_changes_only_non_backbone_identity(monkeypatch, cache_environment):
    name = "VIDU_WAN22_DECODE_HALO"
    monkeypatch.delenv(name, raising=False)
    backbone = CompileArtifactCache("backbone", cache_environment)
    previous = {}
    for role in ("front", "video_vae"):
        cache = CompileArtifactCache(role, cache_environment)
        assert cache.identity["wan22_decode_halo"] == 3
        previous[role] = cache.path

    monkeypatch.setenv(name, "4")
    for role, path in previous.items():
        cache = CompileArtifactCache(role, cache_environment)
        assert cache.identity["wan22_decode_halo"] == 4
        assert cache.path != path
    assert CompileArtifactCache("backbone", cache_environment).path == backbone.path

    monkeypatch.setenv(name, "invalid")
    unchanged = CompileArtifactCache("backbone", cache_environment)
    assert unchanged.identity == backbone.identity
    assert unchanged.path == backbone.path
    assert "wan22_decode_halo" not in unchanged.identity
    with pytest.raises(ValueError, match=name):
        CompileArtifactCache("front", cache_environment)
