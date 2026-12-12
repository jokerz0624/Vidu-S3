"""Persist per-rank compiler artifacts across worker launches."""

import fcntl
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


class CompileArtifactCache:
    """Load and merge snapshots outside the streaming chunk loop."""

    def __init__(self, role: str, config: dict):
        self.enabled = os.environ.get("VIDU_COMPILE_CACHE", "1") == "1"
        self._last_export_digest = None
        if not self.enabled:
            return

        engine = Path(__file__).resolve().parents[1]
        source_hash = hashlib.sha256()
        directories = ("transformer",) if role == "backbone" else ("transformer", "video_vae")
        for directory in directories:
            for path in sorted((engine / directory).rglob("*.py")):
                source_hash.update(str(path.relative_to(engine)).encode() + b"\0")
                source_hash.update(hashlib.sha256(path.read_bytes()).digest())

        if role == "backbone":
            options = {"transformer": config["transformer"], "timesteps": config.get("timesteps")}
        else:
            options = {name: config.get(name) for name in ("refiner", "lightvae", "video_vae")}
        self.identity = {
            "format": 1,
            "role": role,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "triton": importlib.metadata.version("triton"),
            "gpu": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
            "world_size": dist.get_world_size(),
            "source": source_hash.hexdigest(),
            "options": options,
            "attention_backend": os.environ.get("VIDU_ATTENTION_BACKEND", "sage"),
            "dynamic_caption_strategy": "mark_dynamic_v1",
        }
        if role != "backbone":
            from ..video_vae.wvae.wan2_2 import resolve_wan22_decode_halo

            self.identity["wan22_decode_halo"] = resolve_wan22_decode_halo()
        key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        default = Path.home() / ".cache" / "vidu-s3" / "torch-compile-artifacts"
        base = Path(os.environ.get("VIDU_COMPILE_ARTIFACT_DIR", str(default))).expanduser()
        self.path = base / key / f"{role}-rank{dist.get_rank()}.bin"
        self.load()

    @staticmethod
    def merge_bundles(*bundles: bytes) -> bytes:
        # PyTorch 2.11 exports repeated entries per cache type and loads only
        # the last entry. Combine them while retaining distinct graph guards.
        from torch.compiler._cache import (
            CacheArtifactManager,
            _deserialize_single_cache,
            _serialize_single_cache,
        )
        from torch.utils._appending_byte_serializer import AppendingByteSerializer

        CacheArtifactManager._ensure_cache_artifacts_registered()
        merged = {}
        for data in bundles:
            entries = AppendingByteSerializer.to_list(data, deserialize_fn=_deserialize_single_cache)
            for kind, artifacts in entries:
                values = merged.setdefault(kind, {})
                for artifact in artifacts:
                    key = artifact.key
                    if kind in ("inductor", "aot_autograd"):
                        key = (key, hashlib.sha256(artifact.content).digest())
                    values[key] = artifact
        writer = AppendingByteSerializer(serialize_fn=_serialize_single_cache)
        writer.extend((kind, list(values.values())) for kind, values in merged.items())
        return writer.to_bytes()

    def load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = self.merge_bundles(self.path.read_bytes())
            if torch.compiler.load_cache_artifacts(data) is None:
                raise RuntimeError("PyTorch rejected the artifact bundle")
        except Exception as exc:
            logger.warning("Could not load compiler artifacts from %s: %s", self.path, exc)

    def save(self) -> None:
        if not self.enabled:
            return
        try:
            bundle = torch.compiler.save_cache_artifacts()
            if bundle is None:
                return
            exported, _ = bundle
            digest = hashlib.sha256(exported).digest()
            if digest == self._last_export_digest and self.path.is_file():
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self._save_snapshot(exported)
            self._last_export_digest = digest
        except Exception as exc:
            logger.warning("Could not save compiler artifacts to %s: %s", self.path, exc)

    def _save_snapshot(self, exported: bytes) -> None:
        data = self.merge_bundles(exported)
        if self.path.is_file():
            previous = self.path.read_bytes()
            try:
                data = self.merge_bundles(previous, data)
            except (ValueError, AssertionError, KeyError, EOFError, RuntimeError) as exc:
                logger.warning("Replacing invalid compiler artifacts at %s: %s", self.path, exc)
            if previous == data:
                return

        temporary = tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False)
        path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(data)
            path.replace(self.path)
        finally:
            path.unlink(missing_ok=True)
