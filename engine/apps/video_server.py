from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from PIL import Image

from ..runtime.contracts import AVATAR_CHUNK_BYTES, AVATAR_FPS, AVATAR_INPUT_RATE
from ..runtime.ipc import recv_frame, recv_msg, send_msg
from ..runtime.references import IMAGE_FORMATS, ReferenceBatch, plan_reference_batch, reference_pixels
from ..runtime.worker_lifecycle import GPU_LOAD_GATE, same_shared_config, stop_workers

from .live_moderation import LiveModeration, ModeratedStream

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = {"protocol": "vidu.realtime-inference", "version": 1}


class RuntimeSupervisor:
    def __init__(
        self,
        config: str,
        *,
        prompt: str = "a person speaking",
        frame_tap_fps: float = 0.0,
        socket_dir: str | None = None,
        audio_aac: bool = False,
    ) -> None:
        self.config = str(Path(config).expanduser())
        self.prompt = prompt
        self.frame_tap_fps = float(frame_tap_fps)
        self.audio_aac = audio_aac
        self.socket_dir = Path(socket_dir or tempfile.mkdtemp(prefix="vidu_s3_live_"))
        self.front_socket = str(self.socket_dir / "front.sock")
        self.media_socket = str(self.socket_dir / "media.sock")
        self.control_socket = str(self.socket_dir / "control.sock")
        self.text_socket = str(self.socket_dir / "text.sock")
        self.front: subprocess.Popen | None = None
        self.backbone: subprocess.Popen | None = None
        self.media: socket.socket | None = None
        self.control: socket.socket | None = None
        self.media_queue: queue.Queue[tuple[dict, bytes]] = queue.Queue()
        self.control_queue: queue.Queue[dict] = queue.Queue()
        self.control_lock = threading.Lock()
        self.audio_lock = threading.Lock()
        self.audio_bytes_sent = 0
        self.front_ready = threading.Event()
        self.closed = threading.Event()
        self.reader: threading.Thread | None = None
        self.media_listener: socket.socket | None = None
        self.control_listener: socket.socket | None = None

    def start(self, timeout_s: float = 900.0, *, gpu_gate: Path | None = None) -> None:
        cfg = yaml.safe_load(Path(self.config).read_text(encoding="utf-8"))
        self.active_config = cfg
        self.backbone_preset = int(cfg.get("resolution", {}).get("backbone", 512))
        groups = cfg["groups"]
        if cfg.get("task", "avatar") != "avatar":
            raise ValueError("The realtime video service requires an Avatar runtime config")
        variant = cfg["transformer"].get("variant", "pro")
        backbone_gpus = groups["backbone"]
        refiner_gpus = groups["refiner"]
        unique_groups = (
            len(backbone_gpus) == len(set(backbone_gpus))
            and len(refiner_gpus) == len(set(refiner_gpus))
        )
        group_sizes = (len(backbone_gpus), len(refiner_gpus))
        distinct_gpus = len(set(backbone_gpus) | set(refiner_gpus))
        default_layout = group_sizes == (4, 4) and distinct_gpus == 8
        shared_serial = (
            cfg.get("shared_gpus") is True
            and cfg.get("serial_stages") is True
            and backbone_gpus == refiner_gpus
            and (group_sizes == (4, 4) or (group_sizes == (2, 2) and variant == "mini"))
        )
        split_mini = (
            cfg.get("split_gpus") is True
            and group_sizes == (2, 2)
            and distinct_gpus == 4
            and variant == "mini"
        )
        if not unique_groups or not (default_layout or shared_serial or split_mini):
            raise ValueError(
                "Avatar runtime requires two disjoint 4-GPU groups, or an explicitly enabled "
                "shared serial (4-GPU / Mini 2-GPU) or Mini 2+2 split layout"
            )
        if shared_serial:
            logging.getLogger("uvicorn.error").info(
                "Avatar %s shared serial layout active on %d GPUs",
                variant,
                len(backbone_gpus),
            )
        self.socket_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.front_socket, self.media_socket, self.control_socket, self.text_socket):
            if os.path.exists(path):
                os.remove(path)

        self.media_listener = self._listen(self.media_socket)
        self.control_listener = self._listen(self.control_socket)
        self.media_listener.settimeout(0.5)
        self.reader = threading.Thread(target=self._read_media, daemon=True)
        self.reader.start()

        env = dict(os.environ, PYTHONPATH=str(ROOT))
        if (shared_serial or split_mini) and os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
        if gpu_gate is not None:
            env[GPU_LOAD_GATE] = str(gpu_gate)
        torchrun = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1"]
        text_config = cfg["text_encoder"]
        front_text = text_config.get("tensor_parallel") or text_config.get("pipeline_parallel")
        text_args = ["--text-socket", self.text_socket] if front_text else []
        deadline = time.monotonic() + timeout_s
        self.front = subprocess.Popen(
            [
                *torchrun,
                "--nproc_per_node", str(len(refiner_gpus)),
                "-m", "engine.runtime.front",
                "--config", self.config,
                "--socket", self.front_socket,
                "--media-socket", self.media_socket,
                "--frame-tap-fps", str(self.frame_tap_fps),
                *text_args,
                *(["--audio-aac"] if self.audio_aac else []),
            ],
            env={**env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, refiner_gpus))},
        )
        self.backbone = subprocess.Popen(
            [
                *torchrun,
                "--nproc_per_node", str(len(backbone_gpus)),
                "-m", "engine.runtime.backbone",
                "--config", self.config,
                "--socket", self.front_socket,
                "--control-socket", self.control_socket,
                "--startup-timeout", str(timeout_s),
                *text_args,
            ],
            env={**env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, backbone_gpus))},
        )
        self._wait_front_ready(deadline)
        self.control_listener.settimeout(0.5)
        while True:
            try:
                self.control, _ = self.control_listener.accept()
                break
            except socket.timeout:
                self._raise_if_dead()
                if time.monotonic() >= deadline:
                    raise RuntimeError("backbone did not connect to the control socket") from None
        self.control.settimeout(max(0.1, deadline - time.monotonic()))
        ready = recv_msg(self.control)
        self.control.settimeout(None)
        if not ready or ready.get("kind") != "ready":
            raise RuntimeError(f"backbone did not become ready: {ready!r}")
        self._raise_if_dead()

    def _wait_front_ready(self, deadline: float) -> None:
        while not self.front_ready.is_set():
            self._raise_if_dead()
            if self.closed.is_set():
                raise RuntimeError("media stream closed before front_ready")
            if time.monotonic() >= deadline:
                raise RuntimeError("front did not connect to the media socket")
            self.front_ready.wait(0.5)

    def _raise_if_dead(self) -> None:
        for name, process in (("front", self.front), ("backbone", self.backbone)):
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"{name} exited with code {process.returncode}")

    def healthy(self) -> bool:
        return all(proc is not None and proc.poll() is None for proc in (self.front, self.backbone))

    def reload_backbone(self, path: Path) -> bool:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not self.healthy() or not same_shared_config(self.active_config, cfg):
            return False
        assert self.control is not None
        with self.audio_lock:
            self._send_control({"kind": "backbone.reload", "transformer": cfg["transformer"]})
            self.control.settimeout(900)
            try:
                if recv_msg(self.control) != {"kind": "backbone.ready"}:
                    raise RuntimeError("Avatar Backbone reload did not complete")
            finally:
                self.control.settimeout(None)
        self._raise_if_dead()
        self.config = str(path)
        self.active_config = cfg
        return True

    @staticmethod
    def _listen(path: str) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(path)
        sock.listen(1)
        return sock

    def _read_media(self) -> None:
        assert self.media_listener is not None
        try:
            while not self.closed.is_set():
                try:
                    self.media, _ = self.media_listener.accept()
                    break
                except TimeoutError:
                    continue
            while self.media is not None and not self.closed.is_set():
                frame = recv_frame(self.media)
                if frame is None:
                    break
                header, payload = frame
                kind = header.get("kind")
                if kind == "front_ready":
                    self.front_ready.set()
                elif kind in {"session.ready", "reset_done", "done"}:
                    self.control_queue.put(header)
                else:
                    self.media_queue.put((header, payload))
        except OSError:
            if not self.closed.is_set():
                raise
        finally:
            self.closed.set()

    def _send_control(self, message: dict) -> None:
        assert self.control is not None
        with self.control_lock:
            send_msg(self.control, message)

    def session_start(
        self,
        first_frame: bytes,
        width: int,
        height: int,
        prompt: object | None = None,
        prompt_revision: int = 0,
    ) -> dict:
        assert self.control is not None
        with self.control_lock:
            send_msg(
                self.control,
                {
                    "kind": "session.start",
                    "first_frame": first_frame,
                    "width": width,
                    "height": height,
                    "prompt": self.prompt if prompt is None else prompt,
                    "prompt_revision": prompt_revision,
                },
            )
            self.audio_bytes_sent = 0
        return self._wait_for("session.ready")

    def audio(self, pcm: bytes, pts_ms: int) -> None:
        assert self.control is not None
        with self.audio_lock:
            with self.control_lock:
                send_msg(
                    self.control,
                    {"kind": "audio", "pcm": pcm, "pts_ms": int(pts_ms)},
                )
                self.audio_bytes_sent += len(pcm)
            # Keep prompt updates and interrupts writable during model inference.
            reply = recv_msg(self.control)
            if reply is None or reply.get("kind") != "audio.ack":
                raise RuntimeError("backbone did not acknowledge audio input")

    def update_prompt(self, prompt: object, revision: int, *, received_ns: int | None = None) -> None:
        assert self.control is not None
        with self.control_lock:
            message = {"kind": "prompt", "prompt": prompt, "revision": revision}
            if received_ns is not None:
                message["timing"] = {"video_server_received": received_ns, "runtime_sent": time.monotonic_ns()}
            send_msg(self.control, message)

    def update_references(self, batch: ReferenceBatch) -> None:
        images = {
            ref_id: reference_pixels(content_type, payload, self.backbone_preset)
            for ref_id, (content_type, payload) in batch.images.items()
        }
        self._send_control({
            "kind": "reference.batch",
            "revision": batch.revision,
            "queue_revision": batch.queue_revision,
            "active_reference_ids": batch.active_ids,
            "evicted_reference_ids": batch.removed_ids,
            "images": images,
            "prompt": batch.prompt,
        })

    def prepare_reference(self, preparation_id, ref_id, content_type, payload) -> None:
        image = reference_pixels(content_type, payload, self.backbone_preset)
        self._send_control({
            "kind": "reference.prepare", "preparation_id": preparation_id,
            "reference_id": ref_id, "image": image,
        })

    def discard_prepared_reference(self, ref_id: str) -> None:
        self._send_control({"kind": "reference.discard", "reference_id": ref_id})

    def interrupt(self) -> None:
        assert self.control is not None
        with self.control_lock:
            send_msg(self.control, {"kind": "session.interrupt"})
            self.audio_bytes_sent -= self.audio_bytes_sent % AVATAR_CHUNK_BYTES

    def reset(self) -> dict:
        self._send_control({"kind": "session.reset"})
        header = self._wait_for("reset_done")
        self._drain()
        return header

    def finish(self) -> dict:
        self._send_control({"kind": "session.finish"})
        header = self._wait_for("done")
        return header

    def next_media(self, timeout: float | None = None) -> tuple[dict, bytes] | None:
        try:
            return self.media_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def media_pending(self) -> bool:
        return not self.media_queue.empty()

    def _wait_for(self, kind: str, timeout_s: float = 120.0) -> dict:
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {kind}")
            try:
                header = self.control_queue.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                self._raise_if_dead()
                if self.closed.is_set():
                    raise RuntimeError("media stream closed") from None
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for {kind}") from None
                continue
            if header.get("kind") == kind:
                return header

    def _drain(self) -> None:
        while True:
            try:
                self.media_queue.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        self.closed.set()
        try:
            if self.control is not None:
                self._send_control({"kind": "shutdown"})
        except OSError:
            pass
        stop_workers((self.backbone, self.front), graceful_timeout=20 if self.control is not None else 0)
        for sock in (self.control, self.media, self.control_listener, self.media_listener):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        for path in (self.front_socket, self.media_socket, self.control_socket, self.text_socket):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass



@dataclass
class Session(ModeratedStream):
    session_id: str
    first_frame: bytes
    prompt: object
    control: WebSocket
    prompt_revision: int = 0
    video_codec: str = "h264"
    epoch: int = 0
    queue_revision: int = 0
    reference_ids: tuple[str, ...] = ()
    pending_reference_revision: int | None = None
    width: int = 0
    height: int = 0
    fps: float = 24.0
    source_width: int = 0
    source_height: int = 0
    first_frame_raw: bytes = b""
    media: WebSocket | None = None
    ingress: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=16))
    input_buffer: bytearray = field(default_factory=bytearray)
    input_pts_ms: int = 0
    control_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    media_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    runtime_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_analysis: float = 0.0
    task_pacer: asyncio.Task | None = None
    task_pump: asyncio.Task | None = None
    runtime_active: bool = False



class VideoServer(LiveModeration):
    def __init__(self, config_path: str | Path, *, supervisor=None, yidun_client=None) -> None:
        path = Path(config_path).expanduser().resolve()
        self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self._configure_moderation(has_audio=True, rtmp_default=True, yidun_client=yidun_client)
        media = self.cfg.get("media", {})
        fps = float(media.get("fps", AVATAR_FPS))
        chunk_frames = float(media.get("chunk_frames", 12))
        if fps != AVATAR_FPS or not 1 <= chunk_frames < float("inf"):
            raise ValueError(f"Avatar media requires {AVATAR_FPS} fps and chunk_frames of at least 1")
        self.chunk_ms = chunk_frames * 1000.0 / fps
        self.input_queue_chunks = int(media.get("input_queue_chunks", 2048))
        self.analysis = self.cfg.get("analysis", {})
        self.supervisor = supervisor or RuntimeSupervisor(
            str(path),
            prompt=self.cfg.get("prompt", "a person speaking"),
            frame_tap_fps=(
                float(self.analysis.get("fps", 5)) if self.analysis.get("enabled", True) else 0.0
            ),
            audio_aac=self.flv_enabled,
        )
        self.session: Session | None = None
        self.lock = asyncio.Lock()
        self.ready = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.app = FastAPI(title="S3-Engine", lifespan=self.lifespan)
        self.app.get("/health")(self.health)
        self.app.add_api_websocket_route("/control", self.control)
        self.app.add_api_websocket_route("/media", self.media)
        self._add_moderation_routes()

    @asynccontextmanager
    async def lifespan(self, app):
        async with self.moderation_lifespan(app):
            try:
                yield
            finally:
                if self.session is not None:
                    await self._cleanup(self.session)

    def _request_block(self, session: Session, reason: str) -> bool:
        if not super()._request_block(session, reason):
            return False
        self._spawn(self._block_session(session, reason))
        return True

    async def _block_session(self, session: Session, reason: str) -> None:
        try:
            await asyncio.gather(
                self._send_media(session, {"type": "media.blocked", "reason": reason}),
                self._send_control(session, {"type": "session.failed", "reason": {"code": reason, "message": "The live stream was interrupted by content moderation."}}),
                return_exceptions=True,
            )
        finally:
            await self._cleanup(session)

    async def health(self) -> dict:
        healthy = not isinstance(self.supervisor, RuntimeSupervisor) or self.supervisor.healthy()
        return {"ready": self.ready and healthy, "task": "avatar", "session": self.session is not None,
                **self.moderation_status()}

    async def control(self, websocket: WebSocket) -> None:
        await websocket.accept()
        session: Session | None = None
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                header = json.loads(message["text"])
                kind = header.get("type")
                if kind == "session.create":
                    payload = await websocket.receive_bytes()
                    session = await self._create(websocket, payload, header)
                    await self._send_control(session, {
                        "type": "session.accepted",
                        "reference_controls": "append-pop-batch-v1",
                        "reference_preparation": True,
                    })
                elif session is None:
                    await websocket.send_text(json.dumps({
                        "type": "session.failed",
                        "reason": {"message": "session.create must come first"},
                    }))
                    return
                elif kind == "audio.append":
                    payload = await websocket.receive_bytes()
                    await self._append_audio(session, payload)
                    await self._send_control(session, {
                        "type": "audio.ack", "seq": header["seq"],
                    })
                elif kind == "prompt.update":
                    revision = header["revision"]
                    timing = (
                        {"received_ns": time.monotonic_ns()}
                        if os.environ.get("ENGINE_PROMPT_TIMING") == "1"
                        else {}
                    )
                    async with session.runtime_lock:
                        session.prompt = header.get("prompt", session.prompt)
                        if session.runtime_active:
                            await asyncio.to_thread(
                                self.supervisor.update_prompt, session.prompt, revision, **timing
                            )
                            continue
                        session.prompt_revision = revision
                    await self._send_control(session, {
                        "type": "prompt.applied",
                        "revision": revision,
                        "epoch": session.epoch,
                        "chunk_seq": 0,
                    })
                elif kind == "reference.batch":
                    mutations = header.get("mutations")
                    has_images = isinstance(mutations, list) and any(
                        isinstance(mutation, dict) and mutation.get("type") == "reference.append"
                        for mutation in mutations
                    )
                    payload = await websocket.receive_bytes() if has_images else b""
                    await self._reference_batch(session, header, payload)
                elif kind == "reference.prepare":
                    await self._prepare_reference(session, header, await websocket.receive_bytes())
                elif kind == "reference.discard":
                    ref_id = header.get("reference_id")
                    if isinstance(ref_id, str) and 0 < len(ref_id) <= 128:
                        async with session.runtime_lock:
                            if session.runtime_active:
                                await asyncio.to_thread(self.supervisor.discard_prepared_reference, ref_id)
                elif kind == "session.interrupt":
                    await self._interrupt(session)
                    await self._send_control(session, {
                        "type": "session.interrupted", "epoch": session.epoch,
                    })
                elif kind == "session.finish":
                    await self._finish(session)
                    await self._send_control(session, {"type": "session.completed"})
                    break
                elif kind == "session.cancel":
                    break
                else:
                    await self._send_control(session, {
                        "type": "session.failed",
                        "reason": {"message": f"unknown message type {kind!r}"},
                    })
                    return
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await websocket.send_text(json.dumps({
                    "type": "session.failed",
                    "reason": {"message": str(exc)},
                }))
            except Exception:
                pass
        finally:
            if session is not None:
                await self._cleanup(session)

    async def _prepare_reference(self, session: Session, header: dict, payload: bytes) -> None:
        preparation_id = header.get("preparation_id")
        ref_id, content_type = header.get("reference_id"), header.get("content_type")
        try:
            if not all(isinstance(value, str) and 0 < len(value) <= 128 for value in (preparation_id, ref_id)):
                raise ValueError("Reference preparation requires valid IDs")
            if not isinstance(content_type, str) or content_type not in IMAGE_FORMATS or not 0 < len(payload) <= 8 * 1024 * 1024:
                raise ValueError("Reference preparation requires a supported image")
            async with session.runtime_lock:
                if session.closed or session.blocked_reason or not session.runtime_active:
                    raise ValueError("Reference preparation requires an active video stream")
                await asyncio.to_thread(self.supervisor.prepare_reference, preparation_id, ref_id, content_type, payload)
        except ValueError as exc:
            await self._send_control(session, {"type": "reference.prepared", "preparation_id": preparation_id,
                                               "ok": False, "error": str(exc)})

    async def _reference_batch(self, session: Session, header: dict, payload: bytes) -> None:
        async with session.runtime_lock:
            try:
                if session.closed or session.blocked_reason or not session.runtime_active:
                    raise ValueError("reference updates require an active video stream")
                if session.pending_reference_revision is not None:
                    raise ValueError("another reference batch is awaiting a video boundary")
                batch = plan_reference_batch(header, payload, session.reference_ids, session.queue_revision)
                session.pending_reference_revision = batch.revision
                try:
                    await asyncio.to_thread(self.supervisor.update_references, batch)
                except ValueError:
                    session.pending_reference_revision = None
                    raise
            except ValueError as exc:
                await self._send_control(session, {
                    "type": "reference.failed",
                    "revision": header.get("revision", 0),
                    "mode": "r2v" if session.reference_ids else "i2v",
                    "reason": {"code": "invalid_reference_batch", "message": str(exc)},
                })

    async def _create(self, websocket: WebSocket, payload: bytes, header: dict) -> Session:
        async with self.lock:
            if self.session is not None:
                raise RuntimeError("another session is active")
            codec = header.get("video_codec", "h264")
            if codec != "h264":
                raise ValueError(f"unsupported video codec {codec!r}")
            session = Session(
                session_id=header.get("session_id", ""),
                first_frame=payload,
                prompt=header.get("prompt", self.cfg.get("prompt", "a person speaking")),
                control=websocket,
                video_codec=codec,
                ingress=asyncio.Queue(maxsize=self.input_queue_chunks),
            )
            self.session = session
            return session

    async def media(self, websocket: WebSocket) -> None:
        session = self.session
        if session is None or session.media is not None:
            await websocket.close(code=1008, reason="session unavailable")
            return
        await websocket.accept()
        session.media = websocket
        try:
            await self._start_media(session)
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await self._send_control(session, {
                    "type": "session.failed",
                    "reason": {"message": str(exc)},
                })
            except Exception:
                pass
        finally:
            await self._cleanup(session)

    async def _start_media(self, session: Session) -> None:
        image = Image.open(io.BytesIO(session.first_frame)).convert("RGB")
        session.source_width, session.source_height = image.size
        session.first_frame_raw = image.tobytes()
        async with session.runtime_lock:
            if session.closed:
                return
            session.runtime_active = True
            ready = await asyncio.to_thread(
                self.supervisor.session_start,
                session.first_frame_raw,
                session.source_width,
                session.source_height,
                session.prompt,
                session.prompt_revision,
            )
            if session.closed:
                return
            session.width = int(ready["width"])
            session.height = int(ready["height"])
            session.fps = float(ready["fps"])
            await self._send_media(session, {"type": "media.accepted"})
            session.task_pacer = asyncio.create_task(self._pacer(session))
            session.task_pump = asyncio.create_task(self._pump(session))
            self._open_moderated_stream(session)

    async def _pump(self, session: Session) -> None:
        while not session.stop.is_set():
            item = await asyncio.to_thread(self.supervisor.next_media, 0.2)
            if session.stop.is_set():
                return
            if item is None:
                try:
                    self.supervisor._raise_if_dead()
                except RuntimeError as exc:
                    self.ready = False
                    await self._send_control(session, {
                        "type": "session.failed",
                        "reason": {"message": str(exc)},
                    })
                    return
                continue
            header, payload = item
            kind = header.get("kind")
            if kind in {"prompt.applied", "prompt.failed"}:
                outcome = dict(header)
                outcome["type"] = outcome.pop("kind")
                timing = outcome.pop("timing", None)
                await self._send_control(session, {**outcome, "epoch": session.epoch})
                if timing is not None:
                    timing["ack_sent"] = time.monotonic_ns()
                    logging.getLogger("uvicorn.error").info(
                        "Avatar prompt timing revision=%s chunk=%s %s",
                        outcome["revision"], outcome["chunk_seq"], json.dumps(timing),
                    )
                continue
            if kind in {"reference.applied", "reference.failed"}:
                if header["revision"] != session.pending_reference_revision:
                    raise RuntimeError("runtime delivered an unexpected reference outcome")
                if kind == "reference.applied":
                    session.queue_revision = header["queue_revision"]
                    session.reference_ids = tuple(header["active_reference_ids"])
                session.pending_reference_revision = None
                await self._send_control(session, {
                    **{key: value for key, value in header.items() if key != "kind"},
                    "type": kind,
                    "mode": "r2v" if session.reference_ids else "i2v",
                    "epoch": session.epoch,
                })
                continue
            if kind == "reference.prepared":
                await self._send_control(session, {**header, "type": kind})
                continue
            if session.flv is not None:
                try:
                    session.flv.feed(header, payload)
                except (KeyError, ValueError):
                    self._request_block(session, "moderation_failed")
                    return
            if header.get("codec") == "aac":
                continue
            if kind == "frame_tap":
                await self._analysis(session, header, payload)
            elif kind == "config":
                await self._send_media(session, {
                    "type": "media.config",
                    "kind": header.get("media"),
                    "codec": header.get("codec"),
                    "codec_string": header.get("codec_string"),
                    "description": header.get("description"),
                    "width": header.get("width"),
                    "height": header.get("height"),
                    "fps": header.get("fps"),
                    "sample_rate": header.get("sample_rate"),
                    "channels": header.get("channels"),
                })
            elif kind == "video":
                await self._send_media(session, {
                    "type": "media.video",
                    "codec": header.get("codec"),
                    "pts_ms": header.get("pts_ms"),
                    "keyframe": header.get("keyframe"),
                    "frame_index": header.get("frame_index"),
                    "width": header.get("width"),
                    "height": header.get("height"),
                    "byte_length": len(payload),
                }, payload)
            elif kind == "audio":
                await self._send_media(session, {
                    "type": "media.audio",
                    "codec": "opus",
                    "pts_ms": header.get("pts_ms"),
                    "byte_length": len(payload),
                }, payload)

    async def _append_audio(self, session: Session, payload: bytes) -> None:
        if session.closed or session.blocked_reason:
            return
        if len(payload) % 2:
            raise ValueError("PCM16 payload length must be even")
        session.input_buffer.extend(payload)
        target_bytes = round(AVATAR_INPUT_RATE * self.chunk_ms / 1000.0) * 2
        while len(session.input_buffer) >= target_bytes:
            chunk = bytes(session.input_buffer[:target_bytes])
            del session.input_buffer[:target_bytes]
            await session.ingress.put(chunk)

    async def _pacer(self, session: Session) -> None:
        loop = asyncio.get_running_loop()
        next_time = loop.time()
        while not session.stop.is_set():
            now = loop.time()
            if next_time > now:
                await asyncio.sleep(next_time - now)
            chunk = await session.ingress.get()
            next_time = loop.time() + self.chunk_ms / 1000.0
            delivery = asyncio.create_task(asyncio.to_thread(
                self.supervisor.audio, chunk, session.input_pts_ms
            ))
            try:
                await asyncio.shield(delivery)
            except asyncio.CancelledError:
                # The local worker must finish its one pending audio command before reset.
                await asyncio.gather(delivery, return_exceptions=True)
                raise
            except Exception as exc:
                await self._send_control(session, {
                    "type": "session.failed",
                    "reason": {"message": str(exc)},
                })
                return
            session.input_pts_ms += round(self.chunk_ms)

    async def _analysis(self, session: Session, header: dict, payload: bytes) -> None:
        cfg = self.analysis
        if not cfg.get("enabled", True) or session.control is None:
            return
        now = time.monotonic()
        if now - session.last_analysis < 1.0 / float(cfg.get("fps", 5)):
            return
        session.last_analysis = now
        width, height = int(header["width"]), int(header["height"])
        image = Image.fromarray(np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3))
        max_width = int(cfg.get("max_width", 640))
        if max_width and image.width > max_width:
            image = image.resize(
                (max_width, round(image.height * max_width / image.width)),
                Image.BILINEAR,
            )
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=int(cfg.get("jpeg_quality", 80)))
        jpeg = out.getvalue()
        try:
            await self._send_control(session, {
                "type": "media.video",
                "epoch": session.epoch,
                "queue_revision": header.get("queue_revision", 0),
                "pts_ms": header["pts_ms"],
                "frame_index": header["frame_index"],
                "byte_length": len(jpeg),
            }, jpeg)
        except Exception:
            pass

    async def _send_control(self, session: Session, header: dict, payload: bytes | None = None) -> None:
        async with session.control_lock:
            await session.control.send_text(
                json.dumps({**PROTOCOL, **header}, separators=(",", ":"))
            )
            if payload is not None:
                await session.control.send_bytes(payload)

    async def _send_media(self, session: Session, header: dict, payload: bytes | None = None) -> None:
        if session.media is None:
            return
        async with session.media_lock:
            if session.blocked_reason and header.get("type") != "media.blocked":
                return
            await session.media.send_text(json.dumps(header, separators=(",", ":")))
            if payload is not None:
                await session.media.send_bytes(payload)

    async def _interrupt(self, session: Session) -> None:
        async with session.runtime_lock:
            self._drain(session.ingress)
            session.input_buffer.clear()
            if session.runtime_active:
                await asyncio.to_thread(self.supervisor.interrupt)

    async def _finish(self, session: Session) -> None:
        async with session.runtime_lock:
            if session.task_pacer is not None:
                session.task_pacer.cancel()
                await asyncio.gather(session.task_pacer, return_exceptions=True)
                session.task_pacer = None
            self._drain(session.ingress)
            if session.runtime_active:
                await asyncio.to_thread(self.supervisor.finish)
                session.runtime_active = False
                for _ in range(200):
                    if not self.supervisor.media_pending():
                        break
                    await asyncio.sleep(0.01)
        await self._send_media(session, {"type": "media.done"})

    async def _cleanup(self, session: Session) -> None:
        if session.closed:
            return
        await self._close_moderated_stream(session)
        if session.task_pacer is not None:
            session.task_pacer.cancel()
        if session.task_pump is not None:
            session.task_pump.cancel()
        for task in (session.task_pacer, session.task_pump):
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
        async with session.runtime_lock:
            if session.runtime_active:
                try:
                    await asyncio.to_thread(self.supervisor.reset)
                except Exception:
                    pass
                session.runtime_active = False
        if session.media is not None:
            try:
                await session.media.close()
            except Exception:
                pass
            session.media = None
        try:
            await session.control.close()
        except Exception:
            pass
        if self.session is session:
            self.session = None


    @staticmethod
    def _drain(queue_obj: asyncio.Queue) -> None:
        while True:
            try:
                queue_obj.get_nowait()
            except asyncio.QueueEmpty:
                return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs/engine/video_server.yaml")
    args = parser.parse_args()
    try:
        path = Path(args.config).expanduser()
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        managed = "models" in config
        if managed:
            from .model_server import ModelServer

            server = ModelServer(path)
        elif config.get("task") == "editing":
            from .editing_server import EditingServer

            server = EditingServer(path)
        elif config.get("task") == "avatar":
            server = VideoServer(path)
        else:
            raise ValueError("Set task to avatar or editing, or configure the four models")
    except ValueError as exc:
        raise SystemExit(f"Video server configuration error: {exc}") from None
    cfg = server.cfg
    try:
        if not managed:
            server.supervisor.start()
            if isinstance(server, VideoServer):
                server.ready = True
        uvicorn.run(
            server if managed else server.app,
            host=os.environ.get("ENGINE_HOST") or cfg.get("host", "127.0.0.1"),
            port=int(cfg.get("port", 10802)),
            ssl_keyfile=os.environ.get("ENGINE_SSL_KEYFILE") or None,
            ssl_certfile=os.environ.get("ENGINE_SSL_CERTFILE") or None,
            ws_max_size=64 * 1024 * 1024,
            access_log=False,  # Moderation stream URLs carry private session tokens.
        )
    finally:
        if not managed:
            server.supervisor.close()


if __name__ == "__main__":
    main()
