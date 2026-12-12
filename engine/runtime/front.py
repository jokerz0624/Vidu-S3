from __future__ import annotations

import argparse
import os
import select
import socket
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download

from ..text_encoder import T5GemmaTextEncoder
from ..transformer import ViduS3AvatarRefinerRequest, build_vidu_s3_model
from ..video_vae.wvae import WVAEProcessor
from .compile_cache import CompileArtifactCache
from .contracts import AVATAR_AUDIO_RATE, AVATAR_CONTROL_IDLE_SECONDS, AVATAR_FPS, model_resolution
from .ipc import broadcast_tensors, connect, recv_msg, send_frame, send_msg
from .nccl_compat import configure_nccl_graph_registration
from .package_encoder import PackageEncoder
from .shm_queue import SharedChunkQueue
from .worker_lifecycle import wait_for_gpu_load


def _resolve(path: str, filename: str | None = None, subfolder: str | None = None) -> str:
    local = Path(path).expanduser()
    if local.is_file():
        return str(local)
    if local.is_dir():
        folder = local / (subfolder or "")
        return str(folder / filename) if filename else str(folder)
    return hf_hub_download(
        repo_id=path,
        filename=filename or "model.safetensors",
        subfolder=subfolder,
    )


def _image_tensor(
    payload: bytes,
    width: int,
    height: int,
    target_hw: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    array = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
    image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float()
    image = image.to(device).div_(127.5).sub_(1.0)
    if image.shape[-2:] != target_hw:
        downsampling = target_hw[0] < height or target_hw[1] < width
        image = F.interpolate(
            image, size=target_hw, mode="bicubic" if downsampling else "bilinear",
            align_corners=False, antialias=downsampling,
        )
        if downsampling:
            image.clamp_(-1.0, 1.0)
    return image.to(dtype)


def _waveform_bytes(waveform: torch.Tensor) -> bytes:
    pcm = waveform.detach().float().cpu().numpy()
    if pcm.ndim == 1:
        pcm = pcm[None]
    pcm = np.clip(pcm, -1.0, 1.0)
    pcm = np.rint(pcm.T * 32767.0).astype("<i2")
    return pcm.tobytes()


def _build_video_vae(config: dict) -> WVAEProcessor:
    video = config["video_vae"]
    decoder = video.get("decoder", "light")
    if decoder == "light":
        options = config["lightvae"]
        filename = video.get("filename")
        student = {
            "studentPath": _resolve(options["path"], options.get("filename"), options.get("subfolder")),
            "pruning_rate": options["pruning_rate"],
            "use_ema": options["use_ema"],
        }
    elif decoder == "wan22":
        options = video
        filename = video.get("filename") or "Wan2.2_VAE.pth"
        student = {}
    else:
        raise ValueError(f"Unsupported video VAE decoder: {decoder!r}")

    return WVAEProcessor(
        _resolve(video["path"], filename),
        use_light_decoder=decoder == "light",
        decoder_only=False,
        dtype=options["dtype"],
        parallel=True,
        optimization=options.get("optimization", "baseline"),
        single_frame_conv2d=options.get("single_frame_conv2d", False),
        single_image_encode_max_pixels=options.get("single_image_encode_max_pixels"),
        **student,
    )


def _run(args, cfg: dict, device: torch.device) -> None:
    compile_cache = CompileArtifactCache("front", cfg)
    rank_zero = dist.get_rank() == 0
    pipeline_text = args.text_socket is not None and cfg["text_encoder"].get("pipeline_parallel", False)
    command_group = dist.new_group(backend="gloo")
    preset = int(cfg.get("resolution", {}).get("backbone", 512))
    seed = int(cfg.get("seed", 0))
    vae = _build_video_vae(cfg)
    vae.initialize()
    options = dict(cfg["refiner"], role="refiner", device=device, cp_group=dist.group.WORLD)
    refiner = build_vidu_s3_model(options, task="avatar")
    if args.text_socket is not None and (rank_zero or not pipeline_text):
        text = T5GemmaTextEncoder.from_config(dict(cfg["text_encoder"], device=str(device)))
        text.encode("A person faces the camera.")
        text.encode("A person faces the camera. " * 64)
        for gpu in range(dist.get_world_size()) if pipeline_text else (device,):
            torch.cuda.synchronize(gpu)

    dist.barrier(group=command_group)
    text_conn = None
    if rank_zero:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(args.socket)
        server.listen(1)
        if args.text_socket is not None:
            text_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            text_server.bind(args.text_socket)
            text_server.listen(1)
            mode = f"{'PP' if pipeline_text else 'TP'}{dist.get_world_size()}"
            print(f"Avatar T5Gemma {mode} ready on the refiner GPUs", flush=True)
        media = connect(args.media_socket)
        send_frame(media, {"kind": "front_ready"})
        print("Avatar refiner and streaming VAE ready", flush=True)
        conn, _ = server.accept()
        hello = recv_msg(conn)
        queue = SharedChunkQueue(
            hello["slots"], hello["slot_size"], name=hello["shm_name"]
        )
        if args.text_socket is not None:
            text_conn, _ = text_server.accept()
            text_server.close()

    media_lock = threading.Lock()
    pipeline: PackageEncoder | None = None
    reference_latent = None
    frame_index = latent_start = 0
    last_frame_tap = 0.0

    def reset_session() -> None:
        nonlocal pipeline, reference_latent, frame_index, latent_start, last_frame_tap
        if pipeline is not None:
            pipeline.close()
            pipeline = None
        vae.streaming_decode_finish()
        refiner.reset()
        compile_cache.save()
        reference_latent = None
        frame_index = latent_start = 0
        last_frame_tap = 0.0

    def process_chunk(msg: dict) -> None:
        nonlocal reference_latent, latent_start, frame_index, last_frame_tap
        slot, index = int(msg["slot"]), int(msg["index"])
        timing = next((outcome["timing"] for outcome in msg["prompt_outcomes"] if "timing" in outcome), None)
        if timing is not None:
            timing["front_started"] = time.monotonic_ns()
        item = queue.get(slot) if rank_zero else {}
        video_latent, audio_ref = broadcast_tensors(
            device, item.get("video_latent"), item.get("audio_ref"),
        )
        refined = refiner.infer(ViduS3AvatarRefinerRequest(
            video_latent=video_latent,
            audio_ref=audio_ref,
            reference_latent=reference_latent,
            latent_start=latent_start,
            seed=seed,
        )).video_latent
        frames = vae.streaming_decode_chunk(refined[0])
        expected = 1 + 4 * (refined.shape[2] - 1) if index == 0 else 4 * refined.shape[2]
        if len(frames) != expected:
            raise RuntimeError(f"VAE returned {len(frames)} frames for chunk {index}, expected {expected}")
        reference_latent = vae.encode_single_image(frames[-1:]).transpose(1, 2)
        latent_start += video_latent.shape[2]

        if rank_zero:
            if msg["prompt_outcomes"]:
                if timing is not None:
                    torch.cuda.synchronize(device)
                    timing["front_ready"] = time.monotonic_ns()
                with media_lock:
                    for outcome in msg["prompt_outcomes"]:
                        send_frame(media, outcome)
            pixels = vae.diff_to_uint8_pixels(frames)
            start_ms = round(frame_index * 1000 / AVATAR_FPS)
            pipeline.submit_video(pixels, frame_index, index, start_ms)
            waveform = item["waveform"]
            if index == 0:
                # Align body audio with the frame after the VAE head.
                waveform = F.pad(waveform, (AVATAR_AUDIO_RATE // AVATAR_FPS, 0))
            pipeline.submit_audio(_waveform_bytes(waveform), index, start_ms)
            frame_index += len(pixels)
            now = time.monotonic()
            if args.frame_tap_fps > 0 and now - last_frame_tap >= 1.0 / args.frame_tap_fps:
                last_frame_tap = now
                frame = np.ascontiguousarray(pixels[-1])
                with media_lock:
                    send_frame(media, {
                        "kind": "frame_tap",
                        "pts_ms": round((frame_index - 1) * 1000 / AVATAR_FPS),
                        "queue_revision": msg["queue_revision"],
                        "frame_index": frame_index - 1,
                        "width": int(frame.shape[1]),
                        "height": int(frame.shape[0]),
                    }, frame.tobytes())
            send_msg(conn, {"kind": "ack", "slot": slot})

    deferred = None

    def service_video_between_text_layers(_layer, _inputs, _output) -> None:
        nonlocal deferred
        if deferred is not None:
            return
        pending = [None]
        if rank_zero and select.select([conn], [], [], 0)[0]:
            pending[0] = recv_msg(conn) or {"kind": "shutdown"}
        dist.broadcast_object_list(pending, src=0, group=command_group)
        if pending[0] is not None:
            if pending[0]["kind"] == "chunk":
                with torch.inference_mode(False):
                    process_chunk(pending[0])
            else:
                deferred = pending[0]

    text_hooks = []
    if args.text_socket is not None and not pipeline_text:
        text_hooks = [
            layer.register_forward_hook(service_video_between_text_layers)
            for layer in text.encoder.layers[3::4]
        ]

    try:
        while True:
            control = [deferred]
            deferred = None
            if rank_zero and control[0] is None:
                inputs = [conn, text_conn] if text_conn is not None else [conn]
                readable, _, _ = select.select(inputs, [], [], AVATAR_CONTROL_IDLE_SECONDS)
                if not readable:
                    control[0] = {"kind": "idle"}
                elif conn in readable:
                    control[0] = recv_msg(conn) or {"kind": "shutdown"}
                else:
                    control[0] = recv_msg(text_conn) or {"kind": "text.closed"}
                    if control[0]["kind"] == "text.closed":
                        text_conn.close()
                        text_conn = None
            dist.broadcast_object_list(control, src=0, group=command_group)
            msg = control[0]
            kind = msg["kind"]

            if kind == "idle":
                continue
            if kind == "text.encode":
                started_ns = time.monotonic_ns() if "requested_ns" in msg else None
                if rank_zero or not pipeline_text:
                    embedding, attention_mask = text.encode(msg["caption"], return_attention_mask=True)
                if rank_zero:
                    if started_ns is not None:
                        torch.cuda.synchronize(device)
                        print(
                            f"Avatar text timing requested_ns={msg['requested_ns']} "
                            f"started_ns={started_ns} ready_ns={time.monotonic_ns()}",
                            flush=True,
                        )
                    send_msg(text_conn, {
                        "kind": "text.encoded", "embedding": embedding.cpu(),
                        "attention_mask": attention_mask.cpu(),
                    })

            elif kind == "session.start":
                reset_session()
                width, height = int(msg["width"]), int(msg["height"])
                low_hw = model_resolution(width, height, preset)
                high_hw = tuple(2 * size for size in low_hw)
                image = _image_tensor(msg["first_frame"], width, height, low_hw, device, vae.dtype)
                low = vae.encode_single_image(image).transpose(1, 2)
                image = _image_tensor(msg["first_frame"], width, height, high_hw, device, vae.dtype)
                reference_latent = vae.encode_single_image(image).transpose(1, 2)

                if rank_zero:
                    pipeline = PackageEncoder(
                        media, media_lock, width=high_hw[1], height=high_hw[0],
                        fps=AVATAR_FPS, audio_aac=args.audio_aac,
                    )
                    send_msg(conn, {"kind": "session.latent", "video_latent": low.cpu()})
                    with media_lock:
                        send_frame(media, {
                            "kind": "session.ready",
                            "fps": AVATAR_FPS,
                            "width": high_hw[1],
                            "height": high_hw[0],
                            "sample_rate": AVATAR_AUDIO_RATE,
                            "channels": 2,
                        })

            elif kind in {"reference.encode", "reference.prepare_image"}:
                latents = {}
                for ref_id, (width, height, payload) in msg["images"].items():
                    image = _image_tensor(payload, width, height, (height, width), device, vae.dtype)
                    latent = vae.encode_single_image(image).transpose(1, 2)
                    if rank_zero:
                        latents[ref_id] = latent.cpu()
                if rank_zero:
                    destination = text_conn if kind == "reference.prepare_image" else conn
                    if all(torch.isfinite(latent).all() for latent in latents.values()):
                        send_msg(destination, {"kind": "reference.encoded", "latents": latents})
                    elif kind == "reference.prepare_image" or msg.get("preparing"):
                        send_msg(destination, {"kind": "reference.encode_failed"})
                    else:
                        with media_lock:
                            send_frame(media, {
                                "kind": "reference.failed", "revision": msg["revision"],
                                "reason": {"code": "reference_encoding_failed"},
                            })
                        send_msg(conn, {"kind": "reference.encode_failed"})

            elif kind == "reference.prepared":
                if rank_zero:
                    with media_lock:
                        send_frame(media, msg)

            elif kind == "chunk":
                process_chunk(msg)

            elif kind in {"session.reset", "session.finish"}:
                reset_session()
                if rank_zero:
                    reply, event = ("reset_ack", "reset_done") if kind == "session.reset" else ("done", "done")
                    send_msg(conn, {"kind": reply})
                    with media_lock:
                        send_frame(media, {"kind": event})

            elif kind == "shutdown":
                reset_session()
                break
    finally:
        compile_cache.save()
        for hook in text_hooks:
            hook.remove()
        if rank_zero:
            if text_conn is not None:
                text_conn.close()
            queue.close()
            conn.close()
            media.close()
            server.close()
            os.remove(args.socket)

    refiner.release()
    vae.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--media-socket", required=True)
    parser.add_argument("--text-socket")
    parser.add_argument("--frame-tap-fps", type=float, default=0.0)
    parser.add_argument("--audio-aac", action="store_true")
    args = parser.parse_args()

    wait_for_gpu_load()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    configure_nccl_graph_registration()
    dist.init_process_group("nccl", device_id=device)
    try:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        _run(args, cfg, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
