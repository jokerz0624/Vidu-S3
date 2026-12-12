from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import socket
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch
import torch.distributed as dist
import yaml

from ..audio_vae import DacAudioVAE
from ..text_encoder import T5GemmaTextEncoder
from ..transformer import ViduS3AvatarBackboneRequest, build_vidu_s3_model
from ..wav2vec import Wav2Vec2Encoder
from ..wav2vec.encoder import sinc_resample
from .compile_cache import CompileArtifactCache
from .contracts import AVATAR_AUDIO_RATE, AVATAR_CHUNK_BYTES, AVATAR_CONTROL_IDLE_SECONDS, AVATAR_INPUT_RATE
from .ipc import broadcast_tensors, connect, recv_msg, send_msg
from .nccl_compat import configure_nccl_graph_registration
from .prompt_updates import PromptUpdates
from .references import MAX_REFERENCES
from .shm_queue import SharedChunkQueue
from .worker_lifecycle import wait_for_gpu_load


SLOTS = 2
SLOT_SIZE = 16 * 1024 * 1024
HEAD_SAMPLES = AVATAR_AUDIO_RATE // 6
HEAD_TOKENS = 8
BODY_TOKENS = 25
DAC_CONTEXT_TOKENS = 5
PREPARED_REFERENCES = 6


def _caption(prompt: str | dict) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt.get("text"), str):
        return prompt["text"]
    return json.dumps(prompt, ensure_ascii=False)


def _encode_remote_text(sock: socket.socket, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
    request = {"kind": "text.encode", "caption": caption}
    if os.environ.get("ENGINE_PROMPT_TIMING") == "1":
        request["requested_ns"] = monotonic_ns()
    send_msg(sock, request)
    reply = recv_msg(sock)
    if reply is None or reply.get("kind") != "text.encoded":
        raise RuntimeError("Front worker did not return a text embedding")
    return reply["embedding"], reply["attention_mask"]


def _control_messages(sock: socket.socket, preparing=None):
    """Rechunk incoming PCM on the Avatar model's 500 ms grid."""
    pending = bytearray()
    while True:
        if not select.select([sock], [], [], 0.25 if preparing else AVATAR_CONTROL_IDLE_SECONDS)[0]:
            yield {"kind": "idle"}
            continue
        message = recv_msg(sock)
        if message is None:
            break
        kind = message["kind"]
        if kind == "audio":
            pending.extend(message["pcm"])
            while len(pending) >= AVATAR_CHUNK_BYTES:
                pcm = bytes(pending[:AVATAR_CHUNK_BYTES])
                del pending[:AVATAR_CHUNK_BYTES]
                yield {"kind": "audio", "pcm": pcm}
            send_msg(sock, {"kind": "audio.ack"})
            continue
        if kind == "session.finish" and pending:
            yield {"kind": "audio", "pcm": bytes(pending).ljust(AVATAR_CHUNK_BYTES, b"\0")}
        if kind in {"session.start", "session.interrupt", "session.reset", "session.finish"}:
            pending.clear()
        yield message
        if kind == "shutdown":
            return
    yield {"kind": "shutdown"}


def _waveform(pcm: bytes) -> torch.Tensor:
    mono = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32)) / 32768.0
    return sinc_resample(mono, AVATAR_INPUT_RATE, AVATAR_AUDIO_RATE).expand(1, 2, -1).contiguous()


def _reference_key(image: tuple[int, int, bytes]) -> tuple[int, int, bytes]:
    width, height, pixels = image
    return width, height, hashlib.sha256(pixels).digest()


def _encode_remote_reference(sock, ref_id, image):
    send_msg(sock, {"kind": "reference.prepare_image", "images": {ref_id: image}})
    reply = recv_msg(sock)
    return reply["latents"][ref_id] if reply and reply["kind"] == "reference.encoded" else None


def _audio_condition(
    dac: DacAudioVAE, speech: Wav2Vec2Encoder, wave: torch.Tensor, previous: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if previous is None:
        tokens = HEAD_TOKENS
        dac_wave = speech_wave = wave
    else:
        tokens = BODY_TOKENS
        context_samples = DAC_CONTEXT_TOKENS * dac.downsampling_ratio
        dac_wave = torch.cat((previous[..., -context_samples:], wave), dim=-1)
        speech_wave = torch.cat((previous, wave), dim=-1)
    audio_ref = dac.encode(dac_wave)[..., -tokens:]
    speech_cond = speech.encode(speech_wave).transpose(1, 2)[..., -tokens:]
    if audio_ref.shape[-1] != tokens or speech_cond.shape[-1] != tokens:
        raise RuntimeError(f"Avatar audio encoders must both produce {tokens} tokens")
    return audio_ref.contiguous(), speech_cond.contiguous()


def _load_backbone(transformer: dict, timesteps, device: torch.device):
    options = dict(transformer, role="backbone", device=device)
    options.setdefault("timesteps", timesteps)
    group_key = "tp_group" if options.get("variant", "pro") == "pro" else "cp_group"
    options[group_key] = dist.group.WORLD
    return build_vidu_s3_model(options, task="avatar")


def _run(args, cfg: dict, device: torch.device) -> None:
    compile_cache = CompileArtifactCache("backbone", cfg)
    rank_zero = dist.get_rank() == 0
    command_group = dist.new_group(backend="gloo")
    model = _load_backbone(cfg["transformer"], cfg.get("timesteps"), device)
    seed = int(cfg.get("seed", 0))

    preparations = {}
    prepared = OrderedDict()
    with ExitStack() as cleanup:
        cleanup.callback(compile_cache.save)
        if rank_zero:
            if args.text_socket is None:
                text = T5GemmaTextEncoder.from_config(cfg["text_encoder"])
                encode_prompt = partial(text.encode, return_attention_mask=True)
            dac = DacAudioVAE.from_config(cfg["audio_vae"])
            if (dac.sample_rate, dac.downsampling_ratio) != (AVATAR_AUDIO_RATE, 960):
                raise ValueError("Avatar audio requires the 48 kHz / 960 DAC grid")
            speech = Wav2Vec2Encoder.from_config(cfg["wav2vec"])
            silence = torch.zeros(1, 2, HEAD_SAMPLES)
            head_audio, head_speech = _audio_condition(dac, speech, silence, None)
            queue = SharedChunkQueue(SLOTS, SLOT_SIZE, create=True)
            cleanup.callback(queue.close, unlink=True)
            front = cleanup.enter_context(closing(connect(args.socket, timeout_s=args.startup_timeout)))
            control = cleanup.enter_context(closing(connect(args.control_socket)))
            send_msg(front, {"kind": "hello", "shm_name": queue.shm.name,
                             "slots": SLOTS, "slot_size": SLOT_SIZE})
            text_socket = None
            if args.text_socket is not None:
                text_socket = cleanup.enter_context(closing(connect(args.text_socket)))
                encode_prompt = partial(_encode_remote_text, text_socket)
            text_executor = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
            commands = _control_messages(control, preparations)

        dist.barrier()
        if rank_zero:
            send_msg(control, {"kind": "ready"})
            print(f"Avatar {cfg['transformer'].get('variant', 'pro')} backbone ready", flush=True)

        head = None
        resolution = None
        prompts = None
        active_references = {}
        staged_references = None
        reference_latents = ()
        queue_revision = 0
        chunk_index = inflight = 0
        previous_wave = None

        def acknowledge_chunk() -> None:
            nonlocal inflight
            reply = recv_msg(front)
            if reply is None or reply.get("kind") != "ack":
                raise RuntimeError(f"front did not acknowledge a chunk: {reply!r}")
            inflight -= 1

        def report_preparation(prep_id, ref_id, key, latent) -> None:
            response = {"kind": "reference.prepared", "preparation_id": prep_id, "ok": latent is not None}
            if latent is None:
                response["error"] = "Avatar reference image encoding failed"
            else:
                prepared[ref_id] = (key, latent)
                prepared.move_to_end(ref_id)
                if len(prepared) > PREPARED_REFERENCES + MAX_REFERENCES:
                    prepared.popitem(last=False)
            send_msg(front, response)

        while True:
            command = [None]
            if rank_zero:
                message = next(commands)
                for prep_id, (ref_id, key, job) in tuple(preparations.items()):
                    if not job.done():
                        continue
                    del preparations[prep_id]
                    try:
                        latent = job.result()
                    except Exception:
                        latent = None
                    report_preparation(prep_id, ref_id, key, latent)
                command[0] = message if message["kind"] == "backbone.reload" else {"kind": message["kind"]}
            dist.broadcast_object_list(command, src=0, group=command_group)
            kind = command[0]["kind"]

            if kind == "idle":
                continue
            if kind == "backbone.reload":
                if resolution is not None:
                    raise RuntimeError("Cannot reload an active Avatar session")
                if command[0]["transformer"] != cfg["transformer"]:
                    # Exports are process-wide. Keep mixed model artifacts out of the startup cache.
                    compile_cache.save()
                    compile_cache.enabled = False
                model.release()
                del model
                torch.cuda.empty_cache()
                model = _load_backbone(command[0]["transformer"], cfg.get("timesteps"), device)
                dist.barrier(group=command_group)
                if rank_zero:
                    send_msg(control, {"kind": "backbone.ready"})
                continue
            if kind == "session.start":
                image_latent = prompt_emb = prompt_mask = audio_ref = speech_cond = None
                geometry = [None]
                if rank_zero:
                    while inflight:
                        acknowledge_chunk()
                    caption = _caption(message["prompt"])
                    initial_text = text_executor.submit(encode_prompt, caption)
                    send_msg(front, message)
                    reply = recv_msg(front)
                    if reply is None or reply.get("kind") != "session.latent":
                        raise RuntimeError(f"front did not return the initial latent: {reply!r}")
                    image_latent = reply["video_latent"]
                    geometry[0] = tuple(int(size) * 16 for size in image_latent.shape[-2:])
                    prompt_emb, prompt_mask = initial_text.result()
                    prompts = PromptUpdates(
                        text_executor, encode_prompt, caption, (prompt_emb, prompt_mask),
                        message["prompt_revision"],
                    )
                    audio_ref, speech_cond = head_audio, head_speech
                    previous_wave = silence
                dist.broadcast_object_list(geometry, src=0, device=device)
                resolution = geometry[0]
                image_latent, prompt_emb, prompt_mask, audio_ref, speech_cond = broadcast_tensors(
                    device, image_latent, prompt_emb, prompt_mask, audio_ref, speech_cond,
                )
                head = model.infer(ViduS3AvatarBackboneRequest(
                    prompt=prompt_emb, prompt_mask=prompt_mask, audio_ref=audio_ref, speech_cond=speech_cond,
                    resolution=resolution, cond_video_latent=image_latent, seed=seed, mode="prefill",
                )).video_latent
                active_references = {}
                staged_references = None
                reference_latents = ()
                queue_revision = 0
                chunk_index = 0

            elif kind == "audio" and resolution is not None:
                prompt_emb = prompt_mask = audio_ref = speech_cond = None
                timing = None
                new_references = ()
                if rank_zero:
                    embedding, outcomes = prompts.poll(chunk_index)
                    if staged_references is not None:
                        candidate, boundary = staged_references
                        for outcome in outcomes:
                            if outcome["revision"] != boundary["revision"]:
                                continue
                            if outcome["kind"] == "prompt.applied":
                                active_references = candidate
                                queue_revision = boundary["queue_revision"]
                                # No extra tensors means keep. A single None means clear.
                                new_references = tuple(candidate.values()) or (None,)
                                outcome.update(boundary, kind="reference.applied", action="batch")
                            else:
                                outcome["kind"] = "reference.failed"
                            staged_references = None
                            break
                    timing = next((outcome["timing"] for outcome in outcomes if "timing" in outcome), None)
                    if embedding is not None:
                        prompt_emb, prompt_mask = embedding
                    wave = _waveform(message["pcm"])
                    audio_ref, speech_cond = _audio_condition(dac, speech, wave, previous_wave)
                    previous_wave = wave
                prompt_emb, prompt_mask, audio_ref, speech_cond, *replacement = broadcast_tensors(
                    device, prompt_emb, prompt_mask, audio_ref, speech_cond, *new_references,
                )
                if replacement:
                    reference_latents = tuple(latent for latent in replacement if latent is not None)
                if timing is not None:
                    timing["backbone_started"] = monotonic_ns()
                output = model.infer(ViduS3AvatarBackboneRequest(
                    prompt=prompt_emb, prompt_mask=prompt_mask, audio_ref=audio_ref, speech_cond=speech_cond,
                    resolution=resolution, seed=seed, references=reference_latents,
                    cache_references=True,
                ))
                if cfg.get("serial_stages", False):
                    torch.cuda.synchronize(device)
                    dist.barrier(group=command_group)
                if rank_zero:
                    video = output.video_latent
                    if head is not None:
                        video = torch.cat((head, video), dim=2)
                    slot = chunk_index % SLOTS
                    queue.put(slot, {"video_latent": video.cpu(), "audio_ref": audio_ref.cpu(),
                                     "waveform": wave[0]})
                    if timing is not None:
                        timing["backbone_ready"] = monotonic_ns()
                    send_msg(front, {
                        "kind": "chunk", "slot": slot, "index": chunk_index, "prompt_outcomes": outcomes,
                        "queue_revision": queue_revision,
                    })
                    inflight += 1
                    if inflight == SLOTS or cfg.get("serial_stages", False):
                        acknowledge_chunk()
                head = None
                chunk_index += 1

            elif kind == "prompt":
                if rank_zero and prompts is not None:
                    timing = message.get("timing")
                    if timing is not None:
                        timing["backbone_received"] = monotonic_ns()
                    prompts.update(message["revision"], _caption(message["prompt"]), timing)

            elif kind == "reference.prepare":
                if rank_zero:
                    prep_id, ref_id = message["preparation_id"], message["reference_id"]
                    if len(preparations) >= PREPARED_REFERENCES or prep_id in preparations:
                        send_msg(front, {"kind": "reference.prepared", "preparation_id": prep_id,
                                         "ok": False, "error": "Avatar reference preparation queue is full"})
                        continue
                    image = message["image"]
                    key = _reference_key(image)
                    cached = prepared.get(ref_id)
                    if cached is not None and cached[0] == key:
                        report_preparation(prep_id, ref_id, key, cached[1])
                    elif text_socket is None:
                        while inflight:
                            acknowledge_chunk()
                        send_msg(front, {"kind": "reference.encode", "images": {ref_id: image}, "preparing": True})
                        reply = recv_msg(front)
                        latent = reply["latents"][ref_id] if reply and reply["kind"] == "reference.encoded" else None
                        report_preparation(prep_id, ref_id, key, latent)
                    else:
                        preparations[prep_id] = (ref_id, key, text_executor.submit(
                            _encode_remote_reference, text_socket, ref_id, image,
                        ))

            elif kind == "reference.discard":
                if rank_zero:
                    ref_id = message["reference_id"]
                    prepared.pop(ref_id, None)
                    for prep_id, (pending_id, _, job) in tuple(preparations.items()):
                        if pending_id == ref_id:
                            job.cancel()
                            del preparations[prep_id]

            elif kind == "reference.batch":
                if rank_zero:
                    revision = message["revision"]
                    available = dict(active_references)
                    remaining = {}
                    for ref_id, image in message["images"].items():
                        cached = prepared.get(ref_id)
                        if cached is None or cached[0] != _reference_key(image):
                            remaining[ref_id] = image
                            continue
                        available[ref_id] = cached[1]
                    if remaining:
                        while inflight:
                            acknowledge_chunk()
                        send_msg(front, {
                            "kind": "reference.encode", "images": remaining, "revision": revision,
                        })
                        reply = recv_msg(front)
                        if reply is not None and reply.get("kind") == "reference.encode_failed":
                            continue
                        if reply is None or reply.get("kind") != "reference.encoded":
                            raise RuntimeError("front did not return the reference latents")
                        available = {**active_references, **reply["latents"]}
                    staged_references = (
                        {ref_id: available[ref_id] for ref_id in message["active_reference_ids"]},
                        {key: message[key] for key in (
                            "revision", "queue_revision", "active_reference_ids", "evicted_reference_ids",
                        )},
                    )
                    prompts.update(revision, _caption(message["prompt"]))
                    if message["images"]:
                        print(f"Avatar reference revision={revision} cached_images={len(message['images'])-len(remaining)}", flush=True)

            elif kind in {"session.reset", "session.finish"}:
                if rank_zero:
                    for _, _, job in preparations.values():
                        job.cancel()
                    preparations.clear()
                    prepared.clear()
                    if prompts is not None:
                        prompts.close()
                        prompts = None
                    while inflight:
                        acknowledge_chunk()
                    send_msg(front, message)
                    expected = "reset_ack" if kind == "session.reset" else "done"
                    reply = recv_msg(front)
                    if reply is None or reply.get("kind") != expected:
                        raise RuntimeError(f"front did not acknowledge {kind}: {reply!r}")
                model.reset()
                compile_cache.save()
                head = resolution = previous_wave = None
                active_references = {}
                staged_references = None
                reference_latents = ()

            elif kind == "shutdown":
                if rank_zero:
                    if prompts is not None:
                        prompts.close()
                    while inflight:
                        acknowledge_chunk()
                    send_msg(front, {"kind": "shutdown"})
                break

        model.release()
        dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--control-socket", required=True)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--text-socket")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    wait_for_gpu_load()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    configure_nccl_graph_registration()
    dist.init_process_group("nccl", device_id=device)
    try:
        _run(args, cfg, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
