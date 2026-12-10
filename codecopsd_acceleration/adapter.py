"""Director-owned lifetime for the optional CodecOPSD encoder and model patches."""

import hashlib
import json
import logging
import time
from uuid import uuid4

import folder_paths
import torch
from comfyui_version import __version__ as COMFYUI_VERSION

from ..director.refine_pack import refine_will_sample
from ..director.segment_continuity import is_continuity_active
from ..director.segment_loras import effective_lora_rows
from ..director.selflift.pack import selflift_enabled
from ..geiru_protection.adapter import _file_stamp, _input_graph
from ..lib.video_io import resolve_video_path
from .layout import REF_TAG, VISUAL_REFS
from .upstream import load_reference_lora, lora_path, resolve_upstream


VERSION = 1
PREFIX = "[H3 Director][CodecOPSD]"
SHORT_VIDEO = "CodecOPSD requires at least 22 usable frames for each reference video"
log = logging.getLogger("H3Director.CodecOPSD")


def _digest(data):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False).iterencode(data):
        digest.update(part.encode())
    return digest.hexdigest()


def _video_stamp(meta):
    if not (meta.get("videoFile") or meta.get("fileName")):
        return None
    try:
        return _file_stamp(resolve_video_path(meta))
    except (ValueError, OSError):
        return (meta.get("videoFile") or meta.get("fileName"), "missing")


def _tensor_stamp(tensor, memo):
    if tensor is None:
        return None
    key = id(tensor)
    if key not in memo:
        raw = tensor.detach().to("cpu").contiguous().view(torch.uint8).numpy()
        memo[key] = (tuple(tensor.shape), str(tensor.dtype), hashlib.sha256(raw).hexdigest())
    return memo[key]


def _segment_media(seg, memo):
    def image_stamp(ref):
        return (_file_stamp(folder_paths.get_annotated_filepath(ref.image_file))
                if ref.image_file else _tensor_stamp(ref.tensor, memo))

    def audio_stamp(ref):
        if ref.audio_path:
            return _file_stamp(ref.audio_path)
        audio = ref.audio or {}
        return (audio.get("sample_rate"), _tensor_stamp(audio.get("waveform"), memo))

    return {
        "images": [(r.index, image_stamp(r)) for r in seg.refs],
        "videos": [(r.index, _video_stamp(r.meta),
                    None if r.video_file else _tensor_stamp(r.tensor, memo)) for r in seg.ref_videos],
        "audio": [(r.index, audio_stamp(r)) for r in seg.ref_audios],
        "soundtrack": [(r.index, audio_stamp(r)) for r in seg.ref_video_audios],
        "reference_video": _video_stamp(seg.reference_video_meta),
        "source_clip": _tensor_stamp(seg.source_clip, memo),
        "loras": [(r["name"], r["strength"], _file_stamp(folder_paths.get_full_path("loras", r["name"])))
                  for r in effective_lora_rows(seg.loras)],
    }


def _bypass_reason(plan, seg):
    if seg.task_key not in {"v2v", "rv2v", "r2v"}:
        return "stock text/keyframe task"
    if seg.task_key == "v2v" and seg.remake_enabled:
        return "stock V2V Remake pipeline"
    if refine_will_sample(plan, seg):
        return "stock Refine conditioning and sampling"
    if seg.task_key == "r2v":
        images = any(ref.tensor is not None and ref.tensor.numel() for ref in seg.refs)
        videos = [ref.tensor for ref in seg.ref_videos if ref.tensor is not None and ref.tensor.numel()]
        if any(video.shape[0] < 22 for video in videos):
            return SHORT_VIDEO
        if not (images or videos or _video_stamp(seg.reference_video_meta)):
            return "no visual reference"
    else:
        source_frames = max(seg.frame_count, 0 if seg.source_clip is None else seg.source_clip.shape[0])
        # Geiru aligns reference clips to the next 17k+5 grid before encoding.
        minimum = 6 if getattr(plan, "sampling_extension", None) is not None else 22
        if source_frames < minimum:
            return SHORT_VIDEO
    return None


class CodecRun:
    def __init__(self, config):
        self.config = config
        self._api = None
        self._lora_path = None
        self._lora_stamp = None
        self._loras = {}

    def api(self):
        if self._api is None:
            api = resolve_upstream()
            if self.config.codec_pruning != "off":
                problem = api.glue.reader_problem()
                if problem:
                    raise RuntimeError(f"{PREFIX} {problem}")
            self._lora_path = lora_path(self.config.lora_name)
            self._lora_stamp = _file_stamp(self._lora_path)
            self._api = api
        return self._api

    def prepare_cache(self, plan, *, model, prompt, node_id):
        from ..director.segment_cache import first_pass_cache_fingerprint

        plan.codecopsd_cache = {}
        eligible = [_bypass_reason(plan, seg) is None for seg in plan.segments]
        if not any(eligible):
            return
        api = self.api()
        selflift = selflift_enabled(plan)
        graph = _input_graph(prompt or {}, node_id, selflift=selflift, extra_inputs=("r2v_groups", "i2v_groups"))
        # Programmatic callers may supply no prompt. ComfyUI's weight-patch UUID
        # gives those callers session-local invalidation for actual MODEL changes.
        model_identity = graph if graph[0] else str(model.patches_uuid)
        video = (plan.raw or {}).get("video") or {}
        source_edits = {field: video.get(field) for field in (
            "frameMap", "frames", "deletedSourceRanges", "deleted_source_ranges",
        )}
        upscale_weights = None
        if selflift and plan.selflift.get("h3_latent_model"):
            from ..director.h3_latent_upscale import LATENT_UPSCALE_FOLDER

            upscale_weights = _file_stamp(folder_paths.get_full_path(LATENT_UPSCALE_FOLDER, plan.selflift["h3_latent_model"]))
        base = _digest((VERSION, COMFYUI_VERSION, api.identity, self._lora_stamp, self.config.strength, self.config.encode_options(),
                        model_identity, source_edits, upscale_weights))
        memo = {}
        parent = None
        parent_uses_codec = False
        for seg, active in zip(plan.segments, eligible):
            media = _segment_media(seg, memo)
            previous = parent if is_continuity_active(plan, seg) else None
            affected = active or bool(previous and parent_uses_codec)
            config_stamp = base if active else None
            parent = _digest((previous, config_stamp, media, first_pass_cache_fingerprint(seg, plan)))
            if affected:
                plan.codecopsd_cache[seg.index] = parent
            parent_uses_codec = affected

    def segment(self, plan, seg):
        return CodecSegment(self, _bypass_reason(plan, seg), f"segment {seg.index + 1} {seg.task_key}")

    def weights(self, model):
        from .model_patch import diffusion_model

        blocks = diffusion_model(model).blocks
        signature = tuple((b.attn.heads, b.attn.head_dim, b.attn.out_proj.out_features,
                           b.mlp.fc1.out_features, b.mlp.fc2.in_features) for b in blocks)
        if self._lora_stamp != _file_stamp(self._lora_path):
            raise RuntimeError(f"{PREFIX} the Ref2VA LoRA changed during execution. Queue the workflow again.")
        if signature not in self._loras:
            self._loras[signature] = load_reference_lora(self.api(), self._lora_path, self.config.strength, blocks)
        return self._loras[signature]

    def close(self):
        from comfy import model_management

        loaded_ids = {p.clone_base_uuid for p in model_management.loaded_models()}
        try:
            for weights in self._loras.values():
                if weights is not None and weights[1].clone_base_uuid in loaded_ids:
                    model_management.unload_model_and_clones(weights[1], unload_additional_models=False, all_devices=True)
        finally:
            self._loras.clear()


class CodecSegment:
    def __init__(self, run, bypass, label):
        self.run = run
        self.bypass = bypass
        self.label = label
        self.payload_id = None

    def encode(self, *, ref_images, ref_videos, length, **kwargs):
        from comfy_extras.nodes_minimax_h3 import align_frame_count

        reason = self.bypass
        if not (ref_images or ref_videos):
            reason = reason or "no visual reference"
        if ref_videos and any(min(v.shape[0], align_frame_count(length)) < 22 for v in ref_videos.values()):
            reason = reason or SHORT_VIDEO
        if reason:
            self.bypass = reason
            log.info("%s %s bypassed (%s)", PREFIX, self.label, reason)
            return None

        api = self.run.api()
        options = self.run.config.encode_options()
        if ref_images:
            ref_images = {name: img.unsqueeze(0) if img.ndim == 3 else img for name, img in ref_images.items()}
        started = time.perf_counter()
        positive, latent = api.encode(
            ref_images=ref_images, ref_videos=ref_videos, length=length, **kwargs, **options,
        ).args
        owner = uuid4().hex
        tagged = []
        for hidden, meta in positive:
            refs = []
            slot = 0
            for item in meta.get("minimax_refs") or ():
                block = dict(item)
                if block.get("kind") in VISUAL_REFS:
                    info = block.pop("codecopsd", None) or {}
                    keep = info.get("keep")
                    if options["codec_pruning"] != "off" and keep is None:
                        raise RuntimeError(f"{PREFIX} upstream encode did not return a keep mask for reference {slot + 1}.")
                    block[REF_TAG] = {"owner": owner, "slot": slot, "keep": keep, "text_rows": info.get("text_rows")}
                    slot += 1
                refs.append(block)
            if not slot:
                raise RuntimeError(f"{PREFIX} upstream encode did not return Ref2VA visual latents. Check the video VAE.")
            tagged.append([hidden, {**meta, "minimax_refs": refs}])
        if not tagged:
            raise RuntimeError(f"{PREFIX} upstream encode returned empty Ref2VA conditioning.")
        self.payload_id = owner
        log.info("%s %s encoded pruning=%s VLM drop=%s elapsed=%.2fs", PREFIX, self.label,
                 options["codec_pruning"], options["vlm_drop"], time.perf_counter() - started)
        return tagged, latent

    def stage(self, model, name):
        from .model_patch import StagePatch

        return StagePatch(model, self.payload_id, self.run.weights(model), self.run.api(),
                          f"{self.label} {name}", self.run.config.debug)
