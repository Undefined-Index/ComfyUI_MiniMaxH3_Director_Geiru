# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import asdict, dataclass
import hashlib
import importlib
from itertools import groupby
import json
import logging
from pathlib import Path
from uuid import uuid4

from ..director.h3_latent_upscale import LATENT_UPSCALE_FOLDER
from ..director.selflift.pack import selflift_enabled
from .keystone_cache import Keystone
from .protection import SegmentProtection

log = logging.getLogger("H3DirectorGeiru")
CACHE_VERSION = 1
GEIRU_INIT = Path(__file__).with_name("geiru_context_suite") / "__init__.py"


def _file_stamp(path):
    if path is None:
        return None
    try:
        path = Path(path)
        stat = path.stat()
        return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return (str(path), "missing")


def _input_graph(prompt, node_id, *, selflift=False, extra_inputs=()):
    import folder_paths

    loader_fields = {"unet_name": "diffusion_models", "ckpt_name": "checkpoints", "vae_name": "vae",
                     "clip_name": "text_encoders", "clip_name1": "text_encoders", "clip_name2": "text_encoders",
                     "clip_name3": "text_encoders", "clip_name4": "text_encoders", "lora_name": "loras"}
    nodes = {}
    root = prompt.get(str(node_id), {}).get("inputs", {})
    input_names = ("model", "video_vae", "audio_vae", "clip", *extra_inputs)
    if selflift:
        input_names += ("selflift",)
    inputs = {key: root[key] for key in input_names if key in root}
    pending = list(inputs.values())
    while pending:
        value = pending.pop()
        if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                and isinstance(value[1], int) and value[0] in prompt and value[0] not in nodes):
            continue
        node = prompt[value[0]]
        node_inputs = node.get("inputs", {})
        files = {key: _file_stamp(folder_paths.get_full_path(loader_fields[key], val))
                 for key, val in node_inputs.items() if key in loader_fields and isinstance(val, str)}
        nodes[value[0]] = (node.get("class_type"), node_inputs, files)
        pending.extend(node_inputs.values())
    return inputs, nodes


def _scope(config, plan, prompt, node_id):
    import folder_paths

    video = (plan.raw or {}).get("video") or {}
    mapping = {key: video.get(key) for key in ("frameMap", "deletedSourceRanges", "deleted_source_ranges", "frames")}
    refs = {
        ref.image_file for seg in plan.segments for ref in seg.refs
        if getattr(ref, "image_file", None)
    }
    ref_files = {name: _file_stamp(folder_paths.get_annotated_filepath(name)) for name in refs}
    selflift = selflift_enabled(plan)
    settings = asdict(config)
    if not config.adaptive_context_noise:
        # Preserve the cache fingerprint for workflows using the manual setting.
        settings.pop("adaptive_context_noise")
    key = (CACHE_VERSION, settings, _input_graph(prompt or {}, node_id, selflift=selflift), mapping, ref_files)
    if selflift:
        model_name = plan.selflift.get("h3_latent_model")
        weight = folder_paths.get_full_path(LATENT_UPSCALE_FOLDER, model_name) if model_name else None
        key += (_file_stamp(weight),)
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False).iterencode(key):
        digest.update(part.encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class ProtectionConfig:
    enabled: bool
    keystone: bool
    keystone_attention: float
    context_noise: float
    context_noise_fade: str
    keystone_source: int
    head_chunks: int
    capstone: bool
    late_lock: int
    adaptive_context_noise: bool = False

    def start(self, plan, *, prompt, node_id):
        if not (1 <= self.keystone_source <= 99999 and 1 <= self.keystone_attention <= 100000
                and 0 <= self.context_noise <= 1 and self.context_noise_fade in ("linear", "ease")
                and 0 <= self.head_chunks <= 64 and 0 <= self.late_lock <= 200):
            raise ValueError("Invalid Geiru protection settings. Check the configuration node's ranges.")
        if not plan.continuity_enabled or plan.continuity_mode != "continue":
            raise ValueError("Geiru protection requires Director segment continuity in guide+redraw (引导+重绘) mode.")
        if (float(plan.frame_rate) != 24.0 or float((plan.raw or {}).get("frameRate") or 24) != 24.0
                or any(seg.task_key != "rv2v" for seg in plan.segments)):
            raise ValueError("Geiru protection v1 supports 24 fps RV2V timelines.")
        for field in ("refine", "face_refine", "vsr", "semantic_bridge"):
            if getattr(plan, field, None):
                raise ValueError(f"Geiru protection does not support this combination. Disconnect Director {field}.")
        if not (self.keystone or self.capstone or self.context_noise > 0):
            raise ValueError("Enable Keystone, Capstone or Context Noise, or switch protection off for the original path.")
        if self.keystone_attention != 1 and not (self.keystone or self.capstone):
            raise ValueError("Set Keystone Attention to 1 when both Keystone and Capstone are off.")
        if (self.keystone or self.capstone) and self.keystone_source > len(plan.segments):
            raise ValueError("The Geiru Keystone source is outside the Director timeline.")

        if not GEIRU_INIT.is_file():
            raise RuntimeError(
                "Geiru Context Suite is missing. In the Director repository, run "
                "git submodule update --init --recursive, then restart ComfyUI."
            )
        package = f"{__package__}.geiru_context_suite"
        modules = ("clown_keyframe", "clown_context_noise", "keystone_attention", "geiru_motion_context_adapter")
        suite = tuple(importlib.import_module(f"{package}.{module}") for module in modules)
        return ProtectionRun(self, suite, _scope(self, plan, prompt, node_id))


class ProtectionRun:
    def __init__(self, config, suite, scope):
        self.config = config
        self.suite = suite
        self.scope = scope
        self.source = config.keystone_source - 1
        self.identities = {}
        self.revisions = {}
        self.keystone = None

    def enter(self, index, has_context, *, selected):
        previous = self.revisions.get(index - 1, "missing") if has_context else None
        source = self.revisions.get(self.source, "missing") if self.needs_anchor(index, has_context) else None
        self.identities[index] = [self.scope, previous, source]
        if selected and (previous == "missing" or source == "missing"):
            missing = index if previous == "missing" else self.source + 1
            raise ValueError(f"Geiru segment {index + 1}: no matching completed cache for segment {missing}. "
                             "Include the missing segment and its required predecessors in this run.")

    def needs_anchor(self, index, has_context):
        return has_context and index > self.source and (self.config.keystone or self.config.capstone)

    def cache_identity(self, index):
        return self.identities.get(index, [self.scope, "missing", "missing"])

    def cached(self, index, handoff):
        revision = (handoff or {}).get("sampling_revision")
        if isinstance(revision, str) and revision:
            self.revisions[index] = revision
            log.info("Segment %d cache=hit revision=%s", index + 1, revision)
            return True
        log.info("Segment %d cache=miss", index + 1)
        return False

    def completed(self, index, samples, handoff):
        if index == self.source and (self.config.keystone or self.config.capstone):
            self.keystone = self._capture(samples)
            log.info("Segment %d Keystone cache=generated shape=%s", index + 1, tuple(self.keystone.front.shape))
        revision = uuid4().hex
        self.revisions[index] = revision
        handoff["sampling_revision"] = revision

    def _capture(self, samples):
        return Keystone.from_latent(samples, self.suite[3]._capstone_index if self.config.capstone else None)

    def segment(self, index, prefix_steps, load_source, *, stage="first_pass",
                step_offset=0, total_steps=None, anchor_resize=None):
        anchor = None
        if self.needs_anchor(index, prefix_steps > 0):
            if self.keystone is None:
                samples = load_source(self.source)
                if samples is None:
                    raise RuntimeError(f"Geiru could not restore the AV latent of source segment {self.source + 1}.")
                self.keystone = self._capture(samples)
                log.info("Segment %d Keystone cache=disk shape=%s", self.source + 1, tuple(self.keystone.front.shape))
            anchor = self.keystone
        return SegmentProtection(
            self.config, self.suite[:3], index + 1, prefix_steps, anchor,
            stage=stage, step_offset=step_offset, total_steps=total_steps, anchor_resize=anchor_resize,
        )

    @staticmethod
    def reference_log(index, start, end, actual, submitted, image_count, entries):
        spans = []
        for (clip, _), run in groupby(enumerate(entries), key=lambda item: (item[1][0], item[1][1] - item[0])):
            _, (_, first) = next(run)
            last = first
            for _, (_, last) in run:
                pass
            spans.append(f"{clip}[{first}:{last + 1})")
        log.info("Segment %d RV2V timeline=[%d:%d) source=%s read=%d conditioned=%d pictures=%d",
                 index + 1, start, end, " ".join(spans) or "inline", actual, submitted, image_count)
