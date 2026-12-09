# SPDX-License-Identifier: GPL-3.0-only
from functools import lru_cache
import logging

import torch

from comfy import model_management
from comfy.nested_tensor import NestedTensor
from comfy.patcher_extension import WrappersMP

from ..director.h3_latent_continue import CONTINUE_SEAM_KEY, PREFIX_LATENT_SOURCE_KEY, PREFIX_STEPS_KEY
from ..director.selflift.cond import interpolate_video_5d
from ..director.spatial_tiled_sampling import SPATIAL_TILE_KEY, _crop_spatial_5d, _pad_even_hw
from .keystone_cache import av_streams

log = logging.getLogger("H3DirectorGeiru")
RESTORE_KEY = "clown_keystone_restore"
VERIFY_KEY = "h3_director_geiru_verify"


class SegmentProtection:
    def __init__(self, config, suite, shot, prefix_steps, anchor, *, stage="first_pass",
                 step_offset=0, total_steps=None, anchor_resize=None):
        self.config = config
        self.keyframe, self.noise, self.attention = suite
        self.shot = shot
        self.prefix_steps = prefix_steps
        self.anchor = anchor
        self.stage = stage
        self.step_offset = step_offset
        self.total_steps = total_steps
        self.anchor_resize = anchor_resize
        self.model = None
        self.shapes = None
        self.originals = {}
        self.noise_expected = {}
        self.noise_seen = False
        self.attention_expected = False
        self.attention_seen = False
        self.capstone_expected = False
        self.capstone_seen = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self.model is not None and self.model in model_management.loaded_models():
            # Geiru installs object patches on a shared DiT via ModelPatcher.
            # Release this DiT through ComfyUI while its owning patcher is alive.
            model_management.unload_model_and_clones(self.model, unload_additional_models=False)
        if self.model is not None:
            self.model.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, VERIFY_KEY)
            self.model.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, self.attention.KEY)
            self.model.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, RESTORE_KEY)
            self.model = None

    def prepare(self, model, latent, sigmas):
        video, audio = av_streams(latent)
        self.shapes = (video.shape, audio.shape)
        log.info("Segment %d stage=%s AV=%s prefix=%d Keystone source=%s",
                 self.shot, self.stage, [tuple(s) for s in self.shapes], self.prefix_steps,
                 self.config.keystone_source if self.anchor is not None else "inactive")
        if not self.prefix_steps:
            return model, latent
        if self.prefix_steps >= video.shape[2]:
            raise ValueError(f"Geiru segment {self.shot}: held prefix consumes the video latent.")
        if (model.model_options.get("denoise_mask_function") is not None
                or model.model_options.get("context_handler") is not None
                or model.get_wrappers(WrappersMP.OUTER_SAMPLE, RESTORE_KEY)
                or model.get_wrappers(WrappersMP.DIFFUSION_MODEL, self.attention.KEY)):
            raise ValueError("Geiru requires the Director masked prefix without another remask, context window or Geiru patch.")

        video_mask, audio_mask = latent["noise_mask"].unbind()
        video_mask = video_mask.to(dtype=torch.float32).expand_as(video).contiguous()
        if (torch.any(video_mask[:, :, :self.prefix_steps] != 0)
                or torch.any(video_mask[:, :, self.prefix_steps:] != 1)):
            raise ValueError("Geiru expects a fully locked Director video prefix and a free video body.")
        data = dict(latent, noise_mask=NestedTensor((video_mask, audio_mask)),
                    geiru_protection=True, geiru_held_latents=list(range(self.prefix_steps)))
        for key in (PREFIX_STEPS_KEY, CONTINUE_SEAM_KEY, PREFIX_LATENT_SOURCE_KEY):
            data.pop(key, None)
        config = self.config
        keystone_active = self.anchor is not None and config.keystone
        balance_attention = abs(config.keystone_attention - 1.0) >= 1e-6
        strength = config.context_noise
        if config.adaptive_context_noise:
            if self.prefix_steps == 1:
                strength = 0.0
            elif self.prefix_steps == 2 and keystone_active and balance_attention:
                # Slot 0 is Keystone. The only carried slot must stay below 0.5 noise.
                strength = min(strength, 0.4)
            if strength != config.context_noise:
                log.info("Segment %d stage=%s Context Noise adaptive strength=%g configured=%g prefix_slots=%d",
                         self.shot, self.stage, strength, config.context_noise, self.prefix_steps)
        m = model
        if strength > 0:
            data, ramp = self.noise._ramp(data, strength, True, config.context_noise_fade)
            if not ramp:
                raise ValueError(f"Geiru segment {self.shot}: Context Noise has no eligible held slot. "
                                 "Increase the Director overlap or set Context Noise to 0.")
            mask = data["noise_mask"].unbind()[0]
            self.noise_expected = {slot: float(torch.ceil(mask[0, 0, slot, 0, 0] * 256) / 256) for slot in ramp}
            log.info("Segment %d Context Noise prepared ramp=%s", self.shot, ramp)

        if self.anchor is not None:
            if config.keystone:
                front = self._anchor_slot(self.anchor.front, video)
                data, m = self.keyframe.H3ClownKeyframe().graft(
                    data, keyframe={"samples": front}, shot_number=self.shot,
                    model=m, source_clip=config.keystone_source, placement="keystone front",
                )
                if data.get("clown_keyframe_slots") != [0]:
                    raise RuntimeError(f"Geiru segment {self.shot}: Keystone returned without placing slot 0.")
            if config.capstone:
                stage_steps = len(sigmas) - 1
                if not 0 <= config.late_lock < (self.total_steps or stage_steps):
                    raise ValueError(f"Geiru segment {self.shot}: Late Lock must leave a step on the full schedule.")
                if config.late_lock < self.step_offset + stage_steps:
                    if video.shape[2] <= 5:
                        raise ValueError("Geiru Capstone requires a target with more than one 17-frame block.")
                    if m is not model:
                        m.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, RESTORE_KEY)
                    back = self._anchor_slot(self.anchor.back, video)
                    data["clown_keyframe_back"] = back
                    local_lock = max(0, config.late_lock - self.step_offset)
                    m, data = self.keyframe.H3ClownLateLock().patch(m, data, local_lock)
                    if self.stage == "selflift_high":
                        self._attach_tiled_capstone(m, back, local_lock)
                    self.capstone_expected = True
                    log.info("Segment %d stage=%s Capstone prepared source_slot=%d late_lock=%d stage_lock=%d",
                             self.shot, self.stage, self.anchor.back_index, config.late_lock, local_lock)
        if m is model:
            m = self.keyframe._add_restore(m, data, self.noise.WHO)
        self.originals = data.get("clown_keyframe_originals", {})
        if self.originals and not m.get_wrappers(WrappersMP.OUTER_SAMPLE, RESTORE_KEY):
            raise RuntimeError(f"Geiru segment {self.shot}: the restore wrapper was not registered.")

        if (keystone_active or self.capstone_expected) and balance_attention:
            chosen = self.attention.parse_blocks(self.attention.LIGHTING_BLOCKS)
            diffusion = m.get_model_object("diffusion_model")
            if len(getattr(diffusion, "blocks", ())) <= max(chosen):
                raise ValueError("Geiru's official lighting blocks require the full MiniMax H3 DiT.")
            video_mask = data["noise_mask"].unbind()[0]
            held = torch.ceil(video_mask[0, 0, :self.prefix_steps, 0, 0] * 256) < 128
            if config.keystone:
                held[0] = False
            if not torch.any(held):
                raise ValueError("Geiru Keystone Attention needs a held context slot below 0.5 noise. Increase overlap.")
            m, = self.attention.GeiruKeystoneAttention().patch(
                m, data, config.keystone_attention, "lighting blocks", self.attention.LIGHTING_BLOCKS,
                True, "context slice", config.head_chunks,
            )
            keys = (f"diffusion_model.blocks.{i}.attn.forward" for i in chosen)
            if (not m.get_wrappers(WrappersMP.DIFFUSION_MODEL, self.attention.KEY)
                    or any(key not in m.object_patches for key in keys)):
                raise RuntimeError(f"Geiru segment {self.shot}: Keystone Attention did not install all lighting blocks.")
            self.attention_expected = True
            log.info("Segment %d Keystone Attention registered blocks=%s", self.shot, self.attention.LIGHTING_BLOCKS)

        if m is not model:
            if self.noise_expected or self.attention_expected or self.capstone_expected:
                m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, VERIFY_KEY, self._observe)
            self.model = m
        return m, data

    def _anchor_slot(self, slot, video):
        if self.anchor_resize is not None:
            slot = interpolate_video_5d(slot, *video.shape[-2:], self.anchor_resize)
        if slot.shape[:2] != video.shape[:2] or slot.shape[-2:] != video.shape[-2:]:
            raise ValueError(f"Geiru segment {self.shot}: source and target must use the same latent canvas.")
        return slot

    def _attach_tiled_capstone(self, model, back, local_lock):
        full_tack = model.model_options["model_function_wrapper"]

        @lru_cache(maxsize=8)
        def tile_tack(axis, start, end):
            tile, _, _ = _pad_even_hw(_crop_spatial_5d(back, axis, start, end))
            return self.keyframe._tack_wrapper(tile, local_lock, full_tack._prev, "Geiru Late Lock")

        def tack(apply_model, args):
            geometry = args["c"].get("transformer_options", {}).get(SPATIAL_TILE_KEY)
            wrapper = tile_tack(*geometry) if geometry is not None else full_tack
            return wrapper(apply_model, args)

        model.set_model_unet_function_wrapper(tack)

    def _observe(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        if self.noise_expected and not self.noise_seen:
            mask = kwargs.get("denoise_mask")
            if mask is None or any(float(mask[0, 0, slot, 0, 0]) != weight
                                   for slot, weight in self.noise_expected.items()):
                raise RuntimeError(f"Geiru segment {self.shot}: Context Noise did not reach the H3 DiT mask.")
            self.noise_seen = True
            log.info("Segment %d stage=%s Context Noise observed in H3 DiT mask", self.shot, self.stage)
        if self.capstone_expected and not self.capstone_seen and x[0].shape[2] == self.shapes[0][2] + 1:
            self.capstone_seen = True
            log.info("Segment %d stage=%s Capstone observed in H3 forward", self.shot, self.stage)
        out = executor(x, timestep, context, transformer_options, *args, **kwargs)
        if self.attention_expected and not self.attention_seen:
            state = transformer_options.get(self.attention.KEY) or {}
            if any(value is not None for value in state.get("cache", {}).values()):
                self.attention_seen = True
                log.info("Segment %d stage=%s Keystone Attention resolved H3 target-video token ranges", self.shot, self.stage)
        return out

    def finish(self, sampled):
        video, audio = av_streams(sampled)
        if (video.shape, audio.shape) != self.shapes:
            raise RuntimeError(f"Geiru segment {self.shot}: sampled AV shape differs from the {self.stage} input.")
        for name, required, seen in (
            ("Context Noise", self.noise_expected, self.noise_seen),
            ("Keystone Attention", self.attention_expected, self.attention_seen),
            ("Capstone", self.capstone_expected, self.capstone_seen),
        ):
            if required and not seen:
                raise RuntimeError(f"Geiru segment {self.shot}: {name} was requested but did not run.")
        for slot, original in self.originals.items():
            if not torch.equal(video[:, :, slot:slot + 1], original.to(video)):
                raise RuntimeError(f"Geiru segment {self.shot}: the original context slot {slot} was not restored.")
        active = [name for name, used in (("Keystone", self.anchor is not None and self.config.keystone),
                                          ("Context Noise", self.noise_seen), ("Keystone Attention", self.attention_seen),
                                          ("Capstone", self.capstone_seen)) if used]
        note = ", ".join(active) or ("masked prefix" if self.prefix_steps else "no previous context")
        log.info("Segment %d stage=%s complete protection=%s restored_slots=%s",
                 self.shot, self.stage, note, sorted(self.originals))
        return {"samples": sampled["samples"]}, note
