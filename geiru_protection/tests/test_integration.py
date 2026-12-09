# SPDX-License-Identifier: GPL-3.0-only
"""CPU integration tests. No model files or weights are loaded."""
import asyncio
import base64
from dataclasses import replace
import gc
import importlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4
import weakref

DIRECTOR_ROOT = Path(__file__).resolve().parents[2]
COMFY = Path(os.environ.get("GEIRU_COMFY_ROOT", DIRECTOR_ROOT.parents[1])).resolve()
sys.path.insert(0, str(COMFY))

import comfy.options

_original_argv = sys.argv
sys.argv = [sys.argv[0], "--cpu", "--disable-auto-launch"]
comfy.options.enable_args_parsing()
from comfy import model_management, model_patcher, supported_models
from comfy import utils as comfy_utils
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_minimax_h3 import video_latent_t
import folder_paths
import nodes as registry
sys.argv = _original_argv

import psutil
from PIL import Image
import torch

torch.set_num_threads(1)
comfy_utils.PROGRESS_BAR_ENABLED = False


async def load_nodes():
    if not await registry.load_custom_node(str(DIRECTOR_ROOT), module_parent="integration_test"):
        raise AssertionError(f"Could not register {DIRECTOR_ROOT}")
    return registry.NODE_CLASS_MAPPINGS["MiniMaxH3Director"], registry.NODE_CLASS_MAPPINGS["H3DirectorGeiruProtection"]


DIRECTOR, GEIRU_NODE = asyncio.run(load_nodes())
director_package = DIRECTOR.__module__.split(".nodes.")[0]
core = importlib.import_module(f"{director_package}.director.executor_core")
plans = importlib.import_module(f"{director_package}.director.plan")
video_io = importlib.import_module(f"{director_package}.lib.video_io")
audio_export = importlib.import_module(f"{director_package}.director.audio_export")
continue_code = importlib.import_module(f"{director_package}.director.h3_latent_continue")
selflift = importlib.import_module(f"{director_package}.director.selflift.sample")
spatial_tiles = importlib.import_module(f"{director_package}.director.spatial_tiled_sampling")
SELFLIFT = registry.NODE_CLASS_MAPPINGS["MiniMaxH3DirectorSelfLift"]
adapter = importlib.import_module(GEIRU_NODE.__module__.rsplit(".", 1)[0] + ".adapter")


class MockVideoVAE:
    def encode(self, pixels):
        height, width = pixels.shape[1:3]
        time = 1 if len(pixels) == 1 else video_latent_t(len(pixels))
        value = pixels[0, 0, 0, 0]
        return value.expand(1, 24, time, height // 16, width // 16).clone()

    def decode(self, video):
        _, _, time, h, w = video.shape
        lengths = torch.tensor([continue_code.pixel_frames_for_latent_t(i + 1) -
                                continue_code.pixel_frames_for_latent_t(i) for i in range(time)])
        values = video[0, 0, :, 0, 0].sigmoid().repeat_interleave(lengths)
        return values[:, None, None, None].expand(-1, h * 16, w * 16, 3).clone()


class TestLatentUpscaler(torch.nn.Module):
    def forward(self, video, *, scale, target_size):
        return torch.nn.functional.interpolate(video, size=target_size, mode="trilinear", align_corners=False)


class MockAudioVAE:
    audio_sample_rate = 32000

    def decode(self, audio):
        return audio[:, 0].repeat_interleave(800, dim=-1).movedim(1, -1)


class MockClip:
    def __init__(self):
        self.refs = []

    def tokenize(self, prompt, minimax_ref_items):
        self.refs.append([(ref["type"], round(float(ref["data"][0, 0, 0, 0]) * 255))
                          for ref in minimax_ref_items if ref["type"] != "audio"])
        return torch.ones((1, 2, 16))

    def encode_from_tokens_scheduled(self, tokens):
        return [[tokens, {}]]


def mock_model():
    # Native H3 modules with tiny dimensions and test data in place of a checkpoint.
    config = supported_models.MiniMaxH3({
        "image_model": "minimax_h3", "hidden_size": 16, "num_layers": 48, "token_refiner_num_layers": 0,
        "num_attention_heads": 2, "attention_head_dim": 8, "ffn_hidden_size": 16, "text_dim": 16,
        "time_embed_hidden_size": 16, "time_embed_dim": 16, "timestep_input_dim": 16, "rope_inv_freq_len": 1,
        "dtype": torch.float32,
    })
    base = config.get_model({}, device=torch.device("cpu"))
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in base.parameters():
            param.uniform_(-0.08, 0.08, generator=generator)
        base.diffusion_model.rope.inv_freq.fill_(0.125)
    return model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))


def png(sample, width, height):
    data = io.BytesIO()
    Image.new("RGB", (width, height), (sample, sample, sample)).save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode()


def make_plan(lengths, width=64, height=64):
    values = [2 + index % 229 for index in range(sum(lengths))]
    groups = []
    start = 0
    refs = [plans.SegmentRef(index=i, image_file="", tensor=torch.full((1, height, width, 3), color / 255))
            for i, color in enumerate((234, 246))]
    for index, length in enumerate(lengths):
        groups.append(plans.SegmentPlan(index=index, start_frame=start, end_frame=start + length,
                                        prompt="Follow <Video 1> using <Picture 1> and <Picture 2>",
                                        task_type="rv2v", task_key="rv2v", use_global=True, refs=refs))
        start += length
    return plans.DirectorPlan(
        frame_rate=24, total_frames=start, width=width, height=height, ref_max_size=max(width, height),
        output_mode="fixed", source_width=width, source_height=height,
        global_task_type="rv2v", global_task_key="rv2v", global_prompt=groups[0].prompt, global_refs=refs,
        segments=groups, source_video=torch.empty(0), edit_mode="global", source_total_frames=start,
        raw={"timelineMode": "video", "frameRate": 24, "totalFrames": start,
             "video": {"frames": [png(value, width, height) for value in values]}},
        continuity_enabled=True, continuity_overlap_frames=22, continuity_mode="continue", continuity_keep_tail=False,
    )


def config(**kw):
    return replace(GEIRU_NODE.execute(True, True, 10., .8, "linear", 1, 0, False, 4).args[0], **kw)


class Integration(unittest.TestCase):
    def setUp(self):
        import tempfile
        from shutil import rmtree

        # A regular mkdir inherits the Windows sandbox ACL. mkdtemp on Python 3.13 uses a private DACL.
        directory = Path(os.environ.get("GEIRU_TEST_TMP", tempfile.gettempdir())).resolve() / f"geiru-test-{uuid4().hex}"
        directory.mkdir(parents=True)
        self.addCleanup(rmtree, directory)
        self.out = directory
        self.addCleanup(folder_paths.set_output_directory, folder_paths.get_output_directory())
        folder_paths.set_output_directory(str(directory))
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, True)
        self.addCleanup(model_management.unload_all_models)
        self.model = mock_model()
        self.clip = MockClip()

    def run_plan(self, plan, settings, *, node_id="101", cache_name="mock", steps=2, seed=41):
        return core.execute_director_plan_core(
            plan, node_id=node_id, cache_name=cache_name, model=self.model, vae=MockVideoVAE(),
            audio_vae=MockAudioVAE(), clip=self.clip, seed=seed, steps=steps,
            sampler="euler", scheduler="simple", clear_vram_between_segments=False,
            sampling_extension=settings,
        )

    def test_registration_and_disabled_or_absent(self):
        self.assertEqual(DIRECTOR.INPUT_TYPES()["optional"]["geiru_protection"][0], "MMX_DIR_GEIRU_PROTECTION")
        self.assertEqual(GEIRU_NODE.GET_SCHEMA().node_id, "H3DirectorGeiruProtection")
        self.assertEqual(registry.NODE_DISPLAY_NAME_MAPPINGS["H3DirectorGeiruProtection"], "H3 Director Geiru Protection")
        self.assertNotIn("H3ClownKeyframe", registry.NODE_CLASS_MAPPINGS)
        self.assertEqual(config().keystone_attention, 10.)
        toggle_type, toggle_options = GEIRU_NODE.INPUT_TYPES()["optional"]["adaptive_context_noise"]
        self.assertEqual(toggle_type, "BOOLEAN")
        self.assertIs(toggle_options["default"], False)
        with patch.object(adapter, "GEIRU_INIT", self.out / "missing-submodule"):
            self.assertNotIn("H3ClownKeyframe", registry.NODE_CLASS_MAPPINGS)
            old = self.run_plan(make_plan([22, 22]), None, node_id="old")
            off = self.run_plan(make_plan([22, 22]), config(enabled=False), node_id="off")
            self.assertTrue(torch.equal(old[0], off[0]))
            self.assertEqual(old[4], off[4])
            with self.assertRaisesRegex(RuntimeError, "git submodule update"):
                self.run_plan(make_plan([22, 22]), config())

    def test_rv2v_short_tail_refs_audio_and_actual_attention(self):
        plan = make_plan([23, 22, 3], width=96, height=64)
        with self.assertLogs(level="INFO") as logs:
            out = self.run_plan(plan, config())
        self.assertEqual(out[4], [23, 22, 3])
        self.assertEqual(len(out[0]), 48)
        expected = [[("image", 234), ("image", 246), ("video", color)] for color in (2, 25, 47)]
        self.assertEqual(self.clip.refs, expected)
        audio = audio_export._merge_generated_segment_audios(plan, out[2], total_frames=48, fps=24, frame_counts=out[4])
        self.assertEqual(audio["waveform"].shape[-1], round(48 / 24 * audio["sample_rate"]))
        self.assertTrue(any("Context Noise observed" in line for line in logs.output))
        self.assertTrue(any("Keystone Attention resolved" in line for line in logs.output))
        self.assertTrue(any("keystone gets" in line and "carried frames" in line for line in logs.output))
        self.assertTrue(any("timeline=[45:48)" in line and "conditioned=5" in line for line in logs.output))
        self.assertFalse(self.model.object_patches)
        self.assertFalse(self.model.get_wrappers(WrappersMP.OUTER_SAMPLE, "clown_keystone_restore"))
        attn = self.model.model.diffusion_model.blocks[31].attn
        self.assertIs(attn.forward.__func__, type(attn).forward)

    def test_capstone_late_lock(self):
        sizes = []
        observe = adapter.SegmentProtection._observe

        def count(guard, executor, x, *args, **kwargs):
            sizes.append(x[0].shape[2] - guard.shapes[0][2])
            return observe(guard, executor, x, *args, **kwargs)

        with patch.object(adapter.SegmentProtection, "_observe", count), self.assertLogs("H3DirectorGeiru", level="INFO") as logs:
            out = self.run_plan(make_plan([22, 22]), config(capstone=True, late_lock=1), steps=3)
        self.assertEqual(out[4], [22, 22])
        self.assertEqual(sizes, [0, 1, 1])
        self.assertTrue(any("source_slot=5 late_lock=1" in line for line in logs.output))
        self.assertTrue(any("Capstone observed" in line for line in logs.output))

    def test_adaptive_context_noise_uses_actual_prefix(self):
        settings, = GEIRU_NODE.execute(
            True, True, 10., .8, "linear", 1, 0, False, 4, adaptive_context_noise=True,
        ).args
        for progressive in (False, True):
            with self.subTest(selflift=progressive):
                # The requested overlap is 22 frames. The first clip can only supply 5.
                plan = make_plan([5, 22, 22])
                stages = ("first_pass",)
                if progressive:
                    plan.selflift, = SELFLIFT().pack(latent_upscale_model=TestLatentUpscaler())
                    stages = ("selflift_low", "selflift_high")
                with self.assertLogs("H3DirectorGeiru", level="INFO") as logs:
                    out = self.run_plan(plan, settings, cache_name=f"adaptive-{progressive}", steps=3)
                self.assertEqual(out[4], [5, 22, 22])
                for stage in stages:
                    marker = f"Segment 2 stage={stage}"
                    self.assertTrue(any(
                        marker in line and "Context Noise adaptive strength=0.4 configured=0.8 prefix_slots=2" in line
                        for line in logs.output
                    ))
                    self.assertTrue(any(
                        marker in line and "protection=Keystone, Context Noise, Keystone Attention restored_slots=[0, 1]" in line
                        for line in logs.output
                    ))
                normal_ramps = [line for line in logs.output if "Segment 3 Context Noise prepared ramp={1: 0.8" in line]
                self.assertEqual(len(normal_ramps), len(stages))

    def test_selflift_keystone_on_both_canvases_and_clean_prefix_at_lift(self):
        # At 128 to 96 pixels, bilinear interpolation can round a binary mask below 1.
        plan = make_plan([23, 22, 3], width=128, height=128)
        plan.selflift, = SELFLIFT().pack(lowres_scale=0.7, latent_upscale_model=TestLatentUpscaler())
        prepare = adapter.SegmentProtection.prepare
        lift = selflift.lift_video_tensor
        clean_low_prefixes = []
        anchor_sizes = {}

        def inspect_prepare(guard, model, latent, sigmas):
            patched, data = prepare(guard, model, latent, sigmas)
            if guard.shot == 2:
                source, audio = latent["samples"].unbind()
                grafted, protected_audio = data["samples"].unbind()
                self.assertTrue(torch.equal(protected_audio, audio))
                audio_mask = latent["noise_mask"].unbind()[1].expand_as(audio)
                self.assertTrue(torch.equal(data["noise_mask"].unbind()[1].expand_as(audio), audio_mask))
                expected = selflift.interpolate_video_5d(guard.anchor.front, *source.shape[-2:], "bilinear")
                self.assertTrue(torch.equal(grafted[:, :, :1], expected))
                anchor_sizes[guard.stage] = tuple(grafted.shape[-2:])
                if guard.stage == "selflift_low":
                    clean_low_prefixes.append(source[:, :, :guard.prefix_steps].clone())
            return patched, data

        def inspect_lift(video, **kwargs):
            if clean_low_prefixes:
                expected = clean_low_prefixes.pop()
                self.assertTrue(torch.equal(video[:, :, :expected.shape[2]], expected))
            return lift(video, **kwargs)

        with patch.object(adapter.SegmentProtection, "prepare", inspect_prepare), \
                patch.object(selflift, "lift_video_tensor", side_effect=inspect_lift), \
                self.assertLogs(level="INFO") as logs:
            out = self.run_plan(plan, config(), steps=4)
        self.assertEqual(out[4], [23, 22, 3])
        self.assertEqual(len(out[0]), 48)
        self.assertEqual(anchor_sizes, {"selflift_low": (6, 6), "selflift_high": (8, 8)})
        self.assertFalse(clean_low_prefixes)
        self.assertEqual(self.clip.refs, [
            [("image", 234), ("image", 246), ("video", color)] for color in (2, 25, 47)
        ])
        self.assertTrue(any("using the resized, re-encoded export tail" in line for line in logs.output))
        for stage in ("selflift_low", "selflift_high"):
            for message in ("Context Noise observed", "Keystone Attention resolved", "restored_slots=[0, 1, 2, 3, 4, 5]"):
                self.assertTrue(any(f"Segment 2 stage={stage}" in line and message in line for line in logs.output))
        self.assertFalse(any("3D lift failed" in line for line in logs.output))

    def test_selflift_capstone_uses_full_schedule_with_highres_tiles(self):
        plan = make_plan([22, 22], width=128, height=64)
        plan.selflift, = SELFLIFT().pack(
            latent_upscale_model=TestLatentUpscaler(), enable_tiling=True, tile_count=2, tile_overlap=16,
        )
        seen = []
        observe = adapter.SegmentProtection._observe

        def count(guard, executor, x, timestep, context, options, *args, **kwargs):
            seen.append((guard.stage, x[0].shape[2] - guard.shapes[0][2], options.get(spatial_tiles.SPATIAL_TILE_KEY)))
            return observe(guard, executor, x, timestep, context, options, *args, **kwargs)

        with patch.object(adapter.SegmentProtection, "_observe", count), \
                patch.object(spatial_tiles, "MAX_PIXELS_NO_TILE", 32):
            for lock, keystone, low in ((1, True, [0, 1]), (2, False, [0, 0]), (3, True, [0, 0])):
                with self.subTest(late_lock=lock, keystone=keystone):
                    seen.clear()
                    out = self.run_plan(plan, config(keystone=keystone, capstone=True, late_lock=lock), steps=4)
                    self.assertEqual(out[4], [22, 22])
                    self.assertEqual(seen[:2], [("selflift_low", active, None) for active in low])
                    expected = [("selflift_high", int(step >= lock), tile)
                                for step in (2, 3) for tile in (("W", 0, 6), ("W", 3, 8))]
                    self.assertEqual(seen[2:], expected)

    def test_selflift_resume_reads_protected_native_low_carry(self):
        plan = make_plan([22, 22])
        plan.selflift, = SELFLIFT().pack(latent_upscale_model=TestLatentUpscaler())
        prepare = adapter.SegmentProtection.prepare
        prefixes = []

        def inspect_prepare(guard, model, latent, sigmas):
            if guard.shot == 2 and guard.stage == "selflift_low":
                prefixes.append(latent["samples"].unbind()[0][:, :, :guard.prefix_steps].clone())
            if guard.shot == 2 and guard.stage == "selflift_high" and len(prefixes) == 1:
                raise model_management.InterruptProcessingException()
            return prepare(guard, model, latent, sigmas)

        with patch.object(adapter.SegmentProtection, "prepare", inspect_prepare):
            with self.assertRaises(model_management.InterruptProcessingException):
                self.run_plan(plan, config(), steps=3)
            root = self.out / "minimax_seg_cache" / "mock_101"
            self.assertFalse((root / "seg_0001.meta.json").exists())
            av = torch.load(root / "seg_0000.av.pt", weights_only=False)
            self.assertTrue(torch.equal(prefixes[0], av[core.SELFLIFT_LOW_VIDEO_KEY]))
            plan.run_indices = frozenset({1})
            with self.assertLogs(level="INFO") as logs:
                out = self.run_plan(plan, config(), steps=3)
        self.assertTrue(torch.equal(prefixes[0], prefixes[1]))
        self.assertEqual(out[4], [22, 22])
        self.assertTrue(any("loaded protected segment 1 from cache" in line for line in logs.output))
        self.assertFalse(self.model.object_patches)
        attn = self.model.model.diffusion_model.blocks[31].attn
        self.assertIs(attn.forward.__func__, type(attn).forward)

    def test_selflift_same_canvas_and_disabled_protection(self):
        plan = make_plan([22, 22])
        plan.selflift, = SELFLIFT().pack(lowres_scale=1.0)
        with self.assertLogs(level="INFO") as logs:
            out = self.run_plan(plan, config())
        self.assertEqual(out[4], [22, 22])
        self.assertTrue(any("stage=first_pass Context Noise observed" in line for line in logs.output))
        self.assertFalse(any("stage=selflift_" in line for line in logs.output))
        plan.selflift, = SELFLIFT().pack(latent_upscale_model=TestLatentUpscaler())
        native = self.run_plan(plan, None, node_id="native", steps=3)
        disabled = self.run_plan(plan, config(enabled=False), node_id="disabled", steps=3)
        self.assertEqual(native[4], disabled[4])
        self.assertTrue(torch.equal(native[0], disabled[0]))

    def test_cache_resume_regenerate_isolation_and_fail_closed(self):
        settings = config()
        plan = make_plan([22, 22, 3])
        with patch.object(adapter.SegmentProtection, "_observe", side_effect=model_management.InterruptProcessingException):
            with self.assertRaises(model_management.InterruptProcessingException):
                self.run_plan(plan, settings)
        attn = self.model.model.diffusion_model.blocks[31].attn
        self.assertIs(attn.forward.__func__, type(attn).forward)
        plan.run_indices = frozenset({1, 2})
        out = self.run_plan(plan, settings)
        self.assertEqual(out[4], [22, 22, 3])
        root = self.out / "minimax_seg_cache" / "mock_101"
        meta0 = root / "seg_0000.handoff.json"
        initial = json.loads(meta0.read_text())["sampling_revision"]
        plan.run_indices = frozenset({0})
        self.run_plan(plan, settings)
        self.assertNotEqual(json.loads(meta0.read_text())["sampling_revision"], initial)
        plan.run_indices = frozenset({2})
        with self.assertRaisesRegex(ValueError, "no matching completed cache for segment 2"):
            self.run_plan(plan, settings)
        plan.run_indices = frozenset({1, 2})
        for patch_values in ({"node_id": "102"}, {"cache_name": "other"}, {"seed": 90}):
            with self.assertRaisesRegex(ValueError, "no matching completed cache"):
                self.run_plan(plan, settings, **patch_values)
        with self.assertRaisesRegex(ValueError, "no matching completed cache"):
            self.run_plan(plan, replace(settings, context_noise=.5))
        self.run_plan(plan, settings)
        self.assertTrue(torch.equal(plan.sampling_extension.keystone.front,
                                    torch.load(root / "seg_0000.av.pt", weights_only=False)["samples"].unbind()[0][:, :, :1]))

    def test_forbidden_overlap_of_mask_and_refine(self):
        bad = make_plan([22, 22])
        bad.refine = {"enabled": True}
        with self.assertRaisesRegex(ValueError, "Disconnect Director refine"):
            self.run_plan(bad, config())
        bad.refine = None
        shifted = self.model.clone()
        shifted.set_model_denoise_mask_function(lambda *_a, **_kw: None)
        self.model = shifted
        with self.assertRaisesRegex(ValueError, "without another remask"):
            self.run_plan(bad, config())
        self.assertFalse(self.model.object_patches)

    def test_actual_source_map_and_frame_range(self):
        raw = {"video": {"frameMap": [{"clip": c, "frame": f} for c, f in ((0, 1), (0, 3), (1, 0), (1, 1), (1, 4))]},
               "videoClips": [{"videoFile": "a.mp4"}, {"videoFile": "b.mp4"}], "frameRate": 24}

        def decode(path, fps, indices, **_):
            self.assertEqual(fps, 24)
            offset = 0 if path.endswith("a.mp4") else 10
            return torch.tensor([i + offset for i in indices])[:, None, None, None]

        with patch.object(video_io, "resolve_video_path", lambda clip: clip["videoFile"]), \
                patch.object(video_io, "load_video_resampled", side_effect=decode):
            self.assertEqual(video_io.load_timeline_segment(raw, 1, 5).flatten().tolist(), [3, 10, 11, 14])
        self.assertEqual([(a, b) for a, b, _ in plans._segment_ranges_from_timeline({"splitPoints": [22, 44]}, 47)],
                         [(0, 22), (22, 44), (44, 47)])

    def test_fifty_segment_rolling_working_set(self):
        plan = make_plan([22] * 50)
        plan.export_mode = "segments"
        process = psutil.Process()
        checkpoints = []
        patched_models = []
        prepare = adapter.SegmentProtection.prepare

        def observe(guard, *args):
            m, data = prepare(guard, *args)
            if m is not args[0]:
                patched_models.append(weakref.ref(m))
            if guard.shot in (10, 30, 50):
                gc.collect()
                checkpoints.append((guard.shot, process.memory_info().rss))
            return m, data

        with patch.object(adapter.SegmentProtection, "prepare", observe), \
                patch.object(core, "new_segment_mp4_run_dir", return_value=None):
            out = self.run_plan(plan, config(), steps=1)
        self.assertEqual(out[4], [22] * 50)
        gc.collect()
        self.assertEqual(len(patched_models), 49)
        self.assertFalse(any(ref() is not None for ref in patched_models))
        retained = plan.sampling_extension.keystone.front
        self.assertEqual(retained.untyped_storage().nbytes(), retained.numel() * retained.element_size())
        payloads = [*out[1], *(item["waveform"] for item in out[2] if "waveform" in item)]
        buffers = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in payloads}
        print("Director returned frame/audio storage (MiB):", round(sum(buffers.values()) / 2**20, 1))
        print("CPU soak RSS (MiB) at sample start:", [(i, round(r / 2**20, 1)) for i, r in checkpoints])
        self.assertLess(checkpoints[-1][1] - checkpoints[0][1], 64 * 2**20)


if __name__ == "__main__":
    unittest.main()
