"""Run with unittest discover -s geiru_protection/tests -p test_codecopsd.py.

These CPU tests use the actual H3 DiT, Director, CodecOPSD encoder and Geiru
patches with small synthetic weights and simulated codec, VLM and VAE data.
"""

import asyncio
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import importlib
import importlib.util
import json
from pathlib import Path
from shutil import rmtree
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import test_integration as fixture

from safetensors.torch import save_file
import torch


def local(name):
    return importlib.import_module(f"{fixture.director_package}.{name}")


config = local("codecopsd_acceleration.config")
upstream = local("codecopsd_acceleration.upstream")
codec = local("codecopsd_acceleration.adapter")
model_patch = local("codecopsd_acceleration.model_patch")
layout = local("codecopsd_acceleration.layout")
cache = local("director.segment_cache")
bridge = local("director.semantic_bridge")
conditioning = local("nodes.conditioning")


class AudioVAE(fixture.MockAudioVAE):
    def encode(self, samples):
        return samples.mean().expand(1, 32, 2, 3).clone()


class Clip(fixture.MockClip):
    def tokenize(self, prompt, minimax_ref_items=None, *, images=None):
        items = minimax_ref_items if images is None else [{"type": "image", "data": image} for image in images]
        return super().tokenize(prompt, items or ())


class Registration(unittest.TestCase):
    def test_optional_schema_and_disabled_config(self):
        nodes = fixture.registry.NODE_CLASS_MAPPINGS
        self.assertIs(nodes["ComfyMiniMaxH3Director"], nodes["MiniMaxH3Director"])
        self.assertIn("MiniMaxH3DirectorRefine", nodes)
        self.assertIn("MiniMaxH3DirectorFaceRefine", nodes)
        self.assertEqual(nodes["H3DirectorCodecOPSD"].GET_NODE_INFO_V1()["output"], [config.SOCKET])
        node = local("nodes.director")
        self.assertEqual(node.MiniMaxH3Director.INPUT_TYPES()["optional"]["codecopsd"][0], config.SOCKET)
        with patch.object(node, "prepare_director_plan", return_value=SimpleNamespace()), \
                patch.object(node, "finalize_director_outputs", return_value="original"), \
                patch.object(node, "execute_director_plan_core", return_value=(None,) * 10) as execution, \
                patch.object(codec, "resolve_upstream", side_effect=AssertionError("disabled import")):
            for cfg in (None, config.CodecOPSDConfig(enabled=False)):
                result = node.MiniMaxH3Director().execute(None, None, None, None, "T2V", "", 24, 64, 64,
                                                          "match", 22, "{}", codecopsd=cfg)
                self.assertEqual(result, "original")
                self.assertIsNone(execution.call_args.kwargs["codecopsd"])
        for invalid in ({"strength": float("nan")}, {"codec_pruning": "priority", "drop_rate": 100},
                        {"picture_size": "unknown"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config.CodecOPSDConfig(**invalid)

    def test_missing_import_failure_and_nested_checkout_resolution(self):
        import tempfile

        root = Path(tempfile.gettempdir()) / f"director-codecopsd-test-{uuid4().hex}"
        root.mkdir()
        self.addCleanup(rmtree, root)
        registered = {k: v for k, v in fixture.registry.NODE_CLASS_MAPPINGS.items() if k != upstream.ENCODER}
        with patch.object(fixture.folder_paths, "get_folder_paths", return_value=[str(root)]), \
                patch.object(fixture.registry, "NODE_CLASS_MAPPINGS", registered):
            with self.assertRaisesRegex(RuntimeError, "install the upstream"):
                upstream.resolve_upstream()
            pkg = root / "checkout with renamed folder" / "comfyui"
            pkg.mkdir(parents=True)
            (pkg / "pyproject.toml").write_text('[project]\nname="comfyui-codecopsd"\n', encoding="utf-8")
            (pkg / "codecopsd_glue.py").write_text("", encoding="utf-8")
            (pkg / "__init__.py").write_text('raise ImportError("Synthetic missing dependency")', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Synthetic missing dependency"):
                upstream.resolve_upstream()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "nodes.py").write_text("class CodecOPSDRef2VAEncode: pass\n", encoding="utf-8")
            name = str(pkg).replace(".", "_x_")
            import sys

            self.addCleanup(sys.modules.pop, name, None)
            self.addCleanup(sys.modules.pop, name + ".nodes", None)
            with self.assertRaisesRegex(RuntimeError, "incompatible Ref2VA plugin"):
                upstream.resolve_upstream()
            self.assertIs(upstream._installed_package(fixture.registry), sys.modules[name + ".nodes"])
            self.assertNotIn(upstream.ENCODER, registered)


class CodecIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if upstream.ENCODER not in fixture.registry.NODE_CLASS_MAPPINGS:
            # Match the supported portable layout with an already installed plugin.
            candidates = [p / name for p in map(Path, fixture.folder_paths.get_folder_paths("custom_nodes"))
                          for name in ("CodecOPSD", "ComfyUI-CodecOPSD") if (p / name / "patch.py").is_file()]
            if candidates:
                assert asyncio.run(fixture.registry.load_custom_node(str(candidates[0]), module_parent="integration_test"))
        cls.api = upstream.resolve_upstream()
        cls.nodes = importlib.import_module(cls.api.encode.__module__)

    def setUp(self):
        fixture.Integration.setUp(self)
        self.path = self.out / "synthetic-ref2va.safetensors"
        self.config = config.CodecOPSDConfig(picture_size=config.SIZES[-1], video_size=config.SIZES[-1], debug=True)
        # q/k/v, output and both MLP adapters on an actual Geiru lighting block.
        state = {}
        for target in self.api.patch.TARGETS:
            key = f"transformer_blocks.31.{target}"
            state[key + ".lora_A.weight"] = torch.linspace(0.04, 0.2, 16)[None]
            state[key + ".lora_B.weight"] = torch.linspace(-0.3, 0.4, 32 if target == "ff.net.0.proj" else 16)[:, None]
        save_file(state, str(self.path), {"lora_alpha": "2"})
        mocks = self.enterContext(ExitStack())
        mocks.enter_context(patch.object(codec, "lora_path", return_value=self.path))
        self.reader = mocks.enter_context(patch.object(self.api.glue, "reader_problem", return_value=None))
        mocks.enter_context(patch.object(self.nodes.vlm, "check_clip"))
        mocks.enter_context(patch.object(self.nodes.vlm, "encode", side_effect=self.encode_clip))
        mocks.enter_context(patch.object(self.nodes.vae_encode, "encode", side_effect=lambda vae, frames: vae.encode(frames)))
        self.real_submit_gazes = self.api.glue.submit_gazes
        self.gazes = mocks.enter_context(patch.object(self.api.glue, "submit_gazes", side_effect=self.submit_gazes))
        self.resizes = mocks.enter_context(patch.object(self.api.glue, "prepare_references", wraps=self.api.glue.prepare_references))
        log_stage = self.api.glue.log_stage
        mocks.enter_context(patch.object(self.api.glue, "log_stage", side_effect=lambda r: log_stage({**r, "synthetic": True})))
        mocks.enter_context(patch("torch.cuda.is_available", return_value=False))
        for target in ("socket.create_connection", "urllib.request.urlopen", "torch.hub.load_state_dict_from_url", "torch.cuda.synchronize"):
            mocks.enter_context(patch(target, side_effect=AssertionError(f"Synthetic test invoked {target}")))

    def encode_clip(self, clip, tokens, keep_fn, state, precision):
        if keep_fn is not None:
            state["text_rows"] = torch.tensor([True, False])
            return [[tokens[:, :1], {"minimax_token_tags": torch.tensor([0])}]]
        return clip.encode_from_tokens_scheduled(tokens)

    def submit_gazes(self, pool, refs, drop, vlm, overrides):
        futures = []
        for kind, frames in refs:
            t = 1 if kind == "image" else fixture.video_latent_t(len(frames))
            rows = t * (frames.shape[-3] // 32) * (frames.shape[-2] // 32)
            f = Future()
            f.set_result(SimpleNamespace(keep=torch.arange(rows * 2)[::2] % 4 == 0, vlm_keep=None))
            futures.append(f)
        return futures

    def execute(self, plan, settings=None, cfg=None, *, cache_name="synthetic", steps=2):
        run = codec.CodecRun(cfg) if cfg is not None else None
        try:
            return fixture.core.execute_director_plan_core(
                plan, node_id="7", cache_name=cache_name, model=self.model, vae=fixture.MockVideoVAE(),
                audio_vae=AudioVAE(), clip=fixture.MockClip(), seed=41, steps=steps, sampler="euler", scheduler="simple",
                clear_vram_between_segments=False, sampling_extension=settings, codecopsd=run,
            )
        finally:
            if run is not None:
                run.close()

    def test_four_way_numeric_attention_projection_and_geiru(self):
        calls, delta = [], []
        project = model_patch.StagePatch._project
        shared = self.model.model_options["transformer_options"]

        def attention(func, q, k, v, heads, **kwargs):
            options = kwargs["transformer_options"]
            packed = options.get("minimax_h3_layout")
            if torch.is_tensor(v) and v.ndim == 4 and v.shape[-1] > 2 and not bool(v[..., 2:].any()):
                if bool(v[..., 0].any()) and bool(v[..., 1].any()):
                    va, vb, _ = next(s for s in packed.segments if s[2] == "video")
                    anchors = torch.where(v[0, 0, :, 0] != 0)[0].tolist()
                    context = torch.where(v[0, 0, :, 1] != 0)[0].tolist()
                    calls.append((anchors, context, va, vb))
            return func(q, k, v, heads, **kwargs)

        def projection(stage, original, index, name, layers, meta, inner, x, *args, **kwargs):
            before = original(x, *args, **kwargs)
            result = project(stage, original, index, name, layers, meta, inner, x, *args, **kwargs)
            active = stage._ctx.get()
            if active and active["block"] == index:
                spans = active["selection"].reference_spans
                keep = torch.zeros(len(x), dtype=torch.bool)
                for a, b in spans:
                    keep[a:b] = True
                torch.testing.assert_close(result[~keep], before[~keep], rtol=0, atol=0)
                delta.append((name, bool((result[keep] != before[keep]).any())))
            return result

        shared["optimized_attention_override"] = attention
        run = []
        with patch.object(model_patch.StagePatch, "_project", projection):
            for idx, geiru, enabled in ((0, None, None), (1, fixture.config(), None),
                                         (2, None, self.config), (3, fixture.config(), self.config)):
                calls.clear()
                delta.clear()
                with self.subTest(group=idx), self.assertLogs(level="INFO") as logs:
                    out = self.execute(fixture.make_plan([22, 22]), geiru, enabled, cache_name=f"group-{idx}")
                    run.append(out[0])
                    self.assertEqual(out[4], [22, 22])
                    self.assertTrue(torch.isfinite(out[0]).all())
                    self.assertEqual(bool(calls), geiru is not None)
                    self.assertEqual({n for n, changed in delta if changed}, {"qkv", "out"} if enabled else set())
                    for a, c, va, vb in calls:
                        self.assertTrue(all(va <= i < vb for i in a + c))
                        self.assertEqual(a, list(range(va, va + 4)))
                        self.assertFalse(set(a) & set(c))
                    if geiru:
                        self.assertTrue(any("Context Noise observed" in s for s in logs.output))
                    self.assertIs(shared["optimized_attention_override"], attention)
                    self.assertFalse(self.model.object_patches)
                    attn = self.model.model.diffusion_model.blocks[31].attn
                    self.assertIs(attn.qkv_proj.forward.__self__, attn.qkv_proj)
        for a, b in ((0, 1), (0, 2), (2, 3)):
            self.assertGreater(float((run[a] - run[b]).abs().max()), 0)

    def test_selflift_dynamic_capstone_and_tiled_layouts(self):
        plan = fixture.make_plan([22, 22], width=128, height=64)
        plan.selflift, = fixture.SELFLIFT().pack(
            latent_upscale_model=fixture.TestLatentUpscaler(), enable_tiling=True, tile_count=2, tile_overlap=16,
        )
        apply = model_patch.StagePatch._get_layout
        observed = []

        def trace(stage, video, audio, context, payload, refs, visual, device, tile):
            result = apply(stage, video, audio, context, payload, refs, visual, device, tile)
            if "segment 2 " in stage.label:
                sel = result[0]
                observed.append((stage.label.split()[-1], tile, sel.layout.signature, sel.ref_kept))
                target = [s for s in sel.layout.segments if s[2] == "video"][0]
                self.assertEqual(target[1] - target[0], video.shape[2] * (video.shape[3] // 2) * (video.shape[4] // 2))
            return result

        with patch.object(model_patch.StagePatch, "_get_layout", trace), \
                patch.object(fixture.spatial_tiles, "MAX_PIXELS_NO_TILE", 32), self.assertLogs(level="INFO") as logs:
            out = self.execute(plan, fixture.config(capstone=True, late_lock=1), self.config, steps=4)
        self.assertEqual(out[4], [22, 22])
        self.assertEqual({stage for stage, *_ in observed}, {"selflift_low", "selflift_high"})
        time_lengths = {sig[1] for stage, _, sig, _ in observed if stage == "selflift_low"}
        self.assertEqual(len(time_lengths), 2)
        tiles = {tile for stage, tile, _, _ in observed if stage == "selflift_high"}
        self.assertIn(("W", 3, 8), tiles)
        self.assertTrue(all(kept > 0 for _, _, _, kept in observed))
        self.assertEqual(self.resizes.call_count, 2)  # reference encode reused across SelfLift phases
        self.assertTrue(any("Capstone observed" in s for s in logs.output))
        self.assertTrue(any("restored_slots=" in s for s in logs.output))

    def test_mixed_references_audio_semantic_bridge_and_stock_bypasses(self):
        run = codec.CodecRun(replace(self.config, codec_pruning="priority", drop_rate=95))
        self.addCleanup(run.close)
        seg = codec.CodecSegment(run, None, "Synthetic mixed references")
        audio = {"waveform": torch.ones(1, 2, 32), "sample_rate": 32000}
        source = torch.rand(22, 64, 128, 3)
        arguments = dict(clip=Clip(), vae=fixture.MockVideoVAE(), audio_vae=AudioVAE(), prompt="Synthetic",
                         width=64, height=64, length=22, task_key="r2v", ref_video_audios={"ref_video_audio_2": audio},
                         ref_images={"ref_image_0": source[0], "ref_image_1": source[:, :, ::2, :][:1]},
                         ref_videos={"ref_video_0": source, "ref_video_2": source[:, :, ::2, :]}, ref_audios={"audio_0": audio})
        positive, negative, latent, _ = conditioning.run_minimax_conditioning(**arguments, codecopsd=seg)
        refs = positive[0][1]["minimax_refs"]
        self.assertEqual([b["kind"] for b in refs], ["image", "image", "video", "video_audio", "audio"])
        self.assertEqual(len(negative), 0)
        self.assertEqual(tuple(latent["samples"].unbind()[0].shape[-2:]), (4, 4))
        self.assertEqual(self.gazes.call_args.args[2], 0.95)
        student = torch.nn.Linear(16, 16)
        student.weight.data.copy_(torch.eye(16))
        student.bias.data.fill_(1)
        plan = SimpleNamespace(semantic_bridge={"enabled": True, "adapter": "synthetic", "alpha": 0.5, "magnitude_match": False})
        with patch.object(bridge, "resolve_semantic_bridge_path", return_value="synthetic"), \
                patch.object(bridge, "load_semantic_student", return_value=student), \
                patch.object(bridge, "HIDDEN_DIM", 16):
            rewritten, _ = bridge.apply_semantic_bridge(positive, plan, task_key="r2v")
        self.assertIs(rewritten[0][1]["minimax_refs"], refs)
        self.assertEqual(rewritten[0][0].shape, positive[0][0].shape)
        self.assertFalse(torch.equal(rewritten[0][0], positive[0][0]))
        for task, images, videos, reason in (
            ("r2v", None, None, "no visual"),
            ("v2v", None, {"ref_video_0": source[:5]}, "22 usable frames"),
            ("fl2v", None, None, "stock text/keyframe task"),
            ("t2v", None, None, "stock text/keyframe task"),
        ):
            kwargs = dict(arguments, task_key=task, ref_images=images, ref_videos=videos,
                          ref_audios=None, ref_video_audios=None)
            if task == "fl2v":
                kwargs["last_frame"] = source[:1]
            seg = codec.CodecSegment(run, reason if task in ("fl2v", "t2v") else None, task)
            out, *_ = conditioning.run_minimax_conditioning(**kwargs, codecopsd=seg)
            self.assertIn(reason, seg.bypass)
            self.assertIsNone(seg.payload_id)
            self.assertFalse(any(layout.REF_TAG in ref for ref in out[0][1].get("minimax_refs", ())))
        self.assertEqual(self.gazes.call_count, 1)

    def test_layout_coordinates_and_odd_crop(self):
        from comfy.ldm.minimax.model import PackedLayout

        refs = [
            {"kind": "image", "latent_h": 4, "latent_w": 6},
            {"kind": "video_audio", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 2},
        ]
        keyframes = [{"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 4, 6),
                      "audio_latent": torch.zeros(1, 32, 2, 2)}]
        full = PackedLayout(4, 3, 4, 6, 5, keyframes=keyframes, refs=refs)
        keep = (torch.arange(24) % 4 == 0)[::2]
        tags = [{"keep": torch.zeros(6, dtype=torch.bool)}, {"keep": keep}]
        cut = layout.select_layout(full, torch.tensor([True, False, True, True]), tags, 3)
        for a, b, kind in full.segments:
            if kind in {"cond", "audio", "ref_audio", "cond_audio", "video"}:
                mapped = cut.original_to_effective[a:b]
                self.assertTrue(bool((mapped >= 0).all()))
                torch.testing.assert_close(cut.layout.position_ids[mapped], full.position_ids[a:b])
        self.assertEqual(cut.ref_kept, 6)
        self.assertEqual(cut.layout.seq_len, full.seq_len - 13)
        self.assertEqual(cut.layout.img_update.sum(), full.img_update.sum())
        self.assertEqual(cut.layout.audio_update.sum(), full.audio_update.sum())
        self.assertEqual(cut.cond_video_rows.numel(), 12)
        self.assertEqual(cut.effective_to_original[cut.original_to_effective[0]], 0)
        cropped = layout.tile_reference_tag({"keep": torch.tensor([True, False, True, False, True, False])},
                                            (1, 24, 1, 4, 6), "W", 1, 6)
        self.assertEqual(cropped["keep"].tolist(), [True, True, True, True, True, False])

    def test_pruning_off_pair_and_refine_preflight(self):
        plan = fixture.make_plan([22])
        segment = plan.segments[0]
        segment.task_key = "v2v"
        self.reader.return_value = "Synthetic reader unavailable"
        cfg = replace(self.config, codec_pruning="off", strength=0.0)
        with self.assertLogs("H3Director.CodecOPSD", level="INFO") as logs:
            out = self.execute(plan, cfg=cfg)
        self.assertEqual(out[4], [22])
        self.assertFalse(self.gazes.called)
        self.assertFalse(self.reader.called)
        self.assertTrue(any("lora_blocks=0" in line for line in logs.output))
        plan.refine = {"enabled": True}
        run = codec.CodecRun(self.config)
        with patch.object(run, "api", side_effect=AssertionError("stock Refine loaded CodecOPSD")):
            run.prepare_cache(plan, model=self.model, node_id="7", prompt=None)
            self.assertIsNotNone(run.segment(plan, segment).bypass)
            self.assertFalse(plan.codecopsd_cache)

    def test_native_sparse_callback_composes_with_external_wrapper_and_weight_patch(self):
        from comfy_extras import nodes_sparse_attention as sparse

        diffusion = self.model.model.diffusion_model
        qkv = diffusion.blocks[31].attn.qkv_proj
        original_weight = qkv.weight.detach().clone()
        self.model.add_patches({"diffusion_model.blocks.31.attn.qkv_proj.weight": ("diff", (torch.ones_like(original_weight),))}, 0.01)
        original_block = sparse.make_h3_block_patch(diffusion.blocks[31], 31, SimpleNamespace(vsa=False))
        self.model.set_model_patch_replace(original_block, "dit", "double_block", 31)
        traces = {"wrapper": 0, "attention": 0, "weight": 0}

        def wrapper(executor, x, t, context, options, **kwargs):
            traces["wrapper"] += 1
            self.assertIs(options["patches_replace"]["dit"][("double_block", 31)], original_block)
            return executor(x, t, context, options, **kwargs)

        def attention(fn, q, k, v, heads, **kwargs):
            traces["attention"] += 1
            if kwargs["transformer_options"].get("block_index") == 31:
                torch.testing.assert_close(qkv.weight, original_weight + 0.01)
                traces["weight"] += 1
            return fn(q, k, v, heads, **kwargs)

        self.model.add_wrapper_with_key(fixture.WrappersMP.DIFFUSION_MODEL, "synthetic-external", wrapper)
        self.model.model_options["transformer_options"]["optimized_attention_override"] = attention
        with patch.object(sparse, "h3_eligible", return_value=True):
            self.assertEqual(self.execute(fixture.make_plan([22]), cfg=self.config)[4], [22])
        self.assertTrue(all(count > 0 for count in traces.values()))
        torch.testing.assert_close(qkv.weight, original_weight)
        self.assertIs(self.model.model_options["transformer_options"]["optimized_attention_override"], attention)

        vsa = sparse.make_h3_block_patch(diffusion.blocks[31], 31, SimpleNamespace(vsa=True))
        self.model.set_model_patch_replace(vsa, "dit", "double_block", 31)
        self.model.remove_wrappers_with_key(fixture.WrappersMP.DIFFUSION_MODEL, "synthetic-external")
        with patch.object(sparse, "h3_eligible", return_value=True), \
                self.assertRaisesRegex(RuntimeError, "custom/chunked attention producer"):
            self.execute(fixture.make_plan([22]), cfg=self.config)

    def test_adaptive_context_and_selection_resume(self):
        settings = fixture.config(adaptive_context_noise=True)
        name = "synthetic-adaptive"
        with self.assertLogs(level="INFO") as logs:
            first = self.execute(fixture.make_plan([5, 22]), settings, self.config, cache_name=name, steps=3)
        self.assertTrue(any("adaptive strength=0.4" in s for s in logs.output))
        self.assertTrue(any("Context Noise observed" in s for s in logs.output))
        self.assertTrue(any("Keystone Attention resolved" in s for s in logs.output))
        self.assertIn("22 usable frames", first[3])
        plan = fixture.make_plan([5, 22])
        plan.run_indices = frozenset({1})
        resumed = self.execute(plan, settings, self.config, cache_name=name, steps=3)
        torch.testing.assert_close(resumed[0], first[0], atol=1 / 255, rtol=0)
        self.assertIn("loaded from cache", resumed[3])

    @unittest.skipUnless(importlib.util.find_spec("codecopsd_codec"), "CodecOPSD reader is absent from this test process")
    def test_real_codec_reader_on_synthetic_media(self):
        frames = torch.zeros(22, 128, 128, 3)
        for i in range(len(frames)):
            frames[i, 16:64, i:i + 48, :] = 0.8
        run = codec.CodecRun(replace(self.config, codec_pruning="priority", drop_rate=66, vlm_drop=False))
        self.addCleanup(run.close)
        segment = codec.CodecSegment(run, None, "Synthetic real codec masks")

        @contextmanager
        def tempdir():
            # A normal mkdir gives the ffmpeg child access under Windows sandbox ACLs.
            path = self.out / f"codec-work-{uuid4().hex}"
            path.mkdir()
            try:
                yield str(path)
            finally:
                rmtree(path)

        with patch.object(self.api.glue, "submit_gazes", side_effect=self.real_submit_gazes), \
                patch.object(self.api.glue.gazer, "tempfile", SimpleNamespace(TemporaryDirectory=tempdir)):
            cond, _ = segment.encode(clip=fixture.MockClip(), vae=fixture.MockVideoVAE(), audio_vae=AudioVAE(),
                                     prompt="Synthetic", width=128, height=128, length=22,
                                     ref_images={"ref_image_0": frames[:1]}, ref_videos={"ref_video_0": frames})
        img, vid = (r[layout.REF_TAG]["keep"] for r in cond[0][1]["minimax_refs"])
        self.assertEqual((img.dtype, vid.dtype), (torch.bool, torch.bool))
        self.assertEqual((img.numel(), vid.numel()), (16, 112))
        self.assertGreater(int(vid.sum()), 0)
        self.assertLess(int(vid.sum()), vid.numel())

    def test_cache_invalidation_and_failed_write(self):
        plan = fixture.make_plan([22, 22])
        seg = plan.segments[0]
        run = codec.CodecRun(self.config)
        query = dict(model=self.model, prompt=None, node_id="7")
        run.prepare_cache(plan, **query)
        key = cache.first_pass_cache_fingerprint(seg, plan)
        images = torch.zeros((1, 32, 32, 3))
        cache.save_segment_cache("fp", seg, plan, images)
        self.assertIsNotNone(cache.load_segment_cache("fp", seg, plan))
        for cfg in (replace(self.config, strength=0.3), replace(self.config, codec_pruning="priority", drop_rate=95)):
            codec.CodecRun(cfg).prepare_cache(plan, **query)
            self.assertNotEqual(cache.first_pass_cache_fingerprint(seg, plan), key)
            self.assertIsNone(cache.load_segment_cache("fp", seg, plan, allow_stale=True))
        seg.refs = [fixture.plans.SegmentRef(0, torch.ones(1, 64, 64, 3))]
        run.prepare_cache(plan, **query)
        self.assertNotEqual(cache.first_pass_cache_fingerprint(seg, plan), key)
        with patch.object(cache, "_store_segment_frames", side_effect=OSError("Synthetic write failure")):
            cache.save_segment_cache("fp", seg, plan, images)
        meta = self.out / "minimax_seg_cache" / "fp" / "seg_0000.meta.json"
        self.assertTrue(json.loads(meta.read_text(encoding="utf-8"))["incomplete"])
        self.assertIsNone(cache.load_segment_cache("fp", seg, plan, allow_stale=True))
        plan.codecopsd_cache.clear()
        self.assertIsNone(cache.load_segment_cache("fp", seg, plan, allow_stale=True))

        # A later call gets a fresh fingerprint if the same filename was replaced.
        run.prepare_cache(plan, **query)
        original_key = plan.codecopsd_cache[seg.index]
        with self.path.open("ab") as f:
            f.write(b"synthetic file change")
        with self.assertRaisesRegex(RuntimeError, "LoRA changed during execution"):
            run.weights(self.model)
        codec.CodecRun(self.config).prepare_cache(plan, **query)
        self.assertNotEqual(plan.codecopsd_cache[seg.index], original_key)

    def test_reader_error_attention_cancel_and_shared_model_cleanup(self):
        plan = fixture.make_plan([22])
        self.reader.return_value = "Synthetic missing codec reader"
        with self.assertRaisesRegex(RuntimeError, "missing codec reader"):
            self.execute(plan, cfg=self.config)
        self.reader.return_value = None
        weights = self.out / "synthetic-invalid.safetensors"
        save_file({"unexpected": torch.ones(1)}, str(weights), {"lora_alpha": "1"})
        with patch.object(codec, "lora_path", return_value=weights), self.assertRaisesRegex(ValueError, "not a usable Ref2VA"):
            self.execute(plan, cfg=self.config)
        with patch.object(self.nodes.vae_encode, "encode", side_effect=ValueError("Synthetic VAE error")), \
                self.assertRaisesRegex(ValueError, "Synthetic VAE error"):
            self.execute(plan, cfg=self.config)
        self.assertFalse(self.model.object_patches_backup)
        options = self.model.model_options["transformer_options"]
        for error in (RuntimeError("Synthetic attention failure"), fixture.model_management.InterruptProcessingException()):
            def fail(*args, **kwargs):
                raise error

            options["optimized_attention_override"] = fail
            with self.assertRaises(type(error)):
                self.execute(plan, cfg=self.config)
            self.assertIs(options["optimized_attention_override"], fail)
            self.assertFalse(self.model.object_patches)
            self.assertFalse(self.model.object_patches_backup)
        options.pop("optimized_attention_override")
        self.assertEqual(self.execute(plan, cfg=self.config)[4], [22])


if __name__ == "__main__":
    unittest.main()
