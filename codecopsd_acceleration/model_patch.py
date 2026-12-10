"""Pair each Ref2VA payload with the ordinary H3 block and projection forwards."""

from contextvars import ContextVar
from functools import partial
import inspect
import logging
from pathlib import Path
import time

from comfy import model_management, model_prefetch
from comfy.ldm.minimax import model as mm
from comfy.patcher_extension import WrappersMP

from ..director.h3_context_patches import CTX_AUDIO_END_KEY, CTX_FRAME_KEY
from .layout import REF_TAG, VISUAL_REFS, select_layout


KEY = "h3_director_codecopsd"
log = logging.getLogger("H3Director.CodecOPSD")
PREFIX = "[H3 Director][CodecOPSD]"


def _shape(tensor):
    return tuple(tensor.shape) if tensor is not None else None


def diffusion_model(model):
    diffusion = model.get_model_object("diffusion_model")
    if type(diffusion).__name__ != "MiniMaxH3Model" or not isinstance(diffusion, mm.MiniMaxH3Model):
        raise ValueError(f"{PREFIX} use a native MiniMax-H3 Ref2VA MODEL.")
    if not diffusion.blocks or tuple(diffusion.patch_size) != (1, 2, 2):
        raise ValueError(f"{PREFIX} unsupported H3 DiT block or patch layout.")
    if model.get_wrappers(WrappersMP.DIFFUSION_MODEL, "codecopsd") or model.get_wrappers(WrappersMP.DIFFUSION_MODEL, KEY):
        raise ValueError(f"{PREFIX} remove the upstream CodecOPSD LoRA node from the MODEL chain.")
    return diffusion


class StagePatch:
    def __init__(self, model, payload_id, weights, api, label, debug):
        diffusion = diffusion_model(model)
        self.payload_id = payload_id
        self.label = label
        self.debug = debug
        self.calls = self.lora_blocks = 0
        self.layouts = {}
        self.first_layout = None
        self._reported_sparse = False
        self._ctx = ContextVar(KEY, default=None)
        self._started = time.perf_counter()
        self._touched = {}
        self.model = model.clone()

        original_rows = model.get_model_object("diffusion_model._cond_video_rows")
        self.model.add_object_patch("diffusion_model._cond_video_rows", partial(self._cond_rows, original_rows))
        if weights is not None:
            lora, patcher = weights
            self.model.set_additional_models(KEY, [patcher])
            for i, (layers, meta) in enumerate(zip(lora.blocks, lora.meta, strict=True)):
                projections = []
                prefix = f"diffusion_model.blocks.{i}"
                if "qkv" in meta:
                    inner = diffusion.blocks[i].attn.heads * diffusion.blocks[i].attn.head_dim
                    qkv = prefix + ".attn.qkv_proj.forward"
                    self.model.add_object_patch(qkv, partial(self._project, model.get_model_object(qkv),
                                                              i, "qkv", layers, meta, inner))
                    projections.append("qkv")
                if "out_down" in meta:
                    out = prefix + ".attn.out_proj.forward"
                    self.model.add_object_patch(out, partial(self._project, model.get_model_object(out),
                                                              i, "out", layers, meta, 0))
                    projections.append("out")
                if "fc1_down" in meta or "fc2_down" in meta:
                    mlp = prefix + ".mlp.forward"
                    original = model.get_model_object(mlp)
                    if getattr(original, "__func__", None) is not mm.MLP.forward:
                        raise ValueError(f"{PREFIX} a custom MLP forward on H3 block {i} conflicts with the reference LoRA.")
                    self.model.add_object_patch(mlp, partial(self._mlp, original, i, api.patch._mlp, layers, meta))
                    projections.append("mlp")
                if projections:
                    self._touched[i] = frozenset(projections)
        self.model.set_attachments(KEY, self)
        self.model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, self._forward)

    def _cond_rows(self, original, payload, device):
        rows = original(payload, device)
        state = self._ctx.get()
        if state is None or payload is not state["payload"]:
            return rows
        select = state["cond_rows"]
        if select is None:
            return rows
        if rows is None or rows.shape[0] != state["full_cond_count"]:
            raise RuntimeError(f"{PREFIX} patchified reference rows do not match the full H3 layout.")
        state["gathered"] = True
        return rows.index_select(0, select)

    def _rows(self, index, name, x):
        state = self._ctx.get()
        if state is None or state["block"] != index:
            return ()
        selection = state["selection"]
        if x.ndim != 2 or x.shape[0] != selection.layout.seq_len:
            raise RuntimeError(f"{PREFIX} H3 block {index} {name} changed the packed row order or chunked the projection.")
        state["seen"].add(name)
        return selection.reference_spans

    def _project(self, original, index, name, layers, meta, inner, x, *args, **kwargs):
        projected = original(x, *args, **kwargs)
        for start, end in self._rows(index, name, x):
            source = x[start:end]
            if name == "out":
                projected[start:end].add_(layers["out_up"](layers["out_down"](source)), alpha=meta["out_down"])
            else:
                down = layers["qkv_down"](source)
                cols = down.split([rank for _, _, _, rank in meta["qkv"]], dim=-1)
                for (group, up, scale, _), col in zip(meta["qkv"], cols):
                    projected[start:end, group * inner:(group + 1) * inner].add_(layers[up](col), alpha=scale)
        return projected

    def _mlp(self, original, index, upstream_mlp, layers, meta, x):
        spans = self._rows(index, "mlp", x)
        if not spans:
            return original(x)
        return upstream_mlp(original.__self__, x, spans, layers, meta)

    def _native_sparse(self, attention, options):
        code = getattr(attention, "__code__", None)
        if (code is None or Path(code.co_filename).name != "nodes_sparse_attention.py"
                or attention.__qualname__ != "make_h3_block_patch.<locals>.attention"):
            return False
        sparse = inspect.getclosurevars(attention).nonlocals.get("patch")
        if sparse is None or sparse.vsa or not callable(options.get("optimized_attention_override")):
            return False
        if not self._reported_sparse:
            self._reported_sparse = True
            log.info("%s %s uses the incoming sparse tensor callback after full reference-row QKV.", PREFIX, self.label)
        return True

    def _block(self, index, previous, args, extra):
        state = self._ctx.get()
        original = extra["original_block"]
        state["block"] = index
        state["seen"] = set()

        def run(args):
            attention = args.get("attention")
            if attention is not None:
                if not self._native_sparse(attention, args["transformer_options"]):
                    raise RuntimeError(f"{PREFIX} H3 block {index} uses a custom/chunked attention producer "
                                       "without a compatible reference-row callback (including VSA).")
                args = {**args, "attention": None}
            return original(args)

        try:
            out = previous(args, {**extra, "original_block": run}) if previous is not None else run(args)
            missing = self._touched[index] - state["seen"]
            if missing:
                raise RuntimeError(f"{PREFIX} H3 block {index} skipped reference projections {sorted(missing)}. "
                                   "Use a block replacement that delegates to H3's native projections.")
        finally:
            state["block"] = None
        state["lora_blocks"] += 1
        return out

    def _get_layout(self, video, audio, context, payload, refs, visual, device, tile):
        _, _, t, h, w = video.shape
        text_len = context.shape[1]
        text_keep = next(tag["text_rows"] for tag in visual if tag is not None)
        full_text = text_keep.numel() if text_keep is not None else text_len
        sig = (full_text, t, h + h % 2, w + w % 2, audio.shape[-1])
        keyframes = payload.get("keyframes") or ()
        frame_count = payload.get("frame_count")
        key = (
            sig, text_len, frame_count, str(device), tile,
            tuple((kf.get("resolved_frame_index"), kf.get(CTX_FRAME_KEY),
                   _shape(kf.get("latent")), _shape(kf.get("audio_latent"))) for kf in keyframes),
            tuple((r["kind"], r.get("latent_t"), r.get("latent_h"), r.get("latent_w"), r.get("ref_audio_t"),
                   (tag["slot"], tag.get("tile")) if (tag := r.get(REF_TAG)) is not None else None,
                   r.get(CTX_AUDIO_END_KEY)) for r in refs),
        )
        cached = self.layouts.get(key)
        if cached is not None:
            return cached
        full = payload.get("layout")
        if full is None or full.signature != sig or frame_count is not None:
            kwargs = {"frame_count": frame_count} if frame_count is not None else {}
            full = mm.PackedLayout(*sig, keyframes=keyframes, refs=refs, **kwargs)
        selection = select_layout(full, text_keep, visual, text_len)
        full_cond_count = sum(end - start for start, end, kind in full.segments if kind in ("cond", "ref_img"))
        with model_prefetch.pause_malloc_graph():
            cond_rows = selection.cond_video_rows
            cond_rows = cond_rows.to(device) if cond_rows is not None else None
        cached = (selection, cond_rows, full_cond_count)
        if len(self.layouts) >= 8:
            self.layouts.pop(next(iter(self.layouts)))
        self.layouts[key] = cached
        summary = (selection.ref_kept, selection.ref_total, selection.layout.seq_len, full.seq_len)
        if self.first_layout is None:
            self.first_layout = summary
        if self.debug:
            log.info("%s %s layout=%s tile=%s references=%d/%d sequence=%d/%d", PREFIX, self.label,
                     selection.layout.signature, tile, *summary)
        return cached

    def _forward(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        refs = payload.get("refs") or ()
        visual = [ref.get(REF_TAG) for ref in refs if ref["kind"] in VISUAL_REFS]
        if not any(tag is not None for tag in visual):
            if 0 in transformer_options.get("cond_or_uncond", ()):
                raise RuntimeError(f"{PREFIX} the positive branch lost its matching CodecOPSD reference data.")
            token = self._ctx.set(None)
            try:
                return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
            finally:
                self._ctx.reset(token)
        if any(tag["owner"] != self.payload_id for tag in visual if tag is not None):
            raise RuntimeError(f"{PREFIX} conditioning belongs to a different segment.")

        video, audio = x
        options = dict(transformer_options)
        options.pop("minimax_h3_layout", None)
        from ..director.spatial_tiled_sampling import SPATIAL_TILE_KEY

        selection, rows, full_count = self._get_layout(video, audio, context, payload, refs, visual, video.device,
                                                        options.get(SPATIAL_TILE_KEY))
        new_payload = {**payload, "layout": selection.layout}
        if self._touched and selection.reference_spans:
            existing = options.get("patches_replace", {})
            dit = dict(existing.get("dit", {}))
            for index in self._touched:
                key = ("double_block", index)
                dit[key] = partial(self._block, index, dit.get(key))
            options["patches_replace"] = {**existing, "dit": dit}
        state = {"selection": selection, "payload": new_payload, "cond_rows": rows, "full_cond_count": full_count,
                 "block": None, "lora_blocks": 0, "gathered": rows is None}
        token = self._ctx.set(state)
        try:
            out = executor(x, timestep, context, options, minimax_payload=new_payload, **kwargs)
            if options.get("minimax_h3_layout") is not selection.layout or not state["gathered"]:
                raise RuntimeError(f"{PREFIX} the diffusion forward skipped the effective H3 layout or reference rows.")
            if selection.reference_spans and state["lora_blocks"] != len(self._touched):
                raise RuntimeError(f"{PREFIX} an external model wrapper bypassed the H3 reference LoRA blocks.")
            self.calls += 1
            self.lora_blocks += state["lora_blocks"]
            return out
        finally:
            self._ctx.reset(token)

    def finish(self):
        if not self.calls:
            raise RuntimeError(f"{PREFIX} {self.label} sampled without matching CodecOPSD conditions.")
        kept, total, seq, full = self.first_layout
        retention = 100.0 * kept / total if total else 0.0
        log.info("%s %s sampled references=%d/%d (%.1f%% kept) sequence=%d/%d calls=%d lora_blocks=%d elapsed=%.2fs",
                 PREFIX, self.label, kept, total, retention, seq, full, self.calls, self.lora_blocks,
                 time.perf_counter() - self._started)

    def close(self):
        if self.model is None:
            return
        try:
            for loaded in model_management.loaded_models():
                if loaded.get_attachment(KEY) is self:
                    model_management.unload_model_and_clones(loaded, unload_additional_models=False, all_devices=True)
                    break
        finally:
            self.layouts.clear()
            self.model.remove_attachments(KEY)
            self.model = None
