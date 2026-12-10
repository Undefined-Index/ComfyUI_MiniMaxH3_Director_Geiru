"""Resolve the installed Ref2VA encoder and LoRA implementation on demand."""

import hashlib
import importlib
import importlib.util
import inspect
import math
from pathlib import Path
import sys
from dataclasses import dataclass
from threading import RLock

import folder_paths

from .config import PRUNING, PRECISIONS, SIZES


ENCODER = "CodecOPSDRef2VAEncode"
_import_lock = RLock()


def _project(path):
    try:
        import tomllib

        return tomllib.loads((path / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    except (ImportError, OSError, KeyError, ValueError):
        # Python 3.10 can still resolve a registered extension and conventional checkouts.
        return {}


def _installed_package(registry):
    candidates = []
    for folder in folder_paths.get_folder_paths("custom_nodes"):
        for checkout in Path(folder).glob("*"):
            if not checkout.is_dir() or checkout.name.startswith(".") or checkout.name.endswith(".disabled"):
                continue
            for path in (checkout, checkout / "comfyui"):
                if not (path / "codecopsd_glue.py").is_file() or not (path / "__init__.py").is_file():
                    continue
                if (_project(path).get("name") == "comfyui-codecopsd"
                        or "codecopsd" in checkout.name.lower()):
                    candidates.append((checkout, path.resolve()))
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        raise RuntimeError("CodecOPSD: install the upstream comfyui/ node package in custom_nodes and restart ComfyUI.")
    if len(candidates) > 1:
        raise RuntimeError("CodecOPSD: multiple unregistered installs found. Enable one Ref2VA node package in ComfyUI.")
    checkout, path = candidates[0]
    options = registry.args
    if options.disable_all_custom_nodes and checkout.name not in (options.whitelist_custom_nodes or ()):
        raise RuntimeError(f"CodecOPSD: {checkout.name} is disabled by ComfyUI's custom-node settings.")
    if options.enable_manager and registry.comfyui_manager.should_be_disabled(str(checkout)):
        raise RuntimeError(f"CodecOPSD: {checkout.name} is disabled by ComfyUI Manager.")
    governance = getattr(registry, "governance", None)
    if governance is not None:
        refusal = governance.pack_refusal(str(checkout)) or governance.pack_refusal(str(path))
        if refusal:
            raise RuntimeError(f"CodecOPSD: {refusal}")

    # ComfyUI loads directory packages under an absolute module key. Reuse the
    # package it already imported. A nested checkout exposes its API without calling its entrypoint.
    init = path / "__init__.py"
    for name, module in tuple(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file and name.endswith("nodes") and hasattr(module, ENCODER) and Path(file).resolve().parent == path:
            return module
    name = str(path).replace(".", "_x_")
    if name in sys.modules:
        raise RuntimeError(f"CodecOPSD: ComfyUI did not finish loading {path}. Check its startup log and dependencies.")
    spec_factory = governance.pack_module_spec if governance is not None else importlib.util.spec_from_file_location
    spec = spec_factory(name, str(init))
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
        return importlib.import_module(f"{name}.nodes")
    except Exception as exc:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key, None)
        raise RuntimeError(f"CodecOPSD: could not load {path}. Check its requirements.txt and ComfyUI compatibility: {exc}") from exc


def _source_stamp(root, glue):
    files = [root / name for name in (
        "nodes.py", "patch.py", "codecopsd_glue.py", "vlm.py", "vae_encode.py", "h3_helpers.py",
    )]
    config_root = Path(glue.CODECOPSD_SRC) / "codecopsd" if glue.CODECOPSD_SRC else root / "codecopsd_lib"
    for directory in ("codec_pruning", "configs"):
        files.extend(sorted(p for p in (config_root / directory).rglob("*") if p.suffix in (".py", ".yaml", ".yml")))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Upstream:
    encode: object
    patch: object
    glue: object
    identity: tuple


def resolve_upstream():
    import nodes as registry

    with _import_lock:
        registered = registry.NODE_CLASS_MAPPINGS.get(ENCODER)
        if registered is not None:
            node_module = importlib.import_module(registered.__module__)
        else:
            node_module = _installed_package(registry)
    try:
        node = registered or getattr(node_module, ENCODER)
        patch, glue = node_module.patch, node_module.glue
        required = {"clip", "vae", "audio_vae", "prompt", "width", "height", "length",
                    "ref_images", "ref_videos", "ref_video_audios", "ref_audios", "codec_pruning",
                    "drop_rate", "vlm_drop", "picture_size", "video_size", "vlm_precision"}
        compatible = (required <= inspect.signature(node.execute).parameters.keys()
                      and tuple(node_module.PRUNING) == PRUNING and tuple(glue.SIZE_MODES) == SIZES
                      and tuple(node_module.VLM_PRECISION) == PRECISIONS and callable(glue.reader_problem)
                      and callable(patch.RefRowLoRA.load) and callable(patch._mlp) and bool(patch.TARGETS))
        if not compatible:
            raise ValueError("unexpected Ref2VA encode or row-LoRA API")
        root = Path(node_module.__file__).resolve().parent
        from importlib.metadata import PackageNotFoundError, version

        try:
            reader = version("codecopsd-codec")
        except PackageNotFoundError:
            reader = None
        identity = (_project(root).get("version"), _source_stamp(root, glue), reader)
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"CodecOPSD: incompatible Ref2VA plugin. Use the revision listed in docs/codecopsd: {exc}") from exc
    return Upstream(node.execute, patch, glue, identity)


def lora_path(name):
    path = folder_paths.get_full_path("loras", name) if isinstance(name, str) else None
    if path is None or Path(path).suffix.lower() != ".safetensors":
        raise ValueError(f"CodecOPSD: select a Ref2VA .safetensors LoRA in models/loras (received {name!r}).")
    return Path(path).resolve()


def load_reference_lora(api, path, strength, blocks):
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import load_file

    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            alpha = float((f.metadata() or {}).get("lora_alpha", 0))
            keys = set(f.keys())
            if not math.isfinite(alpha) or alpha <= 0:
                raise ValueError("missing or invalid lora_alpha metadata")
            unmatched = set(keys)
            for i, block in enumerate(blocks):
                inner = block.attn.heads * block.attn.head_dim
                hidden = block.attn.out_proj.out_features
                features = ([(hidden, inner)] * 3 + [(inner, hidden),
                            (hidden, block.mlp.fc1.out_features), (block.mlp.fc2.in_features, hidden)])
                for target, (in_dim, out_dim) in zip(api.patch.TARGETS, features, strict=True):
                    base = f"transformer_blocks.{i}.{target}"
                    down, up = f"{base}.lora_A.weight", f"{base}.lora_B.weight"
                    if down not in keys and up not in keys:
                        continue
                    if down not in keys or up not in keys:
                        raise ValueError(f"incomplete adapter pair at {base}")
                    a, b = f.get_slice(down).get_shape(), f.get_slice(up).get_shape()
                    if len(a) != 2 or len(b) != 2 or not a[0] or a[1] != in_dim or b != [out_dim, a[0]]:
                        raise ValueError(f"adapter shape {a}/{b} does not fit {base} ({in_dim} → {out_dim})")
                    unmatched.difference_update((down, up))
            if not keys or unmatched:
                raise ValueError(f"unexpected adapter tensors for this H3 Ref2VA DiT ({sorted(unmatched)[:3]})")
        if strength == 0:
            return None
        return api.patch.RefRowLoRA.load(load_file(path, device="cpu"), alpha * strength, len(blocks))
    except (OSError, RuntimeError, TypeError, ValueError, SafetensorError) as exc:
        raise ValueError(f"CodecOPSD: {path.name} is not a usable Ref2VA reference-row LoRA: {exc}") from exc
