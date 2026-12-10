from dataclasses import dataclass
from pathlib import Path

import folder_paths
from comfy_api.latest import io


SOCKET = "H3_DIRECTOR_CODECOPSD"
DEFAULT_LORA = "codecopsd_minimax_h3_ref2va.safetensors"
PRUNING = ("default", "priority", "threshold", "off")
SIZES = ("Adjusted (CodecOPSD)", "Official setting", "Exact input size")
PRECISIONS = ("bf16", "fp32")


@dataclass(frozen=True)
class CodecOPSDConfig:
    enabled: bool = True
    lora_name: str = DEFAULT_LORA
    strength: float = 1.0
    codec_pruning: str = PRUNING[0]
    drop_rate: int = 66
    vlm_drop: bool = True
    picture_size: str = SIZES[0]
    video_size: str = SIZES[0]
    vlm_precision: str = PRECISIONS[0]
    debug: bool = False

    def __post_init__(self):
        if not self.enabled:
            return
        if self.codec_pruning not in PRUNING or self.vlm_precision not in PRECISIONS:
            raise ValueError("CodecOPSD: select a supported pruning mode and VLM precision.")
        if self.picture_size not in SIZES or self.video_size not in SIZES:
            raise ValueError("CodecOPSD: select a supported reference picture and video size.")
        if not 0.0 <= self.strength <= 2.0:
            raise ValueError("CodecOPSD: Reference LoRA strength must be between 0 and 2.")
        if self.codec_pruning == "priority" and not 5 <= self.drop_rate <= 95:
            raise ValueError("CodecOPSD: priority video drop rate must be between 5% and 95%.")

    def encode_options(self):
        return {
            "codec_pruning": self.codec_pruning,
            "drop_rate": self.drop_rate if self.codec_pruning == "priority" else 66,
            "vlm_drop": self.vlm_drop and self.codec_pruning != "off",
            "picture_size": self.picture_size,
            "video_size": self.video_size,
            "vlm_precision": self.vlm_precision,
        }


class H3DirectorCodecOPSD(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        weights = [n for n in folder_paths.get_filename_list("loras") if n.lower().endswith(".safetensors")]
        return io.Schema(
            node_id="H3DirectorCodecOPSD",
            display_name="H3 Director CodecOPSD",
            category="MiniMaxH3",
            description="Reference token pruning and reference-row LoRA for the Director's H3 Ref2VA sampling.",
            inputs=[
                io.Boolean.Input("enabled", default=True),
                io.Combo.Input("lora_name", options=list(dict.fromkeys([DEFAULT_LORA, *weights])),
                               default=DEFAULT_LORA, tooltip="CodecOPSD H3 Ref2VA LoRA from models/loras."),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Strength on kept reference rows. Zero omits the LoRA deltas."),
                io.Combo.Input("codec_pruning", options=list(PRUNING), default=PRUNING[0]),
                io.Int.Input("drop_rate", default=66, min=5, max=95, step=1,
                             tooltip="Percent of video reference rows to drop in priority mode."),
                io.Boolean.Input("vlm_drop", default=True, tooltip="Prune VLM vision tokens when codec pruning is on."),
                io.Combo.Input("picture_size", options=list(SIZES), default=SIZES[0]),
                io.Combo.Input("video_size", options=list(SIZES), default=SIZES[0]),
                io.Combo.Input("vlm_precision", options=list(PRECISIONS), default=PRECISIONS[0]),
                io.Boolean.Input("debug", default=False, tooltip="Log each distinct effective layout and stage call counts."),
            ],
            outputs=[io.Custom(SOCKET).Output(display_name="codecopsd")],
        )

    @classmethod
    def fingerprint_inputs(cls, enabled=True, lora_name=DEFAULT_LORA, **kwargs):
        if not enabled:
            return None
        path = folder_paths.get_full_path("loras", lora_name)
        if path is None:
            return "missing"
        try:
            stat = Path(path).stat()
            return (path, stat.st_size, stat.st_mtime_ns)
        except OSError:
            return "missing"

    @classmethod
    def execute(cls, **kwargs):
        return io.NodeOutput(CodecOPSDConfig(**kwargs))
