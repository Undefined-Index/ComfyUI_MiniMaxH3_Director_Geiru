# SPDX-License-Identifier: GPL-3.0-only
from comfy_api.latest import io

from .adapter import ProtectionConfig

Protection = io.Custom("MMX_DIR_GEIRU_PROTECTION")


class H3DirectorGeiruProtection(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3DirectorGeiruProtection",
            display_name="H3 Director Geiru Protection",
            category="video/MiniMax H3 Director",
            description="Geiru Toneido protection for Director RV2V, including SelfLift. Off selects Director's original sampling.",
            inputs=[
                io.Boolean.Input("enabled", default=True, tooltip="Off selects the original Director path for A/B."),
                io.Boolean.Input("keystone", default=True, tooltip="Show the source clip's first video latent during sampling."),
                io.Float.Input("keystone_attention", default=10.0, min=1.0, max=100000.0, step=0.01,
                               tooltip="Geiru lighting blocks and context slice. 1 turns off the balance."),
                io.Float.Input("context_noise", default=0.8, min=0.0, max=1.0, step=0.05),
                io.Combo.Input("context_noise_fade", options=["linear", "ease"], default="linear"),
                io.Int.Input("keystone_source", default=1, min=1, max=99999,
                             tooltip="One-based source segment for Keystone and Capstone."),
                io.Int.Input("head_chunks", default=0, min=0, max=64, tooltip="0 uses Geiru's automatic head grouping."),
                io.Boolean.Input("capstone", default=False, tooltip="Show the source's last single-frame slot at the back."),
                io.Int.Input("late_lock", default=4, min=0, max=200,
                             tooltip="Steps before Capstone appears on the full schedule, including both SelfLift stages. 0 starts with it."),
                io.Boolean.Input(
                    "adaptive_context_noise", display_name="Adaptive Context Noise", default=False, optional=True,
                    tooltip="Use Context Noise as an upper limit. When Keystone Attention has only one carried slot, "
                            "cap its noise at 0.4. Uses the actual context of each segment.",
                ),
            ],
            outputs=[Protection.Output(display_name="protection")],
        )

    @classmethod
    def execute(cls, enabled, keystone, keystone_attention, context_noise, context_noise_fade,
                keystone_source, head_chunks, capstone, late_lock, adaptive_context_noise=False):
        return io.NodeOutput(ProtectionConfig(
            enabled, keystone, keystone_attention, context_noise, context_noise_fade,
            keystone_source, head_chunks, capstone, late_lock, adaptive_context_noise=adaptive_context_noise,
        ))
