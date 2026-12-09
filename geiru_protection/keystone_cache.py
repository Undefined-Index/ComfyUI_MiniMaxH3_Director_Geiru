# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import dataclass

import torch

from comfy.nested_tensor import NestedTensor


def av_streams(latent):
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if isinstance(samples, NestedTensor):
        parts = samples.unbind()
        if len(parts) == 2:
            video, audio = parts
            if video.ndim == 5 and video.shape[:2] == (1, 24) and audio.ndim == 4 and audio.shape[:3] == (1, 32, 2):
                return video, audio
    raise ValueError("Geiru protection expects batch-one MiniMax H3 video and audio latents.")


@dataclass(frozen=True)
class Keystone:
    front: torch.Tensor
    back: torch.Tensor | None
    back_index: int | None

    @classmethod
    def from_latent(cls, latent, capstone_index=None):
        video, _ = av_streams(latent)
        index = capstone_index(video.shape[2]) if capstone_index is not None else None
        if index is not None and index < 1:
            raise ValueError("Geiru Capstone requires a source clip with more than one 17-frame block.")

        def slot(i):
            return video[:, :, i:i + 1].detach().to(device="cpu", memory_format=torch.contiguous_format, copy=True)

        return cls(slot(0), slot(index) if index is not None else None, index)
