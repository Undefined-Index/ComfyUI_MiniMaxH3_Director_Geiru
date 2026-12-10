"""Select rows of the native H3 layout, preserving their rotary coordinates."""

import copy
from dataclasses import dataclass

import torch


REF_TAG = "h3_director_codecopsd"
VISUAL_REFS = ("image", "video", "video_audio")


@dataclass(frozen=True)
class RowSelection:
    layout: object
    original_to_effective: torch.Tensor
    effective_to_original: torch.Tensor
    cond_video_rows: torch.Tensor | None
    reference_spans: tuple
    ref_kept: int
    ref_total: int


def select_layout(full, text_keep, visual_refs, compact_text_len):
    """Map full packed rows to the actual DiT rows. Only marked references and VLM rows may drop."""
    keep = torch.ones(full.seq_len, dtype=torch.bool)
    segments, spans = [], []
    if sum(kind == "ref_img" for _, _, kind in full.segments) != len(visual_refs):
        raise ValueError("CodecOPSD: visual references do not match H3 packed layout segments.")
    ref_it = iter(visual_refs)
    offset = ref_kept = ref_total = 0
    for start, end, kind in full.segments:
        count = end - start
        tag = next(ref_it) if kind == "ref_img" else None
        mask = text_keep if kind == "text" else (tag["keep"] if tag is not None else None)
        n = count
        if mask is not None:
            if mask.dtype != torch.bool or mask.numel() != count:
                raise ValueError(f"CodecOPSD: {kind} mask has {mask.numel()} rows, layout requires {count} bool rows.")
            keep[start:end] = mask.reshape(-1).cpu()
            n = int(keep[start:end].sum())
        if kind == "text" and n != compact_text_len:
            raise ValueError(f"CodecOPSD: VLM mask keeps {n} rows, encoding has {compact_text_len}.")
        if tag is not None:
            ref_kept += n
            ref_total += count
            if n:
                if spans and spans[-1][1] == offset:
                    spans[-1] = (spans[-1][0], offset + n)
                else:
                    spans.append((offset, offset + n))
        segments.append((offset, offset + n, kind))
        offset += n

    rows = torch.where(keep)[0]
    mapping = torch.full((full.seq_len,), -1, dtype=torch.long)
    mapping[rows] = torch.arange(rows.numel())
    if rows.numel() == full.seq_len:
        return RowSelection(full, mapping, rows, None, tuple(spans), ref_kept, ref_total)

    layout = copy.copy(full)
    layout.seq_len = rows.numel()
    layout.signature = (compact_text_len, *full.signature[1:])
    layout.segments = segments
    layout.position_ids = full.position_ids.index_select(0, rows)
    img_keep = keep[full.img_pos]
    layout.img_pos = mapping[full.img_pos[img_keep]]
    layout.img_update = full.img_update[img_keep]
    layout.audio_pos = mapping[full.audio_pos]
    cond_keep = img_keep[~full.img_update]
    cond_rows = torch.where(cond_keep)[0] if not bool(cond_keep.all()) else None
    return RowSelection(layout, mapping, rows, cond_rows, tuple(spans), ref_kept, ref_total)


def tile_reference_tag(tag, latent_shape, axis, start, end):
    """Map a full reference keep mask onto a crop. A shifted patch keeps either source cell."""
    keep = tag["keep"]
    result = dict(tag, tile=(axis, start, end))
    if keep is None:
        return result
    t, h, w = latent_shape[-3:]
    if h % 2 or w % 2:
        raise ValueError("CodecOPSD: the reference latent is not aligned to the H3 patch grid.")
    grid = keep.reshape(t, h // 2, w // 2)
    first = torch.arange(start, end, 2, device=grid.device)
    last = (first + 1).clamp(max=end - 1)
    dim = 1 if axis == "H" else 2
    result["keep"] = (grid.index_select(dim, first // 2) | grid.index_select(dim, last // 2)).reshape(-1)
    return result
