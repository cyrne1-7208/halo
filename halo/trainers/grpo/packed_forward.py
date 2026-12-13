"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers and the varlen attention read, and the hidden
positions each row scores."""

from typing import NamedTuple

import torch

from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document without ``varlen``, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden
    states predict each row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def supports_varlen_rows(model_config) -> bool:
    """Whether the attention backend keeps a packed row's documents apart from the ``cu_seq_lens`` set alone."""
    return is_flash_attn_implementation(effective_attn_implementation(model_config))


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
    *,
    varlen: bool = False,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token. ``varlen`` adds the attention's ``cu_seq_lens`` set from the host spans, one
    document included."""
    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    bounds = torch.tensor([0, *lengths]).cumsum(0)
    ends = bounds[1:].tolist()
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    kwargs = packed_row_segment_kwargs(positions, markers)
    if varlen:
        cu_seq_lens = bounds.to(torch.int32)
        kwargs |= {
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": max(lengths),
            "max_length_k": max(lengths),
        }
    device = input_ids.device
    moved = {id(value): value.to(device, non_blocking=True) for value in kwargs.values() if torch.is_tensor(value)}
    return PackedRows(
        input_ids.reshape(-1)[source.to(device, non_blocking=True)].unsqueeze(0),
        positions.to(device, non_blocking=True),
        {key: moved.get(id(value), value) for key, value in kwargs.items()},
        hidden_index.to(device, non_blocking=True),
    )


def packed_attention_mask(model, rows: PackedRows) -> dict[str, None] | None:
    """``None`` per layer type when ``rows`` already carry the varlen ``cu_seq_lens_q`` set to a multi-layer-type
    backbone (Muse Glimmer, Gemma 4) under a varlen backend, skipping per-step dense causal/sliding mask construction."""
    if "cu_seq_lens_q" not in rows.kwargs or not supports_varlen_rows(model.config):
        return None
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None:
        return None
    layer_types = getattr(backbone, "unique_layer_types", None) or getattr(
        getattr(backbone, "config", None), "layer_types", None
    )
    if not layer_types:
        return None
    unique_types = sorted(set(layer_types))
    return dict.fromkeys(unique_types) if len(unique_types) > 1 else None
