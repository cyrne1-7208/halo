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
    states predict each row's real completion tokens, row after row; ``hidden_slice`` is a contiguous slice view for a
    single-document row (avoids ``IndexBackward0`` scatter)."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor
    hidden_slice: slice | None = None


class _PackedHostStaging:
    """Ring of pre-allocated pinned int64 host buffers so packed row metadata transfers in one async H2D copy without
    overwriting a prior step's in-flight transfer."""

    _SLOTS = 4

    def __init__(self) -> None:
        self._bufs: list[torch.Tensor | None] = [None] * self._SLOTS
        self._slot = 0

    def acquire(self, size: int, *, pin: bool) -> torch.Tensor:
        if not pin:
            return torch.empty(size, dtype=torch.int64)
        idx = self._slot
        self._slot = (idx + 1) % self._SLOTS
        buf = self._bufs[idx]
        if buf is None or buf.numel() < size:
            cap = max(size, 4096)
            buf = torch.empty(cap, dtype=torch.int64, pin_memory=True)
            self._bufs[idx] = buf
        return buf[:size]


_packed_staging = _PackedHostStaging()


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
    max_len = max(lengths)
    num_rows = len(spans)
    ends: list[int] = []
    acc = 0
    for length in lengths:
        acc += length
        ends.append(acc)
    total_tokens = acc
    total_scored = sum(widths)
    bounds_len = (num_rows + 1) if varlen else 0
    single_row = num_rows == 1
    source_len = 0 if single_row else total_tokens

    device = input_ids.device
    use_pinned = device.type == "cuda"
    total_ints = source_len + total_tokens + total_scored + bounds_len
    host = _packed_staging.acquire(total_ints, pin=use_pinned)

    pos_off = source_len
    hid_off = pos_off + total_tokens
    bnd_off = hid_off + total_scored

    s_cursor = 0
    p_cursor = pos_off
    h_cursor = hid_off
    for i, ((lo, hi), length, end, width) in enumerate(zip(spans, lengths, ends, widths, strict=True)):
        if not single_row:
            torch.arange(i * row_width + lo, i * row_width + hi, out=host[s_cursor : s_cursor + length])
            s_cursor += length
        torch.arange(0, length, out=host[p_cursor : p_cursor + length])
        p_cursor += length
        torch.arange(end - 1 - width, end - 1, out=host[h_cursor : h_cursor + width])
        h_cursor += width
    if varlen:
        host[bnd_off] = 0
        for i, end in enumerate(ends, start=1):
            host[bnd_off + i] = end

    # Skip segment marker construction completely when the model family uses neither seq_idx nor cu_seq_lens markers.
    needs_markers = bool(markers.seq_idx or markers.cu_seq_lens)
    kwargs: dict = packed_row_segment_kwargs(host[pos_off:hid_off].unsqueeze(0), markers) if needs_markers else {}

    dev = host.to(device, non_blocking=use_pinned) if use_pinned else host
    positions_dev = dev[pos_off:hid_off].unsqueeze(0)
    positions_dev._halo_rope_max_pos = max_len - 1
    hidden_index_dev = dev[hid_off:bnd_off]

    if single_row:
        lo0, hi0 = spans[0]
        packed_ids = input_ids[0:1, lo0:hi0]
        if not packed_ids.is_contiguous():
            packed_ids = packed_ids.contiguous()
        hidden_slice = slice(ends[0] - 1 - widths[0], ends[0] - 1)
    else:
        packed_ids = input_ids.reshape(-1)[dev[:source_len]].unsqueeze(0)
        hidden_slice = None

    if kwargs:
        moved = {
            id(value): value.to(device, non_blocking=use_pinned) for value in kwargs.values() if torch.is_tensor(value)
        }
        kwargs = {key: moved.get(id(value), value) for key, value in kwargs.items()}
    if varlen:
        cu_seq_lens = dev[bnd_off:].to(torch.int32)
        kwargs |= {
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": max_len,
            "max_length_k": max_len,
        }
    return PackedRows(packed_ids, positions_dev, kwargs, hidden_index_dev, hidden_slice)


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
