"""Shared-prefix token layout for preference pairs packed as ``[prompt_i, chosen_i, rejected_i]``: pre-built split
sizes, cumulative bounds, and cached causal masks so each attention layer runs chosen and rejected queries against the
single prompt representation without per-layer host reads or atomic scatter-add backwards."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class SharedPrefixLayout:
    """Split tables and varlen cumulative bounds for a ``[1, N]`` sequence of ``(prompt, chosen, rejected)`` triples."""

    pair_lengths: tuple[tuple[int, int, int], ...]
    # Flat 3-way splits ``(P_0, C_0, R_0, P_1, C_1, R_1, ...)`` and 2-way splits ``(P_0+C_0, R_0, ...)``.
    triple_splits: tuple[int, ...]
    pc_r_splits: tuple[int, ...]
    cu_pc: torch.Tensor
    cu_rq: torch.Tensor
    cu_rk: torch.Tensor
    max_pc: int
    max_rq: int
    max_rk: int
    pc_splits: tuple[int, ...]
    r_splits: tuple[int, ...]
    total_tokens: int
    # Per-microbatch cache of global-attention ``tril`` masks, keyed by ``(q_len, kv_len, diagonal)``.
    _mask_cache: dict[tuple[int, int, int], torch.Tensor] = field(default_factory=dict, repr=False, compare=False)

    def causal_mask(self, q_len: int, kv_len: int, diagonal: int, device: torch.device) -> torch.Tensor:
        """Cached ``[1, 1, q_len, kv_len]`` lower-triangular boolean mask shared across all wide global layers."""
        key = (q_len, kv_len, diagonal)
        mask = self._mask_cache.get(key)
        if mask is None or mask.device != device:
            mask = torch.ones((1, 1, q_len, kv_len), dtype=torch.bool, device=device).tril(diagonal=diagonal)
            self._mask_cache[key] = mask
        return mask


def shared_prefix_global_score_bytes(
    pair_lengths: Sequence[tuple[int, int, int]], heads: int, bytes_per_score: int
) -> int:
    """Saved score bytes for per-pair matmul attention over ``[prompt, chosen]`` and ``rejected -> [prompt, rejected]``."""
    return sum((p + c) * (p + c) + r * (p + r) for p, c, r in pair_lengths) * heads * bytes_per_score


def build_shared_prefix_layout(
    pair_lengths: Sequence[tuple[int, int, int]], device: torch.device | str
) -> SharedPrefixLayout:
    """Construct the split tables and varlen cumulative lengths on CPU, then move the three small ``int32`` bounds
    tensors to ``device`` once."""
    normalized = tuple((int(p), int(c), int(r)) for p, c, r in pair_lengths)
    if not normalized or any(p <= 0 or c <= 0 or r <= 0 for p, c, r in normalized):
        raise ValueError(
            f"SharedPrefixLayout requires at least one pair with strictly positive (prompt, chosen, rejected) lengths, "
            f"got {normalized}."
        )
    triple_splits: list[int] = []
    pc_r_splits: list[int] = []
    pc_splits: list[int] = []
    r_splits: list[int] = []
    pr_lengths: list[int] = []

    offset = 0
    for p, c, r in normalized:
        pc_len = p + c
        triple_splits.extend((p, c, r))
        pc_r_splits.extend((pc_len, r))
        pc_splits.append(pc_len)
        r_splits.append(r)
        pr_lengths.append(p + r)
        offset += pc_len + r

    cu_pc = torch.tensor([0, *pc_splits], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu_rq = torch.tensor([0, *r_splits], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu_rk = torch.tensor([0, *pr_lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)

    return SharedPrefixLayout(
        pair_lengths=normalized,
        triple_splits=tuple(triple_splits),
        pc_r_splits=tuple(pc_r_splits),
        cu_pc=cu_pc.to(device=device, non_blocking=True),
        cu_rq=cu_rq.to(device=device, non_blocking=True),
        cu_rk=cu_rk.to(device=device, non_blocking=True),
        max_pc=max(pc_splits),
        max_rq=max(r_splits),
        max_rk=max(pr_lengths),
        pc_splits=tuple(pc_splits),
        r_splits=tuple(r_splits),
        total_tokens=offset,
    )
