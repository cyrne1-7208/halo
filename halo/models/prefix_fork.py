"""Shared-prefix token layout for preference pairs packed as ``[prompt_i, chosen_i, rejected_i]``: pre-built index
tables and cumulative lengths so each attention layer runs chosen and rejected queries against the single prompt
representation without per-layer host reads."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SharedPrefixLayout:
    """Indices and varlen cumulative bounds for a ``[1, N]`` sequence of ``(prompt, chosen, rejected)`` triples."""

    pair_lengths: tuple[tuple[int, int, int], ...]
    pc_index: torch.Tensor
    r_index: torch.Tensor
    pr_index: torch.Tensor
    cu_pc: torch.Tensor
    cu_rq: torch.Tensor
    cu_rk: torch.Tensor
    max_pc: int
    max_rq: int
    max_rk: int
    pc_splits: tuple[int, ...]
    r_splits: tuple[int, ...]
    total_tokens: int


def shared_prefix_global_score_bytes(
    pair_lengths: Sequence[tuple[int, int, int]], heads: int, bytes_per_score: int
) -> int:
    """Saved score bytes for per-pair matmul attention over ``[prompt, chosen]`` and ``rejected -> [prompt, rejected]``."""
    return sum((p + c) * (p + c) + r * (p + r) for p, c, r in pair_lengths) * heads * bytes_per_score


def build_shared_prefix_layout(
    pair_lengths: Sequence[tuple[int, int, int]], device: torch.device | str
) -> SharedPrefixLayout:
    """Construct the flat gather indices and varlen cumulative lengths on CPU, then move to ``device`` once."""
    normalized = tuple((int(p), int(c), int(r)) for p, c, r in pair_lengths)
    if not normalized or any(p <= 0 or c <= 0 or r <= 0 for p, c, r in normalized):
        raise ValueError(
            f"SharedPrefixLayout requires at least one pair with strictly positive (prompt, chosen, rejected) lengths, "
            f"got {normalized}."
        )
    pc_parts: list[torch.Tensor] = []
    r_parts: list[torch.Tensor] = []
    pr_parts: list[torch.Tensor] = []
    pc_splits: list[int] = []
    r_splits: list[int] = []
    pr_lengths: list[int] = []

    offset = 0
    for p, c, r in normalized:
        pc_len = p + c
        pc_parts.append(torch.arange(offset, offset + pc_len, dtype=torch.long))
        r_parts.append(torch.arange(offset + pc_len, offset + pc_len + r, dtype=torch.long))
        pr_parts.append(torch.arange(offset, offset + p, dtype=torch.long))
        pr_parts.append(torch.arange(offset + pc_len, offset + pc_len + r, dtype=torch.long))
        pc_splits.append(pc_len)
        r_splits.append(r)
        pr_lengths.append(p + r)
        offset += pc_len + r

    cu_pc = torch.tensor([0, *pc_splits], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu_rq = torch.tensor([0, *r_splits], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu_rk = torch.tensor([0, *pr_lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)

    return SharedPrefixLayout(
        pair_lengths=normalized,
        pc_index=torch.cat(pc_parts).to(device=device, non_blocking=True),
        r_index=torch.cat(r_parts).to(device=device, non_blocking=True),
        pr_index=torch.cat(pr_parts).to(device=device, non_blocking=True),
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
