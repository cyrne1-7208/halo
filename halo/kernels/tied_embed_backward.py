"""Tied embedding backward kernels eliminating duplicate 742 MiB vocab gradient allocations.

Provides OPT-11 ``remapped_dense`` (eager, 0-ULP match to stock embedding backward) and OPT-19
``triton_sorted`` (fixed-shape, deterministic, zero D2H sync, CUDA Graph 1 capturable).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

if TYPE_CHECKING:
    from halo.kernels.direct_grad_linear import GradArena

_VALID_MODES = frozenset({"remapped_dense", "triton_sorted"})
_DEFAULT_BLOCK_H = 512


@triton.jit(do_not_specialize=["n_tokens"])
def _embed_bwd_sorted_runsum_kernel(
    sorted_ids_ptr,
    order_ptr,
    grad_out_ptr,
    grad_weight_ptr,
    n_tokens,
    hidden_size,
    padding_idx,
    stride_g_row,
    stride_w_row,
    BLOCK_H: tl.constexpr,
):
    i = tl.program_id(0)
    hb = tl.program_id(1)
    cur = tl.load(sorted_ids_ptr + i)
    prev = tl.load(sorted_ids_ptr + tl.maximum(i - 1, 0))
    live = ((i == 0) | (prev != cur)) & (cur != padding_idx) & (cur >= 0)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    cmask = offs < hidden_size
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    j = i
    nxt = cur
    while (j < n_tokens) & (nxt == cur) & live:
        row = tl.load(order_ptr + j).to(tl.int64)
        acc += tl.load(grad_out_ptr + row * stride_g_row + offs, mask=cmask, other=0.0).to(tl.float32)
        j += 1
        nxt = tl.load(sorted_ids_ptr + tl.minimum(j, n_tokens - 1))
    dst = grad_weight_ptr + cur.to(tl.int64) * stride_w_row + offs
    dst_dtype = grad_weight_ptr.dtype.element_ty
    base = tl.load(dst, mask=cmask & live, other=0.0).to(tl.float32)
    dense = acc.to(dst_dtype).to(tl.float32)
    tl.store(dst, (base + dense).to(dst_dtype), mask=cmask & live)


def tied_embed_backward_remapped(
    flat_ids: torch.Tensor,
    flat_grad: torch.Tensor,
    vocab_size: int,
    padding_idx: int | None = None,
    scale_grad_by_freq: bool = False,
    *,
    grad_buf: torch.Tensor | None = None,
    weight_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """OPT-11 compact unique-ID embedding backward with optional in-place accumulation into ``grad_buf``."""
    target_dtype = grad_buf.dtype if grad_buf is not None else (weight_dtype or flat_grad.dtype)
    if flat_ids.numel() == 0:
        if grad_buf is not None:
            return None
        return torch.zeros((vocab_size, flat_grad.shape[-1]), dtype=target_dtype, device=flat_grad.device)

    uniq, inv = torch.unique(flat_ids, return_inverse=True)
    remapped_pad = -1
    if padding_idx is not None:
        hit = (uniq == padding_idx).nonzero(as_tuple=False)
        if hit.numel() > 0:
            remapped_pad = int(hit[0, 0].item())

    compact = torch.ops.aten.embedding_dense_backward(flat_grad, inv, uniq.numel(), remapped_pad, scale_grad_by_freq)
    if compact.dtype != target_dtype:
        compact = compact.to(target_dtype)

    if grad_buf is not None:
        grad_buf.index_put_((uniq,), grad_buf.index_select(0, uniq) + compact)
        return None

    out = torch.zeros((vocab_size, flat_grad.shape[-1]), dtype=target_dtype, device=flat_grad.device)
    out.index_copy_(0, uniq, compact)
    return out


def tied_embed_backward_sorted(
    flat_ids: torch.Tensor,
    flat_grad: torch.Tensor,
    vocab_size: int,
    padding_idx: int | None = None,
    *,
    grad_buf: torch.Tensor | None = None,
    weight_dtype: torch.dtype | None = None,
    block_h: int = _DEFAULT_BLOCK_H,
) -> torch.Tensor | None:
    """OPT-19 fixed-shape stable-sort run-sum embedding backward (CUDA Graph 1 capturable, CPU fallback)."""
    target_dtype = grad_buf.dtype if grad_buf is not None else (weight_dtype or flat_grad.dtype)
    n_tokens = flat_ids.numel()
    hidden_size = flat_grad.shape[-1]

    if grad_buf is not None:
        dst = grad_buf
        return_grad = False
    else:
        dst = torch.zeros((vocab_size, hidden_size), dtype=target_dtype, device=flat_grad.device)
        return_grad = True

    if n_tokens == 0:
        return dst if return_grad else None

    sorted_ids, order = torch.sort(flat_ids, stable=True)
    pad_val = -1 if padding_idx is None else int(padding_idx)

    if flat_grad.is_cuda and dst.is_cuda:
        grad_2d = flat_grad if flat_grad.is_contiguous() else flat_grad.contiguous()
        grid = (n_tokens, triton.cdiv(hidden_size, block_h))
        _embed_bwd_sorted_runsum_kernel[grid](
            sorted_ids,
            order,
            grad_2d,
            dst,
            n_tokens,
            hidden_size,
            pad_val,
            grad_2d.stride(0),
            dst.stride(0),
            BLOCK_H=block_h,
            num_warps=4,
        )
        return dst if return_grad else None

    # Exact CPU reference matching the Triton kernel's fp32 run-sum -> cast-to-dst-dtype -> add semantics.
    ids_list = sorted_ids.tolist()
    order_list = order.tolist()
    i = 0
    while i < n_tokens:
        cur = ids_list[i]
        j = i + 1
        while j < n_tokens and ids_list[j] == cur:
            j += 1
        if cur != pad_val and 0 <= cur < vocab_size:
            rows = order_list[i:j]
            acc = flat_grad[rows].to(torch.float32).sum(dim=0)
            dense = acc.to(target_dtype).to(torch.float32)
            base = dst[cur].to(torch.float32)
            dst[cur].copy_((base + dense).to(target_dtype))
        i = j
    return dst if return_grad else None


class TiedEmbeddingFunction(torch.autograd.Function):
    """Embedding autograd function supporting ``remapped_dense`` (OPT-11) and ``triton_sorted`` (OPT-19)."""

    @staticmethod
    def forward(
        ctx,
        input_ids: torch.Tensor,
        weight: torch.Tensor,
        padding_idx: int | None,
        scale_grad_by_freq: bool,
        mode: str,
        grad_buf: torch.Tensor | None,
        arena: GradArena | None,
        block_h: int,
    ) -> torch.Tensor:
        if mode not in _VALID_MODES:
            raise ValueError(
                f"unsupported tied embedding backward mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
            )
        ctx.save_for_backward(input_ids)
        ctx.vocab_size = weight.shape[0]
        ctx.weight_dtype = weight.dtype
        ctx.padding_idx = padding_idx
        ctx.scale_grad_by_freq = scale_grad_by_freq
        ctx.mode = mode
        ctx.grad_buf = grad_buf
        ctx.arena = arena
        ctx.block_h = block_h
        return F.embedding(input_ids, weight, padding_idx=padding_idx, scale_grad_by_freq=scale_grad_by_freq)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[1]:
            return None, None, None, None, None, None, None, None

        (input_ids,) = ctx.saved_tensors
        flat_ids = input_ids.reshape(-1)
        flat_grad = grad_output.reshape(-1, grad_output.shape[-1])
        if not flat_grad.is_contiguous():
            flat_grad = flat_grad.contiguous()

        grad_buf: torch.Tensor | None = ctx.grad_buf
        arena: GradArena | None = ctx.arena
        if grad_buf is not None and arena is not None:
            arena.wait_lm_head_dw_event()

        use_sorted = ctx.mode == "triton_sorted" and not ctx.scale_grad_by_freq
        if use_sorted:
            grad_weight = tied_embed_backward_sorted(
                flat_ids,
                flat_grad,
                ctx.vocab_size,
                padding_idx=ctx.padding_idx,
                grad_buf=grad_buf,
                weight_dtype=ctx.weight_dtype,
                block_h=ctx.block_h,
            )
        else:
            grad_weight = tied_embed_backward_remapped(
                flat_ids,
                flat_grad,
                ctx.vocab_size,
                padding_idx=ctx.padding_idx,
                scale_grad_by_freq=ctx.scale_grad_by_freq,
                grad_buf=grad_buf,
                weight_dtype=ctx.weight_dtype,
            )
        return None, grad_weight, None, None, None, None, None, None


def tied_embedding(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    padding_idx: int | None = None,
    scale_grad_by_freq: bool = False,
    *,
    mode: str = "remapped_dense",
    grad_buf: torch.Tensor | None = None,
    arena: GradArena | None = None,
    block_h: int = _DEFAULT_BLOCK_H,
) -> torch.Tensor:
    """Embedding lookup with OPT-11 ``remapped_dense`` or OPT-19 ``triton_sorted`` tied-weight backward."""
    if mode not in _VALID_MODES:
        raise ValueError(f"unsupported tied embedding backward mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
    if not torch.is_grad_enabled() or not weight.requires_grad:
        return F.embedding(input_ids, weight, padding_idx=padding_idx, scale_grad_by_freq=scale_grad_by_freq)
    return TiedEmbeddingFunction.apply(
        input_ids,
        weight,
        padding_idx,
        scale_grad_by_freq,
        mode,
        grad_buf,
        arena,
        block_h,
    )
