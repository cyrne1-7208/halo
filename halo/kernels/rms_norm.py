"""Triton RMSNorm computed in fp32 with the weight multiplied before the cast back (Gemma's form), alone, with the
residual add after it, or with a two-branch sum before it as well, each an autograd function. Rows are independent and
the weight's gradient sums fixed per-program partials with no atomic, so a run is repeatable; the width is a runtime
argument and the row count never specializes a kernel. Off CUDA the same arithmetic runs as torch ops."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Forward modes: the norm alone, ``residual + norm(x)``, and ``residual + norm(x + branch)``.
_NORM, _RESIDUAL, _MERGE = 0, 1, 2
# The widest row one program holds in registers.
_MAX_BLOCK = 8192
# Weight-gradient partials per SM: enough programs to hide each row's load latency, few enough that their column sum
# is a small fraction of the backward.
_PROGRAMS_PER_SM = 4
# The interpreter's program count, which only CPU tests launch.
_HOST_PROGRAMS = 8
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Triton specializes a pointer on 16-byte alignment, so an unaligned tensor would compile a variant mid-run.
_POINTER_ALIGNMENT = 16

_warmed: set[tuple] = set()


def _block(hidden: int) -> int:
    block = triton.next_power_of_2(hidden)
    if block > _MAX_BLOCK:
        raise ValueError(f"fused_rms_norm holds a row of at most {_MAX_BLOCK} features in one program, not {hidden}.")
    return block


def _num_warps(block: int) -> int:
    return min(max(block // 512, 1), 8)


@functools.cache
def _weight_grad_programs(device: torch.device) -> int:
    if device.type != "cuda":
        return _HOST_PROGRAMS
    return _PROGRAMS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def _aligned_rows(t: torch.Tensor, hidden: int) -> torch.Tensor:
    t = t.reshape(-1, hidden).contiguous()
    return t if t.data_ptr() % _POINTER_ALIGNMENT == 0 else t.clone()


def _validate_layout(x, branch, residual, weight) -> None:
    """Raises unless ``branch`` and ``residual`` match ``x`` in shape and dtype, ``x``'s dtype is supported, a branch
    comes with a residual, and ``weight`` is one row wide."""
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fused_rms_norm takes {SUPPORTED_DTYPES} activations, not {x.dtype}.")
    if branch is not None and residual is None:
        raise ValueError("fused_rms_norm sums a branch only ahead of a residual add.")
    for name, t in (("branch", branch), ("residual", residual)):
        if t is not None and (t.shape != x.shape or t.dtype != x.dtype):
            raise ValueError(
                f"fused_rms_norm's {name} is {tuple(t.shape)} {t.dtype}, x {tuple(x.shape)} {x.dtype}: they must match."
            )
    if weight is not None and tuple(weight.shape) != (x.shape[-1],):
        raise ValueError(f"fused_rms_norm's weight is {tuple(weight.shape)}, not ({x.shape[-1]},).")


@triton.jit
def _forward_kernel(
    x_ptr,
    branch_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    merged_ptr,
    rstd_ptr,
    hidden,
    eps,
    MODE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_row = cols < hidden
    offsets = row * hidden + cols
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=in_row, other=0.0)
    if MODE == 2:
        # The branch sum rounds to the activations' dtype before the norm reads it, as the eager add does.
        branch = tl.load(branch_ptr + offsets, mask=in_row, other=0.0)
        x = (x.to(tl.float32) + branch.to(tl.float32)).to(dtype)
        tl.store(merged_ptr + offsets, x, mask=in_row)
    x = x.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd
    if HAS_WEIGHT:
        y = y * tl.load(weight_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
    y = y.to(dtype)
    if MODE != 0:
        residual = tl.load(residual_ptr + offsets, mask=in_row, other=0.0)
        y = (residual.to(tl.float32) + y.to(tl.float32)).to(dtype)
    tl.store(out_ptr + offsets, y, mask=in_row)


@triton.jit(do_not_specialize=["n_rows"])
def _backward_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dweight_ptr,
    n_rows,
    hidden,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # With x̂ = x · r, r = rsqrt(mean(x²) + eps) and g = dy · w: dx = r · (g − x̂ · mean(g · x̂)), dw = Σ_rows dy · x̂.
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    in_row = cols < hidden
    if HAS_WEIGHT:
        weight = tl.load(weight_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
    dweight = tl.zeros((BLOCK,), dtype=tl.float32)
    row_stride = hidden.to(tl.int64)
    for row in range(program, n_rows, programs):
        offsets = row * row_stride + cols
        grad = tl.load(grad_ptr + offsets, mask=in_row, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offsets, mask=in_row, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        normed = x * rstd
        scaled = grad
        if HAS_WEIGHT:
            scaled = grad * weight
        if WEIGHT_GRAD:
            dweight += grad * normed
        dot = tl.sum(scaled * normed, axis=0) / hidden
        tl.store(dx_ptr + offsets, ((scaled - normed * dot) * rstd).to(dx_ptr.dtype.element_ty), mask=in_row)
    if WEIGHT_GRAD:
        tl.store(dweight_ptr + program * row_stride + cols, dweight, mask=in_row)


class _FusedRMSNorm(torch.autograd.Function):
    """``residual + norm(x + branch)``, ``branch`` and ``residual`` each optional (a branch needs a residual); the
    graph holds the normalized input (the rounded sum under a branch) and the fp32 ``rstd`` per row."""

    @staticmethod
    def forward(ctx, x, branch, residual, weight, eps):
        hidden = x.shape[-1]
        block = _block(hidden)
        mode = _MERGE if branch is not None else _RESIDUAL if residual is not None else _NORM
        rows = _aligned_rows(x, hidden)
        out = torch.empty_like(rows)
        merged = torch.empty_like(rows) if mode == _MERGE else rows
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        if rows.shape[0]:
            _forward_kernel[(rows.shape[0],)](
                rows,
                rows if branch is None else _aligned_rows(branch, hidden),
                rows if residual is None else _aligned_rows(residual, hidden),
                rows if weight is None else _aligned_rows(weight, hidden),
                out,
                merged,
                rstd,
                hidden,
                eps,
                MODE=mode,
                HAS_WEIGHT=weight is not None,
                BLOCK=block,
                num_warps=_num_warps(block),
            )
        ctx.save_for_backward(merged, rstd, weight)
        ctx.mode = mode
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        normalized, rstd, weight = ctx.saved_tensors
        hidden = normalized.shape[-1]
        block = _block(hidden)
        grad_rows = _aligned_rows(grad_out, hidden)
        dx = torch.empty_like(normalized)
        n_rows = normalized.shape[0]
        programs = max(min(n_rows, _weight_grad_programs(normalized.device)), 1)
        needs_weight = weight is not None and ctx.needs_input_grad[3]
        partials = torch.zeros(programs, hidden, device=normalized.device, dtype=torch.float32) if needs_weight else dx
        if n_rows:
            _backward_kernel[(programs,)](
                grad_rows,
                normalized,
                normalized if weight is None else _aligned_rows(weight, hidden),
                rstd,
                dx,
                partials,
                n_rows,
                hidden,
                HAS_WEIGHT=weight is not None,
                WEIGHT_GRAD=needs_weight,
                BLOCK=block,
                num_warps=_num_warps(block),
            )
        dx = dx.view(grad_out.shape)
        dweight = partials.sum(0).to(weight.dtype) if needs_weight else None
        return (
            dx,
            dx if ctx.mode == _MERGE else None,
            grad_out if ctx.mode != _NORM else None,
            dweight,
            None,
        )


def _reference(x, branch, residual, weight, eps):
    """Gemma 4's ``Gemma4RMSNorm`` and the eager adds around it, as torch ops."""
    if branch is not None:
        x = x + branch
    normed = x.float() * torch.pow(x.float().pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        normed = normed * weight.float()
    normed = normed.type_as(x)
    return normed if residual is None else residual + normed


def _apply(x, branch, residual, weight, eps):
    _validate_layout(x, branch, residual, weight)
    if not x.is_cuda:
        return _reference(x, branch, residual, weight, eps)
    return _FusedRMSNorm.apply(x, branch, residual, weight, eps)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``(x · rsqrt(mean(x²) + eps) · weight)`` over the last dimension in fp32, stored in ``x``'s dtype; no weight
    multiply for ``weight=None``."""
    return _apply(x, None, None, weight, eps)


def fused_rms_norm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """``residual + fused_rms_norm(x, weight, eps)``, the norm rounded to ``x``'s dtype before the add."""
    return _apply(x, None, residual, weight, eps)


def fused_merge_rms_norm_residual_add(
    x: torch.Tensor, branch: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """``residual + fused_rms_norm(x + branch, weight, eps)``, the branch sum rounded to ``x``'s dtype first."""
    return _apply(x, branch, residual, weight, eps)


def is_rms_norm_warm(device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype | None, hidden: int) -> bool:
    """Whether :func:`warm_rms_norm_kernels` compiled this layout, so a call on it compiles nothing."""
    return (device, dtype, weight_dtype, hidden) in _warmed


def warm_rms_norm_kernels(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype | None, hidden: int, eps: float
) -> None:
    """Compile every mode, forward and backward (the weight's gradient on and off), for ``hidden`` features in
    ``dtype`` and a ``weight_dtype`` weight (``None`` for none). Rank-local, no collective; idempotent."""
    key = (device, dtype, weight_dtype, hidden)
    if key in _warmed:
        return
    rows = 2
    inputs = [torch.zeros(rows, hidden, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    weights = [None]
    if weight_dtype is not None:
        weights = [
            torch.zeros(hidden, device=device, dtype=weight_dtype, requires_grad=trains) for trains in (True, False)
        ]
    for weight in weights:
        for out in (
            _FusedRMSNorm.apply(inputs[0], None, None, weight, eps),
            _FusedRMSNorm.apply(inputs[0], None, inputs[2], weight, eps),
            _FusedRMSNorm.apply(inputs[0], inputs[1], inputs[2], weight, eps),
        ):
            out.backward(torch.ones_like(out))
    _warmed.add(key)
