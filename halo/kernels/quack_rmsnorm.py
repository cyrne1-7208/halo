"""Fused residual-add + RMSNorm powered by QuACK CuTe-DSL (OPT-32, SM80/SM90/SM100).

Bypasses QuACK's ``next_pow2(T)`` backward compile-key splitting via ``T_hint=0``, reuses a static
``dw_partial`` scratch buffer, aliases ``dx == dresidual``, and writes ``dw`` directly into ``norm_arena``.
"""

from __future__ import annotations

from typing import Any

import torch

_quack_rmsnorm_probed: bool = False
_quack_rmsnorm_ops: tuple[Any, Any, Any, dict[torch.dtype, Any]] | None = None
_dw_partial_cache: dict[tuple[torch.device, int], torch.Tensor] = {}


def _load_quack_rmsnorm_ops() -> tuple[Any, Any, Any, dict[torch.dtype, Any]] | None:
    global _quack_rmsnorm_probed, _quack_rmsnorm_ops
    if _quack_rmsnorm_probed:
        return _quack_rmsnorm_ops
    _quack_rmsnorm_probed = True
    try:
        from quack.cute_dsl_utils import torch2cute_dtype_map  # noqa: PLC0415
        from quack.rmsnorm import _compile_rmsnorm_bwd, _rmsnorm_fwd  # noqa: PLC0415
        from quack.rmsnorm_config import get_sm_count  # noqa: PLC0415
    except Exception:
        _quack_rmsnorm_ops = None
        return None
    _quack_rmsnorm_ops = (_rmsnorm_fwd, _compile_rmsnorm_bwd, get_sm_count, torch2cute_dtype_map)
    return _quack_rmsnorm_ops


def quack_rmsnorm_available(device: torch.device | str | None = None) -> bool:
    """Return True when QuACK RMSNorm CuTe-DSL kernels can run on ``device`` (SM80/SM90/SM100 CUDA)."""
    if not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    return _load_quack_rmsnorm_ops() is not None


def get_dw_partial_scratch(device: torch.device, hidden_size: int) -> torch.Tensor:
    """Return the cached reusable ``[sm_count, hidden_size]`` fp32 ``dw_partial`` buffer for ``(device, H)``."""
    ops = _load_quack_rmsnorm_ops()
    if ops is None:
        raise RuntimeError("QuACK RMSNorm is not available")
    _, _, get_sm_count, _ = ops
    key = (device, hidden_size)
    buf = _dw_partial_cache.get(key)
    if buf is None:
        sm_count = int(get_sm_count(hidden_size, device))
        buf = torch.empty((sm_count, hidden_size), dtype=torch.float32, device=device)
        _dw_partial_cache[key] = buf
    return buf


def clear_dw_partial_cache() -> None:
    """Clear cached ``dw_partial`` scratch buffers."""
    _dw_partial_cache.clear()


def _write_norm_grad(
    dw_fp32: torch.Tensor,
    weight_dtype: torch.dtype,
    norm_grad_buf: torch.Tensor | None,
    overwrite_norm_grad: bool,
) -> torch.Tensor | None:
    if norm_grad_buf is not None:
        dw_cast = dw_fp32.to(norm_grad_buf.dtype)
        if overwrite_norm_grad:
            norm_grad_buf.copy_(dw_cast)
        else:
            norm_grad_buf.add_(dw_cast)
        return None
    return dw_fp32.to(weight_dtype)


class QuackResidualRMSNorm(torch.autograd.Function):
    """Fused ``(residual + delta) -> RMSNorm`` autograd op with ``T_hint=0`` and ``dx == dresidual`` aliasing."""

    @staticmethod
    def forward(
        ctx,
        delta: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor | None,
        eps: float,
        norm_grad_buf: torch.Tensor | None,
        overwrite_norm_grad: bool,
    ):
        ops = _load_quack_rmsnorm_ops()
        if ops is None:
            raise RuntimeError("QuackResidualRMSNorm requires quack-kernels on CUDA")
        rmsnorm_fwd, _, _, _ = ops

        x_2d = delta.reshape(-1, delta.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        res_2d: torch.Tensor | None = None
        if residual is not None:
            res_2d = residual.reshape(-1, residual.shape[-1])
            if res_2d.stride(-1) != 1:
                res_2d = res_2d.contiguous()

        n_rows = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x_2d.device)
        res_out = torch.empty_like(x_2d) if res_2d is not None else None

        rmsnorm_fwd(
            x_2d,
            weight,
            out,
            None,
            rstd,
            None,
            res_2d,
            res_out,
            eps,
            False,
            0.0,
        )

        saved_x = res_out if res_out is not None else x_2d
        ctx.save_for_backward(saved_x, weight, rstd)
        ctx.has_residual = res_2d is not None
        ctx.orig_shape = delta.shape
        ctx.norm_grad_buf = norm_grad_buf
        ctx.overwrite_norm_grad = overwrite_norm_grad

        out_shaped = out.reshape(delta.shape)
        if res_out is not None:
            return out_shaped, res_out.reshape(delta.shape)
        return out_shaped

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        ops = _load_quack_rmsnorm_ops()
        if ops is None:
            raise RuntimeError("QuackResidualRMSNorm backward requires quack-kernels on CUDA")
        _, compile_rmsnorm_bwd, get_sm_count, dtype_map = ops

        x_2d, weight, rstd = ctx.saved_tensors
        hidden_size = x_2d.shape[-1]
        dout_raw = grad_outputs[0]
        if dout_raw is None:
            dout_2d = torch.zeros_like(x_2d)
        else:
            dout_2d = dout_raw.reshape(-1, hidden_size)
            if dout_2d.stride(-1) != 1:
                dout_2d = dout_2d.contiguous()

        dres_out_2d: torch.Tensor | None = None
        if ctx.has_residual and len(grad_outputs) > 1 and grad_outputs[1] is not None:
            dres_out_2d = grad_outputs[1].reshape(-1, hidden_size)
            if dres_out_2d.stride(-1) != 1:
                dres_out_2d = dres_out_2d.contiguous()

        dx_2d = torch.empty_like(x_2d)
        need_dw = ctx.needs_input_grad[1]
        if need_dw:
            dw_partial = get_dw_partial_scratch(x_2d.device, hidden_size)
            sm_count = dw_partial.shape[0]
        else:
            dw_partial = None
            sm_count = int(get_sm_count(hidden_size, x_2d.device))

        # Single-store aliasing: when dresidual_out matches dx's dtype (or is None), QuACK folds
        # dresidual_out directly into dx so dresidual == dx without a second store or residual add.
        separate_dres = dres_out_2d is not None and dres_out_2d.dtype != dx_2d.dtype
        dres_2d = torch.empty_like(x_2d, dtype=dres_out_2d.dtype) if separate_dres else None

        compiled_bwd = compile_rmsnorm_bwd(
            hidden_size,
            dtype_map[x_2d.dtype],
            dtype_map[dout_2d.dtype],
            dtype_map[dx_2d.dtype],
            dtype_map[weight.dtype],
            False,
            dtype_map[dres_2d.dtype] if dres_2d is not None else None,
            dtype_map[dres_out_2d.dtype] if dres_out_2d is not None else None,
            dw_partial is not None,
            False,
            T_hint=0,
            is_layernorm=False,
            weight_offset=0.0,
        )
        compiled_bwd(
            x_2d,
            weight,
            dout_2d,
            dres_out_2d,
            rstd,
            None,
            dx_2d,
            dw_partial,
            dres_2d,
            None,
            sm_count,
        )

        dw = (
            _write_norm_grad(dw_partial.sum(dim=0), weight.dtype, ctx.norm_grad_buf, ctx.overwrite_norm_grad)
            if dw_partial is not None
            else None
        )

        dx_shaped = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        if ctx.has_residual and ctx.needs_input_grad[2]:
            dres_shaped = (dres_2d if dres_2d is not None else dx_2d).reshape(ctx.orig_shape)
        else:
            dres_shaped = None
        return dx_shaped, dw, dres_shaped, None, None, None


class _EagerResidualRMSNorm(torch.autograd.Function):
    """Exact fp32-accumulation fallback matching ``QuackResidualRMSNorm`` on CPU or without QuACK."""

    @staticmethod
    def forward(
        ctx,
        delta: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor | None,
        eps: float,
        norm_grad_buf: torch.Tensor | None,
        overwrite_norm_grad: bool,
    ):
        hidden = (residual.float() + delta.float()).to(delta.dtype) if residual is not None else delta
        hidden_f = hidden.float()
        rstd = torch.rsqrt(hidden_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (hidden_f * rstd * weight.float()).to(delta.dtype)
        ctx.save_for_backward(hidden, weight, rstd)
        ctx.has_residual = residual is not None
        ctx.norm_grad_buf = norm_grad_buf
        ctx.overwrite_norm_grad = overwrite_norm_grad
        if residual is not None:
            return out, hidden
        return out

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        hidden, weight, rstd = ctx.saved_tensors
        dout = grad_outputs[0]
        dout_f = torch.zeros_like(hidden, dtype=torch.float32) if dout is None else dout.float()
        h_f = hidden.float()
        w_f = weight.float()

        y_hat = h_f * rstd
        dout_w = dout_f * w_f
        c = (dout_w * y_hat).mean(dim=-1, keepdim=True)
        dx_f = rstd * (dout_w - y_hat * c)

        if ctx.has_residual and len(grad_outputs) > 1 and grad_outputs[1] is not None:
            dx_f = dx_f + grad_outputs[1].float()

        dx = dx_f.to(hidden.dtype)
        dw: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(hidden.ndim - 1))
            dw_fp32 = (dout_f * y_hat).sum(dim=reduce_dims)
            dw = _write_norm_grad(dw_fp32, weight.dtype, ctx.norm_grad_buf, ctx.overwrite_norm_grad)

        dx_out = dx if ctx.needs_input_grad[0] else None
        dres_out = dx if (ctx.has_residual and ctx.needs_input_grad[2]) else None
        return dx_out, dw, dres_out, None, None, None


def quack_residual_rmsnorm(
    delta: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_grad_buf: torch.Tensor | None = None,
    *,
    overwrite_norm_grad: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused residual-add + RMSNorm using QuACK CuTe-DSL on CUDA with automatic eager fallback.

    Returns ``normed`` when ``residual is None`` (Layer 0 input norm) and ``(normed, new_residual)`` when
    ``residual`` is provided (prenorm semantics with non-mutating ``new_residual = residual + delta``).
    """
    if delta.is_cuda and quack_rmsnorm_available(delta.device):
        return QuackResidualRMSNorm.apply(delta, weight, residual, eps, norm_grad_buf, overwrite_norm_grad)
    return _EagerResidualRMSNorm.apply(delta, weight, residual, eps, norm_grad_buf, overwrite_norm_grad)


def warm_quack_rmsnorm(
    hidden_size: int,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    *,
    eps: float = 1e-6,
) -> bool:
    """Compile all 4 QuACK RMSNorm ``.o`` variants (plain + residual, fwd + bwd with ``T_hint=0``) up front."""
    dev = torch.device(device)
    if not quack_rmsnorm_available(dev):
        return False

    dummy_rows = 16
    delta = torch.randn((dummy_rows, hidden_size), device=dev, dtype=dtype, requires_grad=True)
    residual = torch.randn((dummy_rows, hidden_size), device=dev, dtype=dtype, requires_grad=True)
    weight = torch.ones((hidden_size,), device=dev, dtype=dtype, requires_grad=True)

    # Variant 1 & 3: plain RMSNorm fwd + bwd (Layer 0 input_layernorm).
    out_plain = QuackResidualRMSNorm.apply(delta, weight, None, eps, None, True)
    out_plain.sum().backward()

    # Variant 2 & 4: fused residual+RMSNorm fwd + bwd with dresidual_out aliasing (other 72 boundaries).
    delta2 = delta.detach().clone().requires_grad_(True)
    res2 = residual.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(True)
    out_res, new_res = QuackResidualRMSNorm.apply(delta2, w2, res2, eps, None, True)
    (out_res.sum() + new_res.sum()).backward()
    return True
