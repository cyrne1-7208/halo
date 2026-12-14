"""Fused SwiGLU gated MLP powered by QuACK CuTe-DSL ``concat_layout`` GEMMs (OPT-31, SM90/SM100).

Fuses gate+up GEMM + SwiGLU forward without saving ``postact`` (-2.8 GiB VRAM), recomputes ``postact``
inside ``gemm_dgated`` backward, pins ``tuned=False``, disables SM90 dynamic scheduler, and hooks into
``GradArena`` ``dw_stream`` overlap and OPT-27 L2-hot grad norms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from halo.kernels.direct_grad_linear import GradArena

_quack_mlp_probed: bool = False
_quack_mlp_ops: tuple[Any, Any, Any, Any] | None = None


def _load_quack_mlp_ops() -> tuple[Any, Any, Any, Any] | None:
    global _quack_mlp_probed, _quack_mlp_ops
    if _quack_mlp_probed:
        return _quack_mlp_ops
    _quack_mlp_probed = True
    try:
        from quack.gemm_interface import (  # noqa: PLC0415
            gemm,
            gemm_add_inplace,
            gemm_dgated,
            gemm_gated,
        )
    except Exception:
        _quack_mlp_ops = None
        return None
    _quack_mlp_ops = (gemm, gemm_add_inplace, gemm_gated, gemm_dgated)
    return _quack_mlp_ops


def _dynamic_scheduler_for(device: torch.device) -> bool:
    """Enable CLC dynamic scheduler on SM100+ only; SM90 allocates a semaphore incompatible with CUDA Graphs."""
    return torch.cuda.get_device_capability(device)[0] >= 10


def quack_mlp_available(device: torch.device | str | None = None) -> bool:
    """Return True when QuACK gated MLP GEMMs can run on ``device`` (requires CUDA SM90+ and quack)."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    if torch.cuda.get_device_capability(dev)[0] < 9:
        return False
    return _load_quack_mlp_ops() is not None


class QuackGatedMLPFunction(torch.autograd.Function):
    """SwiGLU MLP using QuACK ``gemm_gated`` / ``gemm_dgated`` with contiguous ``[W_gate; W_up]`` halves."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        w_down: torch.Tensor,
        grad_buf_gu: torch.Tensor | None,
        grad_buf_down: torch.Tensor | None,
        arena: GradArena | None,
        layer_idx: int,
        slot_gu: int,
        slot_down: int,
        overwrite: bool | None,
    ) -> torch.Tensor:
        ops = _load_quack_mlp_ops()
        if ops is None:
            raise RuntimeError("QuackGatedMLPFunction requires quack-kernels on CUDA SM90+")
        _, _, gemm_gated, _ = ops

        batch_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        need_bwd = any(ctx.needs_input_grad[:3])
        dyn_sched = _dynamic_scheduler_for(x_2d.device)

        with torch.amp.autocast("cuda", enabled=False):
            preact, postact = gemm_gated(
                x_2d,
                w_gu.t(),
                activation="swiglu",
                store_preact=need_bwd,
                concat_layout=("B",),
                dynamic_scheduler=dyn_sched,
                tuned=False,
            )
            out = torch.mm(postact, w_down.t())

        # Save only (x_2d, w_gu, w_down, preact); postact is recomputed inside gemm_dgated.
        ctx.save_for_backward(x_2d, w_gu, w_down, preact)
        ctx.batch_shape = batch_shape
        ctx.grad_buf_gu = grad_buf_gu
        ctx.grad_buf_down = grad_buf_down
        ctx.arena = arena
        ctx.layer_idx = layer_idx
        ctx.slot_gu = slot_gu
        ctx.slot_down = slot_down
        ctx.overwrite = overwrite
        return out.reshape(*batch_shape, out.shape[-1])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        ops = _load_quack_mlp_ops()
        if ops is None:
            raise RuntimeError("QuackGatedMLPFunction backward requires quack-kernels on CUDA SM90+")
        quack_gemm, quack_gemm_add_inplace, _, gemm_dgated = ops

        x_2d, w_gu, w_down, preact = ctx.saved_tensors
        dy_2d = dy.reshape(-1, dy.shape[-1])
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        need_dx, need_w_gu, need_w_down = ctx.needs_input_grad[:3]
        dyn_sched = _dynamic_scheduler_for(x_2d.device)
        arena: GradArena | None = ctx.arena
        use_overwrite = (
            ctx.overwrite if ctx.overwrite is not None else (arena.overwrite if arena is not None else True)
        )

        with torch.amp.autocast("cuda", enabled=False):
            if need_dx or need_w_gu:
                dpreact, postact = gemm_dgated(
                    dy_2d,
                    w_down,
                    preact,
                    activation="swiglu",
                    dynamic_scheduler=dyn_sched,
                    tuned=False,
                )
            elif need_w_down:
                dpreact = None
                postact = (F.silu(preact[..., ::2].float()) * preact[..., 1::2].float()).to(preact.dtype)
            else:
                dpreact, postact = None, None

            dx = (
                quack_gemm(
                    dpreact,
                    w_gu,
                    concat_layout=("B",),
                    dynamic_scheduler=dyn_sched,
                    tuned=False,
                ).reshape(*ctx.batch_shape, -1)
                if need_dx
                else None
            )

            ret_dw_down: torch.Tensor | None = None
            if need_w_down:
                grad_buf_down: torch.Tensor | None = ctx.grad_buf_down
                if grad_buf_down is not None:

                    def _write_dw_down() -> None:
                        if use_overwrite:
                            torch.mm(dy_2d.t(), postact, out=grad_buf_down)
                        else:
                            torch.addmm(grad_buf_down, dy_2d.t(), postact, out=grad_buf_down)

                    if arena is not None:
                        arena.enqueue_dw(
                            _write_dw_down,
                            (dy_2d, postact),
                            ctx.layer_idx,
                            ctx.slot_down,
                            grad_buf_down,
                        )
                    else:
                        _write_dw_down()
                else:
                    ret_dw_down = torch.mm(dy_2d.t(), postact)

            ret_dw_gu: torch.Tensor | None = None
            if need_w_gu:
                grad_buf_gu: torch.Tensor | None = ctx.grad_buf_gu
                if grad_buf_gu is not None:

                    def _write_dw_gu() -> None:
                        if use_overwrite:
                            quack_gemm(
                                dpreact.t(),
                                x_2d,
                                out=grad_buf_gu,
                                concat_layout=("out",),
                                dynamic_scheduler=dyn_sched,
                                tuned=False,
                            )
                        else:
                            quack_gemm_add_inplace(
                                dpreact.t(),
                                x_2d,
                                grad_buf_gu,
                                concat_layout=("C", "out"),
                                dynamic_scheduler=dyn_sched,
                                tuned=False,
                            )

                    if arena is not None:
                        arena.enqueue_dw(
                            _write_dw_gu,
                            (dpreact, x_2d),
                            ctx.layer_idx,
                            ctx.slot_gu,
                            grad_buf_gu,
                        )
                    else:
                        _write_dw_gu()
                else:
                    ret_dw_gu = quack_gemm(
                        dpreact.t(),
                        x_2d,
                        out_dtype=w_gu.dtype,
                        concat_layout=("out",),
                        dynamic_scheduler=dyn_sched,
                        tuned=False,
                    )

        return dx, ret_dw_gu, ret_dw_down, None, None, None, None, None, None, None


class _EagerGatedMLPFunction(torch.autograd.Function):
    """PyTorch fallback with identical ``[W_gate; W_up]`` layout and ``GradArena`` direct-grad semantics."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        w_down: torch.Tensor,
        grad_buf_gu: torch.Tensor | None,
        grad_buf_down: torch.Tensor | None,
        arena: GradArena | None,
        layer_idx: int,
        slot_gu: int,
        slot_down: int,
        overwrite: bool | None,
    ) -> torch.Tensor:
        batch_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        gu = torch.mm(x_2d, w_gu.t())
        gate, up = gu.chunk(2, dim=-1)
        postact = (F.silu(gate.float()) * up.float()).to(x_2d.dtype)
        out = torch.mm(postact, w_down.t())
        ctx.save_for_backward(x_2d, w_gu, w_down, gu)
        ctx.batch_shape = batch_shape
        ctx.grad_buf_gu = grad_buf_gu
        ctx.grad_buf_down = grad_buf_down
        ctx.arena = arena
        ctx.layer_idx = layer_idx
        ctx.slot_gu = slot_gu
        ctx.slot_down = slot_down
        ctx.overwrite = overwrite
        return out.reshape(*batch_shape, out.shape[-1])

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w_gu, w_down, gu = ctx.saved_tensors
        dy_2d = dy.reshape(-1, dy.shape[-1])
        need_dx, need_w_gu, need_w_down = ctx.needs_input_grad[:3]
        arena: GradArena | None = ctx.arena
        use_overwrite = (
            ctx.overwrite if ctx.overwrite is not None else (arena.overwrite if arena is not None else True)
        )

        gate, up = gu.chunk(2, dim=-1)
        gate_f = gate.float()
        up_f = up.float()
        sig = torch.sigmoid(gate_f)
        silu_gate = gate_f * sig
        postact = (silu_gate * up_f).to(x_2d.dtype)

        if need_dx or need_w_gu:
            dpost = torch.mm(dy_2d, w_down).float()
            dgate = dpost * up_f * sig * (1.0 + gate_f * (1.0 - sig))
            dup = dpost * silu_gate
            dgu = torch.cat((dgate, dup), dim=-1).to(x_2d.dtype)
        else:
            dgu = None

        dx = torch.mm(dgu, w_gu).reshape(*ctx.batch_shape, -1) if need_dx else None

        ret_dw_down: torch.Tensor | None = None
        if need_w_down:
            grad_buf_down: torch.Tensor | None = ctx.grad_buf_down
            if grad_buf_down is not None:

                def _write_dw_down() -> None:
                    if use_overwrite:
                        torch.mm(dy_2d.t(), postact, out=grad_buf_down)
                    else:
                        torch.addmm(grad_buf_down, dy_2d.t(), postact, out=grad_buf_down)

                if arena is not None:
                    arena.enqueue_dw(_write_dw_down, (dy_2d, postact), ctx.layer_idx, ctx.slot_down, grad_buf_down)
                else:
                    _write_dw_down()
            else:
                ret_dw_down = torch.mm(dy_2d.t(), postact)

        ret_dw_gu: torch.Tensor | None = None
        if need_w_gu:
            grad_buf_gu: torch.Tensor | None = ctx.grad_buf_gu
            if grad_buf_gu is not None:

                def _write_dw_gu() -> None:
                    if use_overwrite:
                        torch.mm(dgu.t(), x_2d, out=grad_buf_gu)
                    else:
                        torch.addmm(grad_buf_gu, dgu.t(), x_2d, out=grad_buf_gu)

                if arena is not None:
                    arena.enqueue_dw(_write_dw_gu, (dgu, x_2d), ctx.layer_idx, ctx.slot_gu, grad_buf_gu)
                else:
                    _write_dw_gu()
            else:
                ret_dw_gu = torch.mm(dgu.t(), x_2d)

        return dx, ret_dw_gu, ret_dw_down, None, None, None, None, None, None, None


def quack_gated_mlp(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_down: torch.Tensor,
    grad_buf_gu: torch.Tensor | None = None,
    grad_buf_down: torch.Tensor | None = None,
    arena: GradArena | None = None,
    layer_idx: int = -1,
    slot_gu: int = -1,
    slot_down: int = -1,
    *,
    overwrite: bool | None = None,
) -> torch.Tensor:
    """SwiGLU MLP over contiguous ``w_gu = [W_gate; W_up]`` and ``w_down`` using QuACK on SM90+ with eager fallback."""
    if x.is_cuda and quack_mlp_available(x.device):
        return QuackGatedMLPFunction.apply(
            x,
            w_gu,
            w_down,
            grad_buf_gu,
            grad_buf_down,
            arena,
            layer_idx,
            slot_gu,
            slot_down,
            overwrite,
        )
    return _EagerGatedMLPFunction.apply(
        x,
        w_gu,
        w_down,
        grad_buf_gu,
        grad_buf_down,
        arena,
        layer_idx,
        slot_gu,
        slot_down,
        overwrite,
    )


def warm_quack_mlp(
    hidden_size: int,
    intermediate_size: int,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Compile the 4 QuACK SwiGLU MLP ``.o`` kernels (``gemm_gated``, ``gemm_dgated``, ``dx``, ``dW_gu``) up front."""
    dev = torch.device(device)
    if not quack_mlp_available(dev):
        return False

    dummy_rows = 64
    x = torch.randn((dummy_rows, hidden_size), device=dev, dtype=dtype, requires_grad=True)
    w_gu = torch.randn((2 * intermediate_size, hidden_size), device=dev, dtype=dtype, requires_grad=True)
    w_down = torch.randn((hidden_size, intermediate_size), device=dev, dtype=dtype, requires_grad=True)
    grad_buf_gu = torch.empty_like(w_gu)
    grad_buf_down = torch.empty_like(w_down)

    out = QuackGatedMLPFunction.apply(x, w_gu, w_down, grad_buf_gu, grad_buf_down, None, -1, -1, -1, True)
    out.sum().backward()
    return True
