"""Contiguous bf16 gradient arena with direct linear dW writes, side-stream overlap, and L2-hot grad norms.

Implements the OPT-16 arena, OPT-26 dw_stream 2-layer lifetime ring fence, OPT-27 incremental per-slot L2
squared-norm reduction, and OPT-02 v2 two-tensor arena norm fallback.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_ALIGN_ELEMENTS = 128
_L2_NORM_BLOCK = 4096
_L2_NORM_MAX_BLOCKS = 256


@triton.jit(do_not_specialize=["numel"])
def _l2_sq_slot_kernel(
    grad_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    acc = tl.zeros((), dtype=tl.float32)
    base = pid * BLOCK
    step = grid * BLOCK
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    while base < numel:
        off = base + lanes
        mask = off < numel
        if EVICT_FIRST:
            x = tl.load(grad_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(grad_ptr + off, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=0)
        base += step
    tl.atomic_add(out_ptr, acc)


def compute_arena_layout(
    params: Sequence[torch.nn.Parameter | torch.Tensor],
    alignment: int = _ALIGN_ELEMENTS,
) -> tuple[int, list[tuple[int, int]]]:
    """Compute contiguous offsets for ``params`` with zero padding when every ``numel % alignment == 0``.

    Parameters whose ``numel`` is not divisible by ``alignment`` are followed by a zero-initialized gap up to
    the next ``alignment``-element boundary so subsequent buffers stay aligned while padding contributes ``0.0``
    to L2 norms.
    """
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    offset = 0
    slices: list[tuple[int, int]] = []
    for param in params:
        numel = param.numel()
        start = offset
        end = start + numel
        slices.append((start, end))
        offset = end if numel % alignment == 0 else ((end + alignment - 1) // alignment) * alignment
    return offset, slices


def launch_l2_sq_slot(
    grad_buf: torch.Tensor,
    slot_ptr: torch.Tensor,
    *,
    evict_first: bool = True,
) -> None:
    """Accumulate the fp32 squared L2 norm of ``grad_buf`` into the 1-element fp32 tensor ``slot_ptr``."""
    numel = grad_buf.numel()
    if numel == 0:
        return
    if not grad_buf.is_cuda:
        slot_ptr.add_(torch.linalg.vector_norm(grad_buf, dtype=torch.float32).square())
        return
    buf = grad_buf if grad_buf.is_contiguous() else grad_buf.contiguous()
    blocks = min(_L2_NORM_MAX_BLOCKS, max(1, (numel + _L2_NORM_BLOCK - 1) // _L2_NORM_BLOCK))
    _l2_sq_slot_kernel[(blocks,)](
        buf,
        slot_ptr,
        numel,
        BLOCK=_L2_NORM_BLOCK,
        EVICT_FIRST=evict_first,
        num_warps=8,
    )


class GradArena:
    """Contiguous gradient arena managing OPT-16 direct views, OPT-26 dw_stream overlap, and OPT-27/OPT-02 norms."""

    def __init__(
        self,
        linear_params: Sequence[torch.nn.Parameter],
        norm_params: Sequence[torch.nn.Parameter] = (),
        *,
        lm_head_param: torch.nn.Parameter | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        alignment: int = _ALIGN_ELEMENTS,
        overwrite: bool = True,
        overlap_enabled: bool = False,
        use_l2_norm: bool = False,
        ring_depth: int = 2,
    ) -> None:
        if ring_depth < 1:
            raise ValueError(f"ring_depth must be >= 1, got {ring_depth}")

        ordered_linear = list(linear_params)
        if lm_head_param is not None and all(p is not lm_head_param for p in ordered_linear):
            ordered_linear.append(lm_head_param)
        ordered_norm = list(norm_params)

        if device is None:
            first_param = ordered_linear[0] if ordered_linear else (ordered_norm[0] if ordered_norm else None)
            resolved_device = first_param.device if first_param is not None else torch.device("cpu")
        else:
            resolved_device = torch.device(device)

        self.device = resolved_device
        self.dtype = dtype
        self.alignment = alignment
        self.overwrite = overwrite
        self.overlap_enabled = overlap_enabled
        self.use_l2_norm = use_l2_norm
        self.ring_depth = ring_depth

        self._linear_params: list[torch.nn.Parameter] = ordered_linear
        self._norm_params: list[torch.nn.Parameter] = ordered_norm

        lin_total, lin_slices = compute_arena_layout(ordered_linear, alignment=alignment)
        norm_total, norm_slices = compute_arena_layout(ordered_norm, alignment=alignment)

        self.linear_arena = torch.zeros(lin_total, dtype=dtype, device=resolved_device)
        self.norm_arena = torch.zeros(norm_total, dtype=dtype, device=resolved_device)

        self.linear_slices: list[tuple[int, int]] = lin_slices
        self.norm_slices: list[tuple[int, int]] = norm_slices
        self.linear_bufs: dict[int, torch.Tensor] = {}
        self.linear_slots: dict[int, int] = {}
        self.norm_bufs: dict[int, torch.Tensor] = {}

        for idx, (param, (start, end)) in enumerate(zip(ordered_linear, lin_slices, strict=True)):
            view = self.linear_arena[start:end].view_as(param)
            self.linear_bufs[id(param)] = view
            self.linear_slots[id(param)] = idx

        for param, (start, end) in zip(ordered_norm, norm_slices, strict=True):
            view = self.norm_arena[start:end].view_as(param)
            self.norm_bufs[id(param)] = view

        self.lm_head_param = lm_head_param
        self.lm_head_buf: torch.Tensor | None = (
            self.linear_bufs[id(lm_head_param)] if lm_head_param is not None else None
        )
        self.lm_head_slot_idx: int = self.linear_slots[id(lm_head_param)] if lm_head_param is not None else -1

        self.n_linear_slots = len(ordered_linear)
        self._lm_head_norm_slot = self.n_linear_slots
        self._norm_arena_norm_slot = self.n_linear_slots + 1
        self.norm_sq_buf = torch.zeros(self.n_linear_slots + 2, dtype=torch.float32, device=resolved_device)

        self.dw_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=resolved_device) if resolved_device.type == "cuda" else None
        )
        self._live_ring: deque[tuple[Any, list[torch.Tensor]]] = deque()
        self._cur_layer: int = -1
        self._cur_layer_holds: list[torch.Tensor] = []
        self._lm_head_dw_event: Any = None
        self._lm_head_holds: list[torch.Tensor] = []
        self._ring_events_recorded: int = 0
        self._ring_events_waited: int = 0

        self.bind_grads()

    def bind_grads(self) -> None:
        """Bind each registered parameter's ``.grad`` to its exact view inside the arena."""
        for param in self._linear_params:
            param.grad = self.linear_bufs[id(param)]
        for param in self._norm_params:
            param.grad = self.norm_bufs[id(param)]

    def grad_buf_for(self, param: torch.nn.Parameter) -> torch.Tensor:
        """Return the contiguous arena slice view bound to ``param``."""
        key = id(param)
        if key in self.linear_bufs:
            return self.linear_bufs[key]
        if key in self.norm_bufs:
            return self.norm_bufs[key]
        raise KeyError("parameter is not registered in this GradArena")

    def slot_for(self, param: torch.nn.Parameter) -> int:
        """Return the OPT-27 ``norm_sq_buf`` slot index for a registered linear parameter."""
        key = id(param)
        if key not in self.linear_slots:
            raise KeyError("parameter is not a registered linear parameter in this GradArena")
        return self.linear_slots[key]

    @property
    def live_ring_len(self) -> int:
        """Number of completed layer slots currently retained in the OPT-26 lifetime ring."""
        return len(self._live_ring)

    @property
    def current_layer(self) -> int:
        """Layer index currently accumulating hold tensors before its ring slot closes."""
        return self._cur_layer

    @property
    def pending_hold_count(self) -> int:
        """Total number of tensors currently kept alive across the open layer and live ring."""
        return len(self._cur_layer_holds) + sum(len(holds) for _, holds in self._live_ring)

    @property
    def lm_head_pending(self) -> bool:
        """Whether an overlapped lm_head dW event has been recorded and not yet waited."""
        return self._lm_head_dw_event is not None

    def zero_step_scratch(self, zero_linear: bool = False) -> None:
        """Zero per-step scratch buffers (``norm_arena``, ``norm_sq_buf``, and optionally ``linear_arena``)."""
        if self.norm_arena.numel() > 0:
            self.norm_arena.zero_()
        self.norm_sq_buf.zero_()
        if zero_linear and self.linear_arena.numel() > 0:
            self.linear_arena.zero_()

    def _record_dw_event(self) -> Any:
        self._ring_events_recorded += 1
        if self.dw_stream is not None:
            event = torch.cuda.Event()
            event.record(self.dw_stream)
            return event
        return self._ring_events_recorded

    def _wait_on_current_stream(self, event: Any) -> None:
        self._ring_events_waited += 1
        if self.dw_stream is not None and isinstance(event, torch.cuda.Event):
            torch.cuda.current_stream(self.device).wait_event(event)

    def _close_current_layer_slot(self) -> None:
        event = self._record_dw_event()
        self._live_ring.append((event, self._cur_layer_holds))
        self._cur_layer_holds = []
        while len(self._live_ring) > self.ring_depth:
            old_event, _ = self._live_ring.popleft()
            self._wait_on_current_stream(old_event)

    def begin_backward(self) -> None:
        """Reset OPT-26 ring-fence state at the start of a backward pass."""
        self._live_ring.clear()
        self._cur_layer = -1
        self._cur_layer_holds = []
        self._lm_head_dw_event = None
        self._lm_head_holds = []
        self._ring_events_recorded = 0
        self._ring_events_waited = 0

    def finish_layer_if_needed(self, layer_idx: int) -> None:
        """Close the previous layer's ring slot when backward transitions to ``layer_idx``."""
        if not self.overlap_enabled:
            return
        if self._cur_layer != -1 and self._cur_layer != layer_idx:
            self._close_current_layer_slot()
        self._cur_layer = layer_idx

    def enqueue_dw(
        self,
        fn: Callable[[], None],
        hold_tensors: Sequence[torch.Tensor],
        layer_idx: int,
        slot_idx: int,
        grad_buf: torch.Tensor,
    ) -> None:
        """Run a direct ``dW`` write and optional OPT-27 L2-hot norm, overlapping on ``dw_stream`` when enabled.

        ``hold_tensors`` must include every transient input tensor read by ``fn`` (for example both
        ``(dy_2d, x_2d)`` for linear layers, or ``(dy_2d, postact, dpreact, x_2d)`` for gated MLP) so PyTorch
        autograd cannot recycle their storage on ``main_stream`` before ``dw_stream`` completes.
        """
        self.finish_layer_if_needed(layer_idx)
        run_l2 = self.use_l2_norm and self.overwrite and 0 <= slot_idx < self.n_linear_slots
        if self.overlap_enabled and self.dw_stream is not None:
            ev_ready = torch.cuda.Event()
            ev_ready.record(torch.cuda.current_stream(self.device))
            self._cur_layer_holds.extend(hold_tensors)
            with torch.cuda.stream(self.dw_stream):
                self.dw_stream.wait_event(ev_ready)
                fn()
                if run_l2:
                    launch_l2_sq_slot(grad_buf, self.norm_sq_buf[slot_idx : slot_idx + 1])
            return

        if self.overlap_enabled:
            self._cur_layer_holds.extend(hold_tensors)
        fn()
        if run_l2:
            launch_l2_sq_slot(grad_buf, self.norm_sq_buf[slot_idx : slot_idx + 1])

    def end_backward(self) -> None:
        """Fence all remaining ``dw_stream`` events onto the current stream and release held tensors."""
        if self.overlap_enabled:
            if self._cur_layer_holds or self._cur_layer != -1:
                self._close_current_layer_slot()
            while self._live_ring:
                old_event, _ = self._live_ring.popleft()
                self._wait_on_current_stream(old_event)
        self._cur_layer = -1
        self._cur_layer_holds = []
        self.wait_lm_head_dw_event()

    def record_lm_head_dw_event(self, hold_tensors: Sequence[torch.Tensor] = ()) -> None:
        """Record completion of an overlapped ``lm_head`` dW write on ``dw_stream`` and pin its inputs."""
        self._lm_head_holds = list(hold_tensors)
        if self.dw_stream is not None:
            event = torch.cuda.Event()
            event.record(self.dw_stream)
            self._lm_head_dw_event = event
        else:
            self._lm_head_dw_event = True

    def wait_lm_head_dw_event(self) -> None:
        """Wait on the current stream for any pending overlapped ``lm_head`` dW write before tied embed adds."""
        event = self._lm_head_dw_event
        if event is None:
            return
        if self.dw_stream is not None and isinstance(event, torch.cuda.Event):
            torch.cuda.current_stream(self.device).wait_event(event)
        self._lm_head_dw_event = None
        self._lm_head_holds.clear()

    def arena_total_norm_sq(self, fallback_grads: Sequence[torch.Tensor | None] = ()) -> torch.Tensor:
        """OPT-02 v2 fallback: two-tensor squared L2 norm over ``linear_arena`` and ``norm_arena``."""
        total = torch.zeros((), dtype=torch.float32, device=self.device)
        if self.linear_arena.numel() > 0:
            total = total + torch.linalg.vector_norm(self.linear_arena, dtype=torch.float32).square()
        if self.norm_arena.numel() > 0:
            total = total + torch.linalg.vector_norm(self.norm_arena, dtype=torch.float32).square()
        for grad in fallback_grads:
            if grad is not None:
                total = total + torch.linalg.vector_norm(grad, dtype=torch.float32).square()
        return total

    def finalize_total_norm_sq(
        self,
        lm_head_slot_buf: torch.Tensor | None = None,
        fallback_grads: Sequence[torch.Tensor | None] = (),
    ) -> torch.Tensor:
        """OPT-27 finalizer: reduce ``lm_head`` (post tied-embed) and ``norm_arena``, then sum ``norm_sq_buf``.

        Falls back to :meth:`arena_total_norm_sq` when incremental L2 norm is inactive or ``overwrite`` is False.
        """
        if not (self.use_l2_norm and self.overwrite):
            extra = list(fallback_grads)
            if lm_head_slot_buf is not None and lm_head_slot_buf is not self.lm_head_buf:
                extra.append(lm_head_slot_buf)
            return self.arena_total_norm_sq(extra)

        lm_slot = self._lm_head_norm_slot
        norm_slot = self._norm_arena_norm_slot
        self.norm_sq_buf[lm_slot : norm_slot + 1].zero_()

        lm_buf = self.lm_head_buf if lm_head_slot_buf is None else lm_head_slot_buf
        if lm_buf is not None and lm_buf.numel() > 0:
            launch_l2_sq_slot(lm_buf, self.norm_sq_buf[lm_slot : lm_slot + 1])
        if self.norm_arena.numel() > 0:
            launch_l2_sq_slot(self.norm_arena, self.norm_sq_buf[norm_slot : norm_slot + 1])

        total = self.norm_sq_buf.sum()
        for grad in fallback_grads:
            if grad is not None:
                total = total + torch.linalg.vector_norm(grad, dtype=torch.float32).square()
        return total


class _DirectSharedLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        grad_buf: torch.Tensor,
        arena: GradArena | None,
        layer_idx: int,
        slot_idx: int,
        overwrite: bool | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.grad_buf = grad_buf
        ctx.arena = arena
        ctx.layer_idx = layer_idx
        ctx.slot_idx = slot_idx
        ctx.overwrite = overwrite
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight = ctx.saved_tensors
        dy_2d = dy.reshape(-1, dy.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        dx = torch.mm(dy_2d, weight).view_as(x) if ctx.needs_input_grad[0] else None

        if ctx.needs_input_grad[1]:
            arena: GradArena | None = ctx.arena
            grad_buf: torch.Tensor = ctx.grad_buf
            use_overwrite = (
                ctx.overwrite if ctx.overwrite is not None else (arena.overwrite if arena is not None else True)
            )

            def _write_dw() -> None:
                if use_overwrite:
                    torch.mm(dy_2d.t(), x_2d, out=grad_buf)
                else:
                    torch.addmm(grad_buf, dy_2d.t(), x_2d, out=grad_buf)

            if arena is not None:
                arena.enqueue_dw(_write_dw, (dy_2d, x_2d), ctx.layer_idx, ctx.slot_idx, grad_buf)
            else:
                _write_dw()

        return dx, None, None, None, None, None, None


def direct_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_buf: torch.Tensor,
    arena: GradArena | None = None,
    layer_idx: int = -1,
    slot_idx: int = -1,
    *,
    overwrite: bool | None = None,
) -> torch.Tensor:
    """Linear projection whose backward writes ``dW`` directly into ``grad_buf`` inside ``arena``."""
    if not torch.is_grad_enabled() or (not x.requires_grad and not weight.requires_grad):
        return F.linear(x, weight)
    return _DirectSharedLinear.apply(x, weight, grad_buf, arena, layer_idx, slot_idx, overwrite)
