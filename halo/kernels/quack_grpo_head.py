"""Full-head GRPO log-probability kernels: OPT-10 v2 Triton, OPT-29 SM100 QuACK CE fwd, and OPT-34 SM90 scaled-exp.

Includes the ``plain_head_eligible`` VRAM/feature guard, static ``FullHeadGraph2Workspace`` for CUDA Graph 2,
and both Round 6 OPT-34 safety guards (Zero-NaN pad isolation and GRPO fwd/bwd split with single-chunk bf16 dW).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from halo.kernels.direct_grad_linear import GradArena

_LN2 = tl.constexpr(math.log(2.0))
_SCALED_EXP_ALIGN = 128
_DEFAULT_MAX_LOGITS_BYTES = 8 << 30
_LSE_FWD_BLOCK_V = 2048
_DLOGITS_BWD_BLOCK_V = 1024

_quack_ce_probed: bool = False
_quack_ce_fwd_out: Any = None
_quack_lce_probed: bool = False
_quack_lce_ops: tuple[Any, ...] | None = None


def _load_quack_ce_fwd() -> Any:
    global _quack_ce_probed, _quack_ce_fwd_out
    if _quack_ce_probed:
        return _quack_ce_fwd_out
    _quack_ce_probed = True
    try:
        from quack.cross_entropy import cross_entropy_fwd_out  # noqa: PLC0415
    except Exception:
        _quack_ce_fwd_out = None
        return None
    _quack_ce_fwd_out = cross_entropy_fwd_out
    return _quack_ce_fwd_out


def _load_quack_scaled_exp_ops() -> tuple[Any, ...] | None:
    global _quack_lce_probed, _quack_lce_ops
    if _quack_lce_probed:
        return _quack_lce_ops
    _quack_lce_probed = True
    try:
        from quack.epilogue.library import identity_epi  # noqa: PLC0415
        from quack.epilogue.scaled_exp import scaled_exp_target_epi  # noqa: PLC0415
        from quack.linear_cross_entropy import (  # noqa: PLC0415
            _lce_dw_scale,
            _lce_dx_scale,
            _lce_glue_strip,
            _lce_vscale_epi,
            _pick_tile_n1,
        )
        from quack.operand_transform.host import transform_a_operand  # noqa: PLC0415
    except Exception:
        _quack_lce_ops = None
        return None
    _quack_lce_ops = (
        scaled_exp_target_epi,
        identity_epi,
        transform_a_operand,
        _lce_dx_scale,
        _lce_dw_scale,
        _lce_vscale_epi,
        _lce_glue_strip,
        _pick_tile_n1,
    )
    return _quack_lce_ops


def scaled_exp_padded_rows(n_rows: int, align: int = _SCALED_EXP_ALIGN) -> int:
    """Round ``n_rows`` up to a multiple of ``align`` (128) for SM90 OPT-34 pad isolation."""
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    if n_rows <= 0:
        return 0
    return ((n_rows + align - 1) // align) * align


def estimate_full_head_peak_bytes(
    n_rows: int,
    vocab_size: int,
    *,
    scaled_exp: bool = False,
) -> int:
    """Estimate peak transient logit-buffer bytes for full-head forward+backward."""
    if n_rows <= 0 or vocab_size <= 0:
        return 0
    if scaled_exp:
        return scaled_exp_padded_rows(n_rows) * vocab_size * 2
    # OPT-10 v2 / OPT-29: fp32 logits (4 B) + bf16 dlogits (2 B) overlap during backward kernel.
    return n_rows * vocab_size * 6


def _default_logits_budget_bytes(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(device).total_memory
        return min(_DEFAULT_MAX_LOGITS_BYTES, max(1 << 30, total // 12))
    return _DEFAULT_MAX_LOGITS_BYTES


def plain_head_eligible(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    temperature: float = 1.0,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    low_rank: Sequence[object] = (),
    max_logits_bytes: int | None = None,
    scaled_exp: bool = False,
    require_cuda: bool = True,
) -> bool:
    """Return True iff the plain full-head fast path can replace the chunked head without semantic loss."""
    if require_cuda and not (hidden.is_cuda and weight.is_cuda and targets.is_cuda):
        return False
    if hidden.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != hidden.dtype:
        return False
    if bias is not None or softcap is not None:
        return False
    if logit_scale is not None and logit_scale != 1.0:
        return False
    if temperature != 1.0 or compute_entropy or len(low_rank) > 0:
        return False
    if targets.ndim != 1 or hidden.ndim < 2 or weight.ndim != 2:
        return False
    hidden_size = hidden.shape[-1]
    if weight.shape[1] != hidden_size or hidden_size == 0:
        return False
    n_rows = hidden.numel() // hidden_size
    if n_rows <= 0 or targets.shape[0] != n_rows:
        return False
    vocab_size = weight.shape[0]
    budget = _default_logits_budget_bytes(hidden.device) if max_logits_bytes is None else max_logits_bytes
    if estimate_full_head_peak_bytes(n_rows, vocab_size, scaled_exp=scaled_exp) > budget:
        return False
    return not (
        scaled_exp and (hidden.dtype != torch.bfloat16 or vocab_size % _SCALED_EXP_ALIGN != 0 or hidden_size % 8 != 0)
    )


def quack_ce_fwd_available(device: torch.device | str | None = None) -> bool:
    """Return True when OPT-29 QuACK ``cross_entropy_fwd_out`` should run (SM100+ Blackwell only)."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    if torch.cuda.get_device_capability(dev) < (10, 0):
        return False
    return _load_quack_ce_fwd() is not None


def quack_scaled_exp_available(
    device: torch.device | str | None = None,
    vocab_size: int | None = None,
    hidden_size: int | None = None,
) -> bool:
    """Return True when OPT-34 QuACK scaled-exp GRPO head can run (SM90 Hopper only + shape/symbol checks)."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    if torch.cuda.get_device_capability(dev) != (9, 0):
        return False
    ops = _load_quack_scaled_exp_ops()
    if ops is None:
        return False
    pick_tile_n1 = ops[7]
    if vocab_size is not None and (vocab_size % _SCALED_EXP_ALIGN != 0 or pick_tile_n1(vocab_size) is None):
        return False
    return not (hidden_size is not None and hidden_size % 8 != 0)


@triton.jit(do_not_specialize=["n_rows"])
def _lse_gather_fwd_kernel(
    logits_ptr,
    target_ptr,
    logz_ptr,
    logps_ptr,
    n_rows,
    vocab_size,
    stride_row,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    base = logits_ptr + row.to(tl.int64) * stride_row
    tgt = tl.load(target_ptr + row)
    m = tl.full([BLOCK_V], -float("inf"), dtype=tl.float32)
    s = tl.zeros([BLOCK_V], dtype=tl.float32)
    lanes = tl.arange(0, BLOCK_V)
    for v0 in range(0, vocab_size, BLOCK_V):
        offs = v0 + lanes
        mask = offs < vocab_size
        z = tl.load(base + offs, mask=mask, other=-float("inf"))
        m_new = tl.maximum(m, z)
        scaled_prev = tl.where(m > -float("inf"), s * tl.exp(m - m_new), 0.0)
        cur = tl.where(mask, tl.exp(z - m_new), 0.0)
        s = scaled_prev + cur
        m = m_new
    mx = tl.max(m, axis=0)
    lz = mx + tl.log(tl.sum(tl.where(m > -float("inf"), s * tl.exp(m - mx), 0.0), axis=0))
    valid_tgt = (tgt >= 0) & (tgt < vocab_size)
    safe_tgt = tl.where(valid_tgt, tgt, 0).to(tl.int64)
    z_t = tl.load(base + safe_tgt)
    tl.store(logz_ptr + row, lz)
    tl.store(logps_ptr + row, tl.where(valid_tgt, z_t - lz, 0.0))


@triton.jit(do_not_specialize=["n_rows"])
def _dlogits_bf16_bwd_kernel(
    logits_ptr,
    target_ptr,
    logz_ptr,
    dlogps_ptr,
    gl_ptr,
    n_rows,
    vocab_size,
    stride_row,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    v_blk = tl.program_id(1)
    if row >= n_rows:
        return
    offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab_size
    row64 = row.to(tl.int64)
    gl_dtype = gl_ptr.dtype.element_ty
    g = tl.load(dlogps_ptr + row)
    if g == 0.0:
        tl.store(gl_ptr + row64 * stride_row + offs, tl.zeros((BLOCK_V,), dtype=gl_dtype), mask=mask)
        return
    lz = tl.load(logz_ptr + row)
    tgt = tl.load(target_ptr + row)
    z = tl.load(logits_ptr + row64 * stride_row + offs, mask=mask, other=-float("inf"))
    d = -g * tl.exp(z - lz)
    d = tl.where(offs == tgt, d + g, d)
    tl.store(gl_ptr + row64 * stride_row + offs, d.to(gl_dtype), mask=mask)


@triton.jit
def _packed_dapo_fwd_bwd_kernel(
    logps_ptr,
    mask_ptr,
    adv_ptr,
    min_logp,
    loss_ptr,
    dlogps_ptr,
    n_bucket: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_C)
    in_b = offs < n_bucket
    lp = tl.load(logps_ptr + offs, mask=in_b, other=0.0)
    m = tl.load(mask_ptr + offs, mask=in_b, other=0.0)
    adv = tl.load(adv_ptr + offs, mask=in_b, other=0.0)
    denom = tl.maximum(tl.sum(m, axis=0), 1.0)
    lp_clamped = tl.maximum(lp, min_logp)
    loss = tl.sum((-lp_clamped * adv) * m, axis=0) / denom
    d_lp = tl.where(lp >= min_logp, (-adv * m) / denom, 0.0)
    tl.store(loss_ptr, loss)
    tl.store(dlogps_ptr + offs, d_lp, mask=in_b)


@triton.jit(do_not_specialize=["n_rows"])
def _lce_grpo_fwd_glue_kernel(
    max_log2_ptr,
    sum_exp_ptr,
    target_ptr,
    zy_ptr,
    kr_ptr,
    lse_ptr,
    logps_ptr,
    n_rows,
    n_tiles,
    ignore_index,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs_t = tl.arange(0, BLOCK_T)
    mt = offs_t < n_tiles
    base_t = row.to(tl.int64) * n_tiles + offs_t
    se = tl.load(sum_exp_ptr + base_t, mask=mt, other=0.0)
    k = tl.load(max_log2_ptr + base_t, mask=mt, other=0.0)
    k_r = tl.max(tl.where(mt, k, -float("inf")), axis=0)
    lse = k_r * _LN2 + tl.log(tl.sum(tl.where(mt, se * tl.exp2(k - k_r), 0.0), axis=0))
    y = tl.load(target_ptr + row)
    valid = (y != ignore_index) & (y >= 0)
    zy = tl.load(zy_ptr + row, mask=valid, other=0.0)
    tl.store(kr_ptr + row, k_r)
    tl.store(lse_ptr + row, lse)
    tl.store(logps_ptr + row, tl.where(valid, zy - lse, 0.0))


@triton.jit(do_not_specialize=["n_rows"])
def _lce_grpo_bwd_glue_row_kernel(
    max_log2_ptr,
    kr_ptr,
    lse_ptr,
    x_ptr,
    target_ptr,
    zy_ptr,
    dlogps_ptr,
    me_ptr,
    v_ptr,
    xs_ptr,
    n_rows,
    n_tiles,
    hidden_size,
    vocab_size,
    stride_xm,
    ignore_index,
    TILE_N1: tl.constexpr,
    WRITE_XS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    y = tl.load(target_ptr + row)
    valid = (y != ignore_index) & (y >= 0) & (y < vocab_size)
    dlp = tl.load(dlogps_ptr + row, mask=valid, other=0.0)
    active = valid & (dlp != 0.0)
    k_r = tl.load(kr_ptr + row)
    lse = tl.load(lse_ptr + row)
    if active:
        ky = tl.load(max_log2_ptr + row.to(tl.int64) * n_tiles + (y // TILE_N1))
        zy = tl.load(zy_ptr + row)
        e_fix = (tl.exp(zy - lse) - 1.0) * tl.exp(lse - ky * _LN2)
        me_dtype = me_ptr.dtype.element_ty
        tl.store(me_ptr + row.to(tl.int64) * vocab_size + y.to(tl.int64), e_fix.to(me_dtype))
    v = tl.where(active, -dlp * tl.exp(k_r * _LN2 - lse), 0.0)
    tl.store(v_ptr + row, v)
    if WRITE_XS:
        vb = v.to(tl.bfloat16).to(tl.float32)
        offs_d = tl.arange(0, BLOCK_D)
        row64 = row.to(tl.int64)
        for d0 in range(0, hidden_size, BLOCK_D):
            md = d0 + offs_d < hidden_size
            xv = tl.load(x_ptr + row64 * stride_xm + d0 + offs_d, mask=md, other=0.0).to(tl.float32)
            tl.store(xs_ptr + row64 * hidden_size + d0 + offs_d, (xv * vb).to(tl.bfloat16), mask=md)


def _dispatch_lm_head_dw(
    gl: torch.Tensor,
    h: torch.Tensor,
    grad_buf_lm_head: torch.Tensor | None,
    arena: GradArena | None,
    use_overwrite: bool,
) -> torch.Tensor | None:
    if grad_buf_lm_head is None:
        return torch.mm(gl.t(), h)

    def _write_dw() -> None:
        if use_overwrite:
            torch.mm(gl.t(), h, out=grad_buf_lm_head)
        else:
            torch.addmm(grad_buf_lm_head, gl.t(), h, out=grad_buf_lm_head)

    if arena is not None and arena.overlap_enabled and arena.dw_stream is not None:
        ev_ready = torch.cuda.Event()
        ev_ready.record(torch.cuda.current_stream(h.device))
        with torch.cuda.stream(arena.dw_stream):
            arena.dw_stream.wait_event(ev_ready)
            _write_dw()
        arena.record_lm_head_dw_event(hold_tensors=(gl, h))
    else:
        _write_dw()
    return None


def _compute_dlogits_bf16(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logz: torch.Tensor,
    dlogps: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    n_rows, vocab_size = logits.shape
    gl = torch.empty((n_rows, vocab_size), device=logits.device, dtype=out_dtype)
    dlogps_f = dlogps.reshape(-1).contiguous().float()
    _dlogits_bf16_bwd_kernel[(n_rows, triton.cdiv(vocab_size, _DLOGITS_BWD_BLOCK_V))](
        logits,
        targets,
        logz,
        dlogps_f,
        gl,
        n_rows,
        vocab_size,
        logits.stride(0),
        BLOCK_V=_DLOGITS_BWD_BLOCK_V,
        num_warps=4,
    )
    return gl


def _finish_full_head_bwd(
    gl: torch.Tensor,
    h: torch.Tensor,
    weight: torch.Tensor,
    *,
    need_dh: bool,
    need_dw: bool,
    grad_buf_lm_head: torch.Tensor | None,
    arena: GradArena | None,
    use_overwrite: bool,
    fp32_dh: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if need_dh:
        dh = torch.mm(gl, weight, out_dtype=torch.float32).to(h.dtype) if fp32_dh else torch.mm(gl, weight)
    else:
        dh = None

    dw = _dispatch_lm_head_dw(gl, h, grad_buf_lm_head, arena, use_overwrite) if need_dw else None
    return dh, dw


class TritonFullHeadLogprobs(torch.autograd.Function):
    """Tier A OPT-10 v2 full-head log-probs: fp32 logits + Triton LSE fwd + single-pass fp32->bf16 bwd."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        grad_buf_lm_head: torch.Tensor | None,
        arena: GradArena | None,
        overwrite: bool | None,
        fp32_dh: bool,
    ) -> torch.Tensor:
        h = hidden.reshape(-1, hidden.shape[-1])
        if h.stride(-1) != 1:
            h = h.contiguous()
        t = targets.reshape(-1).contiguous()
        n_rows = h.shape[0]
        vocab_size = weight.shape[0]

        if h.is_cuda:
            logits = torch.mm(h, weight.t(), out_dtype=torch.float32)
            logz = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
            logps = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
            _lse_gather_fwd_kernel[(n_rows,)](
                logits,
                t,
                logz,
                logps,
                n_rows,
                vocab_size,
                logits.stride(0),
                BLOCK_V=_LSE_FWD_BLOCK_V,
                num_warps=8,
            )
        else:
            logits = torch.mm(h.float(), weight.float().t())
            logz = torch.logsumexp(logits, dim=-1)
            valid = (t >= 0) & (t < vocab_size)
            safe_t = torch.where(valid, t, torch.zeros_like(t))
            z_t = logits.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            logps = torch.where(valid, z_t - logz, torch.zeros_like(logz))

        ctx.save_for_backward(h, weight, t, logz)
        ctx.logits = logits
        ctx.orig_shape = hidden.shape
        ctx.grad_buf_lm_head = grad_buf_lm_head
        ctx.arena = arena
        ctx.overwrite = overwrite
        ctx.fp32_dh = fp32_dh
        return logps

    @staticmethod
    def backward(ctx, dlogps: torch.Tensor):
        h, weight, targets, logz = ctx.saved_tensors
        logits, ctx.logits = ctx.logits, None
        arena: GradArena | None = ctx.arena
        use_overwrite = (
            ctx.overwrite if ctx.overwrite is not None else (arena.overwrite if arena is not None else True)
        )

        if h.is_cuda:
            gl = _compute_dlogits_bf16(logits, targets, logz, dlogps, h.dtype)
            del logits
            dh_2d, dw = _finish_full_head_bwd(
                gl,
                h,
                weight,
                need_dh=ctx.needs_input_grad[0],
                need_dw=ctx.needs_input_grad[1],
                grad_buf_lm_head=ctx.grad_buf_lm_head,
                arena=arena,
                use_overwrite=use_overwrite,
                fp32_dh=ctx.fp32_dh,
            )
        else:
            dlogps_f = dlogps.reshape(-1).float()
            probs = torch.exp(logits - logz.unsqueeze(1))
            gl_f = -dlogps_f.unsqueeze(1) * probs
            valid = (targets >= 0) & (targets < weight.shape[0])
            if valid.any():
                idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
                gl_f[idx, targets[idx]] += dlogps_f[idx]
            gl = gl_f.to(h.dtype)
            del logits
            dh_2d = torch.mm(gl.float(), weight.float()).to(h.dtype) if ctx.needs_input_grad[0] else None
            dw = (
                _dispatch_lm_head_dw(gl, h, ctx.grad_buf_lm_head, arena, use_overwrite)
                if ctx.needs_input_grad[1]
                else None
            )

        dh = dh_2d.reshape(ctx.orig_shape) if dh_2d is not None else None
        return dh, dw, None, None, None, None, None


def triton_full_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_buf_lm_head: torch.Tensor | None = None,
    arena: GradArena | None = None,
    overwrite: bool | None = None,
    fp32_dh: bool = True,
) -> torch.Tensor:
    """Tier A OPT-10 v2 full-head token log-probabilities with direct bf16 ``lm_head`` arena backward."""
    return TritonFullHeadLogprobs.apply(hidden, weight, targets, grad_buf_lm_head, arena, overwrite, fp32_dh)


class FullHeadGraph2Workspace:
    """Static-buffer Graph 2 workspace for OPT-30 decoupled full-head fwd + packed DAPO loss + bwd."""

    def __init__(
        self,
        c_bucket: int,
        vocab_size: int,
        hidden_size: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        shared_logits: torch.Tensor | None = None,
        shared_gl: torch.Tensor | None = None,
    ) -> None:
        if c_bucket <= 0:
            raise ValueError(f"c_bucket must be positive, got {c_bucket}")
        dev = torch.device(device)
        self.c_bucket = c_bucket
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.dtype = dtype
        self.device = dev

        self.h_buf = torch.zeros((c_bucket, hidden_size), dtype=dtype, device=dev)
        self.target_buf = torch.zeros((c_bucket,), dtype=torch.int64, device=dev)
        self.mask_buf = torch.zeros((c_bucket,), dtype=torch.float32, device=dev)
        self.adv_buf = torch.zeros((c_bucket,), dtype=torch.float32, device=dev)
        self.logits_buf = (
            shared_logits[:c_bucket]
            if shared_logits is not None
            else torch.empty((c_bucket, vocab_size), dtype=torch.float32, device=dev)
        )
        self.gl_buf = (
            shared_gl[:c_bucket]
            if shared_gl is not None
            else torch.empty((c_bucket, vocab_size), dtype=dtype, device=dev)
        )
        self.logz_buf = torch.empty((c_bucket,), dtype=torch.float32, device=dev)
        self.logps_buf = torch.empty((c_bucket,), dtype=torch.float32, device=dev)
        self.dlogps_buf = torch.zeros((c_bucket,), dtype=torch.float32, device=dev)
        self.loss_buf = torch.zeros((), dtype=torch.float32, device=dev)
        self.dh_buf = torch.zeros((c_bucket, hidden_size), dtype=dtype, device=dev)

    def stage_inputs(
        self,
        h_real: torch.Tensor,
        targets_real: torch.Tensor,
        mask_real: torch.Tensor,
        adv_real: torch.Tensor,
    ) -> int:
        """Copy ``c_real`` completion rows into static bucket buffers and zero the padding tail."""
        c_real = h_real.shape[0]
        if c_real > self.c_bucket:
            raise ValueError(f"c_real ({c_real}) exceeds workspace c_bucket ({self.c_bucket})")
        if h_real.data_ptr() != self.h_buf.data_ptr():
            self.h_buf[:c_real].copy_(h_real)
        self.target_buf[:c_real].copy_(targets_real)
        self.mask_buf[:c_real].copy_(mask_real)
        self.adv_buf[:c_real].copy_(adv_real)
        if c_real < self.c_bucket:
            self.h_buf[c_real:].zero_()
            self.target_buf[c_real:].zero_()
            self.mask_buf[c_real:].zero_()
            self.adv_buf[c_real:].zero_()
        return c_real

    def forward_into(self, weight: torch.Tensor) -> None:
        """Run full-head fp32 matmul + Triton LSE/gather into static ``logits_buf``/``logz_buf``/``logps_buf``."""
        if self.device.type == "cuda":
            torch.mm(self.h_buf, weight.t(), out_dtype=torch.float32, out=self.logits_buf)
            _lse_gather_fwd_kernel[(self.c_bucket,)](
                self.logits_buf,
                self.target_buf,
                self.logz_buf,
                self.logps_buf,
                self.c_bucket,
                self.vocab_size,
                self.logits_buf.stride(0),
                BLOCK_V=_LSE_FWD_BLOCK_V,
                num_warps=8,
            )
            return

        torch.mm(self.h_buf.float(), weight.float().t(), out=self.logits_buf)
        self.logz_buf.copy_(torch.logsumexp(self.logits_buf, dim=-1))
        valid = (self.target_buf >= 0) & (self.target_buf < self.vocab_size)
        safe_t = torch.where(valid, self.target_buf, torch.zeros_like(self.target_buf))
        z_t = self.logits_buf.gather(1, safe_t.unsqueeze(1)).squeeze(1)
        self.logps_buf.copy_(torch.where(valid, z_t - self.logz_buf, torch.zeros_like(self.logz_buf)))

    def run_packed_dapo_loss(self, min_logp: float = -20.0) -> None:
        """Compute packed DAPO loss and ``dlogps_buf`` in one kernel with exact zero pad tail."""
        if self.device.type == "cuda" and self.c_bucket <= 4096:
            block_c = max(64, 1 << (self.c_bucket - 1).bit_length())
            _packed_dapo_fwd_bwd_kernel[(1,)](
                self.logps_buf,
                self.mask_buf,
                self.adv_buf,
                min_logp,
                self.loss_buf,
                self.dlogps_buf,
                n_bucket=self.c_bucket,
                BLOCK_C=block_c,
                num_warps=4,
            )
            return

        denom = torch.clamp(self.mask_buf.sum(), min=1.0)
        lp_clamped = torch.clamp(self.logps_buf, min=min_logp)
        self.loss_buf.copy_(((-lp_clamped * self.adv_buf) * self.mask_buf).sum() / denom)
        d_lp = torch.where(self.logps_buf >= min_logp, (-self.adv_buf * self.mask_buf) / denom, 0.0)
        self.dlogps_buf.copy_(d_lp)

    def backward_into(
        self,
        weight: torch.Tensor,
        grad_buf_lm_head: torch.Tensor,
        *,
        arena: GradArena | None = None,
        overwrite: bool = True,
        fp32_dh: bool = True,
    ) -> None:
        """Compute bf16 ``gl_buf``, ``dh_buf``, and direct ``grad_buf_lm_head`` write (optionally on ``dw_stream``)."""
        if self.device.type == "cuda":
            _dlogits_bf16_bwd_kernel[(self.c_bucket, triton.cdiv(self.vocab_size, _DLOGITS_BWD_BLOCK_V))](
                self.logits_buf,
                self.target_buf,
                self.logz_buf,
                self.dlogps_buf,
                self.gl_buf,
                self.c_bucket,
                self.vocab_size,
                self.logits_buf.stride(0),
                BLOCK_V=_DLOGITS_BWD_BLOCK_V,
                num_warps=4,
            )
            if fp32_dh:
                self.dh_buf.copy_(torch.mm(self.gl_buf, weight, out_dtype=torch.float32).to(self.dtype))
            else:
                torch.mm(self.gl_buf, weight, out=self.dh_buf)
        else:
            probs = torch.exp(self.logits_buf - self.logz_buf.unsqueeze(1))
            gl_f = -self.dlogps_buf.unsqueeze(1) * probs
            valid = (self.target_buf >= 0) & (self.target_buf < self.vocab_size)
            if valid.any():
                idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
                gl_f[idx, self.target_buf[idx]] += self.dlogps_buf[idx]
            self.gl_buf.copy_(gl_f.to(self.dtype))
            self.dh_buf.copy_(torch.mm(self.gl_buf.float(), weight.float()).to(self.dtype))

        _dispatch_lm_head_dw(self.gl_buf, self.h_buf, grad_buf_lm_head, arena, overwrite)

    def run_full_step(
        self,
        weight: torch.Tensor,
        grad_buf_lm_head: torch.Tensor,
        *,
        min_logp: float = -20.0,
        arena: GradArena | None = None,
        overwrite: bool = True,
        fp32_dh: bool = True,
    ) -> None:
        """Execute full Graph 2 sequence: forward logits/LSE -> packed DAPO loss -> backward dh & dW."""
        self.forward_into(weight)
        self.run_packed_dapo_loss(min_logp=min_logp)
        self.backward_into(weight, grad_buf_lm_head, arena=arena, overwrite=overwrite, fp32_dh=fp32_dh)


class QuackCEFwdTritonBwdLogprobs(torch.autograd.Function):
    """Tier B SM100 OPT-29: QuACK DSM ``cross_entropy_fwd_out`` forward + OPT-10 v2 Triton bf16 backward."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        grad_buf_lm_head: torch.Tensor | None,
        arena: GradArena | None,
        overwrite: bool | None,
        fp32_dh: bool,
    ) -> torch.Tensor:
        cross_entropy_fwd_out = _load_quack_ce_fwd()
        if cross_entropy_fwd_out is None:
            raise RuntimeError("QuackCEFwdTritonBwdLogprobs requires quack.cross_entropy on CUDA SM100+")

        h = hidden.reshape(-1, hidden.shape[-1])
        if h.stride(-1) != 1:
            h = h.contiguous()
        t = targets.reshape(-1).contiguous()
        n_rows = h.shape[0]

        logits = torch.mm(h, weight.t(), out_dtype=torch.float32)
        loss = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        logz = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        cross_entropy_fwd_out(logits, t, None, loss, logz, None, None, -100)
        logps = loss.neg_()

        ctx.save_for_backward(h, weight, t, logz)
        ctx.logits = logits
        ctx.orig_shape = hidden.shape
        ctx.grad_buf_lm_head = grad_buf_lm_head
        ctx.arena = arena
        ctx.overwrite = overwrite
        ctx.fp32_dh = fp32_dh
        return logps

    @staticmethod
    def backward(ctx, dlogps: torch.Tensor):
        h, weight, targets, logz = ctx.saved_tensors
        logits, ctx.logits = ctx.logits, None
        arena: GradArena | None = ctx.arena
        use_overwrite = (
            ctx.overwrite if ctx.overwrite is not None else (arena.overwrite if arena is not None else True)
        )
        gl = _compute_dlogits_bf16(logits, targets, logz, dlogps, h.dtype)
        del logits
        dh_2d, dw = _finish_full_head_bwd(
            gl,
            h,
            weight,
            need_dh=ctx.needs_input_grad[0],
            need_dw=ctx.needs_input_grad[1],
            grad_buf_lm_head=ctx.grad_buf_lm_head,
            arena=arena,
            use_overwrite=use_overwrite,
            fp32_dh=ctx.fp32_dh,
        )
        dh = dh_2d.reshape(ctx.orig_shape) if dh_2d is not None else None
        return dh, dw, None, None, None, None, None


def quack_ce_fwd_triton_bwd_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_buf_lm_head: torch.Tensor | None = None,
    arena: GradArena | None = None,
    overwrite: bool | None = None,
    fp32_dh: bool = True,
) -> torch.Tensor:
    """Tier B SM100 OPT-29 log-probs; automatically falls back to OPT-10 v2 when unavailable."""
    if hidden.is_cuda and quack_ce_fwd_available(hidden.device):
        return QuackCEFwdTritonBwdLogprobs.apply(hidden, weight, targets, grad_buf_lm_head, arena, overwrite, fp32_dh)
    return triton_full_head_logprobs(
        hidden,
        weight,
        targets,
        grad_buf_lm_head=grad_buf_lm_head,
        arena=arena,
        overwrite=overwrite,
        fp32_dh=fp32_dh,
    )


class QuackScaledExpGRPOHead(torch.autograd.Function):
    """Tier B SM90 OPT-34 scaled-exp GRPO head with Round 6 Zero-NaN pad isolation and fwd/bwd split."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        grad_buf_lm_head: torch.Tensor | None,
        arena: GradArena | None,
        overwrite: bool | None,
        ignore_index: int,
    ) -> torch.Tensor:
        ops = _load_quack_scaled_exp_ops()
        if ops is None:
            raise RuntimeError("QuackScaledExpGRPOHead requires quack-kernels on CUDA SM90")
        scaled_exp_target_epi, _, _, _, _, _, _, pick_tile_n1 = ops

        h_real = hidden.reshape(-1, hidden.shape[-1])
        if h_real.stride(-1) != 1:
            h_real = h_real.contiguous()
        t_real = targets.reshape(-1).contiguous()

        c_real, hidden_size = h_real.shape
        vocab_size = weight.shape[0]
        device = h_real.device

        tile_n1 = pick_tile_n1(vocab_size)
        if tile_n1 is None or vocab_size % _SCALED_EXP_ALIGN != 0:
            raise ValueError(f"OPT-34 requires vocab_size divisible by 128 and tile_n1, got {vocab_size}")
        n_tiles = vocab_size // tile_n1

        # Mandatory Round 6 Guard 1: Zero-NaN pad isolation up to a 128-row multiple.
        # Also bump past hidden_size/vocab_size so QuACK's _lce_vscale_epi never hits m == n row/col ambiguity.
        c_pad = scaled_exp_padded_rows(c_real, _SCALED_EXP_ALIGN)
        if c_pad in (hidden_size, vocab_size):
            c_pad += _SCALED_EXP_ALIGN
        if c_pad != c_real:
            h_pad = torch.zeros((c_pad, hidden_size), device=device, dtype=h_real.dtype)
            h_pad[:c_real].copy_(h_real)
            target_pad = torch.full((c_pad,), ignore_index, device=device, dtype=t_real.dtype)
            target_pad[:c_real].copy_(t_real)
        else:
            h_pad = h_real
            target_pad = t_real

        # Pre-zero target_logit because ColVecSelect leaves ignored/padded rows unwritten.
        zy = torch.zeros((c_pad,), device=device, dtype=torch.float32)
        m_e = torch.empty((c_pad, vocab_size), device=device, dtype=h_real.dtype)
        sum_exp = torch.empty((c_pad, n_tiles), device=device, dtype=torch.float32)
        kk = torch.empty((c_pad, n_tiles), device=device, dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=False):
            scaled_exp_target_epi.gemm(
                h_pad,
                weight,
                m_e,
                epi_args={
                    "max_log2": tile_n1,
                    "sum_exp": sum_exp,
                    "max_log2_out": kk,
                    "target": target_pad,
                    "target_logit": zy,
                },
                tile_M=128,
                tile_N=tile_n1,
                cluster_M=2,
                cluster_N=1,
                pingpong=(tile_n1 <= 208),
                is_dynamic_persistent=False,
            )

        kr = torch.empty((c_pad,), device=device, dtype=torch.float32)
        lse = torch.empty((c_pad,), device=device, dtype=torch.float32)
        logps_pad = torch.empty((c_pad,), device=device, dtype=torch.float32)
        block_t = max(16, 1 << (n_tiles - 1).bit_length())
        _lce_grpo_fwd_glue_kernel[(c_pad,)](
            kk,
            sum_exp,
            target_pad,
            zy,
            kr,
            lse,
            logps_pad,
            c_pad,
            n_tiles,
            ignore_index,
            BLOCK_T=block_t,
            num_warps=4,
        )

        # Mandatory Round 6 Guard 2: Split forward/backward so DAPO computes d_logps before bwd GEMMs.
        ctx.save_for_backward(h_pad, weight, target_pad, kk, kr, lse, zy)
        ctx.m_e = m_e
        ctx.c_real = c_real
        ctx.c_pad = c_pad
        ctx.tile_n1 = tile_n1
        ctx.n_tiles = n_tiles
        ctx.ignore_index = ignore_index
        ctx.orig_shape = hidden.shape
        ctx.grad_buf_lm_head = grad_buf_lm_head
        ctx.arena = arena
        ctx.overwrite = overwrite
        return logps_pad[:c_real]

    @staticmethod
    def backward(ctx, dlogps: torch.Tensor):
        ops = _load_quack_scaled_exp_ops()
        if ops is None:
            raise RuntimeError("QuackScaledExpGRPOHead backward requires quack-kernels on CUDA SM90")
        (
            _,
            identity_epi,
            transform_a_operand,
            lce_dx_scale,
            lce_dw_scale,
            lce_vscale_epi,
            lce_glue_strip,
            _,
        ) = ops

        h_pad, weight, target_pad, kk, kr, lse, zy = ctx.saved_tensors
        m_e, ctx.m_e = ctx.m_e, None

        c_real: int = ctx.c_real
        c_pad: int = ctx.c_pad
        tile_n1: int = ctx.tile_n1
        n_tiles: int = ctx.n_tiles
        vocab_size, hidden_size = weight.shape
        device = h_pad.device
        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        arena: GradArena | None = ctx.arena
        use_overwrite = (
            ctx.overwrite if ctx.overwrite is not None else (arena.overwrite if arena is not None else True)
        )

        # Mandatory Round 6 Guard 1 (bwd side): force padded d_logps strictly to 0.0.
        if c_pad != c_real:
            dlogps_pad = torch.zeros((c_pad,), device=device, dtype=torch.float32)
            dlogps_pad[:c_real].copy_(dlogps.reshape(-1).float())
        else:
            dlogps_pad = dlogps.reshape(-1).contiguous().float()

        v_row = torch.empty((c_pad,), device=device, dtype=torch.float32)
        xs = torch.empty((c_pad, hidden_size), device=device, dtype=h_pad.dtype) if need_dw else h_pad
        _lce_grpo_bwd_glue_row_kernel[(c_pad,)](
            kk,
            kr,
            lse,
            h_pad,
            target_pad,
            zy,
            dlogps_pad,
            m_e,
            v_row,
            xs,
            c_pad,
            n_tiles,
            hidden_size,
            vocab_size,
            h_pad.stride(0),
            ctx.ignore_index,
            TILE_N1=tile_n1,
            WRITE_XS=need_dw,
            BLOCK_D=1024,
            num_warps=4,
        )

        strip: torch.Tensor | None = None
        if need_dh or need_dw:
            strip = torch.empty((vocab_size // 64, c_pad), device=device, dtype=h_pad.dtype)
            bm, bt = 64, 64
            lce_glue_strip[(triton.cdiv(n_tiles, bt), triton.cdiv(c_pad, bm))](
                kk,
                kr,
                strip,
                c_pad,
                n_tiles,
                REP=tile_n1 // 64,
                BLOCK_M=bm,
                BLOCK_T=bt,
                num_warps=4,
            )

        tile_n2 = 192 if hidden_size % 192 == 0 else (256 if hidden_size >= 256 else 128)

        with torch.amp.autocast("cuda", enabled=False):
            dh: torch.Tensor | None = None
            if need_dh:
                dh_pad = torch.empty((c_pad, hidden_size), device=device, dtype=h_pad.dtype)
                bundle_dx = transform_a_operand(lce_dx_scale, m_e, {"u": strip}, 128, 64)
                lce_vscale_epi.gemm(
                    bundle_dx,
                    weight.mT,
                    dh_pad,
                    epi_args={"v": v_row.unsqueeze(0)},
                    transform_a=lce_dx_scale,
                    tile_M=128,
                    tile_N=tile_n2,
                    tile_K=64,
                    cluster_M=2,
                    cluster_N=1,
                    is_dynamic_persistent=False,
                )
                dh = dh_pad[:c_real].reshape(ctx.orig_shape)

            ret_dw: torch.Tensor | None = None
            if need_dw:
                grad_buf_lm_head: torch.Tensor | None = ctx.grad_buf_lm_head
                dw_target = (
                    grad_buf_lm_head
                    if grad_buf_lm_head is not None
                    else torch.empty((vocab_size, hidden_size), device=device, dtype=weight.dtype)
                )
                add_to_out = grad_buf_lm_head is not None and not use_overwrite

                def _write_dw() -> None:
                    bundle_dw = transform_a_operand(lce_dw_scale, m_e.t(), {"u": strip}, 128, 64)
                    identity_epi.gemm(
                        bundle_dw,
                        xs.mT,
                        dw_target,
                        epi_args={},
                        transform_a=lce_dw_scale,
                        add_to_output=add_to_out,
                        tile_M=128,
                        tile_N=tile_n2,
                        tile_K=64,
                        cluster_M=1,
                        cluster_N=2,
                        is_dynamic_persistent=False,
                    )

                if (
                    grad_buf_lm_head is not None
                    and arena is not None
                    and arena.overlap_enabled
                    and arena.dw_stream is not None
                ):
                    ev_ready = torch.cuda.Event()
                    ev_ready.record(torch.cuda.current_stream(device))
                    with torch.cuda.stream(arena.dw_stream):
                        arena.dw_stream.wait_event(ev_ready)
                        _write_dw()
                    arena.record_lm_head_dw_event(hold_tensors=(m_e, strip, xs))
                else:
                    _write_dw()

                if grad_buf_lm_head is None:
                    ret_dw = dw_target

        return dh, ret_dw, None, None, None, None, None


def quack_scaled_exp_grpo_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_buf_lm_head: torch.Tensor | None = None,
    arena: GradArena | None = None,
    overwrite: bool | None = None,
    ignore_index: int = -100,
    fp32_dh: bool = True,
) -> torch.Tensor:
    """Tier B SM90 OPT-34 scaled-exp GRPO head; auto-falls back to OPT-10 v2 when unavailable."""
    if (
        hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and quack_scaled_exp_available(hidden.device, weight.shape[0], weight.shape[1])
    ):
        return QuackScaledExpGRPOHead.apply(
            hidden,
            weight,
            targets,
            grad_buf_lm_head,
            arena,
            overwrite,
            ignore_index,
        )
    return triton_full_head_logprobs(
        hidden,
        weight,
        targets,
        grad_buf_lm_head=grad_buf_lm_head,
        arena=arena,
        overwrite=overwrite,
        fp32_dh=fp32_dh,
    )


def quack_grpo_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_buf_lm_head: torch.Tensor | None = None,
    arena: GradArena | None = None,
    overwrite: bool | None = None,
    prefer_scaled_exp: bool = True,
    prefer_quack_ce: bool = True,
    ignore_index: int = -100,
    fp32_dh: bool = True,
) -> torch.Tensor:
    """Dispatch GRPO full-head log-probs across OPT-34 (SM90), OPT-29 (SM100), and OPT-10 v2 (all)."""
    if (
        prefer_scaled_exp
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and quack_scaled_exp_available(hidden.device, weight.shape[0], weight.shape[1])
    ):
        return QuackScaledExpGRPOHead.apply(
            hidden,
            weight,
            targets,
            grad_buf_lm_head,
            arena,
            overwrite,
            ignore_index,
        )
    if prefer_quack_ce and hidden.is_cuda and quack_ce_fwd_available(hidden.device):
        return QuackCEFwdTritonBwdLogprobs.apply(
            hidden,
            weight,
            targets,
            grad_buf_lm_head,
            arena,
            overwrite,
            fp32_dh,
        )
    return triton_full_head_logprobs(
        hidden,
        weight,
        targets,
        grad_buf_lm_head=grad_buf_lm_head,
        arena=arena,
        overwrite=overwrite,
        fp32_dh=fp32_dh,
    )
