"""Direct packed-completion Offline GRPO DAPO loss: one Triton forward and one Triton backward kernel on flat
``[total_comp]`` log-probs (with an exact PyTorch CPU fallback), eliminating the padded ``[B, max_C]`` scatter/gather
and ~20 eager elementwise launches while returning detached ``[3, B]`` fp64 per-row sums for vectorized sign metrics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Mirrors ``halo.trainers.grpo.objective.logratio.KL_LOGRATIO_CLAMP`` (kept local to respect halo/kernels layering).
_KL_LOGRATIO_CLAMP = 5.0
_PACKED_DAPO_BLOCK = 256

_FORMULATION_TO_CODE = {
    "prob_weighted": 0,
    "standard": 0,
    "reinforce": 1,
    "log": 1,
}


def _formulation_code(pg_objective: str) -> int:
    code = _FORMULATION_TO_CODE.get(pg_objective)
    if code is None:
        raise ValueError(f"Unsupported pg_objective {pg_objective!r}; expected one of {tuple(_FORMULATION_TO_CODE)}.")
    return code


@triton.jit
def _packed_dapo_fwd_kernel(
    logp_ptr,
    ref_ptr,
    rowptr_ptr,
    valid_counts_ptr,
    adv_ptr,
    group_ptr,
    norm_ptr,
    loss_ptr,
    sign_rows_ptr,
    kl_rows_ptr,
    B,
    min_log_prob,
    beta,
    HAS_MIN: tl.constexpr,
    HAS_REF: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    STORE_KL_ROWS: tl.constexpr,
    FORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    numerator = tl.zeros((), dtype=tl.float32)
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    for row in range(0, B):
        start = tl.load(rowptr_ptr + row).to(tl.int64)
        end = tl.load(rowptr_ptr + row + 1).to(tl.int64)
        if HAS_COUNTS:
            valid_end = start + tl.load(valid_counts_ptr + row).to(tl.int64)
            valid_end = tl.minimum(valid_end, end)
        else:
            valid_end = end
        adv = tl.load(adv_ptr + row).to(tl.float32)
        group = tl.load(group_ptr + row).to(tl.float32)
        inv_group = 1.0 / group
        negative = adv < 0.0

        sum_clamped = tl.zeros((), dtype=tl.float32)
        sum_unclamped = tl.zeros((), dtype=tl.float32)
        sum_pg = tl.zeros((), dtype=tl.float32)
        sum_kl = tl.zeros((), dtype=tl.float32)
        sum_refc = tl.zeros((), dtype=tl.float32)
        sum_ref_raw = tl.zeros((), dtype=tl.float32)

        for base in range(start, valid_end, BLOCK):
            idx = base + lanes
            live = idx < valid_end
            lp = tl.load(logp_ptr + idx, mask=live, other=0.0).to(tl.float32)
            clamped = lp
            if HAS_MIN:
                clamped = tl.where(negative, tl.maximum(lp, min_log_prob), lp)
            weight = tl.exp(clamped) if FORM == 0 else clamped
            pg = weight * adv
            token_loss = -pg
            if HAS_REF:
                ref_raw = tl.load(ref_ptr + idx, mask=live, other=0.0).to(tl.float32)
                ref = ref_raw
                if HAS_MIN:
                    ref = tl.where(negative, tl.maximum(ref, min_log_prob), ref)
                ceiling = clamped + 5.0
                refc = tl.minimum(ref, ceiling)
                ratio = refc - clamped
                kl = tl.exp(ratio) - ratio - 1.0
                token_loss = token_loss + beta * kl
                if STORE_KL_ROWS:
                    sum_kl += tl.sum(tl.where(live, kl, 0.0), axis=0)
                    sum_refc += tl.sum(tl.where(live, refc, 0.0), axis=0)
                    sum_ref_raw += tl.sum(tl.where(live, ref_raw, 0.0), axis=0)
            numerator += tl.sum(tl.where(live, token_loss * inv_group, 0.0), axis=0)
            sum_clamped += tl.sum(tl.where(live, clamped, 0.0), axis=0)
            sum_unclamped += tl.sum(tl.where(live, lp, 0.0), axis=0)
            sum_pg += tl.sum(tl.where(live, pg, 0.0), axis=0)

        tl.store(sign_rows_ptr + row, sum_clamped.to(tl.float64))
        tl.store(sign_rows_ptr + B + row, sum_unclamped.to(tl.float64))
        tl.store(sign_rows_ptr + 2 * B + row, sum_pg.to(tl.float64))
        if STORE_KL_ROWS:
            tl.store(kl_rows_ptr + row, sum_kl.to(tl.float64))
            tl.store(kl_rows_ptr + B + row, sum_refc.to(tl.float64))
            tl.store(kl_rows_ptr + 2 * B + row, sum_ref_raw.to(tl.float64))

    divisor = tl.load(norm_ptr).to(tl.float32)
    divisor = tl.where(divisor == 0.0, 1.0, divisor)
    tl.store(loss_ptr, numerator / divisor)


@triton.jit
def _packed_dapo_bwd_kernel(
    logp_ptr,
    ref_ptr,
    rowptr_ptr,
    valid_counts_ptr,
    adv_ptr,
    group_ptr,
    norm_ptr,
    gout_ptr,
    grad_ptr,
    B,
    min_log_prob,
    beta,
    HAS_MIN: tl.constexpr,
    HAS_REF: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    FORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    divisor = tl.load(norm_ptr).to(tl.float32)
    divisor = tl.where(divisor == 0.0, 1.0, divisor)
    scale = tl.load(gout_ptr).to(tl.float32)
    for row in range(0, B):
        start = tl.load(rowptr_ptr + row).to(tl.int64)
        end = tl.load(rowptr_ptr + row + 1).to(tl.int64)
        if HAS_COUNTS:
            valid_end = start + tl.load(valid_counts_ptr + row).to(tl.int64)
            valid_end = tl.minimum(valid_end, end)
        else:
            valid_end = end
        adv = tl.load(adv_ptr + row).to(tl.float32)
        group = tl.load(group_ptr + row).to(tl.float32)
        inv_group = 1.0 / group
        negative = adv < 0.0
        for base in range(start, end, BLOCK):
            idx = base + lanes
            in_row = idx < end
            live = idx < valid_end
            lp = tl.load(logp_ptr + idx, mask=live, other=0.0).to(tl.float32)
            clamped = lp
            active = tl.full((BLOCK,), 1, tl.int1)
            if HAS_MIN:
                clamped = tl.where(negative, tl.maximum(lp, min_log_prob), lp)
                active = ~(negative & (lp < min_log_prob))
            deriv = -tl.exp(clamped) * adv if FORM == 0 else -adv
            if HAS_REF:
                ref = tl.load(ref_ptr + idx, mask=live, other=0.0).to(tl.float32)
                if HAS_MIN:
                    ref = tl.where(negative, tl.maximum(ref, min_log_prob), ref)
                ceiling = clamped + 5.0
                refc = tl.minimum(ref, ceiling)
                ratio = refc - clamped
                deriv = deriv + beta * (1.0 - tl.exp(ratio))
            grad = tl.where(live & active, deriv * inv_group * scale / divisor, 0.0)
            tl.store(grad_ptr + idx, grad, mask=in_row)


def _cpu_packed_dapo_forward(
    logps: torch.Tensor,
    ref_logps: torch.Tensor | None,
    rowptr: torch.Tensor,
    valid_counts: torch.Tensor | None,
    advantages: torch.Tensor,
    group_sizes: torch.Tensor,
    normalizer: torch.Tensor,
    min_log_prob: float | None,
    form: int,
    beta: float,
    store_kl_rows: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    bsz = advantages.numel()
    device = logps.device
    lp_f = logps.detach().float()
    ref_f = ref_logps.detach().float() if (beta != 0.0 and ref_logps is not None) else None
    adv_f = advantages.detach().float()
    inv_g = 1.0 / group_sizes.detach().float()
    starts = rowptr[:-1].tolist()
    ends = rowptr[1:].tolist()
    counts_list = valid_counts.tolist() if valid_counts is not None else None

    numerator = torch.zeros((), device=device, dtype=torch.float32)
    sign_rows = torch.zeros((3, bsz), device=device, dtype=torch.float64)
    kl_rows = torch.zeros((3, bsz), device=device, dtype=torch.float64) if store_kl_rows else None

    for row in range(bsz):
        s, e = starts[row], ends[row]
        ve = min(s + counts_list[row], e) if counts_list is not None else e
        if ve <= s:
            continue
        lp = lp_f[s:ve]
        adv = adv_f[row]
        neg = bool(adv < 0.0)
        clamped = lp.clamp(min=min_log_prob) if (min_log_prob is not None and neg) else lp
        weight = torch.exp(clamped) if form == 0 else clamped
        pg = weight * adv
        token_loss = -pg
        if ref_f is not None:
            ref_raw = ref_f[s:ve]
            ref = ref_raw.clamp(min=min_log_prob) if (min_log_prob is not None and neg) else ref_raw
            refc = torch.minimum(ref, clamped + _KL_LOGRATIO_CLAMP)
            ratio = refc - clamped
            kl = torch.exp(ratio) - ratio - 1.0
            token_loss = token_loss + beta * kl
            if kl_rows is not None:
                kl_rows[0, row] = kl.sum(dtype=torch.float32).double()
                kl_rows[1, row] = refc.sum(dtype=torch.float32).double()
                kl_rows[2, row] = ref_raw.sum(dtype=torch.float32).double()
        numerator = numerator + (token_loss * inv_g[row]).sum(dtype=torch.float32)
        sign_rows[0, row] = clamped.sum(dtype=torch.float32).double()
        sign_rows[1, row] = lp.sum(dtype=torch.float32).double()
        sign_rows[2, row] = pg.sum(dtype=torch.float32).double()

    divisor = normalizer.detach().float().reshape(())
    divisor = torch.where(divisor == 0.0, torch.ones_like(divisor), divisor)
    return numerator / divisor, sign_rows, kl_rows


def _cpu_packed_dapo_backward(
    logps: torch.Tensor,
    ref_logps: torch.Tensor | None,
    rowptr: torch.Tensor,
    valid_counts: torch.Tensor | None,
    advantages: torch.Tensor,
    group_sizes: torch.Tensor,
    normalizer: torch.Tensor,
    grad_loss: torch.Tensor,
    min_log_prob: float | None,
    form: int,
    beta: float,
) -> torch.Tensor:
    bsz = advantages.numel()
    grad = torch.zeros_like(logps, dtype=torch.float32)
    lp_f = logps.detach().float()
    ref_f = ref_logps.detach().float() if (beta != 0.0 and ref_logps is not None) else None
    adv_f = advantages.detach().float()
    inv_g = 1.0 / group_sizes.detach().float()
    divisor = normalizer.detach().float().reshape(())
    divisor = torch.where(divisor == 0.0, torch.ones_like(divisor), divisor)
    scale = grad_loss.detach().float().reshape(())
    starts = rowptr[:-1].tolist()
    ends = rowptr[1:].tolist()
    counts_list = valid_counts.tolist() if valid_counts is not None else None

    for row in range(bsz):
        s, e = starts[row], ends[row]
        ve = min(s + counts_list[row], e) if counts_list is not None else e
        if ve <= s:
            continue
        lp = lp_f[s:ve]
        adv = adv_f[row]
        neg = bool(adv < 0.0)
        if min_log_prob is not None and neg:
            clamped = lp.clamp(min=min_log_prob)
            active = lp >= min_log_prob
        else:
            clamped = lp
            active = torch.ones_like(lp, dtype=torch.bool)
        deriv = -torch.exp(clamped) * adv if form == 0 else torch.full_like(clamped, -adv)
        if ref_f is not None:
            ref = ref_f[s:ve]
            if min_log_prob is not None and neg:
                ref = ref.clamp(min=min_log_prob)
            refc = torch.minimum(ref, clamped + _KL_LOGRATIO_CLAMP)
            deriv = deriv + beta * (1.0 - torch.exp(refc - clamped))
        grad[s:ve] = torch.where(active, deriv * inv_g[row] * scale / divisor, 0.0)

    return grad.to(dtype=logps.dtype)


class _PackedOfflineDAPOLoss(torch.autograd.Function):
    """Fused flat-packed Offline GRPO DAPO loss.

    Forward returns ``(loss, sign_row_sums)`` where ``sign_row_sums`` is a detached ``[3, B]`` fp64 tensor holding
    per-row ``(sum_logps, sum_logps_unclamped, sum_pg_objective)``. When ``kl_rows_out`` (a preallocated ``[3, B]``
    fp64 tensor) is passed with ``beta != 0``, the same forward pass populates ``(sum_kl, sum_ref_logps,
    sum_ref_logps_unclamped)``.
    """

    @staticmethod
    def forward(
        ctx,
        logps: torch.Tensor,
        ref_logps: torch.Tensor | None,
        rowptr: torch.Tensor,
        valid_counts: torch.Tensor | None,
        advantages: torch.Tensor,
        group_sizes: torch.Tensor,
        normalizer: torch.Tensor,
        min_log_prob: float | None,
        form: int,
        beta: float,
        kl_rows_out: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_ref = beta != 0.0
        if has_ref and ref_logps is None:
            raise ValueError("Packed DAPO loss requires ref_logps when kl_beta != 0.0")
        has_min = min_log_prob is not None
        store_kl_rows = has_ref and kl_rows_out is not None
        logps_c = logps.contiguous()
        refs_c = ref_logps.contiguous() if has_ref else logps_c
        rowptr_c = rowptr.contiguous()
        counts_c = valid_counts.contiguous() if valid_counts is not None else rowptr_c
        adv_c = advantages.contiguous()
        group_c = group_sizes.contiguous()
        norm_c = normalizer.reshape(()).contiguous()

        if logps_c.is_cuda:
            bsz = adv_c.numel()
            loss = torch.empty((), device=logps_c.device, dtype=torch.float32)
            sign_rows = torch.empty((3, bsz), device=logps_c.device, dtype=torch.float64)
            kl_buf = kl_rows_out if store_kl_rows else sign_rows
            _packed_dapo_fwd_kernel[(1,)](
                logps_c,
                refs_c,
                rowptr_c,
                counts_c,
                adv_c,
                group_c,
                norm_c,
                loss,
                sign_rows,
                kl_buf,
                bsz,
                float(min_log_prob if has_min else 0.0),
                float(beta),
                HAS_MIN=has_min,
                HAS_REF=has_ref,
                HAS_COUNTS=valid_counts is not None,
                STORE_KL_ROWS=store_kl_rows,
                FORM=form,
                BLOCK=_PACKED_DAPO_BLOCK,
            )
        else:
            loss, sign_rows, kl_cpu = _cpu_packed_dapo_forward(
                logps_c,
                refs_c if has_ref else None,
                rowptr_c,
                valid_counts,
                adv_c,
                group_c,
                norm_c,
                min_log_prob,
                form,
                beta,
                store_kl_rows,
            )
            if store_kl_rows and kl_cpu is not None:
                kl_rows_out.copy_(kl_cpu)

        ctx.save_for_backward(logps_c, refs_c, rowptr_c, counts_c, adv_c, group_c, norm_c)
        ctx.min_log_prob = min_log_prob
        ctx.form = form
        ctx.beta = float(beta)
        ctx.has_ref = has_ref
        ctx.has_min = has_min
        ctx.has_counts = valid_counts is not None
        ctx.mark_non_differentiable(sign_rows)
        return loss, sign_rows

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_sign_rows):
        logps_c, refs_c, rowptr_c, counts_c, adv_c, group_c, norm_c = ctx.saved_tensors
        if logps_c.is_cuda:
            grad = torch.empty_like(logps_c)
            _packed_dapo_bwd_kernel[(1,)](
                logps_c,
                refs_c,
                rowptr_c,
                counts_c,
                adv_c,
                group_c,
                norm_c,
                grad_loss.reshape(()).contiguous(),
                grad,
                adv_c.numel(),
                float(ctx.min_log_prob if ctx.has_min else 0.0),
                ctx.beta,
                HAS_MIN=ctx.has_min,
                HAS_REF=ctx.has_ref,
                HAS_COUNTS=ctx.has_counts,
                FORM=ctx.form,
                BLOCK=_PACKED_DAPO_BLOCK,
            )
        else:
            grad = _cpu_packed_dapo_backward(
                logps_c,
                refs_c if ctx.has_ref else None,
                rowptr_c,
                counts_c if ctx.has_counts else None,
                adv_c,
                group_c,
                norm_c,
                grad_loss,
                ctx.min_log_prob,
                ctx.form,
                ctx.beta,
            )
        return grad, None, None, None, None, None, None, None, None, None, None


def row_ids_to_cu_seqlens(row_ids: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Convert contiguous ascending per-token ``row_ids`` ``[total_comp]`` into ``[num_rows + 1]`` int64 bounds."""
    counts = torch.bincount(row_ids.to(torch.int64), minlength=num_rows)
    out = torch.zeros(num_rows + 1, device=row_ids.device, dtype=torch.int64)
    torch.cumsum(counts, dim=0, out=out[1:])
    return out


def packed_offline_dapo_loss(
    logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    comp_cu_seqlens: torch.Tensor | None = None,
    row_ids: torch.Tensor | None = None,
    row_token_counts: torch.Tensor | None = None,
    group_sizes: torch.Tensor | None = None,
    normalizer: torch.Tensor | None = None,
    pg_objective: str = "prob_weighted",
    min_log_prob: float | None = None,
    ref_logps: torch.Tensor | None = None,
    kl_beta: float = 0.0,
    loss_type: str = "dapo",
    return_kl_sums: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute flat-packed Offline GRPO DAPO loss and detached ``[3, B]`` fp64 per-row sign metric sums."""
    if loss_type != "dapo":
        raise ValueError(f"packed_offline_dapo_loss only supports loss_type='dapo', got {loss_type!r}")
    if (comp_cu_seqlens is None) == (row_ids is None):
        raise ValueError("Pass exactly one of comp_cu_seqlens or row_ids")
    bsz = advantages.numel()
    rowptr = comp_cu_seqlens if comp_cu_seqlens is not None else row_ids_to_cu_seqlens(row_ids, bsz)
    if rowptr.numel() != bsz + 1:
        raise ValueError(f"Expected comp_cu_seqlens of length {bsz + 1}, got {rowptr.numel()}")
    if group_sizes is None:
        group_sizes = torch.ones(bsz, device=logps.device, dtype=torch.float32)
    if normalizer is None:
        counts = (row_token_counts if row_token_counts is not None else (rowptr[1:] - rowptr[:-1])).float()
        normalizer = (counts / group_sizes.float()).sum()
    form = _formulation_code(pg_objective)
    kl_rows_out = (
        torch.empty((3, bsz), device=logps.device, dtype=torch.float64)
        if (return_kl_sums and kl_beta != 0.0)
        else None
    )
    loss, sign_rows = _PackedOfflineDAPOLoss.apply(
        logps,
        ref_logps,
        rowptr,
        row_token_counts,
        advantages,
        group_sizes,
        normalizer,
        min_log_prob,
        form,
        float(kl_beta),
        kl_rows_out,
    )
    if return_kl_sums:
        return loss, sign_rows, kl_rows_out
    return loss, sign_rows
