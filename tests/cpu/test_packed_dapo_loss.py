"""CPU parity tests for flat-packed Offline GRPO DAPO loss and vectorized sign metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.packed_dapo_loss import _KL_LOGRATIO_CLAMP, packed_offline_dapo_loss
from halo.trainers.grpo.objective.logratio import KL_LOGRATIO_CLAMP
from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics


def _stock_formulation(pg_objective: str) -> str:
    return {"standard": "prob_weighted", "log": "reinforce"}.get(pg_objective, pg_objective)


def _stock_reference(
    flat_logps: torch.Tensor,
    flat_refs: torch.Tensor | None,
    widths: list[int],
    n_comps: list[int],
    advantages: torch.Tensor,
    group_sizes: torch.Tensor,
    normalizer: torch.Tensor | None,
    min_log_prob: float | None,
    pg_objective: str,
    kl_beta: float,
):
    max_w = max(max(widths), 1)
    bsz = len(widths)
    parts = flat_logps.split(widths)
    logps_2d = torch.stack([F.pad(part, (0, max_w - part.numel())) for part in parts])
    completion_mask = torch.zeros((bsz, max_w), dtype=torch.long)
    for row, count in enumerate(n_comps):
        completion_mask[row, :count] = 1

    clamped = clamp_negative_advantage_logps(logps_2d, advantages, min_log_prob)
    ref_raw_2d = None
    ref_clamped_2d = None
    if kl_beta != 0.0:
        assert flat_refs is not None
        ref_parts = flat_refs.split(widths)
        ref_raw_2d = torch.stack([F.pad(part, (0, max_w - part.numel())) for part in ref_parts])
        ref_clamped_2d = clamp_negative_advantage_logps(ref_raw_2d, advantages, min_log_prob)

    per_token, samples = offline_token_objective(
        clamped,
        logps_2d,
        advantages,
        policy_gradient_formulation=_stock_formulation(pg_objective),
        beta=kl_beta,
        ref_logps=ref_clamped_2d,
        ref_logps_unclamped=ref_raw_2d,
    )
    loss = offline_loss(
        per_token,
        completion_mask,
        group_sizes,
        loss_type="dapo",
        max_completion_length=None,
        normalizer=normalizer,
    )
    sign_rows = torch.stack(
        [
            (samples[k].detach() * completion_mask).sum(dim=1, dtype=torch.float32).double()
            for k in ("logps", "logps_unclamped", "pg_objective")
        ]
    )
    kl_rows = None
    if kl_beta != 0.0:
        kl_rows = torch.stack(
            [
                (samples[k].detach() * completion_mask).sum(dim=1, dtype=torch.float32).double()
                for k in ("kl", "ref_logps", "ref_logps_unclamped")
            ]
        )
    return loss, sign_rows, kl_rows, samples, completion_mask


def test_kl_logratio_clamp_constant_stays_in_sync():
    assert _KL_LOGRATIO_CLAMP == KL_LOGRATIO_CLAMP


@pytest.mark.parametrize("pg_objective", ["standard", "log", "prob_weighted", "reinforce"])
@pytest.mark.parametrize("kl_beta", [0.0, 0.05])
@pytest.mark.parametrize("min_log_prob", [None, -2.5])
@pytest.mark.parametrize(
    "case",
    [
        ("single_row", [7], [7], [1.25], [1.0]),
        ("mixed_signs", [5, 11, 3, 8], [5, 11, 3, 8], [1.5, -1.2, 0.4, -0.7], [2.0, 2.0, 2.0, 2.0]),
        ("empty_row_zero_span", [6, 0, 4, 2], [6, 0, 4, 2], [0.9, -1.5, -0.8, 1.1], [2.0, 2.0, 2.0, 2.0]),
        ("empty_row_dummy_slot", [6, 1, 4, 2], [6, 0, 4, 2], [0.9, -1.5, -0.8, 1.1], [2.0, 2.0, 2.0, 2.0]),
    ],
    ids=lambda c: c[0],
)
def test_packed_dapo_loss_matches_stock_offline_loss(pg_objective, kl_beta, min_log_prob, case):
    _, widths, n_comps, adv_list, grp_list = case
    gen = torch.Generator().manual_seed(42)
    total = sum(widths)
    raw_lp = -torch.rand(total, generator=gen, dtype=torch.float32) * 6.0 - 0.05
    raw_ref = raw_lp + (torch.rand(total, generator=gen, dtype=torch.float32) * 14.0 - 7.0)
    advantages = torch.tensor(adv_list, dtype=torch.float32)
    group_sizes = torch.tensor(grp_list, dtype=torch.float32)
    rowptr = torch.tensor([0, *torch.tensor(widths).cumsum(0).tolist()], dtype=torch.int64)
    row_counts = torch.tensor(n_comps, dtype=torch.int64)
    normalizer = offline_loss_normalizer(row_counts.float(), group_sizes, loss_type="dapo", max_completion_length=None)

    lp_stock = raw_lp.clone().requires_grad_(True)
    loss_ref, sign_ref, kl_ref, _, _ = _stock_reference(
        lp_stock,
        raw_ref if kl_beta != 0.0 else None,
        widths,
        n_comps,
        advantages,
        group_sizes,
        normalizer,
        min_log_prob,
        pg_objective,
        kl_beta,
    )
    loss_ref.backward()

    lp_packed = raw_lp.clone().requires_grad_(True)
    loss_packed, sign_packed, kl_packed = packed_offline_dapo_loss(
        lp_packed,
        advantages,
        comp_cu_seqlens=rowptr,
        row_token_counts=row_counts,
        group_sizes=group_sizes,
        normalizer=normalizer,
        pg_objective=pg_objective,
        min_log_prob=min_log_prob,
        ref_logps=raw_ref if kl_beta != 0.0 else None,
        kl_beta=kl_beta,
        loss_type="dapo",
        return_kl_sums=True,
    )
    loss_packed.backward()

    assert loss_packed.dtype == torch.float32
    assert sign_packed.shape == (3, len(widths))
    assert sign_packed.dtype == torch.float64
    assert not sign_packed.requires_grad

    assert torch.allclose(loss_packed, loss_ref, atol=1e-6, rtol=1e-6), (
        f"loss diff: {(loss_packed - loss_ref).abs().item()}"
    )
    assert torch.allclose(lp_packed.grad, lp_stock.grad, atol=1e-6, rtol=1e-6), (
        f"grad max diff: {(lp_packed.grad - lp_stock.grad).abs().max().item()}"
    )
    assert torch.allclose(sign_packed, sign_ref, atol=1e-6, rtol=1e-6), (
        f"sign_row_sums max diff: {(sign_packed - sign_ref).abs().max().item()}"
    )
    if kl_beta != 0.0:
        assert kl_packed is not None and kl_packed.shape == (3, len(widths))
        assert torch.allclose(kl_packed, kl_ref, atol=1e-6, rtol=1e-6), (
            f"kl_row_sums max diff: {(kl_packed - kl_ref).abs().max().item()}"
        )
    else:
        assert kl_packed is None

    # Dummy slot on an empty completion row must receive exact zero gradient and zero row sums.
    for row, (w, n) in enumerate(zip(widths, n_comps, strict=True)):
        if n == 0:
            assert (sign_packed[:, row] == 0.0).all()
            if w > 0:
                s, e = rowptr[row].item(), rowptr[row + 1].item()
                assert (lp_packed.grad[s:e] == 0.0).all()


def test_packed_dapo_loss_row_ids_and_default_normalizer_and_zero_divisor():
    gen = torch.Generator().manual_seed(7)
    widths = [4, 0, 5]
    raw_lp = -torch.rand(sum(widths), generator=gen, dtype=torch.float32) * 3.0 - 0.1
    advantages = torch.tensor([1.0, -0.5, -1.2], dtype=torch.float32)
    row_ids = torch.tensor([0, 0, 0, 0, 2, 2, 2, 2, 2], dtype=torch.int64)
    rowptr = torch.tensor([0, 4, 4, 9], dtype=torch.int64)

    lp_a = raw_lp.clone().requires_grad_(True)
    loss_a, sign_a = packed_offline_dapo_loss(lp_a, advantages, row_ids=row_ids, pg_objective="standard")
    loss_a.backward()

    lp_b = raw_lp.clone().requires_grad_(True)
    loss_b, sign_b = packed_offline_dapo_loss(lp_b, advantages, comp_cu_seqlens=rowptr, pg_objective="prob_weighted")
    loss_b.backward()

    assert torch.equal(loss_a, loss_b)
    assert torch.equal(sign_a, sign_b)
    assert torch.equal(lp_a.grad, lp_b.grad)

    # All-empty batch must not produce NaN (divisor clamps 0 -> 1).
    lp_empty = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss_z, sign_z = packed_offline_dapo_loss(
        lp_empty,
        torch.tensor([1.0, -1.0]),
        comp_cu_seqlens=torch.tensor([0, 1, 2]),
        row_token_counts=torch.tensor([0, 0]),
    )
    loss_z.backward()
    assert loss_z.item() == 0.0
    assert (sign_z == 0.0).all()
    assert (lp_empty.grad == 0.0).all()


@pytest.mark.parametrize("kl_beta", [0.0, 0.05])
def test_record_packed_sign_metrics_matches_stock_sign_metrics(kl_beta):
    gen = torch.Generator().manual_seed(123)
    widths = [6, 1, 4, 9]
    n_comps = [6, 0, 4, 9]
    raw_lp = -torch.rand(sum(widths), generator=gen, dtype=torch.float32) * 5.0 - 0.05
    raw_ref = raw_lp + (torch.rand(sum(widths), generator=gen, dtype=torch.float32) * 10.0 - 5.0)
    advantages = torch.tensor([1.4, -0.6, -1.8, 0.3], dtype=torch.float32)
    group_sizes = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
    rowptr = torch.tensor([0, *torch.tensor(widths).cumsum(0).tolist()], dtype=torch.int64)
    row_counts = torch.tensor(n_comps, dtype=torch.int64)
    normalizer = offline_loss_normalizer(row_counts.float(), group_sizes, loss_type="dapo", max_completion_length=None)

    _, _, _, samples, completion_mask = _stock_reference(
        raw_lp,
        raw_ref if kl_beta != 0.0 else None,
        widths,
        n_comps,
        advantages,
        group_sizes,
        normalizer,
        -3.0,
        "prob_weighted",
        kl_beta,
    )
    _, sign_rows, kl_rows = packed_offline_dapo_loss(
        raw_lp,
        advantages,
        comp_cu_seqlens=rowptr,
        row_token_counts=row_counts,
        group_sizes=group_sizes,
        normalizer=normalizer,
        pg_objective="prob_weighted",
        min_log_prob=-3.0,
        ref_logps=raw_ref if kl_beta != 0.0 else None,
        kl_beta=kl_beta,
        return_kl_sums=True,
    )

    class _DummyModel:
        training = True

    def _make_stub():
        stub = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
        stub.model = _DummyModel()
        stub.parallelism_config = SimpleNamespace(is_cp_mode=False)
        stub._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        return stub

    stub_stock = _make_stub()
    stub_stock._record_sign_metrics(samples, advantages, completion_mask)
    logged_stock = stub_stock._sign_metrics["train"].flush()

    stub_packed = _make_stub()
    stub_packed._record_packed_sign_metrics(sign_rows, kl_rows, row_counts, advantages)
    logged_packed = stub_packed._sign_metrics["train"].flush()

    assert set(logged_packed.keys()) == set(logged_stock.keys())
    for key in logged_stock:
        assert logged_packed[key] == pytest.approx(logged_stock[key], abs=1e-6, rel=1e-6), (
            f"sign metric mismatch on {key}: {logged_packed[key]} != {logged_stock[key]}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
