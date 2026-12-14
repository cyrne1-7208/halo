"""CPU tests for WorldMetrics single-rank and depth-1 fast paths."""

from __future__ import annotations

import math

import pytest
import torch

from halo.trainers.metrics import world_metrics as wm_mod
from halo.trainers.metrics.world_metrics import WorldMetrics, _compensated_sum, _RankFold, world_sums


def test_rank_fold_depth_1_skips_compensated_sum_and_is_bit_exact(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("_compensated_sum must not run when depth == 1")

    monkeypatch.setattr(wm_mod, "_compensated_sum", _boom)

    records = {
        "a": ("sum", [(torch.tensor(math.pi, dtype=torch.float64),)]),
        "b": ("sum", [(torch.tensor(-1e-16, dtype=torch.float64),)]),
        "c": ("max", [(torch.tensor(42.5, dtype=torch.float64),)]),
    }
    fold = _RankFold(records)
    assert fold._device_vector is not None
    expected = torch.tensor([math.pi, -1e-16, 42.5], dtype=torch.float64)
    assert torch.equal(fold._device_vector.view(torch.int64), expected.view(torch.int64))


def test_rank_fold_depth_gt_1_preserves_compensated_sum():
    grid = torch.tensor([[1e16, 1.0], [1.0, 1e-16], [-1e16, -1.0]], dtype=torch.float64)
    records = {
        "x": ("sum", [(grid[0, 0],), (grid[1, 0],), (grid[2, 0],)]),
        "y": ("sum", [(grid[0, 1],), (grid[1, 1],), (grid[2, 1],)]),
    }
    fold = _RankFold(records)
    ref = _compensated_sum(grid)
    assert fold._device_vector is not None
    assert torch.equal(fold._device_vector.view(torch.int64), ref.view(torch.int64))
    assert fold._device_vector[0].item() == 1.0


def test_single_rank_all_reduce_columns_fast_path_matches_multi_rank(monkeypatch):
    def _populate(metrics: WorldMetrics) -> None:
        metrics.sum("loss/sum", torch.tensor(3.5))
        metrics.mean("loss/mean", torch.tensor(7.0), torch.tensor(2.0))
        metrics.fraction("tok/frac", torch.tensor(12.0), torch.tensor(4.0))
        metrics.maximum("seq/max", torch.tensor(128.0))
        vals = torch.tensor([-1.5, -0.25, 0.5, 2.0], dtype=torch.float64)
        mask = torch.tensor([True, False, True, True])
        metrics.moments("sign/vals", vals, mask)
        metrics.covariance("pair/cov", vals, vals * 2.0 + 1.0, mask)
        metrics.percentile("lat/p50", torch.tensor(42.0), 50.0)

    monkeypatch.setattr(wm_mod, "is_multi_rank_run", lambda: False)
    m_single = WorldMetrics()
    _populate(m_single)
    out_single = m_single.flush()

    monkeypatch.setattr(wm_mod, "is_multi_rank_run", lambda: True)
    monkeypatch.setattr(wm_mod, "collective_device", lambda group=None: torch.device("cpu"))
    monkeypatch.setattr(wm_mod.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(wm_mod.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(
        wm_mod.dist,
        "all_gather_object",
        lambda out_list, payload, group=None: out_list.__setitem__(0, payload),
    )
    m_multi = WorldMetrics()
    _populate(m_multi)
    out_multi = m_multi.flush()

    assert set(out_single.keys()) == set(out_multi.keys())
    for key in out_single:
        assert out_single[key] == out_multi[key], f"mismatch for {key}: {out_single[key]} != {out_multi[key]}"


def test_single_rank_all_reduce_columns_skips_duplicate_column_staging(monkeypatch):
    monkeypatch.setattr(wm_mod, "is_multi_rank_run", lambda: False)
    records = {
        "loss": ("sum", [(torch.tensor(2.5, dtype=torch.float64),)]),
        "peak": ("max", [(torch.tensor(9.0, dtype=torch.float64),)]),
    }
    fold = _RankFold(records)
    layout = (("loss", "sum"), ("peak", "max"))

    def _boom(*_args, **_kwargs):
        raise AssertionError("_column must not run again inside single-rank _all_reduce_columns")

    monkeypatch.setattr(wm_mod, "_column", _boom)
    hdr, sums, maxes = wm_mod._all_reduce_columns(fold, [1.0], layout, None)
    assert hdr == [1.0]
    assert sums == [2.5]
    assert maxes == [9.0]


def test_single_rank_world_sums_skips_device_staging_and_distributed(monkeypatch):
    monkeypatch.setattr(wm_mod, "is_multi_rank_run", lambda: False)

    def _no_column(*_args, **_kwargs):
        raise AssertionError("_column must not be called for scalar/CPU single-rank world_sums")

    def _no_all_reduce(*_args, **_kwargs):
        raise AssertionError("dist.all_reduce must not be called on single rank")

    monkeypatch.setattr(wm_mod, "_column", _no_column)
    monkeypatch.setattr(wm_mod.dist, "all_reduce", _no_all_reduce)
    out = world_sums([1, 2.5, torch.tensor(3.75), torch.tensor(-0.5, dtype=torch.float64)])
    assert out == [1.0, 2.5, 3.75, -0.5]
    assert all(type(v) is float for v in out)


def test_record_moments_batch_is_bit_exact_to_scalar_moments(monkeypatch):
    monkeypatch.setattr(wm_mod, "is_multi_rank_run", lambda: False)
    vals = torch.tensor(
        [
            [-1.2, -0.4, -2.5, -0.1],
            [-3.0, -0.4, -5.0, -0.1],
            [0.8, -0.3, -1.7, 0.9],
        ],
        dtype=torch.float64,
    )
    masks = torch.tensor(
        [
            [True, False, False, True],
            [False, True, True, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    keys = ["positive/logps", "negative/logps", "empty/pg_objective"]

    m_ref = WorldMetrics()
    for i, key in enumerate(keys):
        m_ref.moments(key, vals[i], masks[i])
    out_ref = m_ref.flush()

    inside = torch.where(masks, vals, 0.0)
    totals = inside.sum(dim=1)
    squares = (inside * inside).sum(dim=1)
    counts = masks.sum(dim=1, dtype=torch.float64)
    lows = torch.where(masks, vals, math.inf).amin(dim=1)
    highs = torch.where(masks, vals, -math.inf).amax(dim=1)

    m_batch = WorldMetrics()
    m_batch.record_moments_batch(keys, totals, squares, counts, lows, highs)
    out_batch = m_batch.flush()

    assert set(out_batch.keys()) == set(out_ref.keys())
    for key in out_ref:
        assert out_batch[key] == pytest.approx(out_ref[key], rel=0.0, abs=0.0), (
            f"bit mismatch for {key}: {out_batch[key]} != {out_ref[key]}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
