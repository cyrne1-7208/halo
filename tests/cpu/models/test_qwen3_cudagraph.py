"""Bucket ladders, eligibility guards and the in-graph DAPO loss of the Qwen3 two-graph runner."""

import pytest
import torch

from halo.kernels.packed_dapo_loss import packed_offline_dapo_loss
from halo.kernels.quack_grpo_head import FullHeadGraph2Workspace
from halo.models.families import qwen3_cudagraph
from halo.models.families.qwen3_cudagraph import (
    Qwen3TwoGraphRunner,
    backbone_bucket_ladder,
    head_bucket_ladder,
    select_bucket,
)

_OK = {"loss_type": "dapo", "pg_objective": "standard", "kl_beta": 0.0}


def test_backbone_ladder_filters_and_extends():
    assert backbone_bucket_ladder() == (256, 512, 768, 1024, 1536)
    assert backbone_bucket_ladder(800) == (256, 512, 768)
    assert backbone_bucket_ladder(2600) == (256, 512, 768, 1024, 1536, 2048, 2560)


def test_head_ladder_is_128_aligned_and_filtered():
    assert head_bucket_ladder() == (128, 256, 384, 512, 768, 1024, 1280)
    assert head_bucket_ladder(500) == (128, 256, 384)
    assert all(b % 128 == 0 for b in head_bucket_ladder(4096))


def test_select_bucket():
    ladder = (128, 256, 384)
    assert select_bucket(1, ladder) == 128
    assert select_bucket(128, ladder) == 128
    assert select_bucket(129, ladder) == 256
    assert select_bucket(385, ladder) is None


def test_can_run_accepts_plain_dapo():
    runner = Qwen3TwoGraphRunner(device="cpu")
    assert runner.can_run(1536, 1280, 1, **_OK)
    assert runner.can_run(300, 100, 1, **_OK)
    assert runner.can_run(300, 100, 1, **{**_OK, "pg_objective": "prob_weighted"})


def test_reinforce_alias_matches_log():
    runner = Qwen3TwoGraphRunner(pg_objective="reinforce", device="cpu")
    assert runner.can_run(300, 100, 1, loss_type="dapo", pg_objective="reinforce", kl_beta=0.0)
    assert runner.can_run(300, 100, 1, loss_type="dapo", pg_objective="log", kl_beta=0.0)
    assert not runner.can_run(300, 100, 1, **_OK)


@pytest.mark.parametrize(
    ("shape", "overrides"),
    [
        ((1537, 100, 1), {}),
        ((1536, 1281, 1), {}),
        ((300, 0, 1), {}),
        ((300, 100, 2), {}),
        ((300, 100, 0), {}),
        ((100, 100, 1), {}),
        ((300, 100, 1), {"loss_type": "grpo"}),
        ((300, 100, 1), {"pg_objective": "log"}),
        ((300, 100, 1), {"kl_beta": 0.04}),
        ((300, 100, 1), {"compute_entropy": True}),
        ((300, 100, 1), {"has_bias": True}),
        ((300, 100, 1), {"softcap": 30.0}),
        ((300, 100, 1), {"temperature": 0.7}),
        ((300, 100, 1), {"has_lora": True}),
    ],
)
def test_can_run_refuses(shape, overrides):
    runner = Qwen3TwoGraphRunner(device="cpu")
    assert not runner.can_run(*shape, **{**_OK, **overrides})


def test_can_run_honours_max_docs_and_limits():
    runner = Qwen3TwoGraphRunner(max_backbone_tokens=512, max_head_comp=256, max_docs=2, device="cpu")
    assert runner.can_run(500, 200, 2, **_OK)
    assert not runner.can_run(600, 200, 1, **_OK)
    assert not runner.can_run(500, 300, 1, **_OK)


def test_unsupported_pg_objective_raises():
    with pytest.raises(ValueError, match="pg_objective"):
        Qwen3TwoGraphRunner(pg_objective="ppo", device="cpu")


@pytest.mark.parametrize("pg_objective", ["standard", "log"])
@pytest.mark.parametrize("min_log_prob", [None, -3.0])
@pytest.mark.parametrize("advantage", [1.5, -0.8])
def test_in_graph_dapo_matches_packed_reference(pg_objective, min_log_prob, advantage):
    torch.manual_seed(0)
    c_real, c_bucket = 37, 128
    ws = FullHeadGraph2Workspace(c_bucket, 64, 16, device="cpu")
    lp_real = -torch.rand(c_real) * 6.0
    ws.logps_buf.fill_(-50.0)
    ws.logps_buf[:c_real] = lp_real
    ws.mask_buf.zero_()
    ws.mask_buf[:c_real] = 1.0
    ws.adv_buf.zero_()
    ws.adv_buf[:c_real] = advantage
    min_logp = torch.tensor([float("-inf") if min_log_prob is None else min_log_prob])
    inv_norm = torch.tensor([1.0 / c_real])
    sums = torch.zeros(3, dtype=torch.float64)

    qwen3_cudagraph._packed_dapo_into(ws, min_logp, inv_norm, sums, pg_objective == "standard")

    lp_ref = lp_real.clone().requires_grad_(True)
    loss_ref, sign_rows = packed_offline_dapo_loss(
        lp_ref,
        torch.tensor([advantage]),
        comp_cu_seqlens=torch.tensor([0, c_real]),
        pg_objective=pg_objective,
        min_log_prob=min_log_prob,
    )
    loss_ref.backward()
    torch.testing.assert_close(ws.loss_buf, loss_ref.detach())
    torch.testing.assert_close(ws.dlogps_buf[:c_real], lp_ref.grad)
    assert torch.count_nonzero(ws.dlogps_buf[c_real:]) == 0
    torch.testing.assert_close(sums, sign_rows[:, 0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
