"""CPU unit tests for shared-prefix layout construction and per-pair matmul attention equivalence."""

import pytest
import torch
import torch.nn.functional as F

from halo.models.attention import sdpa_flex_sliding as sfs
from halo.models.prefix_fork import build_shared_prefix_layout, shared_prefix_global_score_bytes


def test_build_shared_prefix_layout_rejects_empty_segments():
    with pytest.raises(ValueError, match="strictly positive"):
        build_shared_prefix_layout([], "cpu")
    with pytest.raises(ValueError, match="strictly positive"):
        build_shared_prefix_layout([(0, 3, 2)], "cpu")
    with pytest.raises(ValueError, match="strictly positive"):
        build_shared_prefix_layout([(4, 2, 0)], "cpu")


def test_shared_prefix_global_score_bytes_counts_pc_and_rejected_scores():
    # Pair (P=4, C=3, R=2): (4+3)^2 + 2*(4+2) = 49 + 12 = 61 scores per head.
    assert shared_prefix_global_score_bytes([(4, 3, 2)], heads=16, bytes_per_score=6) == 61 * 16 * 6


def test_shared_prefix_matmul_global_matches_separate_causal_sdpa_forward_and_backward(monkeypatch):
    """For both regular and length-1 segments under GQA, shared-prefix per-pair matmul attention produces the same
    outputs and exact summed prompt KV gradients as running chosen and rejected as separate causal sequences."""
    monkeypatch.setattr(sfs, "bmm_fp32", lambda a, b: torch.bmm(a.float(), b.float()))
    torch.manual_seed(7)
    pairs = [(5, 3, 4), (1, 1, 1), (3, 6, 2)]
    heads, kv_heads, dim = 4, 2, 16
    scale = dim**-0.5

    layout = build_shared_prefix_layout(pairs, "cpu")
    n = layout.total_tokens

    q = torch.randn(1, heads, n, dim, requires_grad=True)
    k = torch.randn(1, kv_heads, n, dim, requires_grad=True)
    v = torch.randn(1, kv_heads, n, dim, requires_grad=True)

    out = sfs._shared_prefix_matmul_global_attention(q, k, v, layout, scale)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    # Reference: run [prompt, chosen] and [prompt, rejected] separately, summing gradients into the shared prompt.
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    ref_parts = []
    offset = 0
    for p, c, r in pairs:
        pc_end = offset + p + c
        end = pc_end + r
        o_pc = F.scaled_dot_product_attention(
            q_ref[:, :, offset:pc_end],
            k_ref[:, :, offset:pc_end],
            v_ref[:, :, offset:pc_end],
            is_causal=True,
            scale=scale,
            enable_gqa=True,
        ).transpose(1, 2)
        q_pr = torch.cat([q_ref[:, :, offset : offset + p], q_ref[:, :, pc_end:end]], dim=-2)
        k_pr = torch.cat([k_ref[:, :, offset : offset + p], k_ref[:, :, pc_end:end]], dim=-2)
        v_pr = torch.cat([v_ref[:, :, offset : offset + p], v_ref[:, :, pc_end:end]], dim=-2)
        o_pr = F.scaled_dot_product_attention(
            q_pr, k_pr, v_pr, is_causal=True, scale=scale, enable_gqa=True
        ).transpose(1, 2)
        # Prompt output comes once from o_pc; rejected completion output is the tail of o_pr.
        ref_parts.extend((o_pc, o_pr[:, p:]))
        offset = end

    ref_out = torch.cat(ref_parts, dim=1)
    ref_out.backward(grad_out)

    assert torch.allclose(out.detach(), ref_out.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v.grad, v_ref.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
