"""CPU unit tests for the standalone opt-hf-v2 kernel modules (Wave 2A)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.direct_grad_linear import GradArena, compute_arena_layout, direct_linear
from halo.kernels.quack_grpo_head import (
    FullHeadGraph2Workspace,
    estimate_full_head_peak_bytes,
    plain_head_eligible,
    quack_ce_fwd_available,
    quack_grpo_head_logprobs,
    quack_scaled_exp_available,
    scaled_exp_padded_rows,
    triton_full_head_logprobs,
)
from halo.kernels.quack_mlp import quack_gated_mlp, quack_mlp_available, warm_quack_mlp
from halo.kernels.quack_rmsnorm import quack_residual_rmsnorm, quack_rmsnorm_available, warm_quack_rmsnorm
from halo.kernels.tied_embed_backward import TiedEmbeddingFunction, tied_embedding


def test_compute_arena_layout_zero_padding_when_aligned():
    p0 = torch.nn.Parameter(torch.empty(16, 16, dtype=torch.bfloat16))  # 256 % 128 == 0
    p1 = torch.nn.Parameter(torch.empty(32, 16, dtype=torch.bfloat16))  # 512 % 128 == 0
    total, slices = compute_arena_layout([p0, p1], alignment=128)
    assert total == 256 + 512
    assert slices == [(0, 256), (256, 768)]


def test_compute_arena_layout_pads_unaligned_params_and_keeps_norm_exact():
    p0 = torch.nn.Parameter(torch.empty(10, 10, dtype=torch.bfloat16))  # 100 -> pad 28 -> 128
    p1 = torch.nn.Parameter(torch.empty(12, 12, dtype=torch.bfloat16))  # 144 -> pad 112 -> 256
    p2 = torch.nn.Parameter(torch.empty(8, 16, dtype=torch.bfloat16))  # 128 -> pad 0 -> 128
    total, slices = compute_arena_layout([p0, p1, p2], alignment=128)
    assert total == 128 + 256 + 128
    assert slices == [(0, 100), (128, 272), (384, 512)]
    assert all(start % 128 == 0 for start, _ in slices)

    arena = GradArena([p0, p1, p2], dtype=torch.bfloat16, device="cpu")
    assert arena.linear_arena.numel() == total
    for p in (p0, p1, p2):
        assert p.grad is arena.grad_buf_for(p)
        p.grad.copy_(torch.randn_like(p))

    # Padding gaps must stay strictly zero and contribute 0.0 to L2 norm.
    assert torch.all(arena.linear_arena[100:128] == 0)
    assert torch.all(arena.linear_arena[272:384] == 0)
    expected = sum(p.grad.float().pow(2).sum() for p in (p0, p1, p2))
    actual = arena.arena_total_norm_sq()
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_grad_arena_zero_step_scratch_and_grad_identity():
    w = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    nw = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    arena = GradArena([w], [nw], dtype=torch.bfloat16, device="cpu")

    w_grad_ref = w.grad
    nw_grad_ref = nw.grad
    arena.linear_arena.fill_(3.0)
    arena.norm_arena.fill_(2.0)
    arena.norm_sq_buf.fill_(5.0)

    arena.zero_step_scratch(zero_linear=False)
    assert torch.all(arena.norm_arena == 0)
    assert torch.all(arena.norm_sq_buf == 0)
    assert torch.all(arena.linear_arena == 3.0)

    arena.zero_step_scratch(zero_linear=True)
    assert torch.all(arena.linear_arena == 0)

    arena.bind_grads()
    assert w.grad is w_grad_ref
    assert nw.grad is nw_grad_ref


def test_direct_linear_overwrite_nan_safe_accumulate_and_l2_norm_parity():
    torch.manual_seed(0)
    w0 = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.bfloat16))
    w1 = torch.nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16))
    nw = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    lm_w = torch.nn.Parameter(torch.randn(64, 16, dtype=torch.bfloat16))

    arena = GradArena(
        [w0, w1],
        [nw],
        lm_head_param=lm_w,
        dtype=torch.bfloat16,
        device="cpu",
        overwrite=True,
        use_l2_norm=True,
    )

    # Seed linear_arena with NaNs to confirm overwrite=True mm(..., out=buf) is NaN-safe.
    arena.linear_arena.fill_(float("nan"))
    arena.zero_step_scratch(zero_linear=False)

    x = torch.randn(2, 6, 16, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w0_ref = torch.nn.Parameter(w0.detach().clone())
    w1_ref = torch.nn.Parameter(w1.detach().clone())

    h = direct_linear(x, w0, arena.grad_buf_for(w0), arena, layer_idx=0, slot_idx=arena.slot_for(w0))
    y = direct_linear(h, w1, arena.grad_buf_for(w1), arena, layer_idx=0, slot_idx=arena.slot_for(w1))
    y_ref = F.linear(F.linear(x_ref, w0_ref), w1_ref)

    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)

    assert torch.equal(y, y_ref)
    assert torch.allclose(x.grad.float(), x_ref.grad.float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(w0.grad.float(), w0_ref.grad.float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(w1.grad.float(), w1_ref.grad.float(), rtol=1e-2, atol=1e-2)
    assert not torch.isnan(w0.grad).any()
    assert not torch.isnan(w1.grad).any()

    # Populate lm_head + norm + extra fallback grad, then verify OPT-27 matches OPT-02 v2 & stock fp32 norm.
    lm_w.grad.copy_(torch.randn_like(lm_w))
    nw.grad.copy_(torch.randn_like(nw))
    fallback = torch.randn(24, dtype=torch.bfloat16)

    norm_opt27 = arena.finalize_total_norm_sq(lm_w.grad, fallback_grads=(fallback,))
    norm_opt02 = arena.arena_total_norm_sq(fallback_grads=(fallback,))
    norm_stock = sum(g.float().pow(2).sum() for g in (w0.grad, w1.grad, lm_w.grad, nw.grad, fallback))
    assert torch.allclose(norm_opt27, norm_stock, rtol=1e-5, atol=1e-5)
    assert torch.allclose(norm_opt02, norm_stock, rtol=1e-5, atol=1e-5)

    # Accumulate mode (overwrite=False / grad_accum > 1).
    arena.overwrite = False
    arena.zero_step_scratch(zero_linear=True)
    x1 = torch.randn(4, 16, dtype=torch.bfloat16)
    x2 = torch.randn(4, 16, dtype=torch.bfloat16)
    g1 = torch.randn(4, 32, dtype=torch.bfloat16)
    g2 = torch.randn(4, 32, dtype=torch.bfloat16)
    direct_linear(x1, w0, arena.grad_buf_for(w0), arena).backward(g1)
    direct_linear(x2, w0, arena.grad_buf_for(w0), arena).backward(g2)
    ref_accum = torch.mm(g1.t(), x1) + torch.mm(g2.t(), x2)
    assert torch.allclose(w0.grad.float(), ref_accum.float(), rtol=1e-2, atol=1e-2)


def test_opt26_ring_fence_bookkeeping_holds_both_dy_and_x():
    params = [torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16)) for _ in range(5)]
    arena = GradArena(
        params,
        dtype=torch.bfloat16,
        device="cpu",
        overlap_enabled=True,
        use_l2_norm=True,
        ring_depth=2,
    )
    arena.begin_backward()
    arena.record_lm_head_dw_event(hold_tensors=(torch.empty(4),))
    assert arena.lm_head_pending

    # Walk layers 4 -> 3 -> 2 -> 1 -> 0 with two linear writes per layer.
    for layer_idx in (4, 3, 2, 1, 0):
        buf = arena.grad_buf_for(params[layer_idx])
        slot = arena.slot_for(params[layer_idx])
        dy_a, x_a = torch.randn(8, 16, dtype=torch.bfloat16), torch.randn(8, 16, dtype=torch.bfloat16)
        dy_b, x_b = torch.randn(8, 16, dtype=torch.bfloat16), torch.randn(8, 16, dtype=torch.bfloat16)
        arena.enqueue_dw(lambda b=buf, d=dy_a, x=x_a: torch.mm(d.t(), x, out=b), (dy_a, x_a), layer_idx, slot, buf)
        arena.enqueue_dw(lambda b=buf, d=dy_b, x=x_b: torch.mm(d.t(), x, out=b), (dy_b, x_b), layer_idx, slot, buf)
        assert arena.current_layer == layer_idx
        assert arena.live_ring_len <= arena.ring_depth
        # Current layer holds both (dy, x) pairs (4 tensors) plus up to ring_depth * 4 previous tensors.
        assert arena.pending_hold_count == 4 * (1 + arena.live_ring_len)

    assert arena.live_ring_len == 2
    arena.end_backward()
    assert arena.live_ring_len == 0
    assert arena.pending_hold_count == 0
    assert arena.current_layer == -1
    assert not arena.lm_head_pending


@pytest.mark.parametrize("mode", ["remapped_dense", "triton_sorted"])
def test_tied_embedding_cpu_parity_and_arena_direct_accumulation(mode: str):
    torch.manual_seed(7)
    vocab_size, hidden = 128, 32
    pad_idx = 0
    weight = torch.nn.Parameter(torch.randn(vocab_size, hidden, dtype=torch.bfloat16))
    weight_ref = torch.nn.Parameter(weight.detach().clone())

    # Include repeated IDs and padding_idx.
    ids = torch.tensor([[0, 5, 5, 17, 17, 17, 42, 0, 99, 5]], dtype=torch.long)
    grad_out = torch.randn(1, ids.shape[1], hidden, dtype=torch.bfloat16)

    # Case 1: standalone (no grad_buf).
    out = tied_embedding(ids, weight, padding_idx=pad_idx, mode=mode)
    out_ref = F.embedding(ids, weight_ref, padding_idx=pad_idx)
    weight_f32 = torch.nn.Parameter(weight.detach().float())
    F.embedding(ids, weight_f32, padding_idx=pad_idx).backward(grad_out.float())
    expected_fp32_acc = weight_f32.grad.to(torch.bfloat16)

    assert torch.equal(out, out_ref)
    out.backward(grad_out)
    out_ref.backward(grad_out)
    assert torch.all(weight.grad[pad_idx] == 0)
    if mode == "remapped_dense":
        assert torch.equal(weight.grad, weight_ref.grad)
        expected_embed_grad = weight_ref.grad
    else:
        # triton_sorted accumulates runs in fp32 (matching CUDA aten::embedding_dense_backward).
        assert torch.equal(weight.grad, expected_fp32_acc)
        assert torch.allclose(weight.grad.float(), weight_ref.grad.float(), rtol=2e-2, atol=2e-2)
        expected_embed_grad = expected_fp32_acc

    # Case 2: tied with GradArena lm_head_buf + pending lm_head dw event.
    lm_w = torch.nn.Parameter(weight.detach().clone())
    arena = GradArena([], lm_head_param=lm_w, dtype=torch.bfloat16, device="cpu", overlap_enabled=True)
    initial_lm_grad = torch.randn_like(lm_w)
    arena.lm_head_buf.copy_(initial_lm_grad)
    lm_grad_ref = lm_w.grad
    arena.record_lm_head_dw_event()
    assert arena.lm_head_pending

    out2 = TiedEmbeddingFunction.apply(ids, lm_w, pad_idx, False, mode, arena.lm_head_buf, arena, 512)
    out2.backward(grad_out)

    assert not arena.lm_head_pending
    assert lm_w.grad is lm_grad_ref
    expected_tied = initial_lm_grad + expected_embed_grad
    assert torch.equal(lm_w.grad, expected_tied)


def test_tied_embedding_rejects_unknown_mode():
    w = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    ids = torch.tensor([1, 2], dtype=torch.long)
    with pytest.raises(ValueError, match="unsupported tied embedding backward mode"):
        tied_embedding(ids, w, mode="invalid_mode")


def test_quack_capability_probes_return_bool_without_crashing():
    for result in (
        quack_rmsnorm_available(),
        quack_rmsnorm_available("cpu"),
        quack_mlp_available(),
        quack_mlp_available("cpu"),
        quack_ce_fwd_available(),
        quack_ce_fwd_available("cpu"),
        quack_scaled_exp_available(),
        quack_scaled_exp_available("cpu", vocab_size=151936, hidden_size=2560),
        warm_quack_rmsnorm(128, device="cpu"),
        warm_quack_mlp(128, 256, device="cpu"),
    ):
        assert isinstance(result, bool)
        assert result is False


def test_quack_rmsnorm_and_mlp_cpu_fallback_parity_with_arena():
    torch.manual_seed(11)
    hidden, inter = 32, 64
    norm_w = torch.nn.Parameter(torch.randn(hidden, dtype=torch.bfloat16))
    w_gu = torch.nn.Parameter(torch.randn(2 * inter, hidden, dtype=torch.bfloat16))
    w_down = torch.nn.Parameter(torch.randn(hidden, inter, dtype=torch.bfloat16))

    arena = GradArena(
        [w_gu, w_down],
        [norm_w],
        dtype=torch.bfloat16,
        device="cpu",
        overwrite=True,
        overlap_enabled=True,
        use_l2_norm=True,
    )
    arena.begin_backward()

    delta = torch.randn(2, 5, hidden, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 5, hidden, dtype=torch.bfloat16, requires_grad=True)
    normed, new_res = quack_residual_rmsnorm(
        delta, norm_w, residual=res, eps=1e-6, norm_grad_buf=arena.grad_buf_for(norm_w)
    )
    mlp_out = quack_gated_mlp(
        normed,
        w_gu,
        w_down,
        grad_buf_gu=arena.grad_buf_for(w_gu),
        grad_buf_down=arena.grad_buf_for(w_down),
        arena=arena,
        layer_idx=0,
        slot_gu=arena.slot_for(w_gu),
        slot_down=arena.slot_for(w_down),
    )
    dy = torch.randn_like(mlp_out)
    dres = torch.randn_like(new_res)
    (mlp_out * dy).sum().add((new_res * dres).sum()).backward()
    arena.end_backward()

    # Reference PyTorch implementation.
    delta_ref = delta.detach().clone().requires_grad_(True)
    res_ref = res.detach().clone().requires_grad_(True)
    norm_w_ref = torch.nn.Parameter(norm_w.detach().clone())
    w_gu_ref = torch.nn.Parameter(w_gu.detach().clone())
    w_down_ref = torch.nn.Parameter(w_down.detach().clone())

    new_res_ref = (res_ref.float() + delta_ref.float()).to(torch.bfloat16)
    nr_f = new_res_ref.float()
    normed_ref = (nr_f * torch.rsqrt(nr_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm_w_ref.float()).to(
        torch.bfloat16
    )
    gate_ref, up_ref = F.linear(normed_ref, w_gu_ref).chunk(2, dim=-1)
    mlp_ref = F.linear((F.silu(gate_ref.float()) * up_ref.float()).to(torch.bfloat16), w_down_ref)
    (mlp_ref * dy).sum().add((new_res_ref * dres).sum()).backward()

    assert torch.equal(new_res, new_res_ref)
    assert torch.equal(normed, normed_ref)
    assert torch.allclose(mlp_out.float(), mlp_ref.float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(delta.grad.float(), delta_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(res.grad.float(), res_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(norm_w.grad.float(), norm_w_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(w_gu.grad.float(), w_gu_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(w_down.grad.float(), w_down_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(arena.finalize_total_norm_sq(), arena.arena_total_norm_sq(), rtol=1e-5, atol=1e-5)


def test_opt34_pad_length_and_peak_bytes_helpers():
    assert scaled_exp_padded_rows(0) == 0
    assert scaled_exp_padded_rows(1) == 128
    assert scaled_exp_padded_rows(128) == 128
    assert scaled_exp_padded_rows(129) == 256
    assert scaled_exp_padded_rows(330) == 384
    assert scaled_exp_padded_rows(2620) == 2688
    with pytest.raises(ValueError, match="align must be positive"):
        scaled_exp_padded_rows(10, align=0)

    assert estimate_full_head_peak_bytes(2620, 151936, scaled_exp=False) == 2620 * 151936 * 6
    assert estimate_full_head_peak_bytes(2620, 151936, scaled_exp=True) == 2688 * 151936 * 2


def test_plain_head_eligible_guards():
    h = torch.randn(32, 64, dtype=torch.bfloat16)
    w = torch.randn(256, 64, dtype=torch.bfloat16)
    t = torch.randint(0, 256, (32,), dtype=torch.long)

    # Default require_cuda=True rejects CPU tensors.
    assert not plain_head_eligible(h, w, t)

    # With require_cuda=False, plain bf16/fp16 passes.
    assert plain_head_eligible(h, w, t, require_cuda=False)
    assert plain_head_eligible(h, w, t, logit_scale=1.0, require_cuda=False)
    assert plain_head_eligible(h, w, t, scaled_exp=True, require_cuda=False)

    # Each unsupported feature must fall back cleanly.
    assert not plain_head_eligible(h, w, t, bias=torch.zeros(256, dtype=torch.bfloat16), require_cuda=False)
    assert not plain_head_eligible(h, w, t, softcap=30.0, require_cuda=False)
    assert not plain_head_eligible(h, w, t, temperature=0.8, require_cuda=False)
    assert not plain_head_eligible(h, w, t, logit_scale=0.5, require_cuda=False)
    assert not plain_head_eligible(h, w, t, compute_entropy=True, require_cuda=False)
    assert not plain_head_eligible(h, w, t, low_rank=(object(),), require_cuda=False)
    assert not plain_head_eligible(h, w, t.unsqueeze(1), require_cuda=False)
    assert not plain_head_eligible(h.float(), w.float(), t, require_cuda=False)
    assert not plain_head_eligible(h, w, t, max_logits_bytes=1024, require_cuda=False)
    assert not plain_head_eligible(h.half(), w.half(), t, scaled_exp=True, require_cuda=False)
    assert not plain_head_eligible(
        h, torch.randn(200, 64, dtype=torch.bfloat16), t, scaled_exp=True, require_cuda=False
    )


def test_full_head_logprobs_and_graph2_workspace_cpu_parity_zero_pad_leak():
    torch.manual_seed(19)
    c_real, c_bucket, vocab, hidden = 19, 32, 256, 32
    h = torch.randn(c_real, hidden, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.randn(vocab, hidden, dtype=torch.bfloat16))
    targets = torch.randint(0, vocab, (c_real,), dtype=torch.long)
    targets[-1] = -100  # ignored row

    arena = GradArena([], lm_head_param=w, dtype=torch.bfloat16, device="cpu")
    logps = quack_grpo_head_logprobs(h, w, targets, grad_buf_lm_head=arena.lm_head_buf, arena=arena)
    dlogps = torch.randn(c_real, dtype=torch.float32)
    dlogps[-1] = 0.0
    logps.backward(dlogps)

    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = torch.nn.Parameter(w.detach().clone())
    logits_ref = torch.mm(h_ref.float(), w_ref.float().t())
    lp_all = F.log_softmax(logits_ref, dim=-1)
    valid = targets >= 0
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    logps_ref = torch.where(valid, lp_all.gather(1, safe_t.unsqueeze(1)).squeeze(1), 0.0)
    logps_ref.backward(dlogps)

    assert torch.allclose(logps, logps_ref, rtol=1e-5, atol=1e-5)
    assert logps[-1].item() == 0.0
    assert torch.allclose(h.grad.float(), h_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(w.grad.float(), w_ref.grad.float(), rtol=2e-2, atol=2e-2)

    # Graph 2 static workspace parity & zero pad leak.
    targets_clean = torch.randint(0, vocab, (c_real,), dtype=torch.long)
    mask_real = torch.ones(c_real, dtype=torch.float32)
    adv_real = torch.randn(c_real, dtype=torch.float32)
    ws = FullHeadGraph2Workspace(c_bucket, vocab, hidden, dtype=torch.bfloat16, device="cpu")
    ws.stage_inputs(h.detach(), targets_clean, mask_real, adv_real)
    dw_g2 = torch.empty_like(w)
    ws.run_full_step(w.detach(), dw_g2, min_logp=-20.0)

    # Strict zero pad leak in dlogps and dh tail rows.
    assert torch.all(ws.dlogps_buf[c_real:] == 0.0)
    assert torch.all(ws.dh_buf[c_real:] == 0.0)

    # Compare against unpadded triton_full_head_logprobs + DAPO loss.
    h_unpad = h.detach().clone().requires_grad_(True)
    w_unpad = torch.nn.Parameter(w.detach().clone())
    lp_unpad = triton_full_head_logprobs(h_unpad, w_unpad, targets_clean)
    loss_unpad = ((-torch.clamp(lp_unpad, min=-20.0) * adv_real) * mask_real).sum() / mask_real.sum()
    loss_unpad.backward()

    assert torch.allclose(ws.loss_buf, loss_unpad, rtol=1e-6, atol=1e-6)
    assert torch.equal(ws.dh_buf[:c_real], h_unpad.grad)
    assert torch.equal(dw_g2, w_unpad.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
