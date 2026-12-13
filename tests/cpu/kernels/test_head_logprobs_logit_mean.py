"""Tests for detached per-row mean logit accumulation in :func:`chunked_head_logprobs_with_logit_mean`."""

import pytest
import torch

from halo.kernels.head_logprobs import (
    LowRankDelta,
    chunked_head_logprobs,
    chunked_head_logprobs_with_logit_mean,
)


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("logit_scale", [None, 0.5])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_lora", [False, True])
def test_chunked_head_logit_mean_matches_reference_and_preserves_gradients(softcap, logit_scale, with_bias, with_lora):
    torch.manual_seed(0)
    rows, hidden_dim, vocab = 9, 16, 40
    hidden = torch.randn(rows, hidden_dim, requires_grad=True)
    weight = torch.randn(vocab, hidden_dim, requires_grad=True)
    bias = torch.randn(vocab, requires_grad=True) if with_bias else None
    targets = torch.randint(0, vocab, (rows,))

    low_rank = []
    if with_lora:
        inp = torch.randn(rows, hidden_dim, requires_grad=True)
        down = torch.randn(4, hidden_dim, requires_grad=True)
        up = torch.randn(vocab, 4, requires_grad=True)
        low_rank.append(LowRankDelta(inp, down, up, scaling=0.25))

    logits = hidden @ weight.t()
    for delta in low_rank:
        logits = logits + (delta.inputs @ delta.down.t() @ delta.up.t()) * delta.scaling
    if bias is not None:
        logits = logits + bias
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    expected_mean = logits.mean(dim=-1).detach()

    logps, entropy, logit_mean = chunked_head_logprobs_with_logit_mean(
        hidden,
        weight,
        targets,
        bias,
        temperature=1.0,
        logit_scale=logit_scale,
        softcap=softcap,
        compute_entropy=True,
        low_rank=low_rank,
    )
    assert not logit_mean.requires_grad
    assert torch.allclose(logit_mean, expected_mean, atol=1e-5, rtol=1e-5)

    upstream = torch.randn_like(logps)
    logps.backward(upstream)
    grads_with_mean = [
        hidden.grad.clone(),
        weight.grad.clone(),
        None if bias is None else bias.grad.clone(),
        *[t.grad.clone() for d in low_rank for t in (d.inputs, d.down, d.up)],
    ]

    hidden.grad = weight.grad = None
    if bias is not None:
        bias.grad = None
    for d in low_rank:
        d.inputs.grad = d.down.grad = d.up.grad = None

    ref_logps, ref_entropy = chunked_head_logprobs(
        hidden,
        weight,
        targets,
        bias,
        temperature=1.0,
        logit_scale=logit_scale,
        softcap=softcap,
        compute_entropy=True,
        low_rank=low_rank,
    )
    ref_logps.backward(upstream)
    grads_ref = [
        hidden.grad,
        weight.grad,
        None if bias is None else bias.grad,
        *[t.grad for d in low_rank for t in (d.inputs, d.down, d.up)],
    ]

    assert torch.allclose(logps.detach(), ref_logps.detach(), atol=1e-6, rtol=1e-6)
    assert torch.allclose(entropy, ref_entropy, atol=1e-6, rtol=1e-6)
    for got, want in zip(grads_with_mean, grads_ref, strict=True):
        if want is None:
            assert got is None
        else:
            assert torch.allclose(got, want, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
