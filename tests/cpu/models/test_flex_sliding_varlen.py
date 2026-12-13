#!/usr/bin/env python
"""A maskless packed row whose forward carries varlen kwargs runs its documents on a flash varlen kernel (a sliding
window as ``window_size``) or, on a head wider than flash runs, on per-document mem-efficient attention."""

import pytest
import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import sdpa_flex_sliding
from tests.common.fake_cuda import CudaLike

HEADS, KV_HEADS, DOCUMENTS = 4, 2, (5, 9, 3)
TOTAL = sum(DOCUMENTS)
CU_SEQLENS = torch.tensor([0, 5, 14, 17], dtype=torch.int32)
VARLEN_KWARGS = {"cu_seq_lens_q": CU_SEQLENS, "cu_seq_lens_k": CU_SEQLENS, "max_length_q": 9, "max_length_k": 9}


class _CausalModule(torch.nn.Module):
    is_causal = True


class _RecordingKernel:
    def __init__(self, returns_tuple: bool):
        self.returns_tuple = returns_tuple
        self.calls: list[dict] = []

    def __call__(self, q, k, v, **kwargs):
        self.calls.append({"q": q, "k": k, "v": v, **kwargs})
        out = q + 1
        return (out, torch.zeros(1)) if self.returns_tuple else out


def _row(heads: int, dim: int, dtype=torch.bfloat16, requires_grad=False) -> torch.Tensor:
    return torch.randn(1, heads, TOTAL, dim, dtype=dtype, requires_grad=requires_grad)


def _call(query, key, value, **overrides):
    arguments = {"attention_mask": None, "scaling": 1.0, **VARLEN_KWARGS, **overrides}
    return sdpa_flex_sliding.flex_sliding_attention(
        _CausalModule(), query.as_subclass(CudaLike), key, value, **arguments
    )


@pytest.mark.parametrize("returns_tuple", [False, True], ids=["tensor", "tuple"])
@pytest.mark.parametrize("sliding_window, window_size", [(4, (3, 0)), (None, (-1, -1))], ids=["sliding", "global"])
def test_a_flash_call_gets_the_documents_scale_and_window(monkeypatch, returns_tuple, sliding_window, window_size):
    kernel = _RecordingKernel(returns_tuple)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    query, key, value = _row(HEADS, 16), _row(KV_HEADS, 16), _row(KV_HEADS, 16)

    out, weights = _call(query, key, value, sliding_window=sliding_window)

    (call,) = kernel.calls
    assert call["softmax_scale"] == 1.0 and call["causal"] is True
    assert call["window_size"] == window_size
    assert torch.equal(call["cu_seqlens_q"], CU_SEQLENS) and torch.equal(call["cu_seqlens_k"], CU_SEQLENS)
    assert call["cu_seqlens_q"].dtype == torch.int32
    assert call["cu_seqlens_q"].device == query.device
    assert call["max_seqlen_q"] == 9 and call["max_seqlen_k"] == 9
    assert call["q"].shape == (TOTAL, HEADS, 16) and call["k"].shape == (TOTAL, KV_HEADS, 16)
    assert call["q"].is_contiguous() and call["k"].is_contiguous() and call["v"].is_contiguous()
    assert torch.equal(call["k"], key[0].transpose(0, 1)), "tokens first, heads kept"
    assert weights is None and out.shape == (1, TOTAL, HEADS, 16)
    assert torch.equal(out, (query[0].transpose(0, 1) + 1)[None]), "the kernel's output, not its log-sum-exp"


@pytest.mark.parametrize("fa3_available", [True, False], ids=["fa3", "fa2"])
def test_the_kernel_resolver_prefers_fa3_and_falls_back_to_fa2(monkeypatch, fa3_available):
    fa3, fa2 = object(), object()
    calls = []

    def flash_kernel(attn_impl):
        calls.append(attn_impl)
        if attn_impl == "flash_attention_3" and fa3_available:
            return fa3
        if attn_impl == "flash_attention_2":
            return fa2
        raise ImportError(attn_impl)

    monkeypatch.setattr(sdpa_flex_sliding, "flash_kernel", flash_kernel)
    resolver = sdpa_flex_sliding._flash_varlen_kernel
    resolver.cache_clear()
    try:
        assert resolver() is (fa3 if fa3_available else fa2)
    finally:
        resolver.cache_clear()
    expected = ["flash_attention_3"] if fa3_available else ["flash_attention_3", "flash_attention_2"]
    assert calls == expected


def test_the_key_side_defaults_to_the_query_side(monkeypatch):
    kernel = _RecordingKernel(False)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    query, key, value = _row(HEADS, 16), _row(KV_HEADS, 16), _row(KV_HEADS, 16)

    sdpa_flex_sliding.flex_sliding_attention(
        _CausalModule(),
        query.as_subclass(CudaLike),
        key,
        value,
        attention_mask=None,
        scaling=1.0,
        sliding_window=None,
        cu_seq_lens_q=CU_SEQLENS,
        max_length_q=9,
    )

    (call,) = kernel.calls
    assert torch.equal(call["cu_seqlens_k"], call["cu_seqlens_q"])
    assert call["max_seqlen_k"] == call["max_seqlen_q"]


def test_a_zero_softcap_is_no_softcap(monkeypatch):
    kernel = _RecordingKernel(False)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    query, key, value = _row(HEADS, 16), _row(KV_HEADS, 16), _row(KV_HEADS, 16)

    _call(query, key, value, sliding_window=4, softcap=0.0)

    assert len(kernel.calls) == 1


def test_mixed_inputs_reach_the_flash_kernel_in_the_autocast_dtype(monkeypatch):
    kernel = _RecordingKernel(False)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    query, key = (_row(heads, 16, torch.float32) for heads in (HEADS, KV_HEADS))
    value = _row(KV_HEADS, 16)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        _call(query, key, value, sliding_window=4)

    (call,) = kernel.calls
    assert (call["q"].dtype, call["k"].dtype, call["v"].dtype) == (torch.bfloat16,) * 3


def test_the_opt_out_keeps_the_call_off_the_varlen_kernel(monkeypatch):
    kernel = _RecordingKernel(False)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    monkeypatch.setenv("HALO_FLEX_SLIDING_VARLEN", "0")
    sentinel = object()
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "sdpa", lambda *args, **kwargs: sentinel)
    query, key, value = _row(HEADS, 16), _row(KV_HEADS, 16), _row(KV_HEADS, 16)

    assert _call(query, key, value, sliding_window=4) is sentinel
    assert not kernel.calls


@pytest.mark.parametrize(
    "overrides",
    [
        {"attention_mask": torch.ones(1, 1, TOTAL, TOTAL, dtype=torch.bool)},
        {"dropout": 0.1},
        {"cu_seq_lens_q": None},
        {"softcap": 30.0},
    ],
    ids=["dense_mask", "dropout", "no_cu_seqlens", "softcap"],
)
def test_a_call_the_kwargs_do_not_describe_keeps_off_the_kernel(monkeypatch, overrides):
    kernel = _RecordingKernel(False)
    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    sentinel = object()
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "sdpa", lambda *args, **kwargs: sentinel)
    query, key, value = _row(HEADS, 16), _row(KV_HEADS, 16), _row(KV_HEADS, 16)

    assert _call(query, key, value, **overrides) is sentinel
    assert not kernel.calls


def test_fp32_and_a_missing_kernel_refuse_unmasked_varlen(monkeypatch):
    kernel = _RecordingKernel(False)
    fp32 = (_row(HEADS, 16, torch.float32), _row(KV_HEADS, 16, torch.float32), _row(KV_HEADS, 16, torch.float32))

    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: kernel)
    with pytest.raises(RuntimeError, match="maskless varlen"):
        _call(*fp32, sliding_window=4)
    assert not kernel.calls

    monkeypatch.setattr(sdpa_flex_sliding, "_flash_varlen_kernel", lambda: None)
    half = (_row(HEADS, 16), _row(KV_HEADS, 16), _row(KV_HEADS, 16))
    with pytest.raises(RuntimeError, match="maskless varlen"):
        _call(*half, sliding_window=4)


def _document_mask(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """The block-diagonal causal mask of one flattened row, ``[N, N]``."""
    total = cu_seqlens[-1].item()
    lengths = cu_seqlens.diff()
    document = torch.repeat_interleave(torch.arange(lengths.numel()), lengths.to(torch.long))
    positions = torch.arange(total) - cu_seqlens[document]
    return (document[:, None] == document[None]) & (positions[None] <= positions[:, None])


def _dense_varlen_forward(
    query,
    key,
    value,
    bias,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    custom_mask_type,
    compute_log_sumexp=False,
    *,
    scale=None,
):
    """A CPU stand-in for the CUDA varlen mem-efficient forward: one dense block-diagonal causal pass."""
    assert bias is None and dropout_p == 0.0
    assert custom_mask_type == sdpa_flex_sliding._CAUSAL_FROM_TOP_LEFT
    assert torch.equal(cu_seqlens_q, cu_seqlens_k) and max_seqlen_q == max_seqlen_k
    assert max_seqlen_q == int(cu_seqlens_q.diff().max()) and compute_log_sumexp
    q, k, v = (tensor[0].transpose(0, 1) for tensor in (query, key, value))
    scores = (q @ k.transpose(1, 2)) * scale
    scores = scores.masked_fill(~_document_mask(cu_seqlens_q), float("-inf"))
    logsumexp = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = (probs @ v).transpose(0, 1).unsqueeze(0)
    empty = torch.empty(0, dtype=torch.int64, device=query.device)
    return out, logsumexp.unsqueeze(0), empty, empty, max_seqlen_q, max_seqlen_k


def _dense_varlen_backward(
    grad_out,
    query,
    key,
    value,
    bias,
    out,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    logsumexp,
    dropout_p,
    philox_seed,
    philox_offset,
    custom_mask_type,
    bias_requires_grad,
    *,
    scale=None,
):
    """The matching stand-in backward, computed densely over the same block-diagonal causal mask."""
    assert bias is None and dropout_p == 0.0 and not bias_requires_grad
    assert custom_mask_type == sdpa_flex_sliding._CAUSAL_FROM_TOP_LEFT
    assert torch.equal(cu_seqlens_q, cu_seqlens_k) and max_seqlen_q == max_seqlen_k
    q, k, v, grad = (tensor[0].transpose(0, 1) for tensor in (query, key, value, grad_out))
    scores = (q @ k.transpose(1, 2)) * scale
    scores = scores.masked_fill(~_document_mask(cu_seqlens_q), float("-inf"))
    probs = torch.exp(scores - logsumexp[0, :, :, None])
    grad_probs = grad @ v.transpose(1, 2)
    grad_scores = probs * (grad_probs - (grad_probs * probs).sum(dim=-1, keepdim=True)) * scale
    grads = (
        grad_scores @ k,
        grad_scores.transpose(1, 2) @ q,
        probs.transpose(1, 2) @ grad,
    )
    return *(tensor.transpose(0, 1).unsqueeze(0).contiguous() for tensor in grads), None


@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_wide_global_heads_match_per_document_causal_attention(monkeypatch, scale):
    """The kernel call, GQA repeat, layout and scale match plain causal attention over each document."""
    monkeypatch.setattr(torch.ops.aten, "_efficient_attention_forward", _dense_varlen_forward)
    monkeypatch.setattr(torch.ops.aten, "_efficient_attention_backward", _dense_varlen_backward)
    torch.manual_seed(0)
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    query, key, value = (
        (_row(heads, dim, torch.float32) * 0.02).requires_grad_() for heads in (HEADS, KV_HEADS, KV_HEADS)
    )
    upstream = torch.randn(1, TOTAL, HEADS, dim) * 0.1

    out = sdpa_flex_sliding._varlen_causal_attention(query, key, value, (CU_SEQLENS, 9), scale)
    (out * upstream).sum().backward()

    reference = [t.detach().clone().requires_grad_() for t in (query, key, value)]
    expected = []
    for start, end in zip(CU_SEQLENS.tolist()[:-1], CU_SEQLENS.tolist()[1:], strict=True):
        q, k, v = (t[:, :, start:end] for t in reference)
        expected.append(F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True))
    expected = torch.cat(expected, dim=2).transpose(1, 2)
    (expected * upstream).sum().backward()

    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    for made, wanted in zip((query, key, value), reference, strict=True):
        torch.testing.assert_close(made.grad, wanted.grad, rtol=1e-5, atol=1e-6)


def _wide_row_inputs(dim: int, documents: tuple[int, ...], heads: int = HEADS):
    total = sum(documents)
    cu = torch.tensor([0, *documents], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    shapes = (heads, KV_HEADS, KV_HEADS)
    tensors = [(torch.randn(1, h, total, dim) * 0.02).requires_grad_() for h in shapes]
    return cu, tensors


def test_a_wide_global_call_within_budget_runs_matmul_attention_per_document(monkeypatch):
    def refuse(*args):
        raise AssertionError("within budget, the mem-efficient kernel must not run")

    monkeypatch.setattr(sdpa_flex_sliding, "_varlen_causal_attention", refuse)
    monkeypatch.setattr(
        sdpa_flex_sliding, "bmm_fp32", lambda a, b: torch.bmm(*(t.as_subclass(torch.Tensor).float() for t in (a, b)))
    )
    torch.manual_seed(0)
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    documents = (5, 1, 7)
    cu, (query, key, value) = _wide_row_inputs(dim, documents)
    kwargs = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": max(documents)}
    upstream = torch.randn(1, sum(documents), HEADS, dim) * 0.1

    out, weights = _call(query, key, value, sliding_window=None, scaling=0.25, **kwargs)
    (out * upstream).sum().backward()
    assert weights is None
    # The second layer of the microbatch reads the documents from the cache, not the device.
    assert getattr(cu, sdpa_flex_sliding._VARLEN_DOC_LENGTHS_ATTR) == documents
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: pytest.fail("host read after the first layer"))
    _call(query, key, value, sliding_window=None, scaling=0.25, **kwargs)
    monkeypatch.undo()

    reference = [t.detach().clone().requires_grad_() for t in (query, key, value)]
    expected = []
    for start, end in zip(cu.tolist()[:-1], cu.tolist()[1:], strict=True):
        q, k, v = (t[:, :, start:end] for t in reference)
        expected.append(F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25, enable_gqa=True))
    expected = torch.cat(expected, dim=2).transpose(1, 2)
    (expected * upstream).sum().backward()

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-6)
    for made, wanted in zip((query, key, value), reference, strict=True):
        torch.testing.assert_close(made.grad, wanted.grad, rtol=1e-4, atol=1e-6)


def test_a_wide_global_call_past_the_budget_keeps_the_mem_efficient_kernel(monkeypatch):
    routed = []
    sentinel = object()
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "_varlen_causal_attention",
        lambda q, k, v, documents, scale: routed.append((documents[1], scale)) or sentinel,
    )
    monkeypatch.setattr(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 1)
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    query, key, value = _row(HEADS, dim), _row(KV_HEADS, dim), _row(KV_HEADS, dim)

    assert _call(query, key, value, sliding_window=None) == (sentinel, None)
    assert routed == [(9, 1.0)]


def test_a_wide_global_call_with_distinct_key_boundaries_keeps_the_mem_efficient_kernel(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(sdpa_flex_sliding, "_varlen_causal_attention", lambda *args: sentinel)
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    query, key, value = _row(HEADS, dim), _row(KV_HEADS, dim), _row(KV_HEADS, dim)

    assert _call(query, key, value, sliding_window=None, cu_seq_lens_k=CU_SEQLENS.clone()) == (sentinel, None)


def test_a_wide_sliding_call_refuses():
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    query, key, value = _row(HEADS, dim), _row(KV_HEADS, dim), _row(KV_HEADS, dim)

    with pytest.raises(RuntimeError, match="wide-sliding"):
        _call(query, key, value, sliding_window=4)


@pytest.mark.parametrize(
    "cu, expected",
    [
        (torch.tensor([0, 3, 4], dtype=torch.int32), (3, 1)),
        (torch.tensor([0], dtype=torch.int32), None),
        (torch.tensor([0, 5, 3], dtype=torch.int32), None),
        (torch.zeros(2, 2, dtype=torch.int32), None),
    ],
    ids=["documents", "no_document", "decreasing", "not_1d"],
)
def test_document_lengths_are_none_unless_cu_seqlens_is_cumulative(cu, expected):
    assert sdpa_flex_sliding._varlen_doc_lengths(cu) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
