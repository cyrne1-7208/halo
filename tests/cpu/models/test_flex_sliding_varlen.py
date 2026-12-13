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


class _PerDocumentKernel:
    """``_VarlenCausalAttention`` on the math path: causal attention within each ``cu_seqlens`` document over
    ``[1, N, H, D]`` tokens, which autograd differentiates."""

    calls: list[tuple[int, float]] = []

    @classmethod
    def apply(cls, query, key, value, cu_seqlens, max_len, scale):
        cls.calls.append((max_len, scale))
        bounds = cu_seqlens.tolist()
        outputs = []
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            q, k, v = (t[:, start:end].transpose(1, 2) for t in (query, key, value))
            outputs.append(F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale).transpose(1, 2))
        return torch.cat(outputs, dim=1)


@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_wide_global_heads_match_per_document_causal_attention(monkeypatch, scale):
    """The GQA repeat, the layout and the scale reach the kernel as a plain attention over each document would."""
    monkeypatch.setattr(sdpa_flex_sliding, "_VarlenCausalAttention", _PerDocumentKernel)
    _PerDocumentKernel.calls.clear()
    torch.manual_seed(0)
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    query, key, value = (_row(heads, dim, torch.float32, requires_grad=True) for heads in (HEADS, KV_HEADS, KV_HEADS))
    upstream = torch.randn(1, TOTAL, HEADS, dim)

    out = sdpa_flex_sliding._varlen_causal_attention(query, key, value, (CU_SEQLENS, 9), scale)
    (out * upstream).sum().backward()

    reference = [t.detach().clone().requires_grad_() for t in (query, key, value)]
    expected = []
    for start, end in zip(CU_SEQLENS.tolist()[:-1], CU_SEQLENS.tolist()[1:], strict=True):
        q, k, v = (t[:, :, start:end] for t in reference)
        expected.append(F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True))
    expected = torch.cat(expected, dim=2).transpose(1, 2)
    (expected * upstream).sum().backward()

    assert _PerDocumentKernel.calls == [(9, scale)]
    torch.testing.assert_close(out, expected)
    for made, wanted in zip((query, key, value), reference, strict=True):
        torch.testing.assert_close(made.grad, wanted.grad)


def test_a_wide_global_call_takes_the_per_document_path_and_a_wide_sliding_one_refuses(monkeypatch):
    routed = []
    sentinel = object()
    monkeypatch.setattr(
        sdpa_flex_sliding,
        "_varlen_causal_attention",
        lambda q, k, v, documents, scale: routed.append(scale) or sentinel,
    )
    dim = 2 * sdpa_flex_sliding.FLASH_MAX_HEAD_DIM
    query, key, value = _row(HEADS, dim), _row(KV_HEADS, dim), _row(KV_HEADS, dim)

    assert _call(query, key, value, sliding_window=None) == (sentinel, None)
    assert routed == [1.0]
    with pytest.raises(RuntimeError, match="wide-sliding"):
        _call(query, key, value, sliding_window=4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
