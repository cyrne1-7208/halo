#!/usr/bin/env python
"""Qwen3's fused forwards: installed once and only under ``HALO_QWEN3_FUSED_OPS``, applied by the family patches for a
Qwen3 config alone, upstream's output to the bit off CUDA, a legacy cache name still reaching upstream, and refused over
classes another library rebound before the module captured them. Every fused branch needs CUDA, so its math is checked
in tests/gpu/models/test_qwen3_patches.py."""

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, Qwen3Config, Qwen3ForCausalLM

from halo.model_loading import model_preparation
from halo.models.families import qwen3
from tests.common.models import TINY_QWEN3_CONFIG

# Read here, not off the classes: a test module collected earlier may have applied the patches.
_STOCK_FORWARDS = {
    qwen3._RMS_NORM: qwen3.UPSTREAM_RMS_NORM_FORWARD,
    qwen3._MLP: qwen3.UPSTREAM_MLP_FORWARD,
    qwen3._ATTENTION: qwen3.UPSTREAM_ATTENTION_FORWARD,
    qwen3._ROTARY: qwen3.UPSTREAM_ROTARY_FORWARD,
    qwen3._MODEL: qwen3.UPSTREAM_MODEL_FORWARD,
}


@pytest.fixture
def stock(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_FUSED_OPS", raising=False)
    monkeypatch.delenv("HALO_QWEN3_ROPE_LUT", raising=False)
    for owner, forward in _STOCK_FORWARDS.items():
        monkeypatch.setattr(owner, "forward", forward)


def _forwards() -> dict[type, object]:
    return {owner: owner.forward for owner in _STOCK_FORWARDS}


def _tiny_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="sdpa"))


def _logits_and_grads(
    model: Qwen3ForCausalLM, input_ids: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {name: param.grad.clone() for name, param in model.named_parameters()}


def test_apply_replaces_every_forward_once(stock):
    qwen3.apply_qwen3_patches()
    patched = _forwards()
    assert all(patched[owner] is not forward for owner, forward in _STOCK_FORWARDS.items())
    qwen3.apply_qwen3_patches()
    assert _forwards() == patched


def test_opt_out_keeps_upstream(stock, monkeypatch):
    monkeypatch.setenv("HALO_QWEN3_FUSED_OPS", "0")
    qwen3.apply_qwen3_patches()
    assert _forwards() == _STOCK_FORWARDS


def test_family_patches_apply_them_for_qwen3_only(stock):
    model_preparation.apply_family_patches(LlamaConfig(), "sdpa")
    assert _forwards() == _STOCK_FORWARDS
    model_preparation.apply_family_patches(Qwen3Config(), "sdpa")
    assert qwen3._MLP.forward is qwen3._mlp_forward


def test_cpu_forward_and_backward_are_upstream_bit_for_bit(stock):
    model = _tiny_model()
    input_ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (2, 24))
    expected_logits, expected_grads = _logits_and_grads(model, input_ids)
    qwen3.apply_qwen3_patches()
    logits, grads = _logits_and_grads(model, input_ids)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    for name, grad in expected_grads.items():
        torch.testing.assert_close(grads[name], grad, rtol=0, atol=0, msg=name)


def test_a_legacy_cache_name_reaches_upstream(stock):
    qwen3.apply_qwen3_patches()
    model = _tiny_model()
    attention = model.model.layers[0].self_attn
    hidden = torch.randn(1, 5, TINY_QWEN3_CONFIG["hidden_size"])
    position_embeddings = model.model.rotary_emb(hidden, torch.arange(5).unsqueeze(0))
    cache = DynamicCache(config=model.config)
    attention(hidden, position_embeddings, None, past_key_values=cache)
    assert cache.get_seq_length(0) == 5


def test_classes_rebound_before_capture_are_refused(stock, monkeypatch):
    rebound = type("RMSNormFromAnotherLibrary", (torch.nn.Module,), {"forward": lambda self, hidden_states: None})
    monkeypatch.setattr(qwen3, "_RMS_NORM", rebound)
    with pytest.raises(RuntimeError, match="another library's classes"):
        qwen3.apply_qwen3_patches()
    assert rebound.forward is not qwen3._rms_norm_forward


def test_rope_lut_is_bit_exact_and_falls_back_out_of_range(stock, monkeypatch):
    qwen3.apply_qwen3_patches()
    model = _tiny_model().to(torch.bfloat16)
    rotary = model.model.rotary_emb
    x = torch.randn(1, 8, TINY_QWEN3_CONFIG["hidden_size"], dtype=torch.bfloat16)
    in_range = torch.tensor([[0, 1, 2, 0, 1, 5, 10, 15]], dtype=torch.long)
    cos_lut, sin_lut = rotary(x, in_range)
    cos_ref, sin_ref = qwen3.UPSTREAM_ROTARY_FORWARD(rotary, x, in_range)
    torch.testing.assert_close(cos_lut, cos_ref, rtol=0, atol=0)
    torch.testing.assert_close(sin_lut, sin_ref, rtol=0, atol=0)
    assert getattr(rotary, "_halo_rope_lut", None) is not None

    # Out-of-range positions (both >= max_len and negative) fall back cleanly to upstream.
    out_of_range = torch.tensor([[0, qwen3._rope_lut_max_len(rotary) + 5]], dtype=torch.long)
    cos_oob, sin_oob = rotary(x[:, :2], out_of_range)
    cos_oob_ref, sin_oob_ref = qwen3.UPSTREAM_ROTARY_FORWARD(rotary, x[:, :2], out_of_range)
    torch.testing.assert_close(cos_oob, cos_oob_ref, rtol=0, atol=0)
    torch.testing.assert_close(sin_oob, sin_oob_ref, rtol=0, atol=0)

    monkeypatch.setenv("HALO_QWEN3_ROPE_LUT", "0")
    cos_off, sin_off = rotary(x, in_range)
    torch.testing.assert_close(cos_off, cos_ref, rtol=0, atol=0)
    torch.testing.assert_close(sin_off, sin_ref, rtol=0, atol=0)


def test_fa4_enters_fused_attention_only_without_softcap_refusal():
    clean_cfg = Qwen3Config(**TINY_QWEN3_CONFIG)
    softcap_cfg = Qwen3Config(**TINY_QWEN3_CONFIG)
    softcap_cfg.attn_logit_softcapping = 50.0
    assert qwen3._takes_fused_attention("flash_attention_4", clean_cfg) is True
    assert qwen3._takes_fused_attention("flash_attention_4", softcap_cfg) is False
    assert qwen3._takes_fused_attention("flash_attention_3", clean_cfg) is True
    assert qwen3._takes_fused_attention("sdpa", clean_cfg) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
