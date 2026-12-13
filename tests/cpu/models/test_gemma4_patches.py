"""Gemma 4's patches against the upstream forwards: the decoder layer bitwise on the path CPU runs, the per-expert scale
gathered bitwise and its gradient summed per expert in fp32."""

import importlib.util

import pytest
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.models import kernel_warmups
from halo.models.families.gemma4 import (
    _HIDDEN_NORMS,
    _decoder_layer_forward,
    _GatherPerExpertScale,
    _norm,
    _norm_layouts,
    _norm_residual_add,
    _router_forward,
    apply_gemma4_patches,
    warm_gemma4_norms,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _pristine_module():
    """A second execution of the modeling module: the patches replace the imported classes' forwards process-wide, so
    an earlier test in the session may have installed them."""
    spec = importlib.util.find_spec(gemma4_modeling.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


_PRISTINE = _pristine_module()
UPSTREAM_ROUTER_FORWARD = _PRISTINE.Gemma4TextRouter.forward
UPSTREAM_LAYER_FORWARD = _PRISTINE.Gemma4TextDecoderLayer.forward

NUM_EXPERTS = 8
TOP_K = 3


@pytest.fixture
def upstream_forwards(monkeypatch):
    """Both classes on upstream's forwards for the test, restored on teardown."""
    monkeypatch.delenv("HALO_GEMMA4_OVERLAP_MLP_MOE", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_FUSED_NORMS", raising=False)
    monkeypatch.setattr(gemma4_modeling.Gemma4TextRouter, "forward", UPSTREAM_ROUTER_FORWARD)
    monkeypatch.setattr(gemma4_modeling.Gemma4TextDecoderLayer, "forward", UPSTREAM_LAYER_FORWARD)


def _top_k_index(rows: int, seed: int = 0) -> torch.Tensor:
    """Distinct experts per row, as ``torch.topk`` returns them."""
    scores = torch.rand((rows, NUM_EXPERTS), generator=torch.Generator().manual_seed(seed))
    return scores.topk(TOP_K, dim=-1).indices


def _scale_gradients(
    scale: torch.Tensor, index: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale``'s gradient through advanced indexing and through the gather, for the same incoming ``grad``."""
    grads = []
    for gather in (lambda s: s[index], lambda s: _GatherPerExpertScale.apply(s, index)):
        leaf = scale.detach().clone().requires_grad_()
        gather(leaf).backward(grad)
        grads.append(leaf.grad)
    return grads[0], grads[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_scale_gather_forward_is_advanced_indexing(dtype):
    scale = torch.randn(NUM_EXPERTS, generator=torch.Generator().manual_seed(0)).to(dtype)
    index = _top_k_index(64)
    assert torch.equal(_GatherPerExpertScale.apply(scale, index), scale[index])


def test_the_scale_gather_backward_sums_each_experts_selections():
    # Integer gradients sum exactly in any order, so the two backwards agree to the bit.
    index = _top_k_index(257)
    grad = torch.randint(-8, 9, index.shape, generator=torch.Generator().manual_seed(1)).float()
    expected, actual = _scale_gradients(torch.ones(NUM_EXPERTS), index, grad)
    assert torch.equal(actual, expected)
    assert actual.abs().sum() > 0


def test_the_scale_gather_backward_accumulates_a_bf16_scale_in_fp32():
    # Each selection adds 1.0 at bf16: a bf16 running sum stalls at 256, an fp32 one reaches the count.
    index = _top_k_index(4096)
    _, actual = _scale_gradients(torch.ones(NUM_EXPERTS, dtype=torch.bfloat16), index, torch.ones(index.shape))
    counts = torch.bincount(index.flatten(), minlength=NUM_EXPERTS)
    assert counts.min() > 256
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, counts.to(torch.bfloat16))


def test_the_scale_gather_backward_matches_a_float64_sum():
    index = _top_k_index(1024, seed=2)
    grad = torch.randn(index.shape, generator=torch.Generator().manual_seed(3))
    _, actual = _scale_gradients(torch.ones(NUM_EXPERTS), index, grad)
    reference = torch.zeros(NUM_EXPERTS, dtype=torch.float64).index_add_(0, index.flatten(), grad.double().flatten())
    torch.testing.assert_close(actual, reference.float(), rtol=1e-6, atol=1e-5)


def test_a_frozen_scale_takes_no_gradient():
    index = _top_k_index(16)
    weights = torch.rand(index.shape, requires_grad=True)
    (weights * _GatherPerExpertScale.apply(torch.ones(NUM_EXPERTS), index)).sum().backward()
    assert torch.equal(weights.grad, torch.ones(index.shape))


def _router() -> gemma4_modeling.Gemma4TextRouter:
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"])
    router = model.model.layers[0].router
    torch.nn.init.normal_(router.proj.weight, std=0.5, generator=torch.Generator().manual_seed(4))
    torch.nn.init.normal_(router.per_expert_scale, mean=1.0, std=0.3, generator=torch.Generator().manual_seed(5))
    return router


def _router_pass(router, forward, hidden: torch.Tensor):
    router.zero_grad(set_to_none=True)
    outputs = forward(router, hidden)
    (outputs[0].square().sum() + outputs[1].sin().sum()).backward()
    return outputs, {name: param.grad for name, param in router.named_parameters()}


def test_the_router_patch_is_upstreams_router(upstream_forwards):
    router = _router()
    hidden = torch.randn((40, router.hidden_size), generator=torch.Generator().manual_seed(6))
    expected, expected_grads = _router_pass(router, UPSTREAM_ROUTER_FORWARD, hidden)
    actual, actual_grads = _router_pass(router, _router_forward, hidden)
    for want, got in zip(expected, actual, strict=True):
        assert torch.equal(got, want)
    # Only the per-expert scale's gradient takes the new sum, whose order differs from the indexing kernel's.
    for name in ("proj.weight", "scale"):
        assert torch.equal(actual_grads[name], expected_grads[name]), name
    torch.testing.assert_close(actual_grads["per_expert_scale"], expected_grads["per_expert_scale"])


def _model_pass(overrides: dict, *, checkpointing: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=overrides).train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=torch.Generator().manual_seed(7))
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    return logits.detach(), {name: param.grad for name, param in model.named_parameters()}


@pytest.mark.parametrize("checkpointing", [False, True], ids=["no_gc", "reentrant_gc"])
@pytest.mark.parametrize(
    "overrides",
    [{}, {"hidden_size_per_layer_input": 0}, {"enable_moe_block": False}],
    ids=["moe_per_layer_input", "moe", "dense"],
)
def test_the_decoder_layer_patch_is_upstreams_layer(upstream_forwards, monkeypatch, overrides, checkpointing):
    # Both passes route through the patched router, so the layer forward is the only difference.
    monkeypatch.setattr(gemma4_modeling.Gemma4TextRouter, "forward", _router_forward)
    expected_logits, expected_grads = _model_pass(overrides, checkpointing=checkpointing)
    apply_gemma4_patches()
    assert gemma4_modeling.Gemma4TextDecoderLayer.forward.__wrapped__ is _decoder_layer_forward
    actual_logits, actual_grads = _model_pass(overrides, checkpointing=checkpointing)
    assert torch.equal(actual_logits, expected_logits)
    assert actual_grads.keys() == expected_grads.keys()
    assert expected_grads["model.layers.0.mlp.down_proj.weight"] is not None
    for name, grad in expected_grads.items():
        assert (actual_grads[name] is None) == (grad is None), name
        assert grad is None or torch.equal(actual_grads[name], grad), name


def test_apply_installs_each_patch_once(upstream_forwards):
    apply_gemma4_patches()
    layer_forward = gemma4_modeling.Gemma4TextDecoderLayer.forward
    apply_gemma4_patches()
    assert gemma4_modeling.Gemma4TextRouter.forward is _router_forward
    assert gemma4_modeling.Gemma4TextDecoderLayer.forward is layer_forward


def test_both_switches_off_keep_upstreams_decoder_layer(upstream_forwards, monkeypatch):
    monkeypatch.setenv("HALO_GEMMA4_OVERLAP_MLP_MOE", "0")
    monkeypatch.setenv("HALO_GEMMA4_FUSED_NORMS", "0")
    apply_gemma4_patches()
    assert gemma4_modeling.Gemma4TextDecoderLayer.forward is UPSTREAM_LAYER_FORWARD
    assert gemma4_modeling.Gemma4TextRouter.forward is _router_forward


@pytest.mark.parametrize("switch", ["HALO_GEMMA4_OVERLAP_MLP_MOE", "HALO_GEMMA4_FUSED_NORMS"])
def test_either_switch_alone_installs_the_layer_and_its_norm_warm_up(upstream_forwards, monkeypatch, switch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    monkeypatch.setenv(switch, "0")
    apply_gemma4_patches()
    assert gemma4_modeling.Gemma4TextDecoderLayer.forward.__wrapped__ is _decoder_layer_forward
    assert kernel_warmups._warmups == [warm_gemma4_norms]


def test_the_warm_up_covers_every_norm_the_layer_fuses():
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"])
    config = model.config.get_text_config()
    eps = config.rms_norm_eps
    assert _norm_layouts(model) == {
        (torch.device("cpu"), torch.float32, torch.float32, config.hidden_size, eps),
        (torch.device("cpu"), torch.float32, None, config.hidden_size, eps),
    }
    fused = {name for layer in model.model.layers for name in _HIDDEN_NORMS if getattr(layer, name, None) is not None}
    declared = {
        name
        for layer in model.model.layers
        for name, module in layer.named_children()
        if isinstance(module, gemma4_modeling.Gemma4RMSNorm)
    }
    assert fused == declared, "every hidden-size norm of the layer is fused and warmed"


def test_a_cpu_call_runs_upstreams_norm_bitwise():
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"])
    layer = model.model.layers[0]
    torch.nn.init.normal_(
        layer.post_feedforward_layernorm.weight, 1.0, 0.2, generator=torch.Generator().manual_seed(8)
    )
    shape = (3, 5, model.config.get_text_config().hidden_size)
    x, branch, residual = (torch.randn(shape, generator=torch.Generator().manual_seed(s)) for s in (9, 10, 11))
    norm = layer.post_feedforward_layernorm
    assert torch.equal(_norm(norm, x), norm(x))
    assert torch.equal(_norm_residual_add(norm, x, residual), residual + norm(x))
    assert torch.equal(_norm_residual_add(norm, x, residual, branch), residual + norm(x + branch))
    assert torch.equal(_norm(layer.router.norm, x), layer.router.norm(x))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
