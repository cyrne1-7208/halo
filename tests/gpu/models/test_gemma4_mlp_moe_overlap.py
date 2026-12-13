#!/usr/bin/env python
"""Gemma 4's patches on CUDA: the decoder layer running its dense MLP on the side stream matches upstream's sequential
layer bit for bit over a forward and backward, with and without reentrant checkpointing, and the per-expert scale's
gather matches advanced indexing's CUDA backward to a bf16 rounding while timing both at the EP8 row's shape."""

import importlib.util
import os
import time

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.models.families import gemma4 as gemma4_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Wide enough that the dense GEMMs and the expert loop overlap on the device, not just on paper.
OVERRIDES = {"hidden_size": 512, "intermediate_size": 1024, "moe_intermediate_size": 256, "num_experts": 8}
# Gemma 4 26B-A4B's router at the offline GRPO row: 8 rows of 6,656 tokens, top 8 of 128 experts.
ROW_TOKENS, ROW_EXPERTS, ROW_TOP_K = 8 * 6656, 128, 8


def _upstream_layer_forward():
    """Off a second execution of the module, as the patch replaces the imported class's forward process-wide."""
    spec = importlib.util.find_spec(gemma4_modeling.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine.Gemma4TextDecoderLayer.forward


def _model_pass(layer_forward, *, checkpointing: bool):
    gemma4_modeling.Gemma4TextDecoderLayer.forward = layer_forward
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=OVERRIDES).to(DEV, torch.bfloat16).train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    input_ids = torch.randint(
        0, model.config.vocab_size, (4, 256), device=DEV, generator=torch.Generator(DEV).manual_seed(1)
    )
    logits = model(input_ids=input_ids).logits
    logits.float().square().mean().backward()
    torch.cuda.synchronize()
    return logits.detach(), {name: param.grad for name, param in model.named_parameters()}


def check_overlap_matches_upstream(checkpointing: bool) -> None:
    prev = os.environ.get("HALO_GEMMA4_OVERLAP_MLP_MOE")
    os.environ["HALO_GEMMA4_OVERLAP_MLP_MOE"] = "1"
    try:
        gemma4_patches.apply_gemma4_patches()
    finally:
        if prev is None:
            os.environ.pop("HALO_GEMMA4_OVERLAP_MLP_MOE", None)
        else:
            os.environ["HALO_GEMMA4_OVERLAP_MLP_MOE"] = prev
    patched = gemma4_modeling.Gemma4TextDecoderLayer.forward
    assert patched.__wrapped__ is gemma4_patches._decoder_layer_forward
    upstream = _upstream_layer_forward()
    try:
        expected_logits, expected_grads = _model_pass(upstream, checkpointing=checkpointing)
        # Several passes, so a stream race that corrupts one shows as a mismatch rather than by luck.
        for _ in range(3):
            actual_logits, actual_grads = _model_pass(patched, checkpointing=checkpointing)
            assert torch.equal(actual_logits, expected_logits), "logits differ from upstream's layer"
            for name, grad in expected_grads.items():
                assert (actual_grads[name] is None) == (grad is None), name
                assert grad is None or torch.equal(actual_grads[name], grad), f"{name} gradient differs"
    finally:
        gemma4_modeling.Gemma4TextDecoderLayer.forward = patched
    assert gemma4_patches._side_stream.cache_info().currsize >= 1, "the forward never took the side stream"


def _timed_backward(gather, scale, index, grad) -> tuple[torch.Tensor, float]:
    leaf = scale.detach().clone().requires_grad_()
    gathered = gather(leaf)
    for _ in range(3):
        leaf.grad = None
        gathered.backward(grad, retain_graph=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        leaf.grad = None
        gathered.backward(grad, retain_graph=True)
    torch.cuda.synchronize()
    return leaf.grad, (time.perf_counter() - start) / 20


def check_scale_gather_matches_indexing() -> None:
    generator = torch.Generator(DEV).manual_seed(2)
    scores = torch.rand(ROW_TOKENS, ROW_EXPERTS, device=DEV, generator=generator)
    index = scores.topk(ROW_TOP_K, dim=-1).indices
    scale = torch.ones(ROW_EXPERTS, device=DEV, dtype=torch.bfloat16)
    integer = torch.randint(-4, 5, index.shape, device=DEV, generator=generator).to(torch.bfloat16)
    noise = (torch.randn(index.shape, device=DEV, generator=generator) * 1e-3).to(torch.bfloat16)
    for name, grad in (("integer", integer), ("noise", noise)):
        expected, indexing_seconds = _timed_backward(lambda s: s[index], scale, index, grad)
        actual, gather_seconds = _timed_backward(
            lambda s: gemma4_patches._GatherPerExpertScale.apply(s, index), scale, index, grad
        )
        log(
            f"  {name}: indexing backward {indexing_seconds * 1e6:.0f} us, gather backward "
            f"{gather_seconds * 1e6:.0f} us, {int((actual != expected).sum())} of {ROW_EXPERTS} experts differ"
        )
        if name == "integer":
            # Exact sums in any order: the two backwards agree to the bit.
            assert torch.equal(actual, expected)
        else:
            # Both sum in fp32 and round once to bf16, in different orders.
            torch.testing.assert_close(actual.float(), expected.float(), rtol=2**-7, atol=0)


@gpu_test_main(exact_world_size=1, prefix="gemma4_mlp_moe_overlap", partial_state=False)
def run(ctx) -> dict:
    log(f"Gemma 4 dense MLP beside the routed experts on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "overlap_matches_upstream", lambda: check_overlap_matches_upstream(checkpointing=False))
    record_check(
        checks, "overlap_matches_upstream_reentrant_gc", lambda: check_overlap_matches_upstream(checkpointing=True)
    )
    record_check(checks, "scale_gather_matches_indexing", check_scale_gather_matches_indexing)
    return {"checks": checks}


if __name__ == "__main__":
    run()
