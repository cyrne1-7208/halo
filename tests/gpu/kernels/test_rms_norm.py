#!/usr/bin/env python
"""The fused RMSNorm kernels against an fp64 copy of Gemma 4's eager norm and adds, forward and backward, at Gemma 4
26B-A4B's hidden size and head widths; their compile count across row counts; the tiny Gemma 4 model with the fused
norms on and off; and each kernel's time beside the ``F.rms_norm`` path the Liger spec installs, logged."""

import contextlib
import os

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.kernels import rms_norm
from halo.model_loading.liger.fused_modules import native_rms_norm_forward
from halo.models.families import gemma4 as family
from halo.models.families.gemma4 import apply_gemma4_patches, warm_gemma4_norms
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_GEMMA4_FUSED_NORMS"
EPS = 1e-6
# A production micro-batch's token count, off every power of two and of 16.
ROWS = 4699
# Gemma 4 26B-A4B's hidden size, its sliding and global head widths.
WIDTHS = (2816, 256, 512)
MODES = ("norm", "residual", "merge")
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Triton specializes an integer argument on divisibility by 16 and on 1, so 512 and 4096 are in beside the odd counts.
ROW_COUNTS = (1, 37, 512, 513, 4096, ROWS)
MODEL_FP32_TOL = 1e-5
TIMED_ITERATIONS = 50
_KERNELS = (rms_norm._forward_kernel, rms_norm._backward_kernel)


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = previous


def _inputs(rows: int, hidden: int, dtype: torch.dtype, mode: str, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def tensor(*shape, scale=1.0, shift=0.0):
        return torch.randn(shape, generator=generator, device="cuda").mul(scale).add(shift).to(dtype)

    x = tensor(rows, hidden)
    branch = tensor(rows, hidden) if mode == "merge" else None
    residual = tensor(rows, hidden, scale=4.0) if mode != "norm" else None
    return x, branch, residual, tensor(hidden, scale=0.3, shift=1.0), tensor(rows, hidden)


def _vjp(apply, x, branch, residual, weight, grad_out, dtype=None):
    """Output and the gradients of every input, each leaf cast to ``dtype`` first when given."""
    leaves = [None if t is None else t.detach().to(dtype or t.dtype).requires_grad_() for t in (x, branch, residual)]
    weight = None if weight is None else weight.detach().to(dtype or weight.dtype).requires_grad_()
    out = apply(*leaves, weight, EPS)
    tracked = [t for t in (*leaves, weight) if t is not None]
    return [out, *torch.autograd.grad(out, tracked, grad_out.to(out.dtype))]


def test_kernels_match_fp64_no_worse_than_the_eager_form(dtype: torch.dtype):
    for hidden in WIDTHS:
        for mode in MODES:
            for with_weight in (True, False):
                x, branch, residual, weight, grad_out = _inputs(ROWS, hidden, dtype, mode)
                weight = weight if with_weight else None
                exact = _vjp(rms_norm._reference, x, branch, residual, weight, grad_out, torch.float64)
                stock = _vjp(rms_norm._reference, x, branch, residual, weight, grad_out)
                fused = _vjp(rms_norm._FusedRMSNorm.apply, x, branch, residual, weight, grad_out)
                for index, (want, base, got) in enumerate(zip(exact, stock, fused, strict=True)):
                    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * fro_rel_err(base, want))
                    error = fro_rel_err(got, want)
                    assert error <= bound, (
                        f"{dtype} H={hidden} {mode} weight={with_weight} #{index}: {error} > {bound}"
                    )


def test_runs_repeat_bitwise():
    x, branch, residual, weight, grad_out = _inputs(ROWS, 2816, torch.bfloat16, "merge")
    first = _vjp(rms_norm._FusedRMSNorm.apply, x, branch, residual, weight, grad_out)
    second = _vjp(rms_norm._FusedRMSNorm.apply, x, branch, residual, weight, grad_out)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNELS)


def _clear_kernel_caches() -> None:
    for fn in _KERNELS:
        fn.device_caches.clear()
    rms_norm._warmed.clear()


def test_no_compile_after_the_warm_up_for_any_row_count():
    device = torch.device("cuda", torch.cuda.current_device())
    _clear_kernel_caches()
    for hidden in WIDTHS:
        for weight_dtype in (torch.bfloat16, None):
            rms_norm.warm_rms_norm_kernels(device, torch.bfloat16, weight_dtype, hidden, EPS)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for hidden in WIDTHS:
        for rows in ROW_COUNTS:
            for mode in MODES:
                x, branch, residual, weight, grad_out = _inputs(rows, hidden, torch.bfloat16, mode)
                for w in (weight, None, weight.detach().requires_grad_(False)):
                    _vjp(rms_norm._FusedRMSNorm.apply, x, branch, residual, w, grad_out)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    _clear_kernel_caches()
    _vjp(rms_norm._FusedRMSNorm.apply, *_inputs(37, 2816, torch.bfloat16, "residual"))
    assert _compiled_binaries() > 0


def _model_pass(model, input_ids):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids).logits
    loss = logits.float().square().mean()
    loss.backward()
    return loss.detach(), {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def test_the_tiny_model_matches_with_the_norms_on_and_off(checkpointing: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).cuda().train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    input_ids = torch.randint(0, model.config.vocab_size, (2, 37), device="cuda")
    _clear_kernel_caches()
    with knob("1"):
        warm_gemma4_norms(model)
        warm = _compiled_binaries()
        assert warm > 0, "the model's warm-up compiled nothing"
        layer = model.model.layers[0]
        assert family._fuses_norm(
            layer.post_feedforward_layernorm, torch.zeros(1, 1, layer.hidden_size, device="cuda")
        )
        fused_loss, fused_grads = _model_pass(model, input_ids)
        assert _compiled_binaries() == warm, "a step compiled a kernel the model's warm-up did not"
    with knob("0"):
        loss, grads = _model_pass(model, input_ids)
    torch.testing.assert_close(fused_loss, loss, rtol=MODEL_FP32_TOL, atol=MODEL_FP32_TOL)
    assert fused_grads.keys() == grads.keys()
    for name, grad in grads.items():
        assert fro_rel_err(fused_grads[name], grad) <= MODEL_FP32_TOL, name


def _native(hidden: int):
    """The Liger spec's ``F.rms_norm`` in Gemma mode, with the eager adds around it."""
    norm = gemma4_modeling.Gemma4RMSNorm(hidden, eps=EPS).cuda()
    norm.native_rms_casting_mode = "gemma"

    def apply(x, branch, residual, weight, eps):
        norm.weight = weight
        normed = native_rms_norm_forward(norm, x if branch is None else x + branch)
        return normed if residual is None else residual + normed

    return apply


def _milliseconds(apply, inputs) -> float:
    x, branch, residual, weight, grad_out = inputs
    leaves = [None if t is None else t.detach().requires_grad_() for t in (x, branch, residual)]
    weight = torch.nn.Parameter(weight.detach())
    tracked = [t for t in (*leaves, weight) if t is not None]
    for _ in range(3):
        torch.autograd.grad(apply(*leaves, weight, EPS), tracked, grad_out)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(TIMED_ITERATIONS):
        torch.autograd.grad(apply(*leaves, weight, EPS), tracked, grad_out)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / TIMED_ITERATIONS


def log_speedups() -> None:
    """Forward plus backward per call, bf16, at ``ROWS`` rows (the head widths at 16 heads a row)."""
    for hidden in WIDTHS:
        rows = ROWS if hidden == 2816 else ROWS * 16
        for mode in MODES:
            inputs = _inputs(rows, hidden, torch.bfloat16, mode)
            native, fused = _milliseconds(_native(hidden), inputs), _milliseconds(rms_norm._FusedRMSNorm.apply, inputs)
            log(
                f"  rows={rows} H={hidden} {mode}: native {native:.3f} ms, fused {fused:.3f} ms, {native / fused:.2f}x"
            )


@gpu_test_main(exact_world_size=1, prefix="rms_norm_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_gemma4_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(
            checks, f"matches_fp64[{dtype}]", lambda: test_kernels_match_fp64_no_worse_than_the_eager_form(dtype)
        )
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_count)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    for checkpointing in (False, True):
        record_check(
            checks,
            f"tiny_model[gc={checkpointing}]",
            lambda: test_the_tiny_model_matches_with_the_norms_on_and_off(checkpointing),
        )
    log_speedups()
    return {"checks": checks}


if __name__ == "__main__":
    run()
