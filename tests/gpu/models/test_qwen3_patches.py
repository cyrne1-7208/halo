#!/usr/bin/env python
"""Qwen3's fused forwards against upstream's on one GPU in bf16: the Liger RMSNorm, the Triton SwiGLU, one full and one
sliding-window attention layer over a packed row through the flash varlen kernel, and a tiny Qwen3 forward and backward
over a packed row with checkpointing off and on. Every fused run refuses upstream's forward, so no check passes on the
fallback, and after the load-time warm-up no fused forward compiles."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

from halo.models.attention.selection import flash_kernel, preferred_flash_impl
from halo.models.families import qwen3
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.rank_log import log

DEV = "cuda"
DTYPE = torch.bfloat16
# A one-token document and documents past the window, in one packed row.
_DOCUMENT_LENGTHS = (300, 1, 517, 64, 190)
_SLIDING_WINDOW = 128
# Relative L2 error of the fused result against upstream's, both in bf16: one op, then eight layers and a backward.
_MODULE_OUTPUT_TOLERANCE = 1e-2
_MODULE_GRAD_TOLERANCE = 2e-2
_MODEL_OUTPUT_TOLERANCE = 4e-2
_MODEL_GRAD_TOLERANCE = 8e-2
# The sliding layer's output must move this far from the full layer's, or the window check is vacuous.
_WINDOW_MOVES = 5e-2
_STOCK_FORWARDS = (
    (qwen3._RMS_NORM, qwen3.UPSTREAM_RMS_NORM_FORWARD),
    (qwen3._MLP, qwen3.UPSTREAM_MLP_FORWARD),
    (qwen3._ATTENTION, qwen3.UPSTREAM_ATTENTION_FORWARD),
)
_UPSTREAM_NAMES = ("UPSTREAM_RMS_NORM_FORWARD", "UPSTREAM_MLP_FORWARD", "UPSTREAM_ATTENTION_FORWARD")


def _install(patched: bool) -> None:
    for owner, forward in _STOCK_FORWARDS:
        owner.forward = forward
    if patched:
        qwen3.apply_qwen3_patches()


@contextmanager
def _fused_only() -> Iterator[None]:
    """Each patched forward raises where it would fall back to upstream's."""
    saved = {name: getattr(qwen3, name) for name in _UPSTREAM_NAMES}

    def refuse(*args, **kwargs):
        raise AssertionError("a fused forward fell back to upstream's")

    for name in saved:
        setattr(qwen3, name, refuse)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(qwen3, name, value)


def _attn_implementation() -> str:
    """FA3 on Hopper, else FA2: the two backends the fused attention takes."""
    impl = preferred_flash_impl(allow_fa4=False)
    try:
        flash_kernel(impl)
    except ImportError:
        return "flash_attention_2"
    return impl


def _config(**overrides) -> Qwen3Config:
    return Qwen3Config(**{**TINY_QWEN3_CONFIG, **overrides}, attn_implementation=_attn_implementation())


def _relative_error(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)).item()


def _packed_row() -> dict:
    """``position_ids`` restarting per document and the varlen set Offline GRPO's packed rows carry."""
    lengths = torch.tensor(_DOCUMENT_LENGTHS)
    cu_seq_lens = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)]).to(DEV, torch.int32)
    longest = max(_DOCUMENT_LENGTHS)
    return {
        "position_ids": torch.cat([torch.arange(length) for length in _DOCUMENT_LENGTHS]).unsqueeze(0).to(DEV),
        "cu_seq_lens_q": cu_seq_lens,
        "cu_seq_lens_k": cu_seq_lens,
        "max_length_q": longest,
        "max_length_k": longest,
    }


def _run(module: torch.nn.Module, inputs: torch.Tensor, call: Callable[[torch.Tensor], torch.Tensor]):
    """``(output, {name: grad})`` of one forward and a fixed-probe backward, the input's gradient under ``input``."""
    module.zero_grad(set_to_none=True)
    inputs = inputs.detach().requires_grad_()
    output = call(inputs)
    probe = torch.randn(output.shape, device=DEV, dtype=torch.float32, generator=torch.Generator(DEV).manual_seed(7))
    (output.float() * probe).sum().backward()
    grads = {name: param.grad.detach().clone() for name, param in module.named_parameters() if param.grad is not None}
    return output.detach(), grads | {"input": inputs.grad.detach().clone()}


def _compare(name: str, module, inputs, call, *, output_tolerance: float, grad_tolerance: float) -> torch.Tensor:
    """Upstream's and the fused run's outputs and gradients within tolerance; returns the fused output."""
    _install(patched=False)
    expected, expected_grads = _run(module, inputs, call)
    _install(patched=True)
    with _fused_only():
        fused, fused_grads = _run(module, inputs, call)
    errors = {"output": _relative_error(fused, expected)}
    errors |= {key: _relative_error(fused_grads[key], grad) for key, grad in expected_grads.items()}
    log(f"  {name}: worst relative error {max(errors.values()):.2e} ({max(errors, key=errors.get)})")
    assert set(fused_grads) == set(expected_grads), f"{name}: gradients reach {sorted(fused_grads)}"
    assert errors["output"] <= output_tolerance, f"{name}: output off by {errors['output']:.2e}"
    bad = {key: error for key, error in errors.items() if key != "output" and error > grad_tolerance}
    assert not bad, f"{name}: gradients off by {bad}"
    return fused


def check_rms_norm() -> None:
    torch.manual_seed(0)
    norm = modeling_qwen3.Qwen3RMSNorm(TINY_QWEN3_CONFIG["hidden_size"], eps=1e-6).to(DEV, DTYPE)
    torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
    inputs = torch.randn(1, sum(_DOCUMENT_LENGTHS), TINY_QWEN3_CONFIG["hidden_size"], device=DEV, dtype=DTYPE)
    _compare(
        "RMSNorm", norm, inputs, norm, output_tolerance=_MODULE_OUTPUT_TOLERANCE, grad_tolerance=_MODULE_GRAD_TOLERANCE
    )


def check_swiglu() -> None:
    torch.manual_seed(0)
    mlp = modeling_qwen3.Qwen3MLP(_config()).to(DEV, DTYPE)
    inputs = torch.randn(1, sum(_DOCUMENT_LENGTHS), TINY_QWEN3_CONFIG["hidden_size"], device=DEV, dtype=DTYPE)
    _compare(
        "SwiGLU", mlp, inputs, mlp, output_tolerance=_MODULE_OUTPUT_TOLERANCE, grad_tolerance=_MODULE_GRAD_TOLERANCE
    )


def _attention_layer(config: Qwen3Config) -> tuple[torch.nn.Module, Callable[[torch.Tensor], torch.Tensor]]:
    torch.manual_seed(0)
    attention = modeling_qwen3.Qwen3Attention(config, layer_idx=0).to(DEV, DTYPE)
    for norm in (attention.q_norm, attention.k_norm):
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
    row = _packed_row()
    rotary = modeling_qwen3.Qwen3RotaryEmbedding(config).to(DEV)
    probe = torch.empty(1, device=DEV, dtype=DTYPE)
    position_embeddings = rotary(probe, row["position_ids"])

    def call(hidden: torch.Tensor) -> torch.Tensor:
        return attention(hidden, position_embeddings, None, **row)[0]

    return attention, call


def check_attention_layers() -> None:
    inputs = torch.randn(
        1,
        sum(_DOCUMENT_LENGTHS),
        TINY_QWEN3_CONFIG["hidden_size"],
        device=DEV,
        dtype=DTYPE,
        generator=torch.Generator(DEV).manual_seed(1),
    )
    tolerances = {"output_tolerance": _MODULE_OUTPUT_TOLERANCE, "grad_tolerance": _MODULE_GRAD_TOLERANCE}
    full, full_call = _attention_layer(_config())
    assert full.sliding_window is None
    full_output = _compare("full attention", full, inputs, full_call, **tolerances)
    sliding_config = _config(
        use_sliding_window=True,
        sliding_window=_SLIDING_WINDOW,
        max_window_layers=0,
        layer_types=["sliding_attention"] * TINY_QWEN3_CONFIG["num_hidden_layers"],
    )
    sliding, sliding_call = _attention_layer(sliding_config)
    assert sliding.sliding_window == _SLIDING_WINDOW
    sliding_output = _compare("sliding attention", sliding, inputs, sliding_call, **tolerances)
    moved = _relative_error(sliding_output, full_output)
    assert moved > _WINDOW_MOVES, f"the window moved the packed row's output by only {moved:.2e}"


def _check_model(gradient_checkpointing: bool) -> None:
    torch.manual_seed(0)
    _install(patched=True)
    model = Qwen3ForCausalLM(_config()).to(DEV, DTYPE)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    qwen3.warm_qwen3_kernels(model, dtype=DTYPE)
    row = _packed_row()
    input_ids = torch.randint(
        0,
        TINY_QWEN3_CONFIG["vocab_size"],
        (1, sum(_DOCUMENT_LENGTHS)),
        device=DEV,
        generator=torch.Generator(DEV).manual_seed(2),
    )
    embeddings = model.get_input_embeddings()(input_ids).detach()

    def call(inputs_embeds: torch.Tensor) -> torch.Tensor:
        return model.model(inputs_embeds=inputs_embeds, use_cache=False, **row).last_hidden_state

    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    _compare(
        f"tiny Qwen3, gradient_checkpointing={gradient_checkpointing}",
        model,
        embeddings,
        call,
        output_tolerance=_MODEL_OUTPUT_TOLERANCE,
        grad_tolerance=_MODEL_GRAD_TOLERANCE,
    )
    with torch.no_grad(), _fused_only():
        call(embeddings)
    compiled = torch._dynamo.utils.counters["stats"]["unique_graphs"] - graphs
    assert compiled == 0, f"{compiled} graphs compiled after warm_qwen3_kernels"


def check_frozen_projections_compile_nothing_after_warm_up() -> None:
    """Frozen q/k projections and a frozen input reach the forms whose ``q`` and ``k`` carry no gradient."""
    torch.manual_seed(0)
    _install(patched=True)
    model = Qwen3ForCausalLM(_config()).to(DEV, DTYPE)
    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith(("q_proj.weight", "k_proj.weight")))
    model.train()
    qwen3.warm_qwen3_kernels(model, dtype=DTYPE)
    row = _packed_row()
    input_ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (1, sum(_DOCUMENT_LENGTHS)), device=DEV)
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    with _fused_only():
        hidden = model.model(input_ids=input_ids, use_cache=False, **row).last_hidden_state
        hidden.float().square().mean().backward()
    compiled = torch._dynamo.utils.counters["stats"]["unique_graphs"] - graphs
    assert compiled == 0, f"{compiled} graphs compiled after warm_qwen3_kernels"


@gpu_test_main(exact_world_size=1, prefix="qwen3_patches", partial_state=False)
def run(ctx) -> dict:
    log(f"Qwen3 fused forwards on {_attn_implementation()}")
    checks: dict[str, bool] = {}
    record_check(checks, "rms_norm", check_rms_norm)
    record_check(checks, "swiglu", check_swiglu)
    record_check(checks, "attention_layers", check_attention_layers)
    record_check(checks, "model_without_checkpointing", lambda: _check_model(False))
    record_check(checks, "model_with_checkpointing", lambda: _check_model(True))
    record_check(checks, "frozen_projections", check_frozen_projections_compile_nothing_after_warm_up)
    _install(patched=False)
    return {"checks": checks}


if __name__ == "__main__":
    run()
