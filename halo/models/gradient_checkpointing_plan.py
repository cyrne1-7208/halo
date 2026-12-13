"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed. Under ``expandable_segments:True``
# PyTorch reuses virtual segments without fixed-slab OOM fragmentation, allowing a tighter dense ceiling.
DENSE_BUDGET_FRACTION = 0.85
DENSE_EXPANDABLE_BUDGET_FRACTION = 0.90
EP_BUDGET_FRACTION = 0.75
# Headroom on a token-scaled prediction: the measured step's activations are priced this much above their token share.
TOKEN_SCALED_SAFETY = 1.2
# The headroom once a relaxed step's observed peak has calibrated what an unchecked layer keeps.
CALIBRATED_SAFETY = 1.1
# Bounds on the calibrated share of a layer's probed recompute delta an unchecked layer keeps allocated.
MIN_RETAINED_SHARE = 0.35
MAX_RETAINED_SHARE = 1.0
# Budget share an observed relaxed peak may reach before the token-scaled plan tightens.
PEAK_GUARD_FRACTION = 0.92
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule for ``k > 0``; ``0`` for off; negative ``-k`` unchecks every
    ``k``-th layer (checkpoints ``index % k != 0``) for intermediate ratios between 50% and 100%."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    if every_n_layers < 0:
        return num_layers - -(-num_layers // -every_n_layers)
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def token_scaled_candidate_policies(num_layers: int) -> list[int]:
    """Policy ladder for :class:`~halo.callbacks.gradient_checkpointing_plan.TokenScaledCheckpointingCallback`.
    Deep models (>=24 layers) include intermediate ratios between 50% (``2``) and 100% (``1``) checkpointing so the
    first relaxed step can uncheck a subset of layers and calibrate the true retained activation share."""
    base = candidate_policies(num_layers)
    if num_layers < 24:
        return base
    policies = base[:-1]
    checkpointed = checkpointed_layer_count(num_layers, policies[-1])
    for k in (-3, -4, -6):
        count = checkpointed_layer_count(num_layers, k)
        if checkpointed < count < num_layers:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def _expandable_segments_enabled() -> bool:
    return "expandable_segments:true" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").lower()


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    if ep_group_size > 1:
        device_share = int(total_device_bytes * EP_BUDGET_FRACTION) - step.non_torch_bytes
        return device_share * step.peak // max(step.reserved_peak, step.peak)
    if _expandable_segments_enabled():
        device_share = int(total_device_bytes * DENSE_EXPANDABLE_BUDGET_FRACTION) - step.non_torch_bytes
        frag_margin = min(max(step.reserved_peak - step.peak, 0) // 2, device_share // 20)
        return max(device_share - frag_margin, 0)
    device_share = int(total_device_bytes * DENSE_BUDGET_FRACTION) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    floor_index: int = 0,
    *,
    policies: list[int] | None = None,
) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    ladder = candidate_policies(num_layers) if policies is None else policies
    for k in ladder[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def scale_step_memory(
    step: StepMemory,
    static_bytes: int,
    token_ratio: float,
    *,
    safety: float = TOKEN_SCALED_SAFETY,
    retained_share: float = MAX_RETAINED_SHARE,
) -> StepMemory:
    """``step`` priced for ``token_ratio`` times its tokens, with ``safety`` headroom: a layer's recompute, cut to the
    ``retained_share`` an unchecked layer keeps, grows by the ratio, its checkpointed input by the ratio without
    headroom (a larger input shrinks the prediction), and each peak's share above ``static_bytes`` (allocated before the
    forward) by the ratio floored at 1, since the gradients that share holds do not shrink with fewer tokens."""
    peak_factor = safety * max(token_ratio, 1.0)

    def peak(value: int) -> int:
        return static_bytes + math.ceil(max(value - static_bytes, 0) * peak_factor)

    return replace(
        step,
        peak=peak(step.peak),
        head_phase_peak=peak(step.head_phase_peak),
        backward_peak=peak(step.backward_peak),
        layer_recompute_bytes=math.ceil(step.layer_recompute_bytes * retained_share * token_ratio * safety),
        layer_input_bytes=math.floor(step.layer_input_bytes * token_ratio),
    )


def calibrate_retained_share(step: StepMemory, num_layers: int, every_n_layers: int, observed_peak: int) -> float:
    """The share of ``step.layer_recompute_bytes`` an unchecked layer keeps, solved from ``observed_peak``, the peak of
    a step run under ``every_n_layers`` and ``step`` priced for its tokens without headroom, inverting
    :func:`predict_peak` on its activation phase. Clamped to [:data:`MIN_RETAINED_SHARE`, :data:`MAX_RETAINED_SHARE`]:
    the probed delta holds the recompute's transient workspace too, which no two layers hold at once, so it bounds the
    share from above. :data:`MAX_RETAINED_SHARE` when no layer was unchecked."""
    unchecked = num_layers - checkpointed_layer_count(num_layers, every_n_layers)
    # With no layer checkpointed the backward also drops one recompute; the smaller divisor errs high.
    priced_layers = unchecked - (1 if unchecked == num_layers else 0)
    if priced_layers <= 0 or step.layer_recompute_bytes <= 0:
        return MAX_RETAINED_SHARE
    activation_base = max(step.head_phase_peak, step.backward_peak)
    retained = observed_peak - activation_base + unchecked * step.layer_input_bytes
    share = retained / (priced_layers * step.layer_recompute_bytes)
    return min(max(share, MIN_RETAINED_SHARE), MAX_RETAINED_SHARE)


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        if every_n_layers == CHECKPOINTING_OFF:
            layer.gradient_checkpointing = False
        elif every_n_layers < 0:
            layer.gradient_checkpointing = index % (-every_n_layers) != 0
        else:
            layer.gradient_checkpointing = index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)
