"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's. The
token-scaled plan re-prices that step before every later micro-batch, for rows that vary in token count."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.fsdp import fsdp2_param_groups
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    CALIBRATED_SAFETY,
    MAX_RETAINED_SHARE,
    PEAK_GUARD_FRACTION,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    TOKEN_SCALED_SAFETY,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    calibrate_retained_share,
    candidate_policies,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_policy,
    scale_step_memory,
    token_scaled_candidate_policies,
)
from halo.models.introspection.loops import is_looped
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    gradient_checkpointing: bool | None = None,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    gc_enabled = (
        bool(training_config.gradient_checkpointing) if gradient_checkpointing is None else gradient_checkpointing
    )
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=gc_enabled,
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


@dataclass(frozen=True)
class _RelaxedMicrobatch:
    """The micro-batch of a step with the highest prediction among those run with some layer unchecked."""

    predicted: int
    token_ratio: float
    every_n_layers: int


def _fsdp_zero2_unsharded_bytes(model) -> int:
    """Bytes of unsharded parameter buffers held across forward and backward by active FSDP2 ZeRO-2
    (``post_forward_mesh_info is None``) groups. Called before ``zero_grad()`` so unused isolated media groups
    (whose gradients stay ``None``) are excluded. These buffers stay constant regardless of micro-batch token count."""
    if model is None:
        return 0
    total = 0
    for group in fsdp2_param_groups(model):
        if group.post_forward_mesh_info is not None:
            continue
        if not any(fp.sharded_param.grad is not None for fp in group.fsdp_params):
            continue
        for fp in group.fsdp_params:
            dtype = group.mp_policy.param_dtype or fp.sharded_param.dtype
            total += fp.sharded_param.numel() * dtype.itemsize
    return total


class TokenScaledCheckpointingCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed, then before every later micro-batch take
    the least-recompute policy whose prediction, scaled from the measured step by the world's widest micro-batch token
    count, fits the budget. The first later step run with some layer unchecked calibrates what such a layer keeps from
    its observed peak; a later relaxed step whose peak passes :data:`PEAK_GUARD_FRACTION` of the budget drops that
    calibration, then raises the recompute floor. Every input is world-reduced, so every rank switches at the same
    micro-batch to the same policy, as FSDP2's gathers and DeepEP's dispatches in a recompute require.
    :meth:`observe_microbatch` runs before each training forward."""

    def __init__(self, context: PlanContext, *, total_device_bytes: int, reader: MemoryReader = CUDA_MEMORY):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.reader = reader
        self.every_n_layers = 1
        self.retained_share = MAX_RETAINED_SHARE
        self.safety = TOKEN_SCALED_SAFETY
        self.floor_index = 0
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._static_bytes = 0
        self._fsdp_zero2_bytes = 0
        self._measured_model = None
        self._measured_tokens = 0
        self._measured: StepMemory | None = None
        self._budget = 0
        self._calibrated = False
        self._relaxed: _RelaxedMicrobatch | None = None
        self._policies = token_scaled_candidate_policies(context.num_layers)

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._steps_begun == MEASURE_STEP:
            self._static_bytes = self.reader.allocated()
            self._fsdp_zero2_bytes = 0
            self._measured_model = model
            self._probe = StepMemoryProbe(model, self.reader)
        elif self._measured is not None:
            self.reader.reset_peak()
            self._relaxed = None

    def observe_microbatch(self, model, local_tokens: int) -> None:
        """COLLECTIVE from the measured step on (one all-reduce): record the measured step's widest micro-batch, then
        set the policy each later one fits, moving the layer flags only on a change."""
        if self._steps_begun < MEASURE_STEP:
            return
        world_tokens = rank_max([local_tokens])[0]
        if self._measured is None:
            self._measured_tokens = max(self._measured_tokens, world_tokens)
            return
        token_ratio = world_tokens / max(self._measured_tokens, 1)
        scaled = scale_step_memory(
            self._measured,
            self._static_bytes,
            token_ratio,
            safety=self.safety,
            retained_share=self.retained_share,
        )
        every_n, predicted = resolve_policy(
            scaled, self.context.num_layers, self._budget, self.floor_index, policies=self._policies
        )
        if every_n != 1 and (self._relaxed is None or predicted > self._relaxed.predicted):
            self._relaxed = _RelaxedMicrobatch(predicted, token_ratio, every_n)
        if every_n == self.every_n_layers:
            return
        apply_checkpointing_policy(model, every_n)
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Token-scaled checkpointing: every_n_layers {self.every_n_layers} -> {every_n} "
                f"(0 = off, -k = uncheck every kth) for {world_tokens} tokens ({self._measured_tokens} measured), "
                f"predicted peak {predicted / gib:.2f} GiB against a {self._budget / gib:.2f} GiB budget."
            )
        self.every_n_layers = every_n

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()
            self._fsdp_zero2_bytes = _fsdp_zero2_unsharded_bytes(kwargs.get("model") or self._measured_model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            if self._measured is not None:
                self._observe_step_peak(state.global_step)
            return
        reading, self._probe = self._probe.close(), None
        self._measured_model = None
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The token-scaled checkpointing plan's measurement",
        )
        self._measured = step_memory_across_ranks(reading)
        # Constant memory: pre-forward footprint plus active FSDP2 ZeRO-2 unsharded weight buffers held across
        # forward/backward. World MIN so any rank with more token-dependent memory governs scaling.
        self._static_bytes = min(rank_min([self._static_bytes + self._fsdp_zero2_bytes])[0], self._measured.peak)
        self._budget = plan_budget_bytes(self._measured, self.total_device_bytes, self.context.ep_group_size)
        if is_global_main_process():
            gib = 2**30
            zero2_note = (
                f", including {self._fsdp_zero2_bytes / gib:.2f} GiB FSDP2 ZeRO-2 unsharded params"
                if self._fsdp_zero2_bytes
                else ""
            )
            logger.info(
                f"Token-scaled checkpointing measured step {state.global_step} at {self._measured_tokens} tokens: peak "
                f"{self._measured.peak / gib:.2f} GiB ({self._static_bytes / gib:.2f} GiB constant{zero2_note}), one "
                f"layer's activations {self._measured.layer_recompute_bytes / gib:.3f} GiB, budget "
                f"{self._budget / gib:.2f} GiB."
            )

    def _observe_step_peak(self, step: int) -> None:
        """COLLECTIVE after a step that ran some layer unchecked (one all-reduce; ``_relaxed`` is world-uniform)."""
        relaxed, self._relaxed = self._relaxed, None
        if relaxed is None:
            return
        observed = rank_max([self.reader.peak()])[0]
        if observed > PEAK_GUARD_FRACTION * self._budget:
            self._tighten(step, observed, relaxed)
        elif not self._calibrated:
            self._calibrate(step, observed, relaxed)

    def _calibrate(self, step: int, observed: int, relaxed: _RelaxedMicrobatch) -> None:
        unpadded = scale_step_memory(self._measured, self._static_bytes, relaxed.token_ratio, safety=1.0)
        num_layers = self.context.num_layers
        self.retained_share = calibrate_retained_share(unpadded, num_layers, relaxed.every_n_layers, observed)
        self.safety = CALIBRATED_SAFETY
        self._calibrated = True
        if is_global_main_process():
            gib = 2**30
            layer_bytes = self._measured.layer_recompute_bytes
            logger.info(
                f"Token-scaled checkpointing calibrated at step {step} (every_n_layers={relaxed.every_n_layers}): "
                f"observed peak {observed / gib:.2f} GiB against {relaxed.predicted / gib:.2f} GiB predicted; an "
                f"unchecked layer keeps {self.retained_share * layer_bytes / gib:.3f} GiB of the "
                f"{layer_bytes / gib:.3f} GiB its recompute probed (share {self.retained_share:.2f}), priced with "
                f"{CALIBRATED_SAFETY:.2f}x headroom from here."
            )

    def _tighten(self, step: int, observed: int, relaxed: _RelaxedMicrobatch) -> None:
        """Back to the probe's pricing, or, already there, one policy more recompute from here on."""
        self._calibrated = True
        if self.retained_share < MAX_RETAINED_SHARE or self.safety < TOKEN_SCALED_SAFETY:
            self.retained_share, self.safety = MAX_RETAINED_SHARE, TOKEN_SCALED_SAFETY
            action = "drops its calibration"
        else:
            self.floor_index = min(self.floor_index + 1, len(self._policies) - 1)
            action = f"floors the policy at every_n_layers={self._policies[self.floor_index]}"
        if is_global_main_process():
            gib = 2**30
            logger.warning(
                f"Token-scaled checkpointing: step {step} (every_n_layers={relaxed.every_n_layers}) peaked at "
                f"{observed / gib:.2f} GiB, past {PEAK_GUARD_FRACTION:.0%} of the {self._budget / gib:.2f} GiB budget "
                f"({relaxed.predicted / gib:.2f} GiB predicted), so the plan {action}."
            )


def build_token_scaled_checkpointing_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    multimodal_rows: bool,
    gradient_checkpointing: bool | None = None,
) -> TokenScaledCheckpointingCallback | None:
    """COLLECTIVE where it builds the callback: ``None`` off CUDA or where :func:`refusal_reasons` refuses the run (its
    rule on unpacked rows aside, as each micro-batch is priced by its own token count); else the callback, budgeted on
    the world's smallest device. Reads config and module facts only, so every rank reaches the same verdict."""
    if not torch.cuda.is_available():
        return None
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=True,
        multimodal_rows=multimodal_rows,
        gradient_checkpointing=gradient_checkpointing,
    )
    reasons = refusal_reasons(context)
    if reasons:
        if is_global_main_process():
            logger.info(f"Token-scaled checkpointing is off for this run: {'; '.join(reasons)}.")
        return None
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    return TokenScaledCheckpointingCallback(context, total_device_bytes=total_device_bytes)
