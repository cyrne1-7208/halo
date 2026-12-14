#!/usr/bin/env python
"""Token-scaled checkpointing: step 1 runs fully checkpointed, step 2 is measured, and before every later micro-batch
the world's widest token count re-prices that step onto the policy ladder, the layer flags moving only on a change;
the offline GRPO trainer's gates and hooks around it."""

import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    TokenScaledCheckpointingCallback,
    build_token_scaled_checkpointing_callback,
)
from halo.models.gradient_checkpointing_plan import (
    CALIBRATED_SAFETY,
    DENSE_BUDGET_FRACTION,
    MAX_RETAINED_SHARE,
    MIN_RETAINED_SHARE,
    PEAK_GUARD_FRACTION,
    TOKEN_SCALED_SAFETY,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    calibrate_retained_share,
    candidate_policies,
    checkpointed_layer_count,
    plan_budget_bytes,
    plan_layers,
    predict_peak,
    resolve_policy,
    scale_step_memory,
    token_scaled_candidate_policies,
)
from halo.trainers.grpo.offline import trainer as offline_trainer
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG

LAYERS = 8
STATIC = 1000
MEASURED_TOKENS = 1000
# Every peak 2000 and one layer's activations 100: under a 3400-byte budget, 1.0x the measured tokens fits no
# checkpointing, 1.2x checkpoints every 4th layer, 2.0x every layer.
MEASURED = StepMemory(
    peak=2000,
    head_phase_peak=2000,
    backward_peak=2000,
    layer_recompute_bytes=100,
    layer_input_bytes=0,
    reserved_peak=2000,
    non_torch_bytes=0,
)
TOTAL_DEVICE_BYTES = 4000  # dense budget: int(4000 * 0.85) = 3400
CONTEXT = PlanContext(
    num_layers=LAYERS,
    gradient_checkpointing=True,
    every_n_layers_configured=False,
    offload=False,
    pp_size=1,
    torch_compile=False,
    trains_on_generated_rollouts=False,
    auto_find_batch_size=False,
    packed_rows=True,
    multimodal_rows=False,
    ep_group_size=1,
    looped_layers=False,
)


def _model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**{**TINY_QWEN3_CONFIG, "num_hidden_layers": LAYERS}))
    model.gradient_checkpointing_enable()
    return model.train()


def _checkpointed(model) -> int:
    return sum(layer.gradient_checkpointing for layer in plan_layers(model))


class _FakeProbe:
    def __init__(self, model, reader):
        self.marked = False

    def mark_backward_end(self) -> None:
        self.marked = True

    def close(self) -> StepMemory:
        return MEASURED


_READER = MemoryReader(
    allocated=lambda: STATIC,
    peak=lambda: MEASURED.peak,
    reserved_peak=lambda: MEASURED.reserved_peak,
    reset_peak=lambda: None,
    non_torch=lambda: 0,
)


@pytest.fixture
def callback(monkeypatch):
    monkeypatch.setattr(plan_callback, "StepMemoryProbe", _FakeProbe)
    return TokenScaledCheckpointingCallback(CONTEXT, total_device_bytes=TOTAL_DEVICE_BYTES, reader=_READER)


@pytest.fixture
def applied(monkeypatch) -> list[int]:
    """Every policy the callback applies, applied for real."""
    calls, apply = [], plan_callback.apply_checkpointing_policy

    def recording(model, every_n_layers):
        calls.append(every_n_layers)
        return apply(model, every_n_layers)

    monkeypatch.setattr(plan_callback, "apply_checkpointing_policy", recording)
    return calls


def _step(callback, model, step: int, *micro_batches: int) -> None:
    callback.on_step_begin(None, None, None, model=model)
    for tokens in micro_batches:
        callback.observe_microbatch(model, tokens)
    callback.on_pre_optimizer_step(None, None, None)
    callback.on_step_end(None, SimpleNamespace(global_step=step), None, model=model)


def test_scaling_grows_activations_by_the_token_ratio_with_headroom_and_floors_the_peaks_at_one():
    doubled = scale_step_memory(MEASURED, STATIC, 2.0)
    assert doubled.layer_recompute_bytes == math.ceil(100 * 2.0 * TOKEN_SCALED_SAFETY) >= 240
    assert doubled.peak == STATIC + math.ceil(1000 * (TOKEN_SCALED_SAFETY * 2.0)) >= STATIC + 2400
    halved = scale_step_memory(MEASURED, STATIC, 0.5)
    assert halved.layer_recompute_bytes == math.ceil(100 * 0.5 * TOKEN_SCALED_SAFETY) < 100
    # The gradients inside each peak's share do not shrink with fewer tokens.
    assert (
        halved.peak == halved.head_phase_peak == halved.backward_peak == STATIC + math.ceil(1000 * TOKEN_SCALED_SAFETY)
    )
    assert halved.reserved_peak == MEASURED.reserved_peak and halved.non_torch_bytes == MEASURED.non_torch_bytes
    inputs = scale_step_memory(StepMemory(10, 10, 10, 10, 7, 10, 0), 0, 0.5)
    assert inputs.layer_input_bytes == 3, "the checkpointed input takes the ratio without headroom, rounded down"


def test_the_ladder_is_the_plan_ladder():
    assert candidate_policies(30) == [0, 8, 4, 3, 2, 1]
    assert candidate_policies(LAYERS) == [0, 8, 4, 3, 2, 1]


def test_step_one_warms_fully_checkpointed_and_runs_no_collective(callback, applied, monkeypatch):
    model = _model()
    monkeypatch.setattr(plan_callback, "rank_max", lambda values: pytest.fail("step 1 ran a collective"))
    callback.on_step_begin(None, None, None, model=model)
    callback.observe_microbatch(model, 4 * MEASURED_TOKENS)
    assert applied == [] and _checkpointed(model) == LAYERS and callback.every_n_layers == 1


def test_step_two_is_measured_at_its_widest_micro_batch_without_a_switch(callback, applied):
    model = _model()
    _step(callback, model, 1, MEASURED_TOKENS)
    _step(callback, model, 2, MEASURED_TOKENS // 2, MEASURED_TOKENS)
    assert applied == [] and _checkpointed(model) == LAYERS
    assert callback._measured == MEASURED and callback._measured_tokens == MEASURED_TOKENS
    assert callback._static_bytes == STATIC
    assert callback._budget == int(TOTAL_DEVICE_BYTES * DENSE_BUDGET_FRACTION)


def test_later_micro_batches_switch_on_policy_changes_only_up_and_down_the_ladder(callback, applied):
    model = _model()
    _step(callback, model, 1, MEASURED_TOKENS)
    _step(callback, model, 2, MEASURED_TOKENS)
    expected = [1]
    # Uncalibrated until the end of step 5, the first that runs a layer unchecked.
    for step, (tokens, policy) in enumerate(
        [
            (2 * MEASURED_TOKENS, 1),
            (2 * MEASURED_TOKENS, 1),
            (int(1.2 * MEASURED_TOKENS), 4),
            (MEASURED_TOKENS // 2, 0),
        ],
        start=3,
    ):
        _step(callback, model, step, tokens)
        if expected[-1] != policy:
            expected.append(policy)
        assert callback.every_n_layers == policy
        assert _checkpointed(model) == checkpointed_layer_count(LAYERS, policy)
    assert applied == expected[1:] == [4, 0]


def test_every_rank_prices_the_worlds_widest_micro_batch(callback, applied, monkeypatch):
    model = _model()
    peer_tokens = {"value": MEASURED_TOKENS}
    monkeypatch.setattr(
        plan_callback,
        "rank_max",
        lambda values: [max(values[0], peer_tokens["value"])] if len(values) == 1 else list(values),
    )
    _step(callback, model, 1, 1)
    _step(callback, model, 2, 1)
    assert callback._measured_tokens == MEASURED_TOKENS, "the measured step records the world's widest micro-batch"
    _step(callback, model, 3, 1)
    assert callback.every_n_layers == 0 and applied == [0]
    peer_tokens["value"] = 2 * MEASURED_TOKENS
    _step(callback, model, 4, 1)
    assert callback.every_n_layers == 1
    assert applied == [0, 1], "a short local micro-batch must still take the policy a peer's long one needs"


def test_a_measured_step_with_no_recompute_raises(monkeypatch):
    class _NothingRecomputed(_FakeProbe):
        def close(self):
            return None

    monkeypatch.setattr(plan_callback, "StepMemoryProbe", _NothingRecomputed)
    callback = TokenScaledCheckpointingCallback(CONTEXT, total_device_bytes=TOTAL_DEVICE_BYTES, reader=_READER)
    model = _model()
    _step(callback, model, 1, MEASURED_TOKENS)
    with pytest.raises(RuntimeError, match="no checkpointed layer recomputed"):
        _step(callback, model, 2, MEASURED_TOKENS)


class _Peaks:
    """A reader whose step peak the test sets, counting the resets."""

    def __init__(self):
        self.value = MEASURED.peak
        self.resets = 0
        self.reader = MemoryReader(
            allocated=lambda: STATIC,
            peak=lambda: self.value,
            reserved_peak=lambda: MEASURED.reserved_peak,
            reset_peak=self._reset,
            non_torch=lambda: 0,
        )

    def _reset(self) -> None:
        self.resets += 1


@pytest.fixture
def peaks(monkeypatch) -> _Peaks:
    monkeypatch.setattr(plan_callback, "StepMemoryProbe", _FakeProbe)
    return _Peaks()


def _measured_callback(peaks: _Peaks, model) -> TokenScaledCheckpointingCallback:
    callback = TokenScaledCheckpointingCallback(CONTEXT, total_device_bytes=TOTAL_DEVICE_BYTES, reader=peaks.reader)
    _step(callback, model, 1, MEASURED_TOKENS)
    _step(callback, model, 2, MEASURED_TOKENS)
    return callback


def _budget() -> int:
    return int(TOTAL_DEVICE_BYTES * DENSE_BUDGET_FRACTION)


def test_the_retained_share_inverts_the_prediction_on_the_unchecked_layers():
    # Off: 8 unchecked layers, the backward dropping one recompute, so 7 price the 400 bytes above the base.
    assert calibrate_retained_share(MEASURED, LAYERS, 0, 2400) == pytest.approx(400 / 700)
    # Every 4th: 2 checkpointed, 6 unchecked.
    assert calibrate_retained_share(MEASURED, LAYERS, 4, 2300) == pytest.approx(300 / 600)
    # A checkpointed input is freed by the unchecked layer that keeps it: it adds back per unchecked layer.
    with_input = StepMemory(2000, 2000, 2000, 100, 10, 2000, 0)
    assert calibrate_retained_share(with_input, LAYERS, 4, 2300) == pytest.approx((300 + 6 * 10) / 600)
    # The prediction at the solved share reproduces the observed peak.
    share = calibrate_retained_share(MEASURED, LAYERS, 4, 2300)
    assert predict_peak(scale_step_memory(MEASURED, 0, 1.0, safety=1.0, retained_share=share), LAYERS, 4) == 2300


@pytest.mark.parametrize(
    "every_n, observed, share",
    [
        (0, MEASURED.peak, MIN_RETAINED_SHARE),
        (0, 1500, MIN_RETAINED_SHARE),
        (0, 9000, MAX_RETAINED_SHARE),
        (1, 2400, 1),
    ],
    ids=["at_the_base", "below_the_base", "above_the_probe", "nothing_unchecked"],
)
def test_the_retained_share_never_leaves_its_bounds(every_n, observed, share):
    assert calibrate_retained_share(MEASURED, LAYERS, every_n, observed) == share


def test_a_one_layer_model_off_checkpointing_keeps_the_probe():
    assert calibrate_retained_share(MEASURED, 1, 0, 2050) == MAX_RETAINED_SHARE


def test_the_first_relaxed_step_calibrates_and_later_long_steps_relax_further(peaks, applied):
    model = _model()
    callback = _measured_callback(peaks, model)
    peaks.value = 2400
    _step(callback, model, 3, MEASURED_TOKENS)
    assert callback.every_n_layers == 0, "the uncalibrated plan relaxes the measured token count fully"
    assert callback.retained_share == pytest.approx(400 / 700) and callback.safety == CALIBRATED_SAFETY
    long = int(1.5 * MEASURED_TOKENS)
    uncalibrated, _ = resolve_policy(scale_step_memory(MEASURED, STATIC, 1.5), LAYERS, _budget())
    assert uncalibrated == 1, "the probe's pricing checkpoints every layer at 1.5x"
    peaks.value = 2500
    _step(callback, model, 4, long)
    assert callback.every_n_layers == 8 and _checkpointed(model) == checkpointed_layer_count(LAYERS, 8)
    assert callback.retained_share == pytest.approx(400 / 700), "only the first relaxed step calibrates"
    assert applied == [0, 8]


def test_a_fully_checkpointed_step_reads_no_peak_and_does_not_calibrate(peaks, monkeypatch):
    model = _model()
    callback = _measured_callback(peaks, model)
    reductions = []
    monkeypatch.setattr(plan_callback, "rank_max", lambda values: reductions.append(list(values)) or list(values))
    peaks.value = 10**6
    _step(callback, model, 3, 2 * MEASURED_TOKENS)
    assert callback.every_n_layers == 1
    assert reductions == [[2 * MEASURED_TOKENS]], "a step with every layer checkpointed reduced only its token count"
    assert callback.retained_share == MAX_RETAINED_SHARE and callback.safety == TOKEN_SCALED_SAFETY
    assert callback.floor_index == 0, "the guard tightens only on a step with a layer unchecked"


def test_every_later_step_resets_the_peak(peaks):
    model = _model()
    callback = _measured_callback(peaks, model)
    resets = peaks.resets
    for step in (3, 4, 5):
        _step(callback, model, step, MEASURED_TOKENS)
    assert peaks.resets == resets + 3


def test_calibration_reads_the_worlds_highest_peak(peaks, monkeypatch):
    model = _model()
    callback = _measured_callback(peaks, model)
    peer_peak = 2400
    monkeypatch.setattr(
        plan_callback,
        "rank_max",
        lambda values: [max(values[0], peer_peak) if values[0] > MEASURED_TOKENS else values[0]],
    )
    peaks.value = 2050
    _step(callback, model, 3, MEASURED_TOKENS)
    assert callback.retained_share == pytest.approx(400 / 700), "a rank calibrates on its peer's higher peak"


def test_a_relaxed_peak_past_the_guard_drops_the_calibration_then_raises_the_floor(peaks, applied):
    model = _model()
    callback = _measured_callback(peaks, model)
    peaks.value = 2400
    _step(callback, model, 3, MEASURED_TOKENS)
    assert callback.safety == CALIBRATED_SAFETY
    guard = PEAK_GUARD_FRACTION * _budget()
    peaks.value = math.floor(guard) + 1
    _step(callback, model, 4, MEASURED_TOKENS)
    assert callback.retained_share == MAX_RETAINED_SHARE and callback.safety == TOKEN_SCALED_SAFETY
    assert callback.floor_index == 0
    _step(callback, model, 5, MEASURED_TOKENS)
    assert callback.floor_index == 1, "a second trip, already on the probe's pricing, floors the policy"
    peaks.value = 2000
    _step(callback, model, 6, MEASURED_TOKENS // 2)
    assert callback.every_n_layers == candidate_policies(LAYERS)[1] == 8, "the floor holds on a short step"
    assert callback.retained_share == MAX_RETAINED_SHARE, "a guarded plan never calibrates down again"


def test_a_guard_trip_on_the_first_relaxed_step_floors_without_calibrating(peaks):
    model = _model()
    callback = _measured_callback(peaks, model)
    peaks.value = 4000
    _step(callback, model, 3, MEASURED_TOKENS)
    assert callback.floor_index == 1 and callback.safety == TOKEN_SCALED_SAFETY
    peaks.value = 2000
    _step(callback, model, 4, MEASURED_TOKENS)
    assert callback.retained_share == MAX_RETAINED_SHARE and callback.safety == TOKEN_SCALED_SAFETY


def _training_config(**kwargs):
    defaults = {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "torch_compile": False,
        "auto_find_batch_size": False,
    }
    return SimpleNamespace(**{**defaults, **kwargs})


_LAYOUT = SimpleNamespace(pp_size=1, ep_group_size=8)


def _build(config, model):
    return build_token_scaled_checkpointing_callback(config, model, _LAYOUT, OfflineGRPOTrainer, multimodal_rows=False)


def test_the_builder_is_off_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _build(_training_config(), _model()) is None


@pytest.mark.parametrize(
    "config",
    [
        _training_config(gradient_checkpointing_kwargs={"use_reentrant": True, "every_n_layers": 2}),
        _training_config(torch_compile=True),
        _training_config(gradient_checkpointing=False),
    ],
    ids=["explicit_every_n_layers", "torch_compile", "checkpointing_off"],
)
def test_the_builder_honours_the_plans_refusals(monkeypatch, config):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: pytest.fail("a refused run read the device")
    )
    assert _build(config, _model()) is None


def test_the_builder_takes_unpacked_rows_and_budgets_on_the_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=141 * 2**30))
    callback = _build(_training_config(), _model())
    assert isinstance(callback, TokenScaledCheckpointingCallback)
    assert callback.total_device_bytes == 141 * 2**30
    assert callback.context.num_layers == LAYERS and callback.context.ep_group_size == 8


def _stub_trainer(**attributes) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer._packs_microbatches = False
    for name, value in attributes.items():
        setattr(trainer, name, value)
    return trainer


def _batch():
    return {
        "prompt_input_ids": torch.zeros(2, 5, dtype=torch.long),
        "prompt_attention_mask": torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]),
        "completion_input_ids": torch.zeros(2, 4, dtype=torch.long),
        "completion_attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]),
    }


def test_a_micro_batch_counts_its_real_tokens_when_packed_and_its_grid_when_padded(monkeypatch):
    parent = next(cls for cls in OfflineGRPOTrainer.__mro__[1:] if "training_step" in vars(cls))
    monkeypatch.setattr(parent, "training_step", lambda self, model, inputs, n=None: None)
    assert _stub_trainer()._padded_microbatch_tokens(_batch()) == 2 * (5 + 4)
    seen = []
    plan = SimpleNamespace(observe_microbatch=lambda model, tokens: seen.append(tokens))
    _stub_trainer(_token_scaled_checkpointing=plan, _pp_runner=None, _packs_microbatches=True).training_step(
        None, _batch(), num_items_in_batch=torch.tensor(1.0)
    )
    _stub_trainer(_token_scaled_checkpointing=plan, _pp_runner=None, _packs_microbatches=False).training_step(
        None, _batch(), num_items_in_batch=torch.tensor(1.0)
    )
    assert seen == [3 + 5 + 2 + 4, 2 * (5 + 4)]


def test_the_training_step_hands_each_micro_batch_to_the_plan_before_its_forward(monkeypatch):
    seen = []
    parent = next(cls for cls in OfflineGRPOTrainer.__mro__[1:] if "training_step" in vars(cls))
    monkeypatch.setattr(parent, "training_step", lambda self, model, inputs, n=None: seen.append("forward"))
    plan = SimpleNamespace(observe_microbatch=lambda model, tokens: seen.append(tokens))
    trainer = _stub_trainer(_token_scaled_checkpointing=plan, _pp_runner=None, _packs_microbatches=True)
    trainer.training_step(None, _batch(), num_items_in_batch=torch.tensor(1.0))
    assert seen == [14, "forward"]


def _finishing_trainer(configured: list, *, clear_gc_during_wrap: bool = False) -> OfflineGRPOTrainer:
    """A trainer whose post-``Trainer`` setup runs only the settings' agreement and the checkpointing gate."""
    args = SimpleNamespace(gradient_checkpointing=True)
    trainer = _stub_trainer(
        args=args,
        model=SimpleNamespace(add_model_tags=lambda tags: None),
        ref_model=None,
        _precompute_reference=False,
    )
    for name in (
        "_cache_group_ids",
        "_reject_unreproducible_chunked_head",
        "_verify_full_logits_fit",
        "_warm_packed_scoring",
        "_loss_logits_width",
    ):
        setattr(trainer, name, lambda *a, **kw: None)
    trainer._configure_distributed_modes = (
        (lambda: setattr(args, "gradient_checkpointing", False)) if clear_gc_during_wrap else (lambda: None)
    )
    trainer._configure_token_scaled_checkpointing = (
        lambda *, is_vlm, gradient_checkpointing_enabled=None: configured.append(
            (is_vlm, gradient_checkpointing_enabled)
        )
    )
    return trainer


@pytest.mark.parametrize("value, configures", [(None, True), ("1", True), ("0", False)])
def test_the_selective_checkpointing_knob_defaults_on_and_opts_out(monkeypatch, value, configures):
    if value is None:
        monkeypatch.delenv("HALO_OFFLINE_GRPO_SELECTIVE_GC", raising=False)
    else:
        monkeypatch.setenv("HALO_OFFLINE_GRPO_SELECTIVE_GC", value)
    configured = []
    _finishing_trainer(configured)._finish_offline_init(None, None, is_vlm=False)
    assert configured == ([(False, True)] if configures else [])


def test_selective_checkpointing_survives_ep_clearing_the_training_args_flag(monkeypatch):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_SELECTIVE_GC", raising=False)
    configured = []
    trainer = _finishing_trainer(configured, clear_gc_during_wrap=True)
    trainer._finish_offline_init(None, None, is_vlm=False)
    assert trainer.args.gradient_checkpointing is False
    assert configured == [(False, True)]


def test_the_trainer_leaves_an_explicit_plan_and_a_run_without_checkpointing_alone(monkeypatch):
    monkeypatch.setattr(offline_trainer, "build_token_scaled_checkpointing_callback", lambda *a, **k: pytest.fail())
    for args, callbacks in (
        (SimpleNamespace(gradient_checkpointing=False), []),
        (
            SimpleNamespace(gradient_checkpointing=True),
            [GradientCheckpointingPlanCallback(CONTEXT, total_device_bytes=1)],
        ),
    ):
        trainer = _stub_trainer(args=args, callback_handler=SimpleNamespace(callbacks=callbacks))
        trainer._configure_token_scaled_checkpointing(is_vlm=False)
        assert trainer._token_scaled_checkpointing is None


def test_the_trainer_adds_the_callback_it_builds(monkeypatch):
    built = TokenScaledCheckpointingCallback(CONTEXT, total_device_bytes=TOTAL_DEVICE_BYTES, reader=_READER)
    monkeypatch.setattr(offline_trainer, "build_token_scaled_checkpointing_callback", lambda *a, **k: built)
    added = []
    trainer = _stub_trainer(
        args=SimpleNamespace(gradient_checkpointing=True),
        callback_handler=SimpleNamespace(callbacks=[]),
        accelerator=SimpleNamespace(unwrap_model=lambda model: model),
        model=None,
        add_callback=added.append,
    )
    trainer._configure_token_scaled_checkpointing(is_vlm=False)
    assert added == [built] and trainer._token_scaled_checkpointing is built


def test_deep_model_token_scaled_ladder_adds_intermediate_policies_and_applies_cleanly():
    ladder = token_scaled_candidate_policies(52)
    assert ladder == [0, 8, 4, 3, 2, -3, -4, -6, 1]
    counts = [checkpointed_layer_count(52, k) for k in ladder]
    assert counts == [0, 7, 13, 18, 26, 34, 39, 43, 52]
    assert counts == sorted(set(counts))

    model = _model()
    for k in (-3, -4):
        applied_count = apply_checkpointing_policy(model, k)
        assert applied_count == checkpointed_layer_count(LAYERS, k)
        assert _checkpointed(model) == applied_count


def test_expandable_segments_budget_avoids_multiplicative_fragmentation_haircut(monkeypatch):
    step = StepMemory(
        peak=84 * 2**30,
        head_phase_peak=84 * 2**30,
        backward_peak=84 * 2**30,
        layer_recompute_bytes=1 * 2**30,
        layer_input_bytes=0,
        reserved_peak=96 * 2**30,
        non_torch_bytes=4 * 2**30,
    )
    total = 140 * 2**30
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    default_budget = plan_budget_bytes(step, total, ep_group_size=1)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    expandable_budget = plan_budget_bytes(step, total, ep_group_size=1)
    assert expandable_budget > default_budget + 5 * 2**30
    assert expandable_budget < int(total * DENSE_BUDGET_FRACTION)


def test_fsdp_zero2_static_bytes_prevents_over_scaling_constant_unsharded_weights(monkeypatch):
    # Simulates Muse Glimmer 30B on 8x H200: 21 GiB pre-forward + 52 GiB ZeRO-2 unsharded params = 73 GiB constant.
    gib = 2**30
    step = StepMemory(
        peak=84 * gib,
        head_phase_peak=84 * gib,
        backward_peak=84 * gib,
        layer_recompute_bytes=int(1.25 * gib),
        layer_input_bytes=0,
        reserved_peak=96 * gib,
        non_torch_bytes=4 * gib,
    )
    ctx = PlanContext(**{**CONTEXT.__dict__, "num_layers": 52})
    reader = MemoryReader(
        allocated=lambda: 21 * gib,
        peak=lambda: step.peak,
        reserved_peak=lambda: step.reserved_peak,
        reset_peak=lambda: None,
        non_torch=lambda: step.non_torch_bytes,
    )

    class _Probe:
        def __init__(self, model, r):
            pass

        def mark_backward_end(self):
            pass

        def close(self):
            return step

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(plan_callback, "StepMemoryProbe", _Probe)
    monkeypatch.setattr(plan_callback, "_fsdp_zero2_unsharded_bytes", lambda model: 52 * gib)
    applied_policies = []
    monkeypatch.setattr(
        plan_callback,
        "apply_checkpointing_policy",
        lambda model, k: applied_policies.append(k) or checkpointed_layer_count(52, k),
    )

    cb = TokenScaledCheckpointingCallback(ctx, total_device_bytes=140 * gib, reader=reader)
    _step(cb, None, 1, 5500)
    _step(cb, None, 2, 5500)
    assert cb._static_bytes == 73 * gib
    # Step 3 should relax immediately (not stay stuck at 1) so calibration runs!
    _step(cb, None, 3, 5500)
    assert cb.every_n_layers != 1 and applied_policies, f"expected relaxation on step 3, got {cb.every_n_layers}"
    assert cb._calibrated is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
