#!/usr/bin/env python
"""Offline GRPO's packed scoring: the verdict that turns it on, Hopper's FA3 attention default, the varlen set and
per-layer-type masks a flattened micro-batch hands multi-layer-type text decoders (Gemma 4 and Muse Glimmer), and
per-token log-probs and gradients equal to the padded full-logits path under logit scaling and softcapping."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.ministral3.modeling_ministral3 import get_llama_4_attn_scale

from halo.entrypoints import model_setup
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.moe import family_specs
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo import packed_forward
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows, packed_attention_mask
from tests.common.length_deal import tiny_llama
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_MINISTRAL3_VLM_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    tiny_family_model,
)

SEED = 23
# Rows past the 4-token window, a 1-token prompt and a 1-token completion, whose spans the scorer widens.
PROMPT_LENS = (5, 3, 7, 1)
COMPLETION_LENS = (6, 4, 2, 1)
WINDOW = 4
LAYER_TYPES = ["sliding_attention", "full_attention"]
VARLEN_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
_TOL = {"rtol": 1e-4, "atol": 1e-5}
_TEXT_ONLY = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)


def _gemma4(softcap: float, *, composite: bool = False):
    family = TINY_MOE_VLM_FAMILIES["gemma4"] if composite else TINY_MOE_FAMILIES["gemma4_text"]
    torch.manual_seed(SEED)
    overrides = {
        "final_logit_softcapping": softcap,
        "sliding_window": WINDOW,
        "layer_types": LAYER_TYPES,
        "num_kv_shared_layers": 0,
    }
    return tiny_family_model(family, overrides=overrides).float().train()


def _muse_glimmer():
    torch.manual_seed(SEED)
    return tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()


def _text_model(model):
    """The decoder whose layer types key per-type masks: the backbone itself, or the composite's tower."""
    backbone = hidden_state_backbone(model)
    return getattr(backbone, "language_model", backbone)


def _stub_trainer(model, *, packed: bool) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = packed
    trainer._packs_microbatches = packed
    trainer._pp_runner = None
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(policy_gradient_formulation="reinforce")
    trainer.beta = 0.0
    trainer.model = model
    return trainer


def _collated_batch(vocab_size: int):
    """Left-padded prompts joined to right-padded completions, as ``_joined_rows`` builds them."""
    generator = torch.Generator().manual_seed(SEED + 1)
    max_p, max_c = max(PROMPT_LENS), max(COMPLETION_LENS)
    input_ids = torch.zeros(len(PROMPT_LENS), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (p_len, c_len) in enumerate(zip(PROMPT_LENS, COMPLETION_LENS, strict=True)):
        input_ids[i, max_p - p_len : max_p + c_len] = torch.randint(
            1, vocab_size, (p_len + c_len,), generator=generator
        )
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
    return input_ids, attention_mask, max_c


def _completion_mask(attention_mask: torch.Tensor, keep: int) -> torch.Tensor:
    return attention_mask[:, -keep:].bool()


def _logps_and_grads(model, *, packed: bool):
    input_ids, attention_mask, keep = _collated_batch(model.config.get_text_config().vocab_size)
    model.zero_grad(set_to_none=True)
    logps = _stub_trainer(model, packed=packed)._get_per_token_logps(model, input_ids, attention_mask, keep, {})
    mask = _completion_mask(attention_mask, keep)
    (logps * mask).sum().backward()
    grads = {
        name: torch.zeros_like(p) if p.grad is None else p.grad.clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    return logps.detach() * mask, grads


def _spy_text_model(model, monkeypatch) -> list[dict]:
    """Record each call into the text decoder, then run it on masks derived from ``position_ids``, which the CPU
    attention reads in place of the varlen set."""
    text = _text_model(model)
    original, calls = text.forward, []

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        for key in VARLEN_KEYS:
            kwargs.pop(key, None)
        return original(*args, **{**kwargs, "attention_mask": None})

    monkeypatch.setattr(text, "forward", spy)
    return calls


def _backend(monkeypatch, attn_impl: str) -> None:
    monkeypatch.setattr(packed_forward, "effective_attn_implementation", lambda config: attn_impl)
    monkeypatch.setattr(offline_rules, "effective_attn_implementation", lambda config: attn_impl)


@pytest.mark.parametrize("softcap", [30.0, 0.5], ids=["gemma4_release_cap", "binding_cap"])
@pytest.mark.parametrize("composite", [False, True], ids=["text_model", "conditional_generation"])
def test_packed_chunked_logps_and_gradients_match_the_padded_full_logits_path(softcap, composite):
    """A cap that binds hard (0.5) fails the match if the chunked head drops the transform read off ``text_config``."""
    padded, padded_grads = _logps_and_grads(_gemma4(softcap, composite=composite), packed=False)
    packed, packed_grads = _logps_and_grads(_gemma4(softcap, composite=composite), packed=True)
    torch.testing.assert_close(packed, padded, **_TOL)
    assert padded.abs().sum() > 0
    assert packed_grads.keys() == padded_grads.keys()
    assert any(grad.abs().sum() > 0 for grad in packed_grads.values())
    for name, grad in packed_grads.items():
        torch.testing.assert_close(grad, padded_grads[name], rtol=1e-3, atol=1e-5, msg=name)


def test_muse_glimmer_packed_chunked_logps_and_gradients_match_padded():
    """Muse Glimmer scales by output_multiplier and softcaps, mixes sliding RoPE and full NoPE layers, and loads as a
    composite; packed chunked scoring must reproduce padded full-logits log-probs and gradients."""
    padded, padded_grads = _logps_and_grads(_muse_glimmer(), packed=False)
    packed, packed_grads = _logps_and_grads(_muse_glimmer(), packed=True)
    torch.testing.assert_close(packed, padded, **_TOL)
    assert padded.abs().sum() > 0
    assert packed_grads.keys() == padded_grads.keys()
    for name, grad in packed_grads.items():
        torch.testing.assert_close(grad, padded_grads[name], rtol=1e-3, atol=1e-5, msg=name)


def test_negative_control_an_uncapped_head_misses_the_capped_reference():
    capped, _ = _logps_and_grads(_gemma4(0.5), packed=False)
    model = _gemma4(0.5)
    model.config.final_logit_softcapping = None
    uncapped, _ = _logps_and_grads(model, packed=False)
    assert (capped - uncapped).abs().max() > 1e-2


@pytest.mark.parametrize(
    "builder",
    [lambda: _gemma4(30.0, composite=True), _muse_glimmer],
    ids=["gemma4_composite", "muse_glimmer_composite"],
)
def test_flash_hands_multi_layer_type_models_the_varlen_set_and_empty_mask_dict(monkeypatch, builder):
    model = builder()
    reference, _ = _logps_and_grads(builder(), packed=False)
    _backend(monkeypatch, "flash_attention_3")
    calls = _spy_text_model(model, monkeypatch)
    packed, _ = _logps_and_grads(model, packed=True)
    assert len(calls) == 1, "a packed micro-batch must reach the text decoder in one call"
    call = calls[0]
    lengths = [p + c for p, c in zip(PROMPT_LENS, COMPLETION_LENS, strict=True)]
    bounds = torch.tensor([0, *lengths]).cumsum(0).tolist()
    assert call["cu_seq_lens_q"].tolist() == bounds and call["cu_seq_lens_q"].dtype == torch.int32
    assert call["cu_seq_lens_k"] is call["cu_seq_lens_q"]
    assert call["max_length_q"] == call["max_length_k"] == max(lengths)
    assert call["attention_mask"] == {"full_attention": None, "sliding_attention": None}
    assert call["position_ids"].tolist() == [[pos for length in lengths for pos in range(length)]]
    torch.testing.assert_close(packed, reference, **_TOL)


def test_varlen_rows_carry_the_document_bounds_one_document_included():
    one = build_packed_rows(torch.tensor([[5, 6, 7]]), [(0, 3)], [2], SegmentMarkers(), varlen=True)
    assert one.kwargs["cu_seq_lens_q"].tolist() == [0, 3] and one.kwargs["max_length_q"] == 3
    ids = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25], [0, 0, 0, 31, 32]])
    rows = build_packed_rows(ids, [(2, 5), (0, 5), (3, 5)], [2, 1, 1], SegmentMarkers(seq_idx=True), varlen=True)
    assert rows.kwargs["cu_seq_lens_q"].tolist() == [0, 3, 8, 10]
    assert (
        rows.kwargs["cu_seq_lens_q"].dtype == torch.int32
        and rows.kwargs["cu_seq_lens_k"] is rows.kwargs["cu_seq_lens_q"]
    )
    assert rows.kwargs["max_length_q"] == rows.kwargs["max_length_k"] == 5
    assert rows.kwargs["seq_idx"].tolist() == [[0, 0, 0, 1, 1, 1, 1, 1, 2, 2]]


def test_the_per_layer_type_mask_needs_the_varlen_set_and_flash_backend(monkeypatch):
    model = _muse_glimmer()
    with_varlen = PackedRows(None, None, {"cu_seq_lens_q": torch.tensor([0, 3])}, None)
    _backend(monkeypatch, "flash_attention_3")
    assert packed_attention_mask(model, with_varlen) == {"full_attention": None, "sliding_attention": None}
    assert packed_attention_mask(model, PackedRows(None, None, {}, None)) is None
    _backend(monkeypatch, "sdpa")
    assert packed_attention_mask(model, with_varlen) is None


@pytest.mark.parametrize("attn_impl", ["flash_attention_2", "flash_attention_3"])
def test_a_text_run_on_a_varlen_backend_packs(monkeypatch, attn_impl):
    _backend(monkeypatch, attn_impl)
    assert offline_rules.packed_scoring_refusal(_muse_glimmer(), _TEXT_ONLY, is_vlm=False) is None


@pytest.mark.parametrize(
    "case, expected",
    [
        ("packed_off", "HALO_OFFLINE_GRPO_PACKED"),
        ("plain_sdpa", "cu_seq_lens"),
        ("cp", "context parallelism"),
        ("pp", "pipeline"),
        ("image_rows", "image rows"),
        ("unmarked_mixer", "linear-attention layers"),
    ],
)
def test_each_refusal_keeps_the_padded_path(monkeypatch, case, expected):
    model, layout, is_vlm = _muse_glimmer(), _TEXT_ONLY, False
    _backend(monkeypatch, "sdpa" if case == "plain_sdpa" else "flash_attention_3")
    if case == "packed_off":
        monkeypatch.setenv("HALO_OFFLINE_GRPO_PACKED", "0")
    elif case == "cp":
        layout = SimpleNamespace(is_cp_mode=True, is_pp_mode=False)
    elif case == "pp":
        layout = SimpleNamespace(is_cp_mode=False, is_pp_mode=True)
    elif case == "image_rows":
        is_vlm = True
    elif case == "unmarked_mixer":
        monkeypatch.setattr(offline_rules, "find_unmarked_sequence_mixer", lambda config: "linear-attention layers")
    refusal = offline_rules.packed_scoring_refusal(model, layout, is_vlm=is_vlm)
    assert refusal is not None and expected in refusal


def test_hopper_offline_grpo_defaults_to_loader_flash_choice_for_text_runs(monkeypatch):
    cfg = _muse_glimmer().config
    model_args = SimpleNamespace(attn_implementation=None)
    monkeypatch.setattr(model_setup, "preferred_flash_impl", lambda: "flash_attention_3")
    assert (
        model_setup.default_offline_grpo_attn_implementation(model_args, sinks_reset=True, checkpoint_config=cfg)
        is None
    )
    assert (
        model_setup.default_offline_grpo_attn_implementation(
            model_args, sinks_reset=True, is_vlm=True, checkpoint_config=cfg
        )
        == "sdpa"
    )
    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACKED", "0")
    assert (
        model_setup.default_offline_grpo_attn_implementation(model_args, sinks_reset=True, checkpoint_config=cfg)
        == "sdpa"
    )


def test_the_trainer_turns_on_packing_and_the_chunked_head_together(monkeypatch):
    _backend(monkeypatch, "flash_attention_3")
    trainer = _stub_trainer(_muse_glimmer(), packed=False)
    trainer._configure_packed_scoring(trainer.model, _TEXT_ONLY, is_vlm=False)
    assert trainer._packs_microbatches is True and trainer._use_chunked_grpo_logprobs is True


def test_an_opted_out_run_keeps_its_own_scorer(monkeypatch):
    _backend(monkeypatch, "flash_attention_3")
    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACKED", "0")
    trainer = _stub_trainer(_muse_glimmer(), packed=False)
    trainer._configure_packed_scoring(trainer.model, _TEXT_ONLY, is_vlm=False)
    assert trainer._packs_microbatches is False and trainer._use_chunked_grpo_logprobs is False


def test_a_head_the_chunked_projection_cannot_reproduce_keeps_the_padded_path(monkeypatch):
    _backend(monkeypatch, "flash_attention_3")
    trainer = _stub_trainer(_muse_glimmer(), packed=False)

    def unreproducible(model):
        raise ValueError("a DoRA adapter on lm_head")

    monkeypatch.setattr(trainer, "_resolve_output_embedding", unreproducible)
    trainer._configure_packed_scoring(trainer.model, _TEXT_ONLY, is_vlm=False)
    assert trainer._packs_microbatches is False and trainer._use_chunked_grpo_logprobs is False


def test_an_image_batch_reaching_a_packed_forward_raises():
    model = tiny_llama(64, SEED).train()
    input_ids, attention_mask, keep = _collated_batch(64)
    with pytest.raises(RuntimeError, match="Packed micro-batches carry no vision inputs"):
        _stub_trainer(model, packed=True)._get_per_token_logps(
            model, input_ids, attention_mask, keep, {"pixel_values": torch.zeros(1, 3, 4, 4)}
        )


def test_evaluation_forwards_keep_the_per_row_path():
    model = _muse_glimmer().eval()
    trainer = _stub_trainer(model, packed=True)
    trainer._packed_logps = lambda *args, **kwargs: pytest.fail("an evaluation forward took the packed branch")
    input_ids, attention_mask, keep = _collated_batch(model.config.get_text_config().vocab_size)
    with torch.no_grad():
        trainer._get_per_token_logps(model, input_ids, attention_mask, keep, {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_llama_4_scaled_tower_packs_while_padded_rows_still_go_alone(monkeypatch):
    _backend(monkeypatch, "flash_attention_3")
    model = tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY)
    assert family_specs.attention_reads_row_positions(model.config), "the premise: its padded rows go alone"
    assert not family_specs.attention_reads_row_index(model.config)
    assert offline_rules.packed_scoring_refusal(model, _TEXT_ONLY, is_vlm=False) is None
    assert offline_rules.packed_scoring_refusal(model, _TEXT_ONLY, is_vlm=True) is not None


def test_a_family_that_reads_the_row_index_is_still_refused(monkeypatch):
    _backend(monkeypatch, "flash_attention_3")
    model = tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY)
    monkeypatch.setattr(
        family_specs,
        "find_moe_family_spec_for_config",
        lambda config: SimpleNamespace(attention_reads_row_positions=True),
    )
    refusal = offline_rules.packed_scoring_refusal(model, _TEXT_ONLY, is_vlm=False)
    assert refusal is not None and "row index" in refusal


def test_packed_position_ids_give_each_document_the_query_scale_it_has_alone():
    beta, window = 0.1, 8
    lengths = (11, 13)
    per_document = [torch.arange(length)[None] for length in lengths]
    alone = torch.cat([get_llama_4_attn_scale(pos, beta, window) for pos in per_document], dim=2)
    packed = get_llama_4_attn_scale(torch.cat(per_document, dim=1), beta, window)
    assert torch.equal(packed, alone)
    assert not torch.equal(packed, get_llama_4_attn_scale(torch.arange(sum(lengths))[None], beta, window)), (
        "the scale must move across the window, or the check proves nothing"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
