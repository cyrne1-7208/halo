#!/usr/bin/env python
"""Offline GRPO's packed scoring: the verdict that turns it on, the varlen set and per-layer-type masks a flattened
micro-batch hands Gemma 4's text model (through the composite too), and per-token log-probs and gradients equal to the
padded full-logits path under a final-logit softcap."""

from types import SimpleNamespace

import pytest
import torch

from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo import packed_forward
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows, packed_attention_mask
from tests.common.length_deal import tiny_llama
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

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


def _text_model(model):
    """The decoder whose ``unique_layer_types`` keys Gemma 4's masks: the backbone itself, or the composite's tower."""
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
    # Zero for an untouched parameter: a padded row's pad tokens reach experts no packed token routes to.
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


def test_negative_control_an_uncapped_head_misses_the_capped_reference():
    capped, _ = _logps_and_grads(_gemma4(0.5), packed=False)
    model = _gemma4(0.5)
    model.config.final_logit_softcapping = None
    uncapped, _ = _logps_and_grads(model, packed=False)
    assert (capped - uncapped).abs().max() > 1e-2


@pytest.mark.parametrize("composite", [False, True], ids=["text_model", "conditional_generation"])
def test_flex_sliding_hands_the_text_model_the_varlen_set_and_no_mask_per_layer_type(monkeypatch, composite):
    model = _gemma4(30.0, composite=composite)
    reference, _ = _logps_and_grads(_gemma4(30.0, composite=composite), packed=False)
    _backend(monkeypatch, SDPA_FLEX_SLIDING)
    calls = _spy_text_model(model, monkeypatch)
    packed, _ = _logps_and_grads(model, packed=True)
    assert len(calls) == 1, "a packed micro-batch must reach the text decoder in one call"
    call = calls[0]
    lengths = [p + c for p, c in zip(PROMPT_LENS, COMPLETION_LENS, strict=True)]
    bounds = torch.tensor([0, *lengths]).cumsum(0).tolist()
    assert call["cu_seq_lens_q"].tolist() == bounds and call["cu_seq_lens_q"].dtype == torch.int32
    assert call["cu_seq_lens_k"] is call["cu_seq_lens_q"]
    assert call["max_length_q"] == call["max_length_k"] == max(lengths)
    assert call["attention_mask"] == dict.fromkeys(sorted(set(LAYER_TYPES)))
    assert call["position_ids"].tolist() == [[pos for length in lengths for pos in range(length)]]
    torch.testing.assert_close(packed, reference, **_TOL)


def test_flash_takes_the_varlen_set_and_derives_its_masks(monkeypatch):
    model = _gemma4(30.0)
    _backend(monkeypatch, "flash_attention_2")
    calls = _spy_text_model(model, monkeypatch)
    _logps_and_grads(model, packed=True)
    assert calls[0]["attention_mask"] is None and calls[0]["cu_seq_lens_q"] is not None


def test_varlen_off_leaves_the_mask_to_the_backbone_and_carries_no_varlen_set(monkeypatch):
    model = _gemma4(30.0)
    monkeypatch.setenv("HALO_FLEX_SLIDING_VARLEN", "0")
    _backend(monkeypatch, SDPA_FLEX_SLIDING)
    calls = _spy_text_model(model, monkeypatch)
    _logps_and_grads(model, packed=True)
    assert calls[0]["attention_mask"] is None and "cu_seq_lens_q" not in calls[0]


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


def test_the_per_layer_type_mask_needs_the_varlen_set_and_flex_sliding(monkeypatch):
    model = _gemma4(30.0, composite=True)
    with_varlen = PackedRows(None, None, {"cu_seq_lens_q": torch.tensor([0, 3])}, None)
    _backend(monkeypatch, SDPA_FLEX_SLIDING)
    assert packed_attention_mask(model, with_varlen) == {"full_attention": None, "sliding_attention": None}
    assert packed_attention_mask(model, PackedRows(None, None, {}, None)) is None
    _backend(monkeypatch, "flash_attention_3")
    assert packed_attention_mask(model, with_varlen) is None


@pytest.mark.parametrize("attn_impl", [SDPA_FLEX_SLIDING, "flash_attention_2", "flash_attention_3"])
def test_a_text_run_on_a_varlen_backend_packs(monkeypatch, attn_impl):
    _backend(monkeypatch, attn_impl)
    assert offline_rules.packed_scoring_refusal(_gemma4(30.0), _TEXT_ONLY, is_vlm=False) is None


@pytest.mark.parametrize(
    "case, expected",
    [
        ("packed_off", "HALO_OFFLINE_GRPO_PACKED"),
        ("varlen_off", "cu_seq_lens"),
        ("plain_sdpa", "cu_seq_lens"),
        ("cp", "context parallelism"),
        ("pp", "pipeline"),
        ("image_rows", "image rows"),
        ("unmarked_mixer", "linear-attention layers"),
    ],
)
def test_each_refusal_keeps_the_padded_path(monkeypatch, case, expected):
    model, layout, is_vlm = _gemma4(30.0), _TEXT_ONLY, False
    _backend(monkeypatch, "sdpa" if case == "plain_sdpa" else SDPA_FLEX_SLIDING)
    if case == "packed_off":
        monkeypatch.setenv("HALO_OFFLINE_GRPO_PACKED", "0")
    elif case == "varlen_off":
        monkeypatch.setenv("HALO_FLEX_SLIDING_VARLEN", "0")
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


def test_the_trainer_turns_on_packing_and_the_chunked_head_together(monkeypatch):
    _backend(monkeypatch, SDPA_FLEX_SLIDING)
    trainer = _stub_trainer(_gemma4(30.0), packed=False)
    trainer._configure_packed_scoring(trainer.model, _TEXT_ONLY, is_vlm=False)
    assert trainer._packs_microbatches is True and trainer._use_chunked_grpo_logprobs is True


def test_an_opted_out_run_keeps_its_own_scorer(monkeypatch):
    _backend(monkeypatch, SDPA_FLEX_SLIDING)
    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACKED", "0")
    trainer = _stub_trainer(_gemma4(30.0), packed=False)
    trainer._configure_packed_scoring(trainer.model, _TEXT_ONLY, is_vlm=False)
    assert trainer._packs_microbatches is False and trainer._use_chunked_grpo_logprobs is False


def test_a_head_the_chunked_projection_cannot_reproduce_keeps_the_padded_path(monkeypatch):
    _backend(monkeypatch, SDPA_FLEX_SLIDING)
    trainer = _stub_trainer(_gemma4(30.0), packed=False)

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
    model = _gemma4(30.0).eval()
    trainer = _stub_trainer(model, packed=True)
    trainer._packed_logps = lambda *args, **kwargs: pytest.fail("an evaluation forward took the packed branch")
    input_ids, attention_mask, keep = _collated_batch(model.config.vocab_size)
    with torch.no_grad():
        trainer._get_per_token_logps(model, input_ids, attention_mask, keep, {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
