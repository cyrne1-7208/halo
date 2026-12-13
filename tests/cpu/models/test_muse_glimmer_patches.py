#!/usr/bin/env python
"""CPU contract tests for Muse Glimmer's fused-op patches and FSDP2 media-module isolation & unit prefetch."""

import copy
from datetime import timedelta

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.callbacks.gradient_checkpointing_plan import _fsdp_zero2_unsharded_bytes
from halo.distributed import fsdp as fsdp_mod
from halo.models.families import muse_glimmer as mg_patches
from halo.models.introspection.module_tree import backbone_with_layers
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


@pytest.fixture
def restore_muse_glimmer_forwards():
    classes_and_originals = [
        (modeling_muse_glimmer.MuseGlimmerRMSNorm, mg_patches.UPSTREAM_RMS_NORM_FORWARD),
        (modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, mg_patches.UPSTREAM_CENTERED_RMS_NORM_FORWARD),
        (modeling_muse_glimmer.MuseGlimmerTextMLP, mg_patches.UPSTREAM_TEXT_MLP_FORWARD),
        (modeling_muse_glimmer.MuseGlimmerTextAttention, mg_patches.UPSTREAM_TEXT_ATTENTION_FORWARD),
        (modeling_muse_glimmer.MuseGlimmerModel, mg_patches.UPSTREAM_MODEL_FORWARD),
    ]
    for cls, orig in classes_and_originals:
        cls.forward = orig
    try:
        yield
    finally:
        for cls, orig in classes_and_originals:
            cls.forward = orig


def test_apply_muse_glimmer_patches_is_idempotent_and_honors_opt_out(monkeypatch, restore_muse_glimmer_forwards):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_FUSED_OPS", "0")
    mg_patches.apply_muse_glimmer_patches()
    assert (
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is mg_patches.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    )

    monkeypatch.setenv("HALO_MUSE_GLIMMER_FUSED_OPS", "1")
    mg_patches.apply_muse_glimmer_patches()
    assert modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is mg_patches._centered_rms_norm_forward
    assert modeling_muse_glimmer.MuseGlimmerRMSNorm.forward is mg_patches._rms_norm_forward
    assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is mg_patches._text_mlp_forward
    assert modeling_muse_glimmer.MuseGlimmerTextAttention.forward is mg_patches._text_attention_forward
    assert modeling_muse_glimmer.MuseGlimmerModel.forward is mg_patches._model_forward
    # Second call is a clean no-op.
    mg_patches.apply_muse_glimmer_patches()


def test_patched_muse_glimmer_cpu_forward_and_backward_match_upstream(restore_muse_glimmer_forwards):
    torch.manual_seed(7)
    base = tiny_family_model(FAMILY).float().train()
    patched = copy.deepcopy(base)
    vocab = base.config.text_config.vocab_size
    ids = torch.randint(1, vocab, (2, 12), generator=torch.Generator().manual_seed(11))

    out_base = base(input_ids=ids, labels=ids, use_cache=False)
    out_base.loss.backward()

    mg_patches.apply_muse_glimmer_patches()
    out_patched = patched(input_ids=ids, labels=ids, use_cache=False)
    out_patched.loss.backward()

    torch.testing.assert_close(out_patched.logits, out_base.logits, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out_patched.loss, out_base.loss, rtol=1e-6, atol=1e-6)
    base_params = dict(base.named_parameters())
    for name, p in patched.named_parameters():
        if base_params[name].grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, base_params[name].grad, rtol=1e-5, atol=1e-6, msg=name)


def test_isolate_media_modules_shards_vision_tower_adapter_and_projection_separately():
    torch.manual_seed(0)
    model = tiny_family_model(FAMILY).float()
    underlying = backbone_with_layers(model)
    sharded_modules: list[tuple[torch.nn.Module, ...]] = []

    def fake_shard(*modules, reserved):
        sharded_modules.append(modules)

    def fake_left_out(modules, reserved):
        return fsdp_mod.IdentityParamSet()

    count, names = fsdp_mod._isolate_media_modules(
        model, underlying, fake_shard, fake_left_out, fsdp_mod.IdentityParamSet()
    )
    assert count == 3
    assert set(names) == {"model.vision_tower", "model.vision_adapter", "model.vision_projection"}
    assert len(sharded_modules) == 3
    assert all(m[0] is not underlying for m in sharded_modules)


def test_configure_unit_prefetch_links_consecutive_fsdp_units(monkeypatch):
    class _FakeFSDPUnit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fwd_prefetch = None
            self.bwd_prefetch = None

        def set_modules_to_forward_prefetch(self, mods):
            self.fwd_prefetch = mods

        def set_modules_to_backward_prefetch(self, mods):
            self.bwd_prefetch = mods

    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPUnit)
    units = [_FakeFSDPUnit(), _FakeFSDPUnit(), _FakeFSDPUnit()]

    fsdp_mod._configure_unit_prefetch(units, reshard_after_forward=False)
    assert units[0].fwd_prefetch == [units[1]]
    assert units[1].fwd_prefetch == [units[2]]
    assert units[2].fwd_prefetch is None
    assert all(u.bwd_prefetch is None for u in units)

    units_z3 = [_FakeFSDPUnit(), _FakeFSDPUnit(), _FakeFSDPUnit()]
    fsdp_mod._configure_unit_prefetch(units_z3, reshard_after_forward=True)
    assert units_z3[0].fwd_prefetch == [units_z3[1]]
    assert units_z3[1].bwd_prefetch == [units_z3[0]]
    assert units_z3[2].bwd_prefetch == [units_z3[1]]

    monkeypatch.setenv("HALO_FSDP_FORWARD_PREFETCH", "0")
    units_off = [_FakeFSDPUnit(), _FakeFSDPUnit()]
    fsdp_mod._configure_unit_prefetch(units_off, reshard_after_forward=True)
    assert units_off[0].fwd_prefetch is None and units_off[1].bwd_prefetch is None


def _fsdp2_isolated_vision_worker(rank: int, use_gc: bool) -> None:
    torch.manual_seed(0)
    model = tiny_family_model(FAMILY).float().train()
    if use_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mesh = init_device_mesh("cpu", (2,))
    policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    fsdp_mod.apply_fsdp2_per_layer(
        model,
        mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=fsdp_mod.IdentityParamSet(),
        isolate_unused_vision=True,
    )
    for attr in ("vision_tower", "vision_adapter", "vision_projection"):
        sub = getattr(model.model, attr)
        assert isinstance(sub, FSDPModule), attr

    vocab = model.config.text_config.vocab_size
    ids = torch.randint(1, vocab, (2, 10), generator=torch.Generator().manual_seed(31 + rank))
    out = model(input_ids=ids, labels=ids, use_cache=False)
    # Unused media modules must never unshard on a text-only forward.
    for attr in ("vision_tower", "vision_adapter", "vision_projection"):
        group = getattr(model.model, attr)._get_fsdp_state()._fsdp_param_group
        assert not group.is_unsharded, f"{attr} unsharded during text-only forward"

    out.loss.backward()
    groups = fsdp_mod.fsdp2_param_groups(model)
    fsdp_mod.complete_fsdp2_post_backward(groups)
    fsdp_mod.reject_unfinished_fsdp2_backward(groups)
    # Active ZeRO-2 unsharded bytes must cover text+head params and exclude isolated unused media modules.
    zero2_bytes = _fsdp_zero2_unsharded_bytes(model)
    expected_text_bytes = sum(
        p.numel() * p.dtype.itemsize for p in model.parameters() if p.grad is not None
    )
    assert zero2_bytes == expected_text_bytes and zero2_bytes > 0
    for attr in ("vision_tower", "vision_adapter", "vision_projection"):
        sub = getattr(model.model, attr)
        assert not sub._get_fsdp_state()._fsdp_param_group.is_unsharded
        assert all(p.grad is None for p in sub.parameters()), f"{attr} received unexpected grad"
    assert any(p.grad is not None for p in model.model.language_model.parameters())


@pytest.mark.parametrize("use_gc", [False, True], ids=["no_gc", "non_reentrant_gc"])
def test_fsdp2_isolated_vision_and_forward_prefetch_work_end_to_end(use_gc):
    run_gloo_ranks(_fsdp2_isolated_vision_worker, 2, use_gc, pg_timeout=timedelta(seconds=60))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
