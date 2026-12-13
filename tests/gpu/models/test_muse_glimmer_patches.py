#!/usr/bin/env python
"""GPU numerical parity and microbenchmark verification for Muse Glimmer's fused CUDA ops:
Liger centered/scaled RMSNorm, Triton SwiGLU (GluCombine.silu), zero-transpose 3D packed varlen attention
(both sliding-window RoPE and full NoPE layers under FA3/FA2), and end-to-end packed Offline GRPO scoring
with and without non-reentrant gradient checkpointing."""

import copy
import time
from types import SimpleNamespace

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import head_logprobs as head_lp
from halo.kernels.fused_glu import GluCombine
from halo.models.attention.selection import preferred_flash_impl
from halo.models.families import muse_glimmer as mg_patches
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

DEV = "cuda"
FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


def _restore_upstream() -> None:
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = mg_patches.UPSTREAM_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = mg_patches.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextMLP.forward = mg_patches.UPSTREAM_TEXT_MLP_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextAttention.forward = mg_patches.UPSTREAM_TEXT_ATTENTION_FORWARD
    modeling_muse_glimmer.MuseGlimmerModel.forward = mg_patches.UPSTREAM_MODEL_FORWARD


def check_centered_and_plain_rmsnorm_parity() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 256, 512, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn_like(x)

    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(512).to(DEV, dtype=torch.bfloat16)
    torch.nn.init.normal_(centered.weight, std=0.1)
    y_ref = mg_patches.UPSTREAM_CENTERED_RMS_NORM_FORWARD(centered, x)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x, centered.weight), dout)

    y_opt = mg_patches._centered_rms_norm_forward(centered, x)
    dx_opt, dw_opt = torch.autograd.grad(y_opt, (x, centered.weight), dout)
    torch.testing.assert_close(y_opt, y_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dx_opt, dx_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dw_opt, dw_ref, rtol=2e-2, atol=2e-2)

    for with_scale in (True, False):
        norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(512, with_scale=with_scale).to(DEV, dtype=torch.bfloat16)
        y_ref = mg_patches.UPSTREAM_RMS_NORM_FORWARD(norm, x)
        y_opt = mg_patches._rms_norm_forward(norm, x)
        torch.testing.assert_close(y_opt, y_ref, rtol=2e-2, atol=2e-2)
        inputs = (x, norm.weight) if with_scale else (x,)
        g_ref = torch.autograd.grad(y_ref, inputs, dout)
        g_opt = torch.autograd.grad(y_opt, inputs, dout)
        for a, b in zip(g_opt, g_ref, strict=True):
            torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-2)
    log("  Centered & plain RMSNorm parity PASS")


def check_triton_swiglu_parity_and_bench() -> None:
    torch.manual_seed(1)
    # Full Muse Glimmer 30B packed shape: N=5120, I=19968.
    gate = torch.randn(1, 5120, 19968, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    up = torch.randn(1, 5120, 19968, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn_like(gate)

    def eager(g, u):
        return torch.nn.functional.silu(g) * u

    compiled = torch.compile(
        eager, dynamic=True, fullgraph=True, options={"deterministic": True, "compile_threads": 1}
    )
    triton_glu = GluCombine.silu()

    y_ref = eager(gate, up)
    dg_ref, du_ref = torch.autograd.grad(y_ref, (gate, up), dout)
    y_tri = triton_glu(gate, up)
    dg_tri, du_tri = torch.autograd.grad(y_tri, (gate, up), dout)
    torch.testing.assert_close(y_tri, y_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dg_tri, dg_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(du_tri, du_ref, rtol=2e-2, atol=2e-2)

    def _time(fn):
        for _ in range(3):
            y = fn(gate, up)
            torch.autograd.grad(y, (gate, up), dout)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            y = fn(gate, up)
            torch.autograd.grad(y, (gate, up), dout)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / 10

    ms_eager = _time(eager)
    ms_compiled = _time(compiled)
    ms_triton = _time(triton_glu)
    log(
        f"  SwiGLU [1, 5120, 19968] fwd+bwd: eager={ms_eager:.3f} ms, "
        f"compiled={ms_compiled:.3f} ms, triton={ms_triton:.3f} ms"
    )


def check_attention_layer_parity() -> None:
    """Direct 1-layer parity of zero-transpose packed varlen attention (both sliding RoPE and full NoPE) against
    upstream transformers on the exact same packed varlen inputs."""
    _restore_upstream()
    attn_impl = preferred_flash_impl()
    if attn_impl == "flash_attention_4":
        attn_impl = "flash_attention_2"
    torch.manual_seed(29)
    model = tiny_family_model(FAMILY).to(DEV, dtype=torch.bfloat16).train()
    text_cfg = model.config.text_config
    text_cfg._attn_implementation = attn_impl
    seq_lens = [11, 7, 10, 4]
    total = sum(seq_lens)
    cu = torch.tensor([0, *seq_lens], dtype=torch.int32, device=DEV).cumsum(0, dtype=torch.int32)
    pos = torch.cat([torch.arange(n, device=DEV) for n in seq_lens]).unsqueeze(0)
    hidden = torch.randn(1, total, text_cfg.hidden_size, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn_like(hidden)
    pos_emb = model.model.language_model.rotary_emb(hidden, pos)
    varlen_kw = {
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max(seq_lens),
        "max_length_k": max(seq_lens),
    }

    for layer_idx, label in ((0, "sliding_rope"), (text_cfg.num_hidden_layers - 1, "full_nope")):
        attn_ref = copy.deepcopy(model.model.language_model.layers[layer_idx].self_attn)
        attn_opt = copy.deepcopy(attn_ref)
        pe = pos_emb if text_cfg.layer_rope_theta[layer_idx] else None

        h_ref = hidden.detach().clone().requires_grad_(True)
        out_ref, _ = mg_patches.UPSTREAM_TEXT_ATTENTION_FORWARD(
            attn_ref, h_ref, position_embeddings=pe, attention_mask=None, **varlen_kw
        )
        (out_ref * dout).sum().backward()

        h_opt = hidden.detach().clone().requires_grad_(True)
        out_opt, _ = mg_patches._text_attention_forward(
            attn_opt, h_opt, position_embeddings=pe, attention_mask=None, **varlen_kw
        )
        (out_opt * dout).sum().backward()

        max_out = (out_opt - out_ref).abs().max().item()
        dx_cos = torch.nn.functional.cosine_similarity(
            h_opt.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0
        ).item()
        worst_cos = dx_cos
        for (name, p_opt), (_, p_ref) in zip(attn_opt.named_parameters(), attn_ref.named_parameters(), strict=True):
            cos = torch.nn.functional.cosine_similarity(
                p_opt.grad.float().flatten(), p_ref.grad.float().flatten(), dim=0
            ).item()
            worst_cos = min(worst_cos, cos)
            assert cos > 0.999, f"{label} {name} grad cos={cos:.6f}"
        torch.testing.assert_close(out_opt, out_ref, rtol=2e-2, atol=2e-2)
        log(
            f"  Attention layer {layer_idx} ({label}, {attn_impl}): "
            f"max|dout|={max_out:.5f}, min_grad_cos={worst_cos:.6f} PASS"
        )


def check_packed_varlen_attention_and_model_parity() -> None:
    _restore_upstream()
    attn_impl = preferred_flash_impl()
    if attn_impl == "flash_attention_4":
        attn_impl = "flash_attention_2"
    torch.manual_seed(17)
    base = tiny_family_model(FAMILY).to(DEV, dtype=torch.bfloat16).train()
    base.config._attn_implementation = base.config.text_config._attn_implementation = attn_impl

    vocab = base.config.text_config.vocab_size
    prompt_lens = (5, 3, 7, 2)
    comp_lens = (6, 4, 3, 2)
    max_p, max_c = max(prompt_lens), max(comp_lens)
    gen = torch.Generator().manual_seed(19)
    input_ids = torch.zeros(len(prompt_lens), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        input_ids[i, max_p - p_len : max_p + c_len] = torch.randint(1, vocab, (p_len + c_len,), generator=gen)
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
    input_ids = input_ids.to(DEV)
    attention_mask = attention_mask.to(DEV)
    comp_mask = attention_mask[:, -max_c:].bool()

    def _run_model(model, *, packed: bool, gc: bool):
        model.zero_grad(set_to_none=True)
        if gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
        trainer._use_chunked_grpo_logprobs = packed
        trainer._packs_microbatches = packed
        trainer._pp_runner = None
        trainer.temperature = 1.0
        trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
        trainer.args = SimpleNamespace(policy_gradient_formulation="reinforce")
        trainer.beta = 0.0
        trainer.model = model
        logps = trainer._get_per_token_logps(model, input_ids, attention_mask, max_c, {})
        (logps * comp_mask).sum().backward()
        grads = {
            name: torch.zeros_like(p) if p.grad is None else p.grad.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        return (logps.detach() * comp_mask).float(), grads

    # Reference 1: upstream unpatched padded full-logits path.
    ref_padded_lp, ref_padded_grads = _run_model(copy.deepcopy(base), packed=False, gc=False)
    # Reference 2: upstream unpatched packed varlen path (isolates fused CUDA ops from bf16 padded-vs-packed drift).
    ref_packed_lp, ref_packed_grads = _run_model(copy.deepcopy(base), packed=True, gc=False)

    # Candidate: patched Muse Glimmer ops + packed varlen + chunked head, with GC off and GC on (use_reentrant=False).
    mg_patches.apply_muse_glimmer_patches()
    try:
        for gc in (False, True):
            logps, grads = _run_model(copy.deepcopy(base), packed=True, gc=gc)
            max_lp_padded = (logps - ref_padded_lp).abs().max().item()
            max_lp_packed = (logps - ref_packed_lp).abs().max().item()
            torch.testing.assert_close(logps, ref_padded_lp, rtol=2e-2, atol=3e-2)
            torch.testing.assert_close(logps, ref_packed_lp, rtol=2e-2, atol=2e-2)
            worst_cos_packed = 1.0
            worst_cos_padded = 1.0
            worst_name = ""
            flat_opt, flat_pack, flat_pad = [], [], []
            for name, g in grads.items():
                rg_pack = ref_packed_grads[name]
                rg_pad = ref_padded_grads[name]
                if rg_pad.abs().max() == 0:
                    assert g.abs().max() == 0, f"unexpected grad on {name}"
                    continue
                flat_opt.append(g.flatten())
                flat_pack.append(rg_pack.flatten())
                flat_pad.append(rg_pad.flatten())
                cos_pack = torch.nn.functional.cosine_similarity(g.flatten(), rg_pack.flatten(), dim=0).item()
                cos_pad = torch.nn.functional.cosine_similarity(g.flatten(), rg_pad.flatten(), dim=0).item()
                worst_cos_packed = min(worst_cos_packed, cos_pack)
                if cos_pad < worst_cos_padded:
                    worst_cos_padded = cos_pad
                    worst_name = name
                assert cos_pack > 0.99, f"grad mismatch vs unpatched packed on {name} (gc={gc}): cos={cos_pack:.5f}"
                assert cos_pad > 0.98, f"grad mismatch vs unpatched padded on {name} (gc={gc}): cos={cos_pad:.5f}"
            global_cos_pack = torch.nn.functional.cosine_similarity(
                torch.cat(flat_opt), torch.cat(flat_pack), dim=0
            ).item()
            global_cos_pad = torch.nn.functional.cosine_similarity(
                torch.cat(flat_opt), torch.cat(flat_pad), dim=0
            ).item()
            assert global_cos_pack > 0.999, f"global grad cos vs packed too low: {global_cos_pack:.6f}"
            assert global_cos_pad > 0.998, f"global grad cos vs padded too low: {global_cos_pad:.6f}"
            log(
                f"  End-to-end tiny Muse Glimmer packed+patched ({attn_impl}, gc={gc}): "
                f"max|dlogp|_pack={max_lp_packed:.5f}, max|dlogp|_pad={max_lp_padded:.5f}, "
                f"global_cos_pack={global_cos_pack:.6f}, global_cos_pad={global_cos_pad:.6f}, "
                f"min_cos_pack={worst_cos_packed:.6f}, min_cos_pad={worst_cos_padded:.6f} ({worst_name}) PASS"
            )
    finally:
        _restore_upstream()


def check_head_logprobs_direct_bf16_weight_grad_and_bench() -> None:
    """Verify single-seq-tile direct bf16 grad_weight + VOCAB_TILE=32768 matches multi-tile fp32 accumulation, and
    benchmark at Muse Glimmer 30B completion shape [2800, 6656] x 202048."""
    torch.manual_seed(3)
    n_rows, hidden_dim, vocab = 2800, 6656, 202048
    hidden = torch.randn(n_rows, hidden_dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, hidden_dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, vocab, (n_rows,), device=DEV)
    grad_out = torch.randn(n_rows, device=DEV, dtype=torch.float32)

    # Reference: force multi-tile fp32 grad_weight path (SEQ_TILE=1400, VOCAB_TILE=16384 without wide override).
    old_seq, old_vocab, old_wide = head_lp.SEQ_TILE, head_lp.VOCAB_TILE, head_lp._WIDE_TILE_MIN_BYTES
    try:
        head_lp.SEQ_TILE, head_lp.VOCAB_TILE, head_lp._WIDE_TILE_MIN_BYTES = 1400, 16384, 1 << 60
        lp_ref, _ = head_lp.chunked_head_logprobs(
            hidden, weight, targets, None, 1.0, logit_scale=0.196116, softcap=20.0
        )
        dh_ref, dw_ref = torch.autograd.grad(lp_ref, (hidden, weight), grad_out)
    finally:
        head_lp.SEQ_TILE, head_lp.VOCAB_TILE, head_lp._WIDE_TILE_MIN_BYTES = old_seq, old_vocab, old_wide

    # Candidate: wide tiles (8192 x 32768) + direct bf16 grad_weight.
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    lp_opt, _ = head_lp.chunked_head_logprobs(hidden, weight, targets, None, 1.0, logit_scale=0.196116, softcap=20.0)
    dh_opt, dw_opt = torch.autograd.grad(lp_opt, (hidden, weight), grad_out)
    peak_opt_gib = (torch.cuda.max_memory_allocated() - base_mem) / 2**30

    torch.testing.assert_close(lp_opt, lp_ref, rtol=1e-4, atol=1e-4)
    dh_cos = torch.nn.functional.cosine_similarity(dh_opt.float().flatten(), dh_ref.float().flatten(), dim=0).item()
    dw_cos = torch.nn.functional.cosine_similarity(dw_opt.float().flatten(), dw_ref.float().flatten(), dim=0).item()
    assert dh_cos > 0.9999 and dw_cos > 0.9999, f"head_logprobs grad mismatch: dh_cos={dh_cos}, dw_cos={dw_cos}"

    def _bench(seq_t, vocab_t, wide_min):
        head_lp.SEQ_TILE, head_lp.VOCAB_TILE, head_lp._WIDE_TILE_MIN_BYTES = seq_t, vocab_t, wide_min
        for _ in range(2):
            lp, _ = head_lp.chunked_head_logprobs(
                hidden, weight, targets, None, 1.0, logit_scale=0.196116, softcap=20.0
            )
            torch.autograd.grad(lp, (hidden, weight), grad_out)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            lp, _ = head_lp.chunked_head_logprobs(
                hidden, weight, targets, None, 1.0, logit_scale=0.196116, softcap=20.0
            )
            torch.autograd.grad(lp, (hidden, weight), grad_out)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / 5

    try:
        ms_wide = _bench(old_seq, old_vocab, old_wide)
        ms_old = _bench(1400, 16384, 1 << 60)
    finally:
        head_lp.SEQ_TILE, head_lp.VOCAB_TILE, head_lp._WIDE_TILE_MIN_BYTES = old_seq, old_vocab, old_wide
    log(
        f"  head_logprobs [2800, 6656]x202k: multi_tile_fp32={ms_old:.2f} ms, "
        f"wide_direct_bf16={ms_wide:.2f} ms (peak_delta={peak_opt_gib:.2f} GiB, "
        f"dh_cos={dh_cos:.6f}, dw_cos={dw_cos:.6f}) PASS"
    )


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_patches", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "rmsnorm_parity", check_centered_and_plain_rmsnorm_parity)
    record_check(checks, "triton_swiglu_parity_and_bench", check_triton_swiglu_parity_and_bench)
    record_check(checks, "attention_layer_parity", check_attention_layer_parity)
    record_check(checks, "packed_varlen_e2e_parity", check_packed_varlen_attention_and_model_parity)
    record_check(checks, "head_logprobs_direct_bf16", check_head_logprobs_direct_bf16_weight_grad_and_bench)
    return {"checks": checks}


if __name__ == "__main__":
    run()
