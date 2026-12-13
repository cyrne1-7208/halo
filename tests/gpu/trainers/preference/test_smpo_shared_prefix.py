#!/usr/bin/env python
"""GPU parity for SMPO packed varlen + shared-prefix + completion-only chunked head scoring on Gemma 4
(sliding head_dim=256 FA3 varlen + global head_dim=512 per-doc matmul + final_logit_softcapping=30.0), with and
without gradient checkpointing."""

import copy

import torch
from transformers import Gemma4TextConfig, Gemma4TextForCausalLM

from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, register_flex_sliding_attention
from halo.trainers.preference.smpo import SMPOTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.smpo_trainer import smpo_trainer

DEV = "cuda"


def _tiny_gemma4_text() -> Gemma4TextForCausalLM:
    register_flex_sliding_attention()
    torch.manual_seed(0)
    config = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        final_logit_softcapping=30.0,
        attention_k_eq_v=True,
        pad_token_id=0,
    )
    config._attn_implementation = SDPA_FLEX_SLIDING
    return Gemma4TextForCausalLM(config).to(DEV, torch.bfloat16).train()


def _make_batch() -> dict[str, torch.Tensor]:
    # Left-padded prompts, right-padded chosen & rejected with varied lengths (including a length-1 completion).
    g = torch.Generator().manual_seed(42)
    prompts = [
        torch.randint(2, 250, (12,), generator=g),
        torch.randint(2, 250, (7,), generator=g),
        torch.randint(2, 250, (19,), generator=g),
    ]
    chosens = [
        torch.randint(2, 250, (9,), generator=g),
        torch.randint(2, 250, (1,), generator=g),
        torch.randint(2, 250, (15,), generator=g),
    ]
    rejecteds = [
        torch.randint(2, 250, (11,), generator=g),
        torch.randint(2, 250, (6,), generator=g),
        torch.randint(2, 250, (13,), generator=g),
    ]

    def pad_left(seqs):
        w = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), w, dtype=torch.long)
        mask = torch.zeros(len(seqs), w, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, w - len(s) :] = s
            mask[i, w - len(s) :] = 1
        return ids, mask

    def pad_right(seqs):
        w = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), w, dtype=torch.long)
        mask = torch.zeros(len(seqs), w, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
            mask[i, : len(s)] = 1
        return ids, mask

    p_ids, p_mask = pad_left(prompts)
    c_ids, c_mask = pad_right(chosens)
    r_ids, r_mask = pad_right(rejecteds)
    return {
        "prompt_input_ids": p_ids,
        "prompt_attention_mask": p_mask,
        "chosen_input_ids": c_ids,
        "chosen_attention_mask": c_mask,
        "rejected_input_ids": r_ids,
        "rejected_attention_mask": r_mask,
    }


def _run_mode(
    base_model: Gemma4TextForCausalLM,
    batch: dict[str, torch.Tensor],
    *,
    packed: bool,
    shared_prefix: bool,
    checkpointing: bool,
):
    model = copy.deepcopy(base_model)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    trainer: SMPOTrainer = smpo_trainer(pad_token_id=0, padding_free=False)
    trainer._use_packed_chunked_smpo = packed
    trainer._use_shared_prefix_smpo = shared_prefix
    trainer._wide_global_head_count = 4 if shared_prefix else 0
    trainer._segment_markers = type(trainer._segment_markers)(seq_idx=False, cu_seq_lens=True)
    trainer.accelerator = type("_Acc", (), {"unwrap_model": staticmethod(lambda m: m), "device": torch.device(DEV)})()

    model.zero_grad(set_to_none=True)
    out = trainer.concatenated_forward(model, batch)
    loss = (
        out["chosen_sft_loss"] + out["rejected_sft_loss"] + (out["chosen_logps"] - out["rejected_logps"]).pow(2).mean()
    )
    loss.backward()
    torch.cuda.synchronize()
    grads = {name: p.grad.detach().float() for name, p in model.named_parameters() if p.grad is not None}
    return {k: v.detach().float() for k, v in out.items()}, float(loss.detach()), grads


def check_parity(checkpointing: bool) -> None:
    base = _tiny_gemma4_text()
    batch = _make_batch()
    ref_out, ref_loss, ref_grads = _run_mode(
        base, batch, packed=False, shared_prefix=False, checkpointing=checkpointing
    )
    for label, shared in (("two_copy_packed", False), ("shared_prefix", True)):
        got_out, got_loss, got_grads = _run_mode(
            base, batch, packed=True, shared_prefix=shared, checkpointing=checkpointing
        )
        for key in (
            "chosen_logps",
            "rejected_logps",
            "mean_chosen_logits",
            "mean_rejected_logits",
            "chosen_sft_loss",
            "rejected_sft_loss",
        ):
            diff = (got_out[key] - ref_out[key]).abs().max().item()
            assert diff < 3e-2, (
                f"{label} gc={checkpointing} {key} max diff {diff:.4f} (got={got_out[key]}, ref={ref_out[key]})"
            )
        loss_diff = abs(got_loss - ref_loss)
        assert loss_diff < 5e-2, f"{label} gc={checkpointing} loss diff {loss_diff:.4f}"
        assert set(got_grads) == set(ref_grads)
        max_cos_err = 0.0
        for name in ref_grads:
            g1, g2 = got_grads[name].flatten(), ref_grads[name].flatten()
            if g2.norm() > 1e-4:
                cos = torch.nn.functional.cosine_similarity(g1, g2, dim=0).item()
                max_cos_err = max(max_cos_err, 1.0 - cos)
        assert max_cos_err < 1e-2, f"{label} gc={checkpointing} gradient cosine err {max_cos_err:.4f}"
        log(f"  {label} gc={checkpointing}: loss_diff={loss_diff:.5f}, max_grad_cos_err={max_cos_err:.6f}")


def main() -> None:
    log(f"SMPO packed + shared-prefix Gemma 4 parity on {torch.cuda.get_device_name(0)}")
    checks: dict[str, bool] = {}
    for checkpointing in (False, True):
        record_check(checks, f"parity[gc={checkpointing}]", lambda gc=checkpointing: check_parity(gc))
    gpu_test_main(checks)


if __name__ == "__main__":
    main()
