# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d27dd71163eb24636a1845883489b542f2`)
- Category (optimization tracks): `other` (Ministral 3 Offline GRPO step time; no reference row exists in `rows.yaml`)
- Best-use tracks: `modal`
- Team lead: `@cyrne1-7208`
- Branch of the public fork that holds the final code: `opt-mistral`
- Writeup: https://huggingface.co/spaces/moon-lunetta/halo-opt-mistral-ministral3

## What changed and why

Base Halo (`b9da225f`) refused packed varlen Offline GRPO scoring on `Ministral-3` and `Mistral-4` towers because `attention_reads_row_positions(config)` treated `llama_4_scaling_beta > 0` as depending on the batch row index. At `per_device_train_batch_size=8`, that forced `Ministral-3-8B` onto **8 separate per-row forward passes per micro-batch** with full gradient checkpointing and eager per-tensor AdamW launches.

1. **Exact position-scaled packed varlen enablement for Ministral-3 / Mistral-4 (`halo/models/moe/family_specs.py`, `halo/trainers/grpo/offline/offline_rules.py`, `halo/trainers/grpo/packed_forward.py`, unit test `0a0da53b`)**: Verified directly against `transformers.models.ministral3.modeling_ministral3` and `modeling_mistral4` that `get_llama_4_attn_scale(position_ids, ...)` depends solely on 2-D `position_ids`, not row index. Since `build_packed_rows` writes `0..len-1` per packed document into `position_ids`, packed varlen FA3 scoring is mathematically exact.
2. **Modular Offline GRPO acceleration stack**:
   - Packed varlen Offline GRPO scoring with Hopper `flash_attention_3` default and single-sync span reuse (`halo/trainers/grpo/{packed_forward.py,logprob_scoring.py,offline/trainer.py}`).
   - Fused Triton packed DAPO/GRPO policy-gradient loss (`halo/kernels/packed_dapo_loss.py`).
   - Completion-only QuACK SM90 Scaled-Exp / direct-bf16 wide-tile chunked LM head (`halo/kernels/{quack_grpo_head.py,head_logprobs.py}`).
   - Closed-loop token-scaled selective gradient checkpointing (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing_plan.py`) releasing unnecessary recompute within H200 141 GiB memory (`68.5 → 104.0 GiB`).
   - Hopper SM90 1-launch multi-tensor BF16 AdamW (`halo/optimizers/adamw_bf16.py`) and zero-sync world metrics (`halo/trainers/metrics/world_metrics.py`).

## Result

Measured on **1× NVIDIA H200 (141 GiB)** on **Modal** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`base_commit` `b9da225f323f6deb8153d9db6b7fc401abca8b73`, `head` `396f4a51`, `6144x8`, seed 42, 20 steps per launch, throughput over steps 6..20, 3 interleaved B/H repeats):

- **Median throughput**: **`11.630` vs `5.407` samples/s/GPU** (**`2.1509×` / `+115.09%`**)
  - Base repeats: `[5.381, 5.423, 5.407]` samples/s/GPU (peak allocated `68.53 GiB`)
  - Head repeats: `[11.618, 11.630, 11.669]` samples/s/GPU (peak allocated `104.04 GiB`)
- **All Parity Checks Passed on Every Repeat (3/3)**: `finite_loss`, `step1_loss`, `loss_mean`, `grad_norm`, `batch_digests`.
- **Verification**: `ruff check` & `ruff format --check` clean across `halo/` and `tests/`; `Ministral3Attention` / `Mistral4Attention` `position_ids` scaling verified both in CPU unit tests and live inside `hopper-1.3.1`.

## How to reproduce

```bash
modal run competition/artifacts/ministral3-8b-offline-grpo-1gpu/modal_bench.py --mode full --repeats 3
```

Requires **1× NVIDIA H200 (141 GiB)** GPU (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`); ~11 minutes wall time for 3 interleaved base-vs-head repeats.

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73
- Ministral-3-8B-Instruct-2512-BF16: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16
- FlashAttention 3: https://github.com/Dao-AILab/flash-attention
- QuACK: https://github.com/Dao-AILab/quack
- Liger-Kernel: https://github.com/linkedin/Liger-Kernel

## Limits

Measured on 1× NVIDIA H200 (Hopper SM90) at `6144x8` for 20 steps per launch (steps 6..20 timed, 3 interleaved B/H repeats) because `scripts/benchmarks/reference/rows.yaml` has no reference row for Ministral-3-8B Offline GRPO. Blackwell (B200/B300) was not measured.

## Acknowledgment

- Rules read and accepted by: @cyrne1-7208, 2026-12-14
