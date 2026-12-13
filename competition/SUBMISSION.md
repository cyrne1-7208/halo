# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `gemma4-26b-a4b-smpo-ep8`
- Best-use tracks: none
- Team lead: `@cyrne1-7208`
- Branch of the public fork that holds the final code: `work`
- Writeup: https://huggingface.co/spaces/moon-lunetta/halo-opt-gemma-smpo

## What changed and why

Baseline `gemma4-26b-a4b-smpo-ep8` runs padded `[2B, L]` pairs through SDPA/FlexAttention, duplicates every shared prompt through all 30 MoE/attention layers, materializes full `[N, 262144]` vocab logits, uses full reentrant gradient checkpointing on every layer, and hits unoptimized Hopper paths in Gemma 4's router, RoPE, and `AdamWBF16`. We introduce five modular, upstream-ready optimizations enabled by default behind `halo/env.py` flags:

1. **Shared-prefix varlen SMPO packing (`halo/models/prefix_fork.py`, `halo/trainers/preference/smpo.py`, `halo/models/attention/sdpa_flex_sliding.py`)**: packs each pair as `[prompt_i, chosen_i, rejected_i]` so the shared prompt runs once through all 30 layers, dispatching sliding layers (`head_dim=256`) to Hopper FA3 varlen via zero-atomic `split`+`cat` views and wide global layers (`head_dim=512`) to per-pair matmul attention with cached causal masks.
2. **Completion-only chunked LM head (`halo/kernels/head_logprobs.py`, `halo/trainers/head_projection.py`)**: projects only completion tokens with online detached logit means, 8192-row tiling on `>= 75 GiB` GPUs, and contiguous `[all_chosen | all_rejected]` ordering to avoid boolean-mask host syncs in percentile clipping.
3. **Closed-loop self-calibrating selective GC (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing_plan.py`)**: measures real activation memory at steps 2–3 and disables full GC on normal steps while automatically tightening on token-spike steps.
4. **Gemma 4 family patches (`halo/models/families/gemma4.py`)**: deterministic gather/scatter backward for `per_expert_scale` plus dynamic `torch.compile` fused RoPE and router softmax/topk normalization.
5. **SM90 multi-tensor `AdamWBF16` (`halo/optimizers/adamw_bf16.py`)**: enables Hopper 256-tensor Triton optimizer launches.

## Result

Measured on **8× NVIDIA H200 (141 GiB)** in Halo Hopper 1.3.1 (`base_commit` `b9da225f323f6deb8153d9db6b7fc401abca8b73`, 100 steps, seed 42, 1 warm-up + 3 interleaved repeats per side, dataset `allenai/llama-3.1-tulu-3-8b-preference-mixture` split `train`):

- **Headline**: **`6,203.4` vs `1,528.5` tokens/s/GPU** (**`4.058×` / `+305.84%`**), peak allocated memory **`75.9 GiB` vs `87.6 GiB`** (peak reserved **`82.3–82.5 GiB` vs `135.8 GiB`**).
- **Point (`seq 4k, batch 4`)**: baseline `1,528.5` tokens/s/GPU, head `6,203.4` tokens/s/GPU (`4.058×`), all checks passed on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `signals`), optimizer update record `627/627` matching base.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-smpo-ep8 --point 4096x4
```

Requires **8× NVIDIA H200** GPUs on one node (Halo Hopper 1.3.1 image); ~7 minutes per cold launch including model download and canonical data build. Full 3-repeat official comparison: `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-smpo-ep8 --base b9da225f323f6deb8153d9db6b7fc401abca8b73 --repeats 3`.

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73
- Gemma 4 26B-A4B-it: https://huggingface.co/google/gemma-4-26B-A4B-it
- FlashAttention 3: https://github.com/Dao-AILab/flash-attention

## Limits

Measured on 8× NVIDIA H200 (Hopper SM90) only. Shared-prefix SMPO targets non-CP, non-VLM text preference pairs (falling back to two-copy packed or padded paths otherwise); wide global attention falls back to SDPA when per-pair score matrices exceed `MATMUL_GLOBAL_BUDGET_BYTES`; `HALO_GEMMA4_OVERLAP_MLP_MOE` defaults off because 8× H200 ablation showed equal speed with `+5.9 GiB` extra VRAM.

## Acknowledgment

- Rules read and accepted by: @cyrne1-7208, 2026-12-13
