# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`)
- Category (optimization tracks): `other` (per README: non-Meta/Mistral/Nemotron `grpo-offline` `step-time` rows map to `other`)
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: `modal`
- Team lead: `@cyrne1-7208`
- Branch of the public fork that holds the final code: `opt-hf`
- Writeup: https://huggingface.co/spaces/moon-lunetta/halo-opt-hf-qwen3

## What changed and why

Baseline `qwen3-4b-offline-grpo-1gpu` trains Qwen3-4B on 1× H200 using padded `[B, L]` micro-batches, materializes full `[B, T, 151936]` vocab logits every step, keeps full gradient checkpointing enabled across all 36 layers even when the 4B model easily fits in H200 VRAM, executes redundant GPU-to-CPU syncs and module-tree unwrapping walks each step, and runs 4D-transposed `Qwen3Attention` QK-norm + RoPE forwards. We introduce four modular, upstream-ready optimizations enabled by default behind documented `HALO_*` flags:

1. **Packed varlen Offline GRPO + Hopper FA3 default + single-sync span reuse (`halo/trainers/grpo/{packed_forward.py,logprob_scoring.py,offline/offline_rules.py,offline/trainer.py}`, `halo/entrypoints/model_setup.py`, `halo/models/introspection/unwrapping.py`, `scripts/training/grpo/offline.py`)**: flattens variable-length rollout batches into one packed varlen row (`HALO_OFFLINE_GRPO_PACKED`), defaults Hopper text Offline GRPO to `flash_attention_3`, computes dense row spans once per micro-batch in `training_step` for both selective checkpointing and packed scoring, replaces recursive `is_peft_model` with `isinstance(base, PeftModel)`, and weakly caches per-model backbone, packed mask templates, and output embeddings.
2. **Direct-bf16 wide-tile chunked LM head (`halo/kernels/head_logprobs.py`)**: scores completion tokens only, widens `SEQ_TILE=8192` and `VOCAB_TILE=32768` on `>= 75 GiB` GPUs, and writes disjoint bf16 `grad_weight` slices directly via `torch.mm(..., out=grad_weight[start:end])` when `n_rows <= seq_tile`, eliminating per-step fp32 vocab weight-grad buffer allocation, zeroing, and casting.
3. **Closed-loop token-scaled selective GC (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing_plan.py`, `HALO_OFFLINE_GRPO_SELECTIVE_GC`)**: measures real activation memory at step 2, calibrates at step 3, and disables full recompute cleanly on steps that fit within budget while automatically tightening on token-spike steps.
4. **Fused Qwen3 CUDA forwards (`halo/models/families/qwen3.py`, wired in `halo/model_loading/model_preparation.py` and warmed in `halo/model_loading/parallel/whole_model.py`, `HALO_QWEN3_FUSED_OPS`)**: fuses `Qwen3RMSNorm` via `LigerRMSNormFunction` (`llama` casting), `Qwen3MLP` via Triton `GluCombine.silu()`, and `Qwen3Attention` packed varlen forwards via zero-transpose 3D compiled QK-norm + RoPE + direct `flash_attn_varlen_func`, with `warm_qwen3_kernels` compiling every autograd form up front for zero mid-run recompiles.

## Result

Measured on **1× NVIDIA H200 (141 GiB)** on **Modal** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`base_commit` `b9da225f323f6deb8153d9db6b7fc401abca8b73`, `head` `40a44ac83fca59435f145cdecafc62c314c5716a`, 100 steps, seed 42, 1 discarded warm-up + 3 interleaved measured repeats per side per point, dataset `openbmb/UltraFeedback` `train`):

- **Headline (geometric mean over 2 of 2 points)**: **`14.8` vs `7.22` samples/s/GPU** (**`2.0548×` / `+105.48%`**, 2 points outside noise).
- **`seq 6k, batch 1`**: **`6.20` vs `4.60` samples/s/GPU** (**`1.349×`**), peak allocated `31.5` vs `31.5 GiB`, step-1 grad norm `3.3 / 3.3`, optimizer update `398/398` matching base.
- **`seq 6k, batch 8`**: **`35.5` vs `11.3` samples/s/GPU** (**`3.131×`**), peak allocated `45.7` vs `31.6 GiB`, step-1 grad norm `1.4 / 1.4`, optimizer update `398/398` matching base.
- **All Reference Checks Passed on Every Repeat**: `finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`.
- **Tests**: `ruff check` & `ruff format --check` clean (21 files); CPU conventions + unit tests `265 passed, 4,120 subtests passed, 0 failed`; GPU parity + zero-recompile suite (`tests/gpu/models/test_qwen3_patches.py`) `6/6 PASS`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Requires **1× NVIDIA H200** GPU (Halo Hopper 1.3.1 image); ~2 minutes per launch. Full 3-repeat official comparison: `python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base b9da225f323f6deb8153d9db6b7fc401abca8b73 --repeats 3` (reproducible on Modal via `modal run competition/artifacts/qwen3-4b-offline-grpo-1gpu/modal_bench.py`).

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73
- Qwen3-4B-Instruct-2507: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- FlashAttention 3: https://github.com/Dao-AILab/flash-attention
- Liger-Kernel: https://github.com/linkedin/Liger-Kernel

## Limits

Measured on 1× NVIDIA H200 (Hopper SM90) only; Blackwell (B200/B300) was not measured. Qwen3Attention's fused 3D QK-norm + RoPE + direct varlen path targets FA2/FA3 non-cached packed forwards and falls back cleanly to upstream on CPU, padded batches, cached decoding, or FA4. At batch 1 (`6144x1`), fixed per-step optimizer and Python loop overhead caps speedup at `1.349×`, whereas batch 8 (`6144x8`) achieves `3.131×`.

## Acknowledgment

- Rules read and accepted by: @cyrne1-7208, 2026-12-13
