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

Baseline `qwen3-4b-offline-grpo-1gpu` trains Qwen3-4B on 1× H200 using padded `[B, L]` micro-batches, full `[B, T, 151936]` vocab logits materialization, full 36-layer gradient checkpointing, eager Python per-step launch overhead (~233 ms/step at batch 1), per-parameter `AdamW` kernel launches, and separate memory allocations for every layer gradient. We replace the entire single-GPU Offline GRPO step with seven composable, upstream-ready, `HALO_*`-gated layers:

1. **Packed varlen Offline GRPO + Hopper FA3 + Fused Triton Packed DAPO Loss (`halo/trainers/grpo/{packed_forward.py,logprob_scoring.py,offline/trainer.py}`, `halo/kernels/packed_dapo_loss.py`)**: flattens variable-length rollout batches into one packed varlen sequence with single-sync span extraction, cached backbone/mask templates, Hopper FA3 default, and fused Triton packed GRPO/DAPO policy-gradient loss.
2. **Two-Graph Split Bucketed CUDA Graphs (`halo/models/families/qwen3_cudagraph.py`, wired in `offline/trainer.py`)**: decouples full-sequence backbone forward+backward (Graph 1) from completion-only LM-head + GRPO loss forward+backward (Graph 2), with descending bucket capture, shared static `[max_comp, V]` logits/grad buffers across buckets (`-2.8 GiB` VRAM), 0-D device normalizer (zero D2H sync), and pre-allocated pad position buffers.
3. **Contiguous `GradArena` + Direct-Write Backward + Tied-Embedding Atomic Accumulator (`halo/kernels/direct_grad_linear.py`, `halo/kernels/tied_embed_backward.py`, `halo/trainers/parallelism/grad_clipping.py`)**: binds all 398 parameter gradients into a single contiguous BF16 arena with direct `beta=0/1` GEMM writes, optional async `dW`/`dX` stream overlap, single-pass arena L2 norm computation, and `model.zero_grad` preservation so checkpointing and HF Trainer never detach arena views.
4. **QuACK SM90/SM100 Cutlass/CuTeDSL Kernel Stack (`halo/kernels/{quack_rmsnorm.py,quack_mlp.py,quack_grpo_head.py}`, `halo/models/families/qwen3.py`)**: fuses residual+RMSNorm across all 36 decoder layers, fuses `gate_up + SiLU-mul + down` MLP directly into `GradArena` (bypassing Liger's un-fused GLU wrapper when active), and replaces chunked LM-head backward with QuACK Scaled-Exp GRPO head (with `m == n` epilogue alignment guard for `C == 2560` and automatic fallback to direct-bf16 wide-tile chunked head in `halo/kernels/head_logprobs.py`).
5. **Single-Launch Persistent BF16 AdamW with Fused Global Clipping (`halo/optimizers/adamw_bf16.py`, `halo/trainers/loop/step_guard.py`)**: fuses global gradient-norm clipping and all-parameter BF16 + FP32-residual AdamW updates into one GPU kernel launch with zero per-step CPU syncs.
6. **Closed-Loop Token-Scaled Selective Gradient Checkpointing & Fast-Path Metrics (`halo/callbacks/{gradient_checkpointing_plan.py,efficiency.py}`, `halo/trainers/metrics/world_metrics.py`)**: calibrates activation memory at step 2–3, drops unnecessary recompute on steps that fit cleanly in H200 VRAM, and eliminates per-step D2H syncs in RoPE/world-metrics.

## Result

Measured on **1× NVIDIA H200 (141 GiB)** on **Modal** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`base_commit` `b9da225f323f6deb8153d9db6b7fc401abca8b73`, `head` `62d858f245887f9f03a55d75cc9013c1d0ea266d`, 100 steps, seed 42, 1 discarded warm-up + 3 interleaved measured repeats per side per point, dataset `openbmb/UltraFeedback` `train`):

- **Headline (geometric mean over 2 of 2 points)**: **`26.8` vs `6.86` samples/s/GPU** (**`3.9059×` / `+290.59%`**, 2 points outside noise).
- **`seq 6k, batch 1`**: **`18.4` vs `4.08` samples/s/GPU** (**`4.497×`**), peak allocated `36.0` vs `31.5 GiB`, step-1 grad norm `3.3 / 3.3`, optimizer update `398/398` matching base.
- **`seq 6k, batch 8`**: **`39.1` vs `11.5` samples/s/GPU** (**`3.392×`**), peak allocated `49.4` vs `31.6 GiB`, step-1 grad norm `1.4 / 1.4`, optimizer update `398/398` matching base.
- **All Reference Checks Passed on Every Repeat**: `finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`.
- **Verification**: `ruff check` & `ruff format --check` clean (36 files); CPU conventions + unit tests `178 passed, 1,102 subtests passed, 0 failed`; `safetensors` checkpoint save/reload round-trip `25/25` bit-identical; SM90 QuACK (`C=333` & `C=2560`) + Two-Graph CUDA Graph smokes PASS; GPU parity suite `tests/gpu/models/test_qwen3_patches.py` `6/6 PASS`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

Requires **1× NVIDIA H200** GPU (Halo Hopper 1.3.1 image); ~2 minutes per launch. Full 3-repeat official comparison:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base b9da225f323f6deb8153d9db6b7fc401abca8b73 --repeats 3
```

Reproducible on Modal via `modal run competition/artifacts/qwen3-4b-offline-grpo-1gpu/modal_bench.py --mode full --repeats 3`.

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73
- Qwen3-4B-Instruct-2507: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- FlashAttention 3: https://github.com/Dao-AILab/flash-attention
- QuACK (CuTeDSL Hopper/Blackwell Kernels): https://github.com/Dao-AILab/quack
- Liger-Kernel: https://github.com/linkedin/Liger-Kernel

## Limits

Benchmarked on 1× NVIDIA H200 (Hopper SM90) only; Blackwell (B200/B300) was not directly measured though SM100 code paths are included with automatic fallback. Two-Graph CUDA Graphs apply to single-GPU non-checkpointed packed Offline GRPO micro-batches within bucket limits and fall back cleanly to eager packed execution on overflow, CPU, distributed training, or cached decoding. QuACK kernels gracefully fall back to Liger/Triton/PyTorch when unavailable or for unsupported shapes/dtypes.

## Acknowledgment

- Rules read and accepted by: @cyrne1-7208, 2026-12-14
