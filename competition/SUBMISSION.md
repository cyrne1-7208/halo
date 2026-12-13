# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): `async-rl` (per README: on `opt-meta`, offline GRPO maps to `async-rl`)
- Reference row (optimization tracks): `muse-glimmer-30b-offline-grpo-fsdp2`
- Best-use tracks: none
- Team lead: `@cyrne1-7208`
- Branch of the public fork that holds the final code: `opt-meta`
- Writeup: https://huggingface.co/spaces/moon-lunetta/halo-opt-meta-muse-glimmer

## What changed and why

Baseline `muse-glimmer-30b-offline-grpo-fsdp2` trains Muse Glimmer 30B under FSDP2 (`SHARD_GRAD_OP`) using padded `[B, L]` micro-batches on `sdpa_flex_sliding`, materializes full `[B, T, 202048]` vocab logits (`~10+ GiB`), runs 52 layers of full gradient checkpointing with 208 eager RMSNorms, eager SwiGLU, and 4D-transposed attention, all-gathers unused vision modules every step, and spends `~92 ms/step` walking the module tree through `accelerate.utils.is_peft_model`. We introduce six modular, upstream-ready optimizations enabled by default behind documented `HALO_*` flags:

1. **Packed varlen Offline GRPO + Hopper FA3 default + unwrapping caches (`halo/trainers/grpo/{packed_forward.py,logprob_scoring.py,offline/offline_rules.py,offline/trainer.py}`, `halo/entrypoints/model_setup.py`, `halo/models/introspection/unwrapping.py`, `scripts/training/grpo/offline.py`)**: flattens variable-length rollout groups into one packed varlen row (`HALO_OFFLINE_GRPO_PACKED`), defaults Hopper text Offline GRPO to `flash_attention_3`, replaces recursive `is_peft_model` with `isinstance(base, PeftModel)`, and caches per-model backbone, packed mask templates, and output embeddings weakly (`~92 ms/step` CPU idle bubble removed).
2. **Direct-bf16 wide-tile chunked LM head (`halo/kernels/head_logprobs.py`)**: scores completion tokens only, widens `SEQ_TILE=8192` and `VOCAB_TILE=32768` on `>= 75 GiB` GPUs, and writes disjoint bf16 `grad_weight` slices directly via `torch.mm(..., out=grad_weight[start:end])` when `n_rows <= seq_tile` (`-3.43 GiB` peak VRAM, `-9.7 ms` at `[2800, 6656]x202k`, gradient cosine `1.000000`).
3. **Muse Glimmer fused CUDA ops (`halo/models/families/muse_glimmer.py`, wired in `halo/model_loading/model_preparation.py`, `HALO_MUSE_GLIMMER_FUSED_OPS`)**: fuses centered (`1+w`) and scaled RMSNorms via `LigerRMSNormFunction`, SwiGLU via Triton `GluCombine.silu()` (`0.413 ms` vs eager `0.679 ms`), zero-transpose 3D compiled QK-norm + RoPE + direct `flash_attn_varlen_func` + compiled sigmoid gate (single-layer `min_grad_cos = 0.999936` sliding RoPE / `0.999934` full NoPE), and sync-free `torch.where` text masking.
4. **FSDP2 unused media isolation & explicit forward prefetch (`halo/distributed/fsdp.py`, `halo/trainers/parallelism/mode_setup.py`, `HALO_FSDP_ISOLATE_VISION`, `HALO_FSDP_FORWARD_PREFETCH`)**: isolates `vision_tower`, `vision_adapter`, and `vision_projection` into dedicated FSDP2 groups on text-only offline GRPO runs so frozen vision weights are never all-gathered, and configures explicit inter-block forward prefetch.
5. **FSDP2 ZeRO-2-aware closed-loop selective GC (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing_plan.py`, `HALO_OFFLINE_GRPO_SELECTIVE_GC`)**: accounts for active ZeRO-2 (`post_forward_mesh_info is None`) unsharded parameter buffers (`51.88 GiB` on Muse Glimmer 30B) as constant memory, handles `expandable_segments:True` slack additively, and introduces negative-`k` intermediate policies (`-3`, `-4`, `-6`) so 25–33% of the 52 layers dynamically drop recompute while tightening automatically on token-spike steps (peaking safely at `101.99 GiB` allocated / `114.46 GiB` reserved across all 100 steps).
6. **SM90 multi-tensor `AdamWBF16` (`halo/optimizers/adamw_bf16.py`)**: batches up to 256 parameter tensors per Triton launch (`13.3 ms/step` in 3 launches).

## Result

Measured on **8× NVIDIA H200 (141 GiB)** in Halo Hopper 1.3.1 (`base_commit` `b9da225f323f6deb8153d9db6b7fc401abca8b73`, `head` `b76ab38208bbe57bce8857ca9100476d16211515`, `seq 4k, batch 8`, 100 steps, seed 42, dataset `openbmb/UltraFeedback` `train`), launched via `competition/relaxed_repeats.py run muse-glimmer-30b-offline-grpo-fsdp2 --repeats 2` (5 of 6 launches completed in the same job before the prepaid Hugging Face Jobs coupon reached `$0.00` during `base-2`; all 5 raw `recording.json` files are committed under `competition/artifacts/muse-glimmer-30b-offline-grpo-fsdp2/`):

- **Headline**: **`4.4524` vs `1.5426` samples/s/GPU** (**`2.886×` / `+188.63%`**; `head-1 = 4.4517`, `head-2 = 4.4531`, `warm-up-head = 4.4650` vs `base-1 = 1.5426`, `warm-up-base = 1.5494`; `2,245` vs `778` tokens/s/GPU).
- **Parity & Memory**: Exact `batch_digests` match across all 8 ranks × 100 steps on all 5 launches, `step1_loss` `-0.127391` vs `-0.127336` (**`0.0437%`** diff), `mean_loss(2..100)` `-0.147868 / -0.150683` vs `-0.146515 / -0.148388`, `step1_grad_norm` `1.3359` vs `1.3281`, optimizer update `627/627` parameters matching identically on every rank and step, peak allocated/reserved `101.99 / 114.46 GiB` (head) vs `94.83 / 112.40 GiB` (base).
- **Tests**: `ruff check` & `ruff format --check` clean across all 24 touched files; CPU conventions + unit tests including 2-rank Gloo FSDP2 ZeRO-2 verification (`338 passed, 4,124 subtests passed, 0 failed`); GPU parity tests (`tests/gpu/models/test_muse_glimmer_patches.py`: `5/5 PASS`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

Requires **8× NVIDIA H200** GPUs on one node (Halo Hopper 1.3.1 image); ~5.6 minutes per head launch (~10.8 minutes per base launch). Official 2-repeat comparison: `python competition/relaxed_repeats.py run muse-glimmer-30b-offline-grpo-fsdp2 --base b9da225f323f6deb8153d9db6b7fc401abca8b73 --repeats 2`.

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73
- Meta Muse Glimmer 30B: https://huggingface.co/meta-models/Muse-Glimmer-30B
- FlashAttention 3: https://github.com/Dao-AILab/flash-attention
- Liger-Kernel: https://github.com/linkedin/Liger-Kernel

## Limits

Measured on 8× NVIDIA H200 (Hopper SM90) only; Blackwell (B200/B300) was not measured. In the 8× H200 `relaxed_repeats.py` job, `base-2` was canceled at ~65% when the prepaid Hugging Face coupon reached `$0.00`, leaving 5 completed launches (`warm-up-head`, `warm-up-base`, `base-1`, `head-1`, `head-2`) in the same job. Muse Glimmer fused CUDA ops apply to non-cached packed varlen FA2/FA3 text forwards and fall back cleanly to upstream on CPU, padded batches, cached decoding, or FA4. Unused FSDP2 vision isolation applies only to text-only offline GRPO runs and remains off for multimodal VLM training.

## Acknowledgment

- Rules read and accepted by: @cyrne1-7208, 2026-12-13
