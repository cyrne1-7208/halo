"""Fused CUDA forwards for Qwen3's dense decoder: RMSNorm on Liger's kernel, the SwiGLU MLP on
:class:`~halo.kernels.fused_glu.GluCombine`, and packed varlen attention that runs both QK-norms and RoPE as one
compiled op on ``[tokens, heads, head_dim]`` and calls the flash varlen kernel with no transpose. Each forward runs
upstream's off CUDA and on any call its fast path does not cover; ``HALO_QWEN3_FUSED_OPS=0`` installs none."""

import functools
import logging
import types

import torch
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from transformers.models.qwen3 import modeling_qwen3

from halo.env import env_flag, env_int
from halo.kernels.direct_grad_linear import GradArena, direct_linear
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.quack_mlp import quack_gated_mlp, quack_mlp_available, warm_quack_mlp
from halo.kernels.quack_rmsnorm import quack_residual_rmsnorm, quack_rmsnorm_available, warm_quack_rmsnorm
from halo.kernels.tied_embed_backward import tied_embedding
from halo.models.attention.selection import (
    effective_attn_implementation,
    fa4_varlen_refusal,
    flash_attention_deterministic,
    flash_kernel,
    is_flash_attn_implementation,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The packed-row arguments transformers' flash path reads, all four needed for the varlen call.
_VARLEN_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
# A prime, so under Dynamo's duck sizing the warm-up's token count shares no symbol with a head count or width.
_WARM_TOKENS = 17
# Cap the precomputed RoPE cos/sin table (~4 MiB in bf16 for head_dim=128) while covering packed training lengths.
_ROPE_LUT_MAX_LEN = 8192
# Held here, as Liger's applier rebinds the module's names to its own classes, which these patches must not reach.
_RMS_NORM = modeling_qwen3.Qwen3RMSNorm
_MLP = modeling_qwen3.Qwen3MLP
_ATTENTION = modeling_qwen3.Qwen3Attention
_ROTARY = modeling_qwen3.Qwen3RotaryEmbedding
_MODEL = modeling_qwen3.Qwen3Model
UPSTREAM_RMS_NORM_FORWARD = _RMS_NORM.forward
UPSTREAM_MLP_FORWARD = _MLP.forward
UPSTREAM_ATTENTION_FORWARD = _ATTENTION.forward
UPSTREAM_ROTARY_FORWARD = _ROTARY.forward
UPSTREAM_MODEL_FORWARD = _MODEL.forward


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen3RMSNorm``'s rounding: normalized in fp32, cast to the input dtype, then scaled."""
    xf = x.float()
    return weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's per-head norms then rotate-half RoPE, on ``[tokens, heads, head_dim]`` with ``cos``/``sin``
    ``[tokens, head_dim]``."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q = _rms_norm(q, q_weight, q_eps)
    k = _rms_norm(k, k_weight, k_eps)
    return q * cos + modeling_qwen3.rotate_half(q) * sin, k * cos + modeling_qwen3.rotate_half(k) * sin


_COMPILED_QK_NORM_ROPE = torch.compile(
    _qk_norm_rope, dynamic=True, fullgraph=True, options={"deterministic": True, "compile_threads": 1}
)


def _takes_fused_attention(attn_impl: str | None, config=None) -> bool:
    """FA2, FA3, and FA4 where FA4's varlen kernels accept the checkpoint config (e.g. no softcap refusal)."""
    if not is_flash_attn_implementation(attn_impl):
        return False
    if attn_impl == "flash_attention_4":
        return config is not None and fa4_varlen_refusal(config) is None
    return True


@functools.cache
def _varlen_kernel(attn_impl: str):
    return flash_kernel(attn_impl)


def _rope_lut_max_len(module) -> int:
    return min(int(module.config.max_position_embeddings), _ROPE_LUT_MAX_LEN)


def _get_rope_lut(module, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Lazily build ``(cos_table, sin_table)`` ``[max_len, head_dim]`` in ``dtype``, 0-ULP bit-exact to
    :meth:`Qwen3RotaryEmbedding.forward`."""
    inv_freq = module.inv_freq
    max_len = _rope_lut_max_len(module)
    key = (device, dtype, max_len, inv_freq.data_ptr(), inv_freq._version, float(module.attention_scaling))
    cached = getattr(module, "_halo_rope_lut", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    with torch.no_grad():
        pos = torch.arange(max_len, device=device, dtype=torch.float32)
        freqs = pos[:, None] * inv_freq.to(device=device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_table = (emb.cos() * module.attention_scaling).to(dtype=dtype)
        sin_table = (emb.sin() * module.attention_scaling).to(dtype=dtype)
    module._halo_rope_lut = (key, cos_table, sin_table)
    return cos_table, sin_table


def _rotary_forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup ``(cos, sin)`` from a cached device LUT for bounded integer positions; clean fallback otherwise."""
    if (
        not env_flag("HALO_QWEN3_ROPE_LUT", True)
        or getattr(self, "rope_type", None) != "default"
        or position_ids.dtype not in (torch.int32, torch.int64)
    ):
        return UPSTREAM_ROTARY_FORWARD(self, x, position_ids)
    max_len = _rope_lut_max_len(self)
    if max_len <= 0:
        return UPSTREAM_ROTARY_FORWARD(self, x, position_ids)
    max_pos_hint = getattr(position_ids, "_halo_rope_max_pos", None)
    if max_pos_hint is not None:
        in_range = 0 <= max_pos_hint < max_len
    elif x.is_cuda:
        # Never call .item() on CUDA; use the LUT when capturing a graph (caller bounds lengths) or fall back cleanly.
        in_range = torch.cuda.is_current_stream_capturing() and position_ids.shape[-1] <= max_len
    else:
        in_range = position_ids.numel() == 0 or (int(position_ids.min()) >= 0 and int(position_ids.max()) < max_len)
    if not in_range:
        return UPSTREAM_ROTARY_FORWARD(self, x, position_ids)
    cos_table, sin_table = _get_rope_lut(self, x.device, x.dtype)
    return cos_table[position_ids], sin_table[position_ids]


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Upstream promotes a weight of another dtype into the output, which the kernel does not."""
    if hidden_states.is_cuda and hidden_states.dtype == self.weight.dtype:
        return LigerRMSNormFunction.apply(
            hidden_states.contiguous(), self.weight, self.variance_epsilon, 0.0, "llama", False
        )
    return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _resolve_mlp_glu(module) -> GluCombine | None:
    """Probed once per module, as the activation probe runs on the host."""
    combine = getattr(module, "_halo_fused_glu", False)
    if combine is False:
        combine = module._halo_fused_glu = resolve_fused_glu_mul(module.act_fn, round_activated=True)
    return combine


def _linear_with_arena(module: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Run ``module(x)`` through :func:`direct_linear` when a :class:`GradArena` is attached, else stock forward."""
    arena = getattr(module, "_halo_grad_arena", None)
    if arena is not None and x.is_cuda and x.dtype == module.weight.dtype and module.bias is None:
        return direct_linear(
            x,
            module.weight,
            module._halo_grad_buf,
            arena=arena,
            layer_idx=module._halo_layer_idx,
            slot_idx=module._halo_slot_idx,
        )
    return module(x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        w_gu = getattr(self, "_halo_w_gu", None)
        arena = getattr(self, "_halo_grad_arena", None)
        if w_gu is not None and x.dtype == w_gu.dtype and self.down_proj.bias is None:
            grad_buf_gu = getattr(self, "_halo_grad_buf_gu", None)
            grad_buf_down = getattr(self, "_halo_grad_buf_down", None)
            layer_idx = getattr(self, "_halo_layer_idx", -1)
            slot_gu = getattr(self, "_halo_slot_gu", -1)
            slot_down = getattr(self, "_halo_slot_down", -1)
            if (
                env_flag("HALO_QUACK_MLP", True)
                and quack_mlp_available(x.device)
                and x.dtype == torch.bfloat16
                and self.down_proj.weight.dtype == torch.bfloat16
            ):
                return quack_gated_mlp(
                    x,
                    w_gu,
                    self.down_proj.weight,
                    grad_buf_gu=grad_buf_gu,
                    grad_buf_down=grad_buf_down,
                    arena=arena,
                    layer_idx=layer_idx,
                    slot_gu=slot_gu,
                    slot_down=slot_down,
                )
            if (
                arena is not None
                and grad_buf_gu is not None
                and grad_buf_down is not None
                and (combine := _resolve_mlp_glu(self)) is not None
            ):
                gu = direct_linear(x, w_gu, grad_buf_gu, arena=arena, layer_idx=layer_idx, slot_idx=slot_gu)
                act = combine.packed(gu)
                return direct_linear(
                    act,
                    self.down_proj.weight,
                    grad_buf_down,
                    arena=arena,
                    layer_idx=layer_idx,
                    slot_idx=slot_down,
                )
        if (combine := _resolve_mlp_glu(self)) is not None:
            return _linear_with_arena(
                self.down_proj, combine(_linear_with_arena(self.gate_proj, x), _linear_with_arena(self.up_proj, x))
            )
    return UPSTREAM_MLP_FORWARD(self, x)


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
):
    """The fused path takes a packed row under FA2 or FA3: one ``[1, tokens]`` row carrying the ``cu_seq_lens`` set,
    with no mask, no cache and no live dropout, in a half dtype both norms share. Any other call runs upstream's."""
    attn_impl = self.config._attn_implementation
    if not (
        hidden_states.is_cuda
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and self.q_norm.weight.dtype == hidden_states.dtype
        and self.k_norm.weight.dtype == hidden_states.dtype
        and cache is None
        and attention_mask is None
        and not kwargs.get("output_attentions", False)
        and _takes_fused_attention(attn_impl, self.config)
        and (not self.training or self.attention_dropout == 0.0)
        and all(kwargs.get(name) is not None for name in _VARLEN_KWARGS)
    ):
        return UPSTREAM_ATTENTION_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs
        )
    seq_len = hidden_states.shape[1]
    q = _linear_with_arena(self.q_proj, hidden_states).view(seq_len, -1, self.head_dim)
    k = _linear_with_arena(self.k_proj, hidden_states).view(seq_len, -1, self.head_dim)
    v = _linear_with_arena(self.v_proj, hidden_states).view(seq_len, -1, self.head_dim)
    cos, sin = position_embeddings
    # Dynamo specializes a one-token shape into a graph of its own, so a single token runs eagerly.
    qk_norm_rope = _COMPILED_QK_NORM_ROPE if seq_len > 1 else _qk_norm_rope
    q, k = qk_norm_rope(
        q,
        k,
        self.q_norm.weight,
        self.k_norm.weight,
        self.q_norm.variance_epsilon,
        self.k_norm.variance_epsilon,
        cos[0],
        sin[0],
    )
    flash_kwargs = {"softmax_scale": self.scaling, "causal": self.is_causal}
    # As transformers sets it: past the packed row's length only, the diagonal counted in the window.
    if self.sliding_window is not None and seq_len > self.sliding_window:
        flash_kwargs["window_size"] = (self.sliding_window - 1, self.sliding_window - 1)
    if flash_attention_deterministic():
        flash_kwargs["deterministic"] = True
    attn_output = _varlen_kernel(attn_impl)(
        q,
        k,
        v,
        cu_seqlens_q=kwargs["cu_seq_lens_q"],
        cu_seqlens_k=kwargs["cu_seq_lens_k"],
        max_seqlen_q=int(kwargs["max_length_q"]),
        max_seqlen_k=int(kwargs["max_length_k"]),
        **flash_kwargs,
    )
    if isinstance(attn_output, tuple):
        attn_output = attn_output[0]
    return _linear_with_arena(self.o_proj, attn_output.reshape(1, seq_len, -1)), None


def _can_run_quack_residual_loop(self, input_ids, inputs_embeds, attention_mask, past_key_values, use_cache, kwargs):
    if (
        input_ids is None
        or inputs_embeds is not None
        or not input_ids.is_cuda
        or input_ids.ndim != 2
        or input_ids.shape[0] != 1
        or attention_mask is not None
        or past_key_values is not None
        or use_cache
        or kwargs.get("output_hidden_states", False)
        or kwargs.get("output_attentions", False)
        or not all(kwargs.get(name) is not None for name in _VARLEN_KWARGS)
        or not _takes_fused_attention(self.config._attn_implementation, self.config)
        or not env_flag("HALO_QUACK_RMSNORM", True)
        or not quack_rmsnorm_available(input_ids.device)
    ):
        return False
    # Only carry fused (delta, residual) across layers when gradient checkpointing is off on every layer.
    if (
        getattr(self, "gradient_checkpointing", False)
        and self.training
        and any(getattr(layer, "gradient_checkpointing", True) for layer in self.layers)
    ):
        return False
    return self.embed_tokens.weight.dtype == torch.bfloat16 and self.norm.weight.dtype == torch.bfloat16


def _model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    inputs_embeds: torch.FloatTensor | None = None,
    use_cache: bool | None = None,
    cache_position: torch.LongTensor | None = None,
    **kwargs,
):
    """Packed varlen Qwen3Model fast path combining OPT-11/OPT-19 tied embedding backward and OPT-32 QuACK fused
    residual+RMSNorm across all decoder boundaries when gradient checkpointing is off on the step."""
    arena = getattr(self, "_halo_grad_arena", None)
    use_quack_loop = _can_run_quack_residual_loop(
        self, input_ids, inputs_embeds, attention_mask, past_key_values, use_cache, kwargs
    )
    use_tied_embed = (
        input_ids is not None
        and inputs_embeds is None
        and input_ids.is_cuda
        and getattr(self.config, "tie_word_embeddings", False)
        and env_flag("HALO_TIED_EMBED_BACKWARD", True)
        and self.training
        and self.embed_tokens.weight.requires_grad
    )
    if not use_quack_loop and not use_tied_embed:
        return UPSTREAM_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

    if use_tied_embed:
        embed_mode = "triton_sorted" if torch.cuda.is_current_stream_capturing() else "remapped_dense"
        lm_buf = arena.lm_head_buf if arena is not None else None
        hidden_states = tied_embedding(
            input_ids,
            self.embed_tokens.weight,
            padding_idx=self.embed_tokens.padding_idx,
            mode=embed_mode,
            grad_buf=lm_buf,
            arena=arena,
        )
    else:
        hidden_states = self.embed_tokens(input_ids)

    if not use_quack_loop:
        return UPSTREAM_MODEL_FORWARD(
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=hidden_states,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

    if position_ids is None:
        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    n_layers = len(self.layers)
    overwrite_norm = arena.overwrite if arena is not None else True
    first_norm = self.layers[0].input_layernorm
    first_nbuf = arena.norm_bufs.get(id(first_norm.weight)) if arena is not None else None
    normed = quack_residual_rmsnorm(
        hidden_states,
        first_norm.weight,
        residual=None,
        eps=first_norm.variance_epsilon,
        norm_grad_buf=first_nbuf,
        overwrite_norm_grad=overwrite_norm,
    )
    residual = hidden_states

    for idx, layer in enumerate(self.layers):
        attn_delta, _ = layer.self_attn(
            hidden_states=normed,
            attention_mask=None,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            **kwargs,
        )
        post_norm = layer.post_attention_layernorm
        post_nbuf = arena.norm_bufs.get(id(post_norm.weight)) if arena is not None else None
        normed, residual = quack_residual_rmsnorm(
            attn_delta,
            post_norm.weight,
            residual=residual,
            eps=post_norm.variance_epsilon,
            norm_grad_buf=post_nbuf,
            overwrite_norm_grad=overwrite_norm,
        )
        mlp_delta = layer.mlp(normed)
        next_norm = self.layers[idx + 1].input_layernorm if idx + 1 < n_layers else self.norm
        next_nbuf = arena.norm_bufs.get(id(next_norm.weight)) if arena is not None else None
        normed, residual = quack_residual_rmsnorm(
            mlp_delta,
            next_norm.weight,
            residual=residual,
            eps=next_norm.variance_epsilon,
            norm_grad_buf=next_nbuf,
            overwrite_norm_grad=overwrite_norm,
        )

    return modeling_qwen3.BaseModelOutputWithPast(last_hidden_state=normed)


def attach_qwen3_grad_arena(
    model: torch.nn.Module,
    *,
    overwrite: bool = True,
    overlap_enabled: bool | None = None,
    use_l2_norm: bool | None = None,
) -> GradArena | None:
    """Attach a shared :class:`GradArena` (OPT-16/26/27) and contiguous ``[W_gate; W_up]`` storage to a single-GPU
    dense bf16 Qwen3 model. Returns ``None`` if disabled or ineligible (CPU, PEFT, non-bf16, bias linears)."""
    if not env_flag("HALO_QWEN3_GRAD_ARENA", True) or not env_flag("HALO_QWEN3_FUSED_OPS", True):
        return None
    existing = getattr(model, "_halo_grad_arena", None)
    if existing is not None:
        return existing
    backbone = getattr(model, "model", None)
    if not isinstance(backbone, _MODEL):
        return None
    layers = getattr(backbone, "layers", None)
    if not layers:
        return None

    lm_head = getattr(model, "lm_head", None)
    lm_head_weight = getattr(lm_head, "weight", None)
    if (
        not isinstance(lm_head_weight, torch.nn.Parameter)
        or not lm_head_weight.is_cuda
        or lm_head_weight.dtype != torch.bfloat16
        or not lm_head_weight.requires_grad
    ):
        return None

    linear_params: list[torch.nn.Parameter] = []
    norm_params: list[torch.nn.Parameter] = []
    linear_records: list[tuple[torch.nn.Linear, int]] = []
    mlp_records: list[tuple[torch.nn.Module, int, torch.Tensor]] = []

    for li, layer in enumerate(layers):
        attn = layer.self_attn
        mlp = layer.mlp
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            if (
                not isinstance(proj, torch.nn.Linear)
                or proj.bias is not None
                or not proj.weight.is_cuda
                or proj.weight.dtype != torch.bfloat16
                or not proj.weight.requires_grad
            ):
                return None
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
            linear_params.append(proj.weight)
            linear_records.append((proj, li))

        # Pack [W_gate; W_up] into one contiguous [2*M, H] backing buffer with zero weight permutation.
        with torch.no_grad():
            gw, uw = mlp.gate_proj.weight, mlp.up_proj.weight
            m_width = gw.shape[0]
            w_gu = torch.empty((2 * m_width, gw.shape[1]), dtype=gw.dtype, device=gw.device)
            w_gu[:m_width].copy_(gw)
            w_gu[m_width:].copy_(uw)
            gw.data = w_gu[:m_width]
            uw.data = w_gu[m_width:]
        # Keep requires_grad=True so direct_linear / QuackGatedMLPFunction fire backward for [W_gate; W_up].
        w_gu.requires_grad_(True)
        linear_params.append(mlp.gate_proj.weight)
        linear_params.append(mlp.up_proj.weight)
        linear_params.append(mlp.down_proj.weight)
        mlp_records.append((mlp, li, w_gu))

        for norm_mod in (layer.input_layernorm, layer.post_attention_layernorm, attn.q_norm, attn.k_norm):
            nw = getattr(norm_mod, "weight", None)
            if isinstance(nw, torch.nn.Parameter) and nw.is_cuda and nw.dtype == torch.bfloat16 and nw.requires_grad:
                norm_params.append(nw)

    final_nw = getattr(backbone.norm, "weight", None)
    if (
        isinstance(final_nw, torch.nn.Parameter)
        and final_nw.is_cuda
        and final_nw.dtype == torch.bfloat16
        and final_nw.requires_grad
    ):
        norm_params.append(final_nw)

    use_ov = env_flag("HALO_QWEN3_DW_OVERLAP", True) if overlap_enabled is None else overlap_enabled
    use_l2 = env_flag("HALO_INCREMENTAL_GRAD_NORM", True) if use_l2_norm is None else use_l2_norm
    arena = GradArena(
        linear_params,
        norm_params,
        lm_head_param=lm_head_weight,
        dtype=torch.bfloat16,
        device=lm_head_weight.device,
        overwrite=overwrite,
        overlap_enabled=use_ov,
        use_l2_norm=use_l2,
    )

    for proj, li in linear_records:
        proj._halo_grad_arena = arena
        proj._halo_grad_buf = arena.grad_buf_for(proj.weight)
        proj._halo_layer_idx = li
        proj._halo_slot_idx = arena.slot_for(proj.weight)

    for module, li, w_gu in mlp_records:
        gate_slot = arena.slot_for(module.gate_proj.weight)
        up_slot = arena.slot_for(module.up_proj.weight)
        gate_start = arena.linear_slices[gate_slot][0]
        up_end = arena.linear_slices[up_slot][1]
        grad_buf_gu = arena.linear_arena[gate_start:up_end].view_as(w_gu)
        module._halo_w_gu = w_gu
        module._halo_grad_arena = arena
        module._halo_grad_buf_gu = grad_buf_gu
        module._halo_grad_buf_down = arena.grad_buf_for(module.down_proj.weight)
        module._halo_layer_idx = li
        module._halo_slot_gu = gate_slot
        module._halo_slot_down = arena.slot_for(module.down_proj.weight)
        module.forward = types.MethodType(_mlp_forward, module)

    model._halo_grad_arena = arena
    backbone._halo_grad_arena = arena
    lm_head_weight._halo_grad_arena = arena

    # Preserve persistent arena .grad views when HF Trainer calls model.zero_grad(set_to_none=True).
    arena_ids = frozenset(arena.linear_bufs) | frozenset(arena.norm_bufs)

    def _arena_model_zero_grad(mod: torch.nn.Module, set_to_none: bool = True) -> None:
        arena.zero_step_scratch(zero_linear=not arena.overwrite)
        needs_rebind = False
        for p in mod.parameters():
            if id(p) in arena_ids:
                if p.grad is None:
                    needs_rebind = True
                continue
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        if needs_rebind:
            arena.bind_grads()

    model.zero_grad = types.MethodType(_arena_model_zero_grad, model)
    if is_global_main_process():
        logger.info(
            "Attached Qwen3 GradArena (OPT-16 direct dW, overlap=%s, l2_norm=%s, max_overlap_tokens=%d, "
            "linear_arena=%.2f GiB).",
            use_ov,
            use_l2,
            env_int("HALO_QWEN3_DW_OVERLAP_MAX_TOKENS", 6144),
            arena.linear_arena.nbytes / (1 << 30),
        )
    return arena


def warm_qwen3_kernels(model: torch.nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the fused QK-norm and RoPE in each form a packed forward reaches: no grad, and with grad for each of
    ``q`` and ``k`` requiring it or not (a frozen projection or input embedding), the norms at their own
    ``requires_grad``. So no rank compiles it mid-step. Rank-local; the caller fences it. Nothing off CUDA, with the
    patches off, or on a model without a fused-path Qwen3 attention."""
    if not isinstance(model, torch.nn.Module):
        return
    attention = next((module for module in model.modules() if isinstance(module, _ATTENTION)), None)
    if (
        not torch.cuda.is_available()
        or _MLP.forward is not _mlp_forward
        or attention is None
        or not _takes_fused_attention(effective_attn_implementation(model.config), model.config)
    ):
        return
    config = attention.config
    head_dim = attention.head_dim
    eps = (attention.q_norm.variance_epsilon, attention.k_norm.variance_epsilon)
    norm_grad = attention.q_norm.weight.requires_grad
    tensor = functools.partial(torch.randn, device=torch.device("cuda", torch.cuda.current_device()), dtype=dtype)
    forms = [(False, False, False)] + [(True, q_grad, k_grad) for q_grad in (False, True) for k_grad in (False, True)]
    for grad, q_grad, k_grad in forms:
        # Distinct cos and sin slices, nn.Parameter weights, and non-leaf q/k mirror _attention_forward's Dynamo guards.
        rope = (tensor(1, _WARM_TOKENS, head_dim)[0], tensor(1, _WARM_TOKENS, head_dim)[0])
        weights = (
            torch.nn.Parameter(tensor(head_dim), requires_grad=norm_grad),
            torch.nn.Parameter(tensor(head_dim), requires_grad=norm_grad),
        )
        q = tensor(_WARM_TOKENS, config.num_attention_heads, head_dim, requires_grad=q_grad)
        k = tensor(_WARM_TOKENS, config.num_key_value_heads, head_dim, requires_grad=k_grad)
        with torch.set_grad_enabled(grad):
            q_in = q.clone() if (grad and q_grad) else q
            k_in = k.clone() if (grad and k_grad) else k
            q_out, k_out = _COMPILED_QK_NORM_ROPE(q_in, k_in, *weights, *eps, *rope)
        if q_out.requires_grad or k_out.requires_grad:
            (q_out.sum() + k_out.sum()).backward()
    device = torch.device("cuda", torch.cuda.current_device())
    if env_flag("HALO_QUACK_RMSNORM", True) and quack_rmsnorm_available(device):
        warm_quack_rmsnorm(config.hidden_size, device=device, dtype=dtype, eps=config.rms_norm_eps)
    if env_flag("HALO_QUACK_MLP", True) and quack_mlp_available(device):
        warm_quack_mlp(config.hidden_size, config.intermediate_size, device=device, dtype=dtype)


def apply_qwen3_patches() -> None:
    """Install the fused forwards on transformers' Qwen3 classes, as this module captured them at import. Idempotent;
    gated by ``HALO_QWEN3_FUSED_OPS`` (default on). Where Liger's applier later rebinds the module's RMSNorm and MLP
    names, the model builds Liger's classes and those two patches stay inert; the attention patch still applies."""
    if not env_flag("HALO_QWEN3_FUSED_OPS", True) or _MLP.forward is _mlp_forward:
        return
    owners = (_RMS_NORM, _MLP, _ATTENTION, _ROTARY, _MODEL)
    rebound = [owner.__qualname__ for owner in owners if owner.__module__ != modeling_qwen3.__name__]
    if rebound:
        raise RuntimeError(
            f"modeling_qwen3 bound {rebound} to another library's classes before apply_qwen3_patches captured them, "
            f"so the patches would replace those. Import halo before anything patches modeling_qwen3."
        )
    verify_upstream_parameters(_RMS_NORM.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(_MLP.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(
        _ATTENTION.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    verify_upstream_parameters(_ROTARY.forward, ("self", "x", "position_ids"), "_rotary_forward")
    patch_layer_forward(_RMS_NORM, _rms_norm_forward)
    patch_layer_forward(_MLP, _mlp_forward)
    patch_layer_forward(_ATTENTION, takes_legacy_cache_names(_attention_forward))
    patch_layer_forward(_MODEL, _model_forward)
    if env_flag("HALO_QWEN3_ROPE_LUT", True):
        patch_layer_forward(_ROTARY, _rotary_forward)
    if is_global_main_process():
        logger.info(
            "Applied Qwen3 fused CUDA ops (Liger RMSNorm, Triton SwiGLU, packed FA2/FA3/FA4 varlen attention with "
            "compiled QK-norm and RoPE LUT; HALO_QWEN3_FUSED_OPS=0 restores upstream's forwards)."
        )
