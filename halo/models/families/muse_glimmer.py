"""Fused CUDA ops for Muse Glimmer's text decoder: Liger/compiled centered and weightless RMSNorm, Triton SwiGLU
(:class:`~halo.kernels.fused_glu.GluCombine`), zero-transpose 3D packed varlen attention with fused QK-norm + RoPE +
sigmoid output gate, and a sync-free text-only embedding path in ``MuseGlimmerModel``. Every patch falls back cleanly
to upstream transformers on CPU, cached decoding, padded/masked batches, or unsupported attention backends."""

import functools
import logging

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

try:
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
except ImportError:
    LigerRMSNormFunction = None

logger = logging.getLogger(__name__)

_COMPILE_OPTIONS = {"deterministic": True, "compile_threads": 1}

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_TEXT_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerModel.forward


def _centered_rms_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).type_as(x)


def _rms_norm_scaled_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).type_as(x)


def _rms_norm_unscaled_eager(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)


def _qk_norm_3d_eager(
    q: torch.Tensor, k: torch.Tensor, eps: float, qk_scale_factor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    qf = q.float()
    kf = k.float()
    qn = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).type_as(q) * qk_scale_factor
    kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).type_as(k)
    return qn, kn


def _qk_norm_rope_3d_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    qk_scale_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qn, kn = _qk_norm_3d_eager(q, k, eps, qk_scale_factor)
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = qn.shape[-1] // 2
    q_rot = torch.cat((-qn[..., half:], qn[..., :half]), dim=-1)
    k_rot = torch.cat((-kn[..., half:], kn[..., :half]), dim=-1)
    return (qn * c) + (q_rot * s), (kn * c) + (k_rot * s)


def _sigmoid_mul_eager(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return attn_output * torch.sigmoid(gate)


def _compile_op(fn):
    return torch.compile(fn, dynamic=True, fullgraph=True, options=_COMPILE_OPTIONS)


_COMPILED_CENTERED_RMS_NORM = _compile_op(_centered_rms_norm_eager)
_COMPILED_RMS_NORM_SCALED = _compile_op(_rms_norm_scaled_eager)
_COMPILED_RMS_NORM_UNSCALED = _compile_op(_rms_norm_unscaled_eager)
_COMPILED_QK_NORM_3D = _compile_op(_qk_norm_3d_eager)
_COMPILED_QK_NORM_ROPE_3D = _compile_op(_qk_norm_rope_3d_eager)
_COMPILED_SIGMOID_MUL = _compile_op(_sigmoid_mul_eager)


@functools.lru_cache(maxsize=4)
def _cached_flash_varlen_kernel(attn_impl: str):
    try:
        return flash_kernel(attn_impl, varlen=True)
    except ImportError:
        return None


def _can_compile_rows(tensor: torch.Tensor) -> bool:
    """Guard against compiling a 1-row shape, which Dynamo specializes into a single-step graph."""
    return tensor.is_cuda and tensor.shape[0] > 1 and tensor.numel() > 0


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    if LigerRMSNormFunction is not None and x.dtype == self.weight.dtype:
        x_in = x if x.is_contiguous() else x.contiguous()
        return LigerRMSNormFunction.apply(x_in, self.weight, self.eps, 1.0, "gemma", False)
    if x.ndim >= 2 and x.shape[-2] > 1:
        return _COMPILED_CENTERED_RMS_NORM(x, self.weight, self.eps)
    return _centered_rms_norm_eager(x, self.weight, self.eps)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    if self.with_scale:
        if LigerRMSNormFunction is not None and hidden_states.dtype == self.weight.dtype:
            x_in = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            return LigerRMSNormFunction.apply(x_in, self.weight, self.variance_epsilon, 0.0, "gemma", False)
        if hidden_states.ndim >= 2 and hidden_states.shape[-2] > 1:
            return _COMPILED_RMS_NORM_SCALED(hidden_states, self.weight, self.variance_epsilon)
        return _rms_norm_scaled_eager(hidden_states, self.weight, self.variance_epsilon)
    if hidden_states.ndim >= 2 and hidden_states.shape[-2] > 1:
        return _COMPILED_RMS_NORM_UNSCALED(hidden_states, self.variance_epsilon)
    return _rms_norm_unscaled_eager(hidden_states, self.variance_epsilon)


def _resolve_mlp_glu(module) -> GluCombine | None:
    combine = getattr(module, "_halo_fused_glu", False)
    if combine is False:
        combine = resolve_fused_glu_mul(module.act_fn)
        module._halo_fused_glu = combine
    return combine


def _text_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and (combine := _resolve_mlp_glu(self)) is not None:
        return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))
    return UPSTREAM_TEXT_MLP_FORWARD(self, x)


def _text_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    attn_impl = getattr(self.config, "_attn_implementation", None)
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    cu_seq_lens_k = kwargs.get("cu_seq_lens_k")
    max_length_q = kwargs.get("max_length_q")
    max_length_k = kwargs.get("max_length_k")
    if (
        hidden_states.is_cuda
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and cache is None
        and kwargs.get("past_key_values") is None
        and attention_mask is None
        and not kwargs.get("output_attentions", False)
        and cu_seq_lens_q is not None
        and cu_seq_lens_k is not None
        and max_length_q is not None
        and max_length_k is not None
        and (not self.training or self.attention_dropout == 0.0)
        and attn_impl in ("flash_attention_3", "flash_attention_2")
        and not getattr(self.qk_norm, "with_scale", False)
        and (varlen_fn := _cached_flash_varlen_kernel(attn_impl)) is not None
    ):
        seq_len = hidden_states.shape[1]
        q = self.q_proj(hidden_states).view(seq_len, -1, self.head_dim)
        k = self.k_proj(hidden_states).view(seq_len, -1, self.head_dim)
        v = self.v_proj(hidden_states).view(seq_len, -1, self.head_dim)
        eps = self.qk_norm.variance_epsilon
        if position_embeddings is not None:
            cos, sin = position_embeddings
            cos_2d = cos.squeeze(0)
            sin_2d = sin.squeeze(0)
            qk_fn = _COMPILED_QK_NORM_ROPE_3D if _can_compile_rows(q) else _qk_norm_rope_3d_eager
            q, k = qk_fn(q, k, cos_2d, sin_2d, eps, self.qk_scale_factor)
        else:
            qk_fn = _COMPILED_QK_NORM_3D if _can_compile_rows(q) else _qk_norm_3d_eager
            q, k = qk_fn(q, k, eps, self.qk_scale_factor)

        window_size = (self.sliding_window - 1, 0) if self.sliding_window is not None else (-1, -1)
        varlen_kwargs = {
            "softmax_scale": self.scaling,
            "causal": True,
            "window_size": window_size,
        }
        if attn_impl == "flash_attention_2":
            varlen_kwargs["dropout_p"] = 0.0
        if flash_attention_deterministic():
            varlen_kwargs["deterministic"] = True
        attn_output = varlen_fn(
            q,
            k,
            v,
            cu_seq_lens_q,
            cu_seq_lens_k,
            int(max_length_q),
            int(max_length_k),
            **varlen_kwargs,
        )
        if isinstance(attn_output, tuple):
            attn_output = attn_output[0]
        attn_2d = attn_output.reshape(seq_len, -1)
        gate_2d = self.gate_proj(hidden_states).view(seq_len, -1)
        sig_mul = _COMPILED_SIGMOID_MUL if _can_compile_rows(attn_2d) else _sigmoid_mul_eager
        gated = sig_mul(attn_2d, gate_2d).view(1, seq_len, -1)
        return self.o_proj(gated), None

    return UPSTREAM_TEXT_ATTENTION_FORWARD(
        self,
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
        **kwargs,
    )


def _model_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    use_cache=None,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    mm_encoder_outputs=None,
    **kwargs,
):
    """Avoid boolean-mask indexing (``llm_input_ids[multimodal_mask] = 0``), which triggers a device-host sync on
    text-only CUDA forwards, by replacing masked ids with ``torch.where`` before delegating upstream."""
    if (
        input_ids is not None
        and inputs_embeds is None
        and input_ids.is_cuda
        and pixel_values is None
        and pixel_values_videos is None
        and mm_encoder_outputs is None
    ):
        multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        inputs_embeds = self.get_input_embeddings()(torch.where(multimodal_mask, 0, input_ids))
        input_ids = None
    return UPSTREAM_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )


def apply_muse_glimmer_patches() -> None:
    """Install fused CUDA forwards for Muse Glimmer's text decoder. Idempotent; gated by
    ``HALO_MUSE_GLIMMER_FUSED_OPS`` (default on)."""
    if not env_flag("HALO_MUSE_GLIMMER_FUSED_OPS", True):
        return
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is _centered_rms_norm_forward:
        return
    rms_norm = modeling_muse_glimmer.MuseGlimmerRMSNorm
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    attn = modeling_muse_glimmer.MuseGlimmerTextAttention
    model = modeling_muse_glimmer.MuseGlimmerModel

    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(rms_norm.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_text_mlp_forward")
    verify_upstream_parameters(
        attn.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_text_attention_forward",
    )
    verify_upstream_parameters(
        model.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "use_cache",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "mm_encoder_outputs",
            "kwargs",
        ),
        "_model_forward",
    )

    patch_layer_forward(centered, _centered_rms_norm_forward)
    patch_layer_forward(rms_norm, _rms_norm_forward)
    patch_layer_forward(mlp, _text_mlp_forward)
    patch_layer_forward(attn, _text_attention_forward)
    patch_layer_forward(model, _model_forward)
    if is_global_main_process():
        backend = "Liger" if LigerRMSNormFunction is not None else "torch.compile"
        logger.info(
            f"Applied Muse Glimmer fused CUDA ops ({backend} RMSNorm, Triton SwiGLU, zero-transpose varlen attention; "
            f"HALO_MUSE_GLIMMER_FUSED_OPS=0 restores upstream eager ops)."
        )
