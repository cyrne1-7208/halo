"""Fused CUDA forwards for Qwen3's dense decoder: RMSNorm on Liger's kernel, the SwiGLU MLP on
:class:`~halo.kernels.fused_glu.GluCombine`, and packed varlen attention that runs both QK-norms and RoPE as one
compiled op on ``[tokens, heads, head_dim]`` and calls the flash varlen kernel with no transpose. Each forward runs
upstream's off CUDA and on any call its fast path does not cover; ``HALO_QWEN3_FUSED_OPS=0`` installs none."""

import functools
import logging

import torch
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from transformers.models.qwen3 import modeling_qwen3

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.models.attention.selection import (
    effective_attn_implementation,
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
# Held here, as Liger's applier rebinds the module's names to its own classes, which these patches must not reach.
_RMS_NORM = modeling_qwen3.Qwen3RMSNorm
_MLP = modeling_qwen3.Qwen3MLP
_ATTENTION = modeling_qwen3.Qwen3Attention
UPSTREAM_RMS_NORM_FORWARD = _RMS_NORM.forward
UPSTREAM_MLP_FORWARD = _MLP.forward
UPSTREAM_ATTENTION_FORWARD = _ATTENTION.forward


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


def _takes_fused_attention(attn_impl: str | None) -> bool:
    """FA2 and FA3 only: FA4 stays on transformers' path, which the toolkit patches and warms for its varlen kernels."""
    return is_flash_attn_implementation(attn_impl) and attn_impl != "flash_attention_4"


@functools.cache
def _varlen_kernel(attn_impl: str):
    return flash_kernel(attn_impl)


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
        combine = module._halo_fused_glu = resolve_fused_glu_mul(module.act_fn)
    return combine


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and (combine := _resolve_mlp_glu(self)) is not None:
        return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))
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
        and _takes_fused_attention(attn_impl)
        and (not self.training or self.attention_dropout == 0.0)
        and all(kwargs.get(name) is not None for name in _VARLEN_KWARGS)
    ):
        return UPSTREAM_ATTENTION_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs
        )
    seq_len = hidden_states.shape[1]
    q = self.q_proj(hidden_states).view(seq_len, -1, self.head_dim)
    k = self.k_proj(hidden_states).view(seq_len, -1, self.head_dim)
    v = self.v_proj(hidden_states).view(seq_len, -1, self.head_dim)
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
    return self.o_proj(attn_output.reshape(1, seq_len, -1)), None


def warm_qwen3_kernels(model: torch.nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the fused QK-norm and RoPE in each form a packed forward reaches: no grad, and with grad for each of
    ``q`` and ``k`` requiring it or not (a frozen projection or input embedding), the norms at their own
    ``requires_grad``. So no rank compiles it mid-step. Rank-local; the caller fences it. Nothing off CUDA, with the
    patches off, or on a model without a fused-path Qwen3 attention."""
    attention = next((module for module in model.modules() if isinstance(module, _ATTENTION)), None)
    if (
        not torch.cuda.is_available()
        or _MLP.forward is not _mlp_forward
        or attention is None
        or not _takes_fused_attention(effective_attn_implementation(model.config))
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


def apply_qwen3_patches() -> None:
    """Install the fused forwards on transformers' Qwen3 classes, as this module captured them at import. Idempotent;
    gated by ``HALO_QWEN3_FUSED_OPS`` (default on). Where Liger's applier later rebinds the module's RMSNorm and MLP
    names, the model builds Liger's classes and those two patches stay inert; the attention patch still applies."""
    if not env_flag("HALO_QWEN3_FUSED_OPS", True) or _MLP.forward is _mlp_forward:
        return
    owners = (_RMS_NORM, _MLP, _ATTENTION)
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
    patch_layer_forward(_RMS_NORM, _rms_norm_forward)
    patch_layer_forward(_MLP, _mlp_forward)
    patch_layer_forward(_ATTENTION, takes_legacy_cache_names(_attention_forward))
    if is_global_main_process():
        logger.info(
            "Applied Qwen3 fused CUDA ops (Liger RMSNorm, Triton SwiGLU, packed FA2/FA3 varlen attention with "
            "compiled QK-norm and RoPE; HALO_QWEN3_FUSED_OPS=0 restores upstream's forwards)."
        )
