"""Gemma 4's decoder layer and router, faster: the layer runs its dense MLP on a side stream beside the routed experts,
whose DeepEP dispatch and combine hold a few SMs while the rest idle, its norms on the fused RMSNorm kernels (the
post-attention and post-feedforward ones with the residual add and the branch sum), and the router sums the per-expert
scale's gradient without the sort and one-warp-per-expert reduction of advanced indexing."""

import functools
import inspect
import logging

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.rms_norm import (
    SUPPORTED_DTYPES,
    fused_merge_rms_norm_residual_add,
    fused_rms_norm,
    fused_rms_norm_residual_add,
    is_rms_norm_warm,
    warm_rms_norm_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The decoder layer's norms that take the hidden size, each multiplying its weight.
_HIDDEN_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "pre_feedforward_layernorm_2",
    "post_feedforward_layernorm_1",
    "post_feedforward_layernorm_2",
    "post_per_layer_input_norm",
)

_warned_norm_layouts: set[tuple] = set()


def uses_dense_mlp_overlap() -> bool:
    return env_flag("HALO_GEMMA4_OVERLAP_MLP_MOE", True)


def uses_fused_norms() -> bool:
    return env_flag("HALO_GEMMA4_FUSED_NORMS", True)


@functools.cache
def _side_stream(device_index: int) -> torch.cuda.Stream:
    """One per device for the process, since the caching allocator keeps a pool per stream."""
    return torch.cuda.Stream(device=device_index)


class _GatherPerExpertScale(torch.autograd.Function):
    """``scale[index]`` for a top-k ``index``, whose rows name distinct experts. Each row's gradient lands in its own
    ``[num_experts]`` row, one value a cell, and the rows sum in fp32 (fp64 for fp64) with one rounding to the scale's
    dtype: deterministic, and advanced indexing's CUDA sum up to the order of its additions."""

    @staticmethod
    def forward(ctx, scale: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(index)
        ctx.num_experts = scale.shape[0]
        return scale[index]

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        (index,) = ctx.saved_tensors
        rows_index = index.reshape(-1, index.shape[-1])
        rows = torch.zeros(rows_index.shape[0], ctx.num_experts, dtype=grad.dtype, device=grad.device)
        rows.scatter_add_(1, rows_index, grad.reshape(rows_index.shape))
        return rows.sum(0, dtype=torch.promote_types(grad.dtype, torch.float32)).to(grad.dtype), None


def _fuses_norm(norm: torch.nn.Module, x: torch.Tensor) -> bool:
    """Whether ``norm`` runs on the fused kernels for ``x``: the knob is on, ``x`` is a plain CUDA tensor in a
    supported dtype, the norm has no forward hook and a plain weight (FSDP2's unsharded one, not a DTensor) or none, and
    :func:`warm_gemma4_norms` compiled the layout. A CUDA call that misses only the warm-up logs it once on rank 0."""
    if not (uses_fused_norms() and x.is_cuda and type(x) is torch.Tensor and x.dtype in SUPPORTED_DTYPES):
        return False
    weight = getattr(norm, "weight", None)
    if norm._forward_hooks or norm._forward_pre_hooks or (weight is not None and type(weight) is not nn.Parameter):
        return False
    layout = (x.device, x.dtype, None if weight is None else weight.dtype, x.shape[-1])
    if is_rms_norm_warm(*layout):
        return True
    if is_global_main_process():
        warn_once(
            logger,
            _warned_norm_layouts,
            layout,
            "Gemma 4's norm runs its module forward on %s, a layout the load did not warm the fused kernels for.",
            layout,
        )
    return False


def _norm(norm: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if _fuses_norm(norm, x):
        return fused_rms_norm(x, getattr(norm, "weight", None), norm.variance_epsilon)
    return norm(x)


def _norm_residual_add(
    norm: torch.nn.Module, x: torch.Tensor, residual: torch.Tensor, branch: torch.Tensor | None = None
) -> torch.Tensor:
    """``residual + norm(x)``, or ``residual + norm(x + branch)``, in one kernel where the norm fuses."""
    if not _fuses_norm(norm, x):
        return residual + norm(x if branch is None else x + branch)
    weight, eps = getattr(norm, "weight", None), norm.variance_epsilon
    if branch is None:
        return fused_rms_norm_residual_add(x, residual, weight, eps)
    return fused_merge_rms_norm_residual_add(x, branch, residual, weight, eps)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Gemma4TextRouter.forward`` (transformers ~5.26) with the per-expert scale read through
    :class:`_GatherPerExpertScale`."""
    hidden_states = _norm(self.norm, hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    router_probabilities = F.softmax(self.proj(hidden_states), dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * _GatherPerExpertScale.apply(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


def _dense_branch(layer: torch.nn.Module, residual: torch.Tensor) -> torch.Tensor:
    return _norm(layer.post_feedforward_layernorm_1, layer.mlp(_norm(layer.pre_feedforward_layernorm, residual)))


def _routed_branch(layer: torch.nn.Module, residual: torch.Tensor) -> torch.Tensor:
    flat = residual.reshape(-1, residual.shape[-1])
    _, top_k_weights, top_k_index = layer.router(flat)
    routed = layer.experts(_norm(layer.pre_feedforward_layernorm_2, flat), top_k_index, top_k_weights)
    return _norm(layer.post_feedforward_layernorm_2, routed.reshape(residual.shape))


def _feedforward(layer: torch.nn.Module, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The layer's feed-forward before ``post_feedforward_layernorm``, as the dense and routed branches upstream sums
    (the dense MLP alone, and ``None``, without the MoE block), its ops created in upstream's order, so autograd
    accumulates their gradients in that order too. On CUDA under ``HALO_GEMMA4_OVERLAP_MLP_MOE`` the dense branch runs
    on the side stream, and autograd runs its backward there: the join below, and the gradient the sum hands
    ``residual``, bring the side stream back before the layer's FSDP2 hooks reshard or reduce."""
    if not layer.enable_moe_block:
        return layer.mlp(_norm(layer.pre_feedforward_layernorm, residual)), None
    if not (residual.is_cuda and uses_dense_mlp_overlap()):
        return _dense_branch(layer, residual), _routed_branch(layer, residual)
    main = torch.cuda.current_stream(residual.device)
    side = _side_stream(residual.device.index)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        dense = _dense_branch(layer, residual)
    residual.record_stream(side)
    routed = _routed_branch(layer, residual)
    main.wait_stream(side)
    # Allocated from the side stream's pool, so a free after the sum must wait for the main stream.
    dense.record_stream(main)
    return dense, routed


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """``Gemma4TextDecoderLayer.forward`` (transformers ~5.26) with its feed-forward through :func:`_feedforward` and
    its norms through the fused kernels."""
    residual = hidden_states
    hidden_states, _ = self.self_attn(
        hidden_states=_norm(self.input_layernorm, hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = _norm_residual_add(self.post_attention_layernorm, hidden_states, residual)
    first, second = _feedforward(self, hidden_states)
    hidden_states = _norm_residual_add(self.post_feedforward_layernorm, first, hidden_states, second)
    if self.hidden_size_per_layer_input:
        gated = self.act_fn(self.per_layer_input_gate(hidden_states)) * per_layer_input
        hidden_states = _norm_residual_add(
            self.post_per_layer_input_norm, self.per_layer_projection(gated), hidden_states
        )
    hidden_states *= self.layer_scalar
    return hidden_states


def _norm_layouts(model: torch.nn.Module) -> set[tuple]:
    """``(device, dtype, weight dtype or None, hidden size, eps)`` of every norm the patched forwards fuse, taking the
    activations to be in the dtype of the layer's weights."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextDecoderLayer):
            for name in _HIDDEN_NORMS:
                norm = getattr(module, name, None)
                if norm is not None:
                    weight = norm.weight
                    layouts.add((weight.device, weight.dtype, weight.dtype, weight.numel(), norm.variance_epsilon))
        elif isinstance(module, gemma4_modeling.Gemma4TextRouter):
            weight = module.proj.weight
            layouts.add((weight.device, weight.dtype, None, module.hidden_size, module.norm.variance_epsilon))
    return layouts


def warm_gemma4_norms(model: torch.nn.Module) -> None:
    """Compile the fused norm kernels for every CUDA layout of ``model``'s Gemma 4 norms, so no step compiles one.
    Rank-local, no collective; a no-op with the knob off or the patched decoder layer not installed."""
    layer_forward = getattr(gemma4_modeling.Gemma4TextDecoderLayer.forward, "__wrapped__", None)
    if not uses_fused_norms() or layer_forward is not _decoder_layer_forward:
        return
    for device, dtype, weight_dtype, hidden, eps in sorted(_norm_layouts(model), key=str):
        if device.type == "cuda" and dtype in SUPPORTED_DTYPES:
            warm_rms_norm_kernels(device, dtype, weight_dtype, hidden, eps)


def apply_gemma4_patches() -> None:
    """Idempotent. With ``HALO_GEMMA4_OVERLAP_MLP_MOE=0`` and ``HALO_GEMMA4_FUSED_NORMS=0`` upstream's decoder layer
    stays in place."""
    router = gemma4_modeling.Gemma4TextRouter
    if router.forward is not _router_forward:
        verify_upstream_parameters(
            router.forward, tuple(inspect.signature(_router_forward).parameters), "_router_forward"
        )
        patch_layer_forward(router, _router_forward)
    layer = gemma4_modeling.Gemma4TextDecoderLayer
    patched = getattr(layer.forward, "__wrapped__", None) is _decoder_layer_forward
    if patched or not (uses_dense_mlp_overlap() or uses_fused_norms()):
        return
    expected = tuple(inspect.signature(_decoder_layer_forward).parameters)
    verify_upstream_parameters(layer.forward, expected, "_decoder_layer_forward")
    patch_layer_forward(layer, _decoder_layer_forward)
    register_kernel_warmup(warm_gemma4_norms)
    if is_global_main_process():
        logger.info(
            "Patched Gemma4TextDecoderLayer.forward on CUDA: dense MLP beside the routed experts %s, fused norms %s",
            "on" if uses_dense_mlp_overlap() else "off",
            "on" if uses_fused_norms() else "off",
        )
