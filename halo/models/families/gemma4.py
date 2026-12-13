"""Gemma 4's decoder layer and router, faster: the layer runs its dense MLP on a side stream beside the routed experts,
whose DeepEP dispatch and combine hold a few SMs while the rest idle, op for op as upstream computes it, and the router
sums the per-expert scale's gradient without the sort and one-warp-per-expert reduction of advanced indexing."""

import functools
import inspect
import logging

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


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


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Gemma4TextRouter.forward`` (transformers ~5.26) with the per-expert scale read through
    :class:`_GatherPerExpertScale`."""
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    router_probabilities = F.softmax(self.proj(hidden_states), dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * _GatherPerExpertScale.apply(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


def _dense_branch(layer: torch.nn.Module, residual: torch.Tensor) -> torch.Tensor:
    return layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(residual)))


def _routed_branch(layer: torch.nn.Module, residual: torch.Tensor) -> torch.Tensor:
    flat = residual.reshape(-1, residual.shape[-1])
    _, top_k_weights, top_k_index = layer.router(flat)
    routed = layer.experts(layer.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights)
    return layer.post_feedforward_layernorm_2(routed.reshape(residual.shape))


def _feedforward(layer: torch.nn.Module, residual: torch.Tensor) -> torch.Tensor:
    """The layer's feed-forward before ``post_feedforward_layernorm``, its ops created in upstream's order, so autograd
    accumulates their gradients in that order too. On CUDA the dense branch runs on the side stream, and autograd runs
    its backward there: the join below, and the gradient it hands ``residual``, bring the side stream back before the
    layer's FSDP2 hooks reshard or reduce."""
    if not layer.enable_moe_block:
        return layer.mlp(layer.pre_feedforward_layernorm(residual))
    if not residual.is_cuda:
        return _dense_branch(layer, residual) + _routed_branch(layer, residual)
    main = torch.cuda.current_stream(residual.device)
    side = _side_stream(residual.device.index)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        dense = _dense_branch(layer, residual)
    residual.record_stream(side)
    routed = _routed_branch(layer, residual)
    main.wait_stream(side)
    # Allocated from the side stream's pool, so a free after the add must wait for the main stream.
    dense.record_stream(main)
    return dense + routed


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
    """``Gemma4TextDecoderLayer.forward`` (transformers ~5.26) with its feed-forward through :func:`_feedforward`."""
    residual = hidden_states
    hidden_states, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = residual + self.post_attention_layernorm(hidden_states)
    hidden_states = hidden_states + self.post_feedforward_layernorm(_feedforward(self, hidden_states))
    if self.hidden_size_per_layer_input:
        residual = hidden_states
        gated = self.act_fn(self.per_layer_input_gate(hidden_states)) * per_layer_input
        hidden_states = residual + self.post_per_layer_input_norm(self.per_layer_projection(gated))
    hidden_states *= self.layer_scalar
    return hidden_states


def apply_gemma4_patches() -> None:
    """Idempotent. ``HALO_GEMMA4_OVERLAP_MLP_MOE=0`` leaves upstream's decoder layer in place."""
    router = gemma4_modeling.Gemma4TextRouter
    if router.forward is not _router_forward:
        verify_upstream_parameters(
            router.forward, tuple(inspect.signature(_router_forward).parameters), "_router_forward"
        )
        patch_layer_forward(router, _router_forward)
    layer = gemma4_modeling.Gemma4TextDecoderLayer
    patched = getattr(layer.forward, "__wrapped__", None) is _decoder_layer_forward
    if patched or not env_flag("HALO_GEMMA4_OVERLAP_MLP_MOE", True):
        return
    expected = tuple(inspect.signature(_decoder_layer_forward).parameters)
    verify_upstream_parameters(layer.forward, expected, "_decoder_layer_forward")
    patch_layer_forward(layer, _decoder_layer_forward)
    if is_global_main_process():
        logger.info("Patched Gemma4TextDecoderLayer.forward: the dense MLP runs beside the routed experts on CUDA")
