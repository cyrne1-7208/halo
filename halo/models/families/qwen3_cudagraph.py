"""Two-graph CUDA-graph step for single-document Qwen3 Offline GRPO (DAPO): Graph 1 is the backbone forward and
backward over a padded ``T`` bucket, Graph 2 the full-vocabulary head, packed DAPO loss and head backward over a
padded ``C`` bucket. Both graphs read static buffers staged eagerly per step, so pad rows contribute exactly zero."""

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from halo.kernels.direct_grad_linear import GradArena
from halo.kernels.quack_grpo_head import FullHeadGraph2Workspace

BACKBONE_BASE_LADDER = (256, 512, 768, 1024, 1536)
BACKBONE_LADDER_STEP = 512
HEAD_LADDER = (128, 256, 384, 512, 768, 1024, 1280)
HEAD_LADDER_ALIGN = 128
# Eager passes on the capture stream before each capture: they settle allocator state and lazy kernel loads.
WARMUP_PASSES = 3
_PG_OBJECTIVE_CANONICAL = {
    "prob_weighted": "prob_weighted",
    "standard": "prob_weighted",
    "reinforce": "reinforce",
    "log": "reinforce",
}


def _canonical_pg_objective(pg_objective: str) -> str:
    canonical = _PG_OBJECTIVE_CANONICAL.get(pg_objective)
    if canonical is None:
        raise ValueError(
            f"Qwen3TwoGraphRunner supports pg_objective in {tuple(_PG_OBJECTIVE_CANONICAL)}, got {pg_objective!r}"
        )
    return canonical


def backbone_bucket_ladder(max_tokens: int = 1536) -> tuple[int, ...]:
    """Return the ascending ``T`` buckets up to ``max_tokens``, extended in 512-token steps past 1536."""
    ladder = [b for b in BACKBONE_BASE_LADDER if b <= max_tokens]
    top = BACKBONE_BASE_LADDER[-1]
    while top + BACKBONE_LADDER_STEP <= max_tokens:
        top += BACKBONE_LADDER_STEP
        ladder.append(top)
    return tuple(ladder)


def head_bucket_ladder(max_comp: int = 1280) -> tuple[int, ...]:
    """Return the ascending ``C`` buckets (all multiples of 128) up to ``max_comp``, extended in 256 steps past 1280."""
    ladder = [b for b in HEAD_LADDER if b <= max_comp]
    top = HEAD_LADDER[-1]
    while top + 2 * HEAD_LADDER_ALIGN <= max_comp:
        top += 2 * HEAD_LADDER_ALIGN
        ladder.append(top)
    return tuple(ladder)


def select_bucket(length: int, ladder: tuple[int, ...]) -> int | None:
    """Return the smallest bucket holding ``length``, or ``None`` when none does."""
    return next((b for b in ladder if b >= length), None)


@contextlib.contextmanager
def _stale_capture_stream_override() -> Iterator[None]:
    setter = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
    if setter is None:
        yield
        return
    getter = getattr(torch.autograd.graph, "get_override_stale_capture_stream", None)
    previous = bool(getter()) if getter is not None else False
    setter(True)
    try:
        yield
    finally:
        setter(previous)


def _last_hidden_state(output) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output.last_hidden_state


@dataclass
class _BackboneGraphBucket:
    tokens: int
    input_ids_buf: torch.Tensor
    pos_buf: torch.Tensor
    pad_pos_arange: torch.Tensor
    cu_seqlens_buf: torch.Tensor
    d_hidden_in: torch.Tensor
    hidden_out: torch.Tensor | None = None
    fwd_graph: torch.cuda.CUDAGraph | None = None
    bwd_graph: torch.cuda.CUDAGraph | None = None

    def stage(self, input_ids: torch.Tensor, position_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
        """Copy the real row in and pad the tail as one extra document, so no real token attends to padding."""
        t_real = input_ids.shape[-1]
        n_bounds = cu_seqlens.numel()
        self.input_ids_buf[0, :t_real].copy_(input_ids.reshape(-1))
        self.input_ids_buf[0, t_real:].zero_()
        self.pos_buf[0, :t_real].copy_(position_ids.reshape(-1))
        if t_real < self.tokens:
            self.pos_buf[0, t_real:].copy_(self.pad_pos_arange[: self.tokens - t_real])
        self.cu_seqlens_buf[:n_bounds].copy_(cu_seqlens)
        self.cu_seqlens_buf[n_bounds:].fill_(self.tokens)


@dataclass
class _HeadLossGraphBucket:
    comp: int
    ws: FullHeadGraph2Workspace
    min_logp_buf: torch.Tensor
    inv_norm_buf: torch.Tensor
    metric_sums_buf: torch.Tensor
    graph: torch.cuda.CUDAGraph | None = None


class Qwen3TwoGraphRunner:
    """Owns the bucketed Graph 1 / Graph 2 pairs, their memory pools and the capture stream.

    The backbone must run its packed varlen attention and a sync-free embedding backward (``triton_sorted``);
    ``arena`` must already be bound to the model's gradients.
    """

    def __init__(
        self,
        *,
        max_backbone_tokens: int = 1536,
        max_head_comp: int = 1280,
        max_docs: int = 1,
        pg_objective: str = "standard",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        self.pg_objective = _canonical_pg_objective(pg_objective)
        self.max_backbone_tokens = max_backbone_tokens
        self.max_head_comp = max_head_comp
        self.max_docs = max_docs
        self.dtype = dtype
        self.device = torch.device(device)
        self.backbone_ladder = backbone_bucket_ladder(max_backbone_tokens)
        self.head_ladder = head_bucket_ladder(max_head_comp)
        self.backbone_pool = None
        self.head_pool = None
        self.cap_stream: torch.cuda.Stream | None = None
        self.backbone_buckets: dict[int, _BackboneGraphBucket] = {}
        self.head_buckets: dict[int, _HeadLossGraphBucket] = {}
        self._shared_head_logits: torch.Tensor | None = None
        self._shared_head_gl: torch.Tensor | None = None

    def can_run(
        self,
        t_real: int,
        c_real: int,
        n_docs: int,
        *,
        loss_type: str,
        pg_objective: str,
        kl_beta: float,
        compute_entropy: bool = False,
        has_bias: bool = False,
        softcap: float | None = None,
        temperature: float = 1.0,
        has_lora: bool = False,
    ) -> bool:
        """Return whether this step's shape and objective fit a captured bucket pair."""
        return (
            select_bucket(t_real, self.backbone_ladder) is not None
            and c_real > 0
            and select_bucket(c_real, self.head_ladder) is not None
            and c_real < t_real
            and 1 <= n_docs <= self.max_docs
            and loss_type == "dapo"
            and _PG_OBJECTIVE_CANONICAL.get(pg_objective) == self.pg_objective
            and kl_beta == 0.0
            and not compute_entropy
            and not has_bias
            and softcap is None
            and temperature == 1.0
            and not has_lora
        )

    def precapture_buckets(
        self,
        backbone: torch.nn.Module,
        lm_head_weight: torch.Tensor,
        arena: GradArena,
        *,
        vocab_size: int,
        hidden_size: int,
    ) -> None:
        """Capture every bucket pair; call between optimizer steps, since it leaves every gradient zeroed."""
        self.backbone_pool = torch.cuda.graph_pool_handle()
        self.head_pool = torch.cuda.graph_pool_handle()
        self.cap_stream = torch.cuda.Stream(device=self.device)
        max_head = self.head_ladder[-1] if self.head_ladder else 0
        if max_head > 0:
            self._shared_head_logits = torch.empty((max_head, vocab_size), dtype=torch.float32, device=self.device)
            self._shared_head_gl = torch.empty((max_head, vocab_size), dtype=self.dtype, device=self.device)
        for tokens in reversed(self.backbone_ladder):
            self.backbone_buckets[tokens] = self._capture_backbone(backbone, arena, tokens, hidden_size)
        for comp in reversed(self.head_ladder):
            self.head_buckets[comp] = self._capture_head(lm_head_weight, arena, comp, vocab_size, hidden_size)
        torch.cuda.current_stream(self.device).wait_stream(self.cap_stream)
        arena.zero_step_scratch(zero_linear=True)
        for p in backbone.parameters():
            if p.grad is not None:
                p.grad.zero_()

    def run_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        hidden_index: torch.Tensor | slice,
        targets: torch.Tensor,
        mask: torch.Tensor,
        advantages: torch.Tensor,
        arena: GradArena,
        *,
        normalizer: float | torch.Tensor,
        min_log_prob: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward + backward; return the detached loss and fp64 ``(sum_clamped, sum_logps, sum_pg)``.

        ``hidden_index`` holds the ``C`` positions (or contiguous slice) whose hidden states predict ``targets``;
        ``advantages``, ``mask`` and ``targets`` are per completion token.
        """
        t_real = input_ids.shape[-1]
        c_real = targets.numel() if isinstance(hidden_index, slice) else hidden_index.numel()
        bb = self.backbone_buckets[select_bucket(t_real, self.backbone_ladder)]
        head = self.head_buckets[select_bucket(c_real, self.head_ladder)]

        # Before Graph 2, which writes the lm_head gradient this would otherwise wipe.
        arena.zero_step_scratch(zero_linear=not arena.overwrite)
        bb.stage(input_ids, position_ids, cu_seqlens)
        bb.fwd_graph.replay()

        ws = head.ws
        if isinstance(hidden_index, slice):
            ws.h_buf[:c_real].copy_(bb.hidden_out[0, hidden_index])
        else:
            torch.index_select(bb.hidden_out[0], 0, hidden_index, out=ws.h_buf[:c_real])
        ws.stage_inputs(ws.h_buf[:c_real], targets, mask, advantages)
        head.min_logp_buf.fill_(float("-inf") if min_log_prob is None else min_log_prob)
        if isinstance(normalizer, torch.Tensor):
            norm = normalizer.to(device=self.device, dtype=torch.float32).reshape(1)
            head.inv_norm_buf.copy_(torch.where(norm != 0.0, 1.0 / norm, torch.ones_like(norm)))
        else:
            head.inv_norm_buf.fill_(1.0 / normalizer if normalizer != 0.0 else 1.0)
        head.graph.replay()

        bb.d_hidden_in.zero_()
        if isinstance(hidden_index, slice):
            bb.d_hidden_in[0, hidden_index].copy_(ws.dh_buf[:c_real])
        else:
            bb.d_hidden_in[0].index_copy_(0, hidden_index, ws.dh_buf[:c_real])
        bb.bwd_graph.replay()
        return ws.loss_buf.detach().clone(), head.metric_sums_buf.clone()

    def _capture_backbone(
        self, backbone: torch.nn.Module, arena: GradArena, tokens: int, hidden_size: int
    ) -> _BackboneGraphBucket:
        dev = self.device
        pad_arange = torch.arange(tokens, dtype=torch.int64, device=dev)
        pos_buf = pad_arange.clone().unsqueeze(0)
        # Hint max_pos so warmup passes initialize the RoPE LUT before CUDA graph capture begins.
        pos_buf._halo_rope_max_pos = tokens - 1
        bucket = _BackboneGraphBucket(
            tokens=tokens,
            input_ids_buf=torch.zeros((1, tokens), dtype=torch.int64, device=dev),
            pos_buf=pos_buf,
            pad_pos_arange=pad_arange,
            cu_seqlens_buf=torch.full((self.max_docs + 2,), tokens, dtype=torch.int32, device=dev),
            d_hidden_in=torch.zeros((1, tokens, hidden_size), dtype=self.dtype, device=dev),
        )
        bucket.cu_seqlens_buf[0] = 0

        def forward() -> torch.Tensor:
            return _last_hidden_state(
                backbone(
                    input_ids=bucket.input_ids_buf,
                    position_ids=bucket.pos_buf,
                    attention_mask=None,
                    cu_seq_lens_q=bucket.cu_seqlens_buf,
                    cu_seq_lens_k=bucket.cu_seqlens_buf,
                    max_length_q=tokens,
                    max_length_k=tokens,
                    use_cache=False,
                )
            )

        def backward(hidden: torch.Tensor) -> None:
            arena.begin_backward()
            hidden.backward(bucket.d_hidden_in)
            arena.end_backward()

        self.cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with _stale_capture_stream_override(), torch.cuda.stream(self.cap_stream):
            for _ in range(WARMUP_PASSES):
                hidden = forward()
                backward(hidden)
                del hidden
            bucket.fwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bucket.fwd_graph, pool=self.backbone_pool, stream=self.cap_stream):
                bucket.hidden_out = forward()
            bucket.bwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bucket.bwd_graph, pool=self.backbone_pool, stream=self.cap_stream):
                backward(bucket.hidden_out)
        return bucket

    def _capture_head(
        self, weight: torch.Tensor, arena: GradArena, comp: int, vocab_size: int, hidden_size: int
    ) -> _HeadLossGraphBucket:
        dev = self.device
        bucket = _HeadLossGraphBucket(
            comp=comp,
            ws=FullHeadGraph2Workspace(
                comp,
                vocab_size,
                hidden_size,
                dtype=self.dtype,
                device=dev,
                shared_logits=self._shared_head_logits,
                shared_gl=self._shared_head_gl,
            ),
            min_logp_buf=torch.full((1,), float("-inf"), dtype=torch.float32, device=dev),
            inv_norm_buf=torch.ones((1,), dtype=torch.float32, device=dev),
            metric_sums_buf=torch.zeros((3,), dtype=torch.float64, device=dev),
        )
        prob_weighted = self.pg_objective == "prob_weighted"

        def step() -> None:
            ws = bucket.ws
            ws.forward_into(weight)
            _packed_dapo_into(ws, bucket.min_logp_buf, bucket.inv_norm_buf, bucket.metric_sums_buf, prob_weighted)
            ws.backward_into(weight, arena.lm_head_buf, arena=arena, overwrite=arena.overwrite, fp32_dh=True)
            if arena.overlap_enabled:
                # Join the dW fork inside the graph: a capture must end on its origin stream.
                arena.wait_lm_head_dw_event()

        self.cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with _stale_capture_stream_override(), torch.cuda.stream(self.cap_stream):
            for _ in range(WARMUP_PASSES):
                step()
            bucket.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bucket.graph, pool=self.head_pool, stream=self.cap_stream):
                step()
        return bucket


def _packed_dapo_into(
    ws: FullHeadGraph2Workspace,
    min_logp: torch.Tensor,
    inv_norm: torch.Tensor,
    metric_sums: torch.Tensor,
    prob_weighted: bool,
) -> None:
    """DAPO loss and its log-prob gradient on static buffers; the clamp applies to negative-advantage tokens only."""
    lp, m, adv = ws.logps_buf, ws.mask_buf, ws.adv_buf
    clamp_live = (adv < 0.0) & (lp < min_logp)
    clamped = torch.where(clamp_live, min_logp, lp)
    weight = torch.exp(clamped) if prob_weighted else clamped
    pg = weight * adv * m
    ws.loss_buf.copy_((-pg.sum() * inv_norm).reshape(()))
    dweight = weight if prob_weighted else torch.ones_like(lp)
    ws.dlogps_buf.copy_(torch.where(clamp_live, 0.0, -adv * m * dweight * inv_norm))
    metric_sums[0].copy_((clamped * m).sum(dtype=torch.float32))
    metric_sums[1].copy_((lp * m).sum(dtype=torch.float32))
    metric_sums[2].copy_(pg.sum(dtype=torch.float32))
