# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline GRPO over stored completions and rewards. Full fine-tuning scores raw run-start reference log-probs once and
checkpoints them; CP owns token shards of the same rows, and every micro-batch divides by its share of the optimizer
step's denominator."""

import logging
from collections.abc import Callable
from typing import Any, Union

import datasets
import torch
import torch.nn.functional as F
from peft import PeftConfig
from torch import nn
from torch.utils.data import Dataset, IterableDataset
from transformers import (
    BaseImageProcessor,
    EvalPrediction,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
)
from trl.trainer.utils import disable_dropout_in_model, selective_log_softmax

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    TokenScaledCheckpointingCallback,
    build_token_scaled_checkpointing_callback,
)
from halo.callbacks.variable_scheduler import VariableSchedulerCallback
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    VISION_INPUTS_KEY,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
    OfflineGRPOVLMDataCollatorWithPadding,
)
from halo.distributed.context_parallel.sequence_chunks import cp_chunk_bounds, cp_sum_rows
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, loss_token_counts_per_row
from halo.model_loading.parallel.frozen_models import place_and_freeze
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.collectives import all_gather_cat
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.objective.advantages import GROUP_ADVANTAGE_METHODS
from halo.trainers.grpo.objective.offline_loss import (
    LOSS_TYPES,
    PG_FORMULATIONS,
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
)
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from halo.trainers.grpo.offline.group_sampler import GroupedLoaderMixin
from halo.trainers.grpo.offline.offline_rules import (
    forwards_rows_alone,
    packed_scoring_refusal,
    reject_encoder_decoder,
    reject_image_batches_cut_per_row,
    reject_offline_cp_options,
    reject_offline_pp_options,
    reject_offline_vlm_parallelism,
    reject_unsupported_reference_input,
    require_processor,
    require_tokenizer,
    resolve_pp_max_length,
)
from halo.trainers.grpo.offline.pipeline_loss import OfflineGRPOPipelineMixin
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin
from halo.trainers.hidden_state_forward import reject_backbone_without_image_inputs
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)


class OfflineGRPOTrainer(
    LogprobScoringMixin,
    OfflineGRPOPipelineMixin,
    GroupedLoaderMixin,
    OfflineGRPOReferenceMixin,
    DistributedTrainerMixin,
    Trainer,
):
    """Full fine-tuning freezes run-start per-token reference scores in each checkpoint; PEFT scores its base with
    adapters disabled; native expert LoRA uses an explicit frozen base model. ``is_vlm`` takes raw rows whose prompts
    hold images, tokenized through ``processing_class``, a processor; it excludes CP and PP."""

    _tag_names = ["trl", "offline-grpo"]

    # Single-forward objective whose denominators come from batch metadata alone; the KL reference
    # is scored by the shared reference sweep before training.
    PP_REFUSAL = None
    SUPPORTS_CP = True
    POLICY_GRADIENT_LOSS = True
    # Each micro-batch divides by its share of the step's denominator, so the parent's grad-accum division stands.
    LOSS_IS_OWN_MEAN = True
    _token_scaled_checkpointing: TokenScaledCheckpointingCallback | None = None
    _train_mode_model: nn.Module | None = None

    # Buffered per-sample key → logged sign prefixes (unclamped: negative side only, where it binds).
    _SIGN_METRIC_KEYS = {
        "logps": ("positive", "negative"),
        "pg_objective": ("positive", "negative"),
        "logps_unclamped": ("negative",),
        "kl": ("positive", "negative"),
        "ref_logps": ("positive", "negative"),
        "ref_logps_unclamped": ("negative",),
    }

    def __init__(
        self,
        model: PreTrainedModel | nn.Module = None,
        args: OfflineGRPOConfig = None,
        train_dataset: Union[Dataset, IterableDataset, "datasets.Dataset"] | None = None,
        eval_dataset: Union[Dataset, dict[str, Dataset], "datasets.Dataset"] | None = None,
        processing_class: PreTrainedTokenizerBase
        | BaseImageProcessor
        | FeatureExtractionMixin
        | ProcessorMixin
        | None = None,
        model_init: Callable[[], PreTrainedModel] | None = None,
        compute_loss_func: Callable | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: PeftConfig | None = None,
        ref_model: PreTrainedModel | nn.Module | None = None,
        parallelism_config: "ParallelismConfig" = None,
        save_sharded_ep: bool = False,
        is_vlm: bool = False,
        **kwargs,
    ):
        processor = require_processor(processing_class) if is_vlm else None
        if is_vlm:
            reject_offline_vlm_parallelism(parallelism_config)
        resume_context_given = "resume_checkpoint" in kwargs
        self._init_reference_logps(
            resume_checkpoint=kwargs.pop("resume_checkpoint", None), resume_context_given=resume_context_given
        )
        reject_offline_cp_options(
            parallelism_config, ref_model, self._reference_mode(model, parallelism_config, peft_config)
        )
        self._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

        self._configure_objective(args, require_tokenizer(processing_class))
        self._precompute_reference = self.sweeps_run_start_reference(
            model, self.beta, parallelism_config, peft=peft_config is not None
        )
        reject_unsupported_reference_input(
            train_dataset,
            eval_dataset,
            active=self._precompute_reference,
            presharded=kwargs.get("dataset_presharded", False),
        )
        # Read by LogprobScoringMixin: CP always scores through the chunked sweep, PP refuses it.
        self._use_chunked_grpo_logprobs = args.use_chunked_grpo_logprobs or (
            parallelism_config is not None and parallelism_config.is_cp_mode
        )
        # Stored completions carry no sampling distribution to match, so log-probs are plain
        # (the full-logits path's implicit temperature); the chunked kernel divides by this.
        self.temperature = 1.0

        reject_offline_pp_options(args, parallelism_config, peft_config, compute_metrics)
        args.max_length = resolve_pp_max_length(args, parallelism_config)
        model = resolve_trainer_model(model, args, parallelism_config=parallelism_config)
        reject_encoder_decoder(model)
        self._use_chunked_grpo_logprobs |= forwards_rows_alone(
            args, parallelism_config, getattr(model, "config", None)
        )
        if is_vlm and self._use_chunked_grpo_logprobs:
            reject_backbone_without_image_inputs(model, flag="use_chunked_grpo_logprobs")
            reject_image_batches_cut_per_row(args, model.config, effective_attn_implementation(model.config))
        model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            model, peft_config, args, disable_dropout=args.disable_dropout
        )
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            model=model,
        )
        model = dist_kwargs.pop("model")
        self._configure_packed_scoring(model, parallelism_config, is_vlm=is_vlm)
        if parallelism_config.is_cp_mode:
            data_collator = OfflineGRPOCPDataCollatorWithPadding(
                pad_token_id=self.padding_value, cp_size=parallelism_config.cp_size
            )
        elif is_vlm:
            data_collator = OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=self.padding_value, processor=processor)
        else:
            data_collator = OfflineGRPODataCollatorWithPadding(pad_token_id=self.padding_value)
        keep_all_dataset_columns(
            args,
            "OfflineGRPODataCollatorWithPadding requires remove_unused_columns=False (it reads "
            "prompt/completion/reward columns the Trainer would otherwise strip); forcing it off. "
            "Set it explicitly in your OfflineGRPOConfig.",
        )
        train_dataset, eval_dataset = tokenize_offline_splits(
            train_dataset,
            eval_dataset,
            args,
            processing_class,
            getattr(model, "config", None),
            getattr(model, "generation_config", None),
            is_vlm=is_vlm,
        )

        self.ref_model = self._kl_reference(model, ref_model, self.beta, self.parallelism_config, peft_config)
        if is_vlm and self._use_chunked_grpo_logprobs and self.ref_model is not None:
            reject_image_batches_cut_per_row(
                args, self.ref_model.config, effective_attn_implementation(self.ref_model.config)
            )
        if self.ref_model is not None and args.disable_dropout:
            disable_dropout_in_model(self.ref_model)
        callbacks = self._with_min_log_prob_scheduler(args, model, callbacks)

        super().__init__(
            model,
            args,
            data_collator,
            train_dataset,
            eval_dataset,
            processing_class,
            model_init,
            compute_loss_func,
            compute_metrics,
            callbacks,
            optimizers,
            optimizer_cls_and_kwargs,
            preprocess_logits_for_metrics,
            **dist_kwargs,
        )
        self._finish_offline_init(train_dataset, eval_dataset, is_vlm=is_vlm)

    def _configure_objective(self, args: OfflineGRPOConfig, tokenizer) -> None:
        """The loss-type and PG dispatches branch on these strings, so they are refused here rather than at the first
        microbatch."""
        self.padding_value = tokenizer.pad_token_id
        self.max_completion_length = args.max_completion_length
        self.min_log_prob = args.min_log_prob
        self.loss_type = args.loss_type
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss type: {self.loss_type!r}. Supported types: {list(LOSS_TYPES)}")
        if args.advantage_method not in GROUP_ADVANTAGE_METHODS:
            raise ValueError(
                f"Unknown advantage_method: {args.advantage_method!r}. Supported: {list(GROUP_ADVANTAGE_METHODS)}"
            )
        if args.policy_gradient_formulation not in PG_FORMULATIONS:
            raise ValueError(
                f"Unknown policy_gradient_formulation: {args.policy_gradient_formulation!r}. "
                f"Supported: {list(PG_FORMULATIONS)}"
            )
        if self.loss_type == "dr_grpo" and not is_bounded_length(self.max_completion_length):
            raise ValueError(
                f"loss_type='dr_grpo' normalizes by max_completion_length, so it must be set to a "
                f"positive value (got {self.max_completion_length!r}); it is the loss constant, not a "
                f"generation budget. A zero or negative constant divides the loss by zero or flips its sign."
            )
        self.beta = args.kl_beta
        if is_global_main_process():
            logger.info(f"Using loss type: {self.loss_type}")
            logger.info(f"Using PG formulation: {args.policy_gradient_formulation}")

    @staticmethod
    def _with_min_log_prob_scheduler(args: OfflineGRPOConfig, model, callbacks):
        """Adds the ``min_log_prob`` ramp when ``initial_min_log_prob`` schedules one, which seeds the floor on
        ``model``."""
        if args.initial_min_log_prob is not None and args.min_log_prob is not None:
            model.min_log_prob = args.initial_min_log_prob
            if is_global_main_process():
                logger.info(f"Initialized model.min_log_prob = {args.initial_min_log_prob} for scheduling")

            min_log_prob_scheduler = VariableSchedulerCallback(
                attribute_name="min_log_prob", initial_value=args.initial_min_log_prob, final_value=args.min_log_prob
            )

            if callbacks is None:
                callbacks = []
            callbacks.append(min_log_prob_scheduler)
            if is_global_main_process():
                logger.info(f"Added min_log_prob scheduler: {args.initial_min_log_prob} → {args.min_log_prob}")
        elif args.initial_min_log_prob is None and args.min_log_prob is not None:
            if is_global_main_process():
                logger.info(f"Using constant min_log_prob = {args.min_log_prob} (no scheduling)")
        elif is_global_main_process():
            logger.info("No min_log_prob clipping enabled")
        return callbacks

    def _finish_offline_init(self, train_dataset, eval_dataset, *, is_vlm: bool) -> None:
        """Post-``Trainer`` setup, ending in the run-start reference sweep."""
        token_scaled_checkpointing = env_flag("HALO_OFFLINE_GRPO_SELECTIVE_GC", True)
        self._fsdp_isolate_unused_vision = not is_vlm
        # Ahead of every collective either setting adds or skips.
        reject_divergent_settings(
            {
                "packed_scoring": self._packs_microbatches,
                "token_scaled_checkpointing": token_scaled_checkpointing,
                "isolate_unused_vision": (
                    self._fsdp_isolate_unused_vision and env_flag("HALO_FSDP_ISOLATE_VISION", True)
                ),
                "fsdp_forward_prefetch": env_flag("HALO_FSDP_FORWARD_PREFETCH", True),
            },
            "Offline GRPO's packed scoring, token-scaled checkpointing and FSDP2 tuning",
            "Set HALO_OFFLINE_GRPO_PACKED, HALO_OFFLINE_GRPO_SELECTIVE_GC, HALO_FSDP_ISOLATE_VISION and "
            "HALO_FSDP_FORWARD_PREFETCH identically on every rank.",
        )
        self.model.add_model_tags(self._tag_names)
        if self.ref_model is not None:
            place_and_freeze(self.ref_model, self.model)
            if not self._precompute_reference:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        self._cache_group_ids(train_dataset, eval_dataset)
        # Capture before _configure_distributed_modes: _install_ep_gradient_checkpointing enables scoped GC on the
        # wrapped modules and then clears args.gradient_checkpointing so HF Trainer does not reinstall bare GC.
        gc_enabled = bool(self.args.gradient_checkpointing)
        self._configure_distributed_modes()
        self._reject_unreproducible_chunked_head()
        self._verify_full_logits_fit(self._loss_logits_width())
        self._warm_packed_scoring()
        if token_scaled_checkpointing:
            self._configure_token_scaled_checkpointing(is_vlm=is_vlm, gradient_checkpointing_enabled=gc_enabled)
        if self._precompute_reference:
            self.train_dataset = self._precompute_reference_logps(self.train_dataset, "training")
            if self.eval_dataset is not None:
                self.eval_dataset = self._precompute_reference_logps(self.eval_dataset, "evaluation")
            if self.ref_model is not None:
                self.ref_model.to("cpu")
                self.ref_model = None

    def _configure_packed_scoring(self, model, parallelism_config, *, is_vlm: bool) -> None:
        """Score each training micro-batch as one flattened varlen row through the chunked head, where
        :func:`packed_scoring_refusal` finds nothing against it and the head resolves. Pure local computation, so every
        rank reaches the same verdict where the environment agrees."""
        refusal = packed_scoring_refusal(model, parallelism_config, is_vlm=is_vlm)
        if refusal is None:
            try:
                self._resolve_output_embedding(model)
            except (TypeError, ValueError) as exc:
                refusal = f"the chunked head cannot reproduce its output embedding ({exc})"
        self._packs_microbatches = refusal is None
        self._use_chunked_grpo_logprobs |= self._packs_microbatches
        if is_global_main_process():
            if refusal is None:
                logger.info(
                    "Offline GRPO scores each training micro-batch as one packed varlen row through the chunked head "
                    "(HALO_OFFLINE_GRPO_PACKED=0 restores the padded forward)."
                )
            else:
                logger.info(f"Offline GRPO keeps padded micro-batches: {refusal}.")

    def _warm_packed_scoring(self) -> None:
        """COLLECTIVE. A two-document packed forward and backward, so the varlen attention and the chunked head's tiles
        compile and load here, on every rank, and not between a MoE dispatch and its combine in the first step."""
        if not (self._packs_microbatches and torch.cuda.is_available()):
            return
        keep = 4
        ids = torch.zeros(2, 2 * keep, dtype=torch.long, device=self.accelerator.device)
        mask = torch.ones_like(ids)
        self._warm_scoring_forward(lambda model: self._get_per_token_logps(model, ids, mask, keep, {}))

    def _configure_token_scaled_checkpointing(
        self, *, is_vlm: bool, gradient_checkpointing_enabled: bool | None = None
    ) -> None:
        """Hand the layer policy to :class:`TokenScaledCheckpointingCallback`, unless the run checkpoints nothing or
        sets its own plan (``gradient_checkpointing_plan: auto``; an explicit ``every_n_layers`` the builder refuses).
        COLLECTIVE where the builder builds."""
        gc_enabled = (
            bool(self.args.gradient_checkpointing)
            if gradient_checkpointing_enabled is None
            else gradient_checkpointing_enabled
        )
        if not gc_enabled:
            return
        if any(
            isinstance(callback, GradientCheckpointingPlanCallback) for callback in self.callback_handler.callbacks
        ):
            return
        callback = build_token_scaled_checkpointing_callback(
            self.args,
            self.accelerator.unwrap_model(self.model),
            self.parallelism_config,
            type(self),
            multimodal_rows=is_vlm,
            gradient_checkpointing=gc_enabled,
        )
        if callback is not None:
            self.add_callback(callback)
            self._token_scaled_checkpointing = callback

    def _microbatch_tokens(self, inputs: dict[str, torch.Tensor]) -> int:
        """The tokens a training micro-batch forwards on this rank: its real ones when packed (one host read), else its
        padded grid."""
        if self.parallelism_config.is_cp_mode:
            return inputs["input_ids"].numel()
        if self._packs_microbatches:
            return int(inputs["prompt_attention_mask"].sum() + inputs["completion_attention_mask"].sum())
        return inputs["prompt_input_ids"].numel() + inputs["completion_input_ids"].numel()

    def _loss_logits_width(self) -> LogitsWidth | None:
        """One logit past the completion is kept for the next-token shift. ``None`` under PP, where the last stage's
        plane is the pipeline's, and with max_completion_length unset."""
        if self._pp_runner is not None or not is_bounded_length(self.max_completion_length):
            return None
        return LogitsWidth(self.max_completion_length + 1, "max_completion_length")

    def _get_num_items_in_batch(self, batch_samples: list, device: torch.device) -> torch.Tensor | None:
        """COLLECTIVE over the ranks the step averages gradients across. Each micro-batch's share of the loss
        denominator: the raw normalizer over every row of the optimizer step, divided by the ranks and micro-batches
        whose losses the step averages, so a row's weight does not depend on how the rows split. ``None`` under PP,
        whose runner divides by :meth:`_pp_step_normalizer`."""
        if self._pp_runner is not None or not batch_samples:
            return None
        step_normalizer = offline_loss_normalizer(
            torch.cat([self._row_loss_token_counts(batch).to(device) for batch in batch_samples]),
            torch.cat([batch["group_size"].to(device) for batch in batch_samples]),
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
        )
        return self._replica_mean_across_ranks(step_normalizer) / len(batch_samples)

    def _row_loss_token_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Each row's supervised-token count, as the loss counts it: from the full-row labels every CP rank holds."""
        if self.parallelism_config.is_cp_mode:
            return loss_token_counts_per_row(batch["labels"]).float()
        return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Refuses a micro-batch the train loop hands no step share, which would normalize over its own rows alone."""
        if num_items_in_batch is None and self._pp_runner is None:
            raise RuntimeError(
                "OfflineGRPOTrainer received a training micro-batch without its share of the optimizer step's loss "
                "denominator. Trainer.get_batch_samples computes it through the _get_num_items_in_batch override; "
                "a transformers release that renames or bypasses that hook needs the override moved with it."
            )
        if self._token_scaled_checkpointing is not None:
            self._token_scaled_checkpointing.observe_microbatch(model, self._microbatch_tokens(inputs))
        if (
            model is not None
            and self._packs_microbatches
            and getattr(model, "training", False)
            and self._train_mode_model is model
        ):
            # HF Trainer.training_step calls model.train() unconditionally on every step, walking 2,000+ submodules
            # of a composite VLM (~15 ms CPU/GPU idle) even when the model is already in training mode.
            orig_train = model.train
            had_instance_train = "train" in vars(model)

            def _skip_redundant_train(mode: bool = True):
                return model if mode else orig_train(mode)

            model.train = _skip_redundant_train
            try:
                return super().training_step(model, inputs, num_items_in_batch)
            finally:
                if had_instance_train:
                    model.train = orig_train
                else:
                    vars(model).pop("train", None)
        loss = super().training_step(model, inputs, num_items_in_batch)
        if model is not None and getattr(model, "training", False):
            self._train_mode_model = model
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("OfflineGRPOTrainer does not support returning outputs")

        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            return self._compute_loss_inner(model, inputs, num_items_in_batch)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        """``normalizer`` is the train loop's share of the step's denominator; evaluation batches normalize alone."""
        if self.parallelism_config.is_cp_mode:
            return self._compute_cp_loss_inner(model, inputs, normalizer)
        input_ids, attention_mask, logits_to_keep, vision_inputs = self._joined_rows(inputs)
        completion_mask = inputs["completion_attention_mask"]
        advantages = inputs["advantage"]  # [B], pre-computed at tokenization (no gather needed)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs)

        ref_logps = None
        if self.beta != 0.0:
            if self._precompute_reference:
                ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                if ref_logps is None:
                    raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
            else:
                with torch.no_grad(), self._reference_policy() as reference:
                    ref_logps = self._get_per_token_logps(
                        reference, input_ids, attention_mask, logits_to_keep, vision_inputs
                    )
        per_token_loss, sample_values = self._token_objective(
            logps, advantages, ref_logps, self._live_min_log_prob
        )  # [B, T]

        loss = offline_loss(
            per_token_loss,
            completion_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )

        self._record_sign_metrics(sample_values, advantages, completion_mask)
        return loss

    def _compute_cp_loss_inner(self, model, inputs, normalizer=None):
        """Reduce only each logical row's token sums. The scorer shifts the target at every shard boundary; reference
        values are stored at the target-token positions in that same full-row grid."""
        ids, attention_mask, labels = inputs["input_ids"], inputs["attention_mask"], inputs["labels"]
        local_logps, local_labels = self._cp_chunked_logps(model, ids, attention_mask, labels)
        advantages = inputs["advantage"]

        ref_logps = None
        if self.beta != 0.0:
            if REF_PER_TOKEN_LOGPS_COLUMN not in inputs:
                raise RuntimeError(
                    "CP offline GRPO with kl_beta > 0 needs the run-start raw reference log-probs "
                    "on every row; a fresh run must sweep them before training."
                )
            full_reference = inputs[REF_PER_TOKEN_LOGPS_COLUMN]
            if full_reference.shape != labels.shape:
                raise ValueError("CP reference log-probs must align with the full-row target grid")
            start, _ = cp_chunk_bounds(ids.size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
            ref_logps = full_reference[:, start + 1 : start + 1 + local_logps.size(1)]

        per_token_loss, sample_values = self._token_objective(
            local_logps, advantages, ref_logps, self._live_min_log_prob
        )
        supervised = local_labels != LABEL_IGNORE_INDEX
        loss = offline_loss(
            per_token_loss,
            supervised,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            row_token_counts=loss_token_counts_per_row(labels),
            cp_config=self.cp_config,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, supervised)
        return loss

    @staticmethod
    def _joined_rows(
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, torch.Tensor]]:
        """Each left-padded prompt joined to its right-padded completion in one causal row, the width the scorer
        keeps, and an image run's processor tensors (empty on a text run), already as wide as the rows."""
        completion_ids = batch["completion_input_ids"]
        input_ids = torch.cat([batch["prompt_input_ids"], completion_ids], dim=1)
        attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        return input_ids, attention_mask, completion_ids.size(1), batch.get(VISION_INPUTS_KEY, {})

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, vision_inputs):
        if self._scores_full_logits:
            # +1 because the last logit (next-token pred) is excluded below.
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=logits_to_keep + 1,
                **vision_inputs,
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V)

            input_ids = input_ids[:, -logits_to_keep:]
            logits = logits[:, -logits_to_keep:]
            selected_logps = selective_log_softmax(logits, input_ids)
        else:
            selected_logps, _ = self._chunked_completion_logps(
                model, input_ids, attention_mask, logits_to_keep, vision_inputs=vision_inputs
            )
        return selected_logps

    @property
    def _scores_full_logits(self) -> bool:
        """TRL's ``selective_log_softmax`` keeps the logits' compute dtype; the chunked kernel (always on under CP) and
        the pipeline's last-stage loss score in fp32."""
        return not self._use_chunked_grpo_logprobs and self._pp_runner is None

    @property
    def _live_min_log_prob(self) -> float | None:
        """``VariableSchedulerCallback`` writes the scheduled value onto the unwrapped ``self.model``; reading the
        wrapper ``compute_loss`` receives would pin step 0's value for the whole run."""
        return getattr(self.model, "min_log_prob", self.min_log_prob)

    def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
        return offline_token_objective(
            clamp_negative_advantage_logps(logps, advantages, min_log_prob),
            logps,
            advantages,
            policy_gradient_formulation=self.args.policy_gradient_formulation,
            beta=self.beta,
            ref_logps=None
            if ref_logps is None
            else clamp_negative_advantage_logps(ref_logps, advantages, min_log_prob),
            ref_logps_unclamped=ref_logps,
        )

    def _record_sign_metrics(
        self,
        sample_values: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        mask: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        """Split by advantage sign, on device since a per-microbatch ``.item()`` would be dozens of host syncs a step.
        ``rows`` selects a row-padded pipeline batch's real rows; inert rows would count as zero-valued positive
        samples."""
        # Count and every diagnostic travel in one CP sum, since each shard owns tokens of the same logical rows.
        keys = tuple(sample_values)
        totals = torch.stack(
            [mask.sum(dim=1, dtype=torch.float32)]
            + [(sample_values[key].detach() * mask).sum(dim=1, dtype=torch.float32) for key in keys]
        )
        totals = cp_sum_rows(totals, self.cp_config if self.parallelism_config.is_cp_mode else None)
        counts = totals[0].clamp(min=1)
        metrics = self._sign_metrics["train" if self.model.training else "eval"]
        positive = advantages.detach() >= 0
        real = torch.ones_like(positive) if rows is None else rows
        signs = {"positive": real & positive, "negative": real & ~positive}
        for index, key in enumerate(keys, start=1):
            for sign in self._SIGN_METRIC_KEYS[key]:
                metrics.moments(f"{sign}/{key}", totals[index] / counts, signs[sign])

    def _score_reference_batch(self, batch) -> list[torch.Tensor]:
        if self.parallelism_config.is_cp_mode:
            return self._cp_score_reference_batch(batch)
        if self._pp_runner is not None:
            return self._pp_score_reference_batch(batch)
        logps = self._get_per_token_logps(
            self.ref_model if self.ref_model is not None else self.model, *self._joined_rows(batch)
        )
        return [
            values[valid.bool()].float().cpu()
            for values, valid in zip(logps, batch["completion_attention_mask"], strict=True)
        ]

    def _cp_score_reference_batch(self, batch) -> list[torch.Tensor]:
        local_logps, _ = self._cp_chunked_logps(
            self.model, batch["input_ids"], batch["attention_mask"], batch["labels"]
        )
        start, end = cp_chunk_bounds(batch["input_ids"].size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
        local_logps = F.pad(local_logps.float(), (0, end - start - local_logps.size(1)))
        full_logps = all_gather_cat(local_logps, 1, self.cp_config.process_group, self.cp_config.cp_size)
        # Every rank holds the full labels; the shards' shifted targets tile this grid.
        full_valid = F.pad(batch["labels"][:, 1:] != LABEL_IGNORE_INDEX, (0, 1))
        return [logps[valid].cpu() for logps, valid in zip(full_logps, full_valid, strict=True)]

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: list[str] | None = None):
        self._train_mode_model = None
        if self._pp_runner is not None:
            # compute_loss and its sign metrics need the full model, so the mixin drives the schedule.
            return self._pp_prediction_step(inputs, prediction_loss_only)
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        # model.training, since HF sets should_evaluate alongside should_log and clears it only after evaluate(): a
        # step that logs and evals would read "eval", drop the train sign metrics and prefix eval_* onto a train line.
        mode = "train" if self.model.training else "eval"
        # COLLECTIVE when anything was recorded. Under PP only the last stage's ranks record anything, as DP
        # replicas of the whole sample set, so they fold over the stage group (a world flush would block the other
        # stages in a collective they never enter) and the chain gets the scalars from the broadcast below.
        sign_metrics = self._sign_metrics[mode]
        metrics = sign_metrics.flush(group=self._pp_stage_group) if sign_metrics else {}

        current_min_log_prob = self._live_min_log_prob
        if current_min_log_prob is not None:
            metrics["min_log_prob_restriction"] = current_min_log_prob

        if self._pp_runner is not None:
            metrics = self._pp_broadcast_log_metrics(metrics)

        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
