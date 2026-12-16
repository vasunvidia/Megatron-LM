# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Output layer GEMM and cross-entropy loss in one Transformer Engine function.

With ``MCORE_FUSED_LM_HEAD_CE=1`` (default off) and labels given, ``GPTModel`` computes the
mean loss with ``transformer_engine.pytorch.lm_head_cross_entropy`` instead of running the
output layer and then the cross-entropy: the token gradient is written over the logits in the
forward pass, so no logits copy is kept and no separate cross-entropy backward runs. The model
then returns the scalars ``(loss, loss_sum, num_tokens)`` of the micro-batch instead of the
per-token loss; the loss function must accept them (Megatron-Bridge's masked_next_token_loss
does). ``MCORE_LM_HEAD_FP8_BWD=1`` additionally runs the output layer's backward GEMMs in FP8
(a precision change).
"""

import os
from typing import Optional, Tuple

import torch

try:
    from transformer_engine.pytorch import lm_head_cross_entropy

    HAVE_TE_LM_HEAD_CE = True
except ImportError:
    HAVE_TE_LM_HEAD_CE = False

IGNORE_INDEX = -100


def is_fused_lm_head_cross_entropy_enabled() -> bool:
    """MCORE_FUSED_LM_HEAD_CE=1 turns the fused output layer + cross-entropy on (default off)."""
    return os.getenv("MCORE_FUSED_LM_HEAD_CE", "0") == "1"


def unsupported_reasons(model, output_weight: Optional[torch.Tensor]) -> list:
    """Why the fused output layer + cross-entropy cannot replace this model's; empty if it can."""
    output_layer = model.output_layer
    weight = output_weight if output_weight is not None else output_layer.weight
    config = model.config
    reasons = []
    if not HAVE_TE_LM_HEAD_CE:
        reasons.append("Transformer Engine has no lm_head_cross_entropy")
    tp_group = getattr(output_layer, "tp_group", None)
    if tp_group is not None and tp_group.size() != 1:
        reasons.append("tensor parallelism (vocabulary-parallel cross-entropy)")
    if output_layer.sequence_parallel:
        reasons.append("a sequence-parallel output layer")
    if getattr(output_layer, "bias", None) is not None:
        reasons.append("an output-layer bias")
    if config.defer_embedding_wgrad_compute:
        reasons.append("defer_embedding_wgrad_compute")
    if getattr(config, "use_mup", False):
        reasons.append("MuP logit scaling")
    if config.mtp_num_layers:
        reasons.append("multi-token prediction")
    if model.fp16_lm_cross_entropy:
        reasons.append("fp16_lm_cross_entropy")
    if config.calculate_per_token_loss:
        reasons.append("calculate_per_token_loss (the token gradient is normalized by 1/n)")
    if weight.dtype != torch.bfloat16:
        reasons.append(f"an output-layer weight in {weight.dtype}")
    return reasons


def fused_lm_head_cross_entropy(
    model,
    hidden_states: torch.Tensor,
    output_weight: Optional[torch.Tensor],
    labels: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean loss of the micro-batch, with its summed per-token loss and number of tokens.

    Args:
        model: The GPTModel whose output layer this replaces.
        hidden_states: [s, b, h] input of the output layer.
        output_weight: Shared embedding weight, or None to use the output layer's.
        labels: [b, s] target token IDs.
        loss_mask: [b, s] mask of the tokens with loss, or None for all.

    Returns:
        (loss, loss_sum, num_tokens), fp32 scalars; only loss is differentiable.
    """
    reasons = unsupported_reasons(model, output_weight)
    if reasons:
        raise RuntimeError(
            "MCORE_FUSED_LM_HEAD_CE=1 cannot replace the output layer: " + "; ".join(reasons)
        )
    output_layer = model.output_layer
    weight = output_weight if output_weight is not None else output_layer.weight
    s, b, h = hidden_states.shape
    if labels.shape != (b, s):
        raise ValueError(f"labels {tuple(labels.shape)} do not match hidden states [s={s}, b={b}]")
    if loss_mask is not None:
        labels = labels.masked_fill(loss_mask == 0, IGNORE_INDEX)
    return lm_head_cross_entropy(
        hidden_states.reshape(s * b, h),
        weight,
        labels,
        batch_size=b,
        ignore_idx=IGNORE_INDEX,
        fuse_wgrad_accumulation=output_layer.gradient_accumulation_fusion,
        fp8_backward=os.getenv("MCORE_LM_HEAD_FP8_BWD", "0") == "1",
    )
