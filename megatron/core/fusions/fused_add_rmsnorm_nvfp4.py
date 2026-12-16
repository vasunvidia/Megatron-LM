# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Residual add fused with the RMSNorm and NVFP4 amaxes of the next TE linear layer.

With the NVFP4 recipe, each bias-dropout-add of a transformer layer (``residual + x``, no bias, no
dropout) feeds the RMSNorm fused into the next ``TELayerNormColumnParallelLinear`` (the QKV
projection of the next layer, or FC1 of the MLP, also inside ``TEFusedMLP``). Its NVFP4 input
quantizer with random Hadamard transform needs two amax passes over the RMSNorm output before the
cast. Transformer Engine's ``fused_add_rmsnorm_nvfp4`` computes the sum, the RMSNorm output and
both amaxes in one kernel, and the consuming RMSNorm then only casts. Every output is bitwise the
unfused one.

Opt-in with ``MCORE_FUSED_ADD_RMSNORM_NVFP4=1`` (default off); Transformer Engine also needs
``NVTE_FUSED_ADD_RMSNORM_NVFP4=1``. Unsupported cases fall back to the regular bias-dropout-add.
"""

import os
from typing import Optional, Tuple

import torch

from megatron.core.utils import ensure_params_ready

try:
    from transformer_engine.pytorch.fused_add_rmsnorm import fused_add_rmsnorm_nvfp4

    HAVE_TE_FUSED_ADD_RMSNORM_NVFP4 = True
except ImportError:
    HAVE_TE_FUSED_ADD_RMSNORM_NVFP4 = False


def is_fused_add_rmsnorm_nvfp4_enabled(config) -> bool:
    """Whether the bias-dropout-adds of layers built from ``config`` may use the fusion."""
    return (
        HAVE_TE_FUSED_ADD_RMSNORM_NVFP4
        and os.getenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "0") == "1"
        and bool(getattr(config, "fp4", None))
    )


def rmsnorm_consumer(linear: Optional[torch.nn.Module]) -> Optional[Tuple[torch.Tensor, float]]:
    """``(weight, eps)`` of the RMSNorm fused into a TE layernorm-linear module, or None."""
    if linear is None or getattr(linear, "normalization", None) != "RMSNorm":
        return None
    if getattr(linear, "zero_centered_gamma", False):
        return None
    weight = getattr(linear, "layer_norm_weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    return weight, float(linear.eps)


def fused_add_rmsnorm(
    x_with_bias: Tuple[torch.Tensor, Optional[torch.Tensor]],
    residual: torch.Tensor,
    prob: float,
    consumer: Optional[Tuple[torch.Tensor, float]],
) -> Optional[torch.Tensor]:
    """``residual + x`` with the RMSNorm of ``consumer`` precomputed, or None if not applicable.

    Applies only when the bias-dropout-add is a plain residual add (an ``(output, bias)`` tuple
    with no bias, dropout probability 0); the caller runs the regular bias-dropout-add on None.
    """
    if consumer is None or not isinstance(x_with_bias, tuple) or len(x_with_bias) != 2:
        return None
    x, bias = x_with_bias
    if bias is not None or float(prob) != 0.0:
        return None
    weight, eps = consumer
    # The consumer's RMSNorm weight is read here, ahead of the consuming module's forward
    # pre-hook (for the next layer's QKV projection, ahead of that layer), so finish its
    # parameter all-gather first.
    ensure_params_ready([weight])
    return fused_add_rmsnorm_nvfp4(x, residual, weight, eps)
