# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Fold DDP's gradient pre-scaling into the producers of the gradients (opt-in).

By default ``_ParamAndGradBucketGroup.start_grad_sync`` multiplies every bucket's ``grad_data`` by
``gradient_scaling_factor`` (1/dp with ``average_in_collective=False``) before the reduce-scatter
or all-reduce: one bucket-sized elementwise pass per bucket and step.

With ``MCORE_DDP_SCALE_FOLD=1`` (default off) DDP sets that factor to 1.0 on every bucket it can
fold and has each parameter's gradient written into ``main_grad`` already multiplied by it:

* ``param.main_grad_scale`` holds the factor.
* A producer that writes ``main_grad`` itself (a weight-gradient GEMM with gradient accumulation
  fusion, e.g. Transformer Engine's ``Linear``) multiplies by ``main_grad_scale`` (the GEMM's
  alpha) and then sets ``param.main_grad_scale_applied = True``. Megatron's own fused producers
  (``LinearWithGradAccumulationAndAsyncCommunication`` and the embedding's weight gradient) do so
  through ``accumulate_scaled``.
* DDP's backward hook multiplies ``param.grad`` by the factor when it moves it into ``main_grad``
  (embedding, norm weights, ...), and raises if a producer wrote ``main_grad`` without it.

Only power-of-two factors are folded: ``x * 2**-k`` is exact in FP32, BF16 and FP16 unless the
result is subnormal, so scaling at the producer gives the same bits as rounding first and scaling
afterwards. Buckets with a factor of 1.0, a factor that is not a power of two, an FP16 gradient
buffer (FP16 gradients scaled by 1/dp routinely become subnormal), parameters with extra
(higher-precision) main grads, or GTP weight-rematerialized parameters keep the stock scaling.
Activation gradients are not changed.
"""

import math
import os
from typing import Iterable, Optional

import torch

MAIN_GRAD_SCALE_ATTR = "main_grad_scale"
MAIN_GRAD_SCALE_APPLIED_ATTR = "main_grad_scale_applied"


def grad_scale_fold_enabled() -> bool:
    """MCORE_DDP_SCALE_FOLD=1 turns the fold on (default off)."""
    return os.getenv("MCORE_DDP_SCALE_FOLD", "0") == "1"


def is_power_of_two(value: float) -> bool:
    """True for a positive finite power of two (including negative exponents)."""
    return value > 0.0 and math.isfinite(value) and math.frexp(value)[0] == 0.5


def fold_bucket_scaling(bucket_groups: Iterable) -> int:
    """Move each foldable bucket's ``gradient_scaling_factor`` onto its parameters.

    Sets ``main_grad_scale`` on every parameter of a folded bucket and the bucket's
    ``gradient_scaling_factor`` to 1.0. Returns the number of folded buckets.
    """
    folded = 0
    for bucket_group in bucket_groups:
        for bucket in bucket_group.buckets:
            factor = float(bucket.gradient_scaling_factor)
            if factor == 1.0 or not is_power_of_two(factor):
                continue
            if bucket.grad_data.dtype == torch.float16:
                continue
            if bucket.params_with_extra_main_grads:
                continue
            if any(getattr(p, "is_gtp_weight_remat", False) for p in bucket.params_list):
                continue
            for param in bucket.params_list:
                setattr(param, MAIN_GRAD_SCALE_ATTR, factor)
                setattr(param, MAIN_GRAD_SCALE_APPLIED_ATTR, False)
            bucket.gradient_scaling_factor = 1.0
            folded += 1
    return folded


def hook_grad_scale(param: torch.nn.Parameter) -> Optional[float]:
    """The factor DDP's backward hook applies when it moves ``param.grad`` into ``main_grad``.

    Returns None for a parameter without a folded factor, and None when a producer already wrote
    this backward's gradient scaled (its ``param.grad``, if any, then carries the factor). Consumes
    the producer's ``main_grad_scale_applied`` mark. Raises if a producer wrote ``main_grad``
    (``grad_added_to_main_grad``) without applying the factor.
    """
    scale = getattr(param, MAIN_GRAD_SCALE_ATTR, None)
    if scale is None:
        return None
    if getattr(param, MAIN_GRAD_SCALE_APPLIED_ATTR, False):
        setattr(param, MAIN_GRAD_SCALE_APPLIED_ATTR, False)
        return None
    if getattr(param, "grad_added_to_main_grad", False):
        raise RuntimeError(
            f"MCORE_DDP_SCALE_FOLD=1: a parameter of shape {tuple(param.shape)} had its main_grad "
            f"written by a producer that does not apply {MAIN_GRAD_SCALE_ATTR} (it set "
            f"grad_added_to_main_grad but not {MAIN_GRAD_SCALE_APPLIED_ATTR}); "
            "set MCORE_DDP_SCALE_FOLD=0 for this model"
        )
    return scale


def accumulate_scaled(param: torch.nn.Parameter, accumulate, *operands: torch.Tensor) -> None:
    """Run ``accumulate(*operands)``, which adds a weight gradient linear in each operand into
    ``param.main_grad``, so that the gradient it adds is multiplied by ``param.main_grad_scale``.

    Without a folded factor it only runs ``accumulate``. Otherwise it multiplies the smallest
    operand by the factor: scaling one operand by a power of two scales every product and partial
    sum exactly, so ``main_grad`` gets the bits of accumulating unscaled and scaling afterwards with
    the same kernel. FP16 operands could become subnormal; for them ``main_grad`` is divided by the
    factor before the accumulation and multiplied by it afterwards instead. Marks the factor
    applied.
    """
    scale = getattr(param, MAIN_GRAD_SCALE_ATTR, None)
    if scale is None:
        accumulate(*operands)
        return
    smallest = min(range(len(operands)), key=lambda i: operands[i].numel())
    if operands[smallest].dtype in (torch.bfloat16, torch.float32):
        operands = list(operands)
        operands[smallest] = operands[smallest] * scale
        accumulate(*operands)
    else:
        param.main_grad.mul_(1.0 / scale)
        accumulate(*operands)
        param.main_grad.mul_(scale)
    setattr(param, MAIN_GRAD_SCALE_APPLIED_ATTR, True)
