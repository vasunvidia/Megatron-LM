# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Pre-MLP RMSNorm whose backward does more than the normalization backward.

In a pre-norm block ``h = residual + linear_proj(attn)``, ``y = rmsnorm(h)``, the gradient of
``h`` is the gradient that ``linear_proj``'s backward quantizes to MXFP8 for its dgrad and
wgrad GEMMs, and for a MoE MLP ``y`` feeds both the router and the experts, whose two input
gradients autograd adds before the normalization backward. With Transformer Engine's fused
single-sweep backward (``tex.rmsnorm_bwd_fused``) one kernel

* sums the router's and the experts' gradients of ``y`` (``fused_pre_mlp_norm_router_grad``;
  the forward returns ``y`` twice, the second for the router),
* adds the residual gradient (as ``fused_residual_rmsnorm``), and
* also writes ``dh`` quantized to MXFP8 with ``linear_proj``'s own grad-output quantizer
  (``fused_pre_mlp_norm_proj_grad``). The attention bias-dropout-add backward
  (:class:`AttnBdaWithProjGrad`) hands that tensor to ``linear_proj`` instead of the BF16
  ``dh``; Transformer Engine's ``grad_output_preprocess`` uses a quantized gradient as is.

The two autograd nodes share a :class:`ProjGradHandoff` created in the layer's forward and
held by both contexts. The results are bitwise those of the unfused path with the single-sweep
backward (``NVTE_RMSNORM_BWD_SINGLE_SWEEP=1``); the forward is TE's ``rmsnorm_fwd``, as in the
``te.ops`` RMSNorm.
"""

from typing import Optional

import torch

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import TE_DType

    HAVE_TE_FUSED_NORM_BWD = hasattr(tex, "rmsnorm_bwd_fused")
except ImportError:  # pragma: no cover
    tex = None
    TE_DType = None
    HAVE_TE_FUSED_NORM_BWD = False


class ProjGradHandoff:
    """Per-forward link between the pre-MLP RMSNorm backward (producer) and the attention
    bias-dropout-add backward (consumer) of one layer and micro-batch.

    ``quantizer`` is a copy of ``linear_proj``'s grad-output quantizer (``internal=False``, so
    the quantized gradient is a ``torch.Tensor`` that can travel through autograd). The norm
    backward stores ``dh`` and its MXFP8 copy; the bias-dropout-add backward takes the copy only
    for that very ``dh`` tensor, and otherwise falls back to the BF16 gradient.
    """

    __slots__ = ("quantizer", "bda_output", "_grad", "_quantized")

    def __init__(self, quantizer):
        self.quantizer = quantizer
        self.bda_output = None
        self._grad = None
        self._quantized = None

    def put(self, grad: torch.Tensor, quantized) -> None:
        """Store the BF16 gradient of the norm input and its quantized copy."""
        self._grad, self._quantized = grad, quantized

    def take(self, grad: torch.Tensor):
        """The quantized copy of ``grad`` (None if there is none for this tensor). One use."""
        src, quantized = self._grad, self._quantized
        self._grad = self._quantized = None
        if src is None or quantized is None:
            return None
        if grad is src or (
            grad.data_ptr() == src.data_ptr()
            and grad.shape == src.shape
            and grad.stride() == src.stride()
            and grad.dtype == src.dtype
        ):
            return quantized
        return None


class AttnBdaWithProjGrad(torch.autograd.Function):
    """``residual + x`` (the attention bias-dropout-add without bias and dropout); the backward
    gives ``x`` (linear_proj's output) the MXFP8 gradient from the handoff when there is one."""

    @staticmethod
    def forward(ctx, x, residual, handoff):  # pylint: disable=arguments-differ
        ctx.handoff = handoff
        return residual + x

    @staticmethod
    def backward(ctx, d_out):  # pylint: disable=arguments-differ
        quantized = ctx.handoff.take(d_out)
        ctx.handoff = None
        return (quantized if quantized is not None else d_out), d_out, None


class PreMlpRMSNormFusedGrad(torch.autograd.Function):
    """RMSNorm forward (TE ``rmsnorm_fwd``) returning ``(y, [y_router,] residual)``; the
    residual is a view of the input, so its gradient arrives in this backward too."""

    @staticmethod
    def forward(
        ctx, hidden, weight, eps, zero_centered_gamma, sm_margins, split_router, handoff
    ):  # pylint: disable=arguments-differ
        n = weight.numel()
        x = hidden.contiguous().view(-1, n)
        y, _, rsigma = tex.rmsnorm_fwd(
            x,
            weight.view(n),
            eps,
            None,
            None,
            TE_DType[hidden.dtype],
            sm_margins[0],
            zero_centered_gamma,
        )
        ctx.save_for_backward(x, rsigma, weight)
        ctx.zero_centered_gamma = zero_centered_gamma
        ctx.sm_margin_bwd = sm_margins[1]
        ctx.split_router = split_router
        ctx.handoff = handoff
        ctx.shape = hidden.shape
        ctx.set_materialize_grads(False)
        y = y.view(hidden.shape)
        residual = hidden.view_as(hidden)
        if split_router:
            return y, y.view_as(y), residual
        return y, residual

    @staticmethod
    def backward(ctx, *grads):  # pylint: disable=arguments-differ
        x, rsigma, weight = ctx.saved_tensors
        n = x.shape[-1]
        if ctx.split_router:
            dy, dy_router, dres = grads
        else:
            (dy, dres), dy_router = grads, None
        # Every tensor in the layer's shape: TE shapes dx and its MXFP8 copy like x, and the
        # MXFP8 copy becomes linear_proj's output gradient.
        shape = ctx.shape
        x = x.view(shape)
        shaped = lambda t: None if t is None else t.contiguous().view(shape)  # noqa: E731
        dz, dz2, add = shaped(dy), shaped(dy_router), shaped(dres)
        if dz is None:
            dz, dz2 = dz2, None
        if dz is None:
            dz = torch.zeros_like(x)
        handoff = ctx.handoff
        ctx.handoff = None
        quantizer = handoff.quantizer if handoff is not None else None
        zcg = ctx.zero_centered_gamma
        w = weight.view(n)
        quantized = None
        if tex.rmsnorm_bwd_fused_supported(dz, dz2, x, add, rsigma, w, zcg):
            dx, dgamma, quantized = tex.rmsnorm_bwd_fused(
                dz, dz2, x, add, rsigma, w, zcg, quantizer
            )
        else:
            # The unfused sequence (what autograd and te.ops would run).
            if dz2 is not None:
                dz = dz + dz2
            if add is not None:
                dx, dgamma = tex.rmsnorm_bwd_add(dz, x, add, rsigma, w, ctx.sm_margin_bwd, zcg)
            else:
                dx, dgamma = tex.rmsnorm_bwd(dz, x, rsigma, w, ctx.sm_margin_bwd, zcg)
        dx = dx.view(shape)
        if handoff is not None:
            handoff.put(dx, quantized)
        return dx, dgamma.view(weight.shape), None, None, None, None, None


def pre_mlp_rmsnorm_fused_grad(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered_gamma: bool,
    sm_margins: tuple,
    split_router: bool,
    handoff: Optional[ProjGradHandoff],
):
    """Apply :class:`PreMlpRMSNormFusedGrad`: ``(y, y_router or None, residual)``."""
    out = PreMlpRMSNormFusedGrad.apply(
        hidden, weight, eps, zero_centered_gamma, sm_margins, split_router, handoff
    )
    if split_router:
        return out
    return out[0], None, out[1]
