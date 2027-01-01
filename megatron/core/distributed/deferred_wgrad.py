# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""A parameter's weight-gradient GEMM deferred from its layer's backward to the end of the
backward pass (``TransformerConfig.defer_output_layer_wgrad``).

The GPT output layer's weight gradient (``dY^T @ X`` over the [tokens, vocabulary] logits
gradient) is the first weight gradient of the backward pass and one of its largest GEMMs. Run
there, it only delays the rest of the backward. Deferred to the end of the backward, it overlaps
the gradient reduce-scatters of the last buckets (the first layers' and the embedding's), and
only the output weight's own reduce-scatter remains after it (with
``TransformerConfig.output_layer_own_grad_bucket`` the output weight is alone in its bucket).

Protocol (one ``DeferredWeightGrad`` per parameter, stored as ``param.deferred_wgrad``):

* the layer's backward computes its input gradient as usual and, instead of the weight-gradient
  GEMM, hands a closure that runs exactly that GEMM to :meth:`DeferredWeightGrad.defer` (operands
  and the accumulate/overwrite decision bound at backward time), marks ``main_grad`` as written
  and returns the usual dummy weight gradient;
* ``DistributedDataParallel``'s backward post-hook of the parameter then does its bookkeeping
  but withholds the parameter's "grad ready" (:meth:`withhold_grad_ready`), so the parameter's
  bucket cannot start its reduce-scatter before the GEMM ran;
* the GEMM runs (:meth:`run`) and the withheld "grad ready" is released when every bucket group
  that does not hold a deferred parameter has started its grad reduce (the end of the backward
  pass), else in ``DistributedDataParallel.start_grad_sync`` before the deferred parameters'
  bucket groups start (a backward pass run under ``no_sync``, e.g. a later pipeline stage with
  ``grad_sync_func``), at the latest at the start of ``DistributedDataParallel.finish_grad_sync``
  (first iteration, ``overlap_grad_reduce=False``), or at the next ``defer`` (several
  micro-batches: each runs before the next micro-batch stashes its own).

The same GEMM on the same operands into the same ``main_grad``, only later: bitwise identical
gradients.
"""

import logging
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

DEFERRED_WGRAD_ATTR = "deferred_wgrad"


class DeferredWeightGrad:
    """The deferred weight-gradient GEMM of one parameter.

    Args:
        name: a name for log messages.
    """

    def __init__(self, name: str = "weight"):
        self.name = name
        self._pending: Optional[Callable[[], None]] = None
        self._release: Optional[Callable[[], None]] = None
        self._grad_ready_withheld = False
        # Set by DistributedDataParallel when it owns the parameter: until then the layer runs
        # its GEMM inline (nobody would run a deferred one).
        self.attached = False
        self.stats = {
            "deferred": 0,
            "run_trigger": 0,
            "run_start": 0,
            "run_finish": 0,
            "run_next_defer": 0,
        }

    @property
    def pending(self) -> bool:
        """Whether a deferred GEMM waits to run."""
        return self._pending is not None

    def defer(self, wgrad_fn: Callable[[], None]) -> None:
        """Stash ``wgrad_fn`` (the weight-gradient GEMM into ``main_grad``) to run later. A GEMM
        still pending from an earlier backward pass (another micro-batch) runs first."""
        if self._pending is not None:
            self.run("run_next_defer")
        self._pending = wgrad_fn
        self.stats["deferred"] += 1

    def withhold_grad_ready(self, release: Callable[[], None]) -> None:
        """Called by the DDP backward post-hook while the GEMM is pending: ``release`` (the
        parameter's register_grad_ready) is called right after the GEMM ran."""
        assert self._pending is not None
        self._release = release
        self._grad_ready_withheld = True

    def run(self, reason: str = "run_trigger") -> bool:
        """Run the pending GEMM (on the current stream) and release the withheld grad ready.
        Returns whether a GEMM ran."""
        fn, self._pending = self._pending, None
        if fn is None:
            return False
        fn()
        self.stats[reason] = self.stats.get(reason, 0) + 1
        if self._grad_ready_withheld:
            release, self._release = self._release, None
            self._grad_ready_withheld = False
            release()
        return True

    def drop(self) -> bool:
        """Forget a pending GEMM (zero_grad_buffer after a backward pass whose grads were never
        synchronized). Returns whether one was pending."""
        had = self._pending is not None
        self._pending = None
        self._release = None
        self._grad_ready_withheld = False
        return had


def get_deferred_wgrad(param: torch.nn.Parameter) -> Optional[DeferredWeightGrad]:
    """The parameter's DeferredWeightGrad if it has one and a DDP owns it, else None."""
    deferred = getattr(param, DEFERRED_WGRAD_ATTR, None)
    if deferred is None or not deferred.attached:
        return None
    return deferred
