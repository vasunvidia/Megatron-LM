# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""L2 gradient norm from per-bucket partial sums taken as each grad reduce-scatter finishes.

With ``OptimizerConfig.bucket_grad_norm``, the L2 grad norm is computed in two parts:

* when DDP's ``finish_grad_sync`` has waited on a bucket group's grad reduce-scatter (the gradient
  shard of every bucket in the group is final), the block sums of the norm's tensors that live in
  those bucket shards are computed right away (Transformer Engine
  ``multi_tensor_l2norm_single_launch_partials``) on the current stream, while the remaining
  reduce-scatters are still in flight;
* ``get_grad_norm_fp32`` then only adds the stored block sums
  (``multi_tensor_l2norm_single_launch_finalize``) instead of reading every gradient again.

Every block sum is stored at the slot that the single-launch L2 norm over the whole tensor list
gives it (``multi_tensor_l2norm_single_launch_slots``), and the finalize adds the slots in the
order of that kernel, so the norm is bitwise equal to ``multi_tensor_l2norm_single_launch`` and
``multi_tensor_l2norm`` over the same list, whatever the bucket order.

The stored block sums are used only when every bucket holding a norm tensor finished its grad
reduce since the last zero fill or scaling of the grad buffers (host bookkeeping, also valid when
the work is captured in a CUDA graph: the partials are captured with the reduce-scatter waits);
otherwise the norm is computed from the gradients as before. Requires that the norm's tensors are
views into the reduced bucket shards (e.g. ``use_flat_bucket_adam``, or FP32 grad buffers) and
that nothing writes the reduced gradients between ``finish_grad_sync`` and the norm (refused with
tensor or pipeline parallelism, whose finalize_model_grads all-reduces some gradients after the
reduce-scatter; gradient scaling, e.g. per-token loss, falls back to the full norm).
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .. import parallel_state
from ..utils import log_single_rank

try:
    from transformer_engine.pytorch.optimizers import (
        multi_tensor_l2norm_single_launch_finalize,
        multi_tensor_l2norm_single_launch_partials,
        multi_tensor_l2norm_single_launch_slots,
    )
except ImportError:
    multi_tensor_l2norm_single_launch_slots = None

logger = logging.getLogger(__name__)

_LOG_FIRST_CALLS = 3


def _signature(grads: Sequence[torch.Tensor]) -> Tuple:
    return tuple((g.data_ptr(), g.numel(), g.dtype) for g in grads)


class BucketGradNorm:
    """Block sums of the L2 norm of ``grads`` taken per DDP bucket as its grad reduce finishes.

    Args:
        buffers: the DDP grad buffers (``_ParamAndGradBuffer``) whose bucket shards hold the
            norm's tensors.
        chunk_size: chunk size of the multi-tensor applier the norm uses.
    """

    def __init__(self, buffers: Sequence, chunk_size: int):
        if multi_tensor_l2norm_single_launch_slots is None:
            raise RuntimeError(
                "bucket_grad_norm requires Transformer Engine with "
                "multi_tensor_l2norm_single_launch_slots/_partials/_finalize."
            )
        if parallel_state.model_parallel_is_initialized() and (
            parallel_state.get_tensor_model_parallel_world_size() > 1
            or parallel_state.get_pipeline_model_parallel_world_size() > 1
        ):
            raise NotImplementedError(
                "bucket_grad_norm: with tensor or pipeline parallelism, finalize_model_grads "
                "all-reduces some gradients after their reduce-scatter."
            )
        self.buffers = list(buffers)
        self.chunk_size = chunk_size
        self.signature = None
        self.block_sums = None
        # bucket -> (tensors, block-sum slots) of the norm's tensors in the bucket's shard.
        self.bucket_work: Dict[object, Tuple[List[torch.Tensor], List[int]]] = {}
        self.reduced = set()  # buckets whose partials are stored since the last invalidation
        self.overflow = torch.zeros(1, dtype=torch.int32, device=torch.cuda.current_device())
        self.stats = {"partials": 0, "norms": 0, "fallbacks": 0}
        self._fallback_reasons = set()
        for buffer in self.buffers:
            if self.invalidate not in buffer.pre_reset_hooks:
                buffer.pre_reset_hooks = tuple(buffer.pre_reset_hooks) + (self.invalidate,)
            if self.invalidate not in buffer.pre_scale_hooks:
                buffer.pre_scale_hooks = tuple(buffer.pre_scale_hooks) + (self.invalidate,)

    def _shard_ranges(self):
        """(bucket, start, end) data pointers of the part of every bucket that its grad reduce
        makes final on this rank (the local shard with the distributed optimizer)."""
        ranges = []
        for buffer in self.buffers:
            for bucket in buffer.buckets:
                grad = bucket.grad_data.view(-1)
                if buffer.ddp_config.use_distributed_optimizer:
                    size = grad.numel() // buffer.data_parallel_group.size()
                    grad = grad[buffer.data_parallel_group.rank() * size :][:size]
                start = grad.data_ptr()
                ranges.append((bucket, start, start + grad.numel() * grad.element_size()))
        return ranges

    def _build(self, grads: List[torch.Tensor]) -> Optional[str]:
        """Lay out the block sums of ``grads`` and assign every tensor to its bucket. Returns why
        the layout is unsupported, or None."""
        self.signature = _signature(grads)
        self.bucket_work = {}
        self.reduced = set()
        self.block_sums = None
        if not grads:
            return "no gradients"
        if any(g.dtype != grads[0].dtype for g in grads) or any(
            not g.is_contiguous() or g.numel() == 0 for g in grads
        ):
            return "gradients of several dtypes, non-contiguous or empty"
        ranges = self._shard_ranges()
        owner = []
        for grad in grads:
            start = grad.data_ptr()
            end = start + grad.numel() * grad.element_size()
            bucket = next((b for b, lo, hi in ranges if lo <= start and end <= hi), None)
            if bucket is None:
                return "a norm tensor is not a view into a reduced bucket shard"
            owner.append(bucket)
        first_slot, size = multi_tensor_l2norm_single_launch_slots(self.chunk_size, [grads])
        # Zero once: slots no block owns stay zero, the others are overwritten by every partial.
        self.block_sums = torch.zeros(size, dtype=torch.float32, device=grads[0].device)
        for grad, slot, bucket in zip(grads, first_slot, owner):
            tensors, slots = self.bucket_work.setdefault(bucket, ([], []))
            tensors.append(grad)
            slots.append(slot)
        for bucket in self.bucket_work:
            if self.on_bucket_reduced not in bucket.post_grad_reduce_hooks:
                bucket.post_grad_reduce_hooks = tuple(bucket.post_grad_reduce_hooks) + (
                    self.on_bucket_reduced,
                )
        log_single_rank(
            logger,
            logging.INFO,
            f"bucket_grad_norm: {len(grads)} norm tensors in {len(self.bucket_work)} buckets, "
            f"{size} block-sum slots; partials are taken as each bucket's grad reduce finishes.",
        )
        return None

    def invalidate(self, *unused) -> None:
        """The gradients changed after their reduce (zero fill, scaling): drop the partials."""
        self.reduced = set()

    def on_bucket_reduced(self, bucket) -> None:
        """DDP hook: ``bucket``'s grad reduce finished (current stream ordered after it)."""
        work = self.bucket_work.get(bucket)
        if work is None:
            return
        if bucket in self.reduced:  # a new round of grad reduces
            self.reduced = set()
        tensors, slots = work
        multi_tensor_l2norm_single_launch_partials(
            self.chunk_size, self.overflow, [tensors], self.block_sums, slots
        )
        self.reduced.add(bucket)
        self.stats["partials"] += 1

    def _fallback(self, reason: str) -> None:
        self.stats["fallbacks"] += 1
        if reason not in self._fallback_reasons:
            self._fallback_reasons.add(reason)
            log_single_rank(
                logger,
                logging.WARNING,
                f"bucket_grad_norm: the grad norm is computed from the gradients ({reason}).",
            )

    def try_norm(self, grads: List[torch.Tensor]) -> Optional[torch.Tensor]:
        """L2 norm of ``grads`` (FP32 [1]) from the stored block sums, or None if they do not
        hold the norm of the current gradients (the caller then computes it as before)."""
        if _signature(grads) != self.signature:
            reason = self._build(grads)
            self._fallback(reason or "first norm or new tensor list")
            return None
        if not self.bucket_work:
            self._fallback("unsupported tensor list")
            return None
        if len(self.reduced) != len(self.bucket_work):
            self._fallback(
                f"{len(self.bucket_work) - len(self.reduced)} of {len(self.bucket_work)} buckets "
                "have no partials since the last grad reduce, zero fill or scaling"
            )
            return None
        self.stats["norms"] += 1
        if self.stats["norms"] <= _LOG_FIRST_CALLS:
            log_single_rank(
                logger,
                logging.INFO,
                f"bucket_grad_norm: grad norm from per-bucket partials (norm call "
                f"{self.stats['norms']}, captured={torch.cuda.is_current_stream_capturing()}, "
                f"{len(self.bucket_work)} buckets, stats {self.stats}).",
            )
        return multi_tensor_l2norm_single_launch_finalize(self.block_sums)


def get_bucket_grad_norm(owner, buffers: Sequence, chunk_size: int) -> Optional[BucketGradNorm]:
    """The BucketGradNorm of the optimizer ``owner`` (created on first use) if its config enables
    ``bucket_grad_norm``, else None."""
    if not getattr(getattr(owner, "config", None), "bucket_grad_norm", False):
        return None
    helper = getattr(owner, "_bucket_grad_norm", None)
    if helper is None:
        helper = BucketGradNorm(buffers, chunk_size)
        owner._bucket_grad_norm = helper
    return helper
