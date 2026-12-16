# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-weight max|w| computed by the distributed-optimizer step (MCORE_OPTIM_WEIGHT_AMAX=1).

NVFP4 weight quantization needs the per-tensor amax of every bf16 weight each step. Instead of a
separate full read of every weight in the forward pass, the optimizer step (which writes every
element of each DP rank's param shard anyway) emits, for each registered model weight, the max
|w| of the rank's updated shard; one all-reduce(MAX) of the small vector over the distributed
optimizer's data-parallel group then gives every rank the max |w| over the full weight, which is
exactly the amax a full pass over the gathered weight computes (max is order-independent, and the
bf16 magnitude converts exactly to fp32).

The amaxes are kept as int32 ``bf16_magnitude_bits << 16``, i.e. the fp32 bit pattern of |w|max;
for non-negative floats integer order equals float order, so the int32 MAX all-reduce is exact and
``buf.view(torch.float32)`` is the fp32 amax vector.

Consumers call :func:`lookup` with the bf16 weight; it returns a 1-element fp32 view of the
weight's amax slot, or None when the cache is not populated yet (before the first optimizer step),
in which case the consumer must compute the amax itself. Transformer Engine's NVFP4 weight
quantization is such a consumer: the set registers :func:`nvfp4_tensor_producer` with Transformer
Engine, which then quantizes a registered weight with its cached amax
(``nvfp4_2d_quantize_with_amax``, the quantize pass only) instead of computing the amax first. A captured CUDA
graph keeps reading the slot, so the slot must never go stale while a graph may replay: every
optimizer step refreshes it (also on a step whose fast path is unavailable, via a torch fallback),
and model-parameter loads through the optimizer (load_state_dict / reload_model_params) refresh it
from the current shards. Writes to model params that bypass the optimizer (e.g. a direct
module.load_state_dict() without an optimizer reload) must call :func:`refresh_all`.

Default off; unset leaves every code path unchanged.
"""

import logging
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.nvfp4_tensor import (
        register_nvfp4_tensor_producer,
        unregister_nvfp4_tensor_producer,
    )

    HAVE_TE_NVFP4_PRODUCERS = hasattr(tex, "nvfp4_2d_quantize_with_amax")
except ImportError:
    HAVE_TE_NVFP4_PRODUCERS = False

logger = logging.getLogger(__name__)

# (data_ptr, numel, device index) of a registered model weight -> (ParamAmaxSet, slot)
_REGISTRY: Dict[Tuple[int, int, int], Tuple["ParamAmaxSet", int]] = {}
_SETS: List["ParamAmaxSet"] = []


def enabled() -> bool:
    """Whether MCORE_OPTIM_WEIGHT_AMAX=1 (read when a distributed optimizer is built)."""
    return os.environ.get("MCORE_OPTIM_WEIGHT_AMAX", "0") == "1"


def _eligible(p: torch.Tensor) -> bool:
    return p.dtype == torch.bfloat16 and p.dim() >= 2 and p.is_cuda and p.numel() > 0


class ParamAmaxSet:
    """The amax slots of the model weights one distributed optimizer updates.

    Args:
        model_params: every model weight of the optimizer's buffers, in an order identical on all
            ranks of ``group`` (slot i = model_params[i]).
        shard_pairs: (model_param, shard) for the shards this rank's optimizer updates; ``shard``
            is the bf16 view of the model param's buffer that the optimizer writes.
        group: the process group the optimizer shards over.
    """

    def __init__(
        self,
        model_params: Sequence[torch.nn.Parameter],
        shard_pairs: Iterable[Tuple[torch.nn.Parameter, torch.Tensor]],
        group,
    ):
        params = [p for p in model_params if _eligible(p)]
        assert params, "no eligible weights"
        self.device = params[0].device
        self.group = group
        self.slot_of_param = {p: i for i, p in enumerate(params)}
        self.n = len(params)
        self.buf = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self.amax_f32 = self.buf.view(torch.float32)
        self.shards: List[Tuple[torch.Tensor, int]] = []
        self.slot_of_shard: Dict[Tuple[int, int], int] = {}  # (data_ptr, numel) of a shard
        for mp, shard in shard_pairs:
            slot = self.slot_of_param.get(mp)
            if slot is None or shard is None or shard.numel() == 0:
                continue
            assert shard.dtype == torch.bfloat16
            self.shards.append((shard, slot))
            self.slot_of_shard[(shard.data_ptr(), shard.numel())] = slot
        self.covered = set()  # slots written by the fast optimizer kernel this step
        self.ready = False
        # Extensions (e.g. NVFP4 param all-gather): extra int32 slots reduced with the same
        # all-reduce, filled by pre_reduce hooks; post_reduce hooks run after the all-reduce.
        self.n_extra = 0
        self.pre_reduce_hooks = []
        self.post_reduce_hooks = []
        self.steps = 0
        for i, p in enumerate(params):
            _REGISTRY[(p.data_ptr(), p.numel(), p.device.index)] = (self, i)
        _SETS.append(self)

    def reserve_extra(self, n: int) -> int:
        """Append n extra slots before the first optimizer step; returns their offset.

        A model-param load (checkpoint resume) may already have populated the cache through
        :meth:`refresh`. The resized cache is empty, so it is marked not ready: lookups fall
        back until the first optimizer step fills every slot, exactly as on a fresh start."""
        assert self.steps == 0, "reserve_extra after the first optimizer step"
        base = self.n + self.n_extra
        self.n_extra += n
        self.buf = torch.zeros(self.n + self.n_extra, dtype=torch.int32, device=self.device)
        self.amax_f32 = self.buf.view(torch.float32)
        self.ready = False
        return base

    def _reduce(self) -> None:
        for h in self.pre_reduce_hooks:
            h(self)
        torch.distributed.all_reduce(self.buf, op=torch.distributed.ReduceOp.MAX, group=self.group)
        for h in self.post_reduce_hooks:
            h(self)

    # -- optimizer step -----------------------------------------------------------------------
    def begin_step(self) -> None:
        """Before the optimizer updates the shards."""
        self.buf.zero_()
        self.covered = set()

    def finish_step(self) -> None:
        """After the optimizer updated the shards: fill the slots the fast kernel did not cover
        (from the updated shards), then all-reduce(MAX) over the optimizer's DP group."""
        missing = [(s, slot) for s, slot in self.shards if slot not in self.covered]
        if missing:
            self._torch_shard_amax(missing)
        self._reduce()
        self.covered = set()
        self.steps += 1
        if not self.ready:
            self.ready = True
            if torch.distributed.get_rank() == 0:
                logger.info(
                    f"MCORE_OPTIM_WEIGHT_AMAX: {self.n} weight amaxes from the optimizer step "
                    f"({len(self.shards)} local shards, fallback slots this step: {len(missing)})"
                )

    def refresh(self) -> None:
        """Recompute every slot from the current shards (after a model-param load)."""
        self.buf.zero_()
        self._torch_shard_amax(self.shards)
        self._reduce()
        self.ready = True

    def _torch_shard_amax(self, pairs) -> None:
        for shard, slot in pairs:
            m = (shard.detach().view(torch.int16).to(torch.int32) & 0x7FFF).amax() << 16
            torch.maximum(self.buf[slot : slot + 1], m.view(1), out=self.buf[slot : slot + 1])


def lookup(t: torch.Tensor) -> Optional[torch.Tensor]:
    """fp32 [1] view of the cached amax of the registered model weight ``t`` (same storage, same
    numel), or None if ``t`` is not registered or the cache is not populated yet."""
    if not _REGISTRY or not isinstance(t, torch.Tensor) or not t.is_cuda:
        return None
    hit = _REGISTRY.get((t.data_ptr(), t.numel(), t.device.index))
    if hit is None:
        return None
    s, slot = hit
    if not s.ready:
        return None
    return s.amax_f32[slot : slot + 1]


def refresh_all() -> None:
    """Recompute every amax set from its current shards (after a direct model-param write)."""
    for s in _SETS:
        s.refresh()


def nvfp4_tensor_producer(quantizer, tensor, output, noop_flag):
    """Transformer Engine NVFP4 tensor producer: quantize a registered weight with its cached
    amax (bitwise the quantization of the weight); None for any other tensor."""
    amax = lookup(tensor)
    if amax is None or tensor.dtype != torch.bfloat16:
        return None
    return tex.nvfp4_2d_quantize_with_amax(tensor, quantizer, amax, output, noop_flag)


def build_for_distributed_optimizer(opt) -> Optional[ParamAmaxSet]:
    """Create the amax set of a DistributedOptimizer (precision-aware, bf16 shards)."""
    if not enabled() or getattr(opt, "is_stub_optimizer", False):
        return None
    params = []
    for buffer in opt.buffers:
        if buffer.param_dtype != torch.bfloat16:
            continue
        for bucket in buffer.buckets:
            params.extend(bucket.params_list)
    params = [p for p in params if _eligible(p)]
    if not params:
        return None
    pairs = []
    for mg, sg in zip(opt.model_float16_groups, opt.shard_float16_groups):
        for mp, sp in zip(mg, sg):
            if sp is None:
                return None  # quantized params: the optimizer does not write bf16 shards
            pairs.append((mp, sp))
    amax_set = ParamAmaxSet(params, pairs, opt.data_parallel_group)
    if HAVE_TE_NVFP4_PRODUCERS:
        register_nvfp4_tensor_producer(nvfp4_tensor_producer)
    return amax_set
