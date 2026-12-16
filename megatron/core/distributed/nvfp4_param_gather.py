# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NVFP4 parameter all-gather for the distributed optimizer (MCORE_NVFP4_PARAM_GATHER=1).

With the distributed optimizer every data-parallel rank updates one shard of each DDP bucket, the
bf16 bucket is all-gathered before the next forward, and every rank then quantizes every NVFP4
weight (2D 16x16 block scaling) of the full model. With this option, for the buckets that hold
only NVFP4-quantized linear weights and small bf16 params (e.g. norm weights), each rank instead
quantizes the weight elements of its own shard right after the optimizer step, and the bucket
all-gather moves NVFP4 data and block scales (plus the small bf16 params as a sideband) instead of
bf16, about 3.5x fewer bytes. Transformer Engine then expands each gathered weight into its NVFP4
tensor layout instead of quantizing the bf16 weight. The quantized bytes are identical:

* the per-tensor amax is the all-reduced max|w| of the optimizer step
  (:mod:`megatron.core.optimizer.param_amax`, MCORE_OPTIM_WEIGHT_AMAX=1);
* a 16x16 block is quantized from its own 256 values; a block row group cut by a shard boundary
  takes its block amaxes from partial maxima of the two ranks, reduced in the same all-reduce, so
  each rank quantizes its part of a cut block with the same scale;
* the arithmetic is Transformer Engine's 2D quantization (``nvfp4_2d_shard_pack``).

Chunk of rank k in a bucket's gathered buffer: [fp4 data of shard k in element order | e4m3 scales
of the row groups whose first element shard k holds | bf16 sideband of the shard's other
elements], padded to the largest rank.

The bf16 sideband is copied into the param buffer when the bucket's all-gather is waited on, and a
gathered weight is expanded only after its bucket's all-gather is waited on
(:func:`megatron.core.utils.ensure_params_ready`), also when the weight or a norm weight is read
ahead of its module's forward pre-hook.

Limitation: in these buckets the bf16 weights are current only within each rank's own shard.
Nothing in a training step reads them (the forward expands the gathered NVFP4 weights, the
backward uses the quantized weights, the optimizer updates the shard), but a params norm, a
weight checksum or a checkpoint save of the bf16 weights would read stale data on non-owner
ranks. Needs the distributed optimizer with bf16 params, MCORE_OPTIM_WEIGHT_AMAX=1 and data
parallelism only within the bucket groups (no param buffer offload).
"""

import logging
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..optimizer import param_amax
from ..utils import ensure_params_ready

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.nvfp4_tensor import (
        register_nvfp4_tensor_producer,
        unregister_nvfp4_tensor_producer,
    )

    HAVE_TE_NVFP4_SHARD = hasattr(tex, "nvfp4_2d_shard_pack")
except ImportError:
    HAVE_TE_NVFP4_SHARD = False

logger = logging.getLogger(__name__)

#: Names of the linear weights that Transformer Engine quantizes to NVFP4 in a GPT layer.
DEFAULT_WEIGHT_NAMES = (
    "linear_qkv.weight",
    "linear_proj.weight",
    "linear_fc1.weight",
    "linear_fc2.weight",
)
# A bucket holding a larger non-NVFP4 param stays a bf16 bucket.
_SIDEBAND_MAX_NUMEL = 1 << 20

# struct layouts of NVTENVFP4ShardPackItem and NVTENVFP4ShardPartialEntry
_PACK_ITEM_FORMAT = "<QQqqqqqiiiiiiii"
_PARTIAL_ENTRY_FORMAT = "<Qqqii"

_WEIGHTS: Dict[Tuple[int, int, int], "_Weight"] = {}
_STATES: List["_OptimizerState"] = []


def enabled() -> bool:
    """Whether MCORE_NVFP4_PARAM_GATHER=1."""
    return os.environ.get("MCORE_NVFP4_PARAM_GATHER", "0") == "1"


def _round16(x: int) -> int:
    return (x + 15) // 16 * 16


class _Weight:
    """Where one NVFP4-gathered weight lives in its bucket's gathered buffer."""

    __slots__ = (
        "param",
        "name",
        "hook",
        "param_start",
        "rows",
        "cols",
        "scale_base",
        "amax",
        "used",
    )


def lookup(tensor: torch.Tensor) -> Optional[_Weight]:
    """The gathered-weight record of ``tensor`` (same storage and numel), or None."""
    if not _WEIGHTS or not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return None
    return _WEIGHTS.get((tensor.data_ptr(), tensor.numel(), tensor.device.index))


def nvfp4_tensor_producer(quantizer, tensor, output, noop_flag):
    """Transformer Engine NVFP4 tensor producer: expand an NVFP4-gathered weight (after its
    bucket's all-gather) instead of quantizing its (stale on non-owner ranks) bf16 copy."""
    w = lookup(tensor)
    if w is None:
        return None
    ensure_params_ready([w.param])
    h = w.hook
    out = tex.nvfp4_2d_shard_unpack(
        h.gathered,
        h.chunk,
        h.shard,
        w.param_start,
        w.scale_base,
        w.amax,
        w.rows,
        w.cols,
        quantizer,
        output,
        noop_flag,
    )
    w.used = True
    return out


class _BucketGatherHook:
    """``param_gather_hook`` of a bucket: all-gather the bucket's NVFP4 chunks instead of bf16."""

    def __init__(self, bucket, group):
        self.bucket = bucket
        self.group = group
        self.dp, self.rank = group.size(), group.rank()
        n = bucket.param_data.numel()
        assert n % self.dp == 0
        self.shard = n // self.dp
        assert self.shard % 16 == 0, "shard boundaries must be 16-element aligned"
        self.gathered = None
        self.chunk = 0
        self.side_src = None  # bf16 indices into gathered (other ranks' sideband)
        self.side_dst = None  # element indices into bucket.param_data
        self.side_tmp = None

    def gather_buffers(self):
        """(output, input) of the bucket's all-gather."""
        own = self.gathered[self.rank * self.chunk : (self.rank + 1) * self.chunk]
        return self.gathered, own

    def post_gather(self):
        """Copy the other ranks' bf16 sideband into the bucket's param buffer."""
        if self.side_src is not None:
            torch.index_select(
                self.gathered.view(torch.bfloat16), 0, self.side_src, out=self.side_tmp
            )
            self.bucket.param_data.index_copy_(0, self.side_dst, self.side_tmp)


def _bucket_layout(bucket, names, dp, weight_names):
    """Layout of a bucket's chunks, or None if the bucket stays a bf16 bucket."""
    n = bucket.param_data.numel()
    if n % dp:
        return None
    shard = n // dp
    if shard % 16:
        return None
    weights, side_params = [], []
    for p in bucket.params_list:
        start, end = bucket.param_to_index[p]
        name = names.get(p, "")
        if (
            p.dtype == torch.bfloat16
            and p.dim() == 2
            and name.endswith(weight_names)
            and p.shape[0] % 128 == 0
            and p.shape[1] % 128 == 0
            and start % 64 == 0
        ):
            weights.append(
                dict(param=p, start=start, n=end - start, rows=p.shape[0], cols=p.shape[1])
            )
        elif p.numel() > _SIDEBAND_MAX_NUMEL:
            return None
        else:
            side_params.append((start, end))
    if not weights:
        return None
    cuts = {}
    for d in weights:
        rgsz = 16 * d["cols"]
        d["own"] = [
            (
                min(max(k * shard - d["start"], 0), d["n"]),
                min(max((k + 1) * shard - d["start"], 0), d["n"]),
            )
            for k in range(dp)
        ]
        for k in range(1, dp):
            b = k * shard
            if d["start"] < b < d["start"] + d["n"] and (b - d["start"]) % rgsz:
                cuts[b] = dict(param=d["param"], cols=d["cols"])
        for k in range(dp):  # a row group may be cut by at most one shard boundary
            lo, hi = d["own"][k]
            if (
                hi > lo
                and lo % rgsz
                and hi % rgsz
                and hi < d["n"]
                and lo // rgsz == (hi - 1) // rgsz
            ):
                return None
    scale_total = [0] * dp
    for d in weights:
        rgsz = 16 * d["cols"]
        d["scale_offset"] = [0] * dp
        for k in range(dp):
            lo, hi = d["own"][k]
            cnt = (-(-hi // rgsz) - -(-lo // rgsz)) if hi > lo else 0
            d["scale_offset"][k] = scale_total[k]
            scale_total[k] += cnt * (d["cols"] // 16)
    side = [[] for _ in range(dp)]
    for start, end in side_params:
        for e in range(start, end):
            side[e // shard].append(e)
    data_bytes = _round16(shard // 2)
    scale_bytes = _round16(max(scale_total))
    side_bytes = _round16(2 * max(len(s) for s in side))
    return dict(
        weights=weights,
        cuts=cuts,
        side=side,
        data_bytes=data_bytes,
        scale_bytes=scale_bytes,
        chunk=data_bytes + scale_bytes + side_bytes,
    )


def _pack(fmt: str, entries: Sequence[tuple], device) -> torch.Tensor:
    raw = b"".join(struct.pack(fmt, *e) for e in entries)
    if not raw:
        return torch.empty(0, dtype=torch.uint8, device=device)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


class _OptimizerState:
    """The NVFP4-gathered buckets of one distributed optimizer."""

    _pools: list = []

    def __init__(self, opt, amax_set, names, weight_names):
        self.opt, self.amax_set = opt, amax_set
        group = amax_set.group
        self.group = group
        dp, rank = group.size(), group.rank()
        layouts = []
        n_cut_slots = 0
        n_skipped = 0
        for buffer in opt.buffers:
            if buffer.param_dtype != torch.bfloat16:
                continue
            for bucket in buffer.buckets:
                lay = _bucket_layout(bucket, names, dp, weight_names)
                if lay is None:
                    n_skipped += 1
                    continue
                for cut in lay["cuts"].values():
                    cut["slot"] = n_cut_slots
                    n_cut_slots += cut["cols"] // 16
                layouts.append((buffer, bucket, lay))
        if not layouts:
            raise RuntimeError(
                "MCORE_NVFP4_PARAM_GATHER=1: no bucket holds only NVFP4 weights and small params"
            )
        base = amax_set.reserve_extra(n_cut_slots) if n_cut_slots else 0
        device = amax_set.device
        total = 0
        for _, _, lay in layouts:
            total = _round16(total) + dp * lay["chunk"]
        self.gathered = self._alloc_gathered(max(total, 16), opt, group, device)
        off = 0
        partial, items = [], []
        side_by_buffer = {}
        unit = 0
        hooks = []
        for buffer, bucket, lay in layouts:
            off = _round16(off)
            h = _BucketGatherHook(bucket, group)
            h.chunk = lay["chunk"]
            h.gathered = self.gathered[off : off + dp * h.chunk]
            shard, chunk, data_bytes = h.shard, h.chunk, lay["data_bytes"]
            my_chunk_ptr = h.gathered.data_ptr() + rank * chunk
            for d in lay["weights"]:
                p, start, n, cols = d["param"], d["start"], d["n"], d["cols"]
                rgsz = 16 * cols
                slot = amax_set.slot_of_param[p]
                w = _Weight()
                w.param, w.name, w.hook = p, names.get(p, "?"), h
                w.param_start, w.rows, w.cols = start, d["rows"], cols
                w.scale_base = [0] * dp
                for k in range(dp):
                    lo, hi = d["own"][k]
                    if hi > lo:
                        w.scale_base[k] = (
                            data_bytes + d["scale_offset"][k] - -(-lo // rgsz) * (cols // 16)
                        )
                w.amax = amax_set.buf[slot : slot + 1]
                w.used = False
                _WEIGHTS[(p.data_ptr(), p.numel(), p.device.index)] = w
                lo, hi = d["own"][rank]
                if hi <= lo:
                    continue
                rg_first, rg_last = lo // rgsz, (hi - 1) // rgsz
                rg_own_lo, rg_own_hi = -(-lo // rgsz), -(-hi // rgsz)
                cut_lo = lay["cuts"].get(rank * shard)
                cut_hi = lay["cuts"].get((rank + 1) * shard)
                cut_lo_slot = (
                    base + cut_lo["slot"] if cut_lo is not None and cut_lo["param"] is p else -1
                )
                cut_hi_slot = (
                    base + cut_hi["slot"] if cut_hi is not None and cut_hi["param"] is p else -1
                )
                assert (cut_lo_slot >= 0) == (lo % rgsz != 0), (lo, rgsz)
                assert (cut_hi_slot >= 0) == (hi % rgsz != 0 and hi < n), (hi, rgsz, n)
                items.append(
                    (
                        p.data_ptr(),
                        my_chunk_ptr,
                        lo,
                        hi,
                        start - rank * shard,
                        data_bytes + d["scale_offset"][rank],
                        unit,
                        cols,
                        rg_first,
                        rg_own_lo,
                        rg_own_hi,
                        slot,
                        cut_lo_slot,
                        cut_hi_slot,
                        rg_last,
                    )
                )
                unit += (rg_last - rg_first + 1) * (cols // 128)
                for rg, cut_slot in ((rg_first, cut_lo_slot), (rg_last, cut_hi_slot)):
                    if cut_slot >= 0:
                        partial.append(
                            (
                                p.data_ptr() + rg * rgsz * 2,
                                max(lo - rg * rgsz, 0),
                                min(hi - rg * rgsz, rgsz),
                                cols,
                                cut_slot,
                            )
                        )
            # bf16 sideband: own elements -> my chunk after the step; the other ranks' elements
            # -> bucket.param_data after the all-gather.
            side_pos0 = (data_bytes + lay["scale_bytes"]) // 2  # bf16 index within a chunk
            src, dst = [], []
            for k in range(dp):
                idx = lay["side"][k]
                if not idx:
                    continue
                pos = [(k * chunk) // 2 + side_pos0 + t for t in range(len(idx))]
                if k == rank:
                    entry = side_by_buffer.setdefault(id(buffer), (buffer, [], []))
                    entry[1].extend(bucket.offset + i for i in idx)
                    entry[2].extend(
                        (off + rank * chunk) // 2 + side_pos0 + t for t in range(len(idx))
                    )
                else:
                    src.extend(pos)
                    dst.extend(idx)
            if src:
                h.side_src = torch.tensor(src, dtype=torch.int64, device=device)
                h.side_dst = torch.tensor(dst, dtype=torch.int64, device=device)
                h.side_tmp = torch.empty(len(src), dtype=torch.bfloat16, device=device)
            bucket.param_gather_hook = h
            hooks.append(h)
            off += dp * chunk
        assert struct.calcsize(_PACK_ITEM_FORMAT) == tex.nvfp4_2d_shard_pack_item_size()
        assert struct.calcsize(_PARTIAL_ENTRY_FORMAT) == tex.nvfp4_2d_shard_partial_entry_size()
        self.hooks = hooks
        self.num_units = unit
        self.items = _pack(_PACK_ITEM_FORMAT, items, device)
        self.partial = _pack(_PARTIAL_ENTRY_FORMAT, partial, device)
        # Own sideband: one index_select + index_copy per param buffer.
        self.side = []
        for buffer, s_idx, d_idx in side_by_buffer.values():
            s_t = torch.tensor(s_idx, dtype=torch.int64, device=device)
            d_t = torch.tensor(d_idx, dtype=torch.int64, device=device)
            tmp = torch.empty(s_t.numel(), dtype=torch.bfloat16, device=device)
            self.side.append((buffer.param_data.view(-1), s_t, d_t, tmp))
        amax_set.pre_reduce_hooks.append(self._pre_reduce)
        amax_set.post_reduce_hooks.append(self._post_reduce)
        self.checked = False
        nbytes = sum(dp * h.chunk for h in hooks)
        bf16 = sum(h.bucket.param_data.numel() * 2 for h in hooks)
        if torch.distributed.get_rank() == 0:
            logger.info(
                f"MCORE_NVFP4_PARAM_GATHER: {len(hooks)} NVFP4 buckets ({n_skipped} bf16 buckets), "
                f"{len(_WEIGHTS)} weights, {n_cut_slots} cut-block amax slots, all-gather "
                f"{nbytes / 2**20:.0f} MiB instead of {bf16 / 2**20:.0f} MiB per step"
            )

    @classmethod
    def _alloc_gathered(cls, nbytes, opt, group, device):
        """From an NCCL-registered memory pool when the DDP buffers use NCCL user buffers, as
        the bf16 param buffers, so the all-gather can use the registered-buffer kernels."""
        buf0 = opt.buffers[0]
        if getattr(buf0, "nccl_ub", False):
            from .. import nccl_allocator

            symmetric = not getattr(buf0.ddp_config, "disable_symmetric_registration", False)
            pool = nccl_allocator.create_nccl_mem_pool(symmetric=symmetric)
            with nccl_allocator.nccl_mem(pool, group=group, symmetric=symmetric):
                gathered = torch.zeros(nbytes, dtype=torch.uint8, device=device)
            cls._pools.append(pool)
            return gathered
        return torch.zeros(nbytes, dtype=torch.uint8, device=device)

    # Hooks of param_amax.ParamAmaxSet around its MAX all-reduce
    def _pre_reduce(self, amax_set):
        tex.nvfp4_2d_shard_partial_amax(self.partial, amax_set.buf)

    def _post_reduce(self, amax_set):
        tex.nvfp4_2d_shard_pack(self.items, self.num_units, amax_set.buf)
        flat_gathered = self.gathered.view(torch.bfloat16)
        for flat, s_idx, d_idx, tmp in self.side:
            torch.index_select(flat, 0, s_idx, out=tmp)
            flat_gathered.index_copy_(0, d_idx, tmp)
        if not self.checked and amax_set.steps >= 1:
            # After the first optimizer step every NVFP4-gathered weight must have been expanded
            # by the forward (a weight quantized from its bf16 copy would be stale on non-owners).
            self.checked = True
            missing = [w.name for w in _WEIGHTS.values() if w.hook in self.hooks and not w.used]
            if missing:
                raise RuntimeError(
                    f"MCORE_NVFP4_PARAM_GATHER: {len(missing)} NVFP4-gathered weights were not "
                    f"expanded by Transformer Engine in the forward, e.g. {missing[:4]}"
                )

    def initial_sync(self):
        """Fill every rank's chunks from the current shards and gather them."""
        self.amax_set.refresh()  # amaxes + cut-block amaxes + pack of the current shards
        for h in self.hooks:
            out, own = h.gather_buffers()
            torch.distributed.all_gather_into_tensor(out, own, group=self.group)
            h.post_gather()


def enable_nvfp4_param_gather(
    model_chunks, optimizer, weight_names: Sequence[str] = DEFAULT_WEIGHT_NAMES
) -> bool:
    """Switch the eligible DDP buckets to the NVFP4 parameter all-gather.

    No-op unless MCORE_NVFP4_PARAM_GATHER=1. Call once on every rank, after the model chunks
    (DistributedDataParallel) and the optimizer are built and before the first forward. Needs
    MCORE_OPTIM_WEIGHT_AMAX=1. ``weight_names`` are the name suffixes of the weights that
    Transformer Engine quantizes to NVFP4 with 2D block scaling.

    Returns whether any bucket was switched.
    """
    if not enabled():
        return False
    if _STATES:
        return True
    if not HAVE_TE_NVFP4_SHARD:
        raise RuntimeError(
            "MCORE_NVFP4_PARAM_GATHER=1 needs Transformer Engine with nvfp4_2d_shard_*"
        )
    if not param_amax.enabled():
        raise RuntimeError("MCORE_NVFP4_PARAM_GATHER=1 needs MCORE_OPTIM_WEIGHT_AMAX=1")
    names = {}
    for chunk in model_chunks:
        for n, p in chunk.named_parameters():
            names[p] = n
    opts = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    for opt in opts:
        amax_set = getattr(opt, "_param_amax", None)
        if amax_set is not None:
            _STATES.append(_OptimizerState(opt, amax_set, names, tuple(weight_names)))
    if not _STATES:
        raise RuntimeError(
            "MCORE_NVFP4_PARAM_GATHER=1: no distributed optimizer with weight amaxes "
            "(MCORE_OPTIM_WEIGHT_AMAX=1)"
        )
    # Expansion before the amax producer: a gathered weight's bf16 copy is stale.
    unregister_nvfp4_tensor_producer(param_amax.nvfp4_tensor_producer)
    register_nvfp4_tensor_producer(nvfp4_tensor_producer)
    register_nvfp4_tensor_producer(param_amax.nvfp4_tensor_producer)
    for st in _STATES:
        st.initial_sync()
    return True
