# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Owner-side MXFP8 weight quantization and MXFP8 parameter all-gather for the distributed optimizer.

With ``DistributedDataParallelConfig.owner_mxfp8_param_gather`` the weights that Transformer Engine
quantizes to MXFP8 in the forward pass (selected by ``owner_mxfp8_param_name_patterns``) become MXFP8
parameters whose bytes live in the DDP buffers:

* The model is built in BF16 as usual. When DDP is constructed, each selected BF16 parameter is
  replaced by an MXFP8 parameter (``MXFP8Tensor`` for a plain weight, an MXFP8 ``GroupedTensor``
  for a single grouped expert weight). The buffer layout is exactly the one without the flag (same
  buckets, same shards, same reduce-scatter, same grad-norm order). In a buffer with such
  parameters, ``param_data`` aliases ``grad_data``: the optimizer writes the BF16 values of its
  shard in place of the grads it consumed (flat Adam reads and writes each element in one thread;
  the default path copies the grads to FP32 first), and the owner quantize reads them there. The
  BF16 parameters of such a buffer (biases, norms, embeddings, ...) get their own storage.
* The MXFP8 row-wise and column-wise data of every parameter are views into two uint8 planes per
  buffer, with the element layout of ``param_data``. The E8M0 scales of a parameter are compact
  TE scale tensors (for a grouped weight the layout of the stacked (E*M, K) matrix that
  ``tex.group_quantize`` writes); for the all-gather they are staged in two scale planes per buffer
  with one byte per 16 elements of ``param_data``: the scale of the row-wise block that starts at
  element i sits at byte i/16 of the row-wise scale plane, the scale of column-block (band b,
  column c) at byte (start + 32 b K + 32 c)/16 of the column-wise scale plane, i.e. inside the
  shard of the rank that owns that block's first element (or, for a band, an element of it).
* After the optimizer step each rank quantizes only its own shard of ``param_data``: the
  128-row-aligned interior of every parameter fragment directly into the planes, and the (at most
  two) partially owned 128-row tiles from a tile copy whose straddling 32-row bands are completed
  by one small exchange of BF16 values (all_reduce(SUM) over the bytes of the straddling bands, each
  byte written by exactly one rank). Every byte is produced by the same kernel the forward pass
  uses without the flag (``tex.group_quantize`` for grouped weights, ``tex.quantize`` for plain
  weights), from the same BF16 values, so data and scales are bitwise identical, including the
  encoding of -0.0.
* The parameter all-gather moves the two data planes (2 x 1 byte per element, the bytes of the BF16
  all-gather) and the two scale planes (2 x 1/16 byte per element), all with equal per-rank segments
  (plain all_gather_into_tensor, like the BF16 one); the scales are then copied from the planes into
  the parameters' compact scale tensors.
* BF16 parameters of these buffers travel in the same planes as their low and high bytes and are
  reassembled into their storage after the all-gather.

The forward and backward passes then use the MXFP8 parameters directly (no per-rank weight
quantization; evaluation needs none either).
"""

import fnmatch
import logging
import math
from typing import Callable, Dict, List, Optional, Tuple

import torch

from ..utils import log_single_rank

logger = logging.getLogger(__name__)

try:
    import transformer_engine_torch as tex

    try:
        from transformer_engine.pytorch import DType
    except ImportError:  # TE before the DType enum moved out of transformer_engine_torch
        DType = tex.DType
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
    from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (
        GroupedTensorStorage,
    )
    from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage

    HAVE_TE = True
except ImportError:  # pragma: no cover
    HAVE_TE = False

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

if HAVE_TRITON:

    @triton.jit
    def _scale_plane_kernel(
        plane_ptr,
        compact_ptr,
        rows,
        cols,
        plane_pitch,
        compact_pitch,
        TO_PLANE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # plane_ptr: int16 view of the scale plane (the scale is the low byte of its pair).
        r = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)[:, None]).to(tl.int64)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
        mask = (r < rows) & (c < cols)
        if TO_PLANE:
            v = tl.load(compact_ptr + r * compact_pitch + c, mask=mask).to(tl.int16)
            tl.store(plane_ptr + r * plane_pitch + c, v, mask=mask)
        else:
            v = tl.load(plane_ptr + r * plane_pitch + c, mask=mask)
            tl.store(compact_ptr + r * compact_pitch + c, (v & 0xFF).to(tl.uint8), mask=mask)

    @triton.jit
    def _bf16_planes_flat_kernel(
        lo_ptr, hi_ptr, bf16_ptr, n, TO_PLANES: tl.constexpr, BLOCK: tl.constexpr
    ):
        # One contiguous range (bases passed as slices): ~3x the bandwidth of the table kernel.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = i < n
        if TO_PLANES:
            v = tl.load(bf16_ptr + i, mask=mask).to(tl.int32)
            tl.store(lo_ptr + i, (v & 0xFF).to(tl.uint8), mask=mask)
            tl.store(hi_ptr + i, ((v >> 8) & 0xFF).to(tl.uint8), mask=mask)
        else:
            lo = tl.load(lo_ptr + i, mask=mask).to(tl.int32)
            hi = tl.load(hi_ptr + i, mask=mask).to(tl.int32)
            tl.store(bf16_ptr + i, (lo | (hi << 8)).to(tl.int16), mask=mask)

    @triton.jit
    def _bf16_planes_kernel(
        lo_ptr,
        hi_ptr,
        bf16_ptr,
        plane_off_ptr,
        bf16_off_ptr,
        len_ptr,
        TO_PLANES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        # Range starts are multiples of 64 elements and chunks of BLOCK elements.
        po = tl.multiple_of(tl.load(plane_off_ptr + pid), 16)
        bo = tl.multiple_of(tl.load(bf16_off_ptr + pid), 16)
        n = tl.load(len_ptr + pid)
        i = tl.arange(0, BLOCK)
        mask = i < n
        if TO_PLANES:
            v = tl.load(bf16_ptr + bo + i, mask=mask).to(tl.int32)
            tl.store(lo_ptr + po + i, (v & 0xFF).to(tl.uint8), mask=mask)
            tl.store(hi_ptr + po + i, ((v >> 8) & 0xFF).to(tl.uint8), mask=mask)
        else:
            lo = tl.load(lo_ptr + po + i, mask=mask).to(tl.int32)
            hi = tl.load(hi_ptr + po + i, mask=mask).to(tl.int32)
            tl.store(bf16_ptr + bo + i, (lo | (hi << 8)).to(tl.int16), mask=mask)


_BF16_BLOCK = 4096
# Ranges at least this long get their own launch of the flat kernel; shorter ones share one
# launch of the table kernel.
_BF16_LARGE_RANGE = 1 << 20


class _Bf16PlaneCopy:
    """Copies between BF16 ranges and the (low byte, high byte) data planes for a list of
    (plane offset, BF16 offset, length) ranges: one flat launch per range of at least
    _BF16_LARGE_RANGE elements, one table launch for all shorter ones."""

    def __init__(self, ranges, lo, hi, bf16, to_planes: bool, device):
        plane_offs, bf16_offs, lens = [], [], []
        self.large = []
        bf16_16 = bf16.view(torch.int16)
        for plane_off, bf16_off, length in ranges:
            if length >= _BF16_LARGE_RANGE:
                self.large.append((lo[plane_off:], hi[plane_off:], bf16_16[bf16_off:], length))
                continue
            for k in range(0, length, _BF16_BLOCK):
                plane_offs.append(plane_off + k)
                bf16_offs.append(bf16_off + k)
                lens.append(min(_BF16_BLOCK, length - k))
        self.n = len(lens)
        self.lo, self.hi, self.bf16 = lo, hi, bf16.view(torch.int16)
        self.to_planes = to_planes
        self.ranges = list(ranges)
        if self.n:
            self.table = [
                torch.tensor(x, dtype=torch.int64, device=device)
                for x in (plane_offs, bf16_offs, lens)
            ]

    def __call__(self):
        if not HAVE_TRITON:  # pragma: no cover
            for plane_off, bf16_off, length in self.ranges:
                raw = self.bf16[bf16_off : bf16_off + length].view(torch.uint8).view(-1, 2)
                lo = self.lo[plane_off : plane_off + length]
                hi = self.hi[plane_off : plane_off + length]
                if self.to_planes:
                    lo.copy_(raw[:, 0])
                    hi.copy_(raw[:, 1])
                else:
                    raw[:, 0].copy_(lo)
                    raw[:, 1].copy_(hi)
            return
        for lo, hi, bf16, length in self.large:
            _bf16_planes_flat_kernel[(triton.cdiv(length, _BF16_BLOCK),)](
                lo, hi, bf16, length, TO_PLANES=self.to_planes, BLOCK=_BF16_BLOCK
            )
        if self.n:
            _bf16_planes_kernel[(self.n,)](
                self.lo,
                self.hi,
                self.bf16,
                *self.table,
                TO_PLANES=self.to_planes,
                BLOCK=_BF16_BLOCK,
            )


def _scale_plane_copy(plane16, compact, rows, cols, plane_pitch, compact_pitch, to_plane):
    """Copy a rows x cols block of E8M0 scales between a compact scale tensor (uint8, row pitch
    compact_pitch) and a scale plane viewed as int16 (row pitch plane_pitch, scale in the low byte;
    the high byte is unused and written as 0)."""
    if HAVE_TRITON:
        grid = (triton.cdiv(rows, 16), triton.cdiv(cols, 256))
        _scale_plane_kernel[grid](
            plane16,
            compact,
            rows,
            cols,
            plane_pitch,
            compact_pitch,
            TO_PLANE=to_plane,
            BLOCK_R=16,
            BLOCK_C=256,
        )
    else:  # pragma: no cover
        p = torch.as_strided(plane16, (rows, cols), (plane_pitch, 1))
        q = torch.as_strided(compact, (rows, cols), (compact_pitch, 1))
        if to_plane:
            p.copy_(q.to(torch.int16))
        else:
            q.copy_((p & 0xFF).to(torch.uint8))


OWNER_MXFP8_ATTR = "_owner_mxfp8"
_INIT_BF16_ATTR = "_owner_mxfp8_init_bf16"
_KIND_ATTR = "_owner_mxfp8_kind"
BF16_SHADOW_ATTR = "_owner_mxfp8_bf16"

KIND_DENSE = "dense"
KIND_GROUPED = "grouped"

TILE_ROWS = 128
BAND_ROWS = 32


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def is_owner_mxfp8_param(param: torch.Tensor) -> bool:
    """Whether ``param`` is an owner-side MXFP8 parameter."""
    return bool(getattr(param, OWNER_MXFP8_ATTR, False))


def _scale_shapes(rows: int, cols: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Compact MXFP8 scale shapes (row-wise, column-wise) of a rows x cols matrix."""
    return (
        (_round_up(rows, 128), _round_up(cols // 32, 4)),
        (_round_up(rows // 32, 4), _round_up(cols, 128)),
    )


def _make_quantizer() -> "MXFP8Quantizer":
    quantizer = MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3, rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = False
    quantizer.internal = False
    return quantizer


def _check_te():
    if not HAVE_TE:
        raise RuntimeError("owner_mxfp8_param_gather requires Transformer Engine.")


# ---------------------------------------------------------------------------------------------
# Step 1: replace the selected BF16 parameters by MXFP8 parameters (storage attached later).
# ---------------------------------------------------------------------------------------------


def convert_params_to_owner_mxfp8(module: torch.nn.Module, name_patterns) -> List[Tuple]:
    """Replace every selected BF16 weight of ``module`` by an MXFP8 parameter without storage.

    Must run before DDP collects the parameters. The parameter object is replaced in its owning
    module (same name, same position in ``named_parameters``). Its BF16 values are kept on the new
    parameter until :class:`OwnerMXFP8BufferState` moves them into ``param_data``. Attributes set
    on the BF16 parameter (tensor-parallel metadata, ``allreduce``, ...) are carried over.

    Returns ``(name, old_param, new_param)`` for every converted parameter.
    """
    _check_te()
    converted = []
    for module_name, submodule in module.named_modules():
        for param_name, param in list(submodule._parameters.items()):
            if param is None or not param.requires_grad or is_owner_mxfp8_param(param):
                continue
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if not any(fnmatch.fnmatch(full_name, pattern) for pattern in name_patterns):
                continue
            new_param = _make_owner_param(param, full_name)
            submodule._parameters[param_name] = new_param
            converted.append((full_name, param, new_param))
    return converted


def _make_owner_param(param: torch.nn.Parameter, name: str) -> torch.nn.Parameter:
    if isinstance(param, GroupedTensor):
        if param.quantizer is not None or param.rowwise_data is None:
            raise ValueError(f"owner_mxfp8_param_gather: {name} is not a BF16 grouped weight.")
        shapes = param.tensor_shapes
        num_tensors = param.num_tensors
        if (
            shapes is None
            or len(shapes) != num_tensors
            or any(tuple(s) != tuple(shapes[0]) for s in shapes)
            or len(shapes[0]) != 2
        ):
            raise ValueError(
                f"owner_mxfp8_param_gather: {name} must be a uniform grouped 2D weight."
            )
        rows, cols = shapes[0]
        total_rows = rows * num_tensors
        if total_rows % TILE_ROWS != 0:
            # tex.group_quantize (the forward's cast of a single grouped weight) requires it.
            raise ValueError(
                f"owner_mxfp8_param_gather: {name} has {total_rows} stacked rows; a multiple of "
                f"{TILE_ROWS} is required."
            )
        bf16 = param.rowwise_data.detach().view(total_rows, cols)
        # Storage-less placeholders (one byte, expanded to the data shape) until the buffer
        # attaches the plane/scale views.
        device = param.rowwise_data.device
        empty = torch.empty((), dtype=torch.uint8, device=device).expand(total_rows * cols)
        new = GroupedTensor(
            shape=(total_rows, cols),
            dtype=param.dtype,
            num_tensors=num_tensors,
            shapes=[(rows, cols)] * num_tensors,
            quantizer=_make_quantizer(),
            data=empty,
            columnwise_data=empty,
            scale_inv=empty,
            columnwise_scale_inv=empty,
            offsets=[i * rows * cols for i in range(num_tensors + 1)],
            with_gemm_swizzled_scales=False,
            scale_inv_dtype=DType.kFloat8E8M0,
        )
        kind = KIND_GROUPED
    else:
        if param.dim() != 2 or type(param.data) is not torch.Tensor:
            raise ValueError(f"owner_mxfp8_param_gather: {name} must be a plain 2D weight.")
        total_rows, cols = param.shape
        bf16 = param.detach()
        # Storage-less placeholders (one byte, expanded to the data shape; TE takes the shape of
        # an MXFP8Tensor from its data) until the buffer attaches the plane/scale views.
        empty = torch.empty((), dtype=torch.uint8, device=param.device).expand(*param.shape)
        new = MXFP8Tensor(
            shape=param.shape,
            dtype=param.dtype,
            rowwise_data=empty,
            rowwise_scale_inv=empty,
            columnwise_data=empty,
            columnwise_scale_inv=empty,
            fp8_dtype=DType.kFloat8E4M3,
            quantizer=_make_quantizer(),
            with_gemm_swizzled_scales=False,
            device=param.device,
        )
        kind = KIND_DENSE
    if param.dtype != torch.bfloat16:
        raise ValueError(f"owner_mxfp8_param_gather: {name} must be BF16, got {param.dtype}.")
    if total_rows % BAND_ROWS != 0 or cols % BAND_ROWS != 0:
        raise ValueError(
            f"owner_mxfp8_param_gather: {name} has shape ({total_rows}, {cols}); both dims "
            "must be multiples of 32."
        )
    new_param = torch.nn.Parameter(new, requires_grad=param.requires_grad)
    for key, value in vars(param).items():
        if key not in vars(new_param):
            setattr(new_param, key, value)
    setattr(new_param, OWNER_MXFP8_ATTR, True)
    setattr(new_param, _KIND_ATTR, kind)
    setattr(new_param, _INIT_BF16_ATTR, bf16)
    return new_param


# ---------------------------------------------------------------------------------------------
# Quantization helpers (same kernels as the forward pass without the flag).
# ---------------------------------------------------------------------------------------------


class _RowsTarget:
    """Output storage for rows [row_start, row_end) of an owner MXFP8 parameter."""

    def __init__(self, entry: "_ParamEntry", row_start: int, row_end: int, quantizer):
        assert row_start % TILE_ROWS == 0
        assert row_end % TILE_ROWS == 0 or row_end == entry.rows
        rows = row_end - row_start
        cols = entry.cols
        row_shape, col_shape = _scale_shapes(rows, cols)
        rowwise = entry.rowwise_data.view(-1)[row_start * cols : row_end * cols]
        columnwise = entry.columnwise_data.view(-1)[row_start * cols : row_end * cols]
        row_scales = entry.rowwise_scale_inv[row_start : row_start + row_shape[0]]
        col_scales = entry.columnwise_scale_inv[
            row_start // BAND_ROWS : row_start // BAND_ROWS + col_shape[0]
        ]
        assert tuple(row_scales.shape) == row_shape, (row_scales.shape, row_shape)
        assert tuple(col_scales.shape) == col_shape, (col_scales.shape, col_shape)
        self.kind = entry.kind
        self.quantizer = quantizer
        # Staging of these rows' scales into the scale planes (bands: rows are multiples of 32).
        self.stage = [
            entry.row_plane_copy(row_start, row_end, row_scales, to_plane=True),
            entry.col_plane_copy(row_start, row_end, col_scales, to_plane=True),
        ]
        if entry.kind == KIND_GROUPED:
            self.output = GroupedTensorStorage(
                shape=(rows, cols),
                dtype=torch.bfloat16,
                num_tensors=1,
                shapes=[(rows, cols)],
                quantizer=quantizer,
                data=rowwise,
                columnwise_data=columnwise,
                scale_inv=row_scales.reshape(-1),
                columnwise_scale_inv=col_scales.reshape(-1),
                offsets=[0, rows * cols],
                scale_inv_offsets=[0, row_scales.numel()],
                columnwise_scale_inv_offsets=[0, col_scales.numel()],
                with_gemm_swizzled_scales=False,
                scale_inv_dtype=DType.kFloat8E8M0,
            )
        else:
            self.output = MXFP8TensorStorage(
                rowwise.view(rows, cols),
                row_scales,
                columnwise.view(rows, cols),
                col_scales,
                DType.kFloat8E4M3,
                quantizer,
                False,
                fake_dtype=torch.bfloat16,
            )

    def quantize(self, src: torch.Tensor) -> None:
        """Quantize the BF16 rows ``src`` into this target and stage its scales in the planes."""
        if self.kind == KIND_GROUPED:
            tex.group_quantize(src, self.quantizer, 1, None, output=self.output)
        else:
            tex.quantize(src, self.quantizer, self.output, None)
        for args in self.stage:
            _scale_plane_copy(*args)


class _ParamEntry:
    """One owner MXFP8 parameter of a bucket."""

    def __init__(self, param, kind, rows, cols, bucket_start, bucket_end):
        self.param = param
        self.kind = kind
        self.rows = rows
        self.cols = cols
        self.start = bucket_start  # bucket-local element offsets
        self.end = bucket_end
        self.rowwise_data = None
        self.columnwise_data = None
        self.rowwise_scale_inv = None
        self.columnwise_scale_inv = None
        self.row_plane = None  # this param's span of the row-wise scale plane (1-D)
        self.col_plane = None  # this param's span of the column-wise scale plane (1-D)
        self.bf16 = None  # (rows, cols) view into param_data

    # Scale plane layout (one byte per 16 elements, the scale at the even byte of its block):
    #   row-wise block (r, c)     -> plane byte 2 * (r * cols/32 + c)
    #   column-wise block (b, c)  -> plane byte 2 * (b * cols + c)
    def row_plane_copy(self, row_start, row_end, row_scales, to_plane):
        """_scale_plane_copy arguments between rows [row_start, row_end) of the row-wise scales
        (compact tensor ``row_scales`` holding exactly those rows first) and the plane."""
        nb = self.cols // 32
        plane16 = self.row_plane.view(torch.int16)[row_start * nb :]
        return (
            plane16,
            row_scales.reshape(-1),
            row_end - row_start,
            nb,
            nb,
            row_scales.shape[1],
            to_plane,
        )

    def col_plane_copy(self, row_start, row_end, col_scales, to_plane):
        """Same for the column-wise scales of the 32-row bands of [row_start, row_end)."""
        b0, b1 = row_start // BAND_ROWS, row_end // BAND_ROWS
        plane16 = self.col_plane.view(torch.int16)[b0 * self.cols :]
        return (
            plane16,
            col_scales.reshape(-1),
            b1 - b0,
            self.cols,
            self.cols,
            col_scales.shape[1],
            to_plane,
        )


class _BoundaryTile:
    """A partially owned 128-row tile: a BF16 copy completed by the band exchange."""

    def __init__(self, entry, tile_index, own_start, own_end, quantizer, device):
        self.entry = entry
        self.row_start = tile_index * TILE_ROWS
        self.row_end = min(self.row_start + TILE_ROWS, entry.rows)
        cols = entry.cols
        self.elem_start = self.row_start * cols  # param-local
        # Rows of other ranks that are not exchanged stay zero: their scales are 0x00 (neutral
        # for MAX) and their data bytes lie outside this rank's shard (overwritten by the gather).
        self.temp = torch.zeros(
            (self.row_end - self.row_start) * cols, dtype=torch.bfloat16, device=device
        )
        self.own_dst = self.temp[own_start - self.elem_start : own_end - self.elem_start]
        self.own_src = entry.bf16.view(-1)[own_start:own_end]
        self.target = _RowsTarget(entry, self.row_start, self.row_end, quantizer)

    def temp_slice(self, start: int, end: int) -> torch.Tensor:
        """Slice of the tile copy for param-local elements [start, end)."""
        return self.temp[start - self.elem_start : end - self.elem_start]


class _OwnerBucket:
    """Per-bucket state: plane views, scale buffer, BF16 ranges, and this rank's quantize plan."""

    def __init__(self, bucket, state: "OwnerMXFP8BufferState", entries: List[_ParamEntry]):
        self.bucket = bucket
        self.entries = entries
        start, end = bucket.offset, bucket.offset + bucket.grad_data.numel()
        self.rowwise = state.rowwise_plane[start:end]
        self.columnwise = state.columnwise_plane[start:end]
        assert start % 16 == 0 and end % 16 == 0
        self.row_scales = state.row_scale_plane[start // 16 : end // 16]
        self.col_scales = state.col_scale_plane[start // 16 : end // 16]
        dp = state.dp_size
        self.shard_size = (end - start) // dp
        assert self.shard_size % 16 == 0
        rank = state.dp_rank
        lo, hi = rank * self.shard_size, (rank + 1) * self.shard_size
        self.rowwise_shard = self.rowwise[lo:hi]
        self.columnwise_shard = self.columnwise[lo:hi]
        self.row_scales_shard = self.row_scales[lo // 16 : hi // 16]
        self.col_scales_shard = self.col_scales[lo // 16 : hi // 16]
        # All-gather (output, this rank's input) pairs: data planes, then scale planes.
        self.gathers = [
            (self.rowwise, self.rowwise_shard),
            (self.columnwise, self.columnwise_shard),
            (self.row_scales, self.row_scales_shard),
            (self.col_scales, self.col_scales_shard),
        ]
        # Non-owner (BF16) params of this bucket travel as low/high bytes in the planes. Their
        # storage is the buffer's side storage; param_data (= the grad buffer) holds the
        # optimizer's BF16 output of this rank's shard.
        owner_ids = {id(e.param) for e in entries}
        side = state.buffer.owner_bf16_storage
        offsets = state.buffer.owner_bf16_offsets
        ranges = []
        for param in bucket.params_list:
            if id(param) in owner_ids:
                continue
            p_start, p_end = bucket.param_to_index[param]
            ranges.append((p_start, p_end, offsets[param]))
        ranges.sort()
        self.param_data = bucket.param_data
        self.side = side
        device = bucket.param_data.device
        shard_lo, shard_hi = rank * self.shard_size, (rank + 1) * self.shard_size
        own = []
        for r_start, r_end, _ in ranges:
            o_start, o_end = max(r_start, shard_lo), min(r_end, shard_hi)
            if o_end > o_start:
                own.append((o_start, o_start, o_end - o_start))
        all_ranges = [(r_start, side_off, r_end - r_start) for r_start, r_end, side_off in ranges]
        # After the gather: planes -> BF16 storage of every BF16 param of the bucket.
        self._merge = _Bf16PlaneCopy(all_ranges, self.rowwise, self.columnwise, side, False, device)
        # Owner side: this rank's optimizer output (param_data) -> planes.
        self._split_own = _Bf16PlaneCopy(
            own, self.rowwise, self.columnwise, self.param_data, True, device
        )
        # Init/reload: BF16 storage of every BF16 param -> planes.
        self._split_all = _Bf16PlaneCopy(
            all_ranges, self.rowwise, self.columnwise, side, True, device
        )
        # Quantize plan of this rank (filled by the buffer state).
        self.interiors: List[Tuple[torch.Tensor, _RowsTarget]] = []
        self.tiles: List[_BoundaryTile] = []
        # (tile view, exchange view) of this bucket's straddling bands after the band exchange
        # (filled by the buffer state); used to quantize one bucket at a time
        # (OwnerQuantizeDeferred).
        self.band_recvs: List[Tuple[torch.Tensor, torch.Tensor]] = []

    # BF16 params: low byte in the row-wise plane, high byte in the column-wise plane.
    def split_own_bf16(self) -> None:
        """Copy this rank's BF16 elements of non-MXFP8 params into the planes (before gather)."""
        self._split_own()

    def split_all_bf16(self) -> None:
        """Copy every BF16 param of this bucket from its storage into the planes (all ranks;
        initialization and reload, so that a gather before the first step is consistent)."""
        self._split_all()

    def merge_bf16(self) -> None:
        """Reassemble the BF16 params of this bucket (their storage) from the gathered planes."""
        self._merge()

    def unpack_scales(self) -> None:
        """Copy the gathered scales from the scale planes into the params' scale tensors."""
        for args in self.unpack:
            _scale_plane_copy(*args)

    def post_gather(self) -> None:
        """Everything that follows the all-gather of this bucket."""
        self.unpack_scales()
        self.merge_bf16()


class OwnerMXFP8BufferState:
    """Owner-side MXFP8 state of one ``_ParamAndGradBuffer``."""

    def __init__(self, buffer, alloc_context: Callable):
        _check_te()
        self.buffer = buffer
        group = buffer.data_parallel_group
        self.group = group
        self.dp_size = group.size()
        self.dp_rank = group.rank()
        device = buffer.grad_data.device
        assert buffer.numel % 16 == 0
        with alloc_context():
            self.rowwise_plane = torch.zeros(buffer.numel, dtype=torch.uint8, device=device)
            self.columnwise_plane = torch.zeros(buffer.numel, dtype=torch.uint8, device=device)
            self.row_scale_plane = torch.zeros(buffer.numel // 16, dtype=torch.uint8, device=device)
            self.col_scale_plane = torch.zeros(buffer.numel // 16, dtype=torch.uint8, device=device)
        self.quantizer = _make_quantizer()

        # Owner params per bucket, ordered by offset.
        self.buckets: List[_OwnerBucket] = []
        scale_sizes = []
        per_bucket_entries = []
        for bucket in buffer.buckets:
            entries = []
            for param in bucket.params_list:
                if not is_owner_mxfp8_param(param):
                    continue
                p_start, p_end = bucket.param_to_index[param]
                bf16 = getattr(param, _INIT_BF16_ATTR)
                rows, cols = bf16.shape
                entries.append(
                    _ParamEntry(param, getattr(param, _KIND_ATTR), rows, cols, p_start, p_end)
                )
            entries.sort(key=lambda e: e.start)
            per_bucket_entries.append(entries)
            size = 0
            for e in entries:
                row_shape, col_shape = _scale_shapes(e.rows, e.cols)
                size += math.prod(row_shape) + math.prod(col_shape)
            scale_sizes.append(_round_up(size, 16))
        # Compact scale tensors of the params (not communicated; filled from the scale planes).
        self.scale_buffer = torch.zeros(sum(scale_sizes), dtype=torch.uint8, device=device)

        scale_offset = 0
        for bucket, entries, size in zip(buffer.buckets, per_bucket_entries, scale_sizes):
            # Every bucket of the buffer gathers through the planes (param_data is the grad buffer).
            ob = _OwnerBucket(bucket, self, entries)
            scales = self.scale_buffer[scale_offset : scale_offset + size]
            cursor = 0
            for e in entries:
                row_shape, col_shape = _scale_shapes(e.rows, e.cols)
                n_row, n_col = math.prod(row_shape), math.prod(col_shape)
                e.rowwise_scale_inv = scales[cursor : cursor + n_row].view(row_shape)
                cursor += n_row
                e.columnwise_scale_inv = scales[cursor : cursor + n_col].view(col_shape)
                cursor += n_col
                world_start = bucket.offset + e.start
                world_end = bucket.offset + e.end
                # Params start at multiples of 64 elements, so block starts map to whole bytes.
                assert world_start % 64 == 0
                plane_elems = e.rows * e.cols // 16
                e.row_plane = self.row_scale_plane[
                    world_start // 16 : world_start // 16 + plane_elems
                ]
                e.col_plane = self.col_scale_plane[
                    world_start // 16 : world_start // 16 + plane_elems
                ]
                e.rowwise_data = self.rowwise_plane[world_start:world_end]
                e.columnwise_data = self.columnwise_plane[world_start:world_end]
                e.bf16 = buffer.param_data[world_start:world_end].view(e.rows, e.cols)
                self._attach_storage(e)
            ob.unpack = []
            for e in entries:
                ob.unpack.append(e.row_plane_copy(0, e.rows, e.rowwise_scale_inv, to_plane=False))
                ob.unpack.append(
                    e.col_plane_copy(0, e.rows, e.columnwise_scale_inv, to_plane=False)
                )
            scale_offset += size
            bucket.owner_mx = ob
            self.buckets.append(ob)

        # BF16 values (from the BF16 model) -> param_data, then quantize every param in full
        # on every rank (no communication), so all ranks start with identical MXFP8 params.
        for ob in self.buckets:
            for e in ob.entries:
                init = getattr(e.param, _INIT_BF16_ATTR)
                e.bf16.copy_(init)
                delattr(e.param, _INIT_BF16_ATTR)
        self.requantize_full()
        self._build_plan()

    # ------------------------------------------------------------------------------------------
    def _attach_storage(self, e: _ParamEntry) -> None:
        param = e.param
        setattr(param, BF16_SHADOW_ATTR, e.bf16)
        if e.kind == KIND_GROUPED:
            param.rowwise_data = e.rowwise_data
            param.columnwise_data = e.columnwise_data
            param.scale_inv = e.rowwise_scale_inv.view(-1)
            param.columnwise_scale_inv = e.columnwise_scale_inv.view(-1)
            # Stacked compact layout (what tex.group_quantize writes for the whole weight).
            members = param.num_tensors
            m = e.rows // members
            row_stride = m * e.rowwise_scale_inv.shape[1]
            col_stride = (m // BAND_ROWS) * e.columnwise_scale_inv.shape[1]
            param.scale_inv_offsets = [i * row_stride for i in range(members + 1)]
            param.columnwise_scale_inv_offsets = [i * col_stride for i in range(members + 1)]
            param.quantized_tensors = None
        else:
            param._rowwise_data = e.rowwise_data.view(e.rows, e.cols)
            param._columnwise_data = e.columnwise_data.view(e.rows, e.cols)
            param._rowwise_scale_inv = e.rowwise_scale_inv
            param._columnwise_scale_inv = e.columnwise_scale_inv

    @torch.no_grad()
    def requantize_full(self) -> None:
        """Quantize every owner param in full from its BF16 values in param_data, and copy every
        BF16 param into the planes (all ranks, no communication)."""
        for ob in self.buckets:
            for e in ob.entries:
                _RowsTarget(e, 0, e.rows, self.quantizer).quantize(e.bf16)
            ob.split_all_bf16()

    # ------------------------------------------------------------------------------------------
    def _build_plan(self) -> None:
        """Static per-rank plan: interiors, boundary tiles and the BF16 band exchange."""
        dp, rank = self.dp_size, self.dp_rank
        device = self.rowwise_plane.device
        exchange_elems = 0
        band_plan, tile_plan = [], []
        # Per bucket: (bucket, first and end index of its entries in tile_plan).
        bucket_parts = []
        num_interior_rows = 0
        num_tile_rows = 0
        for ob in self.buckets:
            tile_plan_start = len(tile_plan)
            shard = ob.shard_size
            for e in ob.entries:
                cols = e.cols
                frags = []
                for r in range(dp):
                    lo = max(e.start, r * shard) - e.start
                    hi = min(e.end, (r + 1) * shard) - e.start
                    frags.append((lo, hi) if hi > lo else None)
                mine = frags[rank]
                tiles_by_index: Dict[int, _BoundaryTile] = {}
                if mine is not None:
                    a, b = mine
                    first_tile = (a // cols) // TILE_ROWS
                    last_tile = ((b - 1) // cols) // TILE_ROWS
                    full = []
                    for t in range(first_tile, last_tile + 1):
                        t_start = t * TILE_ROWS * cols
                        t_end = min((t + 1) * TILE_ROWS, e.rows) * cols
                        if a <= t_start and t_end <= b:
                            full.append(t)
                        else:
                            tile = _BoundaryTile(
                                e, t, max(a, t_start), min(b, t_end), self.quantizer, device
                            )
                            tiles_by_index[t] = tile
                            ob.tiles.append(tile)
                            num_tile_rows += tile.row_end - tile.row_start
                    if full:
                        assert full == list(range(full[0], full[-1] + 1))
                        row_start = full[0] * TILE_ROWS
                        row_end = min((full[-1] + 1) * TILE_ROWS, e.rows)
                        ob.interiors.append(
                            (
                                e.bf16[row_start:row_end],
                                _RowsTarget(e, row_start, row_end, self.quantizer),
                            )
                        )
                        num_interior_rows += row_end - row_start
                # Bands that straddle a shard boundary, in a global order shared by all ranks:
                # each gets a slot in the exchange buffer, where every owner writes its part
                # (zeros elsewhere) and an all_reduce(SUM) over the bytes completes the band.
                band_elems = BAND_ROWS * cols
                bands = sorted(
                    {
                        (r * shard - e.start) // band_elems
                        for r in range(1, dp)
                        if e.start < r * shard < e.end and (r * shard - e.start) % band_elems
                    }
                )
                for band in bands:
                    b_lo, b_hi = band * band_elems, (band + 1) * band_elems
                    slot = exchange_elems
                    exchange_elems += band_elems
                    if mine is None:
                        continue
                    my_lo, my_hi = max(b_lo, mine[0]), min(b_hi, mine[1])
                    if my_hi <= my_lo:
                        continue
                    tile = tiles_by_index[(band * BAND_ROWS) // TILE_ROWS]
                    band_plan.append(
                        (slot + my_lo - b_lo, slot + my_hi - b_lo, e.bf16.view(-1)[my_lo:my_hi])
                    )
                    tile_plan.append((tile.temp_slice(b_lo, b_hi), slot, slot + band_elems))
            bucket_parts.append((ob, tile_plan_start, len(tile_plan)))
        if exchange_elems:
            self.exchange = torch.zeros(exchange_elems, dtype=torch.bfloat16, device=device)
            self.exchange_bytes = self.exchange.view(torch.uint8)
            # (exchange view, param_data view) for this rank's parts of straddling bands.
            self.band_sends = [(self.exchange[lo:hi], src) for lo, hi, src in band_plan]
            # (tile view, exchange view) of every full band after the exchange.
            self.band_recvs = [(dst, self.exchange[lo:hi]) for dst, lo, hi in tile_plan]
            for ob, r0, r1 in bucket_parts:
                ob.band_recvs = self.band_recvs[r0:r1]
        else:
            self.exchange = None
            self.band_sends = []
            self.band_recvs = []
        tiles = [tile for ob in self.buckets for tile in ob.tiles]
        self.tile_own_dsts = [tile.own_dst for tile in tiles]
        self.tile_own_srcs = [tile.own_src for tile in tiles]
        self.num_interior_rows = num_interior_rows
        self.num_tile_rows = num_tile_rows


def _stage_exchange(states: List[OwnerMXFP8BufferState]) -> None:
    """This rank's parts of the straddling bands -> exchange buffers (zeros elsewhere)."""
    for st in states:
        if st.exchange is not None:
            st.exchange.zero_()
            if st.band_sends:
                torch._foreach_copy_([d for d, _ in st.band_sends], [x for _, x in st.band_sends])


def _start_exchange(states: List[OwnerMXFP8BufferState]) -> list:
    """One all_reduce(SUM) per buffer over the exchange bytes; each byte has exactly one non-zero
    contributor, so the uint8 sum is exact."""
    return [
        torch.distributed.all_reduce(st.exchange_bytes, group=st.group, async_op=True)
        for st in states
        if st.exchange is not None
    ]


def _quantize_local(states: List[OwnerMXFP8BufferState]) -> None:
    """Work that does not need the exchange: interiors, own rows of the boundary tiles, BF16
    params of this rank's shard."""
    for st in states:
        if st.tile_own_dsts:
            torch._foreach_copy_(st.tile_own_dsts, st.tile_own_srcs)
        for ob in st.buckets:
            for src, target in ob.interiors:
                target.quantize(src)
            ob.split_own_bf16()


def _quantize_tiles(states: List[OwnerMXFP8BufferState]) -> None:
    """Complete the boundary tiles from the exchange and quantize them."""
    for st in states:
        if st.band_recvs:
            torch._foreach_copy_([d for d, _ in st.band_recvs], [x for _, x in st.band_recvs])
        for ob in st.buckets:
            for tile in ob.tiles:
                tile.target.quantize(tile.temp.view(-1, tile.entry.cols))


@torch.no_grad()
def owner_quantize(states: List[OwnerMXFP8BufferState]) -> None:
    """Quantize this rank's shard of every owner MXFP8 param after the optimizer step.

    Reads the BF16 values the optimizer wrote into ``param_data`` and writes this rank's MXFP8
    bytes, and stages the E8M0 scales of the rows it quantized in the scale planes, for the next
    parameter all-gather (each rank's plane segments then hold exactly the blocks it owns).
    """
    _stage_exchange(states)
    works = _start_exchange(states)
    _quantize_local(states)
    for work in works:
        work.wait()
    _quantize_tiles(states)


class OwnerQuantizeRunner:
    """Runs :func:`owner_quantize` for a fixed list of buffer states.

    The sequence is static (same views and shapes every step), so after ``warmup`` eager calls
    its local parts are captured into three CUDA graphs (exchange staging, local quantize, tile
    quantize) and replayed around the eager exchange collective. This removes the host launch
    overhead of the ~20 small kernels per bucket from the optimizer tail. The collective stays
    outside the graphs, so no NCCL work is captured.
    """

    def __init__(self, states: List[OwnerMXFP8BufferState], use_cuda_graph: bool, warmup: int = 2):
        self.states = states
        self.use_cuda_graph = use_cuda_graph
        self.warmup = warmup
        self.calls = 0
        self.graphs = None

    @torch.no_grad()
    def __call__(self) -> None:
        if not self.states:
            return
        self.calls += 1
        if not self.use_cuda_graph or self.calls <= self.warmup:
            owner_quantize(self.states)
            return
        if self.graphs is None:
            graphs = []
            for fn in (_stage_exchange, _quantize_local, _quantize_tiles):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    fn(self.states)
                graphs.append(graph)
            self.graphs = graphs
        stage, local, tiles = self.graphs
        stage.replay()
        works = _start_exchange(self.states)
        local.replay()
        for work in works:
            work.wait()
        tiles.replay()

    @torch.no_grad()
    def run_eager(self) -> None:
        """Run the owner quantize without the graphs (outside the training step)."""
        if self.states:
            owner_quantize(self.states)

    @property
    def graph(self):
        """The captured graphs (None before capture)."""
        return self.graphs

    def reset(self) -> None:
        """Drop the captured graphs (e.g. before the buffers are reallocated)."""
        self.graphs = None
        self.calls = 0


# ---------------------------------------------------------------------------------------------
# Owner quantize for OptimizerConfig.flat_adam_deferred_in_graph: the flat Adam update runs at the
# start of the next training forward_backward (captured in the full-iteration CUDA graph), with
# flat_adam_in_graph_first_needed_order bucket group by bucket group, each group's param all-gather
# dispatched right after its update. The owner quantize of a group's buckets has to run between the
# group's update and its all-gather, on the same (graph) stream.
# ---------------------------------------------------------------------------------------------


def _quantize_local_buckets(buckets: List[_OwnerBucket]) -> None:
    for ob in buckets:
        if ob.tiles:
            torch._foreach_copy_([t.own_dst for t in ob.tiles], [t.own_src for t in ob.tiles])
        for src, target in ob.interiors:
            target.quantize(src)
        ob.split_own_bf16()


def _quantize_tiles_buckets(buckets: List[_OwnerBucket]) -> None:
    for ob in buckets:
        if ob.band_recvs:
            torch._foreach_copy_([d for d, _ in ob.band_recvs], [x for _, x in ob.band_recvs])
        for tile in ob.tiles:
            tile.target.quantize(tile.temp.view(-1, tile.entry.cols))


class OwnerQuantizeDeferred:
    """:func:`owner_quantize` split per bucket for the deferred (in-graph) flat Adam step.

    The band exchange needs, from every rank, its updated BF16 elements of the 32-row bands that
    straddle a shard boundary (:meth:`band_sources`: views of ``param_data`` at the start and end
    of the rank's shard of a bucket). The deferred step updates these elements first, for all
    buckets, then calls :meth:`start_exchange` (staging + one all_reduce per buffer, as in
    owner_quantize), and then updates the rest bucket group by bucket group, each followed by
    :meth:`finish_buckets` for the group's buckets (interiors, own tile rows and BF16 split, the
    wait for the exchange the first time in a step, boundary tiles) and the group's param
    all-gather. So the exchange is one collective per buffer per step, issued before the first
    all-gather, instead of one per bucket group: a collective per group would sit on the
    communicator's stream behind the previous group's all-gather, and the wait for it would hold
    the next group's update back until that all-gather completed.

    The all_reduce runs on the buffer's data-parallel group, which is the group the buffer's param
    all-gathers use: inside the full-iteration CUDA graph it is captured on that communicator's
    stream, ordered before the all-gathers, so no second communicator runs concurrently with them.
    Same kernels and values as owner_quantize (bitwise).
    """

    def __init__(self, states: List[OwnerMXFP8BufferState]):
        self.states = list(states)
        self.buckets: List[_OwnerBucket] = [ob for st in self.states for ob in st.buckets]
        self._works: list = []
        self._done: set = set()

    def band_sources(self) -> List[torch.Tensor]:
        """This rank's elements of straddling bands (views of param_data): updated first."""
        return [src for st in self.states for _, src in st.band_sends]

    @torch.no_grad()
    def start_exchange(self) -> None:
        """Stage this rank's band elements and start the band exchange (after their update).
        Collective: every rank calls it at the same point of every step."""
        self._done = set()
        _stage_exchange(self.states)
        self._works = _start_exchange(self.states)

    @torch.no_grad()
    def finish_buckets(self, buckets: List[_OwnerBucket]) -> None:
        """Owner quantize of ``buckets`` (after their update and after start_exchange)."""
        buckets = [ob for ob in buckets if id(ob) not in self._done]
        if not buckets:
            return
        _quantize_local_buckets(buckets)
        works, self._works = self._works, []
        for work in works:
            work.wait()
        _quantize_tiles_buckets(buckets)
        self._done.update(id(ob) for ob in buckets)

    @torch.no_grad()
    def finish_remaining(self) -> None:
        """Owner quantize of every bucket not finished yet in this step (and the exchange wait)."""
        self.finish_buckets(self.buckets)
        works, self._works = self._works, []
        for work in works:
            work.wait()


def remap_full_param_layout(full_param_layout, converted) -> None:
    """Point a precomputed layout at the converted parameters (same sizes, so same layout)."""
    if full_param_layout is None or not converted:
        return
    old_to_new = {id(old): new for _, old, new in converted}
    for layout in full_param_layout.layouts.values():
        layout.param_index_map = {
            old_to_new.get(id(param), param): index
            for param, index in layout.param_index_map.items()
        }


def log_owner_mxfp8_summary(states: List[OwnerMXFP8BufferState], converted) -> None:
    """Log one line per buffer on the first data-parallel rank."""
    log_single_rank(
        logger,
        logging.INFO,
        f"owner_mxfp8_param_gather: {len(converted)} MXFP8 params: "
        + ", ".join(name for name, _, _ in converted[:8])
        + (" ..." if len(converted) > 8 else ""),
    )
    for st in states:
        n_params = sum(len(ob.entries) for ob in st.buckets)
        log_single_rank(
            logger,
            logging.INFO,
            f"owner_mxfp8_param_gather: {len(st.buckets)} buckets, {n_params} MXFP8 params, "
            f"scales {st.scale_buffer.numel()} B, rank {st.dp_rank}: interior rows "
            f"{st.num_interior_rows}, boundary-tile rows {st.num_tile_rows}, "
            f"band exchange {0 if st.exchange is None else st.exchange.numel()} BF16 elements",
        )
