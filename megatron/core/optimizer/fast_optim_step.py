# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bandwidth-efficient replacements for the distributed-optimizer step kernels.

Enabled with ``MCORE_FAST_OPTIM_STEP=1`` (default off). Replaces, for the precision-aware
distributed optimizer (TE ``FusedAdam`` with ``master_weights=True``,
``store_param_remainders=True``, fp32 moments, bf16 params and bf16 ``decoupled_grad``):

  * ``multi_tensor_l2norm`` (grad-norm) with a single-launch Triton kernel plus a tiny
    finalize kernel;
  * ``multi_tensor_scale_tensor`` (clip by total norm) with a single-launch Triton kernel, or,
    by default, fuses it into the Adam kernel;
  * ``multi_tensor_adam_param_remainder`` with a single-launch Triton kernel.

The results are BITWISE identical to Transformer Engine's kernels. TE compiles
``multi_tensor/{l2norm,scale,adam}.cu`` with ``--use_fast_math``; the arithmetic below
reproduces the SASS of those kernels operation by operation through inline PTX:
``fma.rn.ftz`` / ``mul.rn.ftz`` / ``add.rn.ftz`` (flush-to-zero, no extra contraction),
``div.approx.ftz`` (MUFU.RCP + FMUL) and ``sqrt.approx.ftz`` (MUFU.SQRT).

The L2 norm also reproduces TE's reduction order exactly: ``multi_tensor_apply`` splits the
tensors into 65536-element chunks, packs up to 320 chunks (and up to 110 tensors) per launch;
each 512-thread block accumulates its chunk into 4 fp32 partial sums per thread
(``acc += x * x`` as an FFMA, with a thread-to-element mapping that depends on whether the
tensor is 8-byte aligned with a multiple-of-4 length), sums the 4 partials, tree-reduces the
512 per-thread values, and adds the result into ``output[blockIdx.x]`` (launch after launch).
A final 512-thread block tree-reduces ``output[0:320]`` and takes ``sqrt``. Here every chunk
is reduced by its own program in ONE launch (writing a per-chunk partial), and the finalize
kernel replays the per-launch ``output[b] +=`` accumulation in launch order before the same
cleanup reduction. The plan (chunk -> (launch, block) mapping) is computed once on the host.

The scaled gradients of the fused clip are rounded to bf16 inside the Adam kernel, exactly as
the separate scale pass would store them. In the fused mode the gradient buffer itself is not
rewritten with the clipped values (nothing reads it before the next ``zero_grad``); set
``MCORE_FAST_OPTIM_STEP_SEPARATE_CLIP=1`` to keep a separate (fast, bitwise-identical) scale pass.

All kernels are CUDA-graph capturable once their plan exists (plans are built eagerly on the
first call; a first call under stream capture falls back to TE).
"""

import math
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

__all__ = [
    "fast_optim_step_enabled",
    "fuse_clip_into_adam_enabled",
    "multi_tensor_l2norm",
    "multi_tensor_scale_",
    "fused_adam_supported",
    "fused_adam_step",
]

# Constants of TE's multi_tensor_apply / l2norm.cu (BLOCK_SIZE, ILP, depth_to_max_*).
_TE_THREADS = 512
_TE_ILP = 4
_TE_ROW = _TE_THREADS * _TE_ILP  # elements per block iteration
_TE_MAX_BLOCKS = 320
_TE_MAX_TENSORS_DEPTH1 = 110

# Tile sizes / warps (tuned on VR200 for ~1B-element shards).
_SCALE_BLOCK = 8192
_SCALE_WARPS = 4
_ADAM_BLOCK = 1024
_ADAM_WARPS = 4
_L2_WARPS = 4
_L2_UNROLL = 4


def fast_optim_step_enabled() -> bool:
    """MCORE_FAST_OPTIM_STEP=1 turns the fast optimizer-step kernels on."""
    return HAVE_TRITON and os.environ.get("MCORE_FAST_OPTIM_STEP", "0") == "1"


def fuse_clip_into_adam_enabled() -> bool:
    """Whether the clip-by-norm scale is fused into the Adam kernel (unless
    MCORE_FAST_OPTIM_STEP_SEPARATE_CLIP=1)."""
    return (
        fast_optim_step_enabled()
        and os.environ.get("MCORE_FAST_OPTIM_STEP_SEPARATE_CLIP", "0") != "1"
    )


def _f32(x: float) -> float:
    """Round a Python float to the nearest fp32 value (what a C++ `float` parameter does)."""
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


if HAVE_TRITON:

    # ---------------------------------------------------------------------------------------
    # fp32 arithmetic with the exact semantics of TE's --use_fast_math SASS.
    # ---------------------------------------------------------------------------------------
    @triton.jit
    def _add_ftz(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _mul_ftz(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fma_ftz(a, b, c):
        return tl.inline_asm_elementwise(
            "fma.rn.ftz.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _div_approx_ftz(a, b):
        return tl.inline_asm_elementwise(
            "div.approx.ftz.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _sqrt_approx_ftz(a):
        return tl.inline_asm_elementwise(
            "sqrt.approx.ftz.f32 $0, $1;", "=f,f", [a], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fold(v, H: tl.constexpr):
        """[2H] -> [H] with out[t] = v[t] + v[t + H] (one level of TE's block tree)."""
        w = tl.permute(tl.reshape(v, [2, H]), [1, 0])
        a, b = tl.split(w)
        return _add_ftz(a, b)

    @triton.jit
    def _te_block_reduce_512(v):
        """TE reduce_block_into_lanes(lanes=1) over 512 threads: smem tree 256/128/64, then
        x[t] + x[t + 32], then shfl_down 16/8/4/2/1. Returns a [1] tensor."""
        v = _fold(v, 256)
        v = _fold(v, 128)
        v = _fold(v, 64)
        v = _fold(v, 32)
        v = _fold(v, 16)
        v = _fold(v, 8)
        v = _fold(v, 4)
        v = _fold(v, 2)
        v = _fold(v, 1)
        return v

    # ---------------------------------------------------------------------------------------
    # L2 norm
    # ---------------------------------------------------------------------------------------
    @triton.jit
    def _l2norm_chunk_kernel(
        base_ptr,  # bf16 anchor; every tensor is addressed as base_ptr + offset
        t_off_ptr,  # int64 [T]: tensor offset (elements) / UNIT
        t_numel_ptr,  # int64 [T]
        c_tensor_ptr,  # int32 [C]: tensor of global chunk c
        c_idx_ptr,  # int32 [C]: chunk index of global chunk c within its tensor
        ids_ptr,  # int32 [grid]: global chunk ids handled by this launch
        partial_ptr,  # fp32 [C]
        CHUNK: tl.constexpr,
        ROW: tl.constexpr,  # 512 threads * ILP 4
        ALIGNED: tl.constexpr,  # TE's vectorized path (ptr % 8 == 0 and numel % 4 == 0)
        UNIT: tl.constexpr,  # offset granularity (elements) known for alignment hints
        UNROLL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        c = tl.load(ids_ptr + pid)
        t = tl.load(c_tensor_ptr + c)
        k = tl.load(c_idx_ptr + c).to(tl.int64)
        off = tl.load(t_off_ptr + t) * UNIT + k * CHUNK
        n = tl.load(t_numel_ptr + t) - k * CHUNK
        ptr = base_ptr + off
        j = tl.arange(0, ROW)
        # acc[j] accumulates element (it * ROW + j) of the chunk, it = 0, 1, ... in order; this is
        # TE's per-(thread, ilp) accumulator in both code paths, only the (thread, ilp) <-> j
        # mapping differs (resolved below).
        acc = tl.zeros([ROW], dtype=tl.float32)
        if n >= CHUNK:
            for i_full in tl.range(0, CHUNK // ROW, loop_unroll_factor=UNROLL):
                x = tl.load(ptr + i_full * ROW + j).to(tl.float32)
                acc = _fma_ftz(x, x, acc)
        else:
            for i_part in range(0, tl.cdiv(n, ROW)):
                e = i_part * ROW + j
                m = e < n
                x = tl.load(ptr + e, mask=m, other=0.0).to(tl.float32)
                acc = tl.where(m, _fma_ftz(x, x, acc), acc)
        if ALIGNED:
            # vectorized path: element 4 * thread + ilp
            a4 = tl.reshape(acc, [ROW // 4, 2, 2])
        else:
            # scalar path: element ilp * 512 + thread
            a4 = tl.permute(tl.reshape(acc, [2, 2, ROW // 4]), [2, 0, 1])
        ev, od = tl.split(a4)
        a0, a2 = tl.split(ev)
        a1, a3 = tl.split(od)
        val = _add_ftz(tl.zeros([ROW // 4], dtype=tl.float32), a0)
        val = _add_ftz(val, a1)
        val = _add_ftz(val, a2)
        val = _add_ftz(val, a3)
        r = _te_block_reduce_512(val)
        tl.store(partial_ptr + c + tl.arange(0, 1), r)

    @triton.jit
    def _l2norm_finalize_kernel(
        partial_ptr, l_start_ptr, l_size_ptr, n_launch, out_ptr, THREADS: tl.constexpr
    ):
        b = tl.arange(0, THREADS)
        acc = tl.zeros([THREADS], dtype=tl.float32)  # TE's zero-initialized output[320]
        for L in range(0, n_launch):
            s = tl.load(l_start_ptr + L)
            sz = tl.load(l_size_ptr + L)
            m = b < sz
            p = tl.load(partial_ptr + s + b, mask=m, other=0.0)
            acc = tl.where(m, _add_ftz(acc, p), acc)  # output[blockIdx.x] += final
        r = _te_block_reduce_512(acc)  # cleanup(): lanes >= 320 hold 0
        tl.store(out_ptr + tl.arange(0, 1), _sqrt_approx_ftz(r))

    # ---------------------------------------------------------------------------------------
    # Clip scale (multi_tensor_scale_tensor, bf16 -> bf16, in place)
    # ---------------------------------------------------------------------------------------
    @triton.jit
    def _scale_tile(gp, idx, n, s, MASKED: tl.constexpr):
        if MASKED:
            m = idx < n
            x = tl.load(gp + idx, mask=m, other=0.0).to(tl.float32)
            tl.store(gp + idx, _mul_ftz(x, s).to(tl.bfloat16), mask=m)
        else:
            x = tl.load(gp + idx).to(tl.float32)
            tl.store(gp + idx, _mul_ftz(x, s).to(tl.bfloat16))

    @triton.jit
    def _scale_kernel(
        base_g,
        off_ptr,  # int64 [1, T]
        numel_ptr,
        tile_t_ptr,
        tile_i_ptr,
        scale_ptr,
        UG: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = tl.load(tile_t_ptr + pid)
        start = tl.load(tile_i_ptr + pid).to(tl.int64) * BLOCK
        n = tl.load(numel_ptr + t) - start
        gp = base_g + (tl.load(off_ptr + t) * UG + start)
        s = tl.load(scale_ptr)
        idx = tl.arange(0, BLOCK)
        if n >= BLOCK:
            _scale_tile(gp, idx, n, s, False)
        else:
            _scale_tile(gp, idx, n, s, True)

    # ---------------------------------------------------------------------------------------
    # Adam with bf16 param + int16 remainder master weights (AdamFunctorMasterParamRemainder)
    # ---------------------------------------------------------------------------------------
    @triton.jit
    def _adam_tile(
        gp,
        pp,
        mp,
        vp,
        rp,
        idx,
        n,
        s,
        lr,
        beta1,
        beta2,
        omb1,
        omb2,
        bc1,
        bc2,
        eps,
        decay,
        amax_out,
        MODE: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        WRITEBACK: tl.constexpr,
        MASKED: tl.constexpr,
        AMAX: tl.constexpr,
    ):
        if MASKED:
            msk = idx < n
            g = tl.load(gp + idx, mask=msk, other=0.0)
            p16 = tl.load(pp + idx, mask=msk, other=0)
            r16 = tl.load(rp + idx, mask=msk, other=0)
            m = tl.load(mp + idx, mask=msk, other=0.0)
            v = tl.load(vp + idx, mask=msk, other=0.0)
        else:
            g = tl.load(gp + idx)
            p16 = tl.load(pp + idx)
            r16 = tl.load(rp + idx)
            m = tl.load(mp + idx)
            v = tl.load(vp + idx)
        g = g.to(tl.float32)
        if HAS_SCALE:
            # multi_tensor_scale_tensor: bf16(g * coeff), FMUL.FTZ + F2F round-to-nearest
            gs = _mul_ftz(g, s).to(tl.bfloat16)
            if WRITEBACK:
                if MASKED:
                    tl.store(gp + idx, gs, mask=msk)
                else:
                    tl.store(gp + idx, gs)
            g = gs.to(tl.float32)
        # Reconstruct the fp32 master weight: hi16 = param (undo round-up), lo16 = remainder.
        r32 = r16.to(tl.int32)
        p32 = p16.to(tl.int32)
        p32 = tl.where(r32 < 0, p32 - 1, p32)
        w = ((p32 << 16) | (r32 & 0xFFFF)).to(tl.float32, bitcast=True)
        if MODE == 0:  # L2 regularization
            g = _fma_ftz(w, decay, g)
        v = _fma_ftz(v, beta2, _mul_ftz(_mul_ftz(omb2, g), g))
        m = _fma_ftz(m, beta1, _mul_ftz(omb1, g))
        denom = _add_ftz(_sqrt_approx_ftz(_div_approx_ftz(v, bc2)), eps)
        upd = _div_approx_ftz(_div_approx_ftz(m, bc1), denom)
        if MODE != 0:  # decoupled weight decay (AdamW)
            upd = _fma_ftz(w, decay, upd)
        w = _fma_ftz(-upd, lr, w)
        # Split into the bf16 param (rounded to nearest) and the int16 remainder.
        bits = w.to(tl.int32, bitcast=True)
        r_new = bits.to(tl.int16)
        p_new = ((bits >> 16) + tl.where(r_new < 0, 1, 0)).to(tl.int16)
        if MASKED:
            tl.store(rp + idx, r_new, mask=msk)
            tl.store(pp + idx, p_new, mask=msk)
            tl.store(mp + idx, m, mask=msk)
            tl.store(vp + idx, v, mask=msk)
        else:
            tl.store(rp + idx, r_new)
            tl.store(pp + idx, p_new)
            tl.store(mp + idx, m)
            tl.store(vp + idx, v)
        if AMAX:
            # max |p_new| of the tile as the fp32 bit pattern of the bf16 magnitude (MCORE_OPTIM_WEIGHT_AMAX)
            mag = p_new.to(tl.int32) & 0x7FFF
            if MASKED:
                mag = tl.where(msk, mag, 0)
            tl.store(amax_out + tl.arange(0, 1), tl.max(mag, axis=0) << 16)

    @triton.jit
    def _adam_param_remainder_kernel(
        base_g,  # bf16 anchor
        base_p,  # int16 anchor (bf16 param bits)
        base_m,  # fp32 anchor
        base_v,  # fp32 anchor
        base_r,  # int16 anchor
        off_ptr,  # int64 [5, T]: offsets / unit for g, p, m, v, remainder
        numel_ptr,  # int64 [T]
        tile_t_ptr,  # int32 [grid]
        tile_i_ptr,  # int32 [grid]
        T,
        scale_ptr,
        lr,
        beta1,
        beta2,
        bc1,
        bc2,
        eps,
        decay,
        amax_part_ptr,  # int32 [tiles of all launches] (AMAX only)
        part_off,
        UG: tl.constexpr,
        UP: tl.constexpr,
        UM: tl.constexpr,
        UV: tl.constexpr,
        UR: tl.constexpr,
        MODE: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        WRITEBACK: tl.constexpr,
        BLOCK: tl.constexpr,
        AMAX: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        t = tl.load(tile_t_ptr + pid)
        start = tl.load(tile_i_ptr + pid).to(tl.int64) * BLOCK
        n = tl.load(numel_ptr + t) - start
        gp = base_g + (tl.load(off_ptr + t) * UG + start)
        pp = base_p + (tl.load(off_ptr + T + t) * UP + start)
        mp = base_m + (tl.load(off_ptr + 2 * T + t) * UM + start)
        vp = base_v + (tl.load(off_ptr + 3 * T + t) * UV + start)
        rp = base_r + (tl.load(off_ptr + 4 * T + t) * UR + start)
        if HAS_SCALE:
            s = tl.load(scale_ptr)
        else:
            s = 1.0
        omb1 = 1.0 - beta1  # FADD.FTZ(-beta, 1) in TE; exact for any beta in [0.5, 1]
        omb2 = 1.0 - beta2
        idx = tl.arange(0, BLOCK)
        amax_out = amax_part_ptr + part_off + pid
        if n >= BLOCK:
            _adam_tile(
                gp,
                pp,
                mp,
                vp,
                rp,
                idx,
                n,
                s,
                lr,
                beta1,
                beta2,
                omb1,
                omb2,
                bc1,
                bc2,
                eps,
                decay,
                amax_out,
                MODE,
                HAS_SCALE,
                WRITEBACK,
                False,
                AMAX,
            )
        else:
            _adam_tile(
                gp,
                pp,
                mp,
                vp,
                rp,
                idx,
                n,
                s,
                lr,
                beta1,
                beta2,
                omb1,
                omb2,
                bc1,
                bc2,
                eps,
                decay,
                amax_out,
                MODE,
                HAS_SCALE,
                WRITEBACK,
                True,
                AMAX,
            )

    @triton.jit
    def _seg_max_kernel(part_ptr, lo_ptr, cnt_ptr, slot_ptr, out_ptr, BLOCK: tl.constexpr):
        # out[slot[i]] = max(part[lo[i] : lo[i] + cnt[i]]) (int32, all values >= 0)
        pid = tl.program_id(0)
        lo = tl.load(lo_ptr + pid)
        cnt = tl.load(cnt_ptr + pid)
        slot = tl.load(slot_ptr + pid)
        j = tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        for i in range(0, cnt, BLOCK):
            e = i + j
            acc = tl.maximum(acc, tl.load(part_ptr + lo + e, mask=e < cnt, other=0))
        tl.store(out_ptr + slot + tl.arange(0, 1), tl.max(acc, axis=0))


# -------------------------------------------------------------------------------------------
# Host-side plans
# -------------------------------------------------------------------------------------------
def _i64(values, device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device=device)


def _i32(values, device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=device)


class _L2NormPlan:
    """Replays TE multi_tensor_apply<1> chunking + launch grouping for multi_tensor_l2norm."""

    def __init__(self, tensors: Sequence[torch.Tensor], chunk_size: int):
        device = tensors[0].device
        self.anchor = torch.empty(256, dtype=torch.bfloat16, device=device)
        anchor = self.anchor.data_ptr()
        self.chunk_size = chunk_size
        offs, numels, variants = [], [], []
        for x in tensors:
            ptr, n = x.data_ptr(), x.numel()
            aligned = (n % _TE_ILP == 0) and (chunk_size % _TE_ILP == 0) and (ptr % 8 == 0)
            unit = 8 if ptr % 16 == 0 else (4 if ptr % 8 == 0 else (2 if ptr % 4 == 0 else 1))
            diff = ptr - anchor
            assert diff % 2 == 0 and (diff // 2) % unit == 0
            offs.append(diff // 2 // unit)
            numels.append(n)
            variants.append((aligned, unit))
        chunk_tensor, chunk_idx, launches = [], [], []
        loc_block, loc_tensor, start = 0, 0, 0
        for t, n in enumerate(numels):
            loc_tensor += 1
            nchunks = (n + chunk_size - 1) // chunk_size
            for ch in range(nchunks):
                chunk_tensor.append(t)
                chunk_idx.append(ch)
                loc_block += 1
                tensors_full = loc_tensor == _TE_MAX_TENSORS_DEPTH1 and ch == nchunks - 1
                blocks_full = loc_block == _TE_MAX_BLOCKS
                last_chunk = t == len(numels) - 1 and ch == nchunks - 1
                if tensors_full or blocks_full or last_chunk:
                    launches.append((start, loc_block))
                    start += loc_block
                    loc_block = 0
                    loc_tensor = 0 if ch == nchunks - 1 else 1
        self.num_chunks = len(chunk_tensor)
        by_variant: Dict[Tuple[bool, int], List[int]] = {}
        for c, t in enumerate(chunk_tensor):
            by_variant.setdefault(variants[t], []).append(c)
        self.t_off = _i64(offs, device)
        self.t_numel = _i64(numels, device)
        self.c_tensor = _i32(chunk_tensor, device)
        self.c_idx = _i32(chunk_idx, device)
        self.launch_groups = [(v, _i32(ids, device)) for v, ids in sorted(by_variant.items())]
        self.l_start = _i32([s for s, _ in launches], device)
        self.l_size = _i32([z for _, z in launches], device)
        self.n_launch = len(launches)
        self.partial = torch.empty(self.num_chunks, dtype=torch.float32, device=device)

    def run(self) -> torch.Tensor:
        for (aligned, unit), ids in self.launch_groups:
            _l2norm_chunk_kernel[(ids.numel(),)](
                self.anchor,
                self.t_off,
                self.t_numel,
                self.c_tensor,
                self.c_idx,
                ids,
                self.partial,
                CHUNK=self.chunk_size,
                ROW=_TE_ROW,
                ALIGNED=aligned,
                UNIT=unit,
                UNROLL=_L2_UNROLL,
                num_warps=_L2_WARPS,
            )
        out = torch.empty(1, dtype=torch.float32, device=self.partial.device)
        _l2norm_finalize_kernel[(1,)](
            self.partial,
            self.l_start,
            self.l_size,
            self.n_launch,
            out,
            THREADS=_TE_THREADS,
            num_warps=4,
        )
        return out


class _ElementwisePlan:
    """Tiles a set of equally-sized tensor tuples for the scale / Adam kernels.

    Every tensor is addressed as ``anchor + offset`` (the anchor is a small allocation of this
    plan), so the kernel needs no pointer tables and gets 16-byte alignment hints for the
    tensors whose every list member is 16-byte aligned.
    """

    def __init__(self, tensor_lists: Sequence[Sequence[torch.Tensor]], block: int):
        device = tensor_lists[0][0].device
        self.anchor = torch.empty(64, dtype=torch.float32, device=device)
        anchor = self.anchor.data_ptr()
        self.block = block
        n_lists, n_tensors = len(tensor_lists), len(tensor_lists[0])
        elem = [lst[0].element_size() for lst in tensor_lists]
        offs = [[0] * n_tensors for _ in range(n_lists)]
        numels = []
        tiles: Dict[bool, Tuple[List[int], List[int]]] = {}
        tile_pos = []  # per tensor: (aligned, first tile index within its launch, tile count)
        for t in range(n_tensors):
            n = tensor_lists[0][t].numel()
            numels.append(n)
            diffs = [tensor_lists[d][t].data_ptr() - anchor for d in range(n_lists)]
            aligned = all(diff % 16 == 0 for diff in diffs)
            for d in range(n_lists):
                assert diffs[d] % elem[d] == 0
                unit = 16 // elem[d] if aligned else 1
                offs[d][t] = diffs[d] // elem[d] // unit
            tt, ti = tiles.setdefault(aligned, ([], []))
            ntiles = (n + block - 1) // block
            tile_pos.append((aligned, len(tt), ntiles))
            tt.extend([t] * ntiles)
            ti.extend(range(ntiles))
        self.units = {
            aligned: tuple((16 // e) if aligned else 1 for e in elem) for aligned in (False, True)
        }
        self.n_tensors = n_tensors
        self.off = _i64(offs, device)  # [n_lists, T] row-major
        self.numel = _i64(numels, device)
        self.launches = [
            (aligned, _i32(tt, device), _i32(ti, device)) for aligned, (tt, ti) in tiles.items()
        ]
        # Per-tile outputs (MCORE_OPTIM_WEIGHT_AMAX): launch k writes [launch_off[k], + its tiles).
        self.launch_off = []
        off = 0
        launch_base = {}
        for aligned, tile_t, _ in self.launches:
            self.launch_off.append(off)
            launch_base[aligned] = off
            off += tile_t.numel()
        self.total_tiles = off
        self.tensor_tiles = [(launch_base[a] + first, cnt) for a, first, cnt in tile_pos]
        self.amax = {}  # id(ParamAmaxSet) -> (partials, seg lo, seg cnt, seg slot, slots)

    def amax_tables(self, amax_set, tensors):
        key = id(amax_set)
        tab = self.amax.get(key)
        if tab is None:
            if _capturing():
                return None
            device = self.anchor.device
            lo, cnt, slot = [], [], []
            slots = []
            for t, x in enumerate(tensors):
                s = amax_set.slot_of_shard.get((x.data_ptr(), x.numel()))
                if s is None:
                    continue
                first, n = self.tensor_tiles[t]
                lo.append(first)
                cnt.append(n)
                slot.append(s)
                slots.append(s)
            partials = torch.zeros(max(1, self.total_tiles), dtype=torch.int32, device=device)
            tab = (partials, _i32(lo, device), _i32(cnt, device), _i32(slot, device), slots)
            self.amax[key] = tab
        return tab

    def views(self, dtypes):
        return [self.anchor.view(dt) for dt in dtypes]


_L2_PLANS: Dict[tuple, _L2NormPlan] = {}
_EW_PLANS: Dict[tuple, _ElementwisePlan] = {}
# Plans are never evicted: a captured CUDA graph keeps pointing at a plan's tables and scratch.
# Training reuses the same gradient / parameter / state buffers, so only a handful exist.


def _plan_key(tensor_lists) -> tuple:
    return tuple(
        (tuple(x.data_ptr() for x in lst), tuple(x.numel() for x in lst)) for lst in tensor_lists
    )


def _cached(cache: dict, key, build):
    plan = cache.get(key)
    if plan is None:
        if _capturing():
            return None
        plan = build()
        cache[key] = plan
    return plan


def _flat_ok(x: torch.Tensor, dtype: torch.dtype) -> bool:
    return (
        (type(x) is torch.Tensor or isinstance(x, torch.nn.Parameter))
        and x.is_cuda
        and x.dtype == dtype
        and x.is_contiguous()
    )


# -------------------------------------------------------------------------------------------
# Public entry points
# -------------------------------------------------------------------------------------------
def multi_tensor_l2norm(tensors: Sequence[torch.Tensor], chunk_size: int = 2048 * 32):
    """Bitwise replacement of ``multi_tensor_applier(tex.multi_tensor_l2norm, buf, [tensors],
    False)[0]`` for bf16 tensors. Returns None (caller falls back) if not applicable."""
    if not HAVE_TRITON or chunk_size % _TE_ROW != 0:
        return None
    tensors = [x for x in tensors if x.numel() > 0]
    if not tensors or not all(_flat_ok(x, torch.bfloat16) for x in tensors):
        return None
    plan = _cached(
        _L2_PLANS, (chunk_size,) + _plan_key([tensors]), lambda: _L2NormPlan(tensors, chunk_size)
    )
    if plan is None:
        return None
    return plan.run()


def multi_tensor_scale_(tensors: Sequence[torch.Tensor], scale: torch.Tensor) -> bool:
    """Bitwise replacement of ``multi_tensor_applier(tex.multi_tensor_scale_tensor, buf,
    [tensors, tensors], scale)`` for bf16 tensors (in place). Returns False if not applicable."""
    if not HAVE_TRITON or not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
        return False
    tensors = [x for x in tensors if x.numel() > 0]
    if not tensors:
        return True
    if not all(_flat_ok(x, torch.bfloat16) for x in tensors):
        return False
    plan = _cached(
        _EW_PLANS,
        ("scale", _SCALE_BLOCK) + _plan_key([tensors]),
        lambda: _ElementwisePlan([tensors], _SCALE_BLOCK),
    )
    if plan is None:
        return False
    (base_g,) = plan.views([torch.bfloat16])
    for aligned, tile_t, tile_i in plan.launches:
        (ug,) = plan.units[aligned]
        _scale_kernel[(tile_t.numel(),)](
            base_g,
            plan.off,
            plan.numel,
            tile_t,
            tile_i,
            scale,
            UG=ug,
            BLOCK=plan.block,
            num_warps=_SCALE_WARPS,
        )
    return True


def fused_adam_supported(adam) -> bool:
    """Whether `adam` is a TE FusedAdam configured like the precision-aware distributed
    optimizer with param remainders (the only configuration the fast kernel implements)."""
    if not HAVE_TRITON:
        return False
    try:
        from transformer_engine.pytorch.optimizers import FusedAdam
    except ImportError:
        return False
    return (
        isinstance(adam, FusedAdam)
        and not adam.capturable
        and adam.master_weights
        and adam.store_param_remainders
        and adam.master_weight_dtype == torch.float32
        and adam.exp_avg_dtype == torch.float32
        and adam.exp_avg_sq_dtype == torch.float32
    )


def _adam_param_ok(adam, p) -> Optional[bool]:
    """True: handled, None: skipped (no grad), False: unsupported -> fall back."""
    if not _flat_ok(p, torch.bfloat16):
        return False
    grad = getattr(p, "decoupled_grad", None) if adam.use_decoupled_grad else p.grad
    if grad is None:
        return None
    if not _flat_ok(grad, torch.bfloat16) or grad.numel() != p.numel():
        return False
    state = adam.state[p]
    if len(state) != 0:
        for name, dt in (
            ("exp_avg", torch.float32),
            ("exp_avg_sq", torch.float32),
            ("master_param", torch.int16),
        ):
            s = state.get(name)
            if s is None or not _flat_ok(s, dt) or s.numel() != p.numel():
                return False
    return True


def fused_adam_step(adam, grad_scale: Optional[torch.Tensor] = None, amax_set=None) -> bool:
    """Bitwise replacement of ``adam.step()`` (TE FusedAdam, store_param_remainders) that
    optionally first applies the clip-by-norm scale ``grad_scale`` (fp32 [1] tensor) to the
    gradients exactly as ``multi_tensor_scale_tensor`` would. Returns False without touching
    anything if the configuration is not supported (caller must then do it the TE way).

    ``amax_set`` (a ``param_amax.ParamAmaxSet``, MCORE_OPTIM_WEIGHT_AMAX=1): additionally write, for
    every updated shard that has an amax slot, max |updated bf16 shard| into the set's buffer and
    mark the slot covered (the caller zeroes the buffer before and all-reduces it after)."""
    if not fused_adam_supported(adam):
        return False
    if grad_scale is not None and (
        not isinstance(grad_scale, torch.Tensor) or grad_scale.dtype != torch.float32
    ):
        return False
    from torch.distributed._tensor import DTensor

    per_group = []
    for group in adam.param_groups:
        handled = []
        for p in group["params"]:
            if isinstance(p, DTensor):
                return False
            ok = _adam_param_ok(adam, p)
            if ok is False:
                return False
            if ok:
                handled.append(p)
        per_group.append(handled)
    if _capturing():
        # state init and plan construction allocate; only replay already-planned steps.
        for group in adam.param_groups:
            if any(len(adam.state[p]) == 0 for p in group["params"]):
                return False

    writeback = os.environ.get("MCORE_FAST_OPTIM_STEP_GRAD_WRITEBACK", "0") == "1"
    for group, handled in zip(adam.param_groups, per_group):
        # Same step bookkeeping as FusedAdam.step (non-capturable).
        if "step" in group:
            group["step"] += 1
        else:
            group["step"] = 1
        if len(group["params"]) == 0:
            continue
        for p in group["params"]:
            if len(adam.state[p]) == 0:
                adam.initialize_state(p, True)
        handled = [p for p in handled if p.numel() > 0]
        if not handled:
            continue
        grads = [p.decoupled_grad if adam.use_decoupled_grad else p.grad for p in handled]
        lists = [
            grads,
            handled,
            [adam.state[p]["exp_avg"] for p in handled],
            [adam.state[p]["exp_avg_sq"] for p in handled],
            [adam.state[p]["master_param"] for p in handled],
        ]
        plan = _cached(
            _EW_PLANS,
            ("adam", _ADAM_BLOCK) + _plan_key(lists),
            lambda: _ElementwisePlan(lists, _ADAM_BLOCK),
        )
        if plan is None:
            raise RuntimeError("fast optimizer step: missing plan under CUDA graph capture")
        beta1, beta2 = group["betas"]
        b1, b2 = _f32(beta1), _f32(beta2)
        step = group["step"]
        if group["bias_correction"]:
            # multi_tensor_adam_param_remainder_cuda: float(1 - std::pow(float beta, int step))
            bc1 = _f32(1.0 - math.pow(b1, step))
            bc2 = _f32(1.0 - math.pow(b2, step))
        else:
            bc1 = bc2 = 1.0
        base_g, base_p, base_m, base_v, base_r = plan.views(
            [torch.bfloat16, torch.int16, torch.float32, torch.float32, torch.int16]
        )
        amax_tab = plan.amax_tables(amax_set, handled) if amax_set is not None else None
        if amax_set is not None and amax_tab is None:
            raise RuntimeError("fast optimizer step: missing amax tables under CUDA graph capture")
        if amax_tab is not None and not amax_tab[4]:
            amax_tab = None  # no shard of this group has an amax slot
        for k, (aligned, tile_t, tile_i) in enumerate(plan.launches):
            ug, up, um, uv, ur = plan.units[aligned]
            _adam_param_remainder_kernel[(tile_t.numel(),)](
                base_g,
                base_p,
                base_m,
                base_v,
                base_r,
                plan.off,
                plan.numel,
                tile_t,
                tile_i,
                plan.n_tensors,
                grad_scale if grad_scale is not None else plan.anchor,
                _f32(group["lr"]),
                b1,
                b2,
                bc1,
                bc2,
                _f32(group["eps"]),
                _f32(group["weight_decay"]),
                amax_tab[0] if amax_tab is not None else plan.anchor,
                plan.launch_off[k] if amax_tab is not None else 0,
                UG=ug,
                UP=up,
                UM=um,
                UV=uv,
                UR=ur,
                MODE=int(adam.adam_w_mode),
                HAS_SCALE=grad_scale is not None,
                WRITEBACK=writeback,
                BLOCK=plan.block,
                AMAX=amax_tab is not None,
                num_warps=_ADAM_WARPS,
            )
        if amax_tab is not None:
            partials, seg_lo, seg_cnt, seg_slot, slots = amax_tab
            _seg_max_kernel[(seg_lo.numel(),)](
                partials, seg_lo, seg_cnt, seg_slot, amax_set.buf, BLOCK=1024, num_warps=4
            )
            amax_set.covered.update(slots)
    return True
