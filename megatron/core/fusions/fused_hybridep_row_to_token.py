# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from unittest.mock import MagicMock

import torch
from packaging import version

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    if version.parse(triton.__version__) < version.parse("3.4.0") and not torch.cuda.is_available():
        HAVE_TRITON = False
    else:
        HAVE_TRITON = tl.constexpr(version.parse(triton.__version__) >= version.parse("2.0.0"))
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()


@triton.jit
def _row_to_token_kernel(
    sparse_to_dense_ptr,
    sparse_to_dense_stride,
    dense_to_expert_ptr,
    probs_ptr,
    row_to_token_ptr,
    permuted_probs_ptr,
    num_tokens,
    num_rows,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_P2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    '''
    One program per BLOCK_T tokens: token t is dense row d = sparse_to_dense[t] and, for every local
    expert e with dense_to_expert[d, e] = p in [0, num_rows), row p of the permutation holds token t
    with weight probs[t, e]. HybridEP gives every routed (token, expert) pair its own row, so the
    scattered stores never collide.
    '''
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_tokens
    dense_row = tl.load(
        sparse_to_dense_ptr + t.to(tl.int64) * sparse_to_dense_stride, mask=t_mask, other=-1
    )
    e = tl.arange(0, NUM_EXPERTS_P2)
    mask = (t_mask & (dense_row >= 0))[:, None] & (e < NUM_EXPERTS)[None, :]
    dest = tl.load(
        dense_to_expert_ptr + dense_row.to(tl.int64)[:, None] * NUM_EXPERTS + e[None, :],
        mask=mask,
        other=-1,
    )
    mask = mask & (dest >= 0) & (dest < num_rows)
    dest = tl.where(mask, dest, 0).to(tl.int64)
    tokens = tl.broadcast_to(t[:, None], (BLOCK_T, NUM_EXPERTS_P2)).to(tl.int32)
    tl.store(row_to_token_ptr + dest, tokens, mask=mask)
    probs = tl.load(
        probs_ptr + t.to(tl.int64)[:, None] * NUM_EXPERTS + e[None, :], mask=mask, other=0.0
    )
    tl.store(permuted_probs_ptr + dest, probs, mask=mask)


def _row_to_token_torch(sparse_to_dense_map, dense_to_expert_map, probs, num_tokens, num_rows):
    '''Reference implementation of hybridep_local_row_to_token (and the fallback without Triton).'''
    dense_row = sparse_to_dense_map[:num_tokens, 0].long()
    dest = dense_to_expert_map.index_select(0, dense_row.clamp(min=0)).long()
    routed = (dense_row >= 0).unsqueeze(1) & (dest >= 0) & (dest < num_rows)
    # Unrouted entries go to distinct dump slots past the end, so the scatter has unique indices.
    dump = num_rows + torch.arange(dest.numel(), device=dest.device).view_as(dest)
    dest = torch.where(routed, dest, dump).view(-1)
    tokens = torch.arange(num_tokens, device=dest.device, dtype=torch.int32)
    tokens = tokens.unsqueeze(1).expand(-1, dense_to_expert_map.size(1)).reshape(-1)
    num_slots = num_rows + dest.numel()
    row_to_token = torch.full((num_slots,), -1, dtype=torch.int32, device=dest.device)
    row_to_token = row_to_token.scatter_(0, dest, tokens)[:num_rows]
    permuted_probs = torch.zeros(num_slots, dtype=torch.float32, device=dest.device)
    permuted_probs = permuted_probs.scatter_(0, dest, probs[:num_tokens].reshape(-1))[:num_rows]
    return row_to_token, permuted_probs


def hybridep_local_row_to_token(
    sparse_to_dense_map: torch.Tensor,
    dense_to_expert_map: torch.Tensor,
    probs: torch.Tensor,
    num_tokens: int,
    num_rows: int,
):
    '''
    Invert the handle of a single-rank (EP=1) HybridEP dispatch.

    Args:
        sparse_to_dense_map (torch.Tensor): [num_token_slots, 1] int32, dense row of every token
            (-1: routed to no expert).
        dense_to_expert_map (torch.Tensor): [num_token_slots, num_local_experts] int32, permuted row
            of every (dense row, local expert) pair (-1: not routed there, or dropped over budget).
        probs (torch.Tensor): [num_tokens, num_local_experts] float32 routing weights.
        num_tokens (int): Number of valid tokens.
        num_rows (int): Number of permuted rows (the dispatch budget).

    Returns:
        row_to_token (torch.Tensor): [num_rows] int32, the token of every permuted row (-1 on the
            padding rows of the expert segments and on the unused rows past them).
        permuted_probs (torch.Tensor): [num_rows] float32, the routing weight of every permuted row
            (0 where row_to_token is -1). Same values as HybridEP's permuted probs.
    '''
    num_experts = dense_to_expert_map.size(1)
    assert (
        probs.dtype == torch.float32 and probs.size(-1) == num_experts
    ), f"probs must be float32 [num_tokens, {num_experts}], got {probs.dtype} {tuple(probs.shape)}"
    if not HAVE_TRITON:
        return _row_to_token_torch(
            sparse_to_dense_map, dense_to_expert_map, probs, num_tokens, num_rows
        )
    device = dense_to_expert_map.device
    row_to_token = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
    permuted_probs = torch.zeros((num_rows,), dtype=torch.float32, device=device)
    if num_tokens == 0 or num_rows == 0:
        return row_to_token, permuted_probs
    block_t = max(1, 1024 // triton.next_power_of_2(num_experts))
    _row_to_token_kernel[(triton.cdiv(num_tokens, block_t),)](
        sparse_to_dense_map,
        sparse_to_dense_map.stride(0),
        dense_to_expert_map.contiguous(),
        probs.contiguous(),
        row_to_token,
        permuted_probs,
        num_tokens,
        num_rows,
        NUM_EXPERTS=num_experts,
        NUM_EXPERTS_P2=triton.next_power_of_2(num_experts),
        BLOCK_T=block_t,
    )
    return row_to_token, permuted_probs


@triton.jit
def _gather_rows_padded_kernel(
    src_ptr,
    src_stride,
    row_to_token_ptr,
    out_ptr,
    num_tokens,
    hidden,
    out_width,
    BLOCK_H: tl.constexpr,
):
    '''
    One program per (output row p, BLOCK_H columns): out[p, :hidden] = src[row_to_token[p]] and
    out[p, hidden:out_width] = 0; a row whose token is outside [0, num_tokens) is all zeros.
    '''
    p = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    token = tl.load(row_to_token_ptr + p)
    valid = (token >= 0) & (token < num_tokens)
    src_row = src_ptr + tl.maximum(token, 0).to(tl.int64) * src_stride
    values = tl.load(src_row + cols, mask=(cols < hidden) & valid, other=0.0)
    tl.store(out_ptr + p.to(tl.int64) * out_width + cols, values, mask=cols < out_width)


def _gather_rows_padded_torch(src, row_to_token, out_width):
    '''Reference implementation of hybridep_local_gather_rows (and the fallback without Triton).'''
    num_tokens, hidden = src.shape
    token = row_to_token.long()
    valid = (token >= 0) & (token < num_tokens)
    out = src.new_zeros((token.numel(), out_width))
    out[valid, :hidden] = src[token[valid]]
    return out


def hybridep_local_gather_rows(src: torch.Tensor, row_to_token: torch.Tensor, out_width: int):
    '''
    Gather the permuted rows of an EP=1 HybridEP dispatch into a wider, zero-padded buffer
    (moe_expert_width_pad_multiple): ``out[p, :H] = src[row_to_token[p]]``, ``out[p, H:] = 0``,
    and rows with ``row_to_token[p] = -1`` (expert padding and unused rows) are all zeros.

    Args:
        src (torch.Tensor): [num_tokens, H] token rows (row stride may exceed H).
        row_to_token (torch.Tensor): [num_rows] int32, from ``hybridep_local_row_to_token``.
        out_width (int): Width of the output rows, >= H.

    Returns:
        torch.Tensor: [num_rows, out_width] with the dtype of ``src``. Pure copies, so the rows are
        bitwise those of HybridEP's permute (whose padding rows are zero as well).
    '''
    assert src.dim() == 2 and src.stride(1) == 1, "src must be [num_tokens, H] with unit stride"
    num_tokens, hidden = src.shape
    assert out_width >= hidden, f"out_width {out_width} < hidden {hidden}"
    assert row_to_token.dim() == 1 and row_to_token.dtype == torch.int32
    num_rows = row_to_token.numel()
    if not HAVE_TRITON:
        return _gather_rows_padded_torch(src, row_to_token, out_width)
    out = torch.empty((num_rows, out_width), dtype=src.dtype, device=src.device)
    if num_rows == 0:
        return out
    block_h = 1024
    _gather_rows_padded_kernel[(num_rows, triton.cdiv(out_width, block_h))](
        src,
        src.stride(0),
        row_to_token.contiguous(),
        out,
        num_tokens,
        hidden,
        out_width,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _absmax_bf16x2(acc, v):
    '''
    Packed max(|acc|, |v|) per bf16 pair (PTX max.xorsign.abs.bf16x2, the instruction of TE's
    grouped Hadamard amax kernel). The sign bit of the result is the xor of the inputs' signs;
    the magnitudes are exact, so the caller reads them through abs().
    '''
    return tl.inline_asm_elementwise(
        "max.xorsign.abs.bf16x2 $0, $1, $2;",
        "=r,r,r",
        [acc, v],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _gather_rows_padded_nvfp4_amax_kernel(
    src_ptr,
    src_stride,
    row_to_token_ptr,
    counts_ptr,
    rht_t_ptr,
    out_ptr,
    amax_row_ptr,
    amax_col_ptr,
    num_tokens,
    num_rows,
    hidden,
    out_width,
    num_groups,
    NUM_GROUPS_P2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    '''
    One program per block of 16 output rows: the rows of _gather_rows_padded_kernel, plus the
    block's contributions to the NVFP4 amaxes of its group (expert):
        amax_row[g] = max |out[p, :]|                       (pre-RHT, row-wise)
        amax_col[g] = max |bf16(R^T @ out[16-row block])|   (post-RHT, column-wise)
    with group g owning rows [cumsum(counts)[g-1], cumsum(counts)[g]). Group boundaries are
    multiples of 16, so a block lies in one group; blocks past the last group add to none. The
    RHT product is one bf16 x bf16 -> fp32 dot per column chunk rounded to bf16 before the abs
    max, as in TE's amax kernel; maxima are exact and order independent, so the result is
    bitwise TE's.
    '''
    pb = tl.program_id(0)
    p0 = pb.to(tl.int64) * 16
    r16 = tl.arange(0, 16)
    rows = p0 + r16
    row_mask = rows < num_rows
    token = tl.load(row_to_token_ptr + rows, mask=row_mask, other=-1)
    valid = (token >= 0) & (token < num_tokens)
    src_rows = tl.maximum(token, 0).to(tl.int64) * src_stride
    out_rows = rows * out_width
    je = tl.arange(0, NUM_GROUPS_P2)
    cnt = tl.load(counts_ptr + je, mask=je < num_groups, other=0).to(tl.int64)
    ends = tl.cumsum(cnt, axis=0)
    g = tl.sum((ends <= p0).to(tl.int32), axis=0)
    rht_t = tl.load(rht_t_ptr + r16[:, None] * 16 + r16[None, :])
    acc_r = tl.zeros([16, BLOCK_H], dtype=tl.bfloat16)
    acc_c = tl.zeros([16, BLOCK_H], dtype=tl.bfloat16)
    for h0 in range(0, out_width, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        x = tl.load(
            src_ptr + src_rows[:, None] + cols[None, :],
            mask=valid[:, None] & (cols < hidden)[None, :],
            other=0.0,
        )
        tl.store(
            out_ptr + out_rows[:, None] + cols[None, :],
            x,
            mask=row_mask[:, None] & (cols < out_width)[None, :],
        )
        y = tl.dot(rht_t, x)
        acc_r = _absmax_bf16x2(acc_r, x)
        acc_c = _absmax_bf16x2(acc_c, y.to(tl.bfloat16))
    if g < num_groups:
        tl.atomic_max(amax_row_ptr + g, tl.max(tl.abs(acc_r.to(tl.float32))))
        tl.atomic_max(amax_col_ptr + g, tl.max(tl.abs(acc_c.to(tl.float32))))


_RHT_T_CACHE = {}


def _rht_transposed(rht_matrix: torch.Tensor) -> torch.Tensor:
    '''R^T, contiguous; cached per matrix (TE's RHT matrices are cached, long-lived tensors).'''
    key = (rht_matrix.data_ptr(), rht_matrix.device)
    cached = _RHT_T_CACHE.get(key)
    if cached is None or cached[0] is not rht_matrix:
        if torch.cuda.is_current_stream_capturing():
            # Not cached: a graph-pool tensor is only written by replays.
            return rht_matrix.t().contiguous()
        cached = (rht_matrix, rht_matrix.t().contiguous())
        _RHT_T_CACHE[key] = cached
    return cached[1]


def hybridep_local_gather_rows_nvfp4_amax(
    src: torch.Tensor,
    row_to_token: torch.Tensor,
    out_width: int,
    tokens_per_expert: torch.Tensor,
    rht_matrix: torch.Tensor,
):
    '''
    ``hybridep_local_gather_rows`` that also returns the per-expert amaxes of the gathered rows
    that TE's grouped NVFP4 quantize with random Hadamard transform would compute in a separate
    pass over them (``nvte_group_hadamard_transform_amax_graph_safe``), bitwise.

    Args:
        src (torch.Tensor): [num_tokens, H] bf16 token rows (row stride may exceed H).
        row_to_token (torch.Tensor): [num_rows] int32, from ``hybridep_local_row_to_token``.
        out_width (int): Width of the output rows, >= H, a multiple of 16.
        tokens_per_expert (torch.Tensor): [E] padded rows per expert on the device (the split
            sizes of the expert GEMMs), each a multiple of 16.
        rht_matrix (torch.Tensor): [16, 16] bf16 RHT matrix R of the NVFP4 quantizers.

    Returns:
        out (torch.Tensor): [num_rows, out_width], bitwise ``hybridep_local_gather_rows``.
        amax (torch.Tensor): [2, E] float32; ``amax[0, e]`` = max |out| over expert e's rows
            (pre-RHT row-wise amax), ``amax[1, e]`` = max |bf16(R^T x_b)| over its 16-row
            blocks x_b (post-RHT column-wise amax); 0 for experts without rows.
    '''
    assert HAVE_TRITON, "hybridep_local_gather_rows_nvfp4_amax needs Triton"
    assert (
        src.dim() == 2 and src.stride(1) == 1 and src.dtype == torch.bfloat16
    ), f"src must be bf16 [num_tokens, H] with unit stride, got {src.dtype} {tuple(src.shape)}"
    num_tokens, hidden = src.shape
    assert out_width >= hidden and out_width % 16 == 0, (hidden, out_width)
    assert row_to_token.dim() == 1 and row_to_token.dtype == torch.int32
    assert tokens_per_expert.dim() == 1 and tokens_per_expert.device == src.device
    assert rht_matrix.shape == (16, 16) and rht_matrix.dtype == torch.bfloat16
    num_rows = row_to_token.numel()
    num_groups = tokens_per_expert.numel()
    out = torch.empty((num_rows, out_width), dtype=src.dtype, device=src.device)
    amax = torch.zeros((2, num_groups), dtype=torch.float32, device=src.device)
    if num_rows == 0 or num_groups == 0:
        return out, amax
    _gather_rows_padded_nvfp4_amax_kernel[(triton.cdiv(num_rows, 16),)](
        src,
        src.stride(0),
        row_to_token.contiguous(),
        tokens_per_expert.contiguous(),
        _rht_transposed(rht_matrix),
        out,
        amax[0],
        amax[1],
        num_tokens,
        num_rows,
        hidden,
        out_width,
        num_groups,
        NUM_GROUPS_P2=max(2, triton.next_power_of_2(num_groups)),
        BLOCK_H=128,
        num_warps=4,
        num_stages=1,
    )
    return out, amax
