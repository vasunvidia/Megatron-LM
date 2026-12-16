# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""owner_mxfp8_param_gather at large data parallelism: bucket-end padding.

Every rank's shard of an owner-MXFP8 bucket must be a multiple of 16 elements (one E8M0 scale
byte per 16 elements in the scale planes; _OwnerBucket asserts it). With the plain DP padding
(lcm(dp, 128)) that holds for DP <= 8 only; at DP 64 a shard is only a multiple of 2. With
owner_mxfp8_param_gather the bucket ends are padded to lcm(16 * dp, 128), which is the same
divisor for every DP that divides 8 (the layout of the small runs does not change).

Covered here:
  * the divisor: unchanged for DP 1/2/4/8 (with and without the NCCL busbw padding), a multiple
    of 16 * DP and 128 otherwise; the parameter layout at DP 8 is identical with the flag on/off;
  * owner MXFP8 bucket construction and the per-rank quantize plan at SIMULATED DP 24, 48 and 64
    (one GPU, a size/rank stand-in for the process group): construction asserts with the old
    padding and passes with the new one; every simulated rank quantizes its shard from its own
    BF16 elements only (garbage elsewhere), the band exchange is emulated as the byte-wise SUM of
    every rank's exchange buffer and the all-gather as the concatenation of the ranks' shards; the
    assembled MXFP8 data, scale planes and BF16 bytes are bitwise equal to a full quantize.
"""

import contextlib
import os
import types

import pytest
import torch

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.param_layout import bucket_end_divisor

try:
    from megatron.core.distributed import owner_mxfp8_param_gather as omx

    HAVE_TE = omx.HAVE_TE
except ImportError:
    HAVE_TE = False


@pytest.fixture(autouse=True)
def _device():
    # Under torchrun every process runs these single-process tests on its own GPU.
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))


@pytest.mark.parametrize("busbw", [False, True])
def test_divisor_unchanged_up_to_dp8(busbw):
    for dp in (1, 2, 4, 8):
        assert bucket_end_divisor(dp, busbw, owner_mxfp8=True) == bucket_end_divisor(dp, busbw)


@pytest.mark.parametrize("busbw", [False, True])
def test_divisor_owner_multiple(busbw):
    for dp in (3, 6, 12, 16, 24, 32, 48, 64, 72, 128, 256):
        d = bucket_end_divisor(dp, busbw, owner_mxfp8=True)
        assert d % (16 * dp) == 0 and d % 128 == 0 and d % bucket_end_divisor(dp, busbw) == 0
    assert bucket_end_divisor(64, False, owner_mxfp8=True) == 1024
    assert bucket_end_divisor(64, False) == 128
    assert bucket_end_divisor(24, False, owner_mxfp8=True) == 384
    assert bucket_end_divisor(48, False, owner_mxfp8=True) == 768


def _ddp_config(owner):
    return types.SimpleNamespace(
        pad_buckets_for_high_nccl_busbw=False, owner_mxfp8_param_gather=owner
    )


def _meta_params(shapes):
    return [torch.nn.Parameter(torch.empty(s, device="meta", dtype=torch.bfloat16)) for s in shapes]


# gpt-oss-20b-like per-layer shapes (qkv, proj, router, grouped expert fc1/fc2 flattened, norms).
_GPT_OSS_LIKE = [
    (5120, 2880),
    (2880, 4096),
    (32, 2880),
    (32 * 5760, 2880),
    (32 * 2880, 2880),
    (2880,),
]


@pytest.mark.parametrize("dp", [1, 2, 4, 8])
def test_layout_unchanged_up_to_dp8(dp):
    params = _meta_params(_GPT_OSS_LIKE * 3 + [(201088, 2880)])
    a = DistributedOptimizer._compute_per_buffer_param_layout(
        params, 4 * 10**8, dp, _ddp_config(False)
    )
    b = DistributedOptimizer._compute_per_buffer_param_layout(
        params, 4 * 10**8, dp, _ddp_config(True)
    )
    assert a.bucket_indices == b.bucket_indices
    assert a.param_index_map == b.param_index_map


def _layouts_with_old_violation(dp):
    """A gpt-oss-like param list (plus one small param whose size is searched) on which the old
    layout gives some bucket a shard that is not a multiple of 16; returns (old, new) layouts."""
    for extra in range(64, 64 * 64, 64):
        params = _meta_params(_GPT_OSS_LIKE * 3 + [(201088, 2880), (extra,)])
        old = DistributedOptimizer._compute_per_buffer_param_layout(
            params, 4 * 10**8, dp, _ddp_config(False)
        )
        if any(((e - s) // dp) % 16 for s, e in old.bucket_indices):
            new = DistributedOptimizer._compute_per_buffer_param_layout(
                params, 4 * 10**8, dp, _ddp_config(True)
            )
            return old, new
    raise AssertionError(f"no violating layout found at DP {dp}")


@pytest.mark.parametrize("dp", [48, 64])
def test_layout_owner_shards_at_large_dp(dp):
    # lcm(dp, 128) / dp is not a multiple of 16 at DP 48 and 64: the old layout can assert there.
    old, new = _layouts_with_old_violation(dp)
    for s, e in new.bucket_indices:
        assert (e - s) % dp == 0 and ((e - s) // dp) % 16 == 0
    # Only the padding grows (< one divisor per bucket); the params keep their buckets.
    assert len(new.bucket_indices) == len(old.bucket_indices)
    d = bucket_end_divisor(dp, False, owner_mxfp8=True)
    for (s0, e0), (s1, e1) in zip(old.bucket_indices, new.bucket_indices):
        assert 0 <= (e1 - s1) - (e0 - s0) < d
    assert {p: v[2] for p, v in old.param_index_map.items()} == {
        p: v[2] for p, v in new.param_index_map.items()
    }


def test_layout_dp24_needs_no_extra_padding():
    # lcm(24, 128) = 384 = 16 * 24: the plain padding already gives 16-element shards.
    assert bucket_end_divisor(24, False, owner_mxfp8=True) == bucket_end_divisor(24, False) == 384


# ------------------------------------------------------------------------------------------------
# Simulated large-DP owner MXFP8 buffer (one GPU)
# ------------------------------------------------------------------------------------------------

COLS = 256
OWNER_ROWS = (1024, 768, 1280)  # multiples of 32, not all of 128
# A non-owner BF16 param, not a multiple of 64; with it the 2nd bucket ends at 791616 -> 791680 with the
# plain 128 padding, a DP 64 shard of 12370 elements (= 2 mod 16): the old layout asserts.
BF16_NUMEL = 5131
BUCKET_SIZE = 600_000


class _Net(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.w0 = torch.nn.Parameter(values[0].clone())
        self.b = torch.nn.Parameter(values[1].clone())
        self.w1 = torch.nn.Parameter(values[2].clone())
        self.w2 = torch.nn.Parameter(values[3].clone())


def _values(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shapes = [(OWNER_ROWS[0], COLS), (BF16_NUMEL,), (OWNER_ROWS[1], COLS), (OWNER_ROWS[2], COLS)]
    out = []
    for s in shapes:
        v = torch.randn(s, generator=g, device="cuda")
        if len(s) == 2:  # some rows with a large dynamic range, as in test_owner_mxfp8_param_gather
            v[::7] *= 100.0
        out.append(v.bfloat16())
    return out


class _Group:
    def __init__(self, size, rank):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _stub_buffer(net, dp, rank, owner_padding):
    """The fields OwnerMXFP8BufferState reads from a _ParamAndGradBuffer, laid out by the
    distributed optimizer's layout code (the code under test)."""
    omx.convert_params_to_owner_mxfp8(net, ("w*",))
    params = list(net.parameters())
    layout = DistributedOptimizer._compute_per_buffer_param_layout(
        params, BUCKET_SIZE, dp, _ddp_config(owner_padding)
    )
    numel = layout.bucket_indices[-1][1]
    data = torch.zeros(numel, dtype=torch.bfloat16, device="cuda")
    buf = types.SimpleNamespace(
        data_parallel_group=_Group(dp, rank), numel=numel, grad_data=data, param_data=data
    )
    # BF16 (non-owner) params: side storage, as _ParamAndGradBuffer does for owner buffers.
    buf.owner_bf16_offsets, side_numel = {}, 0
    bf16_params = sorted(
        (p for p in params if not omx.is_owner_mxfp8_param(p)),
        key=lambda p: layout.param_index_map[p][0],
    )
    for p in bf16_params:
        buf.owner_bf16_offsets[p] = side_numel
        side_numel += (p.data.nelement() + 63) // 64 * 64
    buf.owner_bf16_storage = torch.zeros(side_numel, dtype=torch.bfloat16, device="cuda")
    for p in bf16_params:
        o = buf.owner_bf16_offsets[p]
        view = buf.owner_bf16_storage[o : o + p.data.nelement()]
        view.copy_(p.data.view(-1))
        p.data = view.view(p.data.shape)
    buf.buckets = []
    for bucket_id, (b_start, b_end) in enumerate(layout.bucket_indices):
        members = [p for p in params if layout.param_index_map[p][2] == bucket_id]
        buf.buckets.append(
            types.SimpleNamespace(
                offset=b_start,
                grad_data=data[b_start:b_end],
                param_data=data[b_start:b_end],
                params_list=members,
                param_to_index={
                    p: (
                        layout.param_index_map[p][0] - b_start,
                        layout.param_index_map[p][1] - b_start,
                    )
                    for p in members
                },
                owner_mx=None,
            )
        )
    return buf, layout


def _global_param_data(net, layout, numel, values):
    """`values` laid out at the layout's offsets (what the optimizer step writes, all ranks)."""
    out = torch.zeros(numel, dtype=torch.bfloat16, device="cuda")
    for p, v in zip(net.parameters(), values):
        s, e, _ = layout.param_index_map[p]
        out[s:e] = v.view(-1)
    return out


def _planes(state):
    return [
        state.rowwise_plane,
        state.columnwise_plane,
        state.row_scale_plane,
        state.col_scale_plane,
    ]


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required")
def test_old_padding_asserts_at_dp64():
    net = _Net(_values(1))
    buf, layout = _stub_buffer(net, 64, 0, owner_padding=False)
    assert any(((e - s) // 64) % 16 for s, e in layout.bucket_indices)  # precondition
    with pytest.raises(AssertionError):
        omx.OwnerMXFP8BufferState(buf, contextlib.nullcontext)


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required")
@pytest.mark.parametrize("dp", [8, 24, 48, 64])
def test_simulated_dp_owner_quantize_bitwise(dp):
    init, new = _values(1), _values(2)
    states, layouts = [], []
    for rank in range(dp):
        net = _Net(init)
        buf, layout = _stub_buffer(net, dp, rank, owner_padding=True)
        state = omx.OwnerMXFP8BufferState(buf, contextlib.nullcontext)
        for ob in state.buckets:
            assert ob.shard_size % 16 == 0 and ob.shard_size * dp == ob.bucket.grad_data.numel()
        states.append((net, buf, state))
        layouts.append(layout)
    assert all(l.bucket_indices == layouts[0].bucket_indices for l in layouts)
    numel = states[0][1].numel
    target = _global_param_data(states[0][0], layouts[0], numel, new)

    # Optimizer output: each rank holds the new BF16 values in its shards only (garbage elsewhere).
    g = torch.Generator(device="cuda").manual_seed(3)
    for rank, (_, buf, state) in enumerate(states):
        buf.param_data.copy_(torch.randn(numel, generator=g, device="cuda").bfloat16() * 1e4)
        for ob in state.buckets:
            lo = ob.bucket.offset + rank * ob.shard_size
            buf.param_data[lo : lo + ob.shard_size] = target[lo : lo + ob.shard_size]
    n_tiles = sum(len(ob.tiles) for _, _, st in states for ob in st.buckets)
    assert n_tiles > 0  # shard boundaries inside 128-row tiles
    # Band exchange (all_reduce SUM over bytes: one non-zero contributor per byte) + local work.
    for _, _, st in states:
        omx._stage_exchange([st])
    if states[0][2].exchange is not None:
        total = torch.zeros_like(states[0][2].exchange_bytes, dtype=torch.int32)
        for _, _, st in states:
            total += st.exchange_bytes.to(torch.int32)
        assert int(total.max()) <= 255
        for _, _, st in states:
            st.exchange_bytes.copy_(total.to(torch.uint8))
    for _, _, st in states:
        omx._quantize_local([st])
        omx._quantize_tiles([st])
    # All-gather: concatenate the ranks' shards of every plane.
    assembled = [torch.zeros_like(t) for t in _planes(states[0][2])]
    for rank, (_, _, st) in enumerate(states):
        for ob in st.buckets:
            lo = ob.bucket.offset + rank * ob.shard_size
            hi = lo + ob.shard_size
            for out, plane, div in zip(assembled, _planes(st), (1, 1, 16, 16)):
                out[lo // div : hi // div] = plane[lo // div : hi // div]

    # Reference: one state with the new values everywhere, full quantize (no plan, no exchange).
    ref_net = _Net(init)
    ref_buf, _ = _stub_buffer(ref_net, dp, 0, owner_padding=True)
    ref = omx.OwnerMXFP8BufferState(ref_buf, contextlib.nullcontext)
    ref_buf.param_data.copy_(target)
    for p, v in zip(ref_net.parameters(), new):
        if not omx.is_owner_mxfp8_param(p):
            p.data.copy_(v)
    ref.requantize_full()
    for i, (a, b) in enumerate(zip(assembled, _planes(ref))):
        diff = (a != b).sum().item()
        assert diff == 0, f"plane {i}: {diff} bytes differ at simulated DP {dp}"
