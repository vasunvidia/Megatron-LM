# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Stack n1 composition: fp4_expert_param_layout / fp4_expert_param_gather (NVFP4 item #1) with
defer_output_layer_wgrad + output_layer_own_grad_bucket (NVFP4 item #8).

At EP=1 the expert weights share the DDP buffer with the dense params, so the buffer holding the
GPT output weight is laid out by compute_fp4_expert_param_layout. That layout honours the output
weight's grad_reduce_own_bucket tag with the stock rule (a bucket closed before and after it):

* GPT-OSS shapes (24 layers x 32 experts at 2944, dense params, vocab 201088) at DP 8 and 64: with
  the tag the output weight is alone in bucket 0; every expert bucket is unchanged (same sizes,
  whole weights per shard); without the tag it shares bucket 0 with the final norm.
* A GPT MoE model under DDP with the FP4 layout (layout only, BF16): deferred vs inline output
  wgrad bitwise (reduced grad buffers, losses), with and without the own bucket, with and without
  pacing (max_in_flight_grad_reduces=1, drain chain re-linked with the deferred group last); the
  output weight's group starts its grad reduce last and holds only the output weight.
"""

import pytest
import torch

import tests.unit_tests.distributed.test_defer_output_layer_wgrad as dtest
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed import fp4_expert_param_gather as fp4ag
from megatron.core.distributed.deferred_wgrad import DEFERRED_WGRAD_ATTR
from megatron.core.num_microbatches_calculator import destroy_num_microbatches_calculator
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from tests.unit_tests.test_utilities import Utils

H, H_PAD, VOCAB, LAYERS, EXPERTS = 2880, 2944, 201088, 24, 32


def _gpt_oss_meta_params(own_bucket):
    """Module-order params of GPT-OSS 20B at EP=1 (one buffer), experts tagged as DDP does."""

    def mk(*shape):
        return torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta"))

    params = [mk(VOCAB, H)]  # embedding
    for layer in range(LAYERS):
        params += [mk(H), mk(5120, H), mk(H, 4096), mk(H), mk(EXPERTS, H)]
        key = f"decoder.layers.{layer}.mlp.experts"
        for fc, shape in ((1, (2 * H_PAD, H_PAD)), (2, (H_PAD, H_PAD))):
            for e in range(EXPERTS):
                p = mk(*shape)
                setattr(p, fp4ag.FP4_EXPERT_TAG_ATTR, (key, e, fc))
                params.append(p)
    params.append(mk(H))  # final norm
    out = mk(VOCAB, H)
    if own_bucket:
        out.grad_reduce_own_bucket = True
    params.append(out)
    return params, out


def _layout(params, dp):
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, fp4_expert_param_layout=True
    )
    return DistributedOptimizer._compute_per_buffer_param_layout(
        params, 768_000_000, dp, ddp_config
    )


def _expert_buckets(layout, params):
    ids = sorted({layout.param_index_map[p][2] for p in params if fp4ag.fp4_expert_tag(p)})
    return [layout.bucket_indices[b][1] - layout.bucket_indices[b][0] for b in ids]


@pytest.mark.parametrize("dp", [8, 64])
def test_fp4_layout_honours_output_own_bucket(dp):
    params, out = _gpt_oss_meta_params(own_bucket=True)
    layout = _layout(params, dp)
    ref_params, ref_out = _gpt_oss_meta_params(own_bucket=False)
    ref = _layout(ref_params, dp)

    # Own bucket: bucket 0 holds the output weight alone.
    bid = layout.param_index_map[out][2]
    assert bid == 0
    assert [p for p in params if layout.param_index_map[p][2] == bid] == [out]
    # Without the tag it shares stock bucket 0 with the final norm and, when an FP4 bucket holds
    # several layers (DP64: 2), with the dense params of the layers before the first expert group
    # is emitted (layer 23's norms / attention / router); never with expert weights.
    ref_b0 = [p for p in ref_params if ref.param_index_map[p][2] == 0]
    assert ref_b0[-1] is ref_out and len(ref_b0) == (2 if dp == 8 else 7)
    assert all(fp4ag.fp4_expert_tag(p) is None for p in ref_b0)
    assert len(layout.bucket_indices) == len(ref.bucket_indices) + 1
    # Expert buckets unchanged; whole weights per shard; buckets contiguous and divisible by DP.
    assert _expert_buckets(layout, params) == _expert_buckets(ref, ref_params)
    for p in params:
        s, e, b = layout.param_index_map[p]
        bs, be = layout.bucket_indices[b]
        assert bs <= s < e <= be and (be - bs) % dp == 0
        if fp4ag.fp4_expert_tag(p) is not None:
            shard = (be - bs) // dp
            assert (s - bs) // shard == (e - 1 - bs) // shard
    for (a0, a1), (b0, b1) in zip(layout.bucket_indices, layout.bucket_indices[1:]):
        assert a1 == b0


@pytest.mark.skipif(not dtest.HAVE_WGRAD_FUSION, reason="needs apex fused_weight_gradient_mlp_cuda")
class TestDeferWithFp4Layout:
    def setup_method(self, method):
        Utils.initialize_model_parallel()
        dtest._INIT_PARAMS.clear()

    def teardown_method(self, method):
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("own_bucket", [False, True])
    @pytest.mark.parametrize("pacing", [False, True])
    def test_gpt_moe_fp4_layout_deferred_bitwise(self, own_bucket, pacing, monkeypatch):
        dtest._init_microbatches()
        common = dict(use_distributed_optimizer=True, fp4_expert_param_layout=True)
        if pacing:
            common["max_in_flight_grad_reduces"] = 1
        _, _, ref, _ = dtest._run_gpt(common, False, own_bucket)
        ddp, model, got, orders = dtest._run_gpt(common, True, own_bucket, monkeypatch=monkeypatch)
        dtest._assert_bitwise(ref, got)

        weight = model.output_layer.weight
        assert getattr(weight, DEFERRED_WGRAD_ATTR).attached
        # The FP4 layout is in force on the buffer that holds the output weight.
        tagged = [p for p in model.parameters() if fp4ag.fp4_expert_tag(p) is not None]
        assert tagged
        buffer = next(b for b in ddp.buffers if weight in b.param_index_map)
        assert all(p in buffer.param_index_map for p in tagged)
        for p in tagged:
            b = buffer.param_index_map[p][2]
            assert all(
                fp4ag.fp4_expert_tag(q) is not None
                for q, (_, _, qb) in buffer.param_index_map.items()
                if qb == b
            )
        group = ddp.param_to_bucket_group[weight]
        if own_bucket:
            assert group.params == {weight} and len(group.buckets) == 1
        for order in orders[1:]:
            assert order[-1] is group
        if pacing:
            others = [g for g in ddp.bucket_groups if g is not group]
            assert group.previous_grad_reduce_bucket_group is others[-1]
            for g in ddp.bucket_groups:
                assert not getattr(g, "_out_of_order_dispatch_logged", False)
