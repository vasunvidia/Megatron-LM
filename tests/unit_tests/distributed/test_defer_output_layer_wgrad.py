# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""TransformerConfig.defer_output_layer_wgrad / output_layer_own_grad_bucket.

The GPT output layer's weight-gradient GEMM runs at the end of the backward pass (after every
other bucket group started its grad reduce) and its bucket's grad reduce right after it; the
output weight can get a DDP bucket of its own. Deferral alone is bitwise neutral (same GEMM, same
operands, same buffer layout), for one or several micro-batches, with and without the distributed
optimizer, skip_grad_zero (NaN-poisoned buffers) and inside stack i's full-iteration CUDA graph
(deferred in-graph flat Adam, first-needed order, owner_mx, per-bucket grad norm).
"""

import pytest
import torch

import megatron.core.distributed.param_and_grad_buffer as pgb
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.deferred_wgrad import DEFERRED_WGRAD_ATTR, DeferredWeightGrad
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from tests.unit_tests.test_utilities import Utils

try:
    import fused_weight_gradient_mlp_cuda  # noqa: F401

    HAVE_WGRAD_FUSION = True
except ImportError:
    HAVE_WGRAD_FUSION = False

pytestmark = pytest.mark.skipif(
    not HAVE_WGRAD_FUSION, reason="needs apex fused_weight_gradient_mlp_cuda"
)

NUM_LAYERS = 2
NUM_EXPERTS = 4
VOCAB = 512
SEQ = 64
MBS = 2


def _bits(t):
    return t.detach().view({4: torch.int32, 2: torch.int16, 8: torch.int64}[t.element_size()])


def _init_microbatches(num_microbatches=1, micro_batch_size=MBS):
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(
        rank=Utils.rank,
        rampup_batch_size=None,
        global_batch_size=micro_batch_size * Utils.world_size * num_microbatches,
        micro_batch_size=micro_batch_size,
        data_parallel_size=Utils.world_size,
    )


# ----------------------------------------------------------------------------------------------
# Config validation, tagging, bucket layout
# ----------------------------------------------------------------------------------------------

_BASE = dict(num_layers=1, hidden_size=64, num_attention_heads=4, bf16=True)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(gradient_accumulation_fusion=False), "gradient_accumulation_fusion"),
        (
            dict(
                gradient_accumulation_fusion=True,
                sequence_parallel=True,
                tensor_model_parallel_size=2,
            ),
            "sequence_parallel",
        ),
        (
            dict(
                gradient_accumulation_fusion=True,
                defer_embedding_wgrad_compute=True,
                pipeline_model_parallel_size=2,
                pipeline_dtype=torch.bfloat16,
                num_layers=2,
            ),
            "defer_embedding_wgrad_compute",
        ),
        (
            dict(
                gradient_accumulation_fusion=True,
                fp8="e4m3",
                fp8_recipe="mxfp8",
                fp8_output_proj=True,
            ),
            "fp8_output_proj",
        ),
    ],
)
def test_config_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TransformerConfig(**{**_BASE, **kwargs}, defer_output_layer_wgrad=True)


def test_config_defaults_and_fprop_only_allowed():
    config = TransformerConfig(**_BASE)
    assert not config.defer_output_layer_wgrad and not config.output_layer_own_grad_bucket
    TransformerConfig(
        **_BASE,
        gradient_accumulation_fusion=True,
        defer_output_layer_wgrad=True,
        fp8="e4m3",
        fp8_recipe="mxfp8",
        fp8_output_proj_fprop_only=True,
    )


class _P:
    """A stand-in parameter for the layout functions (numel + attributes)."""

    def __init__(self, numel, own=False):
        self.data = torch.empty(numel, device="meta")
        if own:
            self.grad_reduce_own_bucket = True


@pytest.mark.parametrize("distopt", [True, False])
def test_own_bucket_layout(distopt):
    """Reverse order: the tagged param (registered last) is alone in bucket 0 and every param
    keeps its buffer offset (sizes are multiples of the 128-element bucket-end padding of the
    distributed optimizer at DP1); the params after
    it re-pack into buckets from its end."""
    sizes = [
        128,
        128,
        128,
        256,
        128,
        256,
    ]  # registration order; the last one is the "output weight"

    def layout(tag):
        params = [_P(n) for n in sizes[:-1]] + [_P(sizes[-1], own=tag)]
        if distopt:
            ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
            lay = DistributedOptimizer._compute_per_buffer_param_layout(params, 300, 1, ddp_config)
        else:
            lay = pgb._compute_default_per_buffer_param_layout(params, 300)
        return params, lay

    p0, base = layout(False)
    p1, own = layout(True)
    # stock: 256 + 128 = 384 >= 300 closes bucket 0 -> the output weight shares it
    assert base.bucket_indices == [(0, 384), (384, 768), (768, 1024)]
    assert base.param_index_map[p0[-2]][2] == 0
    # own: bucket 0 = the output weight alone, then 128 + 256 and 128 + 128 + 128
    assert own.bucket_indices == [(0, 256), (256, 640), (640, 1024)]
    assert own.param_index_map[p1[-1]][2] == 0
    assert all(own.param_index_map[p][2] >= 1 for p in p1[:-1])
    for a, b in zip(p0, p1):
        assert base.param_index_map[a][:2] == own.param_index_map[b][:2]
    # the tag on a param in the middle: closes the bucket before and after it
    params = [_P(128), _P(128, own=True), _P(128)]
    if distopt:
        lay = DistributedOptimizer._compute_per_buffer_param_layout(
            params, 10_000, 1, DistributedDataParallelConfig(use_distributed_optimizer=True)
        )
    else:
        lay = pgb._compute_default_per_buffer_param_layout(params, 10_000)
    assert lay.bucket_indices == [(0, 128), (128, 256), (256, 384)]


# ----------------------------------------------------------------------------------------------
# GPT MoE model under DDP
# ----------------------------------------------------------------------------------------------


def _gpt_moe(defer, own_bucket):
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=NUM_LAYERS,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        num_moe_experts=NUM_EXPERTS,
        moe_ffn_hidden_size=128,
        moe_router_topk=2,
        moe_router_pre_softmax=True,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32",
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        normalization="RMSNorm",
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_backend=AttnBackend.unfused,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=True,
        defer_output_layer_wgrad=defer,
        output_layer_own_grad_bucket=own_bucket,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(
            num_experts=NUM_EXPERTS, moe_grouped_gemm=True, qk_layernorm=True
        ),
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        share_embeddings_and_output_weights=False,
        position_embedding_type="rope",
    ).cuda()
    return config, model


def _batch(step, mb=0):
    generator = torch.Generator(device="cuda").manual_seed(1234 + 17 * step + 5 * mb + Utils.rank)
    tokens = torch.randint(0, VOCAB, (MBS, SEQ), device="cuda", generator=generator)
    position_ids = torch.arange(SEQ, device="cuda").expand(MBS, -1)
    return tokens, position_ids, torch.roll(tokens, -1, dims=1)


_INIT_PARAMS = {}


class _StartOrder:
    """Records the bucket groups in the order their grad reduce starts."""

    def __init__(self, monkeypatch):
        self.order = []
        orig = pgb._ParamAndGradBucketGroup.start_grad_sync
        rec = self

        def start_grad_sync(group, *args, **kwargs):
            rec.order.append(group)
            return orig(group, *args, **kwargs)

        monkeypatch.setattr(pgb._ParamAndGradBucketGroup, "start_grad_sync", start_grad_sync)


def _run_gpt(
    ddp_kwargs,
    defer,
    own_bucket,
    steps=3,
    num_microbatches=1,
    poison=False,
    bucket_size=100_000,
    monkeypatch=None,
):
    """Train `steps` iterations; returns ddp, model, per-step (grad buffers, losses) and, with
    monkeypatch, the per-step grad-reduce start order."""
    config, model = _gpt_moe(defer, own_bucket)
    with torch.no_grad():
        if not _INIT_PARAMS:
            _INIT_PARAMS.update({n: p.detach().clone() for n, p in model.named_parameters()})
        else:
            for n, p in model.named_parameters():
                p.copy_(_INIT_PARAMS[n])
    ddp_config = DistributedDataParallelConfig(
        overlap_grad_reduce=True, bucket_size=bucket_size, **ddp_kwargs
    )
    ddp = DistributedDataParallel(config, ddp_config, model)
    recorder = _StartOrder(monkeypatch) if monkeypatch is not None else None
    out, orders = [], []
    for step in range(steps):
        ddp.zero_grad_buffer()
        if poison and step > 0:
            for buffer in ddp.buffers + ddp.expert_parallel_buffers:
                for _, (start, end, _) in buffer.param_index_map.items():
                    buffer.grad_data[start:end].fill_(float("nan"))
        if recorder is not None:
            recorder.order = []
        losses = []
        for mb in range(num_microbatches):
            tokens, position_ids, labels = _batch(step, mb)
            if mb < num_microbatches - 1:
                with ddp.no_sync():
                    loss = ddp(tokens, position_ids, None, labels=labels)
                    loss.float().sum().backward()
            else:
                loss = ddp(tokens, position_ids, None, labels=labels)
                loss.float().sum().backward()
            losses.append(loss.detach().float().sum())
        ddp.finish_grad_sync()
        torch.cuda.synchronize()
        out.append(
            ([b.grad_data.clone() for b in ddp.buffers + ddp.expert_parallel_buffers], losses)
        )
        if recorder is not None:
            orders.append(list(recorder.order))
    return ddp, model, out, orders


def _assert_bitwise(ref, got):
    for step, ((rb, rl), (gb, gl)) in enumerate(zip(ref, got)):
        for r, g in zip(rb, gb):
            assert not torch.isnan(g).any(), step
            assert torch.equal(_bits(r), _bits(g)), (step, int((_bits(r) != _bits(g)).sum()))
        for r, g in zip(rl, gl):
            assert torch.equal(_bits(r), _bits(g)), step


class TestDeferOutputLayerWgradGPT:
    def setup_method(self, method):
        Utils.initialize_model_parallel()
        _INIT_PARAMS.clear()

    def teardown_method(self, method):
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()

    def test_tagging_and_inline_without_ddp(self):
        _, model = _gpt_moe(defer=True, own_bucket=True)
        weight = model.output_layer.weight
        deferred = getattr(weight, DEFERRED_WGRAD_ATTR)
        assert isinstance(deferred, DeferredWeightGrad) and not deferred.attached
        assert weight.grad_reduce_own_bucket
        assert not hasattr(model.embedding.word_embeddings.weight, DEFERRED_WGRAD_ATTR)
        _, plain = _gpt_moe(defer=False, own_bucket=False)
        assert not hasattr(plain.output_layer.weight, DEFERRED_WGRAD_ATTR)
        assert not getattr(plain.output_layer.weight, "grad_reduce_own_bucket", False)

    @pytest.mark.parametrize("own_bucket", [False, True])
    @pytest.mark.parametrize("skip_grad_zero", [False, True])
    @pytest.mark.parametrize("use_distributed_optimizer", [True, False])
    def test_gpt_moe_bitwise_and_order(
        self, own_bucket, skip_grad_zero, use_distributed_optimizer, monkeypatch
    ):
        """Deferred vs inline (same bucket layout): reduced grad buffers and losses bitwise equal
        (NaN-poisoned buffers with skip_grad_zero); from the second step the GEMM runs when the
        other bucket groups started their grad reduce and the output weight's group starts last."""
        _init_microbatches()
        common = dict(
            use_distributed_optimizer=use_distributed_optimizer,
            skip_grad_zero_single_microbatch=skip_grad_zero,
        )
        _, _, ref, _ = _run_gpt(common, False, own_bucket, poison=skip_grad_zero)
        ddp, model, got, orders = _run_gpt(
            common, True, own_bucket, poison=skip_grad_zero, monkeypatch=monkeypatch
        )
        _assert_bitwise(ref, got)
        weight = model.output_layer.weight
        deferred = getattr(weight, DEFERRED_WGRAD_ATTR)
        assert deferred.attached
        assert deferred.stats["deferred"] == 3
        assert deferred.stats["run_finish"] == 1  # first batch: no grad reduce from the hooks
        assert deferred.stats["run_trigger"] == 2
        group = ddp.param_to_bucket_group[weight]
        groups = ddp.bucket_groups + ddp.expert_parallel_bucket_groups
        assert len(groups) > 2
        for order in orders[1:]:
            assert len(order) == len(groups)
            assert order[-1] is group
        if own_bucket:
            assert group.params == {weight} and len(group.buckets) == 1
            assert len(group.buckets[0].params) == 1
        else:
            assert len(group.params) > 1

    def test_gpt_moe_multi_microbatch_bitwise(self):
        """Two micro-batches (no_sync): the first one's deferred GEMM runs when the second
        defers; bitwise equal to inline."""
        _init_microbatches(num_microbatches=2)
        common = dict(use_distributed_optimizer=True)
        _, _, ref, _ = _run_gpt(common, False, True, num_microbatches=2)
        _, model, got, _ = _run_gpt(common, True, True, num_microbatches=2)
        _assert_bitwise(ref, got)
        stats = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR).stats
        assert stats["deferred"] == 6 and stats["run_next_defer"] == 3
        assert stats["run_finish"] + stats["run_trigger"] == 3

    @pytest.mark.parametrize("own_bucket", [False, True])
    @pytest.mark.parametrize("skip_grad_zero", [False, True])
    def test_gpt_moe_pacing_bitwise_and_linkage(self, own_bucket, skip_grad_zero, monkeypatch):
        """max_in_flight_grad_reduces=1 (pacing): the drain chain is re-linked in dispatch order
        (deferred group last, its predecessor the last other group), no group dispatches before
        its linked predecessor, and the deferred run is bitwise equal to the inline one."""
        _init_microbatches()
        common = dict(
            use_distributed_optimizer=True,
            max_in_flight_grad_reduces=1,
            skip_grad_zero_single_microbatch=skip_grad_zero,
        )
        _, _, ref, _ = _run_gpt(common, False, own_bucket, poison=skip_grad_zero)
        ddp, model, got, orders = _run_gpt(
            common, True, own_bucket, poison=skip_grad_zero, monkeypatch=monkeypatch
        )
        _assert_bitwise(ref, got)
        weight = model.output_layer.weight
        group = ddp.param_to_bucket_group[weight]
        others = [g for g in ddp.bucket_groups if g is not group]
        assert group.previous_grad_reduce_bucket_group is others[-1]
        assert others[0].previous_grad_reduce_bucket_group is None
        for a, b in zip(others[:-1], others[1:]):
            assert b.previous_grad_reduce_bucket_group is a
        for g in ddp.bucket_groups + ddp.expert_parallel_bucket_groups:
            assert not getattr(g, "_out_of_order_dispatch_logged", False)
        for order in orders[1:]:
            assert order[-1] is group

    def test_harness_off_vs_off_bitwise(self):
        _init_microbatches()
        _, _, ref, _ = _run_gpt(dict(use_distributed_optimizer=True), False, False, steps=2)
        _, _, got, _ = _run_gpt(dict(use_distributed_optimizer=True), False, False, steps=2)
        _assert_bitwise(ref, got)

    def test_zero_grad_buffer_drops_pending(self):
        _init_microbatches()
        config, model = _gpt_moe(True, True)
        ddp = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(overlap_grad_reduce=True, use_distributed_optimizer=True),
            model,
        )
        ddp.zero_grad_buffer()
        tokens, position_ids, labels = _batch(0)
        ddp(tokens, position_ids, None, labels=labels).float().sum().backward()
        deferred = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR)
        assert deferred.pending  # first batch: runs only in finish_grad_sync
        ddp.zero_grad_buffer()
        assert not deferred.pending


# ----------------------------------------------------------------------------------------------
# Stack i in one full-iteration CUDA graph: deferred in-graph flat Adam (+ first-needed order),
# owner_mx, per-bucket grad-norm partials, skip_grad_zero; output-layer wgrad deferred.
# ----------------------------------------------------------------------------------------------

try:
    from tests.unit_tests.optimizer import test_flat_adam_in_graph_owner_mxfp8 as owner_test
    from tests.unit_tests.optimizer.test_flat_adam_deferred_in_graph import (
        HAVE_CAPTURABLE_FLAT_ADAM,
        _init_one_microbatch,
        _Loop,
        _reset_graph_state,
    )

    HAVE_STACK_I = owner_test.HAVE_TE and HAVE_CAPTURABLE_FLAT_ADAM
except ImportError:
    HAVE_STACK_I = False


class _Head(torch.nn.Module):
    """Megatron's ColumnParallelLinear with fused wgrad accumulation (the GPT output layer)."""

    def __init__(self, in_features, out_features, defer, own_bucket):
        super().__init__()
        from megatron.core.model_parallel_config import ModelParallelConfig
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        config = ModelParallelConfig(
            gradient_accumulation_fusion=True, params_dtype=torch.bfloat16, bf16=True
        )
        self.linear = ColumnParallelLinear(
            in_features,
            out_features,
            config=config,
            init_method=torch.nn.init.xavier_normal_,
            bias=False,
            gather_output=False,
        )
        if own_bucket:
            self.linear.weight.grad_reduce_own_bucket = True
        if defer:
            setattr(self.linear.weight, DEFERRED_WGRAD_ATTR, DeferredWeightGrad("head"))

    def forward(self, x):
        return self.linear(x)[0]


def _stack_i(mode, skip_grad_zero, defer, own_bucket, steps=7):
    from megatron.core import full_cuda_graph
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    torch.manual_seed(1234)
    net = owner_test._Net()
    net.head = _Head(owner_test.OUT, 96, defer, own_bucket)
    net = net.cuda()
    with torch.no_grad():
        generator = torch.Generator(device="cuda").manual_seed(77)
        net.big.copy_(torch.randn(net.big.shape, generator=generator, device="cuda") * 0.1)
        net.head.linear.weight.copy_(
            torch.randn(net.head.linear.weight.shape, generator=generator, device="cuda") * 0.05
        )
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=300000,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        owner_mxfp8_param_gather=True,
        owner_mxfp8_param_name_patterns=owner_test.CONVERTED,
        skip_grad_zero_single_microbatch=skip_grad_zero,
    )
    stream = full_cuda_graph.get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, net
        )
    torch.cuda.current_stream().wait_stream(stream)
    optimizer_config = OptimizerConfig(
        optimizer="adam",
        lr=1e-2,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-5,
        bf16=True,
        use_distributed_optimizer=True,
        overlap_param_gather=True,
        clip_grad=1.0,
        use_flat_bucket_adam=True,
        flat_adam_deferred_in_graph=True,
        flat_adam_in_graph_first_needed_order=mode == "first_needed",
        use_single_launch_grad_norm=True,
        bucket_grad_norm=True,
    )
    optimizer_config.validate()
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    loop = _Loop(model, optimizer, zero_in_graph=not skip_grad_zero)
    losses, norms = [], []
    for step in range(steps):
        loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
    optimizer.flush_deferred_step()
    model.disable_forward_pre_hook(param_sync=True)
    torch.cuda.synchronize()
    return model, optimizer, losses, norms


@pytest.mark.skipif(not HAVE_STACK_I, reason="needs TE MXFP8, flat Adam tests")
@pytest.mark.parametrize("own_bucket", [False, True])
@pytest.mark.parametrize("skip_grad_zero", [False, True])
@pytest.mark.parametrize("mode", ["deferred", "first_needed"])
def test_stack_i_full_iteration_graph_bitwise(mode, skip_grad_zero, own_bucket):
    """Warm-up, capture at step 2, replays: losses, grad norms, params (MXFP8 owner storage), main
    params and moments bitwise equal with the head's wgrad deferred (same bucket layout)."""
    from megatron.core import full_cuda_graph

    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    try:
        _reset_graph_state()
        _init_one_microbatch()
        ref_model, ref_opt, ref_losses, ref_norms = _stack_i(
            mode, skip_grad_zero, False, own_bucket
        )
        _reset_graph_state()
        full_cuda_graph._shared_capture_stream = None
        model, opt, losses, norms = _stack_i(mode, skip_grad_zero, True, own_bucket)
        weight = model.module.head.linear.weight
        stats = getattr(weight, DEFERRED_WGRAD_ATTR).stats
        # eager steps 0 (first batch: finish_grad_sync), 1 and the capture (2) run Python; the
        # replays run the captured GEMM without host work.
        assert stats["deferred"] == 3, stats
        assert stats["run_finish"] == 1 and stats["run_trigger"] == 2, stats
        assert full_cuda_graph.FullCudaGraphWrapper.cuda_graph["training"] is not None
        group = model.param_to_bucket_group[weight]
        if own_bucket:
            assert group.params == {weight}
        else:
            assert len(group.params) > 1
        assert min(float(x) for x in ref_norms[1:4]) > 1.0  # clipping active
        for step, (a, b) in enumerate(zip(ref_losses, losses)):
            assert torch.equal(_bits(a), _bits(b)), f"loss {step}"
        for step, (a, b) in enumerate(zip(ref_norms, norms)):
            assert torch.equal(_bits(a), _bits(b)), f"norm {step}"
        owner_test._assert_snapshots_equal(
            owner_test._snapshot(ref_model, ref_opt), owner_test._snapshot(model, opt)
        )
    finally:
        _reset_graph_state()
        full_cuda_graph._shared_capture_stream = None
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
