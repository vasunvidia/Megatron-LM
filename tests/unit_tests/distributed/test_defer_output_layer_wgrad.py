# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""TransformerConfig.defer_output_layer_wgrad / output_layer_own_grad_bucket.

The GPT output layer's weight-gradient GEMM runs at the end of the backward pass (after every
other bucket group started its grad reduce) and its bucket's grad reduce right after it; the
output weight can get a DDP bucket of its own. Deferral alone is bitwise neutral (same GEMM, same
operands, same buffer layout). Checked for one or several micro-batches, with and without the
distributed optimizer and overlap_grad_reduce, with the reduce_scatter_with_fp32_accumulation
drain chain, under pipeline parallelism, and for a training step captured in a CUDA graph.

The runs compared bit for bit use --deterministic-mode's recipe, as the bit-exact correctness
tests do (tests/unit_tests/determinism/correctness): its environment (NCCL ring reductions,
deterministic TE attention, a fixed cuBLAS workspace), set at import, before NCCL and cuBLAS read
it; TransformerConfig.deterministic_mode; and torch's deterministic algorithms (the MoE permute
and unpermute index ops).
"""

import os

import pytest
import torch

import megatron.core.distributed.param_and_grad_buffer as pgb
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.deferred_wgrad import DEFERRED_WGRAD_ATTR, DeferredWeightGrad
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.training.determinism import apply_determinism_env
from tests.unit_tests.test_utilities import Utils

apply_determinism_env(os.environ)

try:
    import fused_weight_gradient_mlp_cuda  # noqa: F401

    HAVE_WGRAD_FUSION = True
except ImportError:
    HAVE_WGRAD_FUSION = False

pytestmark = pytest.mark.skipif(
    not HAVE_WGRAD_FUSION, reason="needs apex fused_weight_gradient_mlp_cuda"
)


@pytest.fixture(autouse=True)
def _deterministic_algorithms():
    """torch.use_deterministic_algorithms as BitExactRunner sets it, restored after the test."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


NUM_LAYERS = 2
NUM_EXPERTS = 4
VOCAB = 512
SEQ = 64
MBS = 2


def _bits(t):
    return t.detach().view({4: torch.int32, 2: torch.int16, 8: torch.int64}[t.element_size()])


def _init_microbatches(num_microbatches=1, micro_batch_size=MBS, pipeline_parallel_size=1):
    data_parallel_size = Utils.world_size // pipeline_parallel_size
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(
        rank=Utils.rank,
        rampup_batch_size=None,
        global_batch_size=micro_batch_size * data_parallel_size * num_microbatches,
        micro_batch_size=micro_batch_size,
        data_parallel_size=data_parallel_size,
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


def _gpt_moe(defer, own_bucket, pre_process=True, post_process=True, **config_overrides):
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
        deterministic_mode=True,
        defer_output_layer_wgrad=defer,
        output_layer_own_grad_bucket=own_bucket,
        **config_overrides,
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
        pre_process=pre_process,
        post_process=post_process,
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
    bucket_size=100_000,
    monkeypatch=None,
):
    """Train `steps` iterations of `num_microbatches` micro-batches (or a list with each step's
    count); returns ddp, model, per-step (grad buffers, losses) and, with monkeypatch, the
    per-step grad-reduce start order."""
    config, model = _gpt_moe(defer, own_bucket)
    with torch.no_grad():
        if not _INIT_PARAMS:
            _INIT_PARAMS.update({n: p.detach().clone() for n, p in model.named_parameters()})
        else:
            for n, p in model.named_parameters():
                p.copy_(_INIT_PARAMS[n])
    ddp_config = DistributedDataParallelConfig(
        **{"overlap_grad_reduce": True, "bucket_size": bucket_size, **ddp_kwargs}
    )
    ddp = DistributedDataParallel(config, ddp_config, model)
    recorder = _StartOrder(monkeypatch) if monkeypatch is not None else None
    out, orders = [], []
    for step in range(steps):
        ddp.zero_grad_buffer()
        if recorder is not None:
            recorder.order = []
        losses = []
        step_microbatches = (
            num_microbatches[step] if isinstance(num_microbatches, list) else num_microbatches
        )
        for mb in range(step_microbatches):
            tokens, position_ids, labels = _batch(step, mb)
            if mb < step_microbatches - 1:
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


def _differing_params(ddp, index, r, g):
    """The params of grad buffer `index` of `ddp` whose gradients differ, with their counts."""
    buffer = (ddp.buffers + ddp.expert_parallel_buffers)[index]
    names = {param: name for name, param in ddp.module.named_parameters()}
    diff = _bits(r) != _bits(g)
    return [
        f"{names.get(param, '?')} (bucket {bucket_id}): {int(diff[start:end].sum())}"
        for param, (start, end, bucket_id) in buffer.param_index_map.items()
        if bool(diff[start:end].any())
    ]


def _assert_bitwise(ref, got, ddp=None):
    """With `ddp` (the DDP of `got`), a mismatch names the params whose gradients differ."""
    for step, ((rb, rl), (gb, gl)) in enumerate(zip(ref, got)):
        for index, (r, g) in enumerate(zip(rb, gb)):
            assert not torch.isnan(g).any(), step
            assert torch.equal(_bits(r), _bits(g)), (
                step,
                index,
                int((_bits(r) != _bits(g)).sum()),
                _differing_params(ddp, index, r, g) if ddp is not None else None,
            )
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
    @pytest.mark.parametrize("use_distributed_optimizer", [True, False])
    def test_gpt_moe_bitwise_and_order(self, own_bucket, use_distributed_optimizer, monkeypatch):
        """Deferred vs inline (same bucket layout): reduced grad buffers and losses bitwise equal;
        from the second step the GEMM runs when the other bucket groups started their grad reduce
        and the output weight's group starts last."""
        _init_microbatches()
        common = dict(use_distributed_optimizer=use_distributed_optimizer)
        _, _, ref, _ = _run_gpt(common, False, own_bucket)
        ddp, model, got, orders = _run_gpt(common, True, own_bucket, monkeypatch=monkeypatch)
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
        # Without a drain chain nothing is linked, with or without the deferral.
        assert all(g.previous_grad_reduce_bucket_group is None for g in groups)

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

    @pytest.mark.parametrize("microbatches", [[1, 2, 1], [2, 1, 2]])
    def test_gpt_moe_microbatch_count_changes_bitwise(self, microbatches):
        """The number of micro-batches changes between steps (e.g. batch-size ramp-up): the
        deferred GEMM of a no_sync micro-batch releases no grad ready, so the output weight counts
        one grad ready per step, as without the deferral; bitwise equal to inline."""
        _init_microbatches()
        common = dict(use_distributed_optimizer=True)
        steps = len(microbatches)
        _, _, ref, _ = _run_gpt(common, False, True, steps=steps, num_microbatches=microbatches)
        ddp, model, got, _ = _run_gpt(
            common, True, True, steps=steps, num_microbatches=microbatches
        )
        _assert_bitwise(ref, got, ddp)
        weight = model.output_layer.weight
        assert ddp.param_to_bucket_group[weight].golden_per_param_grad_ready_counts[weight] == 1
        stats = getattr(weight, DEFERRED_WGRAD_ATTR).stats
        assert stats["deferred"] == sum(microbatches)
        assert stats["run_next_defer"] == sum(microbatches) - steps
        assert stats["run_finish"] == 1 and stats["run_trigger"] == steps - 1

    def test_gpt_moe_distributed_optimizer_instances_bitwise(self):
        """Two distributed optimizer instances: the grad reduces start synchronously on the
        communication stream (no handle), and the deferred GEMM still runs in the backward pass
        once the other bucket groups started theirs; bitwise equal to inline."""
        if Utils.world_size < 4 or Utils.world_size % 2:
            pytest.skip("needs an even world size of at least 4")
        Utils.initialize_model_parallel(num_distributed_optimizer_instances=2)
        _init_microbatches()
        common = dict(use_distributed_optimizer=True, num_distributed_optimizer_instances=2)
        _, _, ref, _ = _run_gpt(common, False, True)
        ddp, model, got, _ = _run_gpt(common, True, True)
        _assert_bitwise(ref, got, ddp)
        stats = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR).stats
        assert stats["run_finish"] == 1 and stats["run_trigger"] == 2

    @pytest.mark.parametrize("num_microbatches", [1, 2])
    def test_gpt_moe_without_overlap_grad_reduce_bitwise(self, num_microbatches):
        """overlap_grad_reduce=False: no grad reduce starts in the backward pass, so the last
        deferred GEMM of each step runs in finish_grad_sync, before the synchronous reduces."""
        _init_microbatches(num_microbatches=num_microbatches)
        common = dict(use_distributed_optimizer=True, overlap_grad_reduce=False)
        _, _, ref, _ = _run_gpt(common, False, True, num_microbatches=num_microbatches)
        _, model, got, _ = _run_gpt(common, True, True, num_microbatches=num_microbatches)
        _assert_bitwise(ref, got)
        stats = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR).stats
        assert stats["run_finish"] == 3 and stats["run_trigger"] == 0
        assert stats["run_next_defer"] == 3 * (num_microbatches - 1)

    @pytest.mark.parametrize("own_bucket", [False, True])
    def test_gpt_moe_fp32_accumulation_drain_chain_relinked(self, own_bucket, monkeypatch):
        """reduce_scatter_with_fp32_accumulation links each bucket group to its dispatch
        predecessor; with the deferral the chain is re-linked in dispatch order (the deferred
        group last, after the last other group) and the gradients stay bitwise equal."""
        _init_microbatches()
        common = dict(use_distributed_optimizer=True, reduce_scatter_with_fp32_accumulation=True)
        ref_ddp, _, ref, _ = _run_gpt(common, False, own_bucket)
        stock_links = [g.previous_grad_reduce_bucket_group for g in ref_ddp.bucket_groups]
        assert stock_links[0] is None and all(link is not None for link in stock_links[1:])
        ddp, model, got, orders = _run_gpt(common, True, own_bucket, monkeypatch=monkeypatch)
        _assert_bitwise(ref, got)
        group = ddp.param_to_bucket_group[model.output_layer.weight]
        others = [g for g in ddp.bucket_groups if g is not group]
        assert group.previous_grad_reduce_bucket_group is others[-1]
        assert others[0].previous_grad_reduce_bucket_group is None
        for a, b in zip(others[:-1], others[1:]):
            assert b.previous_grad_reduce_bucket_group is a
        for order in orders[1:]:
            assert order[-1] is group

    @pytest.mark.parametrize("defer,own_bucket", [(False, False), (False, True), (True, True)])
    def test_replays_bitwise(self, defer, own_bucket):
        """Two identical runs (the harness itself, the own-bucket layout, the deferral) reduce
        bitwise-identical gradients."""
        _init_microbatches()
        common = dict(use_distributed_optimizer=True)
        _, _, ref, _ = _run_gpt(common, defer, own_bucket, steps=2)
        ddp, _, got, _ = _run_gpt(common, defer, own_bucket, steps=2)
        _assert_bitwise(ref, got, ddp)

    def test_zero_grad_buffer_drops_pending(self):
        """A backward pass without finish_grad_sync leaves a pending GEMM; zero_grad_buffer drops
        it, so the next step's gradients equal the inline run's (nothing stale is added)."""
        _init_microbatches()
        results = []
        for defer in (False, True):
            config, model = _gpt_moe(defer, True)
            with torch.no_grad():
                if not _INIT_PARAMS:
                    _INIT_PARAMS.update(
                        {n: p.detach().clone() for n, p in model.named_parameters()}
                    )
                for n, p in model.named_parameters():
                    p.copy_(_INIT_PARAMS[n])
            ddp = DistributedDataParallel(
                config,
                DistributedDataParallelConfig(
                    overlap_grad_reduce=True, use_distributed_optimizer=True
                ),
                model,
            )
            ddp.zero_grad_buffer()
            tokens, position_ids, labels = _batch(0)
            ddp(tokens, position_ids, None, labels=labels).float().sum().backward()
            deferred = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR, None)
            if defer:
                assert deferred.pending  # first batch: would run only in finish_grad_sync
            ddp.zero_grad_buffer()
            tokens, position_ids, labels = _batch(1)
            ddp(tokens, position_ids, None, labels=labels).float().sum().backward()
            ddp.finish_grad_sync()
            torch.cuda.synchronize()
            if defer:
                assert deferred.stats["run_next_defer"] == 0
            results.append([b.grad_data.clone() for b in ddp.buffers + ddp.expert_parallel_buffers])
        for r, g in zip(*results):
            assert torch.equal(_bits(r), _bits(g)), int((_bits(r) != _bits(g)).sum())

    @pytest.mark.parametrize("own_bucket", [False, True])
    def test_cuda_graph_captured_step_bitwise(self, own_bucket):
        """Forward, backward and finish_grad_sync of one step captured in a CUDA graph (as a
        full-iteration graph does): the deferred GEMM and the grad reduces it releases are
        captured where they ran, and replay gives the inline eager step's gradients bitwise.
        The MoE layers drop and pad to capacity, as in a captured step: the dropless dispatcher
        synchronizes with the host."""
        _init_microbatches()
        results = []
        for defer in (False, True):
            config, model = _gpt_moe(
                defer,
                own_bucket,
                moe_expert_capacity_factor=1.0,
                moe_pad_expert_input_to_capacity=True,
            )
            with torch.no_grad():
                if not _INIT_PARAMS:
                    _INIT_PARAMS.update(
                        {n: p.detach().clone() for n, p in model.named_parameters()}
                    )
                for n, p in model.named_parameters():
                    p.copy_(_INIT_PARAMS[n])
            # DDP built, warmed up and captured on one stream, as a full-iteration graph does
            # (_ddp_wrap builds DDP on the capture stream): the grad-reduce hooks then run, and
            # their reduce-scatters are captured, on it.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                ddp = DistributedDataParallel(
                    config,
                    DistributedDataParallelConfig(
                        overlap_grad_reduce=True,
                        use_distributed_optimizer=True,
                        bucket_size=100_000,
                    ),
                    model,
                )
            tokens, position_ids, labels = (t.clone() for t in _batch(0))

            def step():
                loss = ddp(tokens, position_ids, None, labels=labels)
                loss.float().sum().backward()
                ddp.finish_grad_sync()
                return loss

            # Eager warm-up steps (the first one marks the end of the first batch).
            with torch.cuda.stream(side):
                for _ in range(2):
                    ddp.zero_grad_buffer()
                    step()
            torch.cuda.current_stream().wait_stream(side)
            if not defer:
                torch.cuda.synchronize()
                results.append(
                    [b.grad_data.clone() for b in ddp.buffers + ddp.expert_parallel_buffers]
                )
                continue
            deferred = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR)
            ddp.zero_grad_buffer()
            # Captured as FullCudaGraphWrapper captures: thread-local capture errors (the NCCL
            # watchdog thread queries events during the capture).
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                step()
            assert deferred.stats["run_trigger"] >= 2  # run by the hooks, also during capture
            for _ in range(2):
                ddp.zero_grad_buffer()
                graph.replay()
            torch.cuda.synchronize()
            results.append([b.grad_data.clone() for b in ddp.buffers + ddp.expert_parallel_buffers])
        for r, g in zip(*results):
            assert torch.equal(_bits(r), _bits(g)), int((_bits(r) != _bits(g)).sum())


class TestDeferOutputLayerWgradPipeline:
    """PP=2 with the 1F1B schedule and overlap_grad_reduce: the last stage's deferred GEMM runs
    at the next micro-batch's defer or at the end of the backward pass, bitwise equal to inline."""

    PP = 2
    NUM_MICROBATCHES = 4

    def teardown_method(self, method):
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()

    def _run(self, defer):
        Utils.initialize_model_parallel(pipeline_model_parallel_size=self.PP)
        pre_process = parallel_state.is_pipeline_first_stage()
        post_process = parallel_state.is_pipeline_last_stage()
        config, model = _gpt_moe(
            defer,
            True,
            pre_process=pre_process,
            post_process=post_process,
            pipeline_model_parallel_size=self.PP,
            pipeline_dtype=torch.bfloat16,
        )
        with torch.no_grad():
            generator = torch.Generator(device="cuda").manual_seed(7)
            for _, p in sorted(model.named_parameters()):
                p.copy_(torch.randn(p.shape, generator=generator, device="cuda") * 0.02)
        ddp = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(
                overlap_grad_reduce=True, use_distributed_optimizer=True, bucket_size=100_000
            ),
            model,
        )
        config.no_sync_func = ddp.no_sync
        config.finalize_model_grads_func = finalize_model_grads

        def forward_step(iterator, model):
            tokens, position_ids, labels = next(iterator)
            output = model(tokens, position_ids, None, labels=labels)

            def loss_func(losses):
                loss = losses.float().sum()
                return loss, {"loss": loss.detach().clone()}

            return output, loss_func

        results = []
        for step in range(2):
            ddp.zero_grad_buffer()
            batches = iter([_batch(step, mb) for mb in range(self.NUM_MICROBATCHES)])
            losses = get_forward_backward_func()(
                forward_step_func=forward_step,
                data_iterator=batches,
                model=[ddp],
                num_microbatches=self.NUM_MICROBATCHES,
                seq_length=SEQ,
                micro_batch_size=MBS,
                forward_only=False,
            )
            torch.cuda.synchronize()
            results.append(
                (
                    [b.grad_data.clone() for b in ddp.buffers + ddp.expert_parallel_buffers],
                    [item["loss"] for item in losses],
                )
            )
        stats = None
        if post_process:
            deferred = getattr(model.output_layer.weight, DEFERRED_WGRAD_ATTR, None)
            stats = dict(deferred.stats) if deferred is not None else {}
        Utils.destroy_model_parallel()
        return results, stats

    def test_pipeline_bitwise(self):
        if Utils.world_size % self.PP:
            pytest.skip(f"needs a world size divisible by {self.PP}")
        _init_microbatches(num_microbatches=self.NUM_MICROBATCHES, pipeline_parallel_size=self.PP)
        ref, _ = self._run(False)
        got, stats = self._run(True)
        _assert_bitwise(ref, got)
        if stats is not None:
            assert stats["deferred"] == 2 * self.NUM_MICROBATCHES
            assert stats["run_next_defer"] == 2 * (self.NUM_MICROBATCHES - 1)
