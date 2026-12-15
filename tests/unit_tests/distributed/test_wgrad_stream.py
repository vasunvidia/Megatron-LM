# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DistributedDataParallelConfig.wgrad_stream: grad reduces issued from the WGRAD stream.

M1 (DDP): the collectives are issued from the WGRAD stream after it waited on the compute
stream, the compute stream joins it in finish_grad_sync, the output weight can be moved out of
the first bucket (TransformerConfig.output_layer_late_grad_reduce), the capture stream priority.
"""

import os

import pytest
import torch

import megatron.core.distributed.param_and_grad_buffer as pgb
from megatron.core import full_cuda_graph
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.wgrad_stream import destroy_wgrad_stream, get_wgrad_stream
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnBackend
from tests.unit_tests.test_utilities import Utils

try:
    import fused_weight_gradient_mlp_cuda  # noqa: F401

    HAVE_WGRAD_FUSION = True
except ImportError:
    HAVE_WGRAD_FUSION = False

SLEEP_CYCLES = 50_000_000


def _init_microbatches(num_microbatches=1, micro_batch_size=2):
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(
        rank=Utils.rank,
        rampup_batch_size=None,
        global_batch_size=micro_batch_size * Utils.world_size * num_microbatches,
        micro_batch_size=micro_batch_size,
        data_parallel_size=Utils.world_size,
    )


class _SideStreamWgrad(torch.autograd.Function):
    """y = x @ w.t(); backward writes dW into w.main_grad on the WGRAD stream after a long
    sleep, sets grad_added_to_main_grad and hands autograd a dummy: a minimal wgrad producer."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = dy @ w
        ws = get_wgrad_stream()
        ws.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ws.stream):
            torch.cuda._sleep(SLEEP_CYCLES)
            w.main_grad.add_(dy.t() @ x)
        x.record_stream(ws.stream)
        dy.record_stream(ws.stream)
        w.grad_added_to_main_grad = True
        return dx, torch.zeros_like(w)


class _Net(torch.nn.Module):
    def __init__(self, n=4, h=256):
        super().__init__()
        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.randn(h, h, device="cuda") / h**0.5) for _ in range(n)]
        )

    def forward(self, x, side_stream):
        for w in self.weights:
            x = _SideStreamWgrad.apply(x, w) if side_stream else x @ w.t()
            x = torch.tanh(x)
        return x


class TestWgradStreamDDP:
    def setup_method(self, method):
        Utils.initialize_model_parallel()
        destroy_wgrad_stream()

    def teardown_method(self, method):
        destroy_wgrad_stream()
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
        full_cuda_graph._shared_capture_stream = None

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(overlap_grad_reduce=False), "overlap_grad_reduce=False"),
            (
                dict(overlap_grad_reduce=True, num_distributed_optimizer_instances=2),
                "num_distributed_optimizer_instances",
            ),
            (dict(overlap_grad_reduce=True, delay_wgrad_compute=True), "delay_wgrad_compute"),
            (dict(overlap_grad_reduce=True, use_megatron_fsdp=True), "use_megatron_fsdp"),
        ],
    )
    def test_config_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DistributedDataParallelConfig(wgrad_stream=True, **kwargs).validate()
        DistributedDataParallelConfig(wgrad_stream=True, overlap_grad_reduce=True).validate()
        DistributedDataParallelConfig(wgrad_stream=False, overlap_grad_reduce=False).validate()

    def _ddp(self, model, wgrad_stream, use_distributed_optimizer=True, capture_priority=-1):
        config = TransformerConfig(num_attention_heads=1, num_layers=1)
        ddp_config = DistributedDataParallelConfig(
            overlap_grad_reduce=True,
            use_distributed_optimizer=use_distributed_optimizer,
            bucket_size=256 * 256,
            wgrad_stream=wgrad_stream,
            wgrad_stream_capture_priority=capture_priority,
        )
        return DistributedDataParallel(config, ddp_config, model)

    @pytest.mark.parametrize("use_distributed_optimizer", [True, False])
    def test_reduce_waits_on_wgrad_stream_and_is_bitwise(
        self, use_distributed_optimizer, monkeypatch
    ):
        """The wgrads land on the WGRAD stream after a long sleep; every collective is issued
        from that stream and the reduced buffers equal the single-stream reference bitwise."""
        _init_microbatches()
        torch.manual_seed(1)
        x = torch.randn(64, 256, device="cuda") * (1 + Utils.rank)

        def run(wgrad_stream):
            destroy_wgrad_stream()
            torch.manual_seed(0)
            model = _Net()
            ddp = self._ddp(model, wgrad_stream, use_distributed_optimizer)
            assert len(ddp.bucket_groups) == 4
            streams = []
            for name in ("dist_reduce_scatter_func",):
                orig = getattr(pgb, name)

                def rec(*args, _orig=orig, **kw):
                    streams.append(torch.cuda.current_stream().cuda_stream)
                    return _orig(*args, **kw)

                monkeypatch.setattr(pgb, name, rec)
            orig_ar = torch.distributed.all_reduce

            def rec_ar(*args, **kw):
                streams.append(torch.cuda.current_stream().cuda_stream)
                return orig_ar(*args, **kw)

            monkeypatch.setattr(torch.distributed, "all_reduce", rec_ar)
            out = []
            for step in range(3):
                ddp.zero_grad_buffer()
                ddp(x, wgrad_stream).sum().backward()
                ddp.finish_grad_sync()
                torch.cuda.synchronize()
                out.append([b.grad_data.clone() for b in ddp.buffers])
            monkeypatch.undo()
            return out, streams, ddp

        ref, ref_streams, _ = run(False)
        got, got_streams, ddp = run(True)
        ws = get_wgrad_stream()
        assert ws is not None and ddp.wgrad_stream is ws
        # first batch: the reduces are issued in finish_grad_sync, after the join; later steps
        # issue them from the backward hooks. All from the WGRAD stream.
        assert len(got_streams) == len(ref_streams) == 3 * 4
        assert set(got_streams) == {ws.stream.cuda_stream}
        assert ws.stream.cuda_stream not in ref_streams
        assert ws.num_joins == 3 and ws.num_grad_reduces == 3 * 4
        for r_step, g_step in zip(ref, got):
            for r, g in zip(r_step, g_step):
                assert torch.equal(r.view(torch.int32), g.view(torch.int32))

    def test_capture_stream_priority(self):
        _init_microbatches()
        lo, hi = torch.cuda.Stream.priority_range()
        model = _Net(n=1)
        self._ddp(model, wgrad_stream=True)
        cs = full_cuda_graph.get_shared_capture_stream()
        assert cs.priority < get_wgrad_stream().stream.priority
        assert get_wgrad_stream().stream.priority == lo
        destroy_wgrad_stream()
        full_cuda_graph._shared_capture_stream = None
        self._ddp(_Net(n=1), wgrad_stream=True, capture_priority=None)
        assert full_cuda_graph._shared_capture_stream is None
        # off: untouched
        destroy_wgrad_stream()
        self._ddp(_Net(n=1), wgrad_stream=False)
        assert full_cuda_graph._shared_capture_stream is None and get_wgrad_stream() is None

    @pytest.mark.skipif(not HAVE_WGRAD_FUSION, reason="needs fused_weight_gradient_mlp_cuda")
    def test_output_layer_late_grad_reduce(self):
        """The output weight follows the embedding in the parameter order, so its bucket is
        reduced late instead of first; names and state-dict keys are unchanged."""
        _init_microbatches()

        def build(late):
            model_parallel_cuda_manual_seed(123)
            config = TransformerConfig(
                num_layers=4,
                hidden_size=128,
                num_attention_heads=4,
                attention_backend=AttnBackend.unfused,
                bf16=True,
                params_dtype=torch.bfloat16,
                gradient_accumulation_fusion=True,
                output_layer_late_grad_reduce=late,
            )
            model = GPTModel(
                config=config,
                transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
                vocab_size=512,
                max_sequence_length=64,
                share_embeddings_and_output_weights=False,
                position_embedding_type="rope",
            ).cuda()
            ddp_config = DistributedDataParallelConfig(
                overlap_grad_reduce=True, use_distributed_optimizer=True, bucket_size=100_000
            )
            return model, DistributedDataParallel(config, ddp_config, model)

        def bucket_index(ddp, model):
            w = model.output_layer.weight
            return ddp.bucket_groups.index(ddp.param_to_bucket_group[w])

        model0, ddp0 = build(False)
        model1, ddp1 = build(True)
        names0 = [n for n, _ in model0.named_parameters()]
        names1 = [n for n, _ in model1.named_parameters()]
        assert sorted(names0) == sorted(names1) and names0 != names1
        i = names1.index("output_layer.weight")
        assert i > 0 and all(n.startswith("embedding.") for n in names1[:i])
        assert all(not n.startswith("embedding.") for n in names1[i + 1 :])
        assert set(model0.state_dict()) == set(model1.state_dict())
        assert bucket_index(ddp0, model0) == 0
        assert bucket_index(ddp1, model1) >= len(ddp1.bucket_groups) - 2
        # tied weights: unchanged
        model_parallel_cuda_manual_seed(123)
        tied = GPTModel(
            config=model1.config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=512,
            max_sequence_length=64,
            share_embeddings_and_output_weights=True,
            position_embedding_type="rope",
        )
        order = list(tied._modules)
        assert order.index("output_layer") > order.index("decoder")


# =============================================================================================
# M2: weight-gradient producers on the WGRAD stream (TE modules, router, output layer).
# =============================================================================================

try:
    from transformer_engine.pytorch import WeightGradStream  # noqa: F401

    HAVE_TE_WGRAD_STREAM = True
except ImportError:
    HAVE_TE_WGRAD_STREAM = False

try:
    from transformer_engine.pytorch.fp8 import check_mxfp8_support

    HAVE_MXFP8, _ = check_mxfp8_support()
except ImportError:
    HAVE_MXFP8 = False

needs_te_wgrad_stream = pytest.mark.skipif(
    not (HAVE_TE_WGRAD_STREAM and HAVE_WGRAD_FUSION),
    reason="needs TE WeightGradStream and fused_weight_gradient_mlp_cuda",
)

NUM_LAYERS = 2
NUM_EXPERTS = 4
VOCAB = 512
SEQ = 64
MBS = 2


def _gpt_moe(fused_grouped_mlp=False, late=False):
    """Two MoE layers: TE qkv (LayerNormLinear) / proj (Linear) / expert fc1+fc2 (GroupedLinear
    modules, or te.ops GroupedLinear ops of the fused grouped MLP), the router, Megatron's
    output layer (fused wgrad accumulation) and embedding."""
    model_parallel_cuda_manual_seed(123)
    kwargs = {}
    if fused_grouped_mlp:
        kwargs = dict(
            fp8="e4m3",
            fp8_recipe="mxfp8",
            use_transformer_engine_op_fuser=True,
            moe_mlp_glu_interleave_size=32,
        )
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
        output_layer_late_grad_reduce=late,
        **kwargs,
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


def _batch(step):
    generator = torch.Generator(device="cuda").manual_seed(1234 + 17 * step + Utils.rank)
    tokens = torch.randint(0, VOCAB, (MBS, SEQ), device="cuda", generator=generator)
    position_ids = torch.arange(SEQ, device="cuda").expand(MBS, -1)
    return tokens, position_ids, torch.roll(tokens, -1, dims=1)


def _main_grads(model):
    return {n: p.main_grad.detach().clone() for n, p in model.named_parameters()}


def _delay_wgrad_stream(cycles=4_000_000):
    """A sleep after every wgrad on the WGRAD stream (the stream lags far behind the chain)."""
    get_wgrad_stream().te_stream.add_post_issue_hook(lambda tag: torch.cuda._sleep(cycles))


_INIT_PARAMS = {}


def _run_gpt(
    ddp_kwargs, steps=3, fused=False, late=False, poison=False, delay=True, bucket_size=60_000
):
    """The first call of a test records the initial parameters, later calls load them (two builds
    of the model need not draw the same initial values)."""
    destroy_wgrad_stream()
    config, model = _gpt_moe(fused, late)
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
    if ddp_config.wgrad_stream and delay:
        _delay_wgrad_stream()
    out = []
    for step in range(steps):
        ddp.zero_grad_buffer()
        if poison and step > 0:
            for buffer in ddp.buffers + ddp.expert_parallel_buffers:
                for _, (start, end, _) in buffer.param_index_map.items():
                    buffer.grad_data[start:end].fill_(float("nan"))
        tokens, position_ids, labels = _batch(step)
        loss = ddp(tokens, position_ids, None, labels=labels)
        loss.float().sum().backward()
        ddp.finish_grad_sync()
        torch.cuda.synchronize()
        out.append(
            (
                [b.grad_data.clone() for b in ddp.buffers + ddp.expert_parallel_buffers],
                _main_grads(model),
            )
        )
    return ddp, model, out


def _bits(t):
    return t.detach().view({4: torch.int32, 2: torch.int16, 8: torch.int64}[t.element_size()])


@needs_te_wgrad_stream
class TestWgradStreamProducers:
    def setup_method(self, method):
        Utils.initialize_model_parallel()
        destroy_wgrad_stream()
        _INIT_PARAMS.clear()
        self._nondet = os.environ.get("NVTE_ALLOW_NONDETERMINISTIC_ALGO")
        os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"

    def teardown_method(self, method):
        destroy_wgrad_stream()
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
        full_cuda_graph._shared_capture_stream = None
        if self._nondet is None:
            os.environ.pop("NVTE_ALLOW_NONDETERMINISTIC_ALGO", None)
        else:
            os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = self._nondet

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(wgrad_stream_output_layer_chunks=-1), "output_layer_chunks"),
            (dict(wgrad_stream_keep_alive_layers=-1), "keep_alive"),
            (dict(wgrad_stream_hold=("attn",)), "unknown wgrad roles"),
        ],
    )
    def test_config_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DistributedDataParallelConfig(
                wgrad_stream=True, overlap_grad_reduce=True, **kwargs
            ).finalize()

    @pytest.mark.parametrize(
        "fused",
        [False, pytest.param(True, marks=pytest.mark.skipif(not HAVE_MXFP8, reason="needs MXFP8"))],
    )
    @pytest.mark.parametrize("skip_grad_zero", [False, True])
    @pytest.mark.parametrize("use_distributed_optimizer", [True, False])
    def test_gpt_moe_bitwise_on_vs_off(
        self, fused, skip_grad_zero, use_distributed_optimizer, monkeypatch
    ):
        """Every wgrad (qkv, proj, expert fc1/fc2, router, output layer as one GEMM) on the
        WGRAD stream behind a sleep after each wgrad, proj held, keep-alive 1 layer: the reduced
        grad buffers equal the inline run bitwise (NaN-poisoned buffers with skip_grad_zero)."""
        if fused:
            monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
        _init_microbatches(micro_batch_size=MBS)
        common = dict(
            use_distributed_optimizer=use_distributed_optimizer,
            skip_grad_zero_single_microbatch=skip_grad_zero,
        )
        _, _, ref = _run_gpt(common, fused=fused, poison=skip_grad_zero)
        destroy_wgrad_stream()
        ddp, model, got = _run_gpt(
            dict(
                common,
                wgrad_stream=True,
                wgrad_stream_hold=("proj",),
                wgrad_stream_keep_alive_layers=1,
                wgrad_stream_output_layer_chunks=1,
            ),
            fused=fused,
            poison=skip_grad_zero,
        )
        for step, ((rb, _), (gb, _)) in enumerate(zip(ref, got)):
            for r, g in zip(rb, gb):
                assert not torch.isnan(g).any(), step
                assert torch.equal(_bits(r), _bits(g)), step
        ws = get_wgrad_stream()
        stats = ws.te_stream.stats
        steps = 3
        for tag in ("qkv", "proj", "fc1", "fc2", "router"):
            assert stats[f"issued_{tag}"] == NUM_LAYERS * steps, (tag, dict(stats))
        assert stats["issued_output"] == steps
        assert stats["held"] == NUM_LAYERS * steps
        assert stats["groups_released"] > 0
        assert ws.num_joins == steps
        if fused:
            from tests.unit_tests.distributed.test_skip_grad_zero_single_microbatch import (
                _uses_cutedsl_grouped_mlp,
            )

            assert _uses_cutedsl_grouped_mlp(model)

    def test_harness_off_vs_off_bitwise(self):
        """The comparison harness itself: two builds without the stream are bitwise equal."""
        _init_microbatches(micro_batch_size=MBS)
        _, _, ref = _run_gpt(dict(use_distributed_optimizer=True), steps=2)
        _, _, got = _run_gpt(dict(use_distributed_optimizer=True), steps=2)
        for (rb, _), (gb, _) in zip(ref, got):
            for r, g in zip(rb, gb):
                assert torch.equal(_bits(r), _bits(g))

    def test_output_layer_chunks_and_late_bucket(self):
        """Output wgrad in 3 row blocks (one after each of the 2 layers' FC2 wgrads, the rest
        before its reduce or the join), output weight registered late, one bucket (so its
        reduce comes after both layers, as the late bucket does in the real model, where the
        output weight shares the second-to-last bucket with the first layers): every other
        gradient bitwise equal to the inline run, the output weight's close (other GEMM
        kernels). With small buckets the output weight alone fills one and every block is
        issued before that bucket's reduce right after the output layer's backward."""
        _init_microbatches(micro_batch_size=MBS)
        common = dict(use_distributed_optimizer=False)
        _, _, ref = _run_gpt(common, bucket_size=10**9)
        destroy_wgrad_stream()
        ddp, model, got = _run_gpt(
            dict(common, wgrad_stream=True, wgrad_stream_output_layer_chunks=3),
            late=True,
            bucket_size=10**9,
        )
        assert len(ddp.bucket_groups) == 1
        for (_, r), (_, g) in zip(ref, got):
            assert set(r) == set(g)
            for name in r:
                if name == "output_layer.weight":
                    # Other GEMM kernels on row blocks (the last, shorter block in particular): the
                    # BF16 rounding of the FP32 sums may differ by an ulp per rank before the
                    # averaging all-reduce (which can cancel to ~0, so no per-element relative
                    # bound); a race would show as O(1) errors. Max difference within 2 BF16 ulps
                    # of the gradient's largest magnitude, and few elements differ.
                    a, b = g[name].float(), r[name].float()
                    assert (a - b).abs().max() <= 2.0**-6 * b.abs().max(), (a - b).abs().max()
                    assert (a != b).float().mean() < 0.1
                else:
                    assert torch.equal(_bits(r[name]), _bits(g[name])), name
        (sink,) = get_wgrad_stream().output_sinks
        assert sink.stats["deferred"] == 3
        assert sink.stats["chunks_after_fc2"] == 3 * NUM_LAYERS
        assert sink.stats["chunks_at_reduce"] + sink.stats["chunks_at_join"] == 3 * (3 - NUM_LAYERS)

    def test_output_layer_inline_and_selection(self):
        """chunks=0 keeps the output wgrad inline; the dense/router/expert switches select."""
        _init_microbatches(micro_batch_size=MBS)
        _, _, ref = _run_gpt(dict(use_distributed_optimizer=True), steps=1)
        destroy_wgrad_stream()
        ddp, model, got = _run_gpt(
            dict(
                use_distributed_optimizer=True,
                wgrad_stream=True,
                wgrad_stream_output_layer_chunks=0,
                wgrad_stream_router=False,
                wgrad_stream_dense=False,
            ),
            steps=1,
        )
        for r, g in zip(ref[0][0], got[0][0]):
            assert torch.equal(_bits(r), _bits(g))
        stats = get_wgrad_stream().te_stream.stats
        assert stats["issued_fc1"] == stats["issued_fc2"] == NUM_LAYERS
        for tag in ("qkv", "proj", "router", "output"):
            assert stats[f"issued_{tag}"] == 0
        assert not get_wgrad_stream().output_sinks
        assert not model.decoder.layers[0].self_attention.linear_qkv.wgrad_store.stream_mode()


# ----------------------------------------------------------------------------------------------
# Stack i in one full-iteration CUDA graph: deferred in-graph flat Adam (+ first-needed order),
# owner_mx, per-bucket grad-norm partials, skip_grad_zero; wgrads on the WGRAD stream.
# ----------------------------------------------------------------------------------------------

try:
    from tests.unit_tests.optimizer import test_flat_adam_in_graph_owner_mxfp8 as owner_test
    from tests.unit_tests.optimizer.test_flat_adam_deferred_in_graph import (
        HAVE_CAPTURABLE_FLAT_ADAM,
        _init_one_microbatch,
        _Loop,
        _reset_graph_state,
    )

    HAVE_STACK_I = owner_test.HAVE_TE and HAVE_CAPTURABLE_FLAT_ADAM and HAVE_TE_WGRAD_STREAM
except ImportError:
    HAVE_STACK_I = False


def _stack_i(mode, skip_grad_zero, wgrad_stream):
    import transformer_engine.pytorch as te

    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    destroy_wgrad_stream()
    torch.manual_seed(1234)
    net = owner_test._Net()
    # Fused wgrad accumulation into main_grad (as Megatron's TE layers): the wgrads the WGRAD
    # stream can take.
    for name in ("fc1", "fc2", "fc3"):
        old = getattr(net, name)
        new = te.Linear(
            old.in_features,
            old.out_features,
            bias=old.use_bias,
            params_dtype=torch.bfloat16,
            fuse_wgrad_accumulation=True,
        )
        setattr(net, name, new)
    net = net.cuda()
    with torch.no_grad():
        generator = torch.Generator(device="cuda").manual_seed(77)
        net.big.copy_(torch.randn(net.big.shape, generator=generator, device="cuda") * 0.1)
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=300000,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        owner_mxfp8_param_gather=True,
        owner_mxfp8_param_name_patterns=owner_test.CONVERTED,
        skip_grad_zero_single_microbatch=skip_grad_zero,
        wgrad_stream=wgrad_stream,
        wgrad_stream_hold=("fc1",) if wgrad_stream else (),
        wgrad_stream_keep_alive_layers=0,
    )
    stream = full_cuda_graph.get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, net
        )
    torch.cuda.current_stream().wait_stream(stream)
    if wgrad_stream:
        _delay_wgrad_stream()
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
    for step in range(7):
        loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
    optimizer.flush_deferred_step()
    model.disable_forward_pre_hook(param_sync=True)
    torch.cuda.synchronize()
    return model, optimizer, losses, norms


@pytest.mark.skipif(not HAVE_STACK_I, reason="needs TE MXFP8 + WeightGradStream, flat Adam tests")
@pytest.mark.parametrize("skip_grad_zero", [False, True])
@pytest.mark.parametrize("mode", ["deferred", "first_needed"])
def test_stack_i_full_iteration_graph_bitwise(mode, skip_grad_zero):
    """Warm-up, capture at step 2, replays: losses, grad norms, params (MXFP8 owner storage),
    main params and moments bitwise equal with the TE wgrads on the (delayed) WGRAD stream and
    the reduce-scatters issued from it."""
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    try:
        _reset_graph_state()
        _init_one_microbatch()
        ref_model, ref_opt, ref_losses, ref_norms = _stack_i(mode, skip_grad_zero, False)
        _reset_graph_state()
        full_cuda_graph._shared_capture_stream = None
        model, opt, losses, norms = _stack_i(mode, skip_grad_zero, True)
        ws = get_wgrad_stream()
        stats = ws.te_stream.stats
        # eager steps 0, 1 and the capture (2): 3 TE Linear wgrads each; replays: no host work
        assert stats["issued"] == 3 * 3 and stats["issued_captured"] == 3, dict(stats)
        assert ws.num_joins == 3
        assert full_cuda_graph.FullCudaGraphWrapper.cuda_graph["training"] is not None
        assert full_cuda_graph.get_shared_capture_stream().priority < ws.stream.priority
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
        destroy_wgrad_stream()
        full_cuda_graph._shared_capture_stream = None
        destroy_num_microbatches_calculator()
        Utils.destroy_model_parallel()
