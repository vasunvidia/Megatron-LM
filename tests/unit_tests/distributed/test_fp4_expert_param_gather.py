# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DistributedDataParallelConfig.fp4_expert_param_gather (NVFP4 expert-weight param all-gather).

* Layout: GPT-OSS expert shapes (fc1 [5888, 2944], fc2 [2944, 2944], 32 experts, 24 layers) at DP
  8 / 16 / 32 / 64: whole weights in every shard, one layer per bucket at DP8, two interleaved
  layers per bucket at DP64 (one expert per shard), bucket order = backward order; mixed buffers.
* Owner cast at simulated DP (one GPU, every rank's own BF16 shard, the rest of its param_data
  poisoned): the all-gathered segments are bitwise TE's NVFP4 quantize of the full weights (data,
  scales, amaxes), for a one-layer and a two-layer interleaved layout.
* A 4-rank training loop (flat Adam; eager, deferred in-graph, first-needed in-graph; through the
  full-iteration CUDA graph wrapper) with NVFP4 expert params is bitwise equal to the same loop
  with the same layout and BF16 params (fp4_expert_param_layout only): losses, grad norms, main
  params, Adam moments, and the NVFP4 params equal TE's cast of the reference's BF16 weights. The
  owner cast is delayed by sleep kernels, so a gather that did not wait for it would send stale
  bytes. Inside the capture each bucket group's cast comes after its Adam and before its gather.
* The same owner cast with ``batched_cast`` (grouped 2D NVFP4 quantize into the existing views).
* Validation and checkpoint rejection.
"""

import math
import types
from contextlib import nullcontext

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import fp4_expert_param_gather as fp4ag
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.full_cuda_graph import get_shared_capture_stream
from megatron.core.optimizer import OptimizerConfig, deferred_step
from megatron.core.optimizer import distrib_optimizer as distrib_optimizer_module
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.optimizer.test_flat_adam_deferred_in_graph import (  # noqa: F401  (fixture)
    HAVE_CAPTURABLE_FLAT_ADAM,
    _Loop,
    _reset_graph_state,
    model_parallel,
)
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex
    from transformer_engine.common.recipe import NVFP4BlockScaling

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

pytestmark = pytest.mark.skipif(
    not (HAVE_TE and HAVE_CAPTURABLE_FLAT_ADAM and torch.cuda.is_available()),
    reason="Transformer Engine with NVFP4 and multi_tensor_adam_flat_capturable is required",
)

PATTERNS = ("*.mlp.experts.linear_fc1.weight*", "*.mlp.experts.linear_fc2.weight*")
_CAST_DELAY_CYCLES = 4_000_000


def _fp4_config():
    return TransformerConfig(
        num_attention_heads=1, num_layers=1, fp4="e2m1", fp4_recipe="nvfp4", bf16=True
    )


def _bits(t):
    return t.detach().view(
        {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}[t.element_size()]
    )


# ------------------------------------------------------------------------------------------------
# Layout
# ------------------------------------------------------------------------------------------------


def _meta_expert_params(layers, experts, hidden, ffn, extra_every=0):
    """Module-order params of `layers` MoE layers (fc1 w0..wE-1, fc2 w0..wE-1), tagged as the DDP
    tagging does; optionally an untagged param after every `extra_every`-th layer."""
    params = []
    for layer in range(layers):
        key = f"decoder.layers.{layer}.mlp.experts"
        for fc, shape in ((1, (2 * ffn, hidden)), (2, (hidden, ffn))):
            for e in range(experts):
                p = torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16, device="meta"))
                setattr(p, fp4ag.FP4_EXPERT_TAG_ATTR, (key, e, fc))
                params.append(p)
        if extra_every and layer % extra_every == 0:
            params.append(
                torch.nn.Parameter(torch.empty(1000, dtype=torch.bfloat16, device="meta"))
            )
    return params


def _layout(params, dp, bucket_size=768_000_000, **kw):
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, fp4_expert_param_layout=True, **kw
    )
    return DistributedOptimizer._compute_per_buffer_param_layout(
        params, bucket_size, dp, ddp_config
    )


def _check_whole_weights(layout, params, dp):
    for p in params:
        if fp4ag.fp4_expert_tag(p) is None:
            continue
        s, e, b = layout.param_index_map[p]
        bs, be = layout.bucket_indices[b]
        assert (be - bs) % dp == 0
        shard = (be - bs) // dp
        assert (s - bs) // shard == (e - 1 - bs) // shard
    # Buckets are contiguous, params disjoint and inside their bucket.
    for (a0, a1), (b0, b1) in zip(layout.bucket_indices, layout.bucket_indices[1:]):
        assert a1 == b0
    spans = sorted(v[:2] for v in layout.param_index_map.values())
    for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
        assert e0 <= s1


@pytest.mark.parametrize("dp,expected_layers", [(8, 1), (16, 1), (32, 1), (64, 2)])
def test_layout_gpt_oss(dp, expected_layers):
    params = _meta_expert_params(24, 32, 2944, 2944)
    layout = _layout(params, dp)
    _check_whole_weights(layout, params, dp)
    assert len(layout.bucket_indices) == 24 // expected_layers
    # Backward order: the deepest layers' experts are in bucket 0.
    layer_of = lambda p: int(fp4ag.fp4_expert_tag(p)[0].split(".")[2])  # noqa: E731
    for p in params:
        assert layout.param_index_map[p][2] == (23 - layer_of(p)) // expected_layers
    if dp == 64:
        # One expert (fc1 + fc2 of one layer) per shard.
        b0 = [p for p in params if layout.param_index_map[p][2] == 0]
        bs, be = layout.bucket_indices[0]
        shard = (be - bs) // dp
        assert shard == 5888 * 2944 + 2944 * 2944
        for r in range(dp):
            in_shard = [p for p in b0 if (layout.param_index_map[p][0] - bs) // shard == r]
            assert len(in_shard) == 2 and len({fp4ag.fp4_expert_tag(p)[0] for p in in_shard}) == 1
            assert len({fp4ag.fp4_expert_tag(p)[1] for p in in_shard}) == 1


def test_layout_forced_and_mixed_buffer():
    params = _meta_expert_params(6, 8, 256, 256, extra_every=2)
    layout = _layout(params, 4, bucket_size=10_000, fp4_expert_param_gather_layers_per_bucket=3)
    _check_whole_weights(layout, params, 4)
    tagged_buckets = {layout.param_index_map[p][2] for p in params if fp4ag.fp4_expert_tag(p)}
    assert len(tagged_buckets) == 2
    for b in tagged_buckets:  # FP4 buckets hold expert weights only
        members = [p for p in params if layout.param_index_map[p][2] == b]
        assert all(fp4ag.fp4_expert_tag(p) is not None for p in members) and len(members) == 48
    with pytest.raises(ValueError, match="no layout with whole expert weights"):
        _layout(_meta_expert_params(1, 3, 256, 256), 64)


def _finalized_ddp_config(**kwargs):
    """finalize() and the resolved buffer-policy checks, as DistributedDataParallel runs them."""
    cfg = DistributedDataParallelConfig(**kwargs)
    cfg.finalize()
    DistributedDataParallel._validate_config(
        types.SimpleNamespace(moe_virtual_expert_load_balance=False, fp8=None), cfg
    )
    return cfg


def test_ddp_config_validation():
    with pytest.raises(ValueError, match="fp4_expert_param_gather / fp4_expert_param_layout"):
        _finalized_ddp_config(use_distributed_optimizer=False, fp4_expert_param_gather=True)
    with pytest.raises(ValueError, match="owner_mxfp8_param_gather"):
        _finalized_ddp_config(
            use_distributed_optimizer=True,
            fp4_expert_param_gather=True,
            owner_mxfp8_param_gather=True,
        )
    cfg = _finalized_ddp_config(use_distributed_optimizer=True, fp4_expert_param_gather=True)
    assert cfg.fp4_expert_param_layout


def test_quantizer_requires_nvfp4():
    with pytest.raises(ValueError, match="requires fp4"):
        fp4ag.make_weight_quantizer(TransformerConfig(num_attention_heads=1, num_layers=1))
    q = fp4ag.make_weight_quantizer(_fp4_config())
    assert q.with_2d_quantization and not q.with_rht and not q.stochastic_rounding


# ------------------------------------------------------------------------------------------------
# Owner cast, simulated DP (one GPU)
# ------------------------------------------------------------------------------------------------


class _Experts(torch.nn.Module):
    def __init__(self, experts, rows, cols, generator):
        super().__init__()
        for e in range(experts):
            w = torch.randn(rows, cols, device="cuda", generator=generator) * 0.02
            self.register_parameter(f"weight{e}", torch.nn.Parameter(w.bfloat16()))


def _moe_module(layers, experts, hidden, ffn, seed=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList()
    for _ in range(layers):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Module()
        layer.mlp.experts.linear_fc1 = _Experts(experts, 2 * ffn, hidden, g)
        layer.mlp.experts.linear_fc2 = _Experts(experts, hidden, ffn, g)
        root.layers.append(layer)
    return root


def _have_grouped_2d_cast():
    return "output_list" in (getattr(tex.split_quantize, "__doc__", "") or "")


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("dp,expected_layers", [(2, 1), (8, 2)])
def test_owner_cast_simulated_dp_bitwise(dp, expected_layers, batched):
    """GPT-OSS expert shapes (2944), 4 experts per layer: DP2 -> one layer per bucket, DP8 -> two
    interleaved layers (one expert per shard, as DP64 with 32 experts)."""
    torch.manual_seed(0)
    root = _moe_module(4, 4, 2944, 2944)
    converted = fp4ag.convert_params_to_fp4_expert(root, _fp4_config(), PATTERNS)
    assert len(converted) == 32
    params = [p for _, p in root.named_parameters()]
    init = {p: getattr(p, fp4ag._INIT_BF16_ATTR) for p in params}
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True, fp4_expert_param_gather=True
    )
    layout = fp4ag.compute_fp4_expert_param_layout(params, None, dp, ddp_config)
    assert len(layout.bucket_indices) == 4 // expected_layers
    quantizer = fp4ag.make_weight_quantizer(_fp4_config())
    for b, (bs, be) in enumerate(layout.bucket_indices):
        members = [p for p in params if layout.param_index_map[p][2] == b]
        index = {
            p: (layout.param_index_map[p][0] - bs, layout.param_index_map[p][1] - bs)
            for p in members
        }
        shard = (be - bs) // dp
        full = torch.empty(be - bs, dtype=torch.bfloat16, device="cuda")
        for p in members:
            s, e = index[p]
            full[s:e].copy_(init[p].reshape(-1))
        segments = []
        for r in range(dp):
            pdata = torch.full_like(full, float("nan"))  # only rank r's shard is current
            pdata[r * shard : (r + 1) * shard].copy_(full[r * shard : (r + 1) * shard])
            bucket = types.SimpleNamespace(
                param_data=pdata, param_to_index=index, params_list=members
            )
            fb = fp4ag.FP4ExpertBucket(bucket, dp, r, quantizer, nullcontext, batched_cast=batched)
            if batched:
                if not _have_grouped_2d_cast():
                    pytest.skip("Transformer Engine without the grouped 2D NVFP4 cast")
                assert fb._batched, "the grouped cast was not planned"
            torch.cuda._sleep(_CAST_DELAY_CYCLES)
            fb.cast_local()
            segments.append(fb.local.clone())
        fb.full.copy_(torch.cat(segments))  # the all-gather; the params view the last fb.full
        for p in members:
            ref = quantizer(init[p])
            for name in fp4ag._TENSORS:
                assert torch.equal(_bits(getattr(p, name)), _bits(getattr(ref, name))), name


# ------------------------------------------------------------------------------------------------
# 4-rank training loop
# ------------------------------------------------------------------------------------------------

TOKENS, HIDDEN, FFN, EXPERTS = 512, 256, 256, 4


class _MoeNet(torch.nn.Module):
    """Two MoE layers of TE GroupedLinear (per-expert weights) under NVFP4, BF16 params around."""

    def __init__(self):
        super().__init__()
        self.inp = torch.nn.Linear(64, HIDDEN, dtype=torch.bfloat16)
        self.layers = torch.nn.ModuleList()
        for _ in range(2):
            layer = torch.nn.Module()
            layer.norm = torch.nn.LayerNorm(HIDDEN, dtype=torch.bfloat16)
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = torch.nn.Module()
            layer.mlp.experts.linear_fc1 = te.GroupedLinear(
                EXPERTS,
                HIDDEN,
                2 * FFN,
                bias=False,
                params_dtype=torch.bfloat16,
                fuse_wgrad_accumulation=True,
                use_grouped_tensor=False,
            )
            layer.mlp.experts.linear_fc2 = te.GroupedLinear(
                EXPERTS,
                FFN,
                HIDDEN,
                bias=False,
                params_dtype=torch.bfloat16,
                fuse_wgrad_accumulation=True,
                use_grouped_tensor=False,
            )
            self.layers.append(layer)
        self.head = torch.nn.Linear(HIDDEN, 9, dtype=torch.bfloat16)

    def forward(self, x):
        h = self.inp(x)
        splits = [TOKENS // EXPERTS] * EXPERTS
        for layer in self.layers:
            with te.autocast(enabled=True, recipe=NVFP4BlockScaling()):
                y = layer.mlp.experts.linear_fc1(layer.norm(h), splits)
                gate, lin = y.chunk(2, dim=-1)
                y = layer.mlp.experts.linear_fc2(torch.nn.functional.silu(gate) * lin, splits)
            h = h + y
        return self.head(h)

    def make_input(self, generator):
        return torch.randn(TOKENS, 64, device="cuda", generator=generator).bfloat16()


def _build(gather, mode):
    torch.manual_seed(1234)
    net = _MoeNet().cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=40_000,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        fp4_expert_param_gather=gather,
        fp4_expert_param_layout=True,
    )
    stream = get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(_fp4_config(), ddp_config, net)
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
        flat_adam_deferred_in_graph=mode != "eager",
        flat_adam_in_graph_first_needed_order=mode == "first_needed",
    )
    optimizer_config.validate()
    return model, get_megatron_optimizer(optimizer_config, [model])


def _expert_params(model):
    return [(n, p) for n, p in model.module.named_parameters() if ".mlp.experts." in n]


def _state(optimizer):
    out = []
    for opt in getattr(optimizer, "chained_optimizers", [optimizer]):
        for b in opt._flat_adam_buckets:
            out += [b.main_param.clone(), b.exp_avg.clone(), b.exp_avg_sq.clone()]
    return out


def _train(gather, mode, steps=7, flush_after=3):
    model, optimizer = _build(gather, mode)
    loop = _Loop(model, optimizer, zero_in_graph=True)
    losses, norms = [], []
    for step in range(steps):
        loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
        if step == flush_after:
            optimizer.prepare_model_params_for_param_sync()
    optimizer.flush_deferred_step()
    model.disable_forward_pre_hook(param_sync=True)
    torch.cuda.synchronize()
    return model, optimizer, losses, norms


def _delay_cast(monkeypatch):
    cast = fp4ag.FP4ExpertBucket.cast_local

    def slow(self):
        torch.cuda._sleep(_CAST_DELAY_CYCLES * (1 + Utils.rank))
        return cast(self)

    monkeypatch.setattr(fp4ag.FP4ExpertBucket, "cast_local", slow)


@pytest.mark.parametrize("mode", ["eager", "deferred", "first_needed"])
def test_training_bitwise_vs_bf16_gather(model_parallel, monkeypatch, mode):
    ref_model, ref_opt, ref_losses, ref_norms = _train(False, mode)
    _reset_graph_state()
    _delay_cast(monkeypatch)
    model, opt, losses, norms = _train(True, mode)

    (dopt,) = getattr(opt, "chained_optimizers", [opt])
    assert dopt._fp4_ag_states and all(st.buckets for st in dopt._fp4_ag_states)
    n_fp4 = sum(len(st.buckets) for st in dopt._fp4_ag_states)
    assert n_fp4 >= 1
    for name, p in _expert_params(model):
        assert fp4ag.is_fp4_expert_param(p), name
    # (the deferred step reports the previous step's norm: 0 before the first update)
    assert max(float(n) for n in ref_norms) > 0
    for step, (a, b) in enumerate(zip(ref_losses, losses)):
        assert torch.equal(_bits(a), _bits(b)), f"loss of step {step}"
    for step, (a, b) in enumerate(zip(ref_norms, norms)):
        assert torch.equal(_bits(a), _bits(b)), f"grad norm of step {step}"
    for a, b in zip(_state(ref_opt), _state(opt)):
        assert torch.equal(_bits(a), _bits(b))
    quantizer = fp4ag.make_weight_quantizer(_fp4_config())
    for (name, ref_p), (_, p) in zip(_expert_params(ref_model), _expert_params(model)):
        ref = quantizer(ref_p.detach())
        for t in fp4ag._TENSORS:
            assert torch.equal(_bits(getattr(p, t)), _bits(getattr(ref, t))), f"{name} {t}"
    if mode != "eager":
        assert deferred_step.stats["captured"] == 1


def test_capture_orders_cast_between_adam_and_all_gather(model_parallel, monkeypatch):
    model, optimizer = _build(True, "first_needed")
    (opt,) = getattr(optimizer, "chained_optimizers", [optimizer])
    loop = _Loop(model, optimizer, zero_in_graph=True)
    loop.iteration(0)
    loop.iteration(1)
    labels = {}
    for i, bucket_group in enumerate(
        model.bucket_groups + getattr(model, "expert_parallel_bucket_groups", [])
    ):
        for bucket in bucket_group.buckets:
            labels[id(bucket)] = i
    events = []
    kernel = distrib_optimizer_module.multi_tensor_adam_flat_capturable
    cast_local = fp4ag.FP4ExpertBucket.cast_local
    start_param_sync = pgb._ParamAndGradBucketGroup.start_param_sync
    bucket_of = {}
    for fb in opt._flat_adam_buckets:
        bucket_of[fb.param.data_ptr()] = fb.bucket

    def adam(grad, param, *args, **kwargs):
        events.append(("adam", labels[id(bucket_of[param.data_ptr()])]))
        return kernel(grad, param, *args, **kwargs)

    def cast(self):
        events.append(("cast", labels[id(self.bucket)]))
        return cast_local(self)

    def dispatch(self, force_sync=False):
        events.append(("dispatch", labels[id(self.buckets[0])]))
        return start_param_sync(self, force_sync=force_sync)

    monkeypatch.setattr(distrib_optimizer_module, "multi_tensor_adam_flat_capturable", adam)
    monkeypatch.setattr(fp4ag.FP4ExpertBucket, "cast_local", cast)
    monkeypatch.setattr(pgb._ParamAndGradBucketGroup, "start_param_sync", dispatch)
    loop.iteration(2)  # capture
    monkeypatch.undo()
    assert deferred_step.stats["captured"] == 1
    fp4_labels = {labels[id(fb.bucket)] for st in opt._fp4_ag_states for fb in st.buckets}
    assert fp4_labels
    for label in fp4_labels:
        idx = [i for i, ev in enumerate(events) if ev[1] == label]
        kinds = [events[i][0] for i in idx]
        # Adam of the group (if this rank has a shard there), then its cast, then its dispatch.
        assert kinds[-2:] == ["cast", "dispatch"], kinds
        assert all(k == "adam" for k in kinds[:-2])
    for step in (3, 4):
        loop.iteration(step)
    optimizer.flush_deferred_step()
    torch.cuda.synchronize()


def test_checkpoint_rejected(model_parallel):
    _, optimizer = _build(True, "first_needed")
    (opt,) = getattr(optimizer, "chained_optimizers", [optimizer])
    for call in (
        lambda: opt.state_dict(),
        lambda: opt.sharded_state_dict({}),
        lambda: opt.save_parameter_state("/nonexistent"),
        lambda: opt.get_parameter_state_dp_zero(),
    ):
        with pytest.raises(NotImplementedError, match="fp4_expert_param_gather"):
            call()
