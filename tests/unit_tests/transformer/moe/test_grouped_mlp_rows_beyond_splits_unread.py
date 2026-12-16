# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""The EP=1 padded HybridEP MoE layer never reads the rows of the TE fused grouped MLP's FC2 output
and FC1 grad-input that lie past sum(tokens_per_expert).

TE zeroes those rows by default (zero_rows_beyond_splits); with a static dispatch budget their
number is the budget's slack (capacity factor 2: about half of each buffer). This layer's only
consumers of the two tensors are the local combine (forward) and the dispatch backward (the
combine of the input gradient); both gather the routed rows through the row-id map. So
NVTE_GROUPED_MLP_ZERO_ROWS_BEYOND_SPLITS=0 (TE skips the zero-fill) must leave everything the
layer returns bitwise unchanged, even when those rows hold NaN.

The test makes every buffer the fused op allocates start as NaN (the stale bytes a CUDA-graph
pool can hold), then runs fwd + bwd with the zero-fill on and off: output, input and residual
gradients and every parameter gradient are bitwise equal and finite, and with the zero-fill off
the NaN rows are really there (so the consumers provably skipped them). Routing cases: the
router's own choice, all tokens to one expert with empty experts, and the NVFP4 amax handoff."""

import dataclasses

import pytest
import torch

import megatron.core.transformer.moe.fused_a2a as fused_a2a
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.moe.fused_a2a import reset_hybrid_ep_buffer
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch.ops.fused.grouped_mlp as te_grouped_mlp
    import transformer_engine_torch as tex

    HAVE_TE_ZERO_ROWS = hasattr(tex, "zero_rows_beyond_splits")
except ImportError:
    HAVE_TE_ZERO_ROWS = False

HIDDEN, NUM_EXPERTS, TOPK, MULTIPLE = 2880, 8, 4, 128
ENV = "NVTE_GROUPED_MLP_ZERO_ROWS_BEYOND_SPLITS"


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


pytestmark = pytest.mark.skipif(
    not (_sm100() and HAVE_TE_ZERO_ROWS), reason="needs SM100+ and TE zero_rows_beyond_splits"
)


def _bits(t):
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


def _assert_bitwise(actual, expected, msg=""):
    assert actual.shape == expected.shape, (msg, actual.shape, expected.shape)
    mismatch = _bits(actual.contiguous()) != _bits(expected.contiguous())
    assert not mismatch.any(), f"{msg}: {int(mismatch.sum())}/{mismatch.numel()} elements differ"


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN,
        ffn_hidden_size=HIDDEN,
        moe_ffn_hidden_size=HIDDEN,
        num_attention_heads=64,
        num_moe_experts=NUM_EXPERTS,
        moe_router_topk=TOPK,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_hybridep_routing_map_mode="indices",
        # 256 tokens x top-4 = 1024 routed rows; 8 experts padded to 256 rows reach up to 2048, so a
        # budget of 4x (4096 rows) always leaves slack past the splits (the med leaf runs 2x).
        moe_expert_rank_capacity_factor=4.0,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_hybridep_ep1_local_combine=True,
        moe_hybridep_ep1_fused_residual_add=True,
        moe_expert_width_pad_multiple=MULTIPLE,
        use_transformer_engine_op_fuser=True,
        moe_mlp_glu_interleave_size=32,
        gated_linear_unit=True,
        activation_func=quick_gelu,
        activation_func_clamp_value=7.0,
        glu_linear_offset=1.0,
        add_bias_linear=True,
        hidden_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        init_method_std=0.008,
        fp4="e2m1",
        fp4_recipe="nvfp4",
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _new_layer(config, seed=123):
    _set_random_seed(seed_=seed, data_parallel_random_init=False)
    mlp_spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=config.num_moe_experts, moe_grouped_gemm=True
    ).submodules.mlp
    layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
    layer.set_layer_number(0)
    return layer


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    yield
    reset_hybrid_ep_buffer()
    Utils.destroy_model_parallel()


class _NanAllocations:
    """Every buffer TE's fused grouped MLP allocates for its outputs starts as NaN."""

    def __init__(self):
        self.orig = te_grouped_mlp.validate_or_alloc_output
        self.buffers = []

    def __enter__(self):
        def alloc(buffer, shape, dtype, device):
            out = self.orig(buffer, shape, dtype, device)
            if buffer is None:
                out.fill_(float("nan"))
                self.buffers.append(out)
            return out

        te_grouped_mlp.validate_or_alloc_output = alloc
        return self

    def __exit__(self, *exc):
        te_grouped_mlp.validate_or_alloc_output = self.orig


def _route_skewed(layer):
    """All tokens pick expert 0 (plus three of experts 1-3); experts 4-7 get no token."""
    gating = layer.router.gating
    offset = torch.zeros(NUM_EXPERTS, device="cuda", dtype=torch.float32)
    offset[0] = 30.0
    offset[4:] = -1.0e4

    def skewed(inp):
        return gating(inp) + offset

    layer.router.gating = skewed


def _run(layer, zero, monkeypatch, steps=2):
    monkeypatch.setenv(ENV, "1" if zero else "0")
    gen = torch.Generator(device="cuda").manual_seed(42)
    torch.cuda.manual_seed(1234)  # stochastic rounding of the NVFP4 gradients
    results, nan_tail = [], 0
    with _NanAllocations() as allocs:
        for _ in range(steps):
            x = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
            res = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
            g = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
            inp, r = x.requires_grad_(True), res.requires_grad_(True)
            for p in layer.parameters():
                p.grad = None
            with get_fp4_context(layer.config):
                out, _ = layer(inp, residual=r)
            out.backward(g)
            torch.cuda.synchronize()
            grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
            results.append((out.detach().clone(), inp.grad.clone(), r.grad.clone(), grads))
        nan_tail = sum(int(b.isnan().any(dim=-1).sum()) for b in allocs.buffers)
        n_buffers = len(allocs.buffers)
    return results, nan_tail, n_buffers


@pytest.mark.parametrize(
    "routing,nvfp4_amax", [("router", False), ("router", True), ("skewed", True)]
)
def test_layer_ignores_rows_beyond_splits(model_parallel, monkeypatch, routing, nvfp4_amax):
    if not (fused_a2a.HAVE_HYBRIDEP and fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL):
        pytest.skip("HybridEP not available")
    cfg = _config(moe_expert_width_pad_nvfp4_amax=nvfp4_amax)
    ref_layer, var_layer = _new_layer(cfg), _new_layer(cfg)
    assert ref_layer.experts._with_fused_impl and var_layer.experts._with_fused_impl
    if routing == "skewed":
        _route_skewed(ref_layer)
        _route_skewed(var_layer)

    ref, ref_nan, ref_n = _run(ref_layer, True, monkeypatch)
    var, var_nan, var_n = _run(var_layer, False, monkeypatch)

    # The fused op allocated its outputs (FC2 output, FC1 grad-input) through the patched
    # allocator in both runs. With the zero-fill on, nothing NaN survives; with it off, the rows
    # past the splits keep their NaN, i.e. they were neither written nor needed.
    assert ref_n == var_n and ref_n >= 2 * len(ref), (ref_n, var_n)
    assert ref_nan == 0, ref_nan
    assert var_nan > 0, "no NaN rows survived: the budget had no slack"
    for step, (a, b) in enumerate(zip(ref, var)):
        for what, x, y in zip(("output", "input grad", "residual grad"), a[:3], b[:3]):
            assert torch.isfinite(x.float()).all(), f"step {step} {what} (zero-fill on)"
            _assert_bitwise(y, x, f"step {step} {what}")
        assert a[3].keys() == b[3].keys() and a[3]
        for n, gr in a[3].items():
            assert torch.isfinite(gr.float()).all(), f"step {step} grad {n}"
            _assert_bitwise(b[3][n], gr, f"step {step} grad {n}")


def test_skewed_routing_leaves_experts_empty(model_parallel):
    """The skewed router of the test above really sends every token to expert 0 and none to 4-7."""
    if not (fused_a2a.HAVE_HYBRIDEP and fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL):
        pytest.skip("HybridEP not available")
    layer = _new_layer(_config())
    _route_skewed(layer)
    x = torch.randn(256, HIDDEN, device="cuda").to(torch.bfloat16)
    probs, routing_map = layer.router(x)
    if routing_map.dtype == torch.bool:  # [tokens, experts] mask
        routed = routing_map.sum(dim=0)
    else:  # [tokens, topk] expert indices ("indices" routing-map mode)
        routed = torch.bincount(routing_map.reshape(-1).long(), minlength=NUM_EXPERTS)
    assert int(routed[0]) == x.shape[0]
    assert int(routed[4:].sum()) == 0
