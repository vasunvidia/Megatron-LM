# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""moe_expert_width_pad_nvfp4_amax: the padded EP=1 HybridEP gathers (dispatch forward: expert
input rows; combine backward: fc2 grad-output rows) emit the per-expert NVFP4 RHT amaxes (pre-RHT
row-wise, post-RHT column-wise) and TE's grouped NVFP4 quantize uses them instead of its own amax
pass (transformer_engine.pytorch.tensor.nvfp4_group_amax).

Everything must be bitwise: the emitted amaxes equal TE's amax pass (per expert, incl. experts
without tokens and the zero padding rows / columns), the gathered rows equal the plain padded
gather, and the MoE layer's forward and backward (outputs, input / residual gradients, every
parameter gradient) equal the layer without the option, eager and under CUDA graph capture."""

import dataclasses

import pytest
import torch

import megatron.core.transformer.moe.fused_a2a as fused_a2a
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.fusions.fused_hybridep_row_to_token import (
    hybridep_local_gather_rows,
    hybridep_local_gather_rows_nvfp4_amax,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.moe.fused_a2a import reset_hybrid_ep_buffer
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor import nvfp4_group_amax as ga
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    HAVE_TE_GROUP_AMAX = True
except ImportError:
    HAVE_TE_GROUP_AMAX = False

HIDDEN, NUM_EXPERTS, TOPK, MULTIPLE = 2880, 8, 4, 128
PADDED = 2944


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


needs_nvfp4 = pytest.mark.skipif(
    not (_sm100() and HAVE_TE_GROUP_AMAX), reason="needs SM100+ and TE nvfp4_group_amax"
)


def _hybridep_available():
    return fused_a2a.HAVE_HYBRIDEP and fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL


def _bits(t):
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


def _assert_bitwise(actual, expected, msg=""):
    assert actual.shape == expected.shape, (msg, actual.shape, expected.shape)
    mismatch = _bits(actual.contiguous()) != _bits(expected.contiguous())
    assert not mismatch.any(), f"{msg}: {int(mismatch.sum())}/{mismatch.numel()} elements differ"


def _base_config(**overrides):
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
        moe_expert_rank_capacity_factor=4.0,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_hybridep_ep1_local_combine=True,
        moe_hybridep_ep1_fused_residual_add=True,
        moe_expert_width_pad_multiple=MULTIPLE,
        gated_linear_unit=True,
        activation_func=quick_gelu,
        activation_func_clamp_value=7.0,
        glu_linear_offset=1.0,
        add_bias_linear=False,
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


def _rht_quantizer(sr=False):
    q = NVFP4Quantizer(
        rowwise=True,
        columnwise=True,
        with_rht=True,
        with_post_rht_amax=True,
        stochastic_rounding=sr,
    )
    q.optimize_for_gemm = True
    q.internal = True
    return q


def _te_amax(rows, counts):
    """TE's own amax pass of the grouped NVFP4 RHT quantize over `rows` grouped by `counts`."""
    counts = counts.to(torch.int64)
    offsets = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)]) * rows.shape[1]
    out = tex.group_quantize(rows, _rht_quantizer(), counts.numel(), counts, tensor_offsets=offsets)
    return torch.stack([out.amax, out.columnwise_amax])


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    if HAVE_TE_GROUP_AMAX:
        ga.clear_precomputed_group_amax(reset_stats=True)
    yield
    reset_hybrid_ep_buffer()
    Utils.destroy_model_parallel()


# ------------------------------------------------------------------------------------------------
def test_config_validation():
    cfg = _base_config(moe_expert_width_pad_nvfp4_amax=True)
    assert cfg.moe_expert_width_pad_nvfp4_amax
    assert not _base_config().moe_expert_width_pad_nvfp4_amax
    with pytest.raises(ValueError, match="moe_expert_width_pad_multiple"):
        _base_config(moe_expert_width_pad_nvfp4_amax=True, moe_expert_width_pad_multiple=None)
    with pytest.raises(ValueError, match="multiple of 16"):
        _base_config(moe_expert_width_pad_nvfp4_amax=True, moe_expert_width_pad_multiple=8)
    with pytest.raises(ValueError, match="nvfp4"):
        _base_config(moe_expert_width_pad_nvfp4_amax=True, fp4=None)


def _layout(counts_tokens, T, pad, tail, gen):
    """A HybridEP-like permuted layout: expert e gets counts_tokens[e] random distinct tokens,
    its segment padded to a multiple of `pad` with -1 rows; `tail` unused -1 rows at the end."""
    r2t, counts = [], []
    for n in counts_tokens:
        toks = torch.randperm(T, generator=gen)[:n]
        padded = -(-n // pad) * pad
        r2t.append(torch.cat([toks, torch.full((padded - n,), -1, dtype=torch.long)]))
        counts.append(padded)
    r2t.append(torch.full((tail,), -1, dtype=torch.long))
    return (
        torch.cat(r2t).to(torch.int32).cuda(),
        torch.tensor(counts, dtype=torch.int64, device="cuda"),
    )


@needs_nvfp4
@pytest.mark.parametrize(
    "counts_tokens,pad,tail,strided,counts_dtype",
    [
        ([300, 0, 129, 1, 0, 513, 64, 200], 128, 384, False, torch.int64),
        ([300, 0, 129, 1, 0, 513, 64, 200], 128, 0, True, torch.int32),
        ([0, 0, 0, 1000], 256, 7, False, torch.int64),  # tail not a multiple of 16
        ([17, 33, 0, 48] * 8, 128, 48, True, torch.int64),  # 32 experts
    ],
)
def test_gather_amax_kernel_bitwise_te(counts_tokens, pad, tail, strided, counts_dtype):
    """Rows bitwise the plain padded gather; amaxes bitwise TE's amax pass over those rows, per
    expert (zero-token experts: 0), with zero padding rows / columns and an unused tail."""
    gen = torch.Generator().manual_seed(len(counts_tokens) + pad + tail)
    T = 1024
    r2t, counts = _layout(counts_tokens, T, pad, tail, gen)
    torch.manual_seed(0)
    src = torch.randn(T, HIDDEN + (64 if strided else 0), device="cuda")
    # per-token scales spanning a wide range, so the experts' amaxes differ
    src = (src * torch.logspace(-3, 3, T, device="cuda")[:, None]).to(torch.bfloat16)
    if strided:
        src = src[:, :HIDDEN]
    rht = ga.rht_matrix_for_group_amax(src.device)
    assert rht is _rht_quantizer().rht_matrix
    rows, amax = hybridep_local_gather_rows_nvfp4_amax(
        src, r2t, PADDED, counts.to(counts_dtype), rht
    )
    _assert_bitwise(rows, hybridep_local_gather_rows(src, r2t, PADDED), "rows")
    # TE's amax pass reads only the grouped rows (the tail is never quantized)
    ref = _te_amax(rows[: int(counts.sum())], counts)
    _assert_bitwise(amax[0], ref[0], "pre-RHT row-wise amax")
    _assert_bitwise(amax[1], ref[1], "post-RHT column-wise amax")
    zero = torch.tensor([n == 0 for n in counts_tokens], device="cuda")
    assert not amax[:, zero].any() and amax[:, ~zero].gt(0).all()


def _run_layer(layer, steps, gen_seed, rng_state, fused_residual=True):
    """Forward + backward `steps` times with the same inputs / CUDA RNG for any layer."""
    gen = torch.Generator(device="cuda").manual_seed(gen_seed)
    torch.cuda.set_rng_state(rng_state)
    results = []
    for _ in range(steps):
        x = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
        res = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
        g = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
        inp, r = x.requires_grad_(True), res.requires_grad_(True)
        for p in layer.parameters():
            p.grad = None
            if hasattr(p, "main_grad"):
                p.main_grad = None
        with get_fp4_context(layer.config):
            out, _ = layer(inp, residual=r)
        out.backward(g)
        grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
        results.append((out.detach(), inp.grad, r.grad, grads))
    return results


# (op_fuser, bias). Module path without bias only: with per-expert biases MCore's host-side bias
# path (_apply_bias, torch.split by tokens_per_expert) rejects the capacity-padded rows of the
# HybridEP dispatch with or without this option (GPT-OSS runs without linear biases).
LAYER_CASES = [(True, False), (True, True), (False, False)]


@needs_nvfp4
@pytest.mark.parametrize("op_fuser,bias", LAYER_CASES)
def test_layer_bitwise(model_parallel, op_fuser, bias):
    """The padded NVFP4 MoE layer with vs without the amax handoff: three fwd + bwd steps with
    the same inputs and RNG (stochastic rounding of the gradients) are bitwise equal: output,
    input / residual gradients, every parameter gradient. The amaxes the gathers emit are bitwise
    TE's amax pass of the same rows; TE used them at both sites (fc1 input, fc2 grad output)."""
    if not _hybridep_available():
        pytest.skip("HybridEP not available")
    ref_cfg = _base_config(
        use_transformer_engine_op_fuser=op_fuser,
        moe_mlp_glu_interleave_size=32 if op_fuser else None,
        add_bias_linear=bias,
    )
    var_cfg = dataclasses.replace(ref_cfg, moe_expert_width_pad_nvfp4_amax=True)
    ref_layer, var_layer = _new_layer(ref_cfg), _new_layer(var_cfg)
    if op_fuser:
        assert ref_layer.experts._with_fused_impl and var_layer.experts._with_fused_impl
    for (n, a), (_, b) in zip(ref_layer.named_parameters(), var_layer.named_parameters()):
        _assert_bitwise(b, a, f"initial {n}")

    # check every emitted amax against TE's amax pass of the same rows (eager)
    emitted = []
    gather = fused_a2a.hybridep_local_gather_rows_nvfp4_amax

    def checking(src, r2t, out_width, counts, rht):
        rows, amax = gather(src, r2t, out_width, counts, rht)
        ref = _te_amax(rows[: int(counts.sum())], counts)
        _assert_bitwise(amax, ref, f"emitted amax #{len(emitted)}")
        emitted.append(int(counts.numel()))
        return rows, amax

    rng = torch.cuda.get_rng_state()
    steps = 3
    ref_out = _run_layer(ref_layer, steps, 42, rng)
    s0 = ga.precomputed_group_amax_stats()
    assert s0.get("registered", 0) == 0 and s0.get("used", 0) == 0
    fused_a2a.hybridep_local_gather_rows_nvfp4_amax = checking
    try:
        var_out = _run_layer(var_layer, steps, 42, rng)
    finally:
        fused_a2a.hybridep_local_gather_rows_nvfp4_amax = gather
    s1 = ga.precomputed_group_amax_stats()
    assert len(emitted) == 2 * steps, emitted
    assert s1.get("registered", 0) == 2 * steps, s1
    assert s1.get("used", 0) == 2 * steps, s1  # fc1 input (fwd) + fc2 grad output (bwd)
    assert s1["pending"] == 0 and not any(k.startswith("ignored") for k in s1), s1
    for step, (a, b) in enumerate(zip(ref_out, var_out)):
        for what, x, y in zip(("output", "input grad", "residual grad"), a[:3], b[:3]):
            _assert_bitwise(y, x, f"step {step} {what}")
        assert a[3].keys() == b[3].keys()
        for n, gr in a[3].items():
            _assert_bitwise(b[3][n], gr, f"step {step} grad {n}")
        assert torch.isfinite(a[0].float()).all()


@needs_nvfp4
def test_bf16_layer_unaffected(model_parallel):
    """Outside the NVFP4 context (a layer kept in bf16) the gathers emit nothing."""
    if not _hybridep_available():
        pytest.skip("HybridEP not available")
    cfg = _base_config(moe_expert_width_pad_nvfp4_amax=True)
    layer = _new_layer(cfg)
    x = torch.randn(32, 8, HIDDEN, device="cuda").to(torch.bfloat16).requires_grad_(True)
    out, _ = layer(x, residual=torch.zeros_like(x))
    out.float().square().mean().backward()
    s = ga.precomputed_group_amax_stats()
    assert s.get("registered", 0) == 0, s


@needs_nvfp4
@pytest.mark.parametrize("op_fuser", [True, False])
def test_layer_cuda_graph(model_parallel, op_fuser):
    """fwd + bwd of the padded NVFP4 layer captured into a CUDA graph, with vs without the amax
    handoff: the handoff happens at capture (TE used the amaxes at both sites) and the replays,
    from the same RNG state, are bitwise equal."""
    if not _hybridep_available():
        pytest.skip("HybridEP not available")
    ref_cfg = _base_config(
        use_transformer_engine_op_fuser=op_fuser,
        moe_mlp_glu_interleave_size=32 if op_fuser else None,
        add_bias_linear=op_fuser,  # see LAYER_CASES
    )
    var_cfg = dataclasses.replace(ref_cfg, moe_expert_width_pad_nvfp4_amax=True)
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    res = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    g = torch.randn(32, 8, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)

    def capture(cfg):
        layer = _new_layer(cfg)
        sx, sres = x.clone().requires_grad_(True), res.clone().requires_grad_(True)

        def step():
            with get_fp4_context(cfg):
                out, _ = layer(sx, residual=sres)
            out.backward(g)
            return out

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                for p in layer.parameters():
                    p.grad = None
                sx.grad = sres.grad = None
                step()
        torch.cuda.current_stream().wait_stream(side)
        for p in layer.parameters():
            p.grad = None
        sx.grad = sres.grad = None
        before = ga.precomputed_group_amax_stats().get("used", 0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
        used = ga.precomputed_group_amax_stats().get("used", 0) - before
        return layer, graph, out, sx, sres, used

    ref = capture(ref_cfg)
    var = capture(var_cfg)
    assert ref[5] == 0 and var[5] == 2, (ref[5], var[5])
    rng = torch.cuda.get_rng_state()
    results = []
    for layer, graph, out, sx, sres, _ in (ref, var):
        for _ in range(2):  # two replays from the same RNG state each
            torch.cuda.set_rng_state(rng)
            graph.replay()
            torch.cuda.synchronize()
            grads = {n: p.grad.clone() for n, p in layer.named_parameters()}
            results.append((out.detach().clone(), sx.grad.clone(), sres.grad.clone(), grads))
    for k, (a, b) in enumerate(
        ((results[0], results[1]), (results[0], results[2]), (results[0], results[3]))
    ):
        for what, u, v in zip(("output", "input grad", "residual grad"), a[:3], b[:3]):
            _assert_bitwise(v, u, f"pair {k} replay {what}")
        for n, gr in a[3].items():
            _assert_bitwise(b[3][n], gr, f"pair {k} replay grad {n}")
    assert torch.isfinite(results[0][0].float()).all()
    del ref, var
