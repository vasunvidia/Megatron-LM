# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import copy

import pytest
import torch
import torch.nn.functional as F

import megatron.core.fusions.fused_add_rmsnorm_nvfp4 as fused_add_rmsnorm_module
import megatron.core.transformer.transformer_layer as transformer_layer_module
from megatron.core.fusions.fused_add_rmsnorm_nvfp4 import HAVE_TE_FUSED_ADD_RMSNORM_NVFP4
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.transformer_block import (
    LayerNormImpl,
    TransformerBlock,
    TransformerBlockSubmodules,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex

    HAVE_NVFP4 = (
        te.is_nvfp4_available()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (10, 0)
    )
except ImportError:
    HAVE_NVFP4 = False

pytestmark = pytest.mark.skipif(
    not (HAVE_TE_FUSED_ADD_RMSNORM_NVFP4 and HAVE_NVFP4),
    reason="needs TE with fused_add_rmsnorm_nvfp4 and an NVFP4-capable GPU (SM 10.0+)",
)

NUM_LAYERS = 3
HIDDEN = 4096


def _build_block(use_te_op_fuser, layer_kinds=None, **config_overrides):
    """Llama-like NVFP4 block; ``layer_kinds`` lists "dense", "no_attention" or "no_mlp" layers."""
    config_kwargs = dict(
        num_layers=NUM_LAYERS if layer_kinds is None else len(layer_kinds),
        hidden_size=HIDDEN,
        ffn_hidden_size=1024,
        num_attention_heads=32,
        num_query_groups=8,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        fp4="e2m1",
        fp4_recipe="nvfp4",
        use_transformer_engine_op_fuser=use_te_op_fuser,
        gradient_accumulation_fusion=False,
    )
    config_kwargs.update(config_overrides)
    config = TransformerConfig(**config_kwargs)
    spec = get_gpt_layer_with_transformer_engine_spec(use_te_op_fuser=use_te_op_fuser)
    if layer_kinds is not None:
        layer_specs = []
        for kind in layer_kinds:
            layer_spec = copy.deepcopy(spec)
            if kind == "no_attention":
                layer_spec.submodules.input_layernorm = IdentityOp
                layer_spec.submodules.self_attention = IdentityOp
                layer_spec.submodules.self_attn_bda = IdentityFuncOp
            elif kind == "no_mlp":
                layer_spec.submodules.pre_mlp_layernorm = IdentityOp
                layer_spec.submodules.mlp = IdentityOp
                layer_spec.submodules.mlp_bda = IdentityFuncOp
            else:
                assert kind == "dense", kind
            layer_specs.append(layer_spec)
        spec = TransformerBlockSubmodules(layer_specs=layer_specs, layer_norm=LayerNormImpl)
    block = TransformerBlock(config, spec).cuda()
    # Distinct norm weights, so a consumer mix-up cannot pass
    gen = torch.Generator(device="cuda").manual_seed(99)
    with torch.no_grad():
        for name, param in block.named_parameters():
            if "layer_norm_weight" in name:
                noise = torch.randn(param.shape, device="cuda", generator=gen)
                param.copy_(1.0 + 0.1 * noise)
    return block


def _run(block, x0, grad, seed=1234):
    for param in block.parameters():
        param.grad = None
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    x = x0.detach().clone().requires_grad_(True)
    y = block(x, attention_mask=None)
    y.backward(grad)
    torch.cuda.synchronize()
    grads = {n: p.grad.detach().clone() for n, p in block.named_parameters() if p.grad is not None}
    return y.detach().clone(), x.grad.detach().clone(), grads


def _count_fusions(monkeypatch):
    """Counters of the residual adds TE fused, and of the RMSNorms that took their result."""
    counts = {"adds": 0, "casts": 0}
    fused_add = fused_add_rmsnorm_module.fused_add_rmsnorm_nvfp4
    cast = tex.nvfp4_quantize_with_amax

    def counting_fused_add(*args):
        out = fused_add(*args)
        counts["adds"] += out is not None
        return out

    def counting_cast(*args):
        counts["casts"] += 1
        return cast(*args)

    monkeypatch.setattr(fused_add_rmsnorm_module, "fused_add_rmsnorm_nvfp4", counting_fused_add)
    monkeypatch.setattr(tex, "nvfp4_quantize_with_amax", counting_cast)
    return counts


def _assert_bitwise_equal(a, b):
    out_a, dx_a, grads_a = a
    out_b, dx_b, grads_b = b
    eq = lambda u, v: u.shape == v.shape and torch.equal(u.view(torch.uint8), v.view(torch.uint8))
    assert eq(out_a, out_b), "output"
    assert eq(dx_a, dx_b), "input grad"
    assert grads_a.keys() == grads_b.keys()
    for name in grads_a:
        assert eq(grads_a[name], grads_b[name]), name


class TestFusedAddRMSNormNVFP4:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("use_te_op_fuser", [True, False])
    def test_block_bitwise(self, use_te_op_fuser, monkeypatch):
        """Outputs and all gradients of a TransformerBlock are bitwise equal with the fusion."""
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "1")
        monkeypatch.setenv("NVTE_FUSED_ADD_RMSNORM_NVFP4", "1")
        block = _build_block(use_te_op_fuser)

        # Count the RMSNorms that took the precomputed result (TE casts them with
        # nvfp4_quantize_with_amax; the unfused RMSNorm does not call it)
        casts = []
        cast = tex.nvfp4_quantize_with_amax

        def counting_cast(*args):
            casts.append(1)
            return cast(*args)

        monkeypatch.setattr(tex, "nvfp4_quantize_with_amax", counting_cast)

        gen = torch.Generator(device="cuda").manual_seed(5)
        x0 = torch.randn(512, 2, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
        grad = (torch.randn(512, 2, HIDDEN, device="cuda", generator=gen) * 1e-2).to(torch.bfloat16)

        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "0")
        _run(block, x0, grad)  # warm-up
        off = _run(block, x0, grad)
        _assert_bitwise_equal(off, _run(block, x0, grad))  # determinism control
        assert not casts
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "1")
        on = _run(block, x0, grad)
        # Two residual adds per layer, except the last one (it feeds the final layernorm)
        assert len(casts) == 2 * NUM_LAYERS - 1
        _assert_bitwise_equal(off, on)

    def test_disabled_in_te(self, monkeypatch):
        """Without TE's flag the layer runs the regular bias-dropout-add."""
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "1")
        monkeypatch.setenv("NVTE_FUSED_ADD_RMSNORM_NVFP4", "0")
        block = _build_block(use_te_op_fuser=True)
        gen = torch.Generator(device="cuda").manual_seed(5)
        x0 = torch.randn(128, 1, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
        grad = torch.ones_like(x0)
        out = _run(block, x0, grad)
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "0")
        _assert_bitwise_equal(out, _run(block, x0, grad))

    @pytest.mark.parametrize(
        "layer_kinds,use_te_op_fuser,fused",
        [
            # Layers without attention or MLP have an IdentityFuncOp bias-dropout-add (no residual
            # add): only the residual adds of dense sublayers feeding a QKV / FC1 RMSNorm fuse
            (["dense", "no_attention", "no_mlp", "dense"], True, 3),
            (["dense", "no_attention", "no_mlp", "dense"], False, 3),
            (["no_attention", "no_attention"], True, 0),
            (["no_mlp", "no_mlp"], False, 0),
            # The last layer of a block feeds the final layernorm, not a QKV projection
            (["dense"], True, 1),
            (["dense"], False, 1),
        ],
    )
    def test_ineligible_layers_fall_back(self, layer_kinds, use_te_op_fuser, fused, monkeypatch):
        """Bias-dropout-adds the fusion does not cover run unchanged with the flag on."""
        self._check_fallback(monkeypatch, fused, use_te_op_fuser, layer_kinds=layer_kinds)

    @pytest.mark.parametrize(
        "config_overrides",
        [
            dict(add_bias_linear=True),  # bias in the bias-dropout-add
            dict(hidden_dropout=0.1),  # dropout in the bias-dropout-add
            dict(hidden_size=2048, num_attention_heads=16, num_query_groups=4),  # TE: 4096 only
        ],
    )
    def test_ineligible_config_falls_back(self, config_overrides, monkeypatch):
        """Configurations the fusion does not cover run unchanged with the flag on."""
        self._check_fallback(monkeypatch, 0, False, **config_overrides)

    @pytest.mark.parametrize("use_te_op_fuser", [True, False])
    def test_waits_for_param_gather(self, use_te_op_fuser, monkeypatch):
        """Each fused add makes its consumer's norm weight ready before the kernel reads it.

        With an overlapped param all-gather, only the consumer's forward pre-hook waits for that
        weight, and it runs after the add (FC1 of this layer, QKV of the next layer).
        """
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "1")
        monkeypatch.setenv("NVTE_FUSED_ADD_RMSNORM_NVFP4", "1")
        block = _build_block(use_te_op_fuser)
        events = []
        norm_weights = {}
        for name, param in block.named_parameters():
            if "layer_norm_weight" in name:
                norm_weights[id(param)] = name
                # What DDP with overlap_param_gather stamps on each param of a bucket group
                setattr(param, PARAM_READY_CALLBACK_ATTR, lambda name=name: events.append(name))
        fused_add = fused_add_rmsnorm_module.fused_add_rmsnorm_nvfp4

        def recording_fused_add(x, residual, weight, eps):
            ready = bool(events) and events[-1] == norm_weights.get(id(weight))
            events.append(("fused", ready))
            return fused_add(x, residual, weight, eps)

        monkeypatch.setattr(
            fused_add_rmsnorm_module, "fused_add_rmsnorm_nvfp4", recording_fused_add
        )
        x0 = torch.randn(256, 2, HIDDEN, device="cuda").to(torch.bfloat16)
        _run(block, x0, torch.ones_like(x0))
        fused = [e for e in events if isinstance(e, tuple)]
        assert len(fused) == 2 * NUM_LAYERS - 1
        assert all(ready for _, ready in fused), events

    def test_no_fusion_under_module_graph_capture(self, monkeypatch):
        """A per-module CUDA graph capture keeps the regular bias-dropout-add: its replay would not
        wait for the consumer's param all-gather before the fused add reads the norm weight."""
        monkeypatch.setattr(transformer_layer_module, "is_graph_capturing", lambda: True)
        self._check_fallback(monkeypatch, 0, True)

    @staticmethod
    def _check_fallback(monkeypatch, fused, use_te_op_fuser, **build_kwargs):
        """Outputs and gradients with the flag on equal the flag-off ones bitwise, and exactly
        ``fused`` residual adds take the fused path."""
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "1")
        monkeypatch.setenv("NVTE_FUSED_ADD_RMSNORM_NVFP4", "1")
        block = _build_block(use_te_op_fuser, **build_kwargs)
        counts = _count_fusions(monkeypatch)
        hidden = block.config.hidden_size
        gen = torch.Generator(device="cuda").manual_seed(5)
        x0 = torch.randn(256, 2, hidden, device="cuda", generator=gen).to(torch.bfloat16)
        grad = (torch.randn(256, 2, hidden, device="cuda", generator=gen) * 1e-2).to(torch.bfloat16)

        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "0")
        _run(block, x0, grad)  # warm-up
        off = _run(block, x0, grad)
        _assert_bitwise_equal(off, _run(block, x0, grad))  # determinism control
        assert counts == {"adds": 0, "casts": 0}
        monkeypatch.setenv("MCORE_FUSED_ADD_RMSNORM_NVFP4", "1")
        on = _run(block, x0, grad)
        assert counts == {"adds": fused, "casts": fused}
        _assert_bitwise_equal(off, on)


def test_consumer_weight_ready_before_read(monkeypatch):
    """The consumer's RMSNorm weight is published (its param all-gather finished) before the
    fused kernel reads it, also when it belongs to the next layer."""
    from megatron.core.utils import PARAM_READY_CALLBACK_ATTR

    events = []
    weight = torch.nn.Parameter(torch.ones(256, device="cuda", dtype=torch.bfloat16))
    setattr(weight, PARAM_READY_CALLBACK_ATTR, lambda: events.append("ready"))

    def fake_fused(x, residual, w, eps):
        events.append("read")
        return x + residual

    monkeypatch.setattr(fused_add_rmsnorm_module, "fused_add_rmsnorm_nvfp4", fake_fused)
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    out = fused_add_rmsnorm_module.fused_add_rmsnorm((x, None), x, 0.0, (weight, 1e-5))
    assert out is not None and events == ["ready", "read"]
