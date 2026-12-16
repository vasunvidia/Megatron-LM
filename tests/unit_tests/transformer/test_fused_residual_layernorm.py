# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Residual gradients accumulated by the layernorm backward instead of a separate addition.

* ``fused_residual_input_layernorm``: the self-attention residual is linear_qkv's alias of its
  input (TE ``LayerNormLinear(return_layernorm_input=True)``), so the residual gradient reaches
  linear_qkv's backward and is added by ``rmsnorm_bwd_add``.
* ``fused_residual_rmsnorm`` (existing): the pre-MLP RMSNorm returns the MLP residual
  (TE ops ``MakeExtraOutput`` + ``RMSNorm``, backward ``rmsnorm_bwd_add``).

With TE's single-sweep RMSNorm backward (``NVTE_RMSNORM_BWD_SINGLE_SWEEP=1``) the fused residual
add is bitwise the separate addition, so output, input gradient and every parameter gradient must
be bitwise equal to the flags-off layer. The regular TE kernels add in fp32 before rounding (close,
not bitwise).
"""

import inspect

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine as te  # pylint: disable=unused-import
    import transformer_engine_torch as tex

    HAVE_TE = True
    TE_RETURN_INPUT = (
        "return_layernorm_input"
        in inspect.signature(te.pytorch.LayerNormLinear.__init__).parameters
    )
except ImportError:
    HAVE_TE = False
    TE_RETURN_INPUT = False

pytestmark = pytest.mark.skipif(
    not TE_RETURN_INPUT, reason="needs TE LayerNormLinear(return_layernorm_input=...)"
)

HIDDEN = 512
SHAPE = (64, 4, HIDDEN)


def _assert_bitwise(actual, expected, what):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, what
    int_dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[actual.dtype]
    diff = int((actual.view(int_dtype) != expected.view(int_dtype)).sum())
    assert diff == 0, f"{what}: {diff} of {actual.numel()} elements differ"


class TestFusedResidualLayernorm:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.fixture(autouse=True)
    def _deterministic_attention(self, monkeypatch):
        # The unfused TE attention backend: a deterministic backward, so two layers compare bitwise.
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")

    @staticmethod
    def _layer(fused_input, fused_pre_mlp=False, moe=False, **extra):
        moe_kwargs = {}
        if moe:
            moe_kwargs = dict(
                num_moe_experts=4,
                moe_router_topk=1,  # one expert per token: a deterministic combine
                moe_router_pre_softmax=True,  # required with top-1
                moe_ffn_hidden_size=1024,
                moe_router_load_balancing_type="none",
                moe_router_dtype="fp32",
                moe_grouped_gemm=True,
            )
        config = TransformerConfig(
            num_layers=1,
            hidden_size=HIDDEN,
            num_attention_heads=8,
            ffn_hidden_size=1024,
            normalization="RMSNorm",
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bias_dropout_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            fused_residual_input_layernorm=fused_input,
            fused_residual_rmsnorm=fused_pre_mlp,
            **moe_kwargs,
            **extra,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=4 if moe else None, moe_grouped_gemm=moe
        )
        return TransformerLayer(config, submodules).cuda()

    @staticmethod
    def _inputs(seed=5):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(SHAPE, device="cuda", generator=gen).to(torch.bfloat16)
        out_grad = torch.randn(SHAPE, device="cuda", generator=gen).to(torch.bfloat16)
        return x, out_grad

    @staticmethod
    def _run(layer, steps=1):
        """Forward/backward over `steps` micro-batches (gradients accumulate)."""
        layer.train()
        layer.zero_grad(set_to_none=True)
        outs, in_grads = [], []
        for i in range(steps):
            x, out_grad = TestFusedResidualLayernorm._inputs(seed=5 + i)
            inp = x.clone().requires_grad_(True)
            out, _ = layer(inp, attention_mask=None)
            out.backward(out_grad)
            outs.append(out.detach())
            in_grads.append(inp.grad)
        grads = {name: p.grad.clone() for name, p in layer.named_parameters() if p.grad is not None}
        return outs, in_grads, grads

    def _compare(self, ref, var, bitwise=True):
        for name, a, b in (("output", var[0], ref[0]), ("input grad", var[1], ref[1])):
            for i, (x, y) in enumerate(zip(a, b)):
                if bitwise or name == "output":
                    _assert_bitwise(x, y, f"{name} {i}")
                else:
                    torch.testing.assert_close(x.float(), y.float(), rtol=2**-6, atol=1e-2)
        assert var[2].keys() == ref[2].keys()
        for name, g in ref[2].items():
            if bitwise:
                _assert_bitwise(var[2][name], g, name)
            else:
                torch.testing.assert_close(var[2][name].float(), g.float(), rtol=2**-6, atol=1e-2)

    def _count_bwd_add(self, monkeypatch):
        calls = {"rmsnorm_bwd_add": 0}
        orig = tex.rmsnorm_bwd_add

        def counting(*args, **kwargs):
            calls["rmsnorm_bwd_add"] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(tex, "rmsnorm_bwd_add", counting)
        return calls

    @pytest.mark.parametrize("steps", [1, 2], ids=["ga1", "ga2"])
    def test_input_layernorm_bitwise(self, monkeypatch, steps):
        monkeypatch.setenv("NVTE_RMSNORM_BWD_SINGLE_SWEEP", "1")
        layer_ref = self._layer(fused_input=False)
        layer_var = self._layer(fused_input=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        assert layer_var._attn_residual_from_qkv and not layer_ref._attn_residual_from_qkv
        ref = self._run(layer_ref, steps)
        calls = self._count_bwd_add(monkeypatch)
        var = self._run(layer_var, steps)
        assert calls["rmsnorm_bwd_add"] == steps, "the residual must reach rmsnorm_bwd_add"
        self._compare(ref, var)
        assert layer_var.self_attention.linear_qkv.pop_residual_input() is None

        # eval / no-grad forward: nothing captured, same output
        layer_ref.eval()
        layer_var.eval()
        x, _ = self._inputs()
        with torch.no_grad():
            out_ref, _ = layer_ref(x, attention_mask=None)
            out_var, _ = layer_var(x, attention_mask=None)
        _assert_bitwise(out_var, out_ref, "eval output")
        assert layer_var.self_attention.linear_qkv.pop_residual_input() is None

    def test_input_layernorm_regular_kernels_close(self, monkeypatch):
        monkeypatch.setenv("NVTE_RMSNORM_BWD_SINGLE_SWEEP", "0")
        layer_ref = self._layer(fused_input=False)
        layer_var = self._layer(fused_input=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        self._compare(self._run(layer_ref), self._run(layer_var), bitwise=False)

    @pytest.mark.parametrize("steps", [1, 2], ids=["ga1", "ga2"])
    def test_moe_layer_both_norms_bitwise(self, monkeypatch, steps):
        """MoE layer: the input layernorm (linear_qkv) and the pre-MLP RMSNorm both fold the
        residual gradient: two rmsnorm_bwd_add per micro-batch, results bitwise."""
        monkeypatch.setenv("NVTE_RMSNORM_BWD_SINGLE_SWEEP", "1")
        layer_ref = self._layer(fused_input=False, fused_pre_mlp=False, moe=True)
        layer_var = self._layer(fused_input=True, fused_pre_mlp=True, moe=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        assert layer_var._pre_mlp_layernorm_returns_residual
        ref = self._run(layer_ref, steps)
        calls = self._count_bwd_add(monkeypatch)
        var = self._run(layer_var, steps)
        assert calls["rmsnorm_bwd_add"] == 2 * steps
        self._compare(ref, var)

    def test_fp32_residual_falls_back(self, monkeypatch):
        """An FP32 residual is not linear_qkv's input: the residual is kept, results unchanged."""
        monkeypatch.setenv("NVTE_RMSNORM_BWD_SINGLE_SWEEP", "1")
        layer_ref = self._layer(fused_input=False, fp32_residual_connection=True)
        layer_var = self._layer(fused_input=True, fp32_residual_connection=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        calls = self._count_bwd_add(monkeypatch)
        layer_var.train()
        x, out_grad = self._inputs()
        x = x.float().requires_grad_(True)
        out, _ = layer_var(x, attention_mask=None)
        out.float().backward(out_grad.float())
        assert calls["rmsnorm_bwd_add"] == 0
        assert layer_var.self_attention.linear_qkv.pop_residual_input() is None

    def test_off_without_fused_input_layernorm(self):
        """A layer whose input layernorm is a separate module keeps the option off."""
        from megatron.core.extensions.transformer_engine import TENorm
        from megatron.core.transformer.spec_utils import ModuleSpec

        config = TransformerConfig(
            num_layers=1,
            hidden_size=HIDDEN,
            num_attention_heads=8,
            normalization="RMSNorm",
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            fused_residual_input_layernorm=True,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules()
        submodules.input_layernorm = TENorm
        layer = TransformerLayer(config, submodules)
        assert not layer._attn_residual_from_qkv
