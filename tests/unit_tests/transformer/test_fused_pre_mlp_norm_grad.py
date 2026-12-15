# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pre-MLP RMSNorm backward with more fused in (TE ``rmsnorm_bwd_fused``).

* ``fused_pre_mlp_norm_router_grad``: the MoE router gets its own output of the pre-MLP norm, so
  its input gradient and the experts' reach the norm backward separately and are summed in the
  kernel (no separate addition).
* ``fused_pre_mlp_norm_proj_grad``: the norm backward also writes its input gradient quantized
  to MXFP8 with linear_proj's grad-output quantizer; the attention bias-dropout-add backward
  hands that tensor to linear_proj, which skips its own quantization.

With TE's single-sweep RMSNorm backward (``NVTE_RMSNORM_BWD_SINGLE_SWEEP=1``) both are bitwise
the unfused path, so output, input gradient and every parameter gradient must be bitwise equal
to the flags-off layer (both with fused_residual_rmsnorm).
"""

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
    import transformer_engine as te
    import transformer_engine_torch as tex
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.module.base import TransformerEngineBaseModule
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

    HAVE_FUSED = hasattr(tex, "rmsnorm_bwd_fused")
except ImportError:
    HAVE_FUSED = False

pytestmark = pytest.mark.skipif(not HAVE_FUSED, reason="needs TE rmsnorm_bwd_fused")
_MXFP8_OK = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0)

HIDDEN = 512
SHAPE = (64, 4, HIDDEN)  # 256 rows: a multiple of 128 (MXFP8 emission)


def _assert_bitwise(actual, expected, what):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, what
    int_dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[actual.dtype]
    diff = int((actual.view(int_dtype) != expected.view(int_dtype)).sum())
    assert diff == 0, f"{what}: {diff} of {actual.numel()} elements differ"


class TestFusedPreMlpNormGrad:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        # Deterministic attention backward and the single-sweep RMSNorm backward everywhere.
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
        monkeypatch.setenv("NVTE_RMSNORM_BWD_SINGLE_SWEEP", "1")

    @staticmethod
    def _layer(proj=False, router=False, moe=False, fused_input=True, **extra):
        moe_kwargs = {}
        if moe:
            moe_kwargs = dict(
                num_moe_experts=4,
                moe_router_topk=1,  # one expert per token: a deterministic combine
                moe_router_pre_softmax=True,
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
            fused_residual_rmsnorm=True,
            fused_pre_mlp_norm_proj_grad=proj,
            fused_pre_mlp_norm_router_grad=router,
            **moe_kwargs,
            **extra,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            num_experts=4 if moe else None, moe_grouped_gemm=moe
        )
        return TransformerLayer(config, submodules).cuda()

    @staticmethod
    def _run(layer, steps=1, mxfp8=False):
        """Forward/backward over `steps` micro-batches (gradients accumulate)."""
        layer.train()
        layer.zero_grad(set_to_none=True)
        outs, in_grads = [], []
        for i in range(steps):
            gen = torch.Generator(device="cuda").manual_seed(5 + i)
            x = torch.randn(SHAPE, device="cuda", generator=gen).to(torch.bfloat16)
            out_grad = torch.randn(SHAPE, device="cuda", generator=gen).to(torch.bfloat16)
            inp = x.clone().requires_grad_(True)
            with te.pytorch.autocast(enabled=mxfp8, recipe=MXFP8BlockScaling() if mxfp8 else None):
                out, _ = layer(inp, attention_mask=None)
            out.backward(out_grad)
            outs.append(out.detach())
            in_grads.append(inp.grad)
        grads = {name: p.grad.clone() for name, p in layer.named_parameters() if p.grad is not None}
        return outs, in_grads, grads

    @staticmethod
    def _compare(ref, var):
        for name, a, b in (("output", var[0], ref[0]), ("input grad", var[1], ref[1])):
            for i, (x, y) in enumerate(zip(a, b)):
                _assert_bitwise(x, y, f"{name} {i}")
        assert var[2].keys() == ref[2].keys()
        for name, g in ref[2].items():
            _assert_bitwise(var[2][name], g, name)

    @staticmethod
    def _spy_fused(monkeypatch):
        calls = []
        orig = tex.rmsnorm_bwd_fused

        def spy(dz, dz2, x, add, rsigma, gamma, zcg, quantizer):
            out = orig(dz, dz2, x, add, rsigma, gamma, zcg, quantizer)
            calls.append(
                dict(dz2=dz2 is not None, add=add is not None, quantized=out[2] is not None)
            )
            return out

        monkeypatch.setattr(tex, "rmsnorm_bwd_fused", spy)
        return calls

    @staticmethod
    def _spy_proj_grad(monkeypatch):
        seen = []
        orig = TransformerEngineBaseModule.grad_output_preprocess

        def spy(ctx, grad_output, row_parallel_mode, quantizer):
            seen.append(isinstance(grad_output, MXFP8Tensor))
            return orig(ctx, grad_output, row_parallel_mode, quantizer)

        monkeypatch.setattr(
            TransformerEngineBaseModule, "grad_output_preprocess", staticmethod(spy)
        )
        return seen

    @pytest.mark.parametrize("steps", [1, 2], ids=["ga1", "ga2"])
    def test_router_grad_bitwise(self, monkeypatch, steps):
        """MoE layer: router + expert gradients summed in the norm kernel; bitwise."""
        layer_ref = self._layer(moe=True)
        layer_var = self._layer(moe=True, router=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        assert layer_var._fused_pre_mlp_norm_grad and not layer_ref._fused_pre_mlp_norm_grad
        ref = self._run(layer_ref, steps)
        calls = self._spy_fused(monkeypatch)
        var = self._run(layer_var, steps)
        assert len(calls) == steps and all(c["dz2"] and c["add"] for c in calls), calls
        self._compare(ref, var)

    @pytest.mark.skipif(not _MXFP8_OK, reason="MXFP8 needs SM 10.0+")
    @pytest.mark.parametrize("steps", [1, 2], ids=["ga1", "ga2"])
    @pytest.mark.parametrize("fused_input", [True, False], ids=["qkv_res", "plain_res"])
    @pytest.mark.parametrize("router", [False, True], ids=["proj", "proj_router"])
    def test_proj_grad_mxfp8_bitwise(self, monkeypatch, steps, fused_input, router):
        """MoE layer under MXFP8: linear_proj consumes the norm kernel's MXFP8 gradient;
        bitwise the layer that quantizes the BF16 gradient in linear_proj."""
        kw = dict(
            moe=True,
            fused_input=fused_input,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            moe_router_padding_for_quantization=True,
            moe_token_dispatcher_type="alltoall",  # the allgather dispatcher does not pad
        )
        layer_ref = self._layer(**kw)
        layer_var = self._layer(proj=True, router=router, **kw)
        layer_var.load_state_dict(layer_ref.state_dict())
        ref = self._run(layer_ref, steps, mxfp8=True)
        calls = self._spy_fused(monkeypatch)
        seen = self._spy_proj_grad(monkeypatch)
        var = self._run(layer_var, steps, mxfp8=True)
        assert len(calls) == steps, calls
        assert all(c["quantized"] and c["dz2"] == router for c in calls), calls
        # linear_proj received the MXFP8 gradient (once per micro-batch), linear_qkv the BF16 one
        assert sum(seen) == steps, seen
        self._compare(ref, var)
        assert layer_var._pending_proj_grad_handoff is None

    @pytest.mark.skipif(not _MXFP8_OK, reason="MXFP8 needs SM 10.0+")
    def test_proj_grad_off_without_fp8(self, monkeypatch):
        """BF16 run: no quantizer, the norm still runs fused, gradients bitwise."""
        layer_ref = self._layer(moe=True)
        layer_var = self._layer(moe=True, proj=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        ref = self._run(layer_ref)
        seen = self._spy_proj_grad(monkeypatch)
        var = self._run(layer_var)
        assert not any(seen)
        self._compare(ref, var)

    def test_eval_forward_unchanged(self):
        layer_ref = self._layer(moe=True)
        layer_var = self._layer(moe=True, router=True, proj=True)
        layer_var.load_state_dict(layer_ref.state_dict())
        layer_ref.eval()
        layer_var.eval()
        x = torch.randn(SHAPE, device="cuda").to(torch.bfloat16)
        with torch.no_grad():
            out_ref, _ = layer_ref(x, attention_mask=None)
            out_var, _ = layer_var(x, attention_mask=None)
        _assert_bitwise(out_var, out_ref, "eval output")
        assert layer_var._pending_proj_grad_handoff is None

    def test_requires_fused_residual_rmsnorm(self):
        with pytest.raises(ValueError):
            TransformerConfig(
                num_layers=1,
                hidden_size=HIDDEN,
                num_attention_heads=8,
                normalization="RMSNorm",
                fused_pre_mlp_norm_router_grad=True,
            )
