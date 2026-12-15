# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""fp8_dot_product_attention_qkv_amax_from_producer: TEDotProductAttention hands the Q/K/V amax
attached by their producer to Transformer Engine, which then quantizes Q, K and V for FP8
current-scaling attention without concatenating them. Outputs and gradients are bitwise
unchanged."""

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

if HAVE_TE:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.fp8 import check_fp8_support

    from megatron.core.extensions import transformer_engine as mcore_te
    from megatron.core.extensions.transformer_engine import (
        TEDotProductAttention,
        pop_fp8_qkv_amax,
        set_fp8_qkv_amax,
    )
    from megatron.core.fp8_utils import get_fp8_context

    fp8_available, reason_for_no_fp8 = check_fp8_support()
    qkv_amax_supported = mcore_te._te_dpa_supports_qkv_amax
else:
    fp8_available, reason_for_no_fp8 = False, "Transformer Engine is not installed"
    qkv_amax_supported = False


def _config(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=512,
        num_attention_heads=8,
        num_query_groups=2,
        kv_channels=64,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        fp8="hybrid",
        fp8_recipe="tensorwise",
        fp8_dot_product_attention=True,
        window_size=(128, 0),
        window_attn_skip_freq=2,  # layer_number 1 is sliding window, layer_number 2 is full
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_qkv_amax_from_producer_requires_fp8_dpa():
    with pytest.raises(ValueError, match="fp8_dot_product_attention_qkv_amax_from_producer"):
        _config(
            fp8_dot_product_attention=False, fp8_dot_product_attention_qkv_amax_from_producer=True
        )
    with pytest.raises(ValueError, match="fp8_dot_product_attention_qkv_amax_from_producer"):
        _config(
            fp8=None,
            fp8_dot_product_attention=False,
            fp8_dot_product_attention_qkv_amax_from_producer=True,
        )
    assert not _config().fp8_dot_product_attention_qkv_amax_from_producer


def test_set_and_pop_fp8_qkv_amax():
    q = torch.zeros(2)
    amax = torch.ones(1)
    assert pop_fp8_qkv_amax(q) is None
    set_fp8_qkv_amax(q, amax)
    assert pop_fp8_qkv_amax(q) is amax
    assert pop_fp8_qkv_amax(q) is None


def _qkv_amax(q, k, v):
    """The amax FP8 current scaling computes over the concatenation of q, k and v."""
    amax = torch.zeros(1, dtype=torch.float32, device=q.device)
    tex.compute_amax(torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)]), amax)
    return amax


@pytest.mark.skipif(not (torch.cuda.is_available() and fp8_available), reason=reason_for_no_fp8)
@pytest.mark.skipif(not qkv_amax_supported, reason="TE DotProductAttention has no qkv_amax")
class TestFp8DpaQkvAmax:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _te_backend(monkeypatch, recipe):
        # conftest turns both TE attention backends off per test; FP8 DPA needs the fused one.
        clear_nvte_env_vars()
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        # bitwise-comparable backward
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        from transformer_engine.pytorch.attention.dot_product_attention import (
            dot_product_attention as te_dpa,
        )

        if recipe == "mxfp8_dpa_cs":
            # the gpt-oss setup: MXFP8 linear layers, current-scaling FP8 attention
            # (NVTE_DPA_FP8_RECIPE=Float8CurrentScaling, which TE reads at import)
            monkeypatch.setattr(te_dpa, "_dpa_fp8_recipe", "Float8CurrentScaling")

        monkeypatch.setattr(
            te_dpa,
            "_attention_backends",
            {
                "attention_params": None,
                "use_flash_attention": None,
                "flash_attention_backend": None,
                "use_fused_attention": None,
                "fused_attention_backend": None,
                "use_unfused_attention": None,
                "backend_selection_requires_update": False,
            },
        )
        # count the TE calls that quantize Q/K/V with a precomputed amax
        from transformer_engine.pytorch.attention.dot_product_attention import utils as dpa_utils

        calls = []
        real = dpa_utils.quantize_with_qkv_amax

        def spy(tensors, quantizer, amax):
            calls.append(amax)
            return real(tensors, quantizer, amax)

        monkeypatch.setattr(dpa_utils, "quantize_with_qkv_amax", spy)
        return calls

    @pytest.mark.parametrize("recipe", ["tensorwise", "mxfp8_dpa_cs"])
    @pytest.mark.parametrize("skip_window", [False, True])
    def test_producer_amax_reaches_te(self, monkeypatch, recipe, skip_window):
        if recipe == "mxfp8_dpa_cs":
            from transformer_engine.pytorch.fp8 import check_mxfp8_support

            ok, why = check_mxfp8_support()
            if not ok:
                pytest.skip(why)
        calls = self._te_backend(monkeypatch, recipe)
        fp8_recipe = "tensorwise" if recipe == "tensorwise" else "mxfp8"
        ref_config = _config(
            fp8_recipe=fp8_recipe, fp8_dot_product_attention_skip_window_layers=skip_window
        )
        config = _config(
            fp8_recipe=fp8_recipe,
            fp8_dot_product_attention_skip_window_layers=skip_window,
            fp8_dot_product_attention_qkv_amax_from_producer=True,
        )

        def module(cfg, layer_number):
            # A fresh module and FP8 state per run: the S/dP tensors of FP8 attention use delayed
            # scaling, whose scales move after every call, so only first calls are comparable.
            from transformer_engine.pytorch.quantization import FP8GlobalStateManager

            FP8GlobalStateManager.reset()
            return TEDotProductAttention(
                cfg,
                layer_number=layer_number,
                attn_mask_type=AttnMaskType.causal,
                attention_type="self",
            ).cuda()

        assert not module(ref_config, 1).qkv_amax_from_producer
        assert not module(ref_config, 2).qkv_amax_from_producer
        assert module(config, 2).qkv_amax_from_producer
        # a window layer outside the FP8 autocast takes no amax
        assert module(config, 1).qkv_amax_from_producer == (not skip_window)

        torch.manual_seed(1234)
        s, b, h, hkv, d = 512, 2, 8, 2, 64
        q0 = torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16)
        k0 = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16)
        v0 = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16) * 3
        dout = torch.randn(s, b, h * d, device="cuda", dtype=torch.bfloat16)

        def run(cfg, layer_number, attach):
            mod = module(cfg, layer_number)
            q, k, v = (x.clone().requires_grad_(True) for x in (q0, k0, v0))
            amax = _qkv_amax(q0, k0, v0)
            if attach:
                set_fp8_qkv_amax(q, amax)
            with get_fp8_context(cfg):
                out = mod(q, k, v, None, AttnMaskType.causal)
            out.backward(dout)
            leftover = pop_fp8_qkv_amax(q)
            return mod, out, (q.grad, k.grad, v.grad), amax, leftover

        for layer_number in (2, 1):
            n0 = len(calls)
            _, out_ref, grads_ref, _, _ = run(ref_config, layer_number, attach=False)
            assert len(calls) == n0
            # flag off: an attached amax is neither consumed nor used
            _, out_off, grads_off, amax_off, leftover_off = run(
                ref_config, layer_number, attach=True
            )
            assert len(calls) == n0 and leftover_off is amax_off
            # flag on
            mod, out, grads, amax, leftover = run(config, layer_number, attach=True)
            uses = mod.qkv_amax_from_producer
            assert leftover is (None if uses else amax), "amax not consumed as expected"
            assert len(calls) == n0 + int(uses), "TE did not quantize with the producer amax"
            if uses:
                assert calls[-1] is amax
                assert mod.fp8
            for o in (out_off, out):
                assert torch.equal(o, out_ref)
            for g in (grads_off, grads):
                for name, a, r in zip(("dq", "dk", "dv"), g, grads_ref):
                    assert torch.equal(a, r), name

    def test_without_attached_amax_unchanged(self, monkeypatch):
        """Flag on but no producer amax: TE quantizes as before."""
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager

        calls = self._te_backend(monkeypatch, "tensorwise")
        config = _config(fp8_dot_product_attention_qkv_amax_from_producer=True)
        torch.manual_seed(7)
        q = torch.randn(256, 1, 8, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(256, 1, 2, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(256, 1, 2, 64, device="cuda", dtype=torch.bfloat16)
        outs = []
        for attach in (False, True):
            FP8GlobalStateManager.reset()
            full = TEDotProductAttention(
                config, layer_number=2, attn_mask_type=AttnMaskType.causal, attention_type="self"
            ).cuda()
            if attach:
                set_fp8_qkv_amax(q, _qkv_amax(q, k, v))
            with get_fp8_context(config):
                outs.append(full(q, k, v, None, AttnMaskType.causal))
            assert len(calls) == int(attach)
        assert torch.equal(outs[0], outs[1])
