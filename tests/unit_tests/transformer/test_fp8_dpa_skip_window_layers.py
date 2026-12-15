# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""fp8_dot_product_attention_skip_window_layers: sliding-window layers run core attention in high
precision under an FP8 autocast, full-attention layers keep FP8 dot product attention."""

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

if HAVE_TE:
    from transformer_engine.pytorch.fp8 import check_fp8_support

    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.fp8_utils import get_fp8_context

    fp8_available, reason_for_no_fp8 = check_fp8_support()
else:
    fp8_available, reason_for_no_fp8 = False, "Transformer Engine is not installed"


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
        fp8_dot_product_attention=True,
        window_size=(128, 0),
        window_attn_skip_freq=2,  # layer_number 1 is sliding window, layer_number 2 is full
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_skip_window_layers_requires_fp8_dpa_and_window():
    with pytest.raises(ValueError, match="fp8_dot_product_attention_skip_window_layers"):
        _config(fp8_dot_product_attention=False, fp8_dot_product_attention_skip_window_layers=True)
    with pytest.raises(ValueError, match="fp8_dot_product_attention_skip_window_layers"):
        _config(
            window_size=None,
            window_attn_skip_freq=None,
            fp8_dot_product_attention_skip_window_layers=True,
        )


def test_skip_window_layers_accepts_fp4():
    # The NVFP4 recipe's FP8 attention (fp8_dot_product_attention under fp4) is skipped the same way.
    cfg = _config(
        fp8=None, fp4="e2m1", fp4_recipe="nvfp4", fp8_dot_product_attention_skip_window_layers=True
    )
    assert cfg.fp8_dot_product_attention_skip_window_layers
    with pytest.raises(ValueError, match="fp8_dot_product_attention_skip_window_layers"):
        _config(fp8=None, fp8_dot_product_attention_skip_window_layers=True)


@pytest.mark.skipif(not (torch.cuda.is_available() and fp8_available), reason=reason_for_no_fp8)
class TestFp8DpaSkipWindowLayers:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("skip", [False, True])
    def test_window_layer_precision(self, skip, monkeypatch):
        # conftest turns both TE attention backends off per test; FP8 DPA needs the fused one.
        clear_nvte_env_vars()
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        # TE caches its backend choice per AttentionParams; start from a clean cache.
        from transformer_engine.pytorch.attention.dot_product_attention import (
            dot_product_attention as te_dpa,
        )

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
        config = _config(fp8_dot_product_attention_skip_window_layers=skip)
        swa = TEDotProductAttention(
            config, layer_number=1, attn_mask_type=AttnMaskType.causal, attention_type="self"
        ).cuda()
        full = TEDotProductAttention(
            config, layer_number=2, attn_mask_type=AttnMaskType.causal, attention_type="self"
        ).cuda()
        assert tuple(swa.window_size) == (128, 0)
        assert swa.fp8_dpa_skipped == skip
        assert not full.fp8_dpa_skipped

        torch.manual_seed(1234)
        s, b, h, hkv, d = 512, 2, 8, 2, 64
        q = torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(s, b, hkv, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        with get_fp8_context(config):
            out_swa = swa(q, k, v, None, AttnMaskType.causal)
            out_full = full(q, k, v, None, AttnMaskType.causal)
        # The full-attention layer always runs FP8 dot product attention; the window layer only
        # when the flag is off.
        assert full.fp8
        assert swa.fp8 == (not skip)
        (out_swa.float().square().sum() + out_full.float().square().sum()).backward()
        for t in (q, k, v):
            assert t.grad is not None and torch.isfinite(t.grad).all()

        # High-precision reference: the same window module outside any FP8 autocast.
        with torch.no_grad():
            ref_swa = swa(q, k, v, None, AttnMaskType.causal)
        assert not swa.fp8
        if skip:
            assert torch.equal(out_swa, ref_swa)
        else:
            assert not torch.equal(out_swa, ref_swa)
