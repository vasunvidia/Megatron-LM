# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""fp8_dot_product_attention_cutedsl_bwd: config validation and the switch it hands to Transformer Engine."""

import os

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TEDotProductAttention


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
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_default_is_off():
    assert _config().fp8_dot_product_attention_cutedsl_bwd is False


def test_requires_fp8_dpa():
    with pytest.raises(ValueError, match="fp8_dot_product_attention_cutedsl_bwd"):
        _config(fp8_dot_product_attention=False, fp8_dot_product_attention_cutedsl_bwd=True)
    with pytest.raises(ValueError, match="fp8_dot_product_attention_cutedsl_bwd"):
        _config(fp8=None, fp8_dot_product_attention_cutedsl_bwd=True)


def test_accepts_fp8_and_fp4():
    assert _config(fp8_dot_product_attention_cutedsl_bwd=True).fp8_dot_product_attention_cutedsl_bwd
    cfg = _config(
        fp8=None, fp4="e2m1", fp4_recipe="nvfp4", fp8_dot_product_attention_cutedsl_bwd=True
    )
    assert cfg.fp8_dot_product_attention_cutedsl_bwd


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is not installed")
@pytest.mark.parametrize("flag", [False, True])
def test_te_switch(monkeypatch, flag):
    monkeypatch.delenv("NVTE_CUTEDSL_FUSED_ATTN_BWD", raising=False)
    Utils.initialize_model_parallel(1, 1)
    clear_nvte_env_vars()
    try:
        TEDotProductAttention(
            _config(fp8_dot_product_attention_cutedsl_bwd=flag),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
        )
        assert (os.environ.get("NVTE_CUTEDSL_FUSED_ATTN_BWD") == "1") == flag
    finally:
        monkeypatch.delenv("NVTE_CUTEDSL_FUSED_ATTN_BWD", raising=False)
        Utils.destroy_model_parallel()
