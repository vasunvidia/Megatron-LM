# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.fusions import fused_lm_head_cross_entropy as fused_module
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not fused_module.HAVE_TE_LM_HEAD_CE, reason="Transformer Engine has no lm_head_cross_entropy"
)

SEQ, BATCH, VOCAB = 32, 2, 512


def _model(**config_overrides):
    # Position embeddings draw from the default generator, the rest from the RNG tracker
    torch.manual_seed(123)
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        bf16=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
        **config_overrides,
    )
    return GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        share_embeddings_and_output_weights=False,
    ).cuda()


def _batch():
    gen = torch.Generator(device="cuda").manual_seed(7)
    input_ids = torch.randint(0, VOCAB, (BATCH, SEQ), generator=gen, device="cuda")
    labels = torch.randint(0, VOCAB, (BATCH, SEQ), generator=gen, device="cuda")
    position_ids = torch.arange(SEQ, device="cuda").repeat(BATCH, 1)
    loss_mask = torch.ones(BATCH, SEQ, device="cuda")
    loss_mask[0, :5] = 0
    loss_mask[1, -3:] = 0
    return input_ids, position_ids, labels, loss_mask


class TestFusedLMHeadCrossEntropy:

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_matches_unfused(self, monkeypatch):
        """Same mean loss; gradients reaching the decoder are bitwise equal."""
        input_ids, position_ids, labels, loss_mask = _batch()

        def run(fused):
            monkeypatch.setenv("MCORE_FUSED_LM_HEAD_CE", "1" if fused else "0")
            model = _model()
            out = model(input_ids, position_ids, None, labels=labels, loss_mask=loss_mask)
            if fused:
                loss, loss_sum, num_tokens = out
                assert num_tokens.item() == loss_mask.sum().item()
            else:
                loss_sum = (out.float() * loss_mask).sum()
                loss = loss_sum / loss_mask.sum()
            loss.backward()
            grads = {name: p.grad for name, p in model.named_parameters()}
            return loss.detach(), loss_sum.detach(), grads

        ref_loss, ref_sum, ref_grads = run(fused=False)
        loss, loss_sum, grads = run(fused=True)

        torch.testing.assert_close(loss_sum, ref_sum, rtol=1e-6, atol=0)
        torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=0)
        for name, ref in ref_grads.items():
            if name == "output_layer.weight":
                # The weight-gradient GEMM may take a different cuBLAS algorithm
                torch.testing.assert_close(grads[name], ref, rtol=1.6e-2, atol=1e-5)
            else:
                torch.testing.assert_close(grads[name], ref, rtol=0, atol=0, msg=name)

    def test_unsupported_config_raises(self, monkeypatch):
        monkeypatch.setenv("MCORE_FUSED_LM_HEAD_CE", "1")
        model = _model(calculate_per_token_loss=True)
        input_ids, position_ids, labels, loss_mask = _batch()
        with pytest.raises(RuntimeError, match="calculate_per_token_loss"):
            model(input_ids, position_ids, None, labels=labels, loss_mask=loss_mask)

    def test_without_labels_returns_logits(self, monkeypatch):
        monkeypatch.setenv("MCORE_FUSED_LM_HEAD_CE", "1")
        model = _model()
        input_ids, position_ids, _, _ = _batch()
        logits = model(input_ids, position_ids, None)
        assert logits.shape == (BATCH, SEQ, VOCAB)
