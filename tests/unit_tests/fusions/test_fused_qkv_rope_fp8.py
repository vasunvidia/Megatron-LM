# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

try:
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.attention.rope import (
        RotaryPositionEmbedding,
        apply_fused_qkv_rotary_pos_emb,
    )

    from megatron.core.fusions.fused_qkv_rope_fp8 import HAVE_TRITON, fused_qkv_rope_fp8_quantize

    HAVE_DEPS = bool(HAVE_TRITON) and te.is_fp8_available() and torch.cuda.is_available()
except ImportError:
    HAVE_DEPS = False

pytestmark = pytest.mark.skipif(not HAVE_DEPS, reason="needs TE with FP8, Triton and a GPU")

HEAD_DIM = 128


def _quantizer(pow2=False, eps=0.0):
    return te.Float8CurrentScalingQuantizer(
        fp8_dtype=te.DType.kFloat8E4M3,
        device=torch.device("cuda"),
        rowwise=True,
        columnwise=False,
        force_pow_2_scales=pow2,
        amax_epsilon=eps,
    )


@pytest.mark.parametrize("seq_length", [128, 1024, 2048 + 8])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("groups, q_per_group", [(8, 4), (4, 1), (2, 8)])
@pytest.mark.parametrize("pow2", [False, True])
def test_matches_te_rope_then_quantize(seq_length, batch_size, groups, q_per_group, pow2):
    split = [q_per_group * HEAD_DIM, HEAD_DIM, HEAD_DIM]
    torch.manual_seed(0)
    shape = (seq_length, batch_size, groups, sum(split))
    qkv = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 4
    emb = RotaryPositionEmbedding(HEAD_DIM, 1.0)(seq_length + 3)

    q_ref, k_ref, v_ref = apply_fused_qkv_rotary_pos_emb(qkv, emb, emb, split)
    quantizer = _quantizer(pow2)
    ref = quantizer(torch.cat([t.reshape(-1) for t in (q_ref, k_ref, v_ref)]))

    q, k, v = fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, quantizer)
    assert q.shape == q_ref.shape and k.shape == k_ref.shape and v.shape == v_ref.shape
    assert q.dtype == torch.bfloat16
    torch.testing.assert_close(q._scale_inv, ref._scale_inv, rtol=0, atol=0)
    assert k._scale_inv is q._scale_inv and v._scale_inv is q._scale_inv
    out = torch.cat([t._data.reshape(-1) for t in (q, k, v)])
    assert torch.equal(out.view(torch.uint8), ref._data.view(torch.uint8))


def test_backward_matches_te_rope():
    seq_length, batch_size, groups, q_per_group = 256, 2, 8, 4
    split = [q_per_group * HEAD_DIM, HEAD_DIM, HEAD_DIM]
    torch.manual_seed(0)
    qkv = torch.randn(
        seq_length, batch_size, groups, sum(split), dtype=torch.bfloat16, device="cuda"
    ).requires_grad_()
    emb = RotaryPositionEmbedding(HEAD_DIM, 1.0)(seq_length)

    ref = apply_fused_qkv_rotary_pos_emb(qkv, emb, emb, split)
    grads = [torch.randn_like(t) for t in ref]
    (grad_ref,) = torch.autograd.grad(ref, qkv, grads)

    out = fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, _quantizer())
    (grad,) = torch.autograd.grad(out, qkv, grads)
    torch.testing.assert_close(grad, grad_ref, rtol=0, atol=0)


def test_unsupported_inputs_return_none():
    split = [4 * 64, 64, 64]  # head dim != 128
    qkv = torch.randn(16, 2, 8, sum(split), dtype=torch.bfloat16, device="cuda")
    emb = RotaryPositionEmbedding(64, 1.0)(16)
    assert fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, _quantizer()) is None

    split = [4 * HEAD_DIM, HEAD_DIM, HEAD_DIM]
    qkv = torch.randn(16, 2, 8, sum(split), dtype=torch.float16, device="cuda")
    emb = RotaryPositionEmbedding(HEAD_DIM, 1.0)(16)
    assert fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, _quantizer()) is None


def _te_rope_backward(gq, gk, gv, freqs, split):
    from transformer_engine.pytorch.cpp_extensions.fused_attn import QKVFormat

    return tex.fused_qkv_rope_backward(
        gq, gk, gv, freqs, freqs, split, QKVFormat["sbhd"], False, 1, 0
    )


@pytest.mark.parametrize(
    "seq_length, batch_size, groups, q_per_group",
    [(8192, 2, 8, 4), (37, 3, 3, 3), (129, 1, 2, 8), (5, 2, 4, 1), (1, 1, 1, 1)],
)
@pytest.mark.parametrize("scale", [1.0, 1e-3, 300.0])
def test_triton_backward_bitwise_vs_te(seq_length, batch_size, groups, q_per_group, scale):
    from megatron.core.fusions.fused_qkv_rope_fp8 import _trig_tables, qkv_rope_backward

    split = [q_per_group * HEAD_DIM, HEAD_DIM, HEAD_DIM]
    torch.manual_seed(seq_length + groups)
    s, b, g = seq_length, batch_size, groups
    gq = torch.randn(s, b, g * q_per_group, HEAD_DIM, dtype=torch.bfloat16, device="cuda") * scale
    gk = torch.randn(s, b, g, HEAD_DIM, dtype=torch.bfloat16, device="cuda") * scale
    gv = torch.randn(s, b, g, HEAD_DIM, dtype=torch.bfloat16, device="cuda") * scale
    if seq_length > 4:
        gq[0, 0, 0, :4] = torch.tensor([float("inf"), float("-inf"), float("nan"), -0.0])
        gk[1, 0, 0, 70] = float("nan")
        gv[2, 0, 0, 5] = float("inf")
    freqs = RotaryPositionEmbedding(HEAD_DIM, rotary_base=500000)(seq_length + 3).contiguous()

    ref = _te_rope_backward(gq, gk, gv, freqs, split)
    out = qkv_rope_backward(gq, gk, gv, *_trig_tables(freqs), split)
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_backward_flag_uses_triton_and_matches_te(monkeypatch):
    import megatron.core.fusions.fused_qkv_rope_fp8 as fused

    seq_length, batch_size, groups, q_per_group = 256, 2, 8, 4
    split = [q_per_group * HEAD_DIM, HEAD_DIM, HEAD_DIM]
    torch.manual_seed(0)
    qkv = torch.randn(
        seq_length, batch_size, groups, sum(split), dtype=torch.bfloat16, device="cuda"
    ).requires_grad_()
    emb = RotaryPositionEmbedding(HEAD_DIM, 1.0)(seq_length)
    ref = apply_fused_qkv_rotary_pos_emb(qkv, emb, emb, split)
    grads = [torch.randn_like(t) for t in ref]
    (grad_ref,) = torch.autograd.grad(ref, qkv, grads)

    calls = []
    orig = fused.qkv_rope_backward
    monkeypatch.setattr(fused, "qkv_rope_backward", lambda *a: calls.append(1) or orig(*a))
    monkeypatch.setenv("MCORE_FAST_QKV_ROPE_BWD", "1")
    out = fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, _quantizer())
    (grad,) = torch.autograd.grad(out, qkv, grads)
    assert calls == [1]
    assert torch.equal(grad.view(torch.int16), grad_ref.view(torch.int16))

    monkeypatch.setenv("MCORE_FAST_QKV_ROPE_BWD", "0")
    out = fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, _quantizer())
    (grad,) = torch.autograd.grad(out, qkv, grads)
    assert calls == [1]
    assert torch.equal(grad.view(torch.int16), grad_ref.view(torch.int16))


def test_backward_rht_amax_flag_registers_amaxes_and_matches_te(monkeypatch):
    import megatron.core.fusions.fused_qkv_rope_fp8 as fused

    if not fused.HAVE_TE_RHT_AMAX or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("needs TE with precomputed NVFP4 RHT amaxes and compute capability 10.0+")
    from transformer_engine.common.recipe import NVFP4BlockScaling
    from transformer_engine.pytorch import precomputed_rht_amax
    from transformer_engine.pytorch.quantization import RecipeState

    seq_length, batch_size, groups, q_per_group = 256, 2, 8, 4
    split = [q_per_group * HEAD_DIM, HEAD_DIM, HEAD_DIM]
    torch.manual_seed(0)
    qkv = torch.randn(
        seq_length, batch_size, groups, sum(split), dtype=torch.bfloat16, device="cuda"
    ).requires_grad_()
    emb = RotaryPositionEmbedding(HEAD_DIM, 1.0)(seq_length)
    ref = apply_fused_qkv_rotary_pos_emb(qkv, emb, emb, split)
    grads = [torch.randn_like(t) for t in ref]
    (grad_ref,) = torch.autograd.grad(ref, qkv, grads)

    monkeypatch.setenv("MCORE_FAST_QKV_ROPE_BWD", "1")
    monkeypatch.setenv("MCORE_FAST_QKV_ROPE_BWD_RHT_AMAX", "1")
    precomputed_rht_amax._clear()
    out = fused_qkv_rope_fp8_quantize(qkv, emb, emb, split, _quantizer())
    (grad,) = torch.autograd.grad(out, qkv, grads)
    assert torch.equal(grad.view(torch.int16), grad_ref.view(torch.int16))

    # The NVFP4 cast of the gradient takes the registered amaxes: same result as computing them
    state = RecipeState.create(NVFP4BlockScaling(), mode="backward", num_quantizers=2)
    quantizer = state.make_quantizers()[0]
    quantizer.set_usage(rowwise=True, columnwise=True)
    # The QKV linear casts the gradient as [s * b, hidden]
    grad_2d = grad.view(seq_length * batch_size, -1)
    expected = tex.quantize(grad_2d, quantizer)
    amax = precomputed_rht_amax.take_rht_amax(grad_2d, quantizer)
    assert amax is not None
    assert torch.equal(amax[0], expected._amax_rowwise)
    assert torch.equal(amax[1], expected._amax_columnwise)
    precomputed_rht_amax._clear()
