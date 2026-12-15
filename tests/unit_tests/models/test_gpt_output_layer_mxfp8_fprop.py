# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""TransformerConfig.fp8_output_proj_fprop_only: the GPT output layer's forward GEMM in MXFP8.

The forward GEMM runs in MXFP8 (ColumnParallelLinear(mxfp8_fprop=True)); the backward must be
the stock high-precision ColumnParallelLinear backward. Checked here:
- config validation and layer-level rejections;
- forward logits: equal to TE's own MXFP8 linear forward, and close to the BF16 path;
- backward: for the same upstream gradient, dgrad and wgrad (weight.grad, or main_grad with
  gradient accumulation fusion) are bitwise equal to the stock path's, also with TP=2 with and
  without sequence parallelism (when run with at least 2 ranks);
- several micro-batches accumulating into main_grad;
- CUDA-graph capture and replay of forward + backward;
- the flag-off path never reaches the MXFP8 code;
- GPTModel wiring, untied and tied embeddings.

Run:
  torchrun --nproc-per-node=4 -m pytest \
      tests/unit_tests/models/test_gpt_output_layer_mxfp8_fprop.py
(nproc 1 works too; the TP=2 cases are then skipped). The MXFP8 GEMM needs Blackwell (SM >= 10).
"""

import warnings

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel import layers as tp_layers
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch import Linear as TELinear
    from transformer_engine.pytorch.fp8 import check_mxfp8_support, fp8_autocast

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

_HAVE_MXFP8 = HAVE_TE and torch.cuda.is_available() and bool(check_mxfp8_support()[0])
needs_mxfp8 = pytest.mark.skipif(not _HAVE_MXFP8, reason="MXFP8 GEMMs need TE and SM >= 10")

HIDDEN = 256
VOCAB = 512
SEQ = 64
MBS = 2


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def _layer_config(tp=1, sp=False, gaf=False, **overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        tensor_model_parallel_size=tp,
        sequence_parallel=sp,
        gradient_accumulation_fusion=gaf,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _make_pair(config, **kwargs):
    """(stock, mxfp8_fprop) ColumnParallelLinear layers holding the same weight values."""
    init = lambda w: torch.nn.init.normal_(w, std=0.02)
    layers = []
    for mxfp8_fprop in (False, True):
        layers.append(
            ColumnParallelLinear(
                HIDDEN,
                VOCAB,
                config=config,
                init_method=init,
                bias=False,
                gather_output=False,
                tp_group=parallel_state.get_tensor_model_parallel_group(),
                mxfp8_fprop=mxfp8_fprop,
                **kwargs,
            )
        )
    stock, mx = layers
    with torch.no_grad():
        mx.weight.copy_(stock.weight)
    return stock, mx


def _attach_main_grad(weight, dtype=torch.float32):
    weight.main_grad = torch.zeros(weight.shape, dtype=dtype, device=weight.device)
    weight.grad_added_to_main_grad = False


def _local_seq(tp, sp):
    return SEQ // tp if sp else SEQ


class TestConfig:
    """Config validation (no GPU work)."""

    def _cfg(self, **kwargs):
        return TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4, **kwargs)

    def test_default_off(self):
        assert self._cfg().fp8_output_proj_fprop_only is False

    def test_requires_fp8(self):
        with pytest.raises(ValueError, match="fp8 or fp4 mode"):
            self._cfg(fp8_output_proj_fprop_only=True)

    def test_requires_mxfp8_recipe(self):
        with pytest.raises(ValueError, match="fp8_recipe='mxfp8'"):
            self._cfg(fp8="e4m3", fp8_recipe="tensorwise", fp8_output_proj_fprop_only=True)

    def test_exclusive_with_fp8_output_proj(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            self._cfg(
                fp8="e4m3",
                fp8_recipe="mxfp8",
                fp8_output_proj=True,
                fp8_output_proj_fprop_only=True,
            )

    @pytest.mark.parametrize("fp8", ["e4m3", "hybrid"])
    def test_accepts_mxfp8(self, fp8):
        assert self._cfg(fp8=fp8, fp8_recipe="mxfp8", fp8_output_proj_fprop_only=True)

    def test_accepts_fp4(self):
        # Under the NVFP4 recipe the output layer is outside the FP4 autocast; the MXFP8
        # forward GEMM uses its own quantizers.
        assert self._cfg(fp4="e2m1", fp4_recipe="nvfp4", fp8_output_proj_fprop_only=True)


@pytest.mark.skipif(not (HAVE_TE and torch.cuda.is_available()), reason="needs TE and CUDA")
class TestLayerRejections:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _make(self, input_size=HIDDEN, output_size=VOCAB, **kwargs):
        return ColumnParallelLinear(
            input_size,
            output_size,
            config=_layer_config(),
            init_method=torch.nn.init.zeros_,
            mxfp8_fprop=True,
            **kwargs,
        )

    def test_rejects_bias(self):
        with pytest.raises(ValueError, match="bias"):
            self._make(bias=True)

    @pytest.mark.parametrize("input_size,output_size", [(HIDDEN + 16, VOCAB), (HIDDEN, VOCAB + 16)])
    def test_rejects_unaligned_dims(self, input_size, output_size):
        with pytest.raises(ValueError, match="multiples of 32"):
            self._make(input_size=input_size, output_size=output_size, bias=False)

    def test_flag_off_by_default(self):
        layer = ColumnParallelLinear(
            HIDDEN, VOCAB, config=_layer_config(), init_method=torch.nn.init.zeros_, bias=False
        )
        assert layer.mxfp8_fprop is False


@needs_mxfp8
class TestOutputLayerMxfp8Fprop:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _init(self, tp=1):
        if tp > Utils.world_size:
            pytest.skip(f"needs at least {tp} ranks")
        Utils.initialize_model_parallel(tp, 1)
        model_parallel_cuda_manual_seed(123)

    def _input(self, tp, sp, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(
            _local_seq(tp, sp), MBS, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g
        )

    def test_forward_matches_te_linear_and_bf16(self):
        """MXFP8 logits: bitwise TE Linear's MXFP8 forward GEMM, and close to the BF16 GEMM."""
        self._init()
        stock, mx = _make_pair(_layer_config())
        x = self._input(1, False)
        with torch.no_grad():
            y_stock, _ = stock(x)
            y_mx, _ = mx(x)

            te_linear = TELinear(HIDDEN, VOCAB, bias=False, params_dtype=torch.bfloat16)
            te_linear.weight.copy_(mx.weight)
            with fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
                y_te = te_linear(x)

        assert y_mx.dtype == y_stock.dtype and y_mx.shape == y_stock.shape
        assert torch.equal(y_mx, y_te), "MXFP8 forward differs from TE Linear's MXFP8 forward"
        assert not torch.equal(y_mx, y_stock), "MXFP8 forward did not engage"
        # E4M3 with 1x32 power-of-two block scales on both operands.
        assert _rel_err(y_mx, y_stock) < 0.1

    @pytest.mark.parametrize(
        "tp,sp,gaf",
        [
            (1, False, False),
            (1, False, True),
            (2, False, False),
            (2, False, True),
            (2, True, False),
            (2, True, True),
        ],
    )
    def test_backward_bitwise_equal_to_stock(self, tp, sp, gaf):
        """Same upstream gradient -> bitwise-identical dgrad and wgrad."""
        if gaf and not tp_layers._grad_accum_fusion_available:
            pytest.skip("gradient_accumulation_fusion needs APEX fused_weight_gradient_mlp_cuda")
        self._init(tp)
        stock, mx = _make_pair(_layer_config(tp=tp, sp=sp, gaf=gaf))
        if gaf:
            _attach_main_grad(stock.weight)
            _attach_main_grad(mx.weight)

        x0 = self._input(tp, sp)
        results = []
        for layer in (stock, mx):
            x = x0.clone().requires_grad_(True)
            y, _ = layer(x)
            dy = torch.randn(
                y.shape,
                device="cuda",
                dtype=y.dtype,
                generator=torch.Generator(device="cuda").manual_seed(1),
            )
            y.backward(dy)
            wgrad = layer.weight.main_grad.clone() if gaf else layer.weight.grad.clone()
            results.append((y.detach(), x.grad.clone(), wgrad))
        (y_s, dx_s, dw_s), (y_m, dx_m, dw_m) = results

        assert not torch.equal(y_s, y_m), "MXFP8 forward did not engage"
        assert torch.equal(dx_s, dx_m), "dgrad differs from the stock backward"
        assert torch.equal(dw_s, dw_m), "wgrad differs from the stock backward"
        if gaf:
            assert mx.weight.grad_added_to_main_grad is True

    @pytest.mark.parametrize("main_grad_dtype", [torch.float32, torch.bfloat16])
    def test_grad_accumulation_over_micro_batches(self, main_grad_dtype):
        """GA > 1: every micro-batch's wgrad lands in main_grad, bitwise like the stock path."""
        if not tp_layers._grad_accum_fusion_available:
            pytest.skip("gradient_accumulation_fusion needs APEX fused_weight_gradient_mlp_cuda")
        self._init()
        stock, mx = _make_pair(_layer_config(gaf=True))
        num_micro_batches = 3
        inputs = [self._input(1, False, seed=10 + i) for i in range(num_micro_batches)]
        dys = [
            torch.randn(
                SEQ,
                MBS,
                VOCAB,
                device="cuda",
                dtype=torch.bfloat16,
                generator=torch.Generator(device="cuda").manual_seed(20 + i),
            )
            for i in range(num_micro_batches)
        ]
        main_grads = []
        for layer in (stock, mx):
            _attach_main_grad(layer.weight, main_grad_dtype)
            for x, dy in zip(inputs, dys):
                y, _ = layer(x.clone().requires_grad_(True))
                y.backward(dy)
            main_grads.append(layer.weight.main_grad.clone())
        assert torch.equal(main_grads[0], main_grads[1])

        reference = sum(
            dy.reshape(-1, VOCAB).float().t() @ x.reshape(-1, HIDDEN).float()
            for x, dy in zip(inputs, dys)
        )
        assert _rel_err(main_grads[1], reference) < 2e-2, "a micro-batch's wgrad was dropped"

    def test_frozen_weight_forward_and_dgrad(self):
        """A frozen weight (linear_with_frozen_weight): MXFP8 forward, stock dgrad."""
        self._init()
        stock, mx = _make_pair(_layer_config())
        stock.weight.requires_grad_(False)
        mx.weight.requires_grad_(False)
        x0 = self._input(1, False)
        dy = torch.randn(SEQ, MBS, VOCAB, device="cuda", dtype=torch.bfloat16)
        out = []
        for layer in (stock, mx):
            x = x0.clone().requires_grad_(True)
            y, _ = layer(x)
            y.backward(dy)
            out.append((y.detach(), x.grad.clone()))
        assert not torch.equal(out[0][0], out[1][0])
        assert _rel_err(out[1][0], out[0][0]) < 0.1
        assert torch.equal(out[0][1], out[1][1])

    def test_unaligned_token_count_falls_back_to_bf16(self, monkeypatch):
        """A token count that is not a multiple of 32 runs the BF16 GEMM, warned once."""
        self._init()
        monkeypatch.setattr(tp_layers, "_MXFP8_FPROP_FALLBACK_WARNED", False)
        stock, mx = _make_pair(_layer_config())
        x = torch.randn(5, 1, HIDDEN, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                y_mx, _ = mx(x)
                mx(x)
            y_stock, _ = stock(x)
        assert torch.equal(y_mx, y_stock)
        assert sum("MXFP8 forward GEMM" in str(w.message) for w in caught) == 1

    def test_cuda_graph_capture_and_replay(self):
        """Forward + backward captured in a CUDA graph replay bitwise like eager execution."""
        self._init()
        _, mx = _make_pair(_layer_config())
        static_x = self._input(1, False).requires_grad_(True)
        static_dy = torch.randn(SEQ, MBS, VOCAB, device="cuda", dtype=torch.bfloat16)

        def step():
            y, _ = mx(static_x)
            dx, dw = torch.autograd.grad(y, (static_x, mx.weight), static_dy)
            return y, dx, dw

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_y, g_dx, g_dw = step()

        new_x = self._input(1, False, seed=7)
        new_dy = torch.randn_like(static_dy)
        with torch.no_grad():
            static_x.copy_(new_x)
            static_dy.copy_(new_dy)
        graph.replay()
        torch.cuda.synchronize()
        e_y, e_dx, e_dw = step()
        assert torch.equal(g_y, e_y)
        assert torch.equal(g_dx, e_dx)
        assert torch.equal(g_dw, e_dw)

    def test_flag_off_never_reaches_mxfp8_code(self, monkeypatch):
        self._init()
        stock, _ = _make_pair(_layer_config())

        def _fail(*args, **kwargs):
            raise AssertionError("MXFP8 forward reached with mxfp8_fprop=False")

        monkeypatch.setattr(tp_layers, "_mxfp8_fprop_linear_forward", _fail)
        x = self._input(1, False).requires_grad_(True)
        y, _ = stock(x)
        y.sum().backward()
        assert torch.equal(y.detach(), torch.matmul(x.detach(), stock.weight.detach().t()))


@needs_mxfp8
class TestGPTModelOutputLayerMxfp8Fprop:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _model(self, fprop_only, share_embeddings):
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.models.gpt.gpt_model import GPTModel

        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=HIDDEN,
            num_attention_heads=4,
            params_dtype=torch.bfloat16,
            bf16=True,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            fp8_output_proj_fprop_only=fprop_only,
        )
        return GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=VOCAB,
            max_sequence_length=SEQ,
            share_embeddings_and_output_weights=share_embeddings,
        ).cuda()

    @pytest.mark.parametrize("share_embeddings", [False, True])
    def test_gpt_model(self, share_embeddings):
        stock = self._model(False, share_embeddings)
        mx = self._model(True, share_embeddings)
        mx.load_state_dict(stock.state_dict())
        assert type(mx.output_layer) is ColumnParallelLinear
        assert mx.output_layer.mxfp8_fprop is True
        assert stock.output_layer.mxfp8_fprop is False

        input_ids = torch.randint(0, VOCAB, (MBS, SEQ), device="cuda")
        position_ids = torch.arange(SEQ, device="cuda").repeat(MBS, 1)
        attention_mask = torch.ones((MBS, 1, SEQ, SEQ), dtype=bool, device="cuda")

        logits = []
        for model in (stock, mx):
            model.eval()
            with torch.no_grad():
                logits.append(model(input_ids, position_ids, attention_mask))
        assert not torch.equal(logits[0], logits[1])
        assert _rel_err(logits[1], logits[0]) < 0.1

        mx.train()
        loss = mx(input_ids, position_ids, attention_mask, labels=input_ids)
        loss.float().mean().backward()
        weight = (
            mx.shared_embedding_or_output_weight() if share_embeddings else mx.output_layer.weight
        )
        assert weight.grad is not None and torch.isfinite(weight.grad).all()
