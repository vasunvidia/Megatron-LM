# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

import megatron.core.num_microbatches_calculator as microbatches_calculator
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBuffer
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, VocabParallelEmbedding
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

HIDDEN, VOCAB = 64, 128


class _OverwritingLinearFunction(torch.autograd.Function):
    """y = x @ w.T whose weight gradient is written into ``w.main_grad`` the way Transformer
    Engine's wgrad GEMM does: added, or written over it with ``overwrite_main_grad``, scaled by
    ``main_grad_scale``."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return x @ weight.t()

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        beta = 0 if getattr(weight, "overwrite_main_grad", False) else 1
        alpha = getattr(weight, "main_grad_scale", 1.0)
        torch.addmm(
            weight.main_grad,
            grad_out.reshape(-1, grad_out.shape[-1]).t(),
            x.reshape(-1, x.shape[-1]),
            beta=beta,
            alpha=alpha,
            out=weight.main_grad,
        )
        if hasattr(weight, "main_grad_scale"):
            weight.main_grad_scale_applied = True
        weight.grad_added_to_main_grad = True
        return grad_out @ weight, torch.zeros_like(weight)


class _Model(torch.nn.Module):
    """One parameter of each kind of gradient producer DDP sees."""

    def __init__(self, config):
        super().__init__()
        init = torch.nn.init.normal_
        # Megatron's embedding and linear layers with gradient accumulation fusion
        self.embedding = VocabParallelEmbedding(VOCAB, HIDDEN, init_method=init, config=config)
        self.column = ColumnParallelLinear(
            HIDDEN, HIDDEN, config=config, init_method=init, bias=False, gather_output=True
        )
        # A producer that honours overwrite_main_grad itself
        self.fused_weight = torch.nn.Parameter(torch.randn(HIDDEN, HIDDEN) / HIDDEN**0.5)
        # Gradients through param.grad and DDP's backward hook
        self.norm = torch.nn.LayerNorm(HIDDEN)
        self.linear = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, tokens):
        h = self.norm(self.embedding(tokens))
        h, _ = self.column(h)
        h = _OverwritingLinearFunction.apply(h, self.fused_weight)
        return self.linear(torch.nn.functional.gelu(h))


def _build(monkeypatch, overwrite, scale_fold, gradient_accumulation_fusion=True):
    monkeypatch.delenv("MCORE_DDP_OVERWRITE_MAIN_GRAD", raising=False)
    monkeypatch.setenv("MCORE_DDP_SCALE_FOLD", "1" if scale_fold else "0")
    torch.manual_seed(1234)
    config = TransformerConfig(
        num_attention_heads=1,
        num_layers=1,
        hidden_size=HIDDEN,
        gradient_accumulation_fusion=gradient_accumulation_fusion,
        use_cpu_initialization=True,
    )
    model = _Model(config).cuda()
    ddp_config = DistributedDataParallelConfig(
        overlap_grad_reduce=True,
        use_distributed_optimizer=True,
        bucket_size=4096,
        average_in_collective=False,
        skip_grad_zero_single_microbatch=overwrite,
    )
    return DistributedDataParallel(config, ddp_config=ddp_config, module=model)


def _step(ddp, step):
    ddp.zero_grad_buffer()
    rank = torch.distributed.get_rank()
    g = torch.Generator(device="cuda").manual_seed(100 * rank + step)
    # Few tokens, so most embedding rows get no gradient in a step
    tokens = torch.randint(0, VOCAB, (2, 8), device="cuda", generator=g)
    ddp(tokens).float().square().mean().backward()
    ddp.finish_grad_sync()
    torch.cuda.synchronize()
    return {name: p.main_grad.clone() for name, p in ddp.module.named_parameters()}


@pytest.fixture
def one_microbatch(monkeypatch):
    monkeypatch.setattr(microbatches_calculator, "get_num_microbatches", lambda: 1)


class TestSkipGradZeroWithScaleFold:
    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("scale_fold", [False, True], ids=["no_fold", "scale_fold"])
    @pytest.mark.parametrize("gaf", [False, True], ids=["grad", "gaf"])
    def test_bitwise_equal_to_zero_then_accumulate(
        self, monkeypatch, one_microbatch, scale_fold, gaf
    ):
        """Reduced gradients of several steps equal the stock ones bitwise, with and without the
        scale fold; the grad buffers are zeroed once."""
        resets = []
        stock_reset = _ParamAndGradBuffer.reset

        def counting_reset(buffer):
            resets.append(buffer)
            stock_reset(buffer)

        monkeypatch.setattr(_ParamAndGradBuffer, "reset", counting_reset)

        results = {}
        for overwrite in (False, True):
            resets.clear()
            ddp = _build(monkeypatch, overwrite, scale_fold, gradient_accumulation_fusion=gaf)
            results[overwrite] = [_step(ddp, step) for step in range(3)]
            num_buffers = len(ddp.buffers + ddp.expert_parallel_buffers)
            assert len(resets) == (num_buffers if overwrite else 3 * num_buffers)

        for step, (stock, overwritten) in enumerate(zip(results[False], results[True])):
            for name, grad in stock.items():
                torch.testing.assert_close(
                    overwritten[name], grad, rtol=0, atol=0, msg=f"step {step}: {name}"
                )
