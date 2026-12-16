# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.grad_scale_fold import (
    fold_bucket_scaling,
    hook_grad_scale,
    is_power_of_two,
)
from megatron.core.tensor_parallel import ColumnParallelLinear, VocabParallelEmbedding
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class _MainGradLinearFunction(torch.autograd.Function):
    """y = x @ w.T whose weight gradient is written straight into ``w.main_grad``, the way a
    wgrad GEMM with gradient accumulation fusion does. ``honor_scale`` applies
    ``main_grad_scale`` as the GEMM alpha and marks the write."""

    @staticmethod
    def forward(ctx, x, weight, honor_scale):
        ctx.save_for_backward(x, weight)
        ctx.honor_scale = honor_scale
        return x @ weight.t()

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        alpha = 1.0
        if ctx.honor_scale:
            alpha = getattr(weight, "main_grad_scale", 1.0)
        x2d = x.reshape(-1, x.shape[-1])
        grad_out2d = grad_out.reshape(-1, grad_out.shape[-1])
        torch.addmm(
            weight.main_grad, grad_out2d.t(), x2d, beta=1, alpha=alpha, out=weight.main_grad
        )
        if ctx.honor_scale and hasattr(weight, "main_grad_scale"):
            weight.main_grad_scale_applied = True
        weight.grad_added_to_main_grad = True
        return grad_out @ weight, torch.zeros_like(weight), None


class _Model(torch.nn.Module):
    def __init__(self, hidden, vocab, honor_scale=True):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, hidden)
        self.norm = torch.nn.LayerNorm(hidden)
        self.fused_weight = torch.nn.Parameter(torch.randn(hidden, hidden) / hidden**0.5)
        self.linear = torch.nn.Linear(hidden, hidden, bias=False)
        self.honor_scale = honor_scale

    def forward(self, tokens):
        h = self.norm(self.embedding(tokens))
        h = _MainGradLinearFunction.apply(h, self.fused_weight, self.honor_scale)
        return self.linear(torch.nn.functional.gelu(h))


class _MegatronModel(torch.nn.Module):
    """Megatron's own producers that accumulate into main_grad (gradient accumulation fusion)."""

    def __init__(self, hidden, vocab, config):
        super().__init__()
        init = torch.nn.init.normal_
        self.embedding = VocabParallelEmbedding(vocab, hidden, init_method=init, config=config)
        self.column = ColumnParallelLinear(
            hidden, hidden, config=config, init_method=init, bias=False, gather_output=True
        )
        self.linear = torch.nn.Linear(hidden, hidden, bias=False)

    def forward(self, tokens):
        h, _ = self.column(self.embedding(tokens))
        return self.linear(torch.nn.functional.gelu(h))


def _build(
    monkeypatch,
    fold,
    dtype,
    seed=1234,
    honor_scale=True,
    distributed_optimizer=True,
    megatron_producers=False,
    grad_reduce_in_fp32=False,
):
    monkeypatch.setenv("MCORE_DDP_SCALE_FOLD", "1" if fold else "0")
    torch.manual_seed(seed)
    if megatron_producers:
        model_config = TransformerConfig(
            num_attention_heads=1,
            num_layers=1,
            hidden_size=64,
            gradient_accumulation_fusion=True,
            use_cpu_initialization=True,
        )
        model = _MegatronModel(hidden=64, vocab=128, config=model_config).cuda().to(dtype)
    else:
        model = _Model(hidden=64, vocab=128, honor_scale=honor_scale).cuda().to(dtype)
    ddp_config = DistributedDataParallelConfig(
        overlap_grad_reduce=True,
        use_distributed_optimizer=distributed_optimizer,
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        bucket_size=4096,
        average_in_collective=False,
    )
    config = TransformerConfig(num_attention_heads=1, num_layers=1, context_parallel_size=1)
    return DistributedDataParallel(config, ddp_config=ddp_config, module=model)


def _step(ddp, microbatches):
    ddp.zero_grad_buffer()
    rank = torch.distributed.get_rank()
    with ddp.no_sync():
        for m in range(microbatches - 1):
            g = torch.Generator(device="cuda").manual_seed(100 * rank + m)
            tokens = torch.randint(0, 128, (8, 16), device="cuda", generator=g)
            ddp(tokens).float().square().mean().backward()
    g = torch.Generator(device="cuda").manual_seed(100 * rank + microbatches)
    tokens = torch.randint(0, 128, (8, 16), device="cuda", generator=g)
    ddp(tokens).float().square().mean().backward()
    ddp.finish_grad_sync()
    torch.cuda.synchronize()


class TestGradScaleFold:
    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel()

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    def test_is_power_of_two(self):
        for value in (1.0, 0.5, 0.125, 2.0**-20, 4.0):
            assert is_power_of_two(value)
        for value in (0.0, -0.5, 1.0 / 3, 0.75, float("inf"), float("nan")):
            assert not is_power_of_two(value)

    def test_fold_bucket_scaling_skips_unfoldable_buckets(self):
        params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(5)]
        gtp_param = torch.nn.Parameter(torch.zeros(2))
        gtp_param.is_gtp_weight_remat = True
        buckets = [
            SimpleNamespace(
                gradient_scaling_factor=0.25,
                params_list=[params[0]],
                params_with_extra_main_grads=[],
                grad_data=torch.zeros(1),
            ),
            SimpleNamespace(
                gradient_scaling_factor=1.0 / 3,
                params_list=[params[1]],
                params_with_extra_main_grads=[],
                grad_data=torch.zeros(1),
            ),
            SimpleNamespace(
                gradient_scaling_factor=0.25,
                params_list=[params[2]],
                params_with_extra_main_grads=[params[2]],
                grad_data=torch.zeros(1),
            ),
            SimpleNamespace(
                gradient_scaling_factor=1.0,
                params_list=[params[3]],
                params_with_extra_main_grads=[],
                grad_data=torch.zeros(1),
            ),
            SimpleNamespace(
                gradient_scaling_factor=0.25,
                params_list=[gtp_param],
                params_with_extra_main_grads=[],
                grad_data=torch.zeros(1),
            ),
            SimpleNamespace(
                gradient_scaling_factor=0.25,
                params_list=[params[4]],
                params_with_extra_main_grads=[],
                grad_data=torch.zeros(1, dtype=torch.float16),
            ),
        ]
        assert fold_bucket_scaling([SimpleNamespace(buckets=buckets)]) == 1
        assert [b.gradient_scaling_factor for b in buckets] == [1.0, 1.0 / 3, 0.25, 1.0, 0.25, 0.25]
        assert params[0].main_grad_scale == 0.25 and params[0].main_grad_scale_applied is False
        assert not any(hasattr(p, "main_grad_scale") for p in params[1:] + [gtp_param])

    def test_hook_grad_scale_contract(self):
        param = torch.nn.Parameter(torch.zeros(2))
        param.grad_added_to_main_grad = False
        assert hook_grad_scale(param) is None
        param.main_grad_scale = 0.125
        param.main_grad_scale_applied = False
        assert hook_grad_scale(param) == 0.125
        param.main_grad_scale_applied = True
        assert hook_grad_scale(param) is None
        assert param.main_grad_scale_applied is False
        param.grad_added_to_main_grad = True
        with pytest.raises(RuntimeError, match="MCORE_DDP_SCALE_FOLD"):
            hook_grad_scale(param)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("microbatches", [1, 3])
    @pytest.mark.parametrize("distributed_optimizer", [True, False])
    def test_fold_is_bitwise_equal(self, monkeypatch, dtype, microbatches, distributed_optimizer):
        world_size = torch.distributed.get_world_size()
        if not is_power_of_two(1.0 / world_size) or world_size == 1:
            pytest.skip("needs a power-of-two data-parallel size larger than 1")
        ref = _build(monkeypatch, False, dtype, distributed_optimizer=distributed_optimizer)
        fold = _build(monkeypatch, True, dtype, distributed_optimizer=distributed_optimizer)
        assert not ref.grad_scaling_folded and fold.grad_scaling_folded
        for bucket_group in fold.bucket_groups:
            for bucket in bucket_group.buckets:
                assert bucket.gradient_scaling_factor == 1.0
        for param in fold.module.parameters():
            assert param.main_grad_scale == 1.0 / world_size
        for _ in range(2):
            _step(ref, microbatches)
            _step(fold, microbatches)
            for b_ref, b_fold in zip(ref.buffers, fold.buffers):
                assert torch.equal(
                    b_ref.grad_data.view(torch.uint8), b_fold.grad_data.view(torch.uint8)
                )
            for p_ref, p_fold in zip(ref.module.parameters(), fold.module.parameters()):
                assert torch.count_nonzero(p_ref.main_grad) > 0
                assert p_fold.main_grad_scale_applied is False

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
    @pytest.mark.parametrize("microbatches", [1, 3])
    def test_megatron_producers_fold_is_bitwise_equal(self, monkeypatch, dtype, microbatches):
        """Megatron's fused embedding and linear weight gradients apply main_grad_scale. FP16
        gradient buffers are not folded, so FP16 parameters reduce their gradients in FP32."""
        world_size = torch.distributed.get_world_size()
        if not is_power_of_two(1.0 / world_size) or world_size == 1:
            pytest.skip("needs a power-of-two data-parallel size larger than 1")
        fp32_grads = dtype == torch.float16
        ref = _build(
            monkeypatch, False, dtype, megatron_producers=True, grad_reduce_in_fp32=fp32_grads
        )
        fold = _build(
            monkeypatch, True, dtype, megatron_producers=True, grad_reduce_in_fp32=fp32_grads
        )
        assert fold.grad_scaling_folded
        for _ in range(2):
            _step(ref, microbatches)
            _step(fold, microbatches)
            for b_ref, b_fold in zip(ref.buffers, fold.buffers):
                assert torch.equal(
                    b_ref.grad_data.view(torch.uint8), b_fold.grad_data.view(torch.uint8)
                )
            for p_ref, p_fold in zip(ref.module.parameters(), fold.module.parameters()):
                assert torch.count_nonzero(p_ref.main_grad) > 0
                assert p_fold.main_grad_scale_applied is False

    def test_producer_without_scale_raises(self, monkeypatch):
        world_size = torch.distributed.get_world_size()
        if not is_power_of_two(1.0 / world_size) or world_size == 1:
            pytest.skip("needs a power-of-two data-parallel size larger than 1")
        ddp = _build(monkeypatch, True, torch.float32, honor_scale=False)
        with pytest.raises(RuntimeError, match="does not apply main_grad_scale"):
            _step(ddp, 1)
