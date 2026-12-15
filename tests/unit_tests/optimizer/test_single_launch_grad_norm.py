# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""OptimizerConfig.use_single_launch_grad_norm: the L2 grad norm through Transformer Engine's
multi_tensor_l2norm_single_launch.

The flag must change only the kernel that computes the norm, not its bits: get_grad_norm_fp32 on
long tensor lists, and grad norms, params, main params and Adam moments after several clipped
steps of the distributed optimizer (default path and flat bucket Adam, alone and as two chained
optimizers that share the grad-stats group) are bitwise equal with the flag on and off. With the
flag on, the single-launch op computes the norm and multi_tensor_l2norm is not called.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

import megatron.core.optimizer.clip_grads as clip_grads
import megatron.core.optimizer.layer_wise_optimizer as layer_wise_optimizer
import megatron.core.optimizer.optimizer as optimizer_module
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import ChainedOptimizer, OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.clip_grads import get_grad_norm_fp32
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.optimizers import (  # noqa: F401
        multi_tensor_l2norm_single_launch,
    )

    HAVE_TE_OPS = True
except ImportError:
    HAVE_TE_OPS = False

# Flat bucket Adam (OptimizerConfig.use_flat_bucket_adam + TE multi_tensor_adam_flat) is a
# separate change; its cases run only where both are present.
try:
    from transformer_engine.pytorch.optimizers import multi_tensor_adam_flat  # noqa: F401

    HAVE_FLAT_BUCKET_ADAM = any(
        f.name == 'use_flat_bucket_adam' for f in dataclasses.fields(OptimizerConfig)
    )
except ImportError:
    HAVE_FLAT_BUCKET_ADAM = False

FLAT_BUCKET_ADAM_PARAMS = [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            not HAVE_FLAT_BUCKET_ADAM,
            reason="flat bucket Adam (use_flat_bucket_adam, multi_tensor_adam_flat) is required",
        ),
    ),
]

pytestmark = pytest.mark.skipif(
    not HAVE_TE_OPS, reason="Transformer Engine multi_tensor_l2norm_single_launch is required"
)


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel()
    yield
    Utils.destroy_model_parallel()


class _CallCounter:
    """Wraps an op and counts its calls."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


@pytest.fixture
def counted_l2norm_ops(monkeypatch):
    multi_launch = _CallCounter(clip_grads.l2_norm_impl)
    single_launch = _CallCounter(clip_grads.multi_tensor_l2norm_single_launch)
    monkeypatch.setattr(clip_grads, 'l2_norm_impl', multi_launch)
    monkeypatch.setattr(clip_grads, 'multi_tensor_l2norm_single_launch', single_launch)
    return multi_launch, single_launch


def _bits(tensor):
    return tensor.detach().view({4: torch.int32, 2: torch.int16}[tensor.element_size()])


def _grads(dtype, seed):
    """More than 110 tensors and 320 chunks (several multi_tensor_l2norm launches), sizes that cut
    chunks and 4-element vectors, misaligned views, magnitudes over 6 decades."""
    generator = torch.Generator(device='cuda').manual_seed(seed + Utils.rank)
    sizes = [(i * 2654435761) % 300_000 + 1 for i in range(150)] + [2048 * 32 * 5 + 3]
    flat = torch.randn(sum(sizes) + len(sizes), device='cuda', generator=generator).to(dtype)
    grads, offset = [], 0
    for i, n in enumerate(sizes):
        scale = 10.0 ** (6.0 * ((i * 7919) % 101) / 101 - 3.0)
        grads.append(flat[offset : offset + n].mul_(scale))
        offset += n + i % 2
    return grads


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_get_grad_norm_fp32_single_launch_is_bitwise(model_parallel, counted_l2norm_ops, dtype):
    multi_launch, single_launch = counted_l2norm_ops
    grads = _grads(dtype, seed=5)
    ref = get_grad_norm_fp32(grads)
    norm = get_grad_norm_fp32(grads, use_single_launch_l2norm=True)
    assert (multi_launch.calls, single_launch.calls) == (1, 1)
    assert isinstance(norm, torch.Tensor)
    assert torch.equal(_bits(norm), _bits(ref)), (norm.item(), ref.item())


def test_get_grad_norm_fp32_single_launch_requires_te_op(model_parallel, monkeypatch):
    monkeypatch.setattr(clip_grads, 'multi_tensor_l2norm_single_launch', None)
    grads = _grads(torch.float32, seed=6)
    with pytest.raises(RuntimeError, match="multi_tensor_l2norm_single_launch"):
        get_grad_norm_fp32(grads, use_single_launch_l2norm=True)
    get_grad_norm_fp32(grads)  # the default path does not need it


class _Net(torch.nn.Module):
    """A param with several 64K-element chunks, params whose sizes are not multiples of 4, and
    1-D params in the no-weight-decay group."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(37, 1300)
        self.norm = torch.nn.LayerNorm(1300)
        self.fc2 = torch.nn.Linear(1300, 611)
        self.fc3 = torch.nn.Linear(611, 9)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(self.norm(torch.relu(self.fc1(x))))))


def _build(use_single_launch_grad_norm, use_flat_bucket_adam, bucket_size, seed=1234):
    torch.manual_seed(seed)
    model = _Net().bfloat16().cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=bucket_size is not None,
        overlap_param_gather=False,
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )
    optimizer_config = OptimizerConfig(
        optimizer='adam',
        lr=1e-2,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-5,
        bf16=True,
        use_distributed_optimizer=True,
        clip_grad=1.0,
        use_single_launch_grad_norm=use_single_launch_grad_norm,
        **({'use_flat_bucket_adam': True} if use_flat_bucket_adam else {}),
    )
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    return model, optimizer


def _train(models, optimizer, steps):
    models = models if isinstance(models, (list, tuple)) else [models]
    grad_norms = []
    for step in range(steps):
        generator = torch.Generator(device='cuda').manual_seed(100 * step + Utils.rank)
        x = torch.randn(16, 37, device='cuda', generator=generator).bfloat16()
        for model in models:
            model.zero_grad_buffer()
        optimizer.zero_grad()
        # Large loss: the grad norm is above clip_grad, so every step clips.
        loss = sum(model(x).float().pow(2).mean() for model in models) * 1000.0
        loss.backward()
        for model in models:
            model.finish_grad_sync()
        update_successful, grad_norm, _ = optimizer.step()
        assert update_successful
        grad_norms.append(grad_norm.detach().clone())
    return grad_norms


def _dist_optimizers(optimizer):
    optimizers = getattr(optimizer, 'chained_optimizers', [optimizer])
    assert all(isinstance(o, DistributedOptimizer) for o in optimizers)
    return optimizers


@pytest.mark.parametrize("use_flat_bucket_adam", FLAT_BUCKET_ADAM_PARAMS)
@pytest.mark.parametrize("bucket_size", [None, 200_000])
def test_single_launch_grad_norm_matches_default_path(
    model_parallel, counted_l2norm_ops, use_flat_bucket_adam, bucket_size
):
    multi_launch, single_launch = counted_l2norm_ops
    ref_model, ref_optimizer = _build(False, use_flat_bucket_adam, bucket_size)
    model, optimizer = _build(True, use_flat_bucket_adam, bucket_size)
    steps = 3

    ref_norms = _train(ref_model, ref_optimizer, steps)
    assert (multi_launch.calls, single_launch.calls) == (steps, 0)
    norms = _train(model, optimizer, steps)
    assert (multi_launch.calls, single_launch.calls) == (steps, steps)

    for ref_norm, norm in zip(ref_norms, norms):
        assert ref_norm.item() > 1.0  # clipping is active
        assert torch.equal(_bits(norm), _bits(ref_norm)), (norm.item(), ref_norm.item())
    for (name, ref_param), (_, param) in zip(
        ref_model.named_parameters(), model.named_parameters()
    ):
        assert torch.equal(_bits(ref_param), _bits(param)), name
    for ref_opt, opt in zip(_dist_optimizers(ref_optimizer), _dist_optimizers(optimizer)):
        assert (
            getattr(ref_opt, '_use_flat_bucket_adam', False)
            == getattr(opt, '_use_flat_bucket_adam', False)
            == use_flat_bucket_adam
        )
        for ref_group, group in zip(ref_opt.optimizer.param_groups, opt.optimizer.param_groups):
            for ref_main, main in zip(ref_group['params'], group['params']):
                assert torch.equal(_bits(ref_main), _bits(main))
                for key in ('exp_avg', 'exp_avg_sq'):
                    assert torch.equal(
                        _bits(ref_opt.optimizer.state[ref_main][key]),
                        _bits(opt.optimizer.state[main][key]),
                    ), key


def _chain(use_single_launch_grad_norm, use_flat_bucket_adam):
    """A "dense" and an "expert" distributed optimizer that share the grad-stats group, chained as
    get_megatron_optimizer chains them for an MoE model whose expert DP group is the DP group:
    ChainedOptimizer.get_grad_norm then takes its shared-group branch (one norm over both
    optimizers' grads), which is the grad-norm call of a GPT-OSS EP=1 run."""
    parts = [
        _build(use_single_launch_grad_norm, use_flat_bucket_adam, None, seed=seed)
        for seed in (1234, 4321)
    ]
    optimizer = ChainedOptimizer([o for _, opt in parts for o in _dist_optimizers(opt)])
    assert len(optimizer.chained_optimizers) == 2
    assert optimizer.grads_states_parallel_group_is_shared()
    return [model for model, _ in parts], optimizer


@pytest.mark.parametrize("use_flat_bucket_adam", FLAT_BUCKET_ADAM_PARAMS)
def test_single_launch_grad_norm_chained_shared_group(
    model_parallel, counted_l2norm_ops, use_flat_bucket_adam
):
    multi_launch, single_launch = counted_l2norm_ops
    ref_models, ref_optimizer = _chain(False, use_flat_bucket_adam)
    models, optimizer = _chain(True, use_flat_bucket_adam)
    steps = 3

    ref_norms = _train(ref_models, ref_optimizer, steps)
    assert (multi_launch.calls, single_launch.calls) == (steps, 0)
    norms = _train(models, optimizer, steps)
    assert (multi_launch.calls, single_launch.calls) == (steps, steps)

    for ref_norm, norm in zip(ref_norms, norms):
        assert ref_norm.item() > 1.0  # clipping is active
        assert torch.equal(_bits(norm), _bits(ref_norm)), (norm.item(), ref_norm.item())
    for ref_model, model in zip(ref_models, models):
        for (name, ref_param), (_, param) in zip(
            ref_model.named_parameters(), model.named_parameters()
        ):
            assert torch.equal(_bits(ref_param), _bits(param)), name


def test_single_launch_grad_norm_default_off():
    assert OptimizerConfig().use_single_launch_grad_norm is False


@pytest.fixture
def recorded_grad_norm_calls(monkeypatch):
    """Replaces get_grad_norm_fp32 where the optimizers call it and records the flag it gets."""
    calls = []

    def fake_get_grad_norm_fp32(grads_for_norm, **kwargs):
        calls.append(kwargs.get('use_single_launch_l2norm', False))
        return 0.0

    monkeypatch.setattr(optimizer_module, 'get_grad_norm_fp32', fake_get_grad_norm_fp32)
    monkeypatch.setattr(layer_wise_optimizer, 'get_grad_norm_fp32', fake_get_grad_norm_fp32)
    return calls


@pytest.mark.parametrize("use_single_launch_grad_norm", [False, True])
def test_single_launch_grad_norm_reaches_dsa_split_norms(
    model_parallel, recorded_grad_norm_calls, use_single_launch_grad_norm
):
    """The two norms of separate DSA indexer clipping (dsa_indexer_clip_grad) take the flag too:
    a single optimizer and ChainedOptimizer's shared-group branch."""
    _, optimizer = _build(use_single_launch_grad_norm, False, None)
    for single in _dist_optimizers(optimizer):
        single.get_dsa_split_grad_norms()
    _, chained = _chain(use_single_launch_grad_norm, False)
    chained.get_dsa_split_grad_norms()
    assert recorded_grad_norm_calls == [use_single_launch_grad_norm] * (
        2 * len(_dist_optimizers(optimizer)) + 2
    )


@pytest.mark.parametrize("use_single_launch_grad_norm", [False, True])
def test_single_launch_grad_norm_reaches_layer_wise_optimizer(
    recorded_grad_norm_calls, use_single_launch_grad_norm
):
    """LayerWiseDistributedOptimizer computes its norms itself (get_grad_norm and the per-group
    norm); both take the flag."""
    child = SimpleNamespace(get_grads_for_grad_norm=lambda grad_norm_group=None: [])
    stub = SimpleNamespace(
        chained_optimizers=[child, child],
        grad_stats_parallel_group=None,
        config=OptimizerConfig(use_single_launch_grad_norm=use_single_launch_grad_norm),
    )
    LayerWiseDistributedOptimizer.get_grad_norm(stub)
    LayerWiseDistributedOptimizer._get_grad_norm_for_group(
        stub, optimizer_module.MTP_GRAD_NORM_GROUP
    )
    assert recorded_grad_norm_calls == [use_single_launch_grad_norm] * 2
