# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""OptimizerConfig.bucket_grad_norm: the L2 grad norm from block sums taken per DDP bucket as
each grad reduce-scatter finishes.

The flag must not change any bit: grad norms, params, main params and Adam moments after several
clipped (and unclipped) steps of the flat-bucket distributed optimizer -- one or several buckets,
alone and as two chained optimizers that share the grad-stats group, eagerly and with the
optimizer step deferred into a captured full-iteration CUDA graph -- are bitwise equal to the
default norm (multi_tensor_l2norm). With the flag on, the norm is read from the per-bucket
partials (also inside the graph capture) and only the first norm, gradient scaling after the
reduce and unsupported tensor lists fall back to the full norm.
"""

import pytest
import torch

import megatron.core.optimizer.clip_grads as clip_grads
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.full_cuda_graph import get_shared_capture_stream
from megatron.core.optimizer import ChainedOptimizer, OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.bucket_grad_norm import BucketGradNorm
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.optimizer.test_flat_adam_deferred_in_graph import _Loop, _reset_graph_state
from tests.unit_tests.optimizer.test_flat_bucket_adam import (
    _assert_bitwise_equal,
    _bits,
    _dist_optimizers,
)
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.optimizers import (  # noqa: F401
        multi_tensor_adam_flat_capturable,
        multi_tensor_l2norm_single_launch_partials,
    )

    HAVE_TE_OPS = True
except ImportError:
    HAVE_TE_OPS = False

pytestmark = pytest.mark.skipif(
    not HAVE_TE_OPS,
    reason="Transformer Engine multi_tensor_l2norm_single_launch_partials and "
    "multi_tensor_adam_flat_capturable are required",
)


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    _reset_graph_state()
    yield
    _reset_graph_state()
    Utils.destroy_model_parallel()


class _Net(torch.nn.Module):
    """A param with several 64K-element chunks (and several multi_tensor_l2norm launches in all),
    params whose sizes are not multiples of 4, and 1-D params."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(37, 1300)
        self.norm = torch.nn.LayerNorm(1300)
        self.fc2 = torch.nn.Linear(1300, 611)
        self.fc3 = torch.nn.Linear(611, 9)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(self.norm(torch.relu(self.fc1(x))))))

    @staticmethod
    def make_input(generator):
        return torch.randn(16, 37, device='cuda', generator=generator).bfloat16()


def _build(bucket_grad_norm, bucket_size, flat=True, deferred=False, seed=1234, **ddp_kwargs):
    torch.manual_seed(seed)
    model = _Net().bfloat16().cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=bucket_size is not None,
        overlap_param_gather=False,
        **ddp_kwargs,
    )
    # As megatron.training does for full-iteration CUDA graphs.
    stream = get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )
    torch.cuda.current_stream().wait_stream(stream)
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
        use_flat_bucket_adam=flat,
        flat_adam_deferred_in_graph=deferred,
        # The reference uses multi_tensor_l2norm; the fallback norms of the run the
        # single-launch op (both bitwise equal).
        use_single_launch_grad_norm=bucket_grad_norm,
        bucket_grad_norm=bucket_grad_norm,
    )
    return model, get_megatron_optimizer(optimizer_config, [model])


def _chain(bucket_grad_norm, bucket_size):
    """A "dense" and an "expert" distributed optimizer chained with a shared grad-stats group (the
    grad-norm call of a GPT-OSS EP=1 run): one norm over the grads of both models' buckets."""
    parts = [_build(bucket_grad_norm, bucket_size, seed=seed) for seed in (1234, 4321)]
    optimizer = ChainedOptimizer([o for _, opt in parts for o in _dist_optimizers(opt)])
    assert optimizer.grads_states_parallel_group_is_shared()
    return [model for model, _ in parts], optimizer


def _train(models, optimizer, steps, loss_scale=1000.0, scale_after_reduce=None):
    models = models if isinstance(models, (list, tuple)) else [models]
    norms = []
    for step in range(steps):
        generator = torch.Generator(device='cuda').manual_seed(100 * step + Utils.rank)
        x = _Net.make_input(generator)
        for model in models:
            model.zero_grad_buffer()
        optimizer.zero_grad()
        loss = sum(model(x).float().pow(2).mean() for model in models) * loss_scale
        loss.backward()
        for model in models:
            model.finish_grad_sync()
            if scale_after_reduce is not None:  # as finalize_model_grads for per-token loss
                model.scale_gradients(torch.tensor(scale_after_reduce, device='cuda'))
        update_successful, grad_norm, _ = optimizer.step()
        assert update_successful
        norms.append(torch.as_tensor(grad_norm, device='cuda').detach().clone().reshape(-1)[:1])
    return norms


def _helper(optimizer):
    for opt in [optimizer] + list(getattr(optimizer, 'chained_optimizers', [])):
        if getattr(opt, '_bucket_grad_norm', None) is not None:
            return opt._bucket_grad_norm
    return None


class _CallCounter:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


@pytest.fixture
def full_norms(monkeypatch):
    """Counts the norms computed from the gradients (multi-launch and single-launch op)."""
    multi = _CallCounter(clip_grads.l2_norm_impl)
    single = _CallCounter(clip_grads.multi_tensor_l2norm_single_launch)
    monkeypatch.setattr(clip_grads, 'l2_norm_impl', multi)
    monkeypatch.setattr(clip_grads, 'multi_tensor_l2norm_single_launch', single)
    return lambda: multi.calls + single.calls


@pytest.fixture
def norm_calls(monkeypatch):
    """Records (capturing, from partials) for every BucketGradNorm.try_norm call."""
    calls = []
    original = BucketGradNorm.try_norm

    def try_norm(self, grads):
        norm = original(self, grads)
        calls.append((torch.cuda.is_current_stream_capturing(), norm is not None))
        return norm

    monkeypatch.setattr(BucketGradNorm, 'try_norm', try_norm)
    return calls


def _assert_norms_equal(ref_norms, norms):
    for step, (ref, norm) in enumerate(zip(ref_norms, norms)):
        assert torch.equal(_bits(ref), _bits(norm)), (step, ref.item(), norm.item())


STEPS = 4


@pytest.mark.parametrize("bucket_size", [None, 50_000])
@pytest.mark.parametrize("loss_scale", [1000.0, 1e-4])  # clipped / not clipped
def test_bucket_grad_norm_bitwise(model_parallel, full_norms, bucket_size, loss_scale):
    ref_model, ref_optimizer = _build(False, bucket_size)
    ref_norms = _train(ref_model, ref_optimizer, STEPS, loss_scale)
    assert full_norms() == STEPS and _helper(ref_optimizer) is None
    assert all((n.item() > 1.0) == (loss_scale > 1.0) for n in ref_norms)  # clip active or not

    model, optimizer = _build(True, bucket_size)
    norms = _train(model, optimizer, STEPS, loss_scale)
    _assert_norms_equal(ref_norms, norms)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)

    helper = _helper(optimizer)
    num_buckets = len(helper.bucket_work)
    assert num_buckets == sum(len(b.buckets) for b in model.buffers)
    assert (num_buckets > 1) == (bucket_size is not None)
    # The first norm lays out the partials (full norm); every later one reads them.
    assert full_norms() == STEPS + 1
    assert helper.stats == {
        "partials": num_buckets * (STEPS - 1),
        "norms": STEPS - 1,
        "fallbacks": 1,
    }
    for buffer in ref_model.buffers:  # flag off: no hooks
        assert all(bucket.post_grad_reduce_hooks == () for bucket in buffer.buckets)


def test_bucket_grad_norm_chained_shared_group(model_parallel, full_norms):
    ref_models, ref_optimizer = _chain(False, 50_000)
    ref_norms = _train(ref_models, ref_optimizer, STEPS)
    models, optimizer = _chain(True, 50_000)
    norms = _train(models, optimizer, STEPS)
    _assert_norms_equal(ref_norms, norms)
    for ref_model, model in zip(ref_models, models):
        for (name, ref_param), (_, param) in zip(
            ref_model.named_parameters(), model.named_parameters()
        ):
            assert torch.equal(_bits(ref_param), _bits(param)), name
    helper = _helper(optimizer)
    assert helper is optimizer._bucket_grad_norm  # one norm over both optimizers' grads
    assert len(helper.bucket_work) == sum(len(b.buckets) for m in models for b in m.buffers)
    assert helper.stats["norms"] == STEPS - 1 and full_norms() == STEPS + 1


def test_bucket_grad_norm_falls_back_after_scaling(model_parallel, full_norms):
    """Gradients scaled after their reduce (per-token loss): the partials are stale, the norm is
    computed from the gradients."""
    ref_model, ref_optimizer = _build(False, 50_000)
    ref_norms = _train(ref_model, ref_optimizer, STEPS, scale_after_reduce=0.5)
    model, optimizer = _build(True, 50_000)
    norms = _train(model, optimizer, STEPS, scale_after_reduce=0.5)
    _assert_norms_equal(ref_norms, norms)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)
    assert _helper(optimizer).stats["norms"] == 0 and full_norms() == 2 * STEPS


def test_bucket_grad_norm_unsupported_tensor_list(model_parallel):
    """Default distributed-optimizer path: the norm reads FP32 main grads, which are not views
    into the (BF16) bucket shards; the flag changes nothing."""
    ref_model, ref_optimizer = _build(False, 50_000, flat=False)
    ref_norms = _train(ref_model, ref_optimizer, STEPS)
    model, optimizer = _build(True, 50_000, flat=False)
    norms = _train(model, optimizer, STEPS)
    _assert_norms_equal(ref_norms, norms)
    helper = _helper(optimizer)
    assert helper.bucket_work == {} and helper.stats["norms"] == 0
    assert helper.stats["fallbacks"] == STEPS


def _graph_run(bucket_grad_norm, steps=7, flush_after=3):
    """Deferred (in-graph) flat Adam through FullCudaGraphWrapper: eager warm-up iterations 0-1,
    capture at 2, replays after; an evaluation flush after `flush_after`; a final flush."""
    _reset_graph_state()
    model, optimizer = _build(bucket_grad_norm, 50_000, deferred=True)
    loop = _Loop(model, optimizer, zero_in_graph=True)
    losses, norms = [], []
    for step in range(steps):
        loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
        if step == flush_after:
            optimizer.prepare_model_params_for_param_sync()
    optimizer.flush_deferred_step()
    torch.cuda.synchronize()
    return model, optimizer, losses, norms


def test_bucket_grad_norm_in_graph(model_parallel, full_norms, norm_calls):
    ref_model, ref_optimizer, ref_losses, ref_norms = _graph_run(False)
    ref_full = full_norms()
    model, optimizer, losses, norms = _graph_run(True)
    _assert_norms_equal(ref_losses, losses)
    _assert_norms_equal(ref_norms, norms)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)
    # Norm calls: eager prologue of iteration 1 (lays out the partials: full norm), the graph
    # capture of iteration 2 (partials; their kernels are captured after each bucket's
    # reduce-scatter wait and replay with it), the evaluation flush and the final flush.
    assert norm_calls == [(False, False), (True, True), (False, True), (False, True)]
    assert full_norms() - ref_full == 1
    assert len(_helper(optimizer).bucket_work) > 1


def test_bucket_grad_norm_default_off():
    assert OptimizerConfig().bucket_grad_norm is False


def test_bucket_grad_norm_refuses_tensor_parallelism():
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        with pytest.raises(NotImplementedError, match="tensor or pipeline parallelism"):
            BucketGradNorm([], 2048 * 32)
    finally:
        Utils.destroy_model_parallel()
