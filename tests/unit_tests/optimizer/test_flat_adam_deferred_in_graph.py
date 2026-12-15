# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""OptimizerConfig.flat_adam_deferred_in_graph: the flat-bucket Adam step inside the training graph.

A training loop shaped like Megatron-Bridge's (zero grads, forward_backward through
FullCudaGraphWrapper, optimizer.step()) must give bitwise identical losses, params, main params,
Adam moments and step counters with the deferred step as with the eager flat Adam step after the
replay -- across the eager warm-up iterations, the graph capture and the replays, an evaluation
flush in the middle (after which a replay must apply nothing), a state_dict flush and the final
flush. The reported grad norm is the previous step's. Unsupported settings are refused.
"""

import gc

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.full_cuda_graph import (
    FullCudaGraphWrapper,
    StaticBufferLoader,
    get_shared_capture_stream,
)
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.optimizer import OptimizerConfig, deferred_step, get_megatron_optimizer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.optimizer.test_flat_bucket_adam import (
    _assert_bitwise_equal,
    _bits,
    _dist_optimizers,
    _Net,
)
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.optimizers import (  # noqa: F401
        multi_tensor_adam_flat,
        multi_tensor_adam_flat_capturable,
    )

    HAVE_CAPTURABLE_FLAT_ADAM = True
except ImportError:
    HAVE_CAPTURABLE_FLAT_ADAM = False

HAVE_SKIP_GRAD_ZERO = hasattr(DistributedDataParallelConfig(), 'skip_grad_zero_single_microbatch')

pytestmark = pytest.mark.skipif(
    not HAVE_CAPTURABLE_FLAT_ADAM,
    reason="Transformer Engine multi_tensor_adam_flat_capturable is required",
)

LOSS_SCALE = 1000.0  # grad norms above clip_grad, so the grads are clipped


def _reset_graph_state():
    graph = FullCudaGraphWrapper.cuda_graph.get('training')
    # Collect unreachable CUDA graphs of earlier runs (e.g. OwnerQuantizeRunner graphs held in reference
    # cycles) now: a cyclic GC pass inside a later capture would destroy them mid-capture and invalidate it.
    gc.collect()
    torch.cuda.synchronize()
    FullCudaGraphWrapper.curr_iteration = {'training': 0, 'validation': 0}
    FullCudaGraphWrapper.cuda_graph = {'training': None, 'validation': None}
    FullCudaGraphWrapper.result = {'training': None, 'validation': None}
    StaticBufferLoader.static_buffers = {'training': [], 'validation': []}
    deferred_step.reset()
    if graph is not None:
        graph.reset()


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel()
    # Graph capture registers the tracker's generators (TE tracker, as test_full_cuda_graph.py).
    model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    _reset_graph_state()
    yield
    _reset_graph_state()
    destroy_num_microbatches_calculator()
    Utils.destroy_model_parallel()


def _init_one_microbatch():
    destroy_num_microbatches_calculator()
    init_num_microbatches_calculator(
        rank=Utils.rank,
        rampup_batch_size=None,
        global_batch_size=Utils.world_size,
        micro_batch_size=1,
        data_parallel_size=Utils.world_size,
    )


def _build(deferred, clip_grad=1.0, bucket_size=2000, overlap_param_gather=False, **ddp_kwargs):
    torch.manual_seed(1234)
    model = _Net().bfloat16().cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=bucket_size is not None,
        overlap_param_gather=overlap_param_gather,
        **ddp_kwargs,
    )
    # As megatron.training does for full-iteration CUDA graphs: DDP's retained AccumulateGrad
    # nodes must belong to the capture stream.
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
        clip_grad=clip_grad,
        use_flat_bucket_adam=True,
        flat_adam_deferred_in_graph=deferred,
    )
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    return model, optimizer


class _Loop:
    """Megatron-Bridge's train_step order around FullCudaGraphWrapper.

    zero_in_graph: zero the grad buffers inside forward_backward (captured after the deferred
    update) instead of before it, for DDP without skip_grad_zero_single_microbatch.
    """

    def __init__(self, model, optimizer, zero_in_graph, cuda_graph_warmup_steps=2):
        self.model = model
        self.optimizer = optimizer
        self.zero_in_graph = zero_in_graph
        self.wrapper = FullCudaGraphWrapper(
            self._forward_backward, cuda_graph_warmup_steps=cuda_graph_warmup_steps
        )

    def _forward_backward(
        self, forward_step_func, data_iterator, model, num_microbatches, seq_length, forward_only
    ):
        batch = next(data_iterator[0])
        if self.zero_in_graph and not forward_only:
            model.zero_grad_buffer()
        loss = model(batch['x']).float().pow(2).mean() * LOSS_SCALE
        if not forward_only:
            loss.backward()
            model.finish_grad_sync()
        return [loss.detach()]

    def _call(self, step, forward_only=False):
        generator = torch.Generator(device='cuda').manual_seed(100 * step + Utils.rank)
        x = self.model.module.make_input(generator)
        result = self.wrapper(
            forward_step_func=None,
            data_iterator=iter([{'x': x}]),
            model=self.model,
            num_microbatches=1,
            seq_length=0,
            forward_only=forward_only,
        )
        return result[0].clone()

    def forward_backward(self, step):
        if not self.zero_in_graph:
            self.model.zero_grad_buffer()
        self.optimizer.zero_grad()
        return self._call(step)

    def step(self):
        update_successful, grad_norm, _ = self.optimizer.step()
        assert update_successful
        if not isinstance(grad_norm, torch.Tensor):
            grad_norm = torch.tensor([grad_norm], dtype=torch.float32, device='cuda')
        return grad_norm.detach().clone().reshape(-1)[:1]

    def iteration(self, step):
        loss = self.forward_backward(step)
        return loss, self.step()


def _flat_state(optimizer):
    """Copies of every flat buffer the update writes (main params, moments, param shard)."""
    out = []
    for opt in _dist_optimizers(optimizer):
        for b in opt._flat_adam_buckets:
            out += [b.main_param.clone(), b.exp_avg.clone(), b.exp_avg_sq.clone(), b.param.clone()]
    return out


def _run(deferred, zero_in_graph, steps, flush_after, **build_kwargs):
    """Train; flush (as evaluation does) after step `flush_after`; then train on and flush.

    Returns per-step losses and norms, and the params / optimizer state after `flush_after`.
    """
    model, optimizer = _build(deferred, **build_kwargs)
    loop = _Loop(model, optimizer, zero_in_graph)
    losses, norms = [], []
    mid = None
    for step in range(steps):
        if deferred and step == flush_after + 1:
            # After the flush, this replay's prologue must change nothing.
            before = _flat_state(optimizer)
            loss = loop.forward_backward(step)
            torch.cuda.synchronize()
            for a, b in zip(before, _flat_state(optimizer)):
                assert torch.equal(_bits(a), _bits(b))
            norm = loop.step()
        else:
            loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
        if step == flush_after:
            # Megatron-Bridge's evaluation / checkpoint entry point.
            optimizer.prepare_model_params_for_param_sync()
            if deferred:
                assert not optimizer._deferred_step_pending
            mid = _snapshot(model, optimizer)
    optimizer.flush_deferred_step()
    torch.cuda.synchronize()
    stats = dict(deferred_step.stats)
    return model, optimizer, losses, norms, mid, stats


def _snapshot(model, optimizer):
    params = [p.detach().clone() for p in model.parameters()]
    state = []
    for opt in _dist_optimizers(optimizer):
        for group in opt.optimizer.param_groups:
            for main in group['params']:
                s = opt.optimizer.state[main]
                state += [main.detach().clone(), s['exp_avg'].clone(), s['exp_avg_sq'].clone()]
    return params, state


def _assert_snapshots_equal(a, b):
    for x, y in zip(a[0] + a[1], b[0] + b[1]):
        assert torch.equal(_bits(x), _bits(y))


def _compare(ref, run):
    ref_model, ref_optimizer, ref_losses, ref_norms, ref_mid, _ = ref
    model, optimizer, losses, norms, mid, stats = run
    for step, (ref_loss, loss) in enumerate(zip(ref_losses, losses)):
        assert torch.equal(_bits(ref_loss), _bits(loss)), f"loss of step {step}"
    # step() returns the norm of the most recently applied update: the previous step's.
    for step in range(1, len(norms)):
        assert torch.equal(_bits(ref_norms[step - 1]), _bits(norms[step])), f"norm {step}"
    _assert_snapshots_equal(ref_mid, mid)
    _assert_bitwise_equal(ref_model, ref_optimizer, model, optimizer)
    return stats


STEPS = 7
FLUSH_AFTER = 3


@pytest.mark.parametrize("clip_grad", [1.0, 0.0])
@pytest.mark.parametrize("bucket_size", [None, 2000])
@pytest.mark.parametrize("overlap_param_gather", [False, True])
def test_deferred_matches_eager_flat_adam(
    model_parallel, clip_grad, bucket_size, overlap_param_gather
):
    kwargs = dict(clip_grad=clip_grad, bucket_size=bucket_size)
    kwargs['overlap_param_gather'] = overlap_param_gather
    ref = _run(False, True, STEPS, FLUSH_AFTER, **kwargs)
    _reset_graph_state()
    run = _run(True, True, STEPS, FLUSH_AFTER, **kwargs)
    stats = _compare(ref, run)
    # Warm-up iterations 0 and 1 run eagerly; iteration 2 captures the prologue; the replays
    # apply the pending update in the graph, except the one after the evaluation flush.
    num_replays = STEPS - 2
    assert stats['captured'] == 1
    assert stats['eager_prologue'] == 1
    assert stats['in_graph'] == num_replays - 1
    assert stats['flushed'] == 2  # evaluation + end of training
    assert stats['deferred'] == STEPS


@pytest.mark.skipif(not HAVE_SKIP_GRAD_ZERO, reason="needs skip_grad_zero_single_microbatch")
def test_deferred_matches_eager_without_zero_fill(model_parallel):
    """Megatron-Bridge's order: zero_grad_buffer() before forward_backward, which with
    skip_grad_zero_single_microbatch keeps the grads the deferred update reads."""
    _init_one_microbatch()
    kwargs = dict(skip_grad_zero_single_microbatch=True)
    ref = _run(False, False, STEPS, FLUSH_AFTER, **kwargs)
    _reset_graph_state()
    run = _run(True, False, STEPS, FLUSH_AFTER, **kwargs)
    stats = _compare(ref, run)
    assert stats['captured'] == 1 and stats['in_graph'] == STEPS - 2 - 1


def test_zero_fill_before_captured_update_is_refused(model_parallel):
    """A grad buffer zero fill before forward_backward is flushed around while the update runs
    eagerly, and refused once the update is captured (it would read zeros)."""
    ref = _run(False, False, 2, 0)
    _reset_graph_state()
    model, optimizer = _build(True)
    loop = _Loop(model, optimizer, zero_in_graph=False)
    loop.iteration(0)
    loop.iteration(1)  # eager: the zero fill flushes the pending update first
    optimizer.flush_deferred_step()
    _assert_bitwise_equal(ref[0], ref[1], model, optimizer)
    loop.iteration(2)  # captures the prologue (its update was flushed by the zero fill)
    with pytest.raises(RuntimeError, match="zero-filled"):
        loop.iteration(3)


def test_state_dict_and_evaluation_flush(model_parallel):
    model, optimizer = _build(True)
    loop = _Loop(model, optimizer, zero_in_graph=True)
    for step in range(4):
        loop.iteration(step)
    assert optimizer._deferred_step_pending
    optimizer.state_dict()
    assert not optimizer._deferred_step_pending
    loop.iteration(4)
    assert optimizer._deferred_step_pending
    # A forward-only (evaluation) call through the wrapper applies the update first.
    loop._call(100, forward_only=True)
    assert not optimizer._deferred_step_pending


def test_gradient_accumulation_is_refused(model_parallel, monkeypatch):
    import megatron.core.num_microbatches_calculator as calculator

    model, optimizer = _build(True)
    loop = _Loop(model, optimizer, zero_in_graph=True)
    loop.forward_backward(0)
    monkeypatch.setattr(calculator, 'get_num_microbatches', lambda: 2)
    with pytest.raises(NotImplementedError, match="one micro-batch"):
        optimizer.step()


@pytest.mark.parametrize(
    "config_kwargs",
    [
        dict(use_flat_bucket_adam=False),
        dict(grad_norm_skip_threshold=10.0),
        dict(embedding_min_norm=0.5),
        dict(overlap_param_gather_with_optimizer_step=True),
    ],
)
def test_unsupported_config_is_refused(config_kwargs):
    kwargs = dict(
        optimizer='adam',
        bf16=True,
        use_distributed_optimizer=True,
        use_flat_bucket_adam=True,
        flat_adam_deferred_in_graph=True,
    )
    kwargs.update(config_kwargs)
    with pytest.raises(ValueError, match="flat_adam_deferred_in_graph"):
        OptimizerConfig(**kwargs).validate()
