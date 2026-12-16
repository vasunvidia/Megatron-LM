# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""OptimizerConfig.flat_adam_in_graph_first_needed_order: the deferred flat Adam update runs
bucket group by bucket group in forward (first-needed) order and dispatches each group's param
all-gather right after its Adam, as the prologue of the training forward_backward.

Covers the order (DDP bucket_groups_in_forward_order = the order the forward pre-hooks need the
groups), the per-group dispatch / wait protocol (each all-gather is enqueued after its own Adam
and before the next group's, every pre-hook only waits, nothing is dispatched twice), bitwise
equality with flat_adam_deferred_in_graph alone and with the eager flat Adam step through the
warm-up, the graph capture, the replays and the flushes, and the capture itself.
"""

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.full_cuda_graph import get_shared_capture_stream
from megatron.core.optimizer import OptimizerConfig, deferred_step
from megatron.core.optimizer import distrib_optimizer as distrib_optimizer_module
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.optimizer.test_flat_adam_deferred_in_graph import (  # noqa: F401  (fixture)
    FLUSH_AFTER,
    HAVE_CAPTURABLE_FLAT_ADAM,
    STEPS,
    _assert_bitwise_equal,
    _assert_snapshots_equal,
    _bits,
    _compare,
    _dist_optimizers,
    _flat_state,
    _Loop,
    _reset_graph_state,
    _snapshot,
    model_parallel,
)
from tests.unit_tests.optimizer.test_flat_bucket_adam import _Net

pytestmark = pytest.mark.skipif(
    not HAVE_CAPTURABLE_FLAT_ADAM,
    reason="Transformer Engine multi_tensor_adam_flat_capturable is required",
)


def _build(mode, clip_grad=1.0, bucket_size=2000, overlap_param_gather=True):
    """mode: 'eager' (flat Adam after the replay), 'deferred' (flat_adam_deferred_in_graph) or
    'first_needed' (+ flat_adam_in_graph_first_needed_order)."""
    torch.manual_seed(1234)
    model = _Net().bfloat16().cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=bucket_size is not None,
        overlap_param_gather=overlap_param_gather,
    )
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
        flat_adam_deferred_in_graph=mode != 'eager',
        flat_adam_in_graph_first_needed_order=mode == 'first_needed',
    )
    optimizer_config.validate()
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    return model, optimizer


def _run(mode, steps=STEPS, flush_after=FLUSH_AFTER, **build_kwargs):
    """As test_flat_adam_deferred_in_graph._run: train (2 eager warm-up iterations, capture,
    replays), flush as evaluation does after `flush_after`, train on, flush at the end."""
    model, optimizer = _build(mode, **build_kwargs)
    loop = _Loop(model, optimizer, zero_in_graph=True)
    losses, norms, mid = [], [], None
    for step in range(steps):
        if mode != 'eager' and step == flush_after + 1:
            # After the flush, this replay's prologue (Adam + all-gathers) must change nothing.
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
            optimizer.prepare_model_params_for_param_sync()
            mid = _snapshot(model, optimizer)
    optimizer.flush_deferred_step()
    torch.cuda.synchronize()
    return model, optimizer, losses, norms, mid, dict(deferred_step.stats)


def _label(model, bucket_group):
    buffers = model.buffers + model.expert_parallel_buffers
    for buffer_index, buffer in enumerate(buffers):
        for bucket in buffer.buckets:
            if bucket is bucket_group.buckets[0]:
                return (buffer_index, bucket.bucket_id)
    raise AssertionError("bucket group not in the model's buffers")


class _Recorder:
    """Records flat Adam launches and param all-gather dispatches / waits, in host order."""

    def __init__(self, monkeypatch, model, optimizer):
        self.events = []
        bucket_of = {}
        for opt in _dist_optimizers(optimizer):
            for flat_bucket in opt._flat_adam_buckets:
                bucket_of[flat_bucket.param.data_ptr()] = flat_bucket.bucket
        kernel = distrib_optimizer_module.multi_tensor_adam_flat_capturable
        start, finish = pgb._ParamAndGradBucketGroup.start_param_sync, (
            pgb._ParamAndGradBucketGroup.finish_param_sync
        )
        recorder = self

        def adam(grad, param, *args, **kwargs):
            bucket = bucket_of[param.data_ptr()]
            group = model.param_to_bucket_group[bucket.params_list[0]]
            recorder.events.append(('adam', _label(model, group)))
            return kernel(grad, param, *args, **kwargs)

        def start_param_sync(self, force_sync=False):
            recorder.events.append(
                ('dispatch', _label(model, self), torch.cuda.is_current_stream_capturing())
            )
            return start(self, force_sync=force_sync)

        def finish_param_sync(self, skip_next_bucket_dispatch=False):
            recorder.events.append(
                (
                    'wait',
                    _label(model, self),
                    self.param_gather_dispatched_ahead,
                    self.param_gather_handle is not None,
                )
            )
            return finish(self, skip_next_bucket_dispatch=skip_next_bucket_dispatch)

        monkeypatch.setattr(distrib_optimizer_module, 'multi_tensor_adam_flat_capturable', adam)
        monkeypatch.setattr(pgb._ParamAndGradBucketGroup, 'start_param_sync', start_param_sync)
        monkeypatch.setattr(pgb._ParamAndGradBucketGroup, 'finish_param_sync', finish_param_sync)


def _first_waits(events):
    """The first pre-hook wait on each bucket group (a group is reached once per param)."""
    out, seen = [], set()
    for event in events:
        if event[0] == 'wait' and event[1] not in seen:
            seen.add(event[1])
            out.append(event)
    return out


def _forward_need_order(model):
    """The order in which the forward pre-hooks first reach each bucket group (eager forward)."""
    order = []
    original = model._finish_param_sync_for_bucket_group

    def record(bucket_group):
        if all(g is not bucket_group for g in order):
            order.append(bucket_group)
        return original(bucket_group)

    model._finish_param_sync_for_bucket_group = record
    try:
        x = model.module.make_input(torch.Generator(device='cuda').manual_seed(7))
        with torch.no_grad():
            model(x)
    finally:
        del model._finish_param_sync_for_bucket_group
    return order


@pytest.mark.parametrize("bucket_size", [2000, 600])
def test_order_is_forward_order(model_parallel, bucket_size):
    model, optimizer = _build('first_needed', bucket_size=bucket_size)
    order = model.bucket_groups_in_forward_order()
    assert len(order) == len(model.bucket_groups) > 1
    # One buffer: the reverse of the bucket order (the all-gather chain's order).
    assert [id(g) for g in order] == [id(g) for g in reversed(model.bucket_groups)]
    # The forward pre-hooks need the groups in exactly this order.
    model.start_param_sync(force_sync=True)
    model.reset_param_sync_dispatch_state()
    assert [id(g) for g in _forward_need_order(model)] == [id(g) for g in order]
    # The optimizer's schedule: every group in that order, every shard exactly once.
    (opt,) = _dist_optimizers(optimizer)
    schedule = opt._first_needed_schedule()
    assert [id(g) for g, _ in schedule] == [id(g) for g in order]
    shards = [id(b) for _, bs in schedule for b in bs]
    assert sorted(shards) == sorted(id(b) for b in opt._flat_adam_buckets)
    for group, flat_buckets in schedule:
        for flat_bucket in flat_buckets:
            assert any(flat_bucket.bucket is bucket for bucket in group.buckets)


def test_per_bucket_dispatch_and_wait(model_parallel, monkeypatch):
    """Eager prologue: Adam of group k, then the all-gather of group k, then Adam of group k+1;
    the forward pre-hooks wait on each in-flight all-gather and dispatch nothing."""
    model, optimizer = _build('first_needed')
    loop = _Loop(model, optimizer, zero_in_graph=True, cuda_graph_warmup_steps=100)
    loop.iteration(0)  # no pending update yet
    recorder = _Recorder(monkeypatch, model, optimizer)
    loop.iteration(1)  # eager prologue applies step 0's update
    torch.cuda.synchronize()
    order = [_label(model, g) for g in model.bucket_groups_in_forward_order()]
    events = recorder.events
    first_wait = next(i for i, e in enumerate(events) if e[0] == 'wait')
    prologue, forward = events[:first_wait], events[first_wait:]
    # Prologue: per group in first-needed order, its Adam launches then its dispatch.
    expected, dispatched = [], []
    (opt,) = _dist_optimizers(optimizer)
    for group, flat_buckets in opt._first_needed_schedule():
        label = _label(model, group)
        expected += [('adam', label)] * len(flat_buckets)
        expected += [('dispatch', label, False)]
        dispatched.append(label)
    assert prologue == expected
    assert dispatched == order
    # Forward: every group is waited on once, dispatched ahead with a handle in flight, and the
    # pre-hooks dispatch nothing (no 'dispatch' event after the first wait).
    waits = _first_waits(forward)
    assert [e[1] for e in waits] == order
    assert all(e[2] and e[3] for e in waits)
    assert not any(e[0] == 'dispatch' for e in forward)
    for group in model.bucket_groups:
        assert group.param_gather_handle is None
    # The backward's finish_grad_sync re-arms the next iteration.
    assert not any(g.param_gather_dispatched_ahead for g in model.bucket_groups)
    # The forward of iteration 1 recorded the need order for the logged check.
    (chunk,) = opt.model_chunks
    assert [_label(model, g) for g in chunk.param_gather_need_order] == order


def test_flush_does_not_dispatch(model_parallel, monkeypatch):
    """A flush (evaluation / checkpoint) runs the update in the same order but leaves the
    all-gathers to whoever reads the params next."""
    model, optimizer = _build('first_needed')
    loop = _Loop(model, optimizer, zero_in_graph=True, cuda_graph_warmup_steps=100)
    loop.iteration(0)
    recorder = _Recorder(monkeypatch, model, optimizer)
    optimizer.flush_deferred_step()
    assert recorder.events and all(e[0] == 'adam' for e in recorder.events)
    assert not any(g.param_gather_dispatched for g in model.bucket_groups)


@pytest.mark.parametrize("clip_grad", [1.0, 0.0])
@pytest.mark.parametrize("bucket_size", [None, 2000, 600])
def test_bitwise_equal_to_deferred_and_eager(model_parallel, clip_grad, bucket_size):
    """Graph capture + replays: losses, norms, params, main params, moments and step counters
    bitwise equal to flat_adam_deferred_in_graph alone and to the eager flat Adam step."""
    kwargs = dict(clip_grad=clip_grad, bucket_size=bucket_size)
    eager = _run('eager', **kwargs)
    _reset_graph_state()
    deferred = _run('deferred', **kwargs)
    _reset_graph_state()
    first_needed = _run('first_needed', **kwargs)
    stats = _compare(eager, first_needed)
    _assert_snapshots_equal(deferred[4], first_needed[4])
    for ref_loss, loss in zip(deferred[2], first_needed[2]):
        assert torch.equal(_bits(ref_loss), _bits(loss))
    for ref_norm, norm in zip(deferred[3], first_needed[3]):
        assert torch.equal(_bits(ref_norm), _bits(norm))
    _assert_bitwise_equal(deferred[0], deferred[1], first_needed[0], first_needed[1])
    assert stats['captured'] == 1
    assert stats['eager_prologue'] == 1
    assert stats['in_graph'] == STEPS - 2 - 1
    assert stats['flushed'] == 2


def test_capture_dispatches_in_graph(model_parallel, monkeypatch):
    """The captured prologue holds the per-group Adam + all-gather sequence: the dispatches
    happen inside the capture, the captured forward waits on them, and the replays apply the
    update bitwise as the eager reference does."""
    ref = _run('eager', steps=5, flush_after=100)
    _reset_graph_state()
    model, optimizer = _build('first_needed')
    loop = _Loop(model, optimizer, zero_in_graph=True)
    loop.iteration(0)
    loop.iteration(1)
    recorder = _Recorder(monkeypatch, model, optimizer)
    loop.iteration(2)  # capture
    order = [_label(model, g) for g in model.bucket_groups_in_forward_order()]
    dispatches = [e for e in recorder.events if e[0] == 'dispatch']
    assert [e[1] for e in dispatches] == order
    assert all(e[2] for e in dispatches)  # inside the capture
    waits = _first_waits(recorder.events)
    assert [e[1] for e in waits] == order and all(e[2] and e[3] for e in waits)
    monkeypatch.undo()
    for step in (3, 4):
        loop.iteration(step)  # replays
    optimizer.flush_deferred_step()
    torch.cuda.synchronize()
    _assert_bitwise_equal(ref[0], ref[1], model, optimizer)
    # The capture call replays the graph too: iterations 2, 3 and 4 apply in the graph.
    assert deferred_step.stats['captured'] == 1 and deferred_step.stats['in_graph'] == 3


def test_requires_deferred_step():
    with pytest.raises(ValueError, match="requires flat_adam_deferred_in_graph"):
        OptimizerConfig(
            optimizer='adam',
            bf16=True,
            use_distributed_optimizer=True,
            use_flat_bucket_adam=True,
            flat_adam_in_graph_first_needed_order=True,
        ).validate()


def test_requires_overlap_param_gather(model_parallel):
    with pytest.raises(NotImplementedError, match="overlap_param_gather"):
        _build('first_needed', overlap_param_gather=False)
