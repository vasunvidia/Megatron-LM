# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DistributedDataParallelConfig.max_in_flight_grad_reduces (pacing of the overlapped grad
reduce-scatter chain, MR !8606).

With max_in_flight_grad_reduces=N, bucket group i of a chain (the dense bucket groups, and
separately the expert-parallel ones) is linked to bucket group i-N, and its start_grad_sync drains
that group's collective (a compute-stream wait) before dispatching its own, so at most N
collectives of a chain are in flight. Scheduling only: every reduced gradient, loss, grad norm,
param and optimizer state must be bitwise equal with the option on and off.

Covered here:
  * config validation and the linkage of dense and expert-parallel bucket groups;
  * the in-flight bound on both chains, eagerly and inside a full-iteration CUDA graph capture,
    with bitwise equal reduced grads (on vs off) over eager steps, the capture and the replays;
  * the early drain does not reset the param all-gather state of the drained group mid-iteration
    (the end-of-step finalize loop does);
  * stack i: flat Adam deferred into the training graph (+ first-needed param all-gather order),
    owner_mxfp8_param_gather, bucket_grad_norm partials (taken at the early drain), with the grad
    zero fill in the graph or skip_grad_zero_single_microbatch: bitwise equal on vs off, with
    rank-scaled sleep kernels before every grad reduce dispatch so that a partial or an Adam read
    that did not wait for its reduce-scatter would see unreduced gradients.
"""

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.full_cuda_graph import FullCudaGraphWrapper, get_shared_capture_stream
from megatron.core.optimizer import OptimizerConfig, deferred_step, get_megatron_optimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.optimizer.test_flat_adam_deferred_in_graph import (  # noqa: F401  (fixture)
    HAVE_CAPTURABLE_FLAT_ADAM,
    HAVE_SKIP_GRAD_ZERO,
    _init_one_microbatch,
    _Loop,
    _reset_graph_state,
    model_parallel,
)
from tests.unit_tests.test_utilities import Utils

HAVE_FIELD = hasattr(DistributedDataParallelConfig(), "max_in_flight_grad_reduces")

pytestmark = pytest.mark.skipif(not HAVE_FIELD, reason="needs max_in_flight_grad_reduces")

WIDTH = 256
LAYERS = 6  # per chain
# About 2 ms per rank index on current GPUs: long against one layer's backward.
_DISPATCH_DELAY_CYCLES = 4_000_000


def _bits(tensor):
    return tensor.detach().view(
        {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}[tensor.element_size()]
    )


# ------------------------------------------------------------------------------------------------
# Config validation (no process group needed)
# ------------------------------------------------------------------------------------------------


def test_default_is_off():
    assert DistributedDataParallelConfig().max_in_flight_grad_reduces is None


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(max_in_flight_grad_reduces=0, overlap_grad_reduce=True), ">= 1"),
        (dict(max_in_flight_grad_reduces=1, overlap_grad_reduce=False), "overlap_grad_reduce"),
        (
            dict(
                max_in_flight_grad_reduces=1,
                overlap_grad_reduce=True,
                use_distributed_optimizer=True,
                num_distributed_optimizer_instances=2,
            ),
            "num_distributed_optimizer_instances",
        ),
        (
            dict(max_in_flight_grad_reduces=1, overlap_grad_reduce=True, use_megatron_fsdp=True),
            "DistributedDataParallel bucket groups",
        ),
    ],
)
def test_invalid_config_is_refused(kwargs, match):
    with pytest.raises(AssertionError, match=match):
        DistributedDataParallelConfig(**kwargs)


@pytest.mark.parametrize("n", [1, 3])
def test_valid_config(n):
    config = DistributedDataParallelConfig(
        max_in_flight_grad_reduces=n, overlap_grad_reduce=True, use_distributed_optimizer=True
    )
    assert config.max_in_flight_grad_reduces == n


# ------------------------------------------------------------------------------------------------
# DDP level: dense + expert-parallel chains
# ------------------------------------------------------------------------------------------------


class _DenseExpertNet(torch.nn.Module):
    """Alternating dense and expert-parallel (allreduce=False) Linear layers: the backward
    alternates between the two chains, each Linear is its own bucket (bucket_size below)."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(WIDTH, WIDTH, dtype=torch.bfloat16) for _ in range(2 * LAYERS)
        )
        for i, layer in enumerate(self.layers):
            if i % 2:
                for param in layer.parameters():
                    param.allreduce = False

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x

    @staticmethod
    def make_input(generator):
        return torch.randn(64, WIDTH, device="cuda", generator=generator).bfloat16()


def _build_ddp(n, overlap_param_gather=False):
    torch.manual_seed(1234)
    net = _DenseExpertNet().cuda()
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        overlap_param_gather=overlap_param_gather,
        bucket_size=WIDTH * WIDTH // 2,
        max_in_flight_grad_reduces=n,
    )
    stream = get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, net
        )
    torch.cuda.current_stream().wait_stream(stream)
    return model


def _chains(model):
    return {"dense": model.bucket_groups, "expert": model.expert_parallel_bucket_groups}


class _Recorder:
    """Records every overlapped grad reduce dispatch (chain, index, collectives of the chain in
    flight right after it) and every early drain; optionally sleeps (rank-scaled) before each
    dispatch, on the compute stream (captured into a graph when capturing)."""

    def __init__(self, models, monkeypatch, delay_cycles=0):
        self.where = {}
        for model in models:
            for chain, groups in _chains(model).items():
                for i, group in enumerate(groups):
                    self.where[id(group)] = (model, chain, i)
        self.dispatches = []
        self.early_drains = []
        self.depth = 0
        cls = pgb._ParamAndGradBucketGroup
        start, finish = cls.start_grad_sync, cls._finish_overlapped_grad_sync
        rec = self

        def start_grad_sync(group, force_all_reduce=False):
            if delay_cycles and group.grad_reduce_handle is None:
                torch.cuda._sleep(delay_cycles * (1 + Utils.rank))
            rec.depth += 1
            try:
                start(group, force_all_reduce=force_all_reduce)
            finally:
                rec.depth -= 1
            if group.grad_reduce_handle is not None and id(group) in rec.where:
                model, chain, i = rec.where[id(group)]
                in_flight = sum(g.grad_reduce_handle is not None for g in _chains(model)[chain])
                rec.dispatches.append((chain, i, in_flight))

        def finish_overlapped(group, force_all_reduce=False):
            if rec.depth and not group.grad_reduce_finished and id(group) in rec.where:
                rec.early_drains.append(rec.where[id(group)][1:])
            return finish(group, force_all_reduce=force_all_reduce)

        monkeypatch.setattr(cls, "start_grad_sync", start_grad_sync)
        monkeypatch.setattr(cls, "_finish_overlapped_grad_sync", finish_overlapped)

    def take(self):
        out = (self.dispatches, self.early_drains)
        self.dispatches, self.early_drains = [], []
        return out


@pytest.mark.parametrize("n", [None, 1, 2, 3])
def test_linkage_dense_and_expert(model_parallel, n):
    model = _build_ddp(n)
    for chain, groups in _chains(model).items():
        assert len(groups) >= LAYERS, (chain, len(groups))
        for i, group in enumerate(groups):
            expected = groups[i - n] if n is not None and i >= n else None
            assert group.previous_grad_reduce_bucket_group is expected, (chain, i)


def _grad_state(model):
    return [buffer.grad_data.clone() for buffer in model.buffers + model.expert_parallel_buffers]


def _eager_step(model, step, check_flags=False):
    model.zero_grad_buffer()
    generator = torch.Generator(device="cuda").manual_seed(100 * step + Utils.rank)
    loss = model(model.module.make_input(generator)).float().pow(2).mean() * 1000.0
    loss.backward()
    if check_flags:
        # The forward dispatched (and waited on) every group's param all-gather; an early drain
        # during the backward must not have reset that state ...
        for groups in _chains(model).values():
            assert all(g.param_gather_dispatched for g in groups)
    model.finish_grad_sync()
    if check_flags:
        # ... the end-of-step finalize does.
        for groups in _chains(model).values():
            assert not any(g.param_gather_dispatched for g in groups)
    torch.cuda.synchronize()
    return loss.detach().clone(), _grad_state(model)


def _assert_same(ref, run):
    assert len(ref) == len(run)
    for step, ((ref_loss, ref_grads), (loss, grads)) in enumerate(zip(ref, run)):
        assert torch.equal(_bits(ref_loss), _bits(loss)), f"loss of step {step}"
        for i, (a, b) in enumerate(zip(ref_grads, grads)):
            assert torch.equal(_bits(a), _bits(b)), f"step {step} buffer {i}"


def _expected_in_flight(order, n):
    """Collectives of a chain in flight right after each dispatch, for dispatches in `order`: the
    dispatch of group i first drains group i-n if that one was dispatched (and not yet drained)."""
    in_flight, out = set(), []
    for i in order:
        if n is not None:
            in_flight.discard(i - n)
        in_flight.add(i)
        out.append(len(in_flight))
    return out


def _check_bound(dispatches, n, model, in_order=True):
    """Every group of each chain is dispatched once; the in-flight counts are those of the linkage
    for the observed order. in_order: the order must be the chain order, so the bound is n."""
    assert dispatches, "no overlapped grad reduce was dispatched"
    for chain, groups in _chains(model).items():
        mine = [(i, f) for c, i, f in dispatches if c == chain]
        order = [i for i, _ in mine]
        assert sorted(order) == list(range(len(groups))), (chain, mine)
        assert [f for _, f in mine] == _expected_in_flight(order, n), (chain, mine)
        if in_order:
            assert order == list(range(len(groups))), (chain, mine)
            bound = len(groups) if n is None else min(n, len(groups))
            assert max(f for _, f in mine) == bound, (chain, mine)


@pytest.mark.parametrize("overlap_param_gather", [False, True])
@pytest.mark.parametrize("n", [1, 2])
def test_bound_eager_bitwise(model_parallel, monkeypatch, n, overlap_param_gather):
    ref_model = _build_ddp(None, overlap_param_gather)
    ref = [_eager_step(ref_model, step) for step in range(3)]
    model = _build_ddp(n, overlap_param_gather)
    rec = _Recorder([model], monkeypatch, delay_cycles=_DISPATCH_DELAY_CYCLES)
    run = []
    for step in range(3):
        run.append(_eager_step(model, step, check_flags=overlap_param_gather))
        dispatches, drains = rec.take()
        if step == 0:
            # First batch: the finalize loop dispatches and waits on each collective in turn.
            assert not drains and dispatches and all(f == 1 for _, _, f in dispatches)
        else:
            _check_bound(dispatches, n, model)
            for chain, groups in _chains(model).items():
                drained = sorted(i for c, i in drains if c == chain)
                assert drained == list(range(len(groups) - n)), (chain, drained)
    _assert_same(ref, run)


def _graph_steps(model, steps, rec=None, n=None):
    """Full-iteration CUDA graph: eager warm-up 0 (first batch) and 1, capture at 2, replays."""

    def forward_backward(
        forward_step_func, data_iterator, model, num_microbatches, seq_length, forward_only
    ):
        x = next(data_iterator[0])["x"]
        loss = model(x).float().pow(2).mean() * 1000.0
        loss.backward()
        model.finish_grad_sync()
        return [loss.detach()]

    wrapper = FullCudaGraphWrapper(forward_backward, cuda_graph_warmup_steps=2)
    out = []
    for step in range(steps):
        model.zero_grad_buffer()
        generator = torch.Generator(device="cuda").manual_seed(100 * step + Utils.rank)
        result = wrapper(
            forward_step_func=None,
            data_iterator=iter([{"x": model.module.make_input(generator)}]),
            model=model,
            num_microbatches=1,
            seq_length=0,
            forward_only=False,
        )
        torch.cuda.synchronize()
        out.append((result[0].clone(), _grad_state(model)))
        if rec is not None:
            dispatches, drains = rec.take()
            if step in (1, 2):  # eager overlapped step, capture
                _check_bound(dispatches, n, model)
                assert len(drains) == sum(max(0, len(g) - n) for g in _chains(model).values())
            elif step > 2:  # replays: no host work
                assert not dispatches and not drains
    return out


@pytest.mark.parametrize("n", [1, 2])
def test_bound_graph_capture_replay_bitwise(model_parallel, monkeypatch, n):
    steps = 6
    ref = _graph_steps(_build_ddp(None), steps)
    _reset_graph_state()
    model = _build_ddp(n)
    rec = _Recorder([model], monkeypatch, delay_cycles=_DISPATCH_DELAY_CYCLES)
    run = _graph_steps(model, steps, rec, n)
    assert FullCudaGraphWrapper.cuda_graph["training"] is not None
    _assert_same(ref, run)


# ------------------------------------------------------------------------------------------------
# Stack i: deferred in-graph flat Adam (+ first-needed), owner_mx, bucket_grad_norm, grad_zero
# ------------------------------------------------------------------------------------------------

try:
    from tests.unit_tests.optimizer import test_flat_adam_in_graph_owner_mxfp8 as owner_test

    HAVE_OWNER_TEST = owner_test.HAVE_TE and HAVE_CAPTURABLE_FLAT_ADAM
except ImportError:
    HAVE_OWNER_TEST = False


def _build_stack(mode, n, skip_grad_zero):
    torch.manual_seed(1234)
    net = owner_test._Net().cuda()
    with torch.no_grad():
        generator = torch.Generator(device="cuda").manual_seed(77)
        net.big.copy_(torch.randn(net.big.shape, generator=generator, device="cuda") * 0.1)
    ddp_kwargs = dict(skip_grad_zero_single_microbatch=True) if skip_grad_zero else {}
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=300000,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        owner_mxfp8_param_gather=True,
        owner_mxfp8_param_name_patterns=owner_test.CONVERTED,
        max_in_flight_grad_reduces=n,
        **ddp_kwargs,
    )
    stream = get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, net
        )
    torch.cuda.current_stream().wait_stream(stream)
    optimizer_config = OptimizerConfig(
        optimizer="adam",
        lr=1e-2,
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_eps=1e-5,
        bf16=True,
        use_distributed_optimizer=True,
        overlap_param_gather=True,
        clip_grad=1.0,
        use_flat_bucket_adam=True,
        flat_adam_deferred_in_graph=True,
        flat_adam_in_graph_first_needed_order=mode == "first_needed",
        use_single_launch_grad_norm=True,
        bucket_grad_norm=True,
    )
    optimizer_config.validate()
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    return model, optimizer


def _run_stack(mode, n, skip_grad_zero, monkeypatch=None, steps=7, flush_after=3):
    model, optimizer = _build_stack(mode, n, skip_grad_zero)
    rec = None
    if monkeypatch is not None:
        owner_test._delay(monkeypatch)
        rec = _Recorder([model], monkeypatch, delay_cycles=_DISPATCH_DELAY_CYCLES)
    loop = _Loop(model, optimizer, zero_in_graph=not skip_grad_zero)
    losses, norms, mid, records = [], [], None, []
    for step in range(steps):
        loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
        if rec is not None:
            records.append(rec.take())
        if step == flush_after:
            optimizer.prepare_model_params_for_param_sync()
            mid = owner_test._snapshot(model, optimizer)
    optimizer.flush_deferred_step()
    model.disable_forward_pre_hook(param_sync=True)
    torch.cuda.synchronize()
    return model, optimizer, losses, norms, mid, records, dict(deferred_step.stats)


@pytest.mark.skipif(not HAVE_OWNER_TEST, reason="needs TE MXFP8 and the owner_mx test module")
@pytest.mark.parametrize("skip_grad_zero", [False, True])
@pytest.mark.parametrize("mode", ["deferred", "first_needed"])
def test_stack_i_bitwise_on_off(model_parallel, monkeypatch, mode, skip_grad_zero):
    if skip_grad_zero:
        if not HAVE_SKIP_GRAD_ZERO:
            pytest.skip("needs skip_grad_zero_single_microbatch")
        _init_one_microbatch()
    ref = _run_stack(mode, None, skip_grad_zero)
    _reset_graph_state()
    run = _run_stack(mode, 1, skip_grad_zero, monkeypatch)
    ref_model, ref_optimizer, ref_losses, ref_norms, ref_mid, _, _ = ref
    model, optimizer, losses, norms, mid, records, stats = run

    groups = model.bucket_groups
    assert len(groups) >= 3 and not model.expert_parallel_bucket_groups
    assert all(groups[i].previous_grad_reduce_bucket_group is groups[i - 1] for i in range(1, 3))
    # Steps 1 (eager, overlapped) and 2 (capture) paced the chain; the replays do no host work.
    for step in (1, 2):
        dispatches, drains = records[step]
        # The test net's backward reaches its bucket groups out of chain order (as the MCore
        # comment allows): the counts must still follow the linkage for the observed order.
        _check_bound(dispatches, 1, model, in_order=False)
        order = [i for _, i, _ in dispatches]
        expected_drains = sorted(
            i - 1 for k, i in enumerate(order) if i >= 1 and i - 1 in order[:k]
        )
        assert sorted(i for _, i in drains) == expected_drains, (order, drains)
        assert drains  # at least one early drain (partials taken mid-backward)
    assert all(not d and not e for d, e in records[3:])
    assert stats["captured"] == 1 and stats["in_graph"] == 7 - 2 - 1

    # The grad norm came from the per-bucket partials (taken at the early drains) on the paced
    # run, from the first norm on.
    (opt,) = owner_test._dist_optimizers(optimizer)
    helper = getattr(opt, "_bucket_grad_norm", None)
    assert helper is not None and helper.stats["norms"] >= 1 and helper.stats["partials"] > 0

    assert min(float(x) for x in ref_norms[1:4]) > 1.0  # clipping is active
    for step, (a, b) in enumerate(zip(ref_losses, losses)):
        assert torch.equal(_bits(a), _bits(b)), f"loss of step {step}"
    for step, (a, b) in enumerate(zip(ref_norms, norms)):
        assert torch.equal(_bits(a), _bits(b)), f"norm of step {step}"
    owner_test._assert_snapshots_equal(ref_mid, mid)
    owner_test._assert_snapshots_equal(
        owner_test._snapshot(ref_model, ref_optimizer), owner_test._snapshot(model, optimizer)
    )
