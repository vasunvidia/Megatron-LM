# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""OptimizerConfig.flat_adam_deferred_in_graph (+ flat_adam_in_graph_first_needed_order) together
with DistributedDataParallelConfig.owner_mxfp8_param_gather.

The deferred flat Adam update runs as the prologue of the training forward_backward (captured in
the full-iteration CUDA graph). With owner MXFP8 params the owner-side quantize of a bucket
group's updated BF16 shard has to run inside that prologue, after the group's update and before
its param all-gather (first-needed order: dispatched right after the group). The band exchange of
the quantize needs every rank's updated elements of the straddling 32-row bands, so these are
updated first and exchanged once per step (one all_reduce per buffer on the buffer's
data-parallel group, i.e. the group of its param all-gathers), before the first all-gather.

A training loop shaped like Megatron-Bridge's (2 eager warm-up iterations, capture, replays, an
evaluation flush in the middle, a final flush) must be bitwise equal to the eager flat Adam step +
eager owner quantize (OwnerQuantizeRunner, CUDA-graph replays of its local parts): losses, grad
norms (the deferred step reports the previous step's), BF16 params, MXFP8 data and scales, main
params, Adam moments. The captured prologue is delayed on purpose (sleep kernels before the band
exchange, longer on later ranks, and before every bucket group's quantize), so an all-gather that
did not follow the quantize would send stale MXFP8 bytes and a boundary-tile quantize that did not
wait for the exchange would read a partial exchange buffer.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed import owner_mxfp8_param_gather as owner_mx_module
from megatron.core.distributed import param_and_grad_buffer as pgb
from megatron.core.full_cuda_graph import get_shared_capture_stream
from megatron.core.optimizer import OptimizerConfig, deferred_step
from megatron.core.optimizer import distrib_optimizer as distrib_optimizer_module
from megatron.core.optimizer import get_megatron_optimizer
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

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

pytestmark = pytest.mark.skipif(
    not (HAVE_TE and HAVE_CAPTURABLE_FLAT_ADAM),
    reason="Transformer Engine with multi_tensor_adam_flat_capturable is required",
)

STEPS = 7
FLUSH_AFTER = 3
# About 10 ms / 2 ms on current GPUs: long against the forward pass of the test model.
_EXCHANGE_DELAY_CYCLES = 20_000_000
_GROUP_DELAY_CYCLES = 4_000_000

COLS = 320
HIDDEN = 1152
OUT = 640
TOKENS = 128
CONVERTED = ("fc1.weight", "fc2.weight", "fc3.weight")


class _Net(torch.nn.Module):
    """MXFP8 TE Linear weights (converted to owner MXFP8 params) and BF16 params (a LayerNorm,
    biases, a BF16 Linear and a BF16 param of more than 2**20 elements), in buckets whose
    4-way shard boundaries fall inside the MXFP8 weights (as in test_owner_mxfp8_param_gather)."""

    def __init__(self):
        super().__init__()
        self.fc1 = te.Linear(COLS, HIDDEN, bias=True, params_dtype=torch.bfloat16)
        self.norm = torch.nn.LayerNorm(HIDDEN, dtype=torch.bfloat16)
        self.fc2 = te.Linear(HIDDEN, COLS, bias=True, params_dtype=torch.bfloat16)
        self.big = torch.nn.Parameter(torch.zeros((1 << 20) + 37, dtype=torch.bfloat16))
        self.fc3 = te.Linear(COLS, OUT, bias=False, params_dtype=torch.bfloat16)
        self.head = torch.nn.Linear(OUT, 9, dtype=torch.bfloat16)

    def forward(self, x):
        with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
            h = self.norm(torch.relu(self.fc1(x)))
            h = self.fc2(h) + self.big[-COLS:]
            h = self.fc3(torch.relu(h))
        return self.head(h)

    def make_input(self, generator):
        return torch.randn(TOKENS, COLS, device="cuda", generator=generator).bfloat16()


def _build(mode, skip_grad_zero=False, bucket_size=300000, check_group=None):
    """mode: 'eager' (flat Adam + OwnerQuantizeRunner after the replay), 'deferred'
    (flat_adam_deferred_in_graph) or 'first_needed' (+ flat_adam_in_graph_first_needed_order)."""
    torch.manual_seed(1234)
    net = _Net().cuda()
    with torch.no_grad():
        generator = torch.Generator(device="cuda").manual_seed(77)
        net.big.copy_(torch.randn(net.big.shape, generator=generator, device="cuda") * 0.1)
    ddp_kwargs = dict(skip_grad_zero_single_microbatch=True) if skip_grad_zero else {}
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        owner_mxfp8_param_gather=True,
        owner_mxfp8_param_name_patterns=CONVERTED,
        **ddp_kwargs,
    )
    stream = get_shared_capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, net
        )
    torch.cuda.current_stream().wait_stream(stream)
    if check_group is not None:
        check_group(model)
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
        flat_adam_deferred_in_graph=mode != "eager",
        flat_adam_in_graph_first_needed_order=mode == "first_needed",
    )
    optimizer_config.validate()
    optimizer = get_megatron_optimizer(optimizer_config, [model])
    return model, optimizer


def _dist_optimizers(optimizer):
    optimizers = getattr(optimizer, "chained_optimizers", [optimizer])
    assert all(isinstance(o, distrib_optimizer_module.DistributedOptimizer) for o in optimizers)
    return optimizers


def _bits(tensor):
    return tensor.detach().view(
        {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.uint8}[tensor.element_size()]
    )


def _mxfp8_storage(param):
    """MXFP8 data and the valid regions of the compact E8M0 scales."""
    rows, cols = param.shape
    return (
        param._rowwise_data,
        param._columnwise_data,
        param._rowwise_scale_inv[:rows, : cols // 32],
        param._columnwise_scale_inv[: rows // 32, :cols],
    )


def _snapshot(model, optimizer):
    """Copies of the params (MXFP8 storage for the converted ones), main params and moments."""
    out = []
    for name, param in model.module.named_parameters():
        if name in CONVERTED:
            assert getattr(param, "_owner_mxfp8", False), name
            out += [(f"{name} {i}", t.clone()) for i, t in enumerate(_mxfp8_storage(param))]
        else:
            out.append((name, param.detach().clone()))
    for opt in _dist_optimizers(optimizer):
        for gi, group in enumerate(opt.optimizer.param_groups):
            out.append((f"step {gi}", torch.tensor([group.get("step", 0)])))
            for pi, main in enumerate(group["params"]):
                state = opt.optimizer.state[main]
                out += [
                    (f"main {gi}.{pi}", main.detach().clone()),
                    (f"exp_avg {gi}.{pi}", state["exp_avg"].clone()),
                    (f"exp_avg_sq {gi}.{pi}", state["exp_avg_sq"].clone()),
                ]
    return out


def _assert_snapshots_equal(ref, run):
    assert [n for n, _ in ref] == [n for n, _ in run]
    for (name, a), (_, b) in zip(ref, run):
        assert torch.equal(_bits(a), _bits(b)), f"{name}: {(_bits(a) != _bits(b)).sum()} differ"


def _main_and_moments(optimizer):
    out = []
    for opt in _dist_optimizers(optimizer):
        for b in opt._flat_adam_buckets:
            out += [b.main_param.clone(), b.exp_avg.clone(), b.exp_avg_sq.clone()]
    return out


def _delay(monkeypatch):
    """Sleep kernels (captured into the training graph) before the band exchange (longer on later
    ranks) and before every bucket group's owner quantize."""
    cls = owner_mx_module.OwnerQuantizeDeferred
    start, finish = cls.start_exchange, cls.finish_buckets

    def start_exchange(self):
        torch.cuda._sleep(_EXCHANGE_DELAY_CYCLES * (1 + Utils.rank))
        return start(self)

    def finish_buckets(self, buckets):
        torch.cuda._sleep(_GROUP_DELAY_CYCLES)
        return finish(self, buckets)

    monkeypatch.setattr(cls, "start_exchange", start_exchange)
    monkeypatch.setattr(cls, "finish_buckets", finish_buckets)


def _run(mode, skip_grad_zero=False, steps=STEPS, flush_after=FLUSH_AFTER):
    """Train (zero fill in the graph unless skip_grad_zero, as test_flat_adam_deferred_in_graph),
    flush as evaluation does after `flush_after`, train on, flush at the end."""
    model, optimizer = _build(mode, skip_grad_zero=skip_grad_zero)
    loop = _Loop(model, optimizer, zero_in_graph=not skip_grad_zero)
    losses, norms, mid = [], [], None
    for step in range(steps):
        if mode != "eager" and step == flush_after + 1:
            # After the flush, this replay's prologue (no-op table) must leave the main params and
            # moments unchanged.
            before = _main_and_moments(optimizer)
            loss = loop.forward_backward(step)
            torch.cuda.synchronize()
            for a, b in zip(before, _main_and_moments(optimizer)):
                assert torch.equal(_bits(a), _bits(b))
            norm = loop.step()
        else:
            loss, norm = loop.iteration(step)
        losses.append(loss)
        norms.append(norm)
        if step == flush_after:
            optimizer.prepare_model_params_for_param_sync()
            if mode != "eager":
                assert not optimizer._deferred_step_pending
            mid = _snapshot(model, optimizer)
    optimizer.flush_deferred_step()
    # Forced param sync (as before evaluation): gathers the MXFP8 bytes of the last update.
    model.disable_forward_pre_hook(param_sync=True)
    torch.cuda.synchronize()
    return model, optimizer, losses, norms, mid, dict(deferred_step.stats)


@pytest.mark.parametrize("skip_grad_zero", [False, True])
@pytest.mark.parametrize("mode", ["deferred", "first_needed"])
def test_in_graph_owner_mx_matches_eager_owner_mx(
    model_parallel, monkeypatch, mode, skip_grad_zero
):
    if skip_grad_zero:
        if not HAVE_SKIP_GRAD_ZERO:
            pytest.skip("needs skip_grad_zero_single_microbatch")
        _init_one_microbatch()
    ref = _run("eager", skip_grad_zero)
    _reset_graph_state()
    _delay(monkeypatch)
    run = _run(mode, skip_grad_zero)
    ref_model, ref_optimizer, ref_losses, ref_norms, ref_mid, _ = ref
    model, optimizer, losses, norms, mid, stats = run

    (ref_opt,) = _dist_optimizers(ref_optimizer)
    (opt,) = _dist_optimizers(optimizer)
    # The reference ran the eager owner quantize every step (its local parts from CUDA graphs);
    # the in-graph runs never call it: the deferred step quantizes.
    assert ref_opt._owner_mx_runner.calls >= STEPS and ref_opt._owner_mx_runner.graphs is not None
    assert opt._owner_mx_runner.calls == 0 and opt._owner_mx_runner.graphs is None
    quantize, head_launches, _ = opt._owner_mx_deferred
    assert len(quantize.buckets) >= 3
    if Utils.world_size > 1:
        n_head = torch.tensor([len(head_launches)], device="cuda")
        torch.distributed.all_reduce(n_head)
        assert n_head.item() > 0  # some band straddles a shard boundary
        assert opt._owner_mx_states[0].exchange is not None

    assert min(float(n) for n in ref_norms) > 1.0  # clipping is active
    for step, (a, b) in enumerate(zip(ref_losses, losses)):
        assert torch.equal(_bits(a), _bits(b)), f"loss of step {step}"
    # The deferred step reports the norm of the most recently applied update. Exception: the
    # replay right after the evaluation flush applies no update, and its prologue's grad norm
    # (which stack h relies on to re-report the flushed step's norm) reads the owner buffers' grad
    # shards, which the flushed Adam overwrote with the BF16 params (param_data aliases grad_data
    # with owner_mxfp8_param_gather). So that one reported norm is not a grad norm; it changes
    # nothing (no-op table: checked in _run) and is only logged.
    for step in range(1, len(norms)):
        if step == FLUSH_AFTER + 1:
            continue
        assert torch.equal(_bits(ref_norms[step - 1]), _bits(norms[step])), f"norm {step}"
    _assert_snapshots_equal(ref_mid, mid)
    _assert_snapshots_equal(_snapshot(ref_model, ref_optimizer), _snapshot(model, optimizer))
    # Iterations 0, 1 eager; iteration 2 captures; replays 3..6 apply in the graph except the
    # one after the evaluation flush.
    assert stats["captured"] == 1
    assert stats["in_graph"] == STEPS - 2 - 1
    assert stats["flushed"] == 2


def test_capture_orders_quantize_between_adam_and_all_gather(model_parallel, monkeypatch):
    """Inside the capture: the head (band) launches, then the band exchange, then per bucket group
    in first-needed order its Adam launches, its owner quantize and its all-gather dispatch; and
    several replays afterwards stay bitwise equal to the eager reference."""
    ref = _run("eager", steps=6, flush_after=100)
    _reset_graph_state()
    model, optimizer = _build("first_needed")
    (opt,) = _dist_optimizers(optimizer)
    loop = _Loop(model, optimizer, zero_in_graph=True)
    loop.iteration(0)
    loop.iteration(1)

    labels = {}
    for i, bucket_group in enumerate(model.bucket_groups):
        for bucket in bucket_group.buckets:
            labels[id(bucket)] = i
    bucket_of = {}
    for flat_bucket in opt._flat_adam_buckets:
        base, size = flat_bucket.param.data_ptr(), flat_bucket.param.numel() * 2
        bucket_of[(base, base + size)] = flat_bucket.bucket
    events = []
    kernel = distrib_optimizer_module.multi_tensor_adam_flat_capturable
    _, head_launches, _ = opt._owner_mx_deferred
    head_ptrs = {tensors[1].data_ptr() for tensors, _ in head_launches}
    cls = owner_mx_module.OwnerQuantizeDeferred
    start_exchange, finish_buckets = cls.start_exchange, cls.finish_buckets
    start_param_sync = pgb._ParamAndGradBucketGroup.start_param_sync

    def adam(grad, param, *args, **kwargs):
        ptr = param.data_ptr()
        (bucket,) = [b for (lo, hi), b in bucket_of.items() if lo <= ptr < hi]
        kind = "head" if ptr in head_ptrs and len(events) < len(head_launches) else "adam"
        events.append((kind, labels[id(bucket)], torch.cuda.is_current_stream_capturing()))
        return kernel(grad, param, *args, **kwargs)

    def exchange(self):
        events.append(("exchange", None, torch.cuda.is_current_stream_capturing()))
        return start_exchange(self)

    def finish(self, buckets):
        for ob in [ob for ob in buckets if id(ob) not in self._done]:
            events.append(
                ("quantize", labels[id(ob.bucket)], torch.cuda.is_current_stream_capturing())
            )
        return finish_buckets(self, buckets)

    def dispatch(self, force_sync=False):
        events.append(
            ("dispatch", labels[id(self.buckets[0])], torch.cuda.is_current_stream_capturing())
        )
        return start_param_sync(self, force_sync=force_sync)

    monkeypatch.setattr(distrib_optimizer_module, "multi_tensor_adam_flat_capturable", adam)
    monkeypatch.setattr(cls, "start_exchange", exchange)
    monkeypatch.setattr(cls, "finish_buckets", finish)
    monkeypatch.setattr(pgb._ParamAndGradBucketGroup, "start_param_sync", dispatch)
    loop.iteration(2)  # capture
    monkeypatch.undo()

    assert deferred_step.stats["captured"] == 1
    assert events and all(captured for _, _, captured in events)
    kinds = [kind for kind, _, _ in events]
    n_head = kinds.index("exchange")
    assert kinds[:n_head] == ["head"] * len(head_launches)
    assert kinds.count("exchange") == 1
    order = [labels[id(g.buckets[0])] for g in model.bucket_groups_in_forward_order()]
    assert [label for kind, label, _ in events if kind == "dispatch"] == order
    # Per group: its Adam launches (if any on this rank), then its quantize, then its dispatch,
    # before the next group's Adam.
    expected = []
    for group, flat_buckets in opt._first_needed_schedule():
        label = labels[id(group.buckets[0])]
        rest = sum(len(opt._owner_mx_deferred[2].get(id(b), [None])) for b in flat_buckets)
        expected += [("adam", label)] * rest
        expected += [("quantize", labels[id(b)]) for b in group.buckets if b.owner_mx is not None]
        expected += [("dispatch", label)]
    assert [(k, l) for k, l, _ in events[n_head + 1 :]] == expected
    # The exchange shares the param all-gathers' communicator.
    for state in opt._owner_mx_states:
        for group in model.bucket_groups:
            assert group.intra_distributed_optimizer_instance_group is state.group

    for step in (3, 4, 5):
        loop.iteration(step)  # replays
    optimizer.flush_deferred_step()
    model.disable_forward_pre_hook(param_sync=True)
    torch.cuda.synchronize()
    # The capture call replays the graph too: iterations 2..5 apply in the graph.
    assert deferred_step.stats["in_graph"] == 4
    _assert_snapshots_equal(_snapshot(ref[0], ref[1]), _snapshot(model, optimizer))


# ------------------------------------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------------------------------------


def _validate_ddp_config(**kwargs):
    """DistributedDataParallel checks the resolved buffer policy at wrapper construction."""
    DistributedDataParallel._validate_config(
        SimpleNamespace(moe_virtual_expert_load_balance=False, fp8=None),
        DistributedDataParallelConfig(**kwargs),
    )


def test_ddp_config_rejects_unsupported_owner_mx():
    """DistributedDataParallel._validate_config rejects unsupported owner_mx combinations."""
    with pytest.raises(ValueError, match="owner_mxfp8_param_gather is not supported with"):
        _validate_ddp_config(use_distributed_optimizer=False, owner_mxfp8_param_gather=True)
    with pytest.raises(ValueError, match="fp8_param_gather"):
        _validate_ddp_config(
            use_distributed_optimizer=True, owner_mxfp8_param_gather=True, fp8_param_gather=True
        )
    _validate_ddp_config(use_distributed_optimizer=True, owner_mxfp8_param_gather=True)


def test_optimizer_config_validate():
    """The in-graph schedule's own checks (OptimizerConfig.validate) are unchanged by owner_mx."""
    base = dict(optimizer="adam", bf16=True, use_distributed_optimizer=True)
    with pytest.raises(ValueError, match="requires flat_adam_deferred_in_graph"):
        OptimizerConfig(
            **base, use_flat_bucket_adam=True, flat_adam_in_graph_first_needed_order=True
        ).validate()
    with pytest.raises(ValueError, match="use_flat_bucket_adam=False"):
        OptimizerConfig(**base, flat_adam_deferred_in_graph=True).validate()
    OptimizerConfig(
        **base,
        use_flat_bucket_adam=True,
        flat_adam_deferred_in_graph=True,
        flat_adam_in_graph_first_needed_order=True,
    ).validate()


@pytest.mark.parametrize("mode", ["deferred", "first_needed"])
def test_accepted_with_in_graph_step(model_parallel, mode):
    """The former NotImplementedError (int4ab) is gone: the optimizer builds and plans the
    quantize inside the deferred step."""
    _, optimizer = _build(mode)
    (opt,) = _dist_optimizers(optimizer)
    assert opt._owner_mx_deferred is not None


def test_rejects_exchange_group_not_gather_group(model_parallel):
    """The in-graph band exchange must run on the param all-gathers' communicator."""

    def other_group(model):
        group = torch.distributed.new_group(ranks=list(range(Utils.world_size)))
        for bucket_group in model.bucket_groups:
            bucket_group.intra_distributed_optimizer_instance_group = group

    with pytest.raises(NotImplementedError, match="band exchange group"):
        _build("first_needed", check_group=other_group)


@pytest.mark.parametrize("mode", ["eager", "first_needed"])
def test_checkpoint_rejected(model_parallel, mode):
    """No checkpoint save/load support for the converted params (as int4 owner_mx)."""
    _, optimizer = _build(mode)
    (opt,) = _dist_optimizers(optimizer)
    for call in (
        lambda: opt.state_dict(),
        lambda: opt.load_state_dict({}),
        lambda: opt.sharded_state_dict({}),
        lambda: opt.save_parameter_state("/nonexistent"),
        lambda: opt.load_parameter_state("/nonexistent"),
        lambda: opt.get_parameter_state_dp_zero(),
        lambda: opt.get_parameter_state_dp_reshardable(),
    ):
        with pytest.raises(NotImplementedError, match="owner_mxfp8_param_gather"):
            call()
