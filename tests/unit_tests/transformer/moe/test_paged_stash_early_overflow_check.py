# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""TransformerConfig.moe_early_overflow_check: PagedStashRunner reads a step's MoE overflow flags
right after its last decoder forward (an external event recorded by device work inside the step,
in the full-iteration CUDA graph when one is used) instead of after the whole step.

A fake MoE model sets the same device flags the real paged stash / HybridEP dispatcher set
(stash overflow, over budget, host spill) from its input, then runs a long "backward" (a sleep
kernel). Checked, eager and through FullCudaGraphWrapper (warm-up, capture, replays):
- the flags equal those of the original end-of-step check, on every rank, for every case
  (none, host spill, over budget on one rank, stash overflow on two ranks);
- the host returns from the step while its backward still runs (the original check waits for it);
- an overflow or over-budget flag falls back to the original check and the same retry
  (graph reset, dropless eager retry), after which the early path resumes on the recaptured graph;
- flags of another step (generation mismatch) are never used;
- with several microbatches only the last forward produces the flags;
- with the check attached at model build, a graph captured by a FullCudaGraphWrapper no runner
  drives (as gpt_oss's warm-up does) carries the flag work and a later runner reads it early;
  without it, the replays' flags are rejected and the original check runs;
- evaluation calls and a disabled config keep the original check.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.full_cuda_graph import FullCudaGraphWrapper, StaticBufferLoader
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe import paged_stash as ps
from megatron.core.transformer.moe.paged_stash import PagedStashManager, PagedStashRunner
from tests.unit_tests.test_utilities import Utils

try:
    from megatron.core.optimizer import deferred_step
except ImportError:  # Megatron-LM without the deferred optimizer step
    deferred_step = None

N = 1024
SLEEP_CYCLES = 1_000_000_000  # ~0.5 s: the step's "backward"
OVER_BUDGET_ABOVE = 100.0
STASH_OVERFLOW_ABOVE = 200.0
HOST_SPILL_ABOVE = 50.0


def _reset_graph_state():
    torch.cuda.synchronize()
    graphs = [g for g in FullCudaGraphWrapper.cuda_graph.values() if g is not None]
    FullCudaGraphWrapper.curr_iteration = {'training': 0, 'validation': 0}
    FullCudaGraphWrapper.cuda_graph = {'training': None, 'validation': None}
    FullCudaGraphWrapper.result = {'training': None, 'validation': None}
    StaticBufferLoader.static_buffers = {'training': [], 'validation': []}
    if deferred_step is not None:
        deferred_step.reset()
    for g in graphs:
        g.reset()


@pytest.fixture
def model_parallel(monkeypatch):
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123, te_rng_tracker=True, force_reset_rng=True)
    _reset_graph_state()
    monkeypatch.setattr(ps, 'nccl_ep_release_context', lambda: None)
    # Create the NCCL communicator before timing anything (its setup outlasts a step).
    torch.distributed.all_reduce(torch.zeros(1, device='cuda'))
    torch.cuda.synchronize()
    yield
    _reset_graph_state()
    Utils.destroy_model_parallel()


class _Dispatcher:
    """The over-budget flag as HybridEP sets it in dispatch (static receive budget only)."""

    def __init__(self, config):
        self.config = config
        self._comm_manager = SimpleNamespace(
            moe_expert_rank_capacity_factor=config.moe_expert_rank_capacity_factor
        )
        self.over_budget = torch.zeros(1, dtype=torch.bool, device='cuda')

    def dispatch(self, x):
        if self._comm_manager.moe_expert_rank_capacity_factor is not None:
            self.over_budget |= (x.amax() > OVER_BUDGET_ABOVE).view(1)

    def check_over_budget(self):
        return self.over_budget

    def check_required_capacity(self):
        return None

    def reset_over_budget(self):
        self.over_budget.fill_(0)

    def invalidate_ep_bootstrap(self):
        pass


class _MoE(torch.nn.Module):
    def __init__(self, config, stash):
        super().__init__()
        self.cfg = config
        self.stash = stash
        self.token_dispatcher = _Dispatcher(config)
        self.weight = torch.nn.Parameter(torch.ones(N, device='cuda'))

    def forward(self, x):
        self.token_dispatcher.dispatch(x)
        if self.cfg.moe_paged_stash:
            # The paged-stash copy kernel: overflow when the stash is full, host spill before.
            big = x.amax()
            torch.maximum(
                self.stash.overflow,
                (big > STASH_OVERFLOW_ABOVE).to(torch.int64).view(1),
                out=self.stash.overflow,
            )
            torch.maximum(
                self.stash.host_spill,
                ((big > HOST_SPILL_ABOVE) & (big <= OVER_BUDGET_ABOVE)).to(torch.int64).view(1),
                out=self.stash.host_spill,
            )
        return x * self.weight * 2.0


class _Layer(torch.nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp


class _Decoder(torch.nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(mlp)])

    def forward(self, x):
        for layer in self.layers:
            x = layer.mlp(x)
        return x


class _Model(torch.nn.Module):
    def __init__(self, config, stash):
        super().__init__()
        self.config = config
        self.decoder = _Decoder(_MoE(config, stash))
        self.mtp_process = False

    def zero_grad_buffer(self):
        pass


class _Harness:
    def __init__(self, monkeypatch, early, full_graph, num_microbatches=1, build_runner=True):
        self.config = SimpleNamespace(
            moe_paged_stash=True,
            moe_expert_rank_capacity_factor=1.5,
            moe_early_overflow_check=early,
        )
        self.stash = SimpleNamespace(
            enabled=True,
            overflow=torch.zeros(1, dtype=torch.int64, device='cuda'),
            host_spill=torch.zeros(1, dtype=torch.int64, device='cuda'),
            _pack_stream_status='idle',
            release_stash_buffers=lambda: None,
        )
        monkeypatch.setattr(PagedStashManager, 'STASH_MGR', self.stash)
        self.model = _Model(self.config, self.stash)
        self.num_microbatches = num_microbatches
        self.inputs = torch.ones(num_microbatches, N, device='cuda')
        self.outputs = torch.zeros(num_microbatches, N, device='cuda')
        self.calls = 0

        def schedule(**kwargs):
            self.calls += 1
            # paged_stash_reset at the start of the step (inside the graph)
            self.stash.overflow.zero_()
            self.stash.host_spill.zero_()
            for mb in range(kwargs['num_microbatches']):
                out = self.model.decoder(self.inputs[mb])
                self.outputs[mb].copy_(out.detach())
                if not kwargs['forward_only']:
                    out.sum().backward()  # joins the flags stream (grad hook)
                    torch.cuda._sleep(SLEEP_CYCLES // kwargs['num_microbatches'])  # "backward"
            return [{'out': self.outputs.sum()}]

        self.schedule = schedule
        self.full_graph = full_graph
        if build_runner:
            self.make_runner()

    def make_runner(self):
        schedule = self.schedule
        fbf = schedule
        if self.full_graph:
            fbf = FullCudaGraphWrapper(schedule, cuda_graph_warmup_steps=1)
        self.runner = PagedStashRunner(
            config=self.config,
            copy_main_params=False,
            model=[self.model],
            optimizer=None,
            forward_backward_func=fbf,
        )
        self.sync_results = []
        original = PagedStashRunner.check_moe_overflow

        def recording_check(runner_self):
            result = original(runner_self)
            self.sync_results.append(result)
            return result

        self.runner.check_moe_overflow = recording_check.__get__(self.runner)

    def step(self, values, forward_only=False):
        """values: one input amplitude per rank (per microbatch: a list)."""
        v = values[torch.distributed.get_rank()]
        v = v if isinstance(v, (list, tuple)) else [1.0] * (self.num_microbatches - 1) + [v]
        for mb in range(self.num_microbatches):
            self.inputs[mb].fill_(v[mb])
        self.sync_results.clear()
        self.runner(
            model=[self.model],
            data_iterator=None,
            num_microbatches=self.num_microbatches,
            seq_length=N,
            forward_only=forward_only,
        )
        busy_after_return = not torch.cuda.current_stream().query()
        torch.cuda.synchronize()
        return busy_after_return, list(self.sync_results)

    @property
    def early(self):
        return self.runner._early_check


def _world():
    return torch.distributed.get_world_size()


def _values(**per_rank):
    vals = [1.0] * _world()
    for r, v in per_rank.items():
        vals[int(r[1:])] = v
    return vals


def _reference_flags(vals):
    """Rank sums of (stash overflow, over budget, host spill) for one step's inputs."""
    last = [v[-1] if isinstance(v, (list, tuple)) else v for v in vals]
    allv = [max(v) if isinstance(v, (list, tuple)) else v for v in vals]
    stash = sum(1 for v in allv if v > STASH_OVERFLOW_ABOVE)
    over = sum(1 for v in allv if v > OVER_BUDGET_ABOVE)
    spill = sum(1 for v in last if HOST_SPILL_ABOVE < v <= OVER_BUDGET_ABOVE)
    return stash, over, spill


@pytest.mark.parametrize("full_graph", [False, True])
def test_early_flags_match_and_host_runs_ahead(model_parallel, monkeypatch, full_graph):
    h = _Harness(monkeypatch, early=True, full_graph=full_graph)
    assert h.early is not None and h.early.enabled
    cases = [_values(), _values(), _values(r0=75.0), _values(), _values(r1=75.0, r2=75.0)]
    for i, vals in enumerate(cases):
        busy, results = h.step(vals)
        assert results == [_reference_flags(vals)], (i, results)
        # The host got the flags while the step's backward was still running.
        assert busy, f"step {i}: host waited for the whole step"
    assert h.early.stats['early'] == len(cases)
    assert h.early.stats['gen_mismatch'] == 0 and h.early.stats['overflow_fallback'] == 0
    if full_graph:
        assert FullCudaGraphWrapper.cuda_graph['training'] is not None
        assert h.calls == 2  # one eager warm-up call, one capture; the rest are replays


@pytest.mark.parametrize("full_graph", [False, True])
def test_disabled_keeps_end_of_step_check(model_parallel, monkeypatch, full_graph):
    h = _Harness(monkeypatch, early=False, full_graph=full_graph)
    assert h.early is None
    for _ in range(3):
        busy, results = h.step(_values())
        assert results == [(0, 0, 0)]
        assert not busy


@pytest.mark.parametrize("full_graph", [False, True])
@pytest.mark.parametrize("case", ["over_budget_one_rank", "stash_overflow_two_ranks"])
def test_overflow_falls_back_to_original_check_and_retry(
    model_parallel, monkeypatch, full_graph, case
):
    h = _Harness(monkeypatch, early=True, full_graph=full_graph)
    for _ in range(3):  # warm-up, capture, replay
        h.step(_values())
    early_before = h.early.stats['early']
    bad = _values(r0=150.0) if case == "over_budget_one_rank" else _values(r0=250.0, r1=250.0)
    calls_before = h.calls
    _, results = h.step(bad)
    # Attempt 1: the early flags show the overflow -> the original check (same sums); attempt 2:
    # the dropless retry without paged stash cannot overflow.
    assert results[0] == _reference_flags(bad), results
    assert results[1] == (0, 0, 0), results
    assert len(results) == 2
    assert h.early.stats['overflow_fallback'] == 1
    if full_graph:
        assert h.calls == calls_before + 1  # a replay (no schedule call), then the eager retry
    # Static budget and paged stash restored; the early path resumes (warm-up, recapture, replays).
    assert h.config.moe_paged_stash is True
    comm_manager = h.model.decoder.layers[0].mlp.token_dispatcher._comm_manager
    assert comm_manager.moe_expert_rank_capacity_factor == 1.5
    for i in range(4):
        busy, results = h.step(_values())
        assert results == [(0, 0, 0)]
        assert busy, i
    # Both attempts of the failed step read their flags early (the first then fell back).
    assert h.early.stats['early'] == early_before + 2 + 4
    if full_graph:
        assert FullCudaGraphWrapper.cuda_graph['training'] is not None


@pytest.mark.parametrize("full_graph", [False, True])
def test_stale_generation_is_rejected(model_parallel, monkeypatch, full_graph):
    h = _Harness(monkeypatch, early=True, full_graph=full_graph)
    for _ in range(3):
        h.step(_values())
    # Pretend the host expects a later step than the device produced: never use those flags.
    real_end_call = h.early.end_call

    def end_call_with_skew():
        real_end_call()
        h.early.gen_host += 1

    h.early.end_call = end_call_with_skew
    vals = _values(r1=75.0)
    busy, results = h.step(vals)
    assert results == [_reference_flags(vals)]
    assert not busy  # the original check waited for the whole step
    assert h.early.stats['gen_mismatch'] == 1


@pytest.mark.parametrize("full_graph", [False, True])
def test_several_microbatches_use_the_last_forward(model_parallel, monkeypatch, full_graph):
    h = _Harness(monkeypatch, early=True, full_graph=full_graph, num_microbatches=3)
    for _ in range(3):
        busy, results = h.step(_values())
        assert results == [(0, 0, 0)] and busy
    # Over budget in the last microbatch only on rank 1, in the first only on rank 0.
    vals = [[1.0, 1.0, 1.0] for _ in range(_world())]
    vals[0] = [150.0, 1.0, 1.0]
    vals[1] = [1.0, 1.0, 150.0]
    h.step(vals)
    assert h.sync_results[0] == (0, 2, 0)
    assert h.early.stats['overflow_fallback'] == 1


def test_evaluation_keeps_original_check(model_parallel, monkeypatch):
    h = _Harness(monkeypatch, early=True, full_graph=False)
    h.step(_values())
    early_before = h.early.stats['early']
    busy, results = h.step(_values(r0=75.0), forward_only=True)
    assert results == [_reference_flags(_values(r0=75.0))]
    assert h.early.stats['early'] == early_before


def _warm_up_outside_the_runner(h):
    """What gpt_oss's warm-up callback does: its own FullCudaGraphWrapper, no PagedStashRunner,
    through the eager step and the capture of the training graph."""
    warm = FullCudaGraphWrapper(h.schedule, cuda_graph_warmup_steps=1)
    for _ in range(2):
        h.inputs.fill_(1.0)
        warm(
            model=[h.model],
            data_iterator=[None],
            num_microbatches=1,
            seq_length=N,
            forward_only=False,
        )
    torch.cuda.synchronize()
    assert FullCudaGraphWrapper.cuda_graph['training'] is not None


def test_graph_captured_before_the_runner_exists(model_parallel, monkeypatch):
    """Attached at model build (GPTModel), captured by a warm-up, replayed by a later runner."""
    h = _Harness(monkeypatch, early=True, full_graph=True, build_runner=False)
    attached = ps.attach_moe_early_overflow_check(h.model)
    _warm_up_outside_the_runner(h)
    h.make_runner()
    assert h.early is attached
    calls = h.calls
    for i, vals in enumerate([_values(), _values(r1=75.0), _values(), _values(r0=150.0)]):
        busy, results = h.step(vals)
        assert results[0] == _reference_flags(vals), (i, results)
        if i < 3:
            assert busy, i
    assert h.calls == calls + 1  # replays of the warm-up's graph; the over-budget step's retry
    assert h.early.stats['early'] == 5 and h.early.stats['gen_mismatch'] == 0
    assert h.early.stats['overflow_fallback'] == 1


def test_graph_without_flag_work_falls_back(model_parallel, monkeypatch):
    """Not attached before the warm-up captured the graph: its replays carry no flags of the step,
    so the generation never matches and the original check runs (same flags)."""
    h = _Harness(monkeypatch, early=True, full_graph=True, build_runner=False)
    _warm_up_outside_the_runner(h)
    h.make_runner()
    for i, vals in enumerate([_values(), _values(r2=75.0), _values()]):
        busy, results = h.step(vals)
        assert results == [_reference_flags(vals)], (i, results)
        assert not busy, i
    assert h.early.stats['early'] == 0 and h.early.stats['gen_mismatch'] == 3
