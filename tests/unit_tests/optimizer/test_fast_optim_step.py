# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_FAST_OPTIM_STEP must be bitwise identical to TE's multi-tensor kernels.

Kernel level: grad L2 norm (multi_tensor_l2norm), clip scale (multi_tensor_scale_tensor) and
Adam with bf16 params + int16 remainders (multi_tensor_adam_param_remainder), with the clip
scale either separate or fused into Adam, over several steps, on Llama-3.1-8B distributed-
optimizer shard shapes (DP=8) and on edge shapes (odd lengths, unaligned starts, tiny tensors,
more than 110 tensors per launch). Integration level: DistributedOptimizer.step() flag off vs on.
"""

import os

import pytest
import torch

pytest.importorskip("triton")
te_opt = pytest.importorskip("transformer_engine.pytorch.optimizers")
tex = pytest.importorskip("transformer_engine_torch")

from megatron.core.optimizer import fast_optim_step as fos  # noqa: E402

FusedAdam = te_opt.FusedAdam
multi_tensor_applier = te_opt.multi_tensor_applier

DP = 8
H, FFN, VOCAB = 4096, 14336, 128256
# Llama-3.1-8B tensors (one transformer layer + embedding / output layer), each split 8 ways
# along the flat buffer like a DP=8 distributed-optimizer shard; norm weights stay whole.
LLAMA_SHARD = [
    (VOCAB * H // DP, True),  # embedding
    (H * H // DP, True),  # linear_proj
    (H, False),  # linear_qkv.layer_norm_weight
    (H * (H + 2 * 1024) // DP, True),  # linear_qkv (25.2M)
    (H, False),  # linear_fc1.layer_norm_weight
    (H * 2 * FFN // DP, True),  # linear_fc1 (117.4M)
    (FFN * H // DP, True),  # linear_fc2 (58.7M)
    (H, False),  # final_layernorm
    (VOCAB * H // DP, True),  # output_layer
]


def _edge_shapes():
    sizes = [1, 3, 4095, 4096, 65535, 65536, 65537, 131079, 2048, 5, 4]
    sizes += [1000 + 13 * i for i in range(115)] + [700_001, 777]
    return [(n, i % 3 != 0) for i, n in enumerate(sizes)]


def _layout(shapes, misalign):
    """Pieces as (offset, numel, weight_decay) inside one flat buffer."""
    pieces, pos = [], 0
    for i, (n, wd) in enumerate(shapes):
        if misalign:
            pos += [0, 1, 2, 3, 4, 8, 64][i % 7]
        else:
            pos = (pos + 63) // 64 * 64
        pieces.append((pos, n, wd))
        pos += n
    return pieces, pos + 64


class _Copy:
    def __init__(self, pieces, total, adam_w_mode):
        gen = torch.Generator(device='cuda').manual_seed(1234)
        self.gbuf = torch.zeros(total, dtype=torch.bfloat16, device='cuda')
        self.pbuf = (torch.randn(total, generator=gen, device='cuda') * 0.02).to(torch.bfloat16)
        self.grads = [self.gbuf[o : o + n] for o, n, _ in pieces]
        params = []
        for (o, n, _), g in zip(pieces, self.grads):
            p = torch.nn.Parameter(self.pbuf[o : o + n], requires_grad=False)
            p.decoupled_grad = g
            params.append(p)
        groups = [
            {"params": [p for p, pc in zip(params, pieces) if pc[2]], "weight_decay": 0.1},
            {"params": [p for p, pc in zip(params, pieces) if not pc[2]], "weight_decay": 0.0},
        ]
        self.adam = FusedAdam(
            groups,
            lr=4e-4,
            betas=(0.9, 0.95),
            eps=1e-5,
            adam_w_mode=adam_w_mode,
            master_weights=True,
            master_weight_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
            use_decoupled_grad=True,
            store_param_remainders=True,
        )

    def fill_grads(self, step, magnitude):
        gen = torch.Generator(device='cuda').manual_seed(100 + step)
        n = self.gbuf.numel()
        self.gbuf.copy_((torch.randn(n, generator=gen, device='cuda') * magnitude).bfloat16())
        # Values whose squares underflow / bf16 subnormals exercise flush-to-zero semantics.
        idx = torch.unique(torch.randint(0, n, (2048,), generator=gen, device='cuda'))
        idx = idx[: idx.numel() // 8 * 8]
        special = torch.tensor(
            [1e-25, -3e-39, 2e-40, 1e-3, -1e-20, 1e-30, 5e-38, -2e-3], device='cuda'
        )
        self.gbuf[idx] = special.repeat(idx.numel() // 8).bfloat16()

    def state(self):
        out = [self.pbuf, self.gbuf]
        for group in self.adam.param_groups:
            for p in group["params"]:
                st = self.adam.state[p]
                out += [st["exp_avg"], st["exp_avg_sq"], st["master_param"]]
        return out


def _bits(t):
    return t.view({4: torch.int32, 2: torch.int16}[t.element_size()])


def _same(a, b):
    return torch.equal(_bits(a), _bits(b))


def _te_l2norm(grads):
    buf = torch.zeros(1, dtype=torch.int, device='cuda')
    return multi_tensor_applier(tex.multi_tensor_l2norm, buf, [grads], False)[0]


def _te_scale(grads, coeff):
    buf = torch.zeros(1, dtype=torch.int, device='cuda')
    multi_tensor_applier(tex.multi_tensor_scale_tensor, buf, [grads, grads], coeff)


def _clip_coeff(norm, max_norm=1.0):
    # Same tensor ops as get_grad_norm_fp32 + clip_grad_by_total_norm_fp32 (single rank).
    total = (norm**2.0).pow(1.0 / 2.0)
    coeff = max_norm / (total + 1.0e-6)
    return coeff.clamp_max_(1.0)


@pytest.fixture(autouse=True)
def _fast_flag(monkeypatch):
    monkeypatch.setenv("MCORE_FAST_OPTIM_STEP", "1")
    yield
    fos._L2_PLANS.clear()
    fos._EW_PLANS.clear()
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "shapes,misalign,adam_w_mode,magnitude",
    [
        (LLAMA_SHARD, False, True, 1e-4),  # clip active (coeff < 1)
        (LLAMA_SHARD, False, True, 1e-7),  # coeff clamped to 1
        (_edge_shapes(), True, True, 1e-2),
        (_edge_shapes(), True, False, 1e-2),  # L2-regularization Adam mode
        (_edge_shapes(), False, True, 1e-6),
    ],
    ids=["llama_shard_clip", "llama_shard_noclip", "edge_adamw", "edge_adam_l2", "edge_aligned"],
)
def test_bitwise_vs_te(shapes, misalign, adam_w_mode, magnitude):
    pieces, total = _layout(shapes, misalign)
    ref = _Copy(pieces, total, adam_w_mode)  # TE kernels
    fused = _Copy(pieces, total, adam_w_mode)  # fast l2norm + Adam with fused clip scale
    separate = _Copy(pieces, total, adam_w_mode)  # fast l2norm + fast scale + fast Adam
    for step in range(3):
        for c in (ref, fused, separate):
            c.fill_grads(step, magnitude)
        norm_ref = _te_l2norm(ref.grads)
        norm_fused = fos.multi_tensor_l2norm(fused.grads)
        norm_sep = fos.multi_tensor_l2norm(separate.grads)
        assert _same(norm_ref, norm_fused) and _same(norm_ref, norm_sep), (
            norm_ref.item(),
            norm_fused.item(),
        )
        coeff_ref = _clip_coeff(norm_ref)
        _te_scale(ref.grads, coeff_ref)
        assert fos.multi_tensor_scale_(separate.grads, _clip_coeff(norm_sep))
        assert _same(ref.gbuf, separate.gbuf)
        ref.adam.step()
        assert fos.fused_adam_step(fused.adam, _clip_coeff(norm_fused))
        assert fos.fused_adam_step(separate.adam, None)
        ref_state, fused_state = ref.state(), fused.state()
        # (the fused path leaves the gradient buffer unscaled: skip index 1)
        assert all(_same(a, b) for i, (a, b) in enumerate(zip(ref_state, fused_state)) if i != 1)
        assert all(_same(a, b) for a, b in zip(ref_state, separate.state()))
        assert ref.adam.param_groups[0]["step"] == fused.adam.param_groups[0]["step"]


def test_cuda_graph_capture():
    pieces, total = _layout(_edge_shapes(), True)
    ref, fast = _Copy(pieces, total, True), _Copy(pieces, total, True)
    for c in (ref, fast):
        c.fill_grads(0, 1e-2)
    _te_scale(ref.grads, _clip_coeff(_te_l2norm(ref.grads)))
    ref.adam.step()
    assert fos.fused_adam_step(fast.adam, _clip_coeff(fos.multi_tensor_l2norm(fast.grads)))
    for c in (ref, fast):
        c.fill_grads(1, 1e-2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        norm = fos.multi_tensor_l2norm(fast.grads)
        assert fos.fused_adam_step(fast.adam, _clip_coeff(norm))
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    norm_ref = _te_l2norm(ref.grads)
    _te_scale(ref.grads, _clip_coeff(norm_ref))
    ref.adam.step()
    assert _same(norm_ref, norm)
    assert all(_same(a, b) for i, (a, b) in enumerate(zip(ref.state(), fast.state())) if i != 1)


def test_unsupported_falls_back():
    p = torch.nn.Parameter(torch.zeros(10, device='cuda'))  # fp32 param: not handled
    p.decoupled_grad = torch.zeros(10, device='cuda')
    adam = FusedAdam([p], lr=1e-3, master_weights=True, use_decoupled_grad=True)
    assert not fos.fused_adam_step(adam, None)
    assert "step" not in adam.param_groups[0]
    assert fos.multi_tensor_l2norm([torch.zeros(10, device='cuda')]) is None


class TestDistributedOptimizerIntegration:
    """DistributedOptimizer (precision-aware, param remainders, bf16 grads, clip_grad=1.0):
    the whole optimizer step with MCORE_FAST_OPTIM_STEP=1 equals the TE path bit for bit."""

    def setup_method(self):
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel()

    def teardown_method(self):
        from tests.unit_tests.test_utilities import Utils

        Utils.destroy_model_parallel()

    @staticmethod
    def _build():
        from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from megatron.core.transformer import TransformerConfig

        torch.manual_seed(7)
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 1000),
            torch.nn.GELU(),
            torch.nn.Linear(1000, 333),
            torch.nn.GELU(),
            torch.nn.Linear(333, 256),
        ).to(device='cuda', dtype=torch.bfloat16)
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, grad_reduce_in_fp32=False
        )
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )
        config = OptimizerConfig(
            optimizer='adam',
            lr=1e-3,
            weight_decay=0.1,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_eps=1e-5,
            bf16=True,
            clip_grad=1.0,
            use_distributed_optimizer=True,
            use_precision_aware_optimizer=True,
            store_param_remainders=True,
            main_params_dtype=torch.float32,
            main_grads_dtype=torch.bfloat16,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
        )
        return model, get_megatron_optimizer(config, [model])

    def _run(self, monkeypatch, flag, before_step=None):
        """Four optimizer steps (alternately clipped and not) with MCORE_FAST_OPTIM_STEP=flag;
        returns the grad norms, the model params and the optimizer states."""
        monkeypatch.setenv("MCORE_FAST_OPTIM_STEP", flag)
        model, optim = self._build()
        gen = torch.Generator(device='cuda').manual_seed(11 + torch.distributed.get_rank())
        norms = []
        for it in range(4):
            model.zero_grad_buffer()
            optim.zero_grad()
            x = torch.randn(64, 256, generator=gen, device='cuda').bfloat16()
            loss = (model(x).float() ** 2).sum() * (10.0 if it % 2 == 0 else 1e-4)
            loss.backward()
            model.finish_grad_sync()
            if before_step is not None:
                before_step(it)
            ok, grad_norm, _ = optim.step()
            assert ok
            norms.append(torch.as_tensor(grad_norm).float().reshape(1))
        params = [p.detach().clone() for p in model.parameters()]
        states = []
        for o in optim.chained_optimizers:
            for group in o.optimizer.param_groups:
                for p in group["params"]:
                    st = o.optimizer.state[p]
                    states += [st["exp_avg"], st["exp_avg_sq"], st["master_param"]]
        return norms, params, [s.clone() for s in states]

    @staticmethod
    def _assert_same_runs(run0, run1):
        (n0, p0, s0), (n1, p1, s1) = run0, run1
        assert all(_same(a, b) for a, b in zip(n0, n1)), (n0, n1)
        assert len(p0) == len(p1) and all(_same(a, b) for a, b in zip(p0, p1))
        assert len(s0) == len(s1) and all(_same(a, b) for a, b in zip(s0, s1))

    @pytest.mark.parametrize("fuse_clip", ["1", "0"])
    def test_step_bitwise(self, monkeypatch, fuse_clip):
        monkeypatch.setenv("MCORE_FAST_OPTIM_STEP_SEPARATE_CLIP", "0" if fuse_clip == "1" else "1")
        calls = []
        real_fused_adam_step = fos.fused_adam_step

        def spy(adam, grad_scale=None, **kwargs):
            ok = real_fused_adam_step(adam, grad_scale, **kwargs)
            calls.append((ok, grad_scale is not None))
            return ok

        monkeypatch.setattr(fos, "fused_adam_step", spy)
        runs = {flag: self._run(monkeypatch, flag) for flag in ("0", "1")}
        assert any(ok for ok, _ in calls), "fast Adam path never ran"
        assert any(ok and scaled for ok, scaled in calls) == (fuse_clip == "1")
        self._assert_same_runs(runs["0"], runs["1"])

    def test_deferred_clip_with_refused_fast_adam(self, monkeypatch):
        """clip_grad_norm defers the clip scale (fused clip on), then the fast Adam refuses the
        step (a parameter it does not handle): the step must fall back to scaling the grads
        and TE's FusedAdam.step(), clipping exactly once. Steps 0 and 2 (clip active) are
        refused, steps 1 and 3 take the fast path, so the state also crosses both paths."""
        monkeypatch.setenv("MCORE_FAST_OPTIM_STEP_SEPARATE_CLIP", "0")
        current = {"it": None}
        calls = []
        real_adam_param_ok = fos._adam_param_ok
        real_fused_adam_step = fos.fused_adam_step

        def adam_param_ok(adam, p):
            # As for a param, grad or state that is not a flat bf16 / fp32 / int16 tensor.
            refuse = current["it"] is not None and current["it"] % 2 == 0
            return False if refuse else real_adam_param_ok(adam, p)

        def spy(adam, grad_scale=None, **kwargs):
            ok = real_fused_adam_step(adam, grad_scale, **kwargs)
            calls.append((current["it"], ok, grad_scale is not None))
            return ok

        monkeypatch.setattr(fos, "_adam_param_ok", adam_param_ok)
        monkeypatch.setattr(fos, "fused_adam_step", spy)
        run0 = self._run(monkeypatch, "0")
        assert not calls, "flag off must not call the fast Adam"
        run1 = self._run(monkeypatch, "1", lambda it: current.update(it=it))
        # Each step deferred its clip coefficient; refused on steps 0 and 2, fast on 1 and 3.
        assert {it for it, _, _ in calls} == {0, 1, 2, 3}, calls
        assert all(scaled and ok == (it % 2 == 1) for it, ok, scaled in calls), calls
        # Clipping is active on the refused steps, so a dropped or doubled scale would show.
        assert all(run0[0][it].item() > 1.0 for it in (0, 2)), run0[0]
        self._assert_same_runs(run0, run1)

    @pytest.mark.parametrize("fast", ["1", "0"])
    def test_weight_amax_from_step(self, monkeypatch, fast):
        """MCORE_OPTIM_WEIGHT_AMAX=1 leaves the step bitwise unchanged, and after every step each
        weight's cached amax is exactly max |w| of the gathered updated weight, whether the fast
        Adam kernel (fast=1) or the torch fallback (fast=0) computed the shard maxima."""
        from megatron.core.optimizer import param_amax

        monkeypatch.setattr(param_amax, "_REGISTRY", {})
        monkeypatch.setattr(param_amax, "_SETS", [])
        monkeypatch.setenv("MCORE_FAST_OPTIM_STEP", fast)
        runs = {}
        for wamax in (False, True):
            monkeypatch.setenv("MCORE_OPTIM_WEIGHT_AMAX", "1" if wamax else "0")
            model, optim = self._build()
            opts = getattr(optim, "chained_optimizers", None) or [optim]
            sets = [o._param_amax for o in opts if getattr(o, "_param_amax", None) is not None]
            assert bool(sets) == wamax
            weights = [p for p in model.parameters() if p.dim() == 2]
            assert all(param_amax.lookup(p) is None for p in weights)
            gen = torch.Generator(device='cuda').manual_seed(11 + torch.distributed.get_rank())
            for it in range(4):
                model.zero_grad_buffer()
                optim.zero_grad()
                x = torch.randn(64, 256, generator=gen, device='cuda').bfloat16()
                loss = (model(x).float() ** 2).sum() * (10.0 if it % 2 == 0 else 1e-4)
                loss.backward()
                model.finish_grad_sync()
                ok, _, _ = optim.step()
                assert ok
                if not wamax:
                    continue
                assert all(s.ready and s.steps == it + 1 for s in sets)
                for p in weights:
                    amax = param_amax.lookup(p)
                    assert amax is not None
                    ref = p.detach().float().abs().amax().reshape(1)
                    assert _same(amax, ref), (tuple(p.shape), amax.item(), ref.item())
            params = [p.detach().clone() for p in model.parameters()]
            states = []
            for o in opts:
                for group in o.optimizer.param_groups:
                    for p in group["params"]:
                        st = o.optimizer.state[p]
                        states += [st["exp_avg"], st["exp_avg_sq"], st["master_param"]]
            runs[wamax] = (params, [s.clone() for s in states])
        (p0, s0), (p1, s1) = runs[False], runs[True]
        assert all(_same(a, b) for a, b in zip(p0, p1))
        assert len(s0) == len(s1) and all(_same(a, b) for a, b in zip(s0, s1))
