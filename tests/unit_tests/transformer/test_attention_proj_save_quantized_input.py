# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""attention_proj_save_quantized_input: the attention output projection (linear_proj) keeps
Transformer Engine's default of saving its quantized column-wise input for the wgrad GEMM (written
by the forward's cast together with the row-wise copy) instead of the high-precision input that
Megatron otherwise asks it to keep (set_save_original_input under fp8 non-delayed / fp4).

Checks: config default and wiring; linear_proj forward / dgrad / main_grad (wgrad accumulated
into main_grad, as with gradient_accumulation_fusion) bitwise between the two modes under NVFP4
(RHT + stochastic rounding as the recipe default, and with SR / RHT off) and MXFP8, eagerly and
under CUDA graph capture; the saved tensors and the activation memory of both modes; a whole
SelfAttention layer (flag on vs off, same weights) bitwise under NVFP4."""

import os

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

if HAVE_TE:
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as te_recipe
    from transformer_engine.pytorch.fp8 import check_fp8_support, check_mxfp8_support

    try:
        from transformer_engine.pytorch.fp8 import check_nvfp4_support
    except ImportError:  # pragma: no cover
        check_nvfp4_support = None
    mxfp8_available, reason_mxfp8 = check_mxfp8_support()
    if check_nvfp4_support is not None:
        nvfp4_available, reason_nvfp4 = check_nvfp4_support()
    else:  # pragma: no cover
        nvfp4_available, reason_nvfp4 = False, "TE without NVFP4"
else:
    mxfp8_available = nvfp4_available = False
    reason_mxfp8 = reason_nvfp4 = "Transformer Engine is not installed"

# GPT-OSS attention shapes: 64 query heads x 64 = 4096 -> hidden 2880.
HEADS, KV_GROUPS, KV_CH, HIDDEN = 64, 8, 64, 2880
PROJ_IN = HEADS * KV_CH


def _config(**overrides):
    kwargs = dict(
        num_layers=2,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_query_groups=KV_GROUPS,
        kv_channels=KV_CH,
        ffn_hidden_size=HIDDEN,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=True,
        gradient_accumulation_fusion=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _fp4(**overrides):
    return _config(fp4="e2m1", fp4_recipe="nvfp4", **overrides)


def _mxfp8(**overrides):
    return _config(fp8="e4m3", fp8_recipe="mxfp8", **overrides)


def test_default_off():
    assert _config().attention_proj_save_quantized_input is False
    assert _fp4(attention_proj_save_quantized_input=True).attention_proj_save_quantized_input


def _recipe(name):
    if name == "mxfp8":
        return te_recipe.MXFP8BlockScaling()
    kw = {}
    if "no_sr" in name:
        kw["disable_stochastic_rounding"] = True
    if "no_rht" in name:
        kw["disable_rht"] = True
    return te_recipe.NVFP4BlockScaling(**kw)


def _need(name):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if name == "mxfp8" and not mxfp8_available:
        pytest.skip(reason_mxfp8)
    if name.startswith("nvfp4") and not nvfp4_available:
        pytest.skip(reason_nvfp4)


def _cfg_for(name, flag):
    return (_mxfp8 if name == "mxfp8" else _fp4)(attention_proj_save_quantized_input=flag)


def _xfail_fast_math_no_rht(request, name):
    """NVFP4 without RHT under NVTE_USE_FAST_MATH=1: TE's fused row-wise + column-wise 1D cast
    writes column-wise FP4 data that differs (in ~0.8 % of the bytes; same amax and scales) from
    the column-wise-only cast, so the two modes are not bitwise there. With RHT (the recipe
    default) or without fast math both casts agree."""
    if "no_rht" in name and os.getenv("NVTE_USE_FAST_MATH", "0") == "1":
        request.applymarker(
            pytest.mark.xfail(strict=True, reason="TE fast-math 1D NVFP4 row+col cast")
        )


RECIPES = ["nvfp4", "nvfp4_no_sr", "nvfp4_no_rht", "nvfp4_no_rht_no_sr", "mxfp8"]


@pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is not installed")
class TestAttentionProjSaveQuantizedInput:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _attention(self, config, seed=1234):
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.attention import SelfAttention

        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        spec = get_gpt_layer_with_transformer_engine_spec().submodules.self_attention
        attn = SelfAttention(
            config, spec.submodules, layer_number=1, attn_mask_type=AttnMaskType.causal
        ).cuda()
        for p in attn.parameters():
            p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
            p.grad_added_to_main_grad = False
        return attn

    @pytest.mark.parametrize("name", RECIPES)
    def test_flag_wiring(self, name):
        _need(name)
        assert self._attention(_cfg_for(name, False)).linear_proj.save_original_input is True
        assert self._attention(_cfg_for(name, True)).linear_proj.save_original_input is False

    def test_bf16_unaffected(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        attn = self._attention(_config(attention_proj_save_quantized_input=True))
        assert (
            attn.linear_proj.save_original_input is False
        )  # TE default, never set without fp8/fp4

    # ---------------------------------------------------------------- linear_proj level
    @staticmethod
    def _proj_step(proj, x, dy, recipe, seed):
        torch.cuda.manual_seed(seed)  # stochastic rounding of the grads draws from the RNG
        x = x.detach().requires_grad_(True)
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            out, bias = proj(x)
        out.backward(dy)
        return out.detach().clone(), x.grad.detach().clone()

    def _run_proj(self, proj, save_quantized, recipe, xs, dys, seed=7):
        proj.save_original_input = not save_quantized
        proj.weight.main_grad.zero_()
        if proj.bias is not None:
            proj.bias.grad = None
        outs, dxs, mgs = [], [], []
        for i, (x, dy) in enumerate(zip(xs, dys)):
            o, dx = self._proj_step(proj, x, dy, recipe, seed + i)
            outs.append(o)
            dxs.append(dx)
            mgs.append(proj.weight.main_grad.clone())
        bgrad = None if proj.bias is None or proj.bias.grad is None else proj.bias.grad.clone()
        return outs, dxs, mgs, bgrad

    @staticmethod
    def _inputs(n=3, s=1024, b=2, seed=11):
        g = torch.Generator(device="cuda").manual_seed(seed)
        xs = [torch.randn(s, b, PROJ_IN, device="cuda", generator=g).bfloat16() for _ in range(n)]
        dys = [torch.randn(s, b, HIDDEN, device="cuda", generator=g).bfloat16() for _ in range(n)]
        return xs, dys

    @pytest.mark.parametrize("name", RECIPES)
    def test_proj_bitwise_eager(self, name, request):
        _need(name)
        _xfail_fast_math_no_rht(request, name)
        attn = self._attention(_cfg_for(name, True))
        proj, recipe = attn.linear_proj, _recipe(name)
        xs, dys = self._inputs()
        ref = self._run_proj(proj, False, recipe, xs, dys)  # BF16 input saved, backward re-cast
        new = self._run_proj(proj, True, recipe, xs, dys)  # quantized column-wise input saved
        rep = self._run_proj(proj, True, recipe, xs, dys)
        for a, b, what in zip(ref[:3], new[:3], ("out", "dgrad", "main_grad")):
            for i, (ta, tb) in enumerate(zip(a, b)):
                assert torch.equal(ta, tb), f"{name} {what} step {i} differs"
        for a, b in zip(new[2], rep[2]):
            assert torch.equal(a, b), f"{name} new mode not run-to-run deterministic"
        assert (ref[3] is None) == (new[3] is None)
        if ref[3] is not None:
            assert torch.equal(ref[3], new[3])
        assert any(m.abs().sum() > 0 for m in new[2])
        print(f"PROJQ_BITWISE {name} steps={len(xs)} out/dgrad/main_grad/bias_grad bitwise=True")

    @pytest.mark.parametrize("name", RECIPES)
    def test_input_cast_both_usages_vs_columnwise_only(self, name, request):
        """The column-wise input copy the forward's cast writes (row-wise + column-wise in one
        call) equals what the backward's column-wise-only re-cast of the BF16 input produces."""
        _need(name)
        _xfail_fast_math_no_rht(request, name)
        attn = self._attention(_cfg_for(name, True))
        proj, recipe = attn.linear_proj, _recipe(name)
        xs, dys = self._inputs(n=1)
        self._proj_step(proj, xs[0], dys[0], recipe, 1)  # materialises the recipe's quantizers
        q = proj.quantizers["scaling_fwd"][0]
        x2d = xs[0].reshape(-1, PROJ_IN)
        q.set_usage(rowwise=True, columnwise=True)
        both = q(x2d)
        q.set_usage(rowwise=False, columnwise=True)
        col = q(x2d)
        q.set_usage(rowwise=True, columnwise=True)
        diffs = []
        names = [
            k for k, v in vars(col).items() if "columnwise" in k and isinstance(v, torch.Tensor)
        ]
        assert names, f"no column-wise buffers on {type(col).__name__}"
        for k in names:
            a, b = getattr(both, k), getattr(col, k)
            if a is None or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                d = None if a is None else int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                diffs.append(f"{k}: {d} bytes differ of {b.numel() * b.element_size()}")
        extra = ""
        if hasattr(both, "_amax_rowwise") and both._amax_rowwise is not None:
            extra = (
                f" amax_row={both._amax_rowwise.item():.6e}"
                f" amax_col(both)={getattr(both, '_amax_columnwise').item():.6e}"
                f" amax_col(col-only)={getattr(col, '_amax_columnwise').item():.6e}"
            )
        print(
            f"PROJQ_CAST {name} {type(q).__name__} rht={getattr(q, 'with_rht', None)} "
            f"sr={getattr(q, 'stochastic_rounding', None)} buffers={names} "
            f"identical={not diffs} {diffs}{extra}"
        )
        assert not diffs, f"{name}: {diffs}"

    @pytest.mark.parametrize("name", ["nvfp4", "nvfp4_no_sr", "mxfp8"])
    def test_proj_bitwise_cuda_graph(self, name):
        _need(name)
        attn = self._attention(_cfg_for(name, True))
        proj, recipe = attn.linear_proj, _recipe(name)
        xs, dys = self._inputs(n=1)
        results = {}
        for save_quantized in (False, True):
            proj.save_original_input = not save_quantized
            sx = xs[0].clone().requires_grad_(True)
            sdy = dys[0].clone()
            proj.weight.main_grad.zero_()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    sx.grad = None
                    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                        o, _ = proj(sx)
                    o.backward(sdy)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            sx.grad = None
            with torch.cuda.graph(graph):
                with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                    so, _ = proj(sx)
                so.backward(sdy)
            outs = []
            for seed in (3, 4):
                proj.weight.main_grad.zero_()
                torch.cuda.manual_seed(seed)
                graph.replay()
                torch.cuda.synchronize()
                outs.append((so.clone(), sx.grad.clone(), proj.weight.main_grad.clone()))
            # eager reference with the same mode
            proj.weight.main_grad.zero_()
            eo, edx = self._proj_step(proj, xs[0], dys[0], recipe, 3)
            results[save_quantized] = (outs, (eo, edx, proj.weight.main_grad.clone()))
            del graph
        for save_quantized, (outs, eager) in results.items():
            # graph replay vs eager of the same mode: SR draws may differ between replay and
            # eager (graph-safe philox offsets), so only the forward is compared without SR.
            assert torch.equal(outs[0][0], eager[0])
            if name != "nvfp4":
                assert torch.equal(outs[0][1], eager[1]) and torch.equal(outs[0][2], eager[2])
        o0, o1 = results[False][0][0], results[True][0][0]
        for a, b, what in zip(o0, o1, ("out", "dgrad", "main_grad")):
            assert torch.equal(a, b), f"{name} graph replay {what} differs between modes"
        print(f"PROJQ_GRAPH {name} replay bitwise across modes=True")

    # ---------------------------------------------------------------- saved tensors / memory
    @pytest.mark.parametrize("name", ["nvfp4", "mxfp8"])
    def test_saved_tensors_and_memory(self, name):
        _need(name)
        attn = self._attention(_cfg_for(name, True))
        proj, recipe = attn.linear_proj, _recipe(name)
        s, b = 4096, 2
        x = torch.randn(s, b, PROJ_IN, device="cuda").bfloat16().requires_grad_(True)
        report = {}
        for save_quantized in (False, True):  # warm-up: one-time TE allocations (workspaces, RHT)
            proj.save_original_input = not save_quantized
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                out, _ = proj(x)
            out.backward(torch.ones_like(out))
            x.grad = None
            del out
        for save_quantized in (False, True):
            proj.save_original_input = not save_quantized
            packed = []

            def pack(t):
                packed.append(t)
                return t

            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                    out, _ = proj(x)
            torch.cuda.synchronize()
            # x stays alive outside (the attention backward keeps it), out is the layer output
            delta = torch.cuda.memory_allocated() - before - out.numel() * out.element_size()
            saves_x = any(t.data_ptr() == x.data_ptr() for t in packed if t.numel() > 0)
            n = x.numel()
            fp4 = [t for t in packed if t.dtype == torch.uint8 and t.numel() * 2 == n]
            fp8 = [t for t in packed if t.element_size() == 1 and t.numel() == n]
            report[save_quantized] = (delta, saves_x, bool(fp4), bool(fp8))
            out.backward(torch.ones_like(out))
            x.grad = None
            del out, packed
        off, on = report[False], report[True]
        assert off[1] and not off[2] and not off[3], f"{name}: base mode should save the BF16 input"
        assert not on[1], f"{name}: new mode still saves the BF16 input"
        assert on[2] if name == "nvfp4" else on[3], f"{name}: no quantized input copy saved"
        expect = (n // 2 + n // 16) if name == "nvfp4" else (n + n // 32)
        print(
            f"PROJQ_MEM {name} M={s * b} K={PROJ_IN}: extra activation bytes per linear_proj "
            f"base={off[0]} new={on[0]} (+{(on[0] - off[0]) / 2**20:.1f} MiB; quantized column-wise "
            f"data+scales ~{expect / 2**20:.1f} MiB)"
        )
        assert on[0] - off[0] >= expect * 0.9

    # ---------------------------------------------------------------- whole attention layer
    @pytest.mark.parametrize("name", ["nvfp4", "mxfp8"])
    def test_self_attention_layer_bitwise(self, name):
        _need(name)
        recipe = _recipe(name)
        s, b = 512, 2
        g = torch.Generator(device="cuda").manual_seed(5)
        h = torch.randn(s, b, HIDDEN, device="cuda", generator=g).bfloat16()
        dy = torch.randn(s, b, HIDDEN, device="cuda", generator=g).bfloat16()

        def run(flag):
            attn = self._attention(_cfg_for(name, flag), seed=99)
            assert attn.linear_proj.save_original_input is (not flag)
            torch.cuda.manual_seed(17)
            x = h.clone().requires_grad_(True)
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                out, bias = attn(x, attention_mask=None)
            (out + bias).backward(dy)
            t = {"out": out.detach(), "dx": x.grad.detach()}
            for k, p in attn.named_parameters():
                t[f"main_grad.{k}"] = p.main_grad.clone()
                if k.endswith("bias"):  # weights accumulate into main_grad (.grad = TE placeholder)
                    t[f"grad.{k}"] = p.grad.clone()
            return t

        # base twice (flag off): a tensor that is not reproducible run to run in the base is
        # reported, not compared (it cannot be attributed to the flag).
        base, base2, new = run(False), run(True), None
        base2, new = run(False), base2
        assert base.keys() == new.keys() == base2.keys()
        nondet = [k for k in base if not torch.equal(base[k], base2[k])]
        for k in base:
            if k in nondet:
                continue
            assert torch.equal(base[k], new[k]), f"{name} {k} differs flag on vs off"
        # linear_proj's own tensors and the layer output / input grad must be reproducible
        assert not [k for k in nondet if "linear_proj" in k or k in ("out", "dx")], nondet
        print(
            f"PROJQ_LAYER {name} SelfAttention flag on vs off: {len(base) - len(nondet)}/{len(base)} "
            f"tensors compared, all bitwise; not reproducible in the base itself (skipped): {nondet}"
        )
