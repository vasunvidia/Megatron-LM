# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MCORE_NVFP4_PARAM_GATHER: the NVFP4 weights Transformer Engine gets from the gathered NVFP4
chunks are byte-identical to quantizing the full, current bf16 weights, and the small bf16 params
of the NVFP4 buckets (sideband) are current on every rank, after every optimizer step."""

import pytest
import torch

tex = pytest.importorskip("transformer_engine_torch")
pytest.importorskip("transformer_engine.pytorch")

from megatron.core.distributed import nvfp4_param_gather as npg  # noqa: E402
from megatron.core.optimizer import param_amax  # noqa: E402
from megatron.core.utils import ensure_params_ready  # noqa: E402
from tests.unit_tests.test_utilities import Utils  # noqa: E402

pytestmark = pytest.mark.skipif(
    not npg.HAVE_TE_NVFP4_SHARD or not torch.cuda.is_available(),
    reason="needs Transformer Engine with nvfp4_2d_shard_*",
)


def _nvfp4_supported() -> bool:
    import transformer_engine.pytorch as te

    return te.is_nvfp4_available() and torch.cuda.get_device_capability()[0] in (10, 11)


class _Layer(torch.nn.Module):
    """Weights named as in a GPT layer (NVFP4 linear weights) and a norm weight."""

    def __init__(self):
        super().__init__()
        self.linear_qkv = torch.nn.Linear(256, 384, bias=False)
        self.norm = torch.nn.Parameter(torch.ones(384) + 0.01 * torch.randn(384))
        self.linear_fc1 = torch.nn.Linear(384, 640, bias=False)
        self.linear_fc2 = torch.nn.Linear(640, 256, bias=False)

    def forward(self, x):
        h = self.linear_qkv(x) * self.norm
        return self.linear_fc2(torch.nn.functional.gelu(self.linear_fc1(h)))


def _quantizer(swizzled: bool):
    from transformer_engine.pytorch import DType, NVFP4Quantizer

    q = NVFP4Quantizer(
        fp4_dtype=DType.kFloat4E2M1,
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=False,
        with_post_rht_amax=False,
        with_2d_quantization=True,
    )
    q.optimize_for_gemm = swizzled
    return q


def _buffers(t):
    names = ("_rowwise_data", "_rowwise_scale_inv", "_amax_rowwise")
    names += ("_columnwise_data", "_columnwise_scale_inv", "_amax_columnwise")
    return {n: getattr(t, n) for n in names}


class TestNVFP4ParamGather:
    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @staticmethod
    def _build(overlap: bool):
        from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from megatron.core.transformer import TransformerConfig

        torch.manual_seed(5)
        model = _Layer().to(device="cuda", dtype=torch.bfloat16)
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            grad_reduce_in_fp32=False,
            overlap_param_gather=overlap,
            overlap_grad_reduce=overlap,
        )
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )
        config = OptimizerConfig(
            optimizer="adam",
            lr=1e-2,
            weight_decay=0.1,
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

    @staticmethod
    def _full_buckets(model):
        """The current full bf16 buckets: all-gather of every rank's (updated) own shard."""
        group = None  # data parallel over the world (TP = PP = CP = 1)
        full = {}
        for buffer in model.buffers:
            for bucket in buffer.buckets:
                pd = bucket.param_data
                dp = torch.distributed.get_world_size(group)
                rank = torch.distributed.get_rank(group)
                shard = pd.numel() // dp
                out = torch.empty_like(pd)
                torch.distributed.all_gather_into_tensor(
                    out, pd[rank * shard : (rank + 1) * shard].contiguous(), group=group
                )
                full[id(bucket)] = out
        return full

    @pytest.mark.parametrize("overlap", [False, True], ids=["sync", "overlap"])
    @pytest.mark.parametrize("fast_step", ["1", "0"], ids=["fast_step", "te_step"])
    @pytest.mark.parametrize("swizzled", [False, True], ids=["compact", "swizzled"])
    @pytest.mark.parametrize("after_load", [False, True], ids=["fresh", "after_load"])
    def test_gathered_weights_match_quantized_full_weights(
        self, monkeypatch, overlap, fast_step, swizzled, after_load
    ):
        if not _nvfp4_supported():
            pytest.skip("NVFP4 2D quantization kernels need compute capability 10.x or 11.x")
        from transformer_engine.pytorch.tensor import nvfp4_tensor

        monkeypatch.setattr(param_amax, "_REGISTRY", {})
        monkeypatch.setattr(param_amax, "_SETS", [])
        monkeypatch.setattr(npg, "_WEIGHTS", {})
        monkeypatch.setattr(npg, "_STATES", [])
        monkeypatch.setattr(nvfp4_tensor, "_NVFP4_TENSOR_PRODUCERS", [])
        monkeypatch.setenv("MCORE_FAST_OPTIM_STEP", fast_step)
        monkeypatch.setenv("MCORE_OPTIM_WEIGHT_AMAX", "1")
        monkeypatch.setenv("MCORE_NVFP4_PARAM_GATHER", "1")
        model, optim = self._build(overlap)
        if after_load:
            # A checkpoint resume refreshes the amax cache from the loaded params before the
            # gather is enabled.
            param_amax.refresh_all()
        assert npg.enable_nvfp4_param_gather([model], optim)
        weights = [model.module.linear_qkv.weight, model.module.linear_fc1.weight]
        weights.append(model.module.linear_fc2.weight)
        assert all(npg.lookup(w) is not None for w in weights)
        bucket_of = {}
        for buffer in model.buffers:
            for bucket in buffer.buckets:
                assert getattr(bucket, "param_gather_hook", None) is not None
                for p in bucket.params_list:
                    bucket_of[p] = bucket
        quantizer = _quantizer(swizzled)
        gen = torch.Generator(device="cuda").manual_seed(3 + torch.distributed.get_rank())
        for it in range(4):
            model.zero_grad_buffer()
            optim.zero_grad()
            # The expansion (Transformer Engine producer) of every gathered weight
            got = {w: _buffers(quantizer(w)) for w in weights}
            full = self._full_buckets(model)
            for w, bufs in got.items():
                bucket = bucket_of[w]
                start, end = bucket.param_to_index[w]
                ref_w = full[id(bucket)][start:end].view(w.shape).clone()
                assert npg.lookup(ref_w) is None
                ref = _buffers(quantizer(ref_w))
                for n, t in ref.items():
                    assert torch.equal(t.view(torch.uint8), bufs[n].view(torch.uint8)), (it, n)
            norm = model.module.norm
            start, end = bucket_of[norm].param_to_index[norm]
            assert torch.equal(norm.detach().view(-1), full[id(bucket_of[norm])][start:end]), it
            x = torch.randn(32, 256, generator=gen, device="cuda").bfloat16()
            (model(x).float() ** 2).mean().backward()
            model.finish_grad_sync()
            ok, _, _ = optim.step()
            assert ok
            if overlap:
                # As a forward pre-hook: wait for the bucket's gather (the producer of the next
                # iteration waits for the weights itself, the norm weight needs it).
                ensure_params_ready([norm])

    def test_reserve_extra_after_load_refresh(self, monkeypatch):
        """A checkpoint resume refreshes the amax cache before the gather reserves its extra
        slots: the reserve succeeds, and the resized (empty) cache is not used before the first
        optimizer step fills it."""
        monkeypatch.setattr(param_amax, "_REGISTRY", {})
        monkeypatch.setattr(param_amax, "_SETS", [])
        w = torch.randn(64, 32, device="cuda").bfloat16()
        aset = param_amax.ParamAmaxSet([w], [(w, w)], group=None)
        aset.refresh()
        assert aset.ready and param_amax.lookup(w) is not None
        assert aset.reserve_extra(3) == 1
        assert aset.buf.numel() == 4
        assert not aset.ready and param_amax.lookup(w) is None
        aset.begin_step()
        aset.finish_step()
        assert aset.ready and aset.steps == 1
        amax = (w.float().abs().amax()).view(1)
        assert torch.equal(param_amax.lookup(w), amax)
        with pytest.raises(AssertionError, match="after the first optimizer step"):
            aset.reserve_extra(1)

    def test_disabled_is_noop(self, monkeypatch):
        monkeypatch.delenv("MCORE_NVFP4_PARAM_GATHER", raising=False)
        assert not npg.enable_nvfp4_param_gather([], None)

    def test_needs_weight_amax(self, monkeypatch):
        monkeypatch.setattr(npg, "_STATES", [])
        monkeypatch.setenv("MCORE_NVFP4_PARAM_GATHER", "1")
        monkeypatch.setenv("MCORE_OPTIM_WEIGHT_AMAX", "0")
        with pytest.raises(RuntimeError, match="MCORE_OPTIM_WEIGHT_AMAX"):
            npg.enable_nvfp4_param_gather([], None)
