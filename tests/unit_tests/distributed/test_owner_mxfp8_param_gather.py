# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DistributedDataParallelConfig.owner_mxfp8_param_gather.

Each rank quantizes only its shard of the BF16 weights and the param all-gather moves MXFP8 data
and E8M0 scales. After every optimizer step, the MXFP8 bytes and scales of every converted weight
must equal what a rank gets today by quantizing the full (all-gathered) BF16 weight itself:
``tex.quantize`` for a plain weight (TE Linear's forward cast) and ``tex.group_quantize`` for a
single grouped expert weight (the fused grouped MLP's weight cast), bitwise, for shard boundaries
anywhere in a weight (mid-row, mid-32-row band, mid-128-row tile) and for inputs with -0.0, zero
blocks and mixed exponents. The BF16 params, main params and grad norms must equal the run
without the flag, and the plain weight's forward/backward output must be bitwise identical.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    HAVE_TE = True
except ImportError:
    HAVE_TE = False

pytestmark = pytest.mark.skipif(not HAVE_TE, reason="Transformer Engine is required")

COLS = 320  # not a multiple of 128: padded scale columns
DENSE_ROWS = 1152
EXPERTS = 4
EXPERT_ROWS = 480  # not a multiple of 128: member boundaries fall inside 128-row tiles
# (tex.group_quantize needs the stacked row count, 4 x 480, to be a multiple of 128)
PATTERNS = ("proj.weight", "experts.weight")


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(COLS, dtype=torch.bfloat16)
        self.proj = te.Linear(COLS, DENSE_ROWS, bias=True, params_dtype=torch.bfloat16)
        self.experts = te.ops.GroupedLinear(
            EXPERTS, COLS, EXPERT_ROWS, bias=True, dtype=torch.bfloat16, single_grouped_weight=True
        )
        # A BF16 param of more than 2**20 elements (the flat-kernel path of the planes).
        self.big = torch.nn.Parameter(torch.zeros((1 << 20) + 37, dtype=torch.bfloat16))


def _special_values(rows, cols, generator):
    """N(0, 0.02^2), 32x32 tiles scaled by 2^U(-24, 24), plus -0.0 rows, zero blocks and bands,
    exact powers of two and single non-zeros."""
    w = torch.randn(rows, cols, generator=generator, device="cuda") * 0.02
    scale = torch.exp2(
        torch.randint(-24, 25, (rows // 32, cols // 32), generator=generator, device="cuda")
    ).float()
    w = w * scale.repeat_interleave(32, 0).repeat_interleave(32, 1)
    w[3] = -0.0
    w[5, :32] = 0.0
    w[64:96, 7] = 0.0
    w[9, 33] = 2.0**-3
    w[40:72, 1] = 0.0
    w[40, 1] = -1e-3
    return w.bfloat16()


def _build(owner, bucket_size, flat_adam, cuda_graph=False, overlap=False):
    torch.manual_seed(1234)
    net = _Net().cuda()
    generator = torch.Generator(device="cuda").manual_seed(77)
    with torch.no_grad():
        net.proj.weight.copy_(_special_values(DENSE_ROWS, COLS, generator))
        net.experts.weight.rowwise_data.copy_(
            _special_values(EXPERTS * EXPERT_ROWS, COLS, generator).view(-1)
        )
        net.big.copy_(torch.randn(net.big.shape, generator=generator, device="cuda"))
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        bucket_size=bucket_size,
        overlap_grad_reduce=bucket_size is not None,
        overlap_param_gather=overlap,
        owner_mxfp8_param_gather=owner,
        owner_mxfp8_param_name_patterns=PATTERNS,
        owner_mxfp8_quantize_cuda_graph=cuda_graph,
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, net
    )
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-2,
            weight_decay=0.1,
            bf16=True,
            use_distributed_optimizer=True,
            clip_grad=1.0,
            use_flat_bucket_adam=flat_adam,
        ),
        [model],
    )
    return model, optimizer


def _dist_optimizers(optimizer):
    optimizers = getattr(optimizer, "chained_optimizers", [optimizer])
    assert all(isinstance(o, DistributedOptimizer) for o in optimizers)
    return optimizers


def _step(model, optimizer, step):
    generator = torch.Generator(device="cuda").manual_seed(1000 * step + Utils.rank)
    model.zero_grad_buffer()
    optimizer.zero_grad()
    for param in model.module.parameters():
        grad = torch.randn(param.main_grad.shape, generator=generator, device="cuda")
        param.main_grad.copy_(grad * (100.0 if step == 0 else 1e-3))
    model.finish_grad_sync()
    ok, grad_norm, _ = optimizer.step()
    assert ok
    if model.ddp_config.overlap_param_gather:
        # What the forward pre-hooks do: dispatch the asynchronous param all-gathers, then
        # finish every bucket group (wait, then _post_param_sync).
        model.start_param_sync()
        for bucket_group in model.bucket_groups + model.expert_parallel_bucket_groups:
            bucket_group.finish_param_sync(skip_next_bucket_dispatch=True)
    return float(grad_norm)


def _reference_quantize(name, ref_param):
    quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = False
    if name == "experts.weight":
        out = tex.group_quantize(
            ref_param.rowwise_data.view(EXPERTS * EXPERT_ROWS, COLS), quantizer, EXPERTS, None
        )
        return (
            out.rowwise_data.view(-1),
            out.columnwise_data.view(-1),
            out.scale_inv.view(-1),
            out.columnwise_scale_inv.view(-1),
        )
    out = tex.quantize(ref_param.detach(), quantizer)
    return (
        out._rowwise_data.view(-1),
        out._columnwise_data.view(-1),
        out._rowwise_scale_inv,
        out._columnwise_scale_inv,
    )


def _owner_storage(name, param):
    if name == "experts.weight":
        return (
            param.rowwise_data.view(-1),
            param.columnwise_data.view(-1),
            param.scale_inv.view(-1),
            param.columnwise_scale_inv.view(-1),
        )
    return (
        param._rowwise_data.view(-1),
        param._columnwise_data.view(-1),
        param._rowwise_scale_inv,
        param._columnwise_scale_inv,
    )


def _assert_mxfp8_matches(ref_model, model):
    ref_params = dict(ref_model.module.named_parameters())
    for name in ("proj.weight", "experts.weight"):
        rows = DENSE_ROWS if name == "proj.weight" else EXPERTS * EXPERT_ROWS
        ref = _reference_quantize(name, ref_params[name])
        got = _owner_storage(name, dict(model.module.named_parameters())[name])
        for what, r, g in zip(("rowwise data", "columnwise data"), ref[:2], got[:2]):
            assert torch.equal(r, g), f"{name} {what}: {(r != g).sum().item()} bytes differ"
        # Valid scale regions (tex.quantize leaves the scale padding uninitialized).
        pk = (COLS // 32 + 3) // 4 * 4
        pm = (COLS + 127) // 128 * 128
        r_rows = ref[2].reshape(-1, pk)[:rows, : COLS // 32]
        g_rows = got[2].reshape(-1, pk)[:rows, : COLS // 32]
        r_cols = ref[3].reshape(-1, pm)[: rows // 32, :COLS]
        g_cols = got[3].reshape(-1, pm)[: rows // 32, :COLS]
        if name == "experts.weight":
            # group_quantize zeroes the scale padding; so does the owner path (same layout).
            assert ref[2].numel() == got[2].numel() and ref[3].numel() == got[3].numel()
            assert torch.equal(ref[2], got[2]), "experts.weight scale buffer (incl. padding)"
            assert torch.equal(ref[3], got[3]), "experts.weight colwise scale buffer"
        assert torch.equal(r_rows, g_rows), f"{name} rowwise scales"
        assert torch.equal(r_cols, g_cols), f"{name} columnwise scales"


def _bits(tensor):
    return tensor.detach().view({4: torch.int32, 2: torch.int16}[tensor.element_size()])


def _assert_state_matches(ref_model, ref_optimizer, model, optimizer):
    ref_params = dict(ref_model.module.named_parameters())
    for name, param in model.module.named_parameters():
        ref = ref_params[name]
        if name in ("proj.weight", "experts.weight"):
            continue
        assert torch.equal(_bits(ref), _bits(param)), name
    for ref_opt, opt in zip(_dist_optimizers(ref_optimizer), _dist_optimizers(optimizer)):
        for ref_group, group in zip(ref_opt.optimizer.param_groups, opt.optimizer.param_groups):
            for ref_main, main in zip(ref_group["params"], group["params"]):
                assert torch.equal(_bits(ref_main), _bits(main))


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel()
    yield
    Utils.destroy_model_parallel()


# bucket sizes chosen so that the 4-way shard boundaries fall mid-row, mid-band and mid-tile of
# both weights (asserted below through the band exchange).
@pytest.mark.parametrize("flat_adam,cuda_graph", [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize("bucket_size", [None, 20000, 300000])
def test_owner_mxfp8_matches_per_rank_quantize(model_parallel, bucket_size, flat_adam, cuda_graph):
    _check_matches_per_rank_quantize(bucket_size, flat_adam, cuda_graph, overlap=False)


@pytest.mark.parametrize("bucket_size", [20000, 300000])
def test_owner_mxfp8_overlap_param_gather(model_parallel, bucket_size):
    """overlap_param_gather (the setting training runs use): asynchronous all-gather of the
    planes, scales and BF16 params restored by _post_param_sync when a bucket group finishes."""
    _check_matches_per_rank_quantize(bucket_size, flat_adam=True, cuda_graph=True, overlap=True)


def _check_matches_per_rank_quantize(bucket_size, flat_adam, cuda_graph, overlap):
    ref_model, ref_optimizer = _build(False, bucket_size, flat_adam, overlap=overlap)
    model, optimizer = _build(True, bucket_size, flat_adam, cuda_graph, overlap=overlap)

    names = [n for n, p in model.module.named_parameters() if getattr(p, "_owner_mxfp8", False)]
    assert sorted(names) == ["experts.weight", "proj.weight"]
    states = [b.owner_mx_state for b in model.buffers + model.expert_parallel_buffers]
    states = [s for s in states if s is not None]
    assert states
    if Utils.world_size > 1:
        # Shard boundaries inside the weights: some 32-row band straddles two ranks, and some
        # boundary falls mid-row.
        n_ops = torch.tensor([sum(len(s.band_sends) for s in states)], device="cuda")
        torch.distributed.all_reduce(n_ops)
        assert n_ops.item() > 0
        mid_row = False
        for s in states:
            for ob in s.buckets:
                for e in ob.entries:
                    for r in range(1, s.dp_size):
                        x = r * ob.shard_size
                        if e.start < x < e.end and (x - e.start) % e.cols:
                            mid_row = True
        assert mid_row

    # Initial params (full quantize on every rank).
    _assert_mxfp8_matches(ref_model, model)
    runners = [o._owner_mx_runner for o in _dist_optimizers(optimizer) if o._owner_mx_states]
    assert runners
    # With owner_mxfp8_quantize_cuda_graph, steps 0-1 run the owner quantize eagerly, step 2
    # captures it into a CUDA graph and step 3 replays the graph.
    for step in range(4):
        ref_norm = _step(ref_model, ref_optimizer, step)
        norm = _step(model, optimizer, step)
        assert ref_norm == norm
        if step == 0:
            assert norm > 1.0  # clipping active
        _assert_state_matches(ref_model, ref_optimizer, model, optimizer)
        _assert_mxfp8_matches(ref_model, model)

    assert all((r.graph is not None) == cuda_graph for r in runners)

    # The plain MXFP8 weight in TE Linear: same forward output and input grad as the BF16 weight
    # quantized in the forward pass.
    x = torch.randn(128, COLS, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    outs = []
    for m in (ref_model, model):
        xi = x.detach().clone().requires_grad_(True)
        with te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
            y = m.module.proj(xi)
        y.float().pow(2).sum().backward()
        outs.append((y.detach(), xi.grad.detach()))
    assert torch.equal(_bits(outs[0][0]), _bits(outs[1][0]))
    assert torch.equal(_bits(outs[0][1]), _bits(outs[1][1]))


def test_owner_mxfp8_reload_model_params(model_parallel):
    """BF16 values written into param_data + reload_model_params() re-derive masters and MXFP8
    (the G1 harness loads its shared weights this way)."""
    ref_model, ref_optimizer = _build(False, None, True)
    model, optimizer = _build(True, None, True)
    _step(ref_model, ref_optimizer, 0)
    ref_params = dict(ref_model.module.named_parameters())
    with torch.no_grad():
        for name, param in model.module.named_parameters():
            ref = ref_params[name]
            if getattr(param, "_owner_mxfp8", False):
                src = ref.rowwise_data if name == "experts.weight" else ref
                param._owner_mxfp8_bf16.copy_(src.view(param._owner_mxfp8_bf16.shape))
            else:
                param.copy_(ref)
    for opt in _dist_optimizers(ref_optimizer) + _dist_optimizers(optimizer):
        opt.reload_model_params()
    _assert_mxfp8_matches(ref_model, model)
    _assert_state_matches(ref_model, ref_optimizer, model, optimizer)


def _validate_ddp_config(**kwargs):
    """DistributedDataParallel checks the resolved buffer policy at wrapper construction."""
    DistributedDataParallel._validate_config(
        SimpleNamespace(moe_virtual_expert_load_balance=False, fp8=None),
        DistributedDataParallelConfig(**kwargs),
    )


def test_owner_mxfp8_rejects_unsupported_config():
    with pytest.raises(ValueError, match="owner_mxfp8_param_gather"):
        _validate_ddp_config(use_distributed_optimizer=False, owner_mxfp8_param_gather=True)
