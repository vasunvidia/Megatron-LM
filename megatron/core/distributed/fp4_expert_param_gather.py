# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NVFP4 expert-weight parameter all-gather for the distributed optimizer.

With ``DistributedDataParallelConfig.fp4_expert_param_gather`` the per-expert weights of the MoE
grouped linears (``fp4_expert_param_name_patterns``) that the NVFP4 recipe casts with its 2D
(16x16 block, round-to-nearest, no Hadamard transform) weight quantizer become NVFP4 parameters:

* Layout (``fp4_expert_param_layout``, implied): the expert weights get buckets of their own in
  which every data-parallel shard holds whole weights, so that the rank owning a weight's BF16
  values (the optimizer output of its shard) can cast the whole weight. One MoE layer per bucket
  where that already holds (DP8 for GPT-OSS); otherwise the smallest number M of consecutive
  layers per bucket whose shards split between weights, with the weights interleaved per expert
  (fc1_e, fc2_e, ...) so that the weight sequence repeats every expert (GPT-OSS at DP64: M = 2,
  one expert per shard). A merged bucket takes the place of its last layer in backward order, so
  the bucket order stays the order in which gradients become ready. The bucket end is padded to a
  multiple of DP x (16 rows); other params keep the stock layout rules.
* Storage: the NVFP4 row-wise and column-wise data, their E4M3 block scales and the two FP32
  amaxes of every converted weight are views into ONE flat uint8 buffer per bucket. The buffer
  is a concatenation of DP equal segments; segment r holds the six tensors of the weights in
  shard r. The buffer is allocated in the DDP buffers' allocation context (NCCL-registered memory
  with ``nccl_ub``), so the param all-gather of a bucket is a single all_gather_into_tensor of
  this rank's segment (1.125 bytes per element instead of BF16's 2) on the bucket group's
  communicator.
* Owner cast: after the optimizer has written the BF16 values of this rank's shard (into
  ``param_data``, which keeps the stock BF16 role), each local weight is cast by Transformer
  Engine's own NVFP4 quantize (``tex.quantize`` with the recipe's weight quantizer) into its views:
  the same kernel, quantizer and input as the forward pass's weight cast without this option, so
  the data, scales and amax are bitwise identical. The amax is computed by that quantize on the
  owner (which holds the whole weight) and travels inside the segment: no amax all-reduce. With
  ``OptimizerConfig.flat_adam_deferred_in_graph`` the cast of a bucket group runs right after the
  group's Adam inside the deferred step (and so inside the training CUDA graph) and before the
  group's all-gather; otherwise after ``step_with_ready_grads``.
* Consumers (TE GroupedLinear module and the fused grouped MLP of ``te.ops``) get the NVFP4
  parameters and use them as they are (no per-rank weight cast in the forward pass); the weight
  gradients go to ``main_grad`` as before.

BF16 values outside this rank's shards are not refreshed (no BF16 all-gather of these buckets).
Checkpoint save/load is rejected by the distributed optimizer while the option is on.
"""

import fnmatch
import logging
import math
import re
from typing import Callable, Dict, List, Optional, Tuple

import torch

from ..utils import log_single_rank

logger = logging.getLogger(__name__)

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer, NVFP4Tensor

    HAVE_TE = True
except ImportError:  # pragma: no cover
    HAVE_TE = False

# Set on the converted (NVFP4) parameters.
FP4_EXPERT_ATTR = "_fp4_expert"
# Set on every selected expert weight (BF16 or converted): (layer key, expert index, fc index).
FP4_EXPERT_TAG_ATTR = "_fp4_expert_tag"
_INIT_BF16_ATTR = "_fp4_expert_init_bf16"
# The BF16 values (view into param_data) of a converted parameter; the optimizer's shard of it.
# Same attribute name as owner_mxfp8_param_gather's, read by the distributed optimizer.
from .owner_mxfp8_param_gather import BF16_SHADOW_ATTR  # noqa: E402

ROWS_PER_UNIT = 16  # NVFP4 2D block rows: a weight is a whole number of 16-row units
SEGMENT_ALIGN = 256  # bytes, alignment of every tensor inside a segment
MAX_LAYERS_PER_BUCKET = 8
_NAME_RE = re.compile(r"^(?P<layer>.*)\.(?P<fc>linear_fc[12])\.weight(?P<expert>\d+)$")
_TENSORS = (
    "_rowwise_data",
    "_rowwise_scale_inv",
    "_columnwise_data",
    "_columnwise_scale_inv",
    "_amax_rowwise",
    "_amax_columnwise",
)


def is_fp4_expert_param(param: torch.Tensor) -> bool:
    """Whether ``param`` is a converted NVFP4 expert weight (fp4_expert_param_gather)."""
    return bool(getattr(param, FP4_EXPERT_ATTR, False))


def fp4_expert_tag(param: torch.Tensor):
    """(layer key, expert, fc) of a selected expert weight, else None."""
    return getattr(param, FP4_EXPERT_TAG_ATTR, None)


def _check_te():
    if not HAVE_TE:
        raise RuntimeError("fp4_expert_param_gather requires Transformer Engine.")


def make_weight_quantizer(config) -> "NVFP4Quantizer":
    """The NVFP4 recipe's forward weight quantizer (both usages), as TE builds it for a module."""
    _check_te()
    from transformer_engine.pytorch.quantization import RecipeState

    from ..fp4_utils import get_fp4_recipe

    if not getattr(config, "fp4", None):
        raise ValueError("fp4_expert_param_gather requires fp4 (the NVFP4 recipe).")
    recipe = get_fp4_recipe(config)
    if not recipe.nvfp4():
        raise ValueError("fp4_expert_param_gather requires fp4_recipe='nvfp4'.")
    quantizer = RecipeState.create(recipe, mode="forward", num_quantizers=2).make_quantizers()[1]
    unsupported = {
        "not NVFP4": not isinstance(quantizer, NVFP4Quantizer),
        "no 2D weight quantization": not getattr(quantizer, "with_2d_quantization", False),
        "Hadamard transform on weights": getattr(quantizer, "with_rht", False),
        "stochastic rounding on weights": getattr(quantizer, "stochastic_rounding", False),
        "row-scaled NVFP4": getattr(quantizer, "row_scaled_nvfp4", False),
        "amax reduction": getattr(quantizer, "with_amax_reduction", False),
    }
    bad = [k for k, v in unsupported.items() if v]
    if bad:
        raise ValueError(
            "fp4_expert_param_gather needs the NVFP4 recipe's 2D round-to-nearest weight "
            "quantizer (a weight cast on its owner must equal the cast of the gathered weight); "
            "got: " + ", ".join(bad)
        )
    quantizer.set_usage(rowwise=True, columnwise=True)
    quantizer.internal = False
    quantizer.optimize_for_gemm = False
    return quantizer


# ---------------------------------------------------------------------------------------------
# Selection and conversion (DDP construction, before the parameters are collected).
# ---------------------------------------------------------------------------------------------


def tag_fp4_expert_params(
    module: torch.nn.Module, name_patterns
) -> List[Tuple[str, torch.nn.Parameter]]:
    """Tag every selected per-expert weight with (layer key, expert, fc); returns them."""
    tagged = []
    for name, param in module.named_parameters():
        if not param.requires_grad or not any(fnmatch.fnmatch(name, p) for p in name_patterns):
            continue
        m = _NAME_RE.match(name)
        if m is None:
            raise ValueError(
                f"fp4_expert_param_gather: {name} is not a per-expert grouped-linear weight "
                "(linear_fc1/linear_fc2.weight<i>); single grouped weights are not supported."
            )
        if (
            type(param.data) is not torch.Tensor
            or param.dim() != 2
            or param.dtype != torch.bfloat16
        ):
            raise ValueError(f"fp4_expert_param_gather: {name} must be a plain 2D BF16 weight.")
        rows, cols = param.shape
        if rows % ROWS_PER_UNIT or cols % ROWS_PER_UNIT:
            raise ValueError(
                f"fp4_expert_param_gather: {name} has shape {tuple(param.shape)}; both dims must "
                f"be multiples of {ROWS_PER_UNIT}."
            )
        setattr(
            param,
            FP4_EXPERT_TAG_ATTR,
            (m.group("layer"), int(m.group("expert")), int(m.group("fc")[-1])),
        )
        tagged.append((name, param))
    return tagged


def convert_params_to_fp4_expert(module: torch.nn.Module, config, name_patterns) -> List[Tuple]:
    """Replace every selected expert weight by an NVFP4 parameter without storage (attached by
    the DDP buffer). Returns ``(name, old_param, new_param)`` for every converted parameter."""
    _check_te()
    quantizer = make_weight_quantizer(config)
    tag_fp4_expert_params(module, name_patterns)
    converted = []
    for module_name, submodule in module.named_modules():
        for param_name, param in list(submodule._parameters.items()):
            if param is None or fp4_expert_tag(param) is None or is_fp4_expert_param(param):
                continue
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            placeholder = {
                k: torch.empty((), dtype=dt, device=param.device).expand(*shape)
                for k, (shape, dt) in quantizer.inner_tensor_specs(tuple(param.shape)).items()
            }
            t = NVFP4Tensor(
                shape=tuple(param.shape),
                dtype=param.dtype,
                rowwise_data=placeholder["_rowwise_data"],
                rowwise_scale_inv=placeholder["_rowwise_scale_inv"],
                columnwise_data=placeholder["_columnwise_data"],
                columnwise_scale_inv=placeholder["_columnwise_scale_inv"],
                amax_rowwise=placeholder["_amax_rowwise"],
                amax_columnwise=placeholder["_amax_columnwise"],
                fp4_dtype=quantizer.dtype,
                quantizer=quantizer.copy(),
                with_gemm_swizzled_scales=False,
            )
            new_param = torch.nn.Parameter(t, requires_grad=param.requires_grad)
            for key, value in vars(param).items():
                if key not in vars(new_param):
                    setattr(new_param, key, value)
            setattr(new_param, FP4_EXPERT_ATTR, True)
            setattr(new_param, _INIT_BF16_ATTR, param.detach())
            submodule._parameters[param_name] = new_param
            converted.append((full_name, param, new_param))
    return converted


# ---------------------------------------------------------------------------------------------
# Layout (DistributedOptimizer._compute_per_buffer_param_layout for buffers with tagged params).
# ---------------------------------------------------------------------------------------------


def _unit(params) -> int:
    return math.lcm(*{ROWS_PER_UNIT * p.shape[1] for p in params})


def _interleave(layer_params):
    """Per expert: its fc1 then its fc2 weight, experts in index order."""
    return sorted(layer_params, key=lambda p: (fp4_expert_tag(p)[1], fp4_expert_tag(p)[2]))


def _whole_weight_shards(group, dp, divisor) -> bool:
    from ..optimizer.param_layout import pad_to_divisor

    n = sum(p.data.nelement() for p in group)
    shard = pad_to_divisor(n, divisor) // dp
    off = 0
    for p in group:
        end = off + p.data.nelement()
        if off // shard != (end - 1) // shard:
            return False
        off = end
    return True


def choose_layers_per_bucket(
    layers: List[List[torch.nn.Parameter]], dp: int, divisor: int, layers_per_bucket: int = 0
) -> Tuple[int, bool, List[List]]:
    """(M, interleaved, groups): the smallest M (or the forced one) whose shards hold whole
    weights. M = 1 keeps the backward (module-reversed) order inside the layer when that works."""

    def groups(m, interleaved):
        ordered = [_interleave(ps) if interleaved else ps for ps in layers]
        return [sum(ordered[i : i + m], []) for i in range(0, len(ordered), m)]

    if layers_per_bucket > 0:
        candidates = [(layers_per_bucket, layers_per_bucket > 1)]
    else:
        candidates = [(1, False)] + [(m, True) for m in range(1, MAX_LAYERS_PER_BUCKET + 1)]
    for m, interleaved in candidates:
        g = groups(m, interleaved)
        if all(_whole_weight_shards(x, dp, divisor) for x in g):
            return m, interleaved, g
    raise ValueError(
        "fp4_expert_param_gather: no layout with whole expert weights in every data-parallel "
        f"shard (DP {dp}, {'forced ' + str(layers_per_bucket) if layers_per_bucket else 'up to ' + str(MAX_LAYERS_PER_BUCKET)} "
        "layers per bucket)."
    )


def compute_fp4_expert_param_layout(
    params, bucket_size, data_parallel_world_size, ddp_config, param_indices=None
):
    """Layout of one DDP buffer containing tagged expert weights (see the module docstring)."""
    from ..optimizer.param_layout import (
        PerBufferParamLayout,
        bucket_end_divisor,
        pad_bucket_end,
        pad_param_start,
        pad_to_divisor,
    )

    dp = data_parallel_world_size
    busbw = ddp_config.pad_buckets_for_high_nccl_busbw
    rev = list(params[::-1])  # backward (gradient readiness) order
    tagged = [p for p in rev if fp4_expert_tag(p) is not None]
    unit = _unit(tagged)
    for p in tagged:
        if p.data.nelement() % unit:
            raise ValueError(
                f"fp4_expert_param_gather: expert weight {tuple(p.shape)} is not a whole number "
                f"of {unit}-element units (16 rows of the widest expert weight)."
            )
    fp4_div = math.lcm(dp * unit, bucket_end_divisor(dp, busbw))

    by_layer: Dict[str, list] = {}
    last_pos: Dict[str, int] = {}
    for i, p in enumerate(rev):
        tag = fp4_expert_tag(p)
        if tag is not None:
            by_layer.setdefault(tag[0], []).append(p)
            last_pos[tag[0]] = i
    keys = sorted(by_layer, key=lambda k: last_pos[k])
    m, interleaved, groups = choose_layers_per_bucket(
        [by_layer[k] for k in keys],
        dp,
        fp4_div,
        getattr(ddp_config, "fp4_expert_param_gather_layers_per_bucket", 0) or 0,
    )
    # A group is emitted where the last weight of its last layer stands in backward order.
    emit_at = {last_pos[keys[min(i * m + m, len(keys)) - 1]]: g for i, g in enumerate(groups)}

    param_index_map, bucket_indices, unpadded = {}, [], []
    state = {"start": 0, "bstart": 0, "bid": 0, "n": 0}

    def finalize_stock(end):
        unpadded.append(end - state["bstart"])
        bend = pad_bucket_end(end, dp, busbw)
        bucket_indices.append((state["bstart"], bend))
        state.update(start=bend, bstart=bend, bid=state["bid"] + 1, n=0)

    def own_bucket(p):
        # Stock rule (DistributedOptimizer._compute_per_buffer_param_layout): a shared embedding,
        # or a param tagged grad_reduce_own_bucket (the GPT output weight under
        # TransformerConfig.output_layer_own_grad_bucket), is closed off in a bucket of its own.
        return getattr(p, "shared_embedding", False) or getattr(p, "grad_reduce_own_bucket", False)

    for i, p in enumerate(rev):
        if fp4_expert_tag(p) is None:
            if own_bucket(p) and state["n"]:
                finalize_stock(state["start"])
            state["start"] = pad_param_start(state["start"])
            end = state["start"] + p.data.nelement()
            param_index_map[p] = (state["start"], end, state["bid"])
            state["n"] += 1
            if (bucket_size is not None and end - state["bstart"] >= bucket_size) or own_bucket(p):
                finalize_stock(end)
            else:
                state["start"] = end
        if i in emit_at:
            if state["n"]:
                finalize_stock(state["start"])
            start = state["bstart"]
            for q in emit_at[i]:
                end = start + q.data.nelement()
                param_index_map[q] = (start, end, state["bid"])
                start = end
            unpadded.append(start - state["bstart"])
            bend = state["bstart"] + pad_to_divisor(start - state["bstart"], fp4_div)
            bucket_indices.append((state["bstart"], bend))
            state.update(start=bend, bstart=bend, bid=state["bid"] + 1, n=0)
    if state["n"]:
        finalize_stock(state["start"])

    assert len(param_index_map) == len(params)
    # Every expert weight lies in one shard of its bucket.
    for p in tagged:
        s, e, b = param_index_map[p]
        bs, be = bucket_indices[b]
        shard = (be - bs) // dp
        assert (s - bs) // shard == (e - 1 - bs) // shard, "expert weight straddles a shard"
    log_single_rank(
        logger,
        logging.INFO,
        f"fp4_expert_param_layout: {len(tagged)} expert weights of {len(keys)} layers in "
        f"{len(groups)} buckets ({m} layer(s) per bucket, "
        f"{'per-expert interleaved' if interleaved else 'backward order'}, DP {dp}, bucket-end "
        f"divisor {fp4_div}); {len(bucket_indices) - len(groups)} other buckets",
    )
    return PerBufferParamLayout(
        param_index_map=param_index_map,
        bucket_indices=bucket_indices,
        per_bucket_numel_unpadded=unpadded,
        param_indices=param_indices if param_indices is not None else [],
        num_optimizer_shards=dp,
    )


# ---------------------------------------------------------------------------------------------
# Per-bucket segments, owner cast, all-gather.
# ---------------------------------------------------------------------------------------------


def _align(n: int) -> int:
    return (n + SEGMENT_ALIGN - 1) // SEGMENT_ALIGN * SEGMENT_ALIGN


def plan_segments(entries, shard: int, dp: int, quantizer) -> Tuple[int, list]:
    """entries: (param, bucket start, bucket end) of an FP4 bucket. Returns (segment bytes,
    [(param, owner rank, {tensor: (byte offset in the owner's segment, shape, dtype)})])."""
    used = [0] * dp
    plan = []
    for param, start, end in sorted(entries, key=lambda e: e[1]):
        owner = start // shard
        if (end - 1) // shard != owner:
            raise RuntimeError(
                f"fp4_expert_param_gather: expert weight {tuple(param.shape)} at [{start}, {end}) "
                f"straddles a shard boundary (shard {shard}); layout not applied?"
            )
        tensors = {}
        for name, (shape, dtype) in quantizer.inner_tensor_specs(tuple(param.shape)).items():
            nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            tensors[name] = (used[owner], tuple(shape), dtype)
            used[owner] += _align(nbytes)
        plan.append((param, owner, tensors))
    return _align(max(used) if used else 0), plan


class FP4ExpertBucket:
    """The gather buffer, NVFP4 views and owner cast of one bucket of expert weights."""

    def __init__(
        self,
        bucket,
        dp: int,
        rank: int,
        quantizer,
        alloc_context: Callable,
        batched_cast: bool = False,
    ):
        self.bucket = bucket
        self.dp, self.rank = dp, rank
        numel = bucket.param_data.numel()
        assert numel % dp == 0
        shard = numel // dp
        entries = [(p, *bucket.param_to_index[p]) for p in bucket.params_list]
        self.seg_bytes, plan = plan_segments(entries, shard, dp, quantizer)
        with alloc_context():
            self.full = torch.zeros(
                dp * self.seg_bytes, dtype=torch.uint8, device=bucket.param_data.device
            )
        self.local = self.full[rank * self.seg_bytes : (rank + 1) * self.seg_bytes]
        self.quantizer = quantizer
        self.casts = []  # (BF16 source, NVFP4 target) of every weight
        self.local_casts = []  # this rank's weights
        local_index = []  # (start, end) of this rank's weights in bucket.param_data
        for param, owner, tensors in plan:
            base = owner * self.seg_bytes
            views = {}
            for name, (off, shape, dtype) in tensors.items():
                nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
                views[name] = self.full[base + off : base + off + nbytes].view(dtype).view(shape)
            for name in _TENSORS:
                setattr(param, name, views[name])
            target = NVFP4Tensor(
                shape=tuple(param.shape),
                dtype=torch.bfloat16,
                rowwise_data=views["_rowwise_data"],
                rowwise_scale_inv=views["_rowwise_scale_inv"],
                columnwise_data=views["_columnwise_data"],
                columnwise_scale_inv=views["_columnwise_scale_inv"],
                amax_rowwise=views["_amax_rowwise"],
                amax_columnwise=views["_amax_columnwise"],
                fp4_dtype=quantizer.dtype,
                quantizer=quantizer,
                with_gemm_swizzled_scales=False,
            )
            start, end = bucket.param_to_index[param]
            source = bucket.param_data[start:end].view(param.shape)
            self.casts.append((source, target))
            if owner == rank:
                self.local_casts.append((source, target))
                local_index.append((start, end))
        self.weights = len(plan)
        # batched_cast: runs of back-to-back same-shape weights, cast with one grouped call each.
        self._batched = self._plan_batched(local_index) if batched_cast else None

    def _plan_batched(self, local_index):
        """[(flat BF16 view of a run, split sections, NVFP4 targets)], or None when the layout or the
        Transformer Engine does not support the grouped 2D cast (the per-weight cast is kept)."""
        # A Transformer Engine whose split_quantize cannot quantize into existing tensors (no
        # output_list argument) keeps the per-weight cast.
        if "output_list" not in (getattr(tex.split_quantize, "__doc__", "") or ""):
            return None
        runs = []  # [rows, cols, start, end, targets]
        for (source, target), (start, end) in zip(self.local_casts, local_index):
            if source.dim() != 2:
                return None
            rows, cols = source.shape
            if runs and runs[-1][0] == rows and runs[-1][1] == cols and runs[-1][3] == start:
                runs[-1][3] = end
                runs[-1][4].append(target)
            else:
                runs.append([rows, cols, start, end, [target]])
        flat = self.bucket.param_data
        return [
            (flat[start:end].view(len(targets) * rows, cols), [rows] * len(targets), targets)
            for rows, cols, start, end, targets in runs
        ]

    def _cast_batched(self) -> None:
        for flat, sections, targets in self._batched:
            tex.split_quantize(flat, sections, [self.quantizer] * len(sections), False, targets)

    def verify_batched(self) -> None:
        """Right after the first ``cast_all`` (this rank's segment holds Transformer Engine's own
        per-weight cast of its weights): run the grouped cast over it and keep it only when it
        reproduces those bytes (data, scales and amaxes; the segment is cleared first)."""
        if self._batched is None:
            return
        reference = self.local.clone()
        self.local.zero_()
        try:
            self._cast_batched()
            ok = bool(torch.equal(self.local, reference))
            reason = "differs from the per-weight cast"
        except Exception as e:  # pylint: disable=broad-except
            ok, reason = False, f"{type(e).__name__}: {str(e)[:200]}"
        if not ok:
            self.local.copy_(reference)
            self._batched = None
            logger.warning(
                "fp4_expert_param_gather: grouped owner cast disabled for a bucket (%s)", reason
            )

    def cast_local(self) -> None:
        """Owner cast of this rank's weights (current stream)."""
        if self._batched is not None:
            self._cast_batched()
            return
        for source, target in self.local_casts:
            tex.quantize(source, self.quantizer, target, None)

    def cast_all(self) -> None:
        """Cast of every weight from this rank's (full, current) BF16 values: initialization and
        state loading, when every rank holds all BF16 values."""
        for source, target in self.casts:
            tex.quantize(source, self.quantizer, target, None)


class FP4ExpertBufferState:
    """The FP4 buckets of one DDP buffer."""

    def __init__(self, buffer, alloc_context: Callable, quantizer, batched_cast: bool = False):
        self.buffer = buffer
        self.group = buffer.data_parallel_group
        dp, rank = self.group.size(), self.group.rank()
        self.buckets: List[FP4ExpertBucket] = []
        for bucket in buffer.buckets:
            flags = [is_fp4_expert_param(p) for p in bucket.params_list]
            if not any(flags):
                continue
            if not all(flags):
                raise RuntimeError(
                    "fp4_expert_param_gather: a bucket mixes NVFP4 expert weights with other "
                    "parameters (fp4_expert_param_layout not applied?)"
                )
            fb = FP4ExpertBucket(bucket, dp, rank, quantizer, alloc_context, batched_cast)
            bucket.fp4_ag = fb
            self.buckets.append(fb)
        for p in buffer.params:
            if is_fp4_expert_param(p) and hasattr(p, _INIT_BF16_ATTR):
                delattr(p, _INIT_BF16_ATTR)
        # Every rank holds every BF16 value at construction: cast them all, so that the NVFP4
        # params are valid before the first all-gather.
        self.cast_all()
        for fb in self.buckets:
            fb.verify_batched()

    def cast_all(self) -> None:
        for fb in self.buckets:
            fb.cast_all()

    def cast_local(self) -> None:
        for fb in self.buckets:
            fb.cast_local()


def attach_bf16_storage(param, bf16_view: torch.Tensor) -> None:
    """Called by the DDP buffer for a converted param: its BF16 values live in ``bf16_view``."""
    bf16_view.detach().copy_(getattr(param, _INIT_BF16_ATTR).view(bf16_view.shape))
    setattr(param, BF16_SHADOW_ATTR, bf16_view)


def log_fp4_expert_summary(states: List[FP4ExpertBufferState], converted) -> None:
    """One INFO line: converted weights, FP4 buckets, gather bytes."""
    buckets = [fb for st in states for fb in st.buckets]
    if not buckets:
        return
    elems = sum(fb.bucket.param_data.numel() for fb in buckets)
    gather = sum(fb.full.numel() for fb in buckets)
    log_single_rank(
        logger,
        logging.INFO,
        f"fp4_expert_param_gather: {len(converted)} expert weights as NVFP4 params in "
        f"{len(buckets)} buckets; all-gather {gather / 2**30:.2f} GiB per step (BF16: "
        f"{2 * elems / 2**30:.2f} GiB), {sum(len(fb.local_casts) for fb in buckets)} owner casts "
        f"on rank {states[0].group.rank()}",
    )
