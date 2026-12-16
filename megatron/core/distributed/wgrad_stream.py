# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The weight-gradient (WGRAD) stream shared by DDP and the weight-gradient producers.

With ``DistributedDataParallelConfig.wgrad_stream`` the weight-gradient GEMMs of the backward
pass can run on one low-priority side stream, issued as soon as their inputs are ready, while
the backward's dgrad chain continues on the compute stream without waiting for them. Nothing
on the chain consumes a weight gradient; only the data-parallel gradient reduction does. So:

* every bucket group's grad reduce-scatter / all-reduce is issued with the WGRAD stream as
  the current stream, after that stream waited on the compute stream
  (:meth:`WgradStream.grad_reduce_context`): the collective waits on the wgrads (and on the
  gradients the chain wrote itself: norms, biases, embedding) while the chain waits on none;
* at the end of the backward (``DistributedDataParallel.finish_grad_sync``) the compute stream
  joins the WGRAD stream (:meth:`WgradStream.join`) before it waits on the collectives.

Producers (Transformer Engine modules, the MoE router, the output layer) register hooks run
before every grad reduce (e.g. issue a held wgrad) and before the join (e.g. issue what is left,
release kept-alive inputs). The stream, its events and the hooks are CUDA-graph-capture safe:
the WGRAD stream forks from and rejoins the capturing stream within the captured iteration.
"""

import logging
from contextlib import contextmanager
from typing import Callable, List, Optional

import torch

from ..utils import log_single_rank

logger = logging.getLogger(__name__)

_WGRAD_STREAM: Optional["WgradStream"] = None


class WgradStream:
    """The process-wide WGRAD stream (lowest priority) and its synchronization points."""

    def __init__(self, priority: int = 0):
        # torch's priority 0 is the default and lowest stream priority.
        self.stream = torch.cuda.Stream(priority=priority)
        # fn(bucket_group), run on the compute stream before a grad reduce is issued.
        self.pre_grad_reduce_hooks: List[Callable] = []
        # fn(), run on the compute stream before it joins the WGRAD stream.
        self.pre_join_hooks: List[Callable] = []
        self.num_grad_reduces = 0
        self.num_joins = 0

    @contextmanager
    def grad_reduce_context(self, bucket_group=None):
        """Issue a grad reduce from the WGRAD stream: run the pre-reduce hooks, make the WGRAD
        stream wait on the current (compute) stream, then make it current."""
        compute = torch.cuda.current_stream()
        if compute.cuda_stream == self.stream.cuda_stream:
            yield
            return
        for hook in self.pre_grad_reduce_hooks:
            hook(bucket_group)
        self.stream.wait_stream(compute)
        self.num_grad_reduces += 1
        with torch.cuda.stream(self.stream):
            yield

    def join(self) -> None:
        """Make the current stream wait for everything issued on the WGRAD stream."""
        for hook in self.pre_join_hooks:
            hook()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.num_joins += 1


def get_wgrad_stream() -> Optional[WgradStream]:
    """The process-wide WGRAD stream, None unless a DDP with `wgrad_stream` created it."""
    return _WGRAD_STREAM


def get_or_create_wgrad_stream() -> WgradStream:
    """Create the process-wide WGRAD stream on first use (one per process: every model chunk
    and every DDP instance shares it)."""
    global _WGRAD_STREAM
    if _WGRAD_STREAM is None:
        _WGRAD_STREAM = WgradStream()
        log_single_rank(
            logger,
            logging.INFO,
            f"wgrad_stream: WGRAD stream created (priority {_WGRAD_STREAM.stream.priority})",
        )
    return _WGRAD_STREAM


def destroy_wgrad_stream() -> None:
    """Drop the process-wide WGRAD stream (tests, re-initialization)."""
    global _WGRAD_STREAM
    _WGRAD_STREAM = None


# ---------------------------------------------------------------------------------------------
# Weight-gradient producers on the WGRAD stream (DistributedDataParallelConfig.wgrad_stream_*).
# ---------------------------------------------------------------------------------------------

WGRAD_STREAM_TAGS = ("qkv", "proj", "fc1", "fc2", "router", "output")
# Submodule attribute name -> wgrad tag.
_TAG_BY_NAME = {
    "linear_qkv": "qkv",
    "linear_proj": "proj",
    "linear_fc1": "fc1",
    "linear_fc2": "fc2",
}


def _apex_wgrad_accum(total_input, grad_output, main_grad):
    import fused_weight_gradient_mlp_cuda

    if main_grad.dtype == torch.float32:
        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, main_grad)
    else:
        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(total_input, grad_output, main_grad)


class OutputLayerWgradSink:
    """The output layer's wgrad (`main_grad[V, H] += dY[T, V]^T X[T, H]`, Megatron's
    gradient-accumulation-fusion path) on the WGRAD stream.

    `num_chunks == 1`: issued at once as the same single GEMM (bitwise equal to the inline
    wgrad). `num_chunks > 1`: deferred and split into `num_chunks` V-row blocks (64-row aligned);
    one block is issued on the WGRAD stream after every expert/MLP FC2 wgrad (one per decoder
    layer), the rest before the grad reduce of the output weight's bucket group and before the
    join. The blocks are full-K GEMMs into disjoint rows of main_grad: same sums, other kernels,
    so not bitwise equal to the single GEMM. The inputs stay referenced until the join.
    """

    def __init__(self, te_stream, num_chunks: int, bucket_group=None):
        self.te_stream = te_stream
        self.stream = te_stream.stream
        self.num_chunks = num_chunks
        self.bucket_group = bucket_group
        self._events = [torch.cuda.Event() for _ in range(4)]
        self._event_idx = 0
        self.pending = None
        self.stats = {
            "deferred": 0,
            "chunks_after_fc2": 0,
            "chunks_at_reduce": 0,
            "chunks_at_join": 0,
        }

    def _event(self):
        event = self._events[self._event_idx]
        self._event_idx = (self._event_idx + 1) % len(self._events)
        return event

    def defer(self, total_input, grad_output, weight) -> None:
        """Called by the output layer's backward on the compute stream, instead of its wgrad."""
        main_grad = weight.main_grad
        # skip_grad_zero_single_microbatch: the first write of the iteration overwrites.
        overwrite = getattr(weight, "overwrite_main_grad", False) and not getattr(
            weight, "grad_added_to_main_grad", False
        )
        self.stats["deferred"] += 1
        if self.num_chunks <= 1:

            def wgrad(x, dy):
                if overwrite:
                    main_grad.zero_()
                _apex_wgrad_accum(x, dy, main_grad)

            self.te_stream.issue([total_input, grad_output], wgrad, tag="output")
            return
        assert self.pending is None, "output-layer wgrad deferred twice before a join"
        rows = main_grad.shape[0]
        step = -(-rows // self.num_chunks)
        step = -(-step // 64) * 64
        bounds = [(i, min(rows, i + step)) for i in range(0, rows, step)]
        ready = self._event()
        ready.record(torch.cuda.current_stream())
        self.pending = {
            "inputs": (total_input, grad_output, main_grad),
            "bounds": bounds,
            "next": 0,
            "ready": ready,
            "forked": False,
            "overwrite": overwrite,
        }

    def _issue_chunk(self) -> None:
        """Issue the next block; the WGRAD stream must be current."""
        p = self.pending
        if not p["forked"]:
            self.stream.wait_event(p["ready"])
            p["forked"] = True
        v0, v1 = p["bounds"][p["next"]]
        total_input, grad_output, main_grad = p["inputs"]
        rows = main_grad[v0:v1]
        if main_grad.dtype == total_input.dtype:
            rows.addmm_(grad_output[:, v0:v1].t(), total_input, beta=0.0 if p["overwrite"] else 1.0)
        else:  # FP32 main_grad: Megatron's fused accumulating GEMM on a contiguous block
            if p["overwrite"]:
                rows.zero_()
            _apex_wgrad_accum(total_input, grad_output[:, v0:v1].contiguous(), rows)
        p["next"] += 1

    def _remaining(self) -> bool:
        return self.pending is not None and self.pending["next"] < len(self.pending["bounds"])

    def on_wgrad_issued(self, tag) -> None:
        """WeightGradStream post-issue hook: one block after each FC2 wgrad."""
        if tag == "fc2" and self._remaining():
            self._issue_chunk()
            self.stats["chunks_after_fc2"] += 1

    def flush(self, where: str) -> None:
        """Issue all remaining blocks on the WGRAD stream, ordered after the current stream."""
        if not self._remaining():
            return
        ready = self._event()
        ready.record(torch.cuda.current_stream())
        self.stream.wait_event(ready)
        with torch.cuda.stream(self.stream):
            while self._remaining():
                self._issue_chunk()
                self.stats[where] += 1

    def before_grad_reduce(self, bucket_group) -> None:
        if bucket_group is not None and bucket_group is self.bucket_group:
            self.flush("chunks_at_reduce")

    def release(self) -> None:
        """After the join: drop the inputs."""
        self.pending = None


def _te_weight_grad_stream_class():
    try:
        from transformer_engine.pytorch import WeightGradStream
    except ImportError:
        return None
    return WeightGradStream


def attach_wgrad_stream_producers(
    wgrad_stream: WgradStream, module: torch.nn.Module, config, ddp_config, param_to_bucket_group
) -> dict:
    """Put the weight-gradient GEMMs of `module` on the WGRAD stream (DistributedDataParallel
    with `wgrad_stream`), as selected by the DDP config's wgrad_stream_* fields:

    * Transformer Engine Linear / LayerNormLinear / GroupedLinear modules with fused wgrad
      accumulation (`wgrad_stream_dense`: attention qkv / proj and dense-MLP fc1 / fc2;
      `wgrad_stream_experts`: expert fc1 / fc2, incl. the te.ops GroupedLinear ops the fused
      grouped MLP builds at its first forward): their WeightGradStore is attached to one TE
      WeightGradStream on the WGRAD stream (issued at put(), tagged by role; fc2 opens a new
      keep-alive group per layer; the roles in `wgrad_stream_hold` are issued one put later);
    * the MoE router's gating-linear wgrad (`wgrad_stream_router`);
    * the output layer's wgrad (`wgrad_stream_output_layer_chunks`: 0 keeps it inline, 1 one
      GEMM on the stream, N > 1 N row blocks spread over the layers, see OutputLayerWgradSink).

    Returns a count per tag. Raises when Transformer Engine has no WeightGradStream or the
    configuration defers wgrads to backward_dw() already."""
    if getattr(config, "delay_wgrad_compute", False) or getattr(
        config, "overlap_dispatch_backward_with_experts_wgrad", False
    ):
        raise ValueError("wgrad_stream is not supported with delay_wgrad_compute")
    if getattr(config, "moe_virtual_expert_load_balance", False):
        raise ValueError("wgrad_stream is not supported with moe_virtual_expert_load_balance")
    WeightGradStream = _te_weight_grad_stream_class()
    if WeightGradStream is None:
        raise ValueError(
            "wgrad_stream needs a Transformer Engine with WeightGradStream "
            "(transformer_engine.pytorch.WeightGradStream)"
        )
    if getattr(wgrad_stream, "te_stream", None) is None:
        wgrad_stream.te_stream = WeightGradStream(
            stream=wgrad_stream.stream, keep_alive_groups=ddp_config.wgrad_stream_keep_alive_layers
        )
        wgrad_stream.output_sinks = []
        te_stream = wgrad_stream.te_stream

        def before_grad_reduce(bucket_group):
            te_stream.flush()  # a held wgrad may fill this bucket
            for sink in wgrad_stream.output_sinks:
                sink.before_grad_reduce(bucket_group)

        def before_join():
            for sink in wgrad_stream.output_sinks:
                sink.flush("chunks_at_join")
            te_stream.join()  # compute stream waits on the WGRAD stream; inputs released
            for sink in wgrad_stream.output_sinks:
                sink.release()
            if wgrad_stream.num_joins < 3:
                log_single_rank(
                    logger,
                    logging.INFO,
                    f"wgrad_stream: join {wgrad_stream.num_joins + 1}: "
                    f"{dict(sorted(te_stream.stats.items()))}, grad reduces from the WGRAD "
                    f"stream {wgrad_stream.num_grad_reduces}, output layer "
                    f"{[s.stats for s in wgrad_stream.output_sinks]}",
                )

        wgrad_stream.pre_grad_reduce_hooks.append(before_grad_reduce)
        wgrad_stream.pre_join_hooks.append(before_join)
    te_stream = wgrad_stream.te_stream
    hold = set(ddp_config.wgrad_stream_hold)
    counts = {}
    skipped = []

    def attach(target, tag):
        try:
            target.set_wgrad_stream(te_stream, tag=tag, hold=tag in hold, new_group=tag == "fc2")
        except (ValueError, NotImplementedError) as e:
            skipped.append(f"{type(target).__name__}({tag}): {e}")
            return
        counts[tag] = counts.get(tag, 0) + 1

    from ..tensor_parallel.layers import ColumnParallelLinear

    for name, m in module.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        is_expert = ".experts." in f".{name}."
        if getattr(m, "_supports_wgrad_stream", False) and hasattr(m, "set_wgrad_stream"):
            if is_expert and not ddp_config.wgrad_stream_experts:
                continue
            if not is_expert and not ddp_config.wgrad_stream_dense:
                continue
            store = getattr(m, "wgrad_store", None)
            if store is not None and store.delay_wgrad_compute() and not store.stream_mode():
                raise ValueError(f"wgrad_stream: {name} defers its wgrad to backward_dw()")
            if not getattr(m, "fuse_wgrad_accumulation", False):
                skipped.append(f"{name}: no fused wgrad accumulation")
                continue
            attach(m, _TAG_BY_NAME.get(leaf, leaf))
        elif hasattr(m, "_make_fused_ops") and ddp_config.wgrad_stream_experts:
            # TEGroupedMLP: the te.ops GroupedLinear ops are built at the first forward.
            def attach_fused_ops(ops, _attach=attach):
                import transformer_engine.pytorch as te

                grouped = [op for op in ops if isinstance(op, te.ops.GroupedLinear)]
                for op, tag in zip((grouped[0], grouped[-1]), ("fc1", "fc2")):
                    if op.wgrad_store.stream_mode():  # FC2 shares linear_fc2's store
                        continue
                    _attach(op, tag)
                log_single_rank(
                    logger, logging.INFO, f"wgrad_stream: fused grouped MLP ops attached {counts}"
                )

            m._wgrad_stream_attach_fused_ops = attach_fused_ops
            if getattr(m, "_fused_ops", None) is not None:  # already built
                attach_fused_ops(m._fused_ops[0])
        elif leaf == "router" and hasattr(m, "gating") and ddp_config.wgrad_stream_router:
            m._wgrad_stream = te_stream
            m._wgrad_stream_hold = "router" in hold
            counts["router"] = counts.get("router", 0) + 1
        elif (
            leaf == "output_layer"
            and type(m) is ColumnParallelLinear
            and ddp_config.wgrad_stream_output_layer_chunks > 0
        ):
            weight = getattr(m, "weight", None)
            reason = None
            if weight is None or not weight.requires_grad:
                reason = "no trainable weight (tied or frozen)"
            elif not getattr(m, "gradient_accumulation_fusion", False):
                reason = "no gradient accumulation fusion"
            elif getattr(config, "defer_embedding_wgrad_compute", False):
                reason = "defer_embedding_wgrad_compute"
            elif getattr(m, "sequence_parallel", False):
                reason = "sequence parallel (the wgrad reads a shared all-gather buffer)"
            elif getattr(m, "gtp_remat_size", 1) > 1:
                reason = "GTP"
            if reason is not None:
                skipped.append(f"{name}: {reason}")
                continue
            sink = OutputLayerWgradSink(
                te_stream,
                ddp_config.wgrad_stream_output_layer_chunks,
                param_to_bucket_group.get(weight),
            )
            te_stream.add_post_issue_hook(sink.on_wgrad_issued)
            wgrad_stream.output_sinks.append(sink)
            m.wgrad_stream_sink = sink
            counts["output"] = counts.get("output", 0) + 1
    log_single_rank(
        logger,
        logging.INFO,
        f"wgrad_stream: producers on the WGRAD stream {counts} (expert fused ops attach at their "
        f"first forward); hold {sorted(hold)}, keep-alive "
        f"{ddp_config.wgrad_stream_keep_alive_layers} layers, output-layer chunks "
        f"{ddp_config.wgrad_stream_output_layer_chunks}; skipped {skipped[:6]}",
    )
    return counts
