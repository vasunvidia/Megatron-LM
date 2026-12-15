# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Optimizer step deferred into the full-iteration CUDA graph.

With ``OptimizerConfig.flat_adam_deferred_in_graph`` (requires ``use_flat_bucket_adam``), the
training loop's ``optimizer.step()`` only does the host part of the step: it advances the step
counters and writes this step's per-group hyperparameters (lr, betas, bias corrections, eps,
weight decay) into a device table of every flat-bucket DistributedOptimizer, then returns. The
device part of the step -- grad norm and clipping, the flat Adam update of every bucket shard
(Transformer Engine ``multi_tensor_adam_flat_capturable``, reading the device table), and the
param sync of the default path -- runs at the start of the next training ``forward_backward``:

* when the full-iteration CUDA graph is captured, the device part is captured first in the
  graph (its prologue), so every later replay applies the pending update of the previous step
  before the forward pass, without host launches;
* in eager (warm-up) iterations, it runs eagerly before the forward pass;
* before anything else reads or writes the params, the optimizer state or the grad buffers --
  evaluation (``prepare_model_params_for_param_sync``), checkpointing (state dicts), a grad
  buffer zero fill, the end of training -- a pending update is flushed (run eagerly).

The update applied is exactly the one ``step()`` would have applied eagerly (same grads, same
hyperparameters, same kernels), so the params after step k are bitwise identical; the update of
step k merely runs later, before step k+1's forward pass.

With ``OptimizerConfig.flat_adam_in_graph_first_needed_order``, the update of the prologue runs
bucket group by bucket group in the order the forward pass needs the params, and each bucket
group's param all-gather is dispatched right after its Adam (the forward pre-hooks then only wait
on it), so the all-gathers of the first-needed groups overlap the Adam of the later ones. A flush
runs the same update without dispatching the all-gathers (whoever reads the params next gathers
them, as without the option).

After the update, the device table is reset (inside the graph) to a no-op table (lr 0, betas 1,
bias corrections 1, weight decay 0, eps 1) under which the flat Adam kernel leaves params and
moments bitwise unchanged. So a replay without a pending update (after a flush, or a rerun of
the same step) applies nothing.

The ``grad_norm`` that ``step()`` returns is a device tensor holding the norm of the most
recently *applied* update, i.e. the previous step's norm until the next training replay (or a
flush). ``update_successful`` is always True (no loss scaling is supported).

Unsupported (refused explicitly): more than one micro-batch per step (the zero fill of the grad
buffers would have to follow the update inside the graph), a grad buffer zero fill every
iteration once the update is captured, loss scaling, ``grad_norm_skip_threshold`` (a host
decision on the grad norm), ``embedding_min_norm``, ``overlap_param_gather_with_optimizer_step``,
an optimizer CUDA graph, and any chained optimizer that is not a flat-bucket
DistributedOptimizer.
"""

import logging
import weakref
from typing import Any, List, Optional

import torch

from ..utils import log_single_rank

logger = logging.getLogger(__name__)

# Optimizers (the objects the training loop calls step() on) whose step was ever deferred.
_registered: List["weakref.ReferenceType"] = []
# The training graph whose capture recorded the deferred updates, and the optimizers it covers.
_prologue_graph_ref: Optional["weakref.ReferenceType"] = None
_prologue_optimizers: List["weakref.ReferenceType"] = []

stats = {"deferred": 0, "in_graph": 0, "eager_prologue": 0, "flushed": 0, "captured": 0}
_warned = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        log_single_rank(logger, logging.WARNING, message)


def _live(refs) -> list:
    return [obj for obj in (ref() for ref in refs) if obj is not None]


def is_enabled(optimizer) -> bool:
    """Whether ``optimizer.step()`` defers its update (and is not executing a deferred one)."""
    config = getattr(optimizer, "config", None)
    return bool(getattr(config, "flat_adam_deferred_in_graph", False)) and not getattr(
        optimizer, "_executing_deferred_step", False
    )


def flat_adam_targets(optimizer) -> list:
    """The flat-bucket DistributedOptimizers that ``optimizer`` steps (itself or its chain)."""
    from .distrib_optimizer import DistributedOptimizer

    children = getattr(optimizer, "chained_optimizers", None)
    if children is None:
        children = [optimizer]
    targets = []
    for child in children:
        if getattr(child, "is_stub_optimizer", False):
            continue
        if not (
            isinstance(child, DistributedOptimizer)
            and getattr(child, "_use_flat_bucket_adam", False)
        ):
            raise NotImplementedError(
                "flat_adam_deferred_in_graph: every optimizer must be a DistributedOptimizer with "
                f"use_flat_bucket_adam, but got {type(child).__name__}."
            )
        targets.append(child)
    return targets


def _owner(optimizer):
    return getattr(optimizer, "_deferred_step_owner", None) or optimizer


def _training_graph():
    from ..full_cuda_graph import FullCudaGraphWrapper

    return FullCudaGraphWrapper.cuda_graph.get("training")


def _in_prologue(optimizer, graph) -> bool:
    return (
        graph is not None
        and _prologue_graph_ref is not None
        and _prologue_graph_ref() is graph
        and any(opt is optimizer for opt in _live(_prologue_optimizers))
    )


def defer_step(optimizer, num_zeros_in_grad: Any = None):
    """Host part of ``optimizer.step()``: snapshot the hyperparameters, mark the update pending.

    Returns ``(True, grad_norm, num_zeros_in_grad)`` like ``step()``; ``grad_norm`` is a device
    tensor with the norm of the most recently applied update.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "flat_adam_deferred_in_graph: optimizer.step() must not be called while a CUDA graph "
            "is being captured (the update is captured by FullCudaGraphWrapper)."
        )
    try:
        from ..num_microbatches_calculator import get_num_microbatches

        num_microbatches = get_num_microbatches()
    except (AttributeError, ImportError):  # The micro-batch calculator is not initialized.
        num_microbatches = 1
    if num_microbatches != 1:
        raise NotImplementedError(
            "flat_adam_deferred_in_graph supports one micro-batch per step only (got "
            f"{num_microbatches}): with gradient accumulation the grad buffers are zero-filled "
            "before every iteration, which would have to follow the deferred update."
        )
    if optimizer._deferred_step_pending:
        # Two steps without a training forward_backward in between: apply the earlier one first.
        flush(optimizer)
    targets = flat_adam_targets(optimizer)
    optimizer._deferred_step_owner = optimizer
    for target in targets:
        target._deferred_step_owner = optimizer
        target._snapshot_flat_adam_hparams()
    if optimizer._deferred_grad_norm is None:
        optimizer._deferred_grad_norm = torch.zeros(
            1, dtype=torch.float32, device=torch.cuda.current_device()
        )
    optimizer._deferred_step_pending = True
    stats["deferred"] += 1
    if not any(opt is optimizer for opt in _live(_registered)):
        _registered.append(weakref.ref(optimizer))
        log_single_rank(
            logger,
            logging.INFO,
            "flat_adam_deferred_in_graph: optimizer.step() defers the grad norm, clip, flat Adam "
            f"and param sync of {len(targets)} distributed optimizer(s) to the start of the next "
            "training forward_backward (captured into the full-iteration CUDA graph).",
        )
    graph = _training_graph()
    if graph is not None and not _in_prologue(optimizer, graph):
        # The training graph was captured without this optimizer's update; nothing would apply it.
        _warn_once(
            "no-prologue",
            "flat_adam_deferred_in_graph: the training CUDA graph was captured before the first "
            "deferred step (cuda_graph_warmup_steps=0?), so the optimizer step runs eagerly.",
        )
        flush(optimizer)
    return True, optimizer._deferred_grad_norm, num_zeros_in_grad


def _execute(optimizer, dispatch_param_gather: bool = False) -> None:
    """Device part of the step: grad norm, clip, flat Adam, param sync (eager or captured).

    dispatch_param_gather: the update is the prologue of a training forward_backward, so with
    flat_adam_in_graph_first_needed_order each bucket group's param all-gather is dispatched
    right after its Adam.
    """
    targets = flat_adam_targets(optimizer) if dispatch_param_gather else []
    optimizer._executing_deferred_step = True
    for target in targets:
        target._flat_adam_dispatch_param_gather = True
    try:
        _, grad_norm, _ = optimizer.step()
    finally:
        optimizer._executing_deferred_step = False
        for target in targets:
            target._flat_adam_dispatch_param_gather = False
    if isinstance(grad_norm, torch.Tensor):
        optimizer._deferred_grad_norm.copy_(grad_norm.reshape(-1)[:1])
    elif grad_norm is not None and not torch.cuda.is_current_stream_capturing():
        optimizer._deferred_grad_norm.fill_(float(grad_norm))


def flush(optimizer) -> None:
    """Apply the pending update of ``optimizer`` (or of the optimizer that steps it) eagerly."""
    owner = _owner(optimizer)
    if not getattr(owner, "_deferred_step_pending", False):
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "flat_adam_deferred_in_graph: a pending optimizer update must be flushed, but a CUDA "
            "graph is being captured."
        )
    _execute(owner)
    owner._deferred_step_pending = False
    stats["flushed"] += 1
    log_single_rank(
        logger, logging.DEBUG, f"flat_adam_deferred_in_graph: flushed a pending update ({stats})"
    )


def flush_all() -> None:
    """Flush every registered optimizer (e.g. before evaluation)."""
    for optimizer in _live(_registered):
        flush(optimizer)


def on_grad_buffer_reset() -> None:
    """Called before a grad buffer zero fill: the pending update must read the grads first."""
    if torch.cuda.is_current_stream_capturing():
        # A zero fill captured inside forward_backward follows the captured update.
        return
    for optimizer in _live(_registered):
        if not getattr(optimizer, "_deferred_step_pending", False):
            continue
        if _in_prologue(optimizer, _training_graph()):
            raise RuntimeError(
                "flat_adam_deferred_in_graph: the grad buffers are zero-filled before an "
                "iteration whose CUDA graph applies the deferred update (the update would read "
                "zeros). Engage DDP skip_grad_zero_single_microbatch (one micro-batch per step) "
                "or disable flat_adam_deferred_in_graph."
            )
        flush(optimizer)


def run_eager_prologue() -> None:
    """Training forward_backward without a CUDA graph: apply pending updates first (eagerly)."""
    for optimizer in _live(_registered):
        if getattr(optimizer, "_deferred_step_pending", False):
            _execute(optimizer, dispatch_param_gather=True)
            optimizer._deferred_step_pending = False
            stats["eager_prologue"] += 1


def capture_prologue(graph) -> int:
    """Inside the training graph capture, before the forward pass: record every update.

    Every registered optimizer's update is recorded, pending or not: the device table holds the
    no-op values when nothing is pending, so the replays apply exactly the pending updates.
    """
    global _prologue_graph_ref, _prologue_optimizers
    optimizers = _live(_registered)
    for optimizer in optimizers:
        _execute(optimizer, dispatch_param_gather=True)
    _prologue_graph_ref = weakref.ref(graph)
    _prologue_optimizers = [weakref.ref(optimizer) for optimizer in optimizers]
    stats["captured"] += len(optimizers)
    if optimizers:
        log_single_rank(
            logger,
            logging.INFO,
            f"flat_adam_deferred_in_graph: captured the optimizer step of {len(optimizers)} "
            "optimizer(s) as the prologue of the training CUDA graph.",
        )
    return len(optimizers)


def before_replay(graph) -> None:
    """Before a training graph replay: the replay applies the updates of its prologue; any other
    pending update is flushed eagerly first."""
    for optimizer in _live(_registered):
        if not getattr(optimizer, "_deferred_step_pending", False):
            continue
        if _in_prologue(optimizer, graph):
            optimizer._deferred_step_pending = False
            stats["in_graph"] += 1
        else:
            flush(optimizer)


def prepare_capture() -> None:
    """Before the training graph capture: run the one-time host work of the captured step
    (cached collective flags) eagerly, outside the capture."""
    from .optimizer import SEPARATE_GRAD_NORM_GROUPS

    for optimizer in _live(_registered):
        if hasattr(optimizer, "has_grad_norm_group"):
            for grad_norm_group in SEPARATE_GRAD_NORM_GROUPS:
                optimizer.has_grad_norm_group(grad_norm_group)


def reset() -> None:
    """Forget the registered optimizers and the captured prologue (tests, teardown)."""
    global _prologue_graph_ref, _prologue_optimizers
    _registered.clear()
    _prologue_graph_ref = None
    _prologue_optimizers = []
    for key in stats:
        stats[key] = 0
