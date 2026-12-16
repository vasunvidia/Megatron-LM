# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import torch

from ..utils import is_torch_min_version

# Sharding strategy names, ordered as the ZeRO ladder: each level shards one more
# buffer than the last. Both data-parallel axes take a value from this set.
_SHARDING_STRATEGIES = ("no_shard", "optim", "optim_grads", "optim_grads_params")


@dataclass
class DistributedDataParallelConfig:
    """Configuration for DistributedDataParallel."""

    grad_reduce_in_fp32: bool = False
    """If true, accumulate and reduce grads in fp32 with DDP. With Megatron-FSDP,
    explicitly set megatron_fsdp_main_grads_dtype to torch.float32 and
    megatron_fsdp_grad_comm_dtype to torch.float32 or None (inherit main grads).
    This flag validates those MFSDP settings; it does not override them.
    """

    overlap_grad_reduce: bool = False
    """If true, overlap grad all-reduce / reduce-scatter with backward compute."""

    max_in_flight_grad_reduces: Optional[int] = None
    """Maximum number of overlapped grad reduce-scatter / all-reduce collectives that may be
       in flight at once. When set, bucket group i drains the collective of bucket group
       i - max_in_flight_grad_reduces (a compute-stream wait) before dispatching its own, which
       keeps the backward from running arbitrarily far ahead of the communication chain.
       Launching consecutive collectives back-to-back while compute keeps producing gradients
       has been observed to slow both the collectives and concurrent compute (NCCL symmetric
       LDMC reduce-scatter on GB300/VR200 at DP=64); a limit of 1 avoids it at the cost of a
       short compute stall whenever compute gets a full bucket ahead. None (default) disables
       the limit. Requires overlap_grad_reduce=True and num_distributed_optimizer_instances=1.
       reduce_scatter_with_fp32_accumulation always implies a limit of 1."""

    overlap_param_gather: bool = False
    """If true, overlap param all-gather with forward compute."""

    align_param_gather: bool = False
    """If true, all PP stages will launch param all-gathers simultaneously. Otherwise, each
    PP stage will independently launch as needed.
    """

    gtp_remat_reduce_scatter_with_fp32_accumulation: bool = False
    """Accumulate the GTP weight-rematerialization reduce-scatter in FP32."""

    use_distributed_optimizer: bool = False
    """If true, issue reduce-scatter collectives to aggregate gradients and clean up
       originally allocated model parameters, otherwise issue all-reduce collectives.
    """

    num_distributed_optimizer_instances: int = 1
    """Sets the factor by which the DP domain is sharded to have the partial DistOpt
       enabled. Defaults to 1, which means DistOpt is across entire DP domain.
    """

    expert_num_distributed_optimizer_instances: Optional[int] = None
    """Same as `num_distributed_optimizer_instances`, for experts; only MFSDP v2 supports a
       different value. None is replaced with `num_distributed_optimizer_instances`.
    """

    shard_embedding_grad_allreduce: bool = field(default=False, kw_only=True)
    """If true, the all-reduce of tied embedding (and position-embedding) gradients across
       pipeline stages only covers the part of the gradient inside the embedding group's
       distributed-optimizer shards, instead of the whole gradient. After the DP reduce-scatter
       nothing else reads the rest of the gradient, so the optimizer sees the same values while
       the all-reduce moves about 1/DP of the bytes. Only takes effect when the grad buffers
       are reduce-scattered into optimizer shards (distributed optimizer with a sharded buffer
       layout); otherwise (and when gradient reduction is forced to an all-reduce) the whole
       gradient is reduced. Keyword-only, so that positional arguments
       of the fields after it keep their meaning.
    """

    check_for_nan_in_grad: bool = False
    """
    If true, check for NaNs and Infs in gradients _before_ communication collective.
    Invoked by `start_grad_sync` such as in the Megatron-LM DDP training API.
    """

    check_for_large_grads: bool = False
    """If true, check for unexpectedly large gradients _before_ communication collective."""

    bucket_size: Optional[int] = None
    """Maximum number of parameters in each bucket. If unspecified, MCore uses a default
       value of max(40000000, 1000000 * dp_size) parameters (larger DP sizes need larger
       buckets to ensure collectives do not become latency-bound)."""

    num_buckets: Optional[int] = None
    """Number of buckets for data-parallel communication. Should only specify one of
       `bucket_size` and `num_buckets`. If `num_buckets` is specified, `bucket_size`
       will be determined at runtime."""

    _bucket_size_resolved: bool = field(default=False, repr=False)
    """Whether bucket_size has been resolved from the model and process-group size.
    Saved with the config so a resolved num_buckets/bucket_size pair can be restored.
    """

    pad_buckets_for_high_nccl_busbw: bool = False
    """If true, make sure the bucket size is divisible by a large power of 2 (2^16) to
       ensure NCCL collectives have high bus bandwidth at large DP counts, since NCCL
       message size (which for ring algorithms is bucket_size / dp_size) apparently needs
       to be divisible by a power of 2 for high busbw."""

    reduce_scatter_with_fp32_accumulation: bool = False
    """If true, use a reduce-scatter implementation which sends lower-precision values
       over the wire (using an all-to-all to keep total communication overhead in line
       with the standard ring implementation) but performs accumulation locally in FP32."""

    param_name_patterns_for_fp32_local_accumulation: Tuple[str, ...] = ()
    """List of param_name patterns (in Python's fnmatch format) to match against to do
       local gradient accumulation in FP32. The special pattern 'all' matches every
       parameter. Do not specify when grad_reduce_in_fp32 is already True."""

    average_in_collective: bool = False
    """If true, compute average in collective directly, as opposed to dividing by the
       dp_size first and then computing sum in the collective."""

    fp8_param_gather: bool = False
    """If true, keep the compute param in fp8 (do not use any other intermediate dtype) and
       perform the param all-gather in fp8."""

    fp4_param_gather: bool = False
    """If true, keep the compute param in fp4 (do not use any other intermediate dtype) and
       perform the param all-gather in fp4."""

    reuse_grad_buf_for_mxfp8_param_ag: bool = False
    """Stage MXFP8 parameter all-gathers in gradient storage. Enable only for the MXFP8
    recipe with ``fp8_param_gather``, or for an FP4 model with ``fp4_param_gather`` whose
    quant_recipe gives some linears MXFP8 params (fp8_quantization_recipe mxfp8 with
    fp8_param). In the FP4 case only the buffers that hold MXFP8 params use gradient storage;
    NVFP4 and high-precision buffers keep their own param buffer. Compact LayerWise also
    receives into gradient storage whenever ``overlap_param_gather`` is enabled, even if this
    field is False."""

    owner_mxfp8_param_gather: bool = False
    """If true (distributed optimizer only), the BF16 weights selected by
       `owner_mxfp8_param_name_patterns` become MXFP8 parameters when DDP is built: each rank
       quantizes only its own shard of the BF16 weights after the optimizer step (with the kernels
       the MXFP8 forward pass uses), and the param all-gather moves MXFP8 data and E8M0 scales
       instead of BF16. The forward/backward/eval passes then use the MXFP8 parameters as they are
       (no per-rank weight quantization). The BF16 param buffer keeps its layout and stays the
       optimizer output, so bucket/shard layout, reduce-scatter and grad-norm order are unchanged.
       Use with an MXFP8 recipe on the selected modules; see
       megatron/core/distributed/owner_mxfp8_param_gather.py."""

    owner_mxfp8_param_name_patterns: Tuple[str, ...] = (
        "*.self_attention.linear_qkv.weight",
        "*.self_attention.linear_proj.weight",
        "*.mlp.experts.linear_fc1.weight",
        "*.mlp.experts.linear_fc2.weight",
    )
    """fnmatch patterns of the parameter names converted by `owner_mxfp8_param_gather`. They must
       name weights of Transformer Engine linear layers (te.Linear / te.LayerNormLinear, or a
       te.ops grouped linear with a single grouped weight) that run under an MXFP8 recipe."""

    owner_mxfp8_quantize_cuda_graph: bool = True
    """With `owner_mxfp8_param_gather`, replay the per-step owner-side quantize (a fixed sequence of
       ~20 small kernels per bucket) from CUDA graphs captured at the third optimizer step,
       instead of launching it from Python every step. The band-exchange collective stays eager
       (no NCCL work is captured)."""

    fp4_expert_param_gather: bool = False
    """If true (distributed optimizer only, NVFP4 recipe), the per-expert MoE weights selected by
       `fp4_expert_param_name_patterns` become NVFP4 parameters when DDP is built: the expert
       buffer gets a layout in which every data-parallel shard holds whole weights
       (`fp4_expert_param_layout`), each rank casts the weights of its shards with the recipe's
       2D weight quantizer right after the optimizer has updated them (bitwise the forward pass's
       weight cast), and the param all-gather of those buckets moves the NVFP4 data, E4M3 scales
       and amaxes (one flat buffer per bucket, 1.125 bytes per element) instead of BF16. The
       forward/backward passes use the NVFP4 parameters as they are. No checkpoint save/load.
       See megatron/core/distributed/fp4_expert_param_gather.py."""

    fp4_expert_param_gather_batched_cast: bool = False
    """With `fp4_expert_param_gather`, cast the weights an owner rank holds with Transformer Engine's
       grouped 2D NVFP4 quantize (``tex.split_quantize`` into the existing NVFP4 tensors: one grouped
       amax and one cast launch per run of same-shape weights) instead of one quantize per weight.
       At construction the grouped cast is compared bitwise with the per-weight cast on every bucket
       and a bucket that differs, or a Transformer Engine without the grouped 2D cast, keeps the
       per-weight cast. Same bytes either way."""

    fp4_expert_param_layout: bool = False
    """If true, only the shard-aligned expert-weight layout of `fp4_expert_param_gather` (whole
       weights per shard, expert weights in buckets of their own); params stay BF16 and gather in
       BF16. Implied by `fp4_expert_param_gather`. Same buckets, shards, reduce-scatter and grad
       norm partials as with the gather, i.e. its bitwise reference."""

    fp4_expert_param_name_patterns: Tuple[str, ...] = (
        "*.mlp.experts.linear_fc1.weight*",
        "*.mlp.experts.linear_fc2.weight*",
    )
    """fnmatch patterns of the per-expert weights (``linear_fc{1,2}.weight<i>`` of a grouped
       linear with per-expert weights) handled by `fp4_expert_param_gather`."""

    fp4_expert_param_gather_layers_per_bucket: int = 0
    """MoE layers per expert bucket with `fp4_expert_param_layout`; 0 = the smallest count whose
       data-parallel shards hold whole weights (1 at DP8, 2 at DP64 for GPT-OSS)."""

    use_megatron_fsdp: bool = False
    """If true, use the FSDP code path for DDP."""

    megatron_fsdp_version: int = 1
    """Megatron-FSDP implementation version. Valid values are 1 and 2."""

    overlap_outer_communication: bool = False
    """Overlap MFSDP v2's last-microbatch outer-DP gradient reduction with inner-DP
    reductions on a separate CUDA stream."""

    use_custom_fsdp: bool = False
    """
    NOTE: The flag `use_custom_fsdp` is deprecated and will be removed in future versions.
    Please use `use_megatron_fsdp` instead, as all functionality will be migrated there.
    Future updates will drop support for `use_custom_fsdp` to avoid confusion.
    """

    data_parallel_sharding_strategy: str = 'no_shard'
    """Sharding strategy for FSDP. Valid values are 'no_shard', 'optim',
      'optim_grads', 'optim_grads_params'."""

    expert_data_parallel_sharding_strategy: Optional[str] = None
    """Sharding strategy applied to expert (MoE) parameters on DP-Shard. Valid values are
      'no_shard', 'optim', 'optim_grads', 'optim_grads_params'. When set,
      `data_parallel_sharding_strategy` only applies to non-expert parameters, which allows
      trading DP-Shard communication against memory separately for the two parameter classes
      (e.g. 'optim' on non-experts and 'optim_grads_params' on experts). Expert parameters are
      already sharded over a narrower DP group than non-expert parameters when expert
      parallelism is enabled, so the two classes have very different traffic-per-byte.
      None is replaced with `data_parallel_sharding_strategy` during finalization."""

    gradient_reduce_div_fusion: bool = True
    """If true, perform gradient reduce and division fusion."""

    suggested_communication_unit_size: int = None
    """Specifies the number of elements to communicate at once during
      FSDP (Fully Sharded Data Parallel) operations. 
      This flag also affects FSDP all-gather prefetch behavior. Setting a larger
      value increases the communication buffer size, while a smaller value
      disables prefetching and may degrade performance. Adjust this value
      based on your system's memory and performance requirements."""

    keep_fp8_transpose_cache: bool = False
    """If true, keep the fp8 transpose cache when using Megatron FSDP."""

    nccl_ub: bool = False
    """If true, allocate and register NCCL userbuffer for param and grad buffer.
      This flag enables SM efficient nccl algorithm that could improve the performance
      of FSDP and DP with comm_overlap. This flag will be much more effective when used
      together with sharp. 
      The follwoing will be the expected number of SM usage for various cases.
      (Note that this is just a reference number and the number of SM usage could vary 
      on message size, communication domain size and nccl version.)
      | Communication domain | use_sharp | SM usage of "AG/RS" |
      |----------------------|-----------|---------------------|
      | NVL                  | N/A       | 4 / 5               |
      | NVL+IB               | False     | 16 / 16             |
      | NVL+IB               | True      | 6 / 6               |
      | IB                   | False     | 1 / 4               |
      | IB                   | True      | 1 / 1               |
    """

    grad_buffer_offload: bool = False
    """If true, gradient buffers may be released between training phases.

    With ``nccl_ub``, gradient storage is allocated in a separate NCCL memory
    pool so that it can be deregistered, released, recreated, and registered
    again without disturbing persistent parameter storage.
    """

    fsdp_double_buffer: bool = False
    """If true, use persistently allocated double buffers for the 
      temporary memory needed in the Megatron FSDP communications.
      This option will cause additional memory overhead, however, it is necessary for
      to register user buffer (nccl_ub=True) for the Megatron FSDP. 
      This option will be automatically set to True when nccl_ub=True.
    """

    fsdp_db_use_persist_buf_on_alloc_fail: bool = False
    """Whether to fall back to persistent buffer when a bucket does not
       fit FSDP double buffer size. If true, FSDP will use the persistently 
       allocated buffer for the bucket that does not fit, it will enable NCCL 
       user buffer with the cost of more memory usage. If false, FSDP will use
       Dynamic memory allocator, NCCL user buffer won't not enabled, which 
       usually leads to low performance.
    """

    fsdp_all_gather_in_start_param_sync: bool = True
    """
    If True, use all-gather during the initial Megatron-FSDP parameter
    synchronization step. This can increase overlap between the first
    parameter all-gather and computation, helping to better hide the
    initial communication cost. Should be deactivated when using
    full-iteration CG, or partial CG if AG/RS is launched beyond the
    CG capture scope but is waited on during the capture scope.
    """

    outer_dp_sharding_strategy: str = 'no_shard'
    """
    Sharding strategy for outer data parallel group in Hybrid Sharded Data Parallel (HSDP) mode.
    Valid values are 'no_shard', 'optim'. This option is only effective when Hybrid FSDP is enabled.
    """

    expert_outer_dp_sharding_strategy: Optional[str] = None
    """Sharding strategy for the outer expert data-parallel group in MFSDP v2.
    Valid values are ``'no_shard'``, ``'optim'``, ``'optim_grads'``, and
    ``'optim_grads_params'``. None is replaced with
    ``outer_dp_sharding_strategy`` during finalization (``'no_shard'`` if only dense parameters
    have an outer axis).
    """

    disable_symmetric_registration: bool = False
    """If true, disable symmetric (window) registration for NCCL userbuffer registration.
      This option will force to use conventional (local) userbuffer registration 
      when nccl_ub is set.
    """

    fsdp_manual_registration: bool = False
    """If true, manually register the FSDP communication buffers to NCCL user buffer.
      This option is only effective when use_megatron_fsdp and nccl_ub is set.
      For symmetric registration with large models, the registration itself can take 
      a significant amount of time. This option minimizes the number of registration calls
      to minimize the registration time.
    """

    delay_wgrad_compute: bool = False
    """Delay the weight gradient computation to improve batch-level communication overlapping"""

    skip_grad_zero_single_microbatch: bool = False
    """If true, an iteration with a single micro-batch does not zero-fill the gradient buffers
       in `zero_grad_buffer`. The first write of an iteration into each main_grad overwrites it
       instead: every parameter is marked `overwrite_main_grad` (Transformer Engine's and
       Megatron's fused weight-gradient paths then write rather than accumulate), and the
       backward hook copies a parameter's first autograd gradient into main_grad instead of
       adding it. Bucket padding keeps the zeros it was allocated with. Requires every
       parameter to receive a gradient in every iteration (checked in `finish_grad_sync`) and
       the micro-batch calculator to give the micro-batch count of every iteration (a backward
       pass inside `no_sync()` raises). Configurations this does not cover keep the zero fill
       (logged once): several micro-batches, extra FP32 main grads, a grad buffer shared with
       the MXFP8 parameter all-gather, delayed or deferred weight-gradient compute, weights
       shared through `zero_out_wgrad`, GTP, MoonEP, the MoE megakernel, the MTP heads' early
       backward pass, the sequence packing scheduler, dynamic (hybrid) context parallelism,
       pipeline parallelism and CUDA-graph implementations other than `full_iteration`."""

    megatron_fsdp_main_params_dtype: Optional[torch.dtype] = torch.float32
    """Data type for the main weight buffer utilized for distributed optimization
      and quantization with Megatron-FSDP. If set to None, the model compute weight
      buffer will take the role of the main weights, or when no sharding is applied,
      the native model weights become the main weights. Defaults to torch.float32.
    """

    megatron_fsdp_main_grads_dtype: Optional[torch.dtype] = None
    """Data type for the main gradient buffer utilized for distributed optimization with
      Megatron-FSDP. If set to None, main gradients will match the dtype of the model
      compute parameters specified by the user model. Defaults to None.
    """

    megatron_fsdp_grad_comm_dtype: Optional[torch.dtype] = None
    """Data type for gradient gather / scatter communications. Can be utilized to reduce
      communication latency, but adds overhead for type-casting and copy operations.
      If using NCCL UBR v2.27+, gradient reduction may be performed in high-precision
      depending on the network domain (NVLink or IB), and can enable mixed-precision
      communication and accumulation, e.g. setting grad_comm_dtype to `BF16` can support
      `FP32` reduction even though we have `BF16` input and output communication buffers.
      If set to None, the `main_grads_dtype` is used. If using HSDP (either DP-Replicate
      or DP-Outer in `outer_dp_sharding_strategy`), `no_shard`, `optim`, or a
      `FixedPoolAllocator` (`fsdp_double_buffer`), allocating `dtype`-custom gradient
      communication buffers (per FSDP group) adds memory overhead. Defaults to None.
      No additional memory is allocated when `grad_comm_dtype == main_grads_dtype`.
    """

    megatron_fsdp_use_decoupled_grad: bool = False
    """If true, Megatron-FSDP's ParamAndGradBuffer uses the precision-aware optimizer
      gradient path (e.g. `decoupled_grad` on optimizer parameters) instead of casting
      main gradients to parameter dtype for `.grad`.
    """

    megatron_fsdp_cuda_graph_mode: bool = False
    """If set to True, Megatron-FSDP will practice CUDA graph-safe operations, such as
    not dereferencing `param.grad` after the optimizer step to preserve references for
    CUDA graph replay. Can affect memory utilization in some cases, such as when the
    gradient shard is not a view of the Megatron-FSDP sharded gradient buffer, so
    FusedAdam(use_decoupled_grad=True) + megatron_fsdp_use_decoupled_grad=True or
    setting megatron_fsdp_main_params_dtype == megatron_fsdp_main_grads_dtype is
    recommended to avoid casting the gradient to the parameter precision and creating
    a casted-copy of the gradient shard that cannot be dereferenced due to replay.
    """

    megatron_fsdp_enable_fine_grained_param_gather: bool = False
    """If set to True, enables fine-grained parameter gathering for Megatron-FSDP.
      This feature increases the overlap between parameter all-gather and forward computation,
      at the cost of more frequent communication calls.
      For MXFP8, this approach helps save memory during fine-grained activation
      recomputation, because MXFP8 forward and backward passes use different
      parameter representations (rowwise data for forward, colwise data for backward).
      In this mode, only the rowwise parameters of modules involved in recomputation
      will be unsharded.
    """

    megatron_fsdp_padded_shards: bool = True
    """Megatron-FSDP v2 only. If true (default), pad each parameter group so every rank
    gets an equal shard. If false, pack the group without padding and split it into
    generally unequal per-rank shards at row boundaries (32-row block boundaries for
    MXFP8), which saves the padding memory and communication but is incompatible with
    nccl_ub (symmetric memory).
    """

    megatron_fsdp_max_pool_double_buffer: bool = False
    """
    Builds a double buffer maxpool that can be recycled across asymmetric / hybrid
    FSDP units, instead of the symmetrical FixedPoolAllocator that requires exact
    parity between FSDP units, when using fsdp_double_buffer=True. Enables NCCL
    user buffer registration and CUDA graph replay for models with asymmetrical
    FSDP units, such as models with hybrid architectures (e.g. Mamba and MoE).
    """

    wgrad_stream: bool = False
    """If true, every bucket group's gradient reduce-scatter / all-reduce is issued from one
       low-priority side stream, the WGRAD stream (megatron/core/distributed/wgrad_stream.py),
       after it waited on the compute stream, and the compute stream joins the WGRAD stream at
       the end of the backward (`finish_grad_sync`). Weight-gradient producers can then issue
       their GEMMs on the WGRAD stream as soon as their inputs are ready, without the backward's
       dgrad chain waiting for them; the collectives still wait for them. Requires
       overlap_grad_reduce, a single distributed-optimizer instance and no Megatron-FSDP.
       Off: unchanged."""

    wgrad_stream_capture_priority: Optional[int] = -1
    """With `wgrad_stream`: the CUDA stream priority (torch convention, lower = higher) of the
       full-iteration CUDA graph's capture stream, i.e. of the dgrad chain in the captured
       iteration. -1 (one above the default, the WGRAD stream's) lets the chain's kernels win
       the SMs over pending wgrad work. None leaves the capture stream unchanged."""

    wgrad_stream_dense: bool = True
    """With `wgrad_stream`: the wgrad GEMMs of Transformer Engine Linear / LayerNormLinear
       modules outside the MoE experts (attention qkv / proj, dense MLP) run on the WGRAD
       stream (needs gradient_accumulation_fusion)."""

    wgrad_stream_experts: bool = True
    """With `wgrad_stream`: the grouped wgrad GEMMs of the MoE experts (Transformer Engine
       GroupedLinear modules and the te.ops GroupedLinear ops of the fused grouped MLP) run on
       the WGRAD stream."""

    wgrad_stream_router: bool = True
    """With `wgrad_stream`: the MoE router's gating-linear wgrad runs on the WGRAD stream."""

    wgrad_stream_output_layer_chunks: int = 1
    """With `wgrad_stream`, the GPT output layer's wgrad (Megatron's fused accumulation path):
       0 keeps it on the compute stream; 1 runs the same single GEMM on the WGRAD stream
       (bitwise equal); N > 1 splits it into N blocks of vocabulary rows, issued one after each
       layer's FC2 wgrad and the rest before the output weight's grad reduce (not bitwise: other
       GEMM kernels). See also TransformerConfig.output_layer_late_grad_reduce."""

    wgrad_stream_keep_alive_layers: int = 2
    """With `wgrad_stream`: the inputs of the wgrads issued on the WGRAD stream are released
       (the compute stream waits on their completion) once this many newer layers (FC2 wgrads)
       were issued, and all at the end of the backward. Larger: fewer cross-stream waits, more
       memory held."""

    wgrad_stream_hold: Tuple[str, ...] = ()
    """With `wgrad_stream`: wgrad roles ("qkv", "proj", "fc1", "fc2", "router") issued one wgrad
       later than their dgrad producer (at the next wgrad's issue), e.g. ("proj",) releases the
       attention-projection wgrad under the norm backward instead of the attention backward."""

    hfsdp_param_gather_overlap: bool = False
    """If true, pipeline HFSDP parameter gathers across the DP-Outer and DP-Inner
    communication domains. DP-Inner retains its size-based prefetch policy, while
    DP-Outer is prefetched one additional FSDP unit beyond the DP-Inner frontier.
    Only effective with ``outer_dp_sharding_strategy='optim'``.
    """

    def finalize(self) -> None:
        """Resolve local defaults after recipe edits and before wrapper construction.

        Training containers first derive optimizer-owned fields. Standalone MCore
        wrappers also call this method; repeated calls preserve resolved settings.
        """
        self._canonicalize()
        self.validate()

    def _canonicalize(self) -> None:
        """Resolve local defaults and aliases after recipe edits."""
        if self.expert_num_distributed_optimizer_instances is None:
            self.expert_num_distributed_optimizer_instances = (
                self.num_distributed_optimizer_instances
            )
        if self.expert_data_parallel_sharding_strategy is None:
            self.expert_data_parallel_sharding_strategy = self.data_parallel_sharding_strategy
        if self.expert_outer_dp_sharding_strategy is None:
            # Experts without an outer axis cannot inherit a dense outer sharding strategy.
            only_dense_outer = (
                self.expert_num_distributed_optimizer_instances
                <= 1
                < self.num_distributed_optimizer_instances
            )
            self.expert_outer_dp_sharding_strategy = (
                "no_shard" if only_dense_outer else self.outer_dp_sharding_strategy
            )
        if self.megatron_fsdp_max_pool_double_buffer:
            self.fsdp_double_buffer = True
        if self.use_megatron_fsdp and self.megatron_fsdp_version == 1 and self.nccl_ub:
            self.fsdp_double_buffer = True
        if self.fp4_expert_param_gather:
            self.fp4_expert_param_layout = True
        self.wgrad_stream_hold = tuple(self.wgrad_stream_hold)

    def validate(self) -> None:
        """Check user settings without mutation, including edits after construction.

        Optimizer-owned buffer policy may still be stale here. Its resolved layout
        is checked by the training container and at DDP wrapper construction.
        Unresolved defaults are checked without requiring canonicalization first.
        """
        for name in (
            "data_parallel_sharding_strategy",
            "expert_data_parallel_sharding_strategy",
            "outer_dp_sharding_strategy",
            "expert_outer_dp_sharding_strategy",
        ):
            value = getattr(self, name)
            if value is None and name == "expert_data_parallel_sharding_strategy":
                value = self.data_parallel_sharding_strategy
            if value is None and name == "expert_outer_dp_sharding_strategy":
                value = self.outer_dp_sharding_strategy
            if value not in _SHARDING_STRATEGIES:
                raise ValueError(
                    f"{name} must be one of {list(_SHARDING_STRATEGIES)}, got {value!r}."
                )
        if (
            self.expert_num_distributed_optimizer_instances is not None
            and self.expert_num_distributed_optimizer_instances
            != self.num_distributed_optimizer_instances
            and not (self.use_megatron_fsdp and self.megatron_fsdp_version == 2)
        ):
            raise ValueError(
                "expert_num_distributed_optimizer_instances can only differ with MFSDP v2."
            )
        if self.use_megatron_fsdp and self.grad_reduce_in_fp32:
            if self.megatron_fsdp_main_grads_dtype != torch.float32:
                raise ValueError(
                    "grad_reduce_in_fp32=True with Megatron-FSDP requires "
                    "megatron_fsdp_main_grads_dtype=torch.float32 for FP32 accumulation. "
                    "The legacy flag does not override MFSDP dtypes. Set this explicitly "
                    "or set grad_reduce_in_fp32=False to use the configured precision policy."
                )
            if self.megatron_fsdp_grad_comm_dtype not in (None, torch.float32):
                raise ValueError(
                    "grad_reduce_in_fp32=True with Megatron-FSDP requires "
                    "megatron_fsdp_grad_comm_dtype=torch.float32 or None "
                    "(inherit the FP32 main-gradient dtype) for FP32 communication. "
                    "The legacy flag does not override MFSDP dtypes. Set this explicitly "
                    "or set grad_reduce_in_fp32=False to use the configured precision policy."
                )
        if self.megatron_fsdp_version not in (1, 2):
            raise ValueError("megatron_fsdp_version must be either 1 or 2")
        if self.overlap_outer_communication:
            if not self.use_megatron_fsdp:
                raise ValueError("overlap_outer_communication requires Megatron-FSDP.")
            if self.megatron_fsdp_version != 2:
                raise ValueError("overlap_outer_communication requires Megatron-FSDP v2.")

        if self.nccl_ub and not is_torch_min_version("2.11.0a0"):
            if 'expandable_segments:True' in os.getenv('PYTORCH_CUDA_ALLOC_CONF', '').split(','):
                raise ValueError(
                    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is currently not supported "
                    "with nccl_ub due to compatibility issue with torch.cuda.MemPool API."
                )

        if len(self.param_name_patterns_for_fp32_local_accumulation) > 0:
            assert not self.grad_reduce_in_fp32, (
                "Only need to explicitly specify param_name patterns for FP32 local accumulation "
                "if .main_grads aren't already in FP32"
            )

        if self.num_buckets is not None:
            if not self._bucket_size_resolved:
                assert self.bucket_size is None, "Cannot specify both num_buckets and bucket_size"
            assert self.num_buckets > 0, "num_buckets must be greater than 0"

        if self.max_in_flight_grad_reduces is not None:
            assert self.max_in_flight_grad_reduces >= 1, "max_in_flight_grad_reduces must be >= 1"
            assert (
                self.overlap_grad_reduce
            ), "max_in_flight_grad_reduces requires overlap_grad_reduce=True"
            assert (
                self.num_distributed_optimizer_instances == 1
            ), "max_in_flight_grad_reduces requires num_distributed_optimizer_instances == 1"
            assert (
                not self.use_megatron_fsdp
            ), "max_in_flight_grad_reduces applies to DistributedDataParallel bucket groups only"

        if self.wgrad_stream:
            unsupported = {
                "overlap_grad_reduce=False": not self.overlap_grad_reduce,
                "num_distributed_optimizer_instances > 1": (
                    self.num_distributed_optimizer_instances > 1
                ),
                "use_megatron_fsdp": self.use_megatron_fsdp,
                "delay_wgrad_compute": self.delay_wgrad_compute,
            }
            enabled = [name for name, value in unsupported.items() if value]
            if enabled:
                raise ValueError("wgrad_stream is not supported with: " + ", ".join(enabled))
        if self.wgrad_stream_output_layer_chunks < 0:
            raise ValueError("wgrad_stream_output_layer_chunks must be >= 0")
        if self.wgrad_stream_keep_alive_layers < 0:
            raise ValueError("wgrad_stream_keep_alive_layers must be >= 0")
        unknown = set(self.wgrad_stream_hold) - {"qkv", "proj", "fc1", "fc2", "router"}
        if unknown:
            raise ValueError(f"wgrad_stream_hold: unknown wgrad roles {sorted(unknown)}")

    def resolve_bucket_size(self, *, num_parameters: int, data_parallel_size: int) -> None:
        """Resolve buckets in place after model construction and process-group setup.

        Repeated calls with the same inputs preserve the resolved value. num_buckets,
        when provided, remains authoritative. An explicit or previously resolved
        bucket_size is otherwise retained. Per-chunk bucketing overrides stay local
        to the wrappers and must not overwrite this run-wide setting.
        Re-resolution is supported before wrapper construction, not after buffers exist.
        """
        if self.num_buckets is not None:
            assert self.num_buckets > 0, "num_buckets must be greater than 0"
            if not self._bucket_size_resolved:
                assert self.bucket_size is None, "Cannot specify both num_buckets and bucket_size"
            bucket_size = num_parameters // self.num_buckets
        elif self.bucket_size is None:
            bucket_size = max(40000000, 1000000 * data_parallel_size)
        else:
            bucket_size = self.bucket_size
        self.bucket_size = bucket_size if self.overlap_grad_reduce else None
        self._bucket_size_resolved = True

    def to_cfg_dict(self) -> dict:
        """Include the resolution marker when saving the otherwise public config."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            **{
                key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()
            },
        }
