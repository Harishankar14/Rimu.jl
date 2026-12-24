"""
    abstract type LoadBalancingStrategy

Abstract supertype for active MPI load-balancing strategies used by [`LoadBalancer`](@ref)
and [`LoadBalancedCommunicator`](@ref).

Concrete implementations:
* [`GlobalGreedyBalance`](@ref): global min-migration reassignment of virtual hash buckets
  from overloaded to underloaded ranks, optionally prioritizing intra-node shared-memory
  transfers.
* [`AgentDiffusiveBalance`](@ref): decentralized neighborhood diffusive balancing over a
  sparse topology-aware agent graph (intra-node peers + logarithmic-degree inter-node
  chordal links).
"""
abstract type LoadBalancingStrategy end

"""
    GlobalGreedyBalance(;
        topology_aware = true,
        empty_bucket_prior = 0.05,
        target_tolerance = 0.02,
    ) <: LoadBalancingStrategy

Active load-balancing strategy that reassigns virtual hash buckets from overloaded MPI ranks
to underloaded ranks whenever the peak-to-mean load imbalance exceeds the configured
threshold.

See also [`LoadBalancingStrategy`](@ref), [`AgentDiffusiveBalance`](@ref),
[`LoadBalancer`](@ref).
"""
struct GlobalGreedyBalance <: LoadBalancingStrategy
    topology_aware::Bool
    empty_bucket_prior::Float64
    target_tolerance::Float64

    function GlobalGreedyBalance(;
        topology_aware::Bool=true,
        empty_bucket_prior::Real=0.05,
        target_tolerance::Real=0.02,
    )
        0 ≤ empty_bucket_prior ≤ 1 ||
            throw(ArgumentError("`empty_bucket_prior` must be in [0, 1], got $empty_bucket_prior"))
        0 ≤ target_tolerance < 1 ||
            throw(ArgumentError("`target_tolerance` must be in [0, 1), got $target_tolerance"))
        return new(topology_aware, Float64(empty_bucket_prior), Float64(target_tolerance))
    end
end

"""
    AgentDiffusiveBalance(;
        damping = 0.5,
        topology_aware = true,
        empty_bucket_prior = 0.05,
    ) <: LoadBalancingStrategy

Agent-based diffusive load-balancing strategy. Each MPI rank acts as a local agent on a
sparse communication graph (combining physical shared-memory intra-node peers with
logarithmic-degree power-of-two inter-node chordal neighbors) and diffuses excess virtual
hash buckets down local load gradients ``L_u > L_v`` with Laplacian-stable damping.

Because bucket migrations only occur along edges of the sparse agent graph, each rank
exchanges migration messages with at most ``O(\\log P)`` peers per rebalancing step.

# Keyword arguments
* `damping = 0.5`: diffusive step size ``\\gamma \\in (0, 1]`` controlling how aggressively
  load gradients are smoothed at each check.
* `topology_aware = true`: include intra-node shared-memory neighbors and prioritize them
  over inter-node edges.
* `empty_bucket_prior = 0.05`: regularization weight (as a fraction of mean bucket load)
  preserving empty hash-space coverage across ranks.

See also [`LoadBalancingStrategy`](@ref), [`GlobalGreedyBalance`](@ref),
[`LoadBalancer`](@ref).
"""
struct AgentDiffusiveBalance <: LoadBalancingStrategy
    damping::Float64
    topology_aware::Bool
    empty_bucket_prior::Float64

    function AgentDiffusiveBalance(;
        damping::Real=0.5,
        topology_aware::Bool=true,
        empty_bucket_prior::Real=0.05,
    )
        0 < damping ≤ 1 ||
            throw(ArgumentError("`damping` must be in (0, 1], got $damping"))
        0 ≤ empty_bucket_prior ≤ 1 ||
            throw(ArgumentError("`empty_bucket_prior` must be in [0, 1], got $empty_bucket_prior"))
        return new(Float64(damping), topology_aware, Float64(empty_bucket_prior))
    end
end

"""
    LoadBalancer(;
        imbalance_threshold = 0.10,
        check_frequency = 100,
        buckets_per_rank = 64,
        load_metric = :walkers,
        strategy = GlobalGreedyBalance(),
        min_walkers_per_rank = 8,
    )

Configuration for active MPI load balancing of [`PDVec`](@ref) operations and
[`ProjectorMonteCarloProblem`](@ref Main.ProjectorMonteCarloProblem) simulations.

A `LoadBalancer` can be passed directly as `communicator = LoadBalancer(...)` when
constructing a [`PDVec`](@ref), or as `load_balancer = LoadBalancer(...)` in
[`ProjectorMonteCarloProblem`](@ref Main.ProjectorMonteCarloProblem), or wrapped explicitly in a
[`LoadBalancedCommunicator`](@ref).

# Keyword arguments
* `imbalance_threshold = 0.10`: dimensionless peak-to-mean overload ratio
  ``(\\max_r L_r - \\bar{L}) / \\bar{L}`` above which bucket migration is triggered.
* `check_frequency = 100`: number of MPI synchronization steps between load-imbalance checks.
* `buckets_per_rank = 64`: target number of virtual hash buckets per MPI rank (rounded up to
  a power of two globally for single-instruction bit-shift lookup).
* `load_metric = :walkers`: per-rank workload model:
  - `:walkers`: ``\\sum_k (1 + |c_k|)``, capturing both per-configuration dictionary/diagonal
    cost and amplitude-proportional spawning work (deterministic for a fixed random seed).
  - `:entries`: number of occupied configurations ``|\\{k\\}|`` on each rank (deterministic).
  - `:work_time`: weights bucket populations by each rank's smoothed measured wall-clock
    spawning time, adapting to heterogeneous or thermally throttled HPC nodes.
* `strategy = GlobalGreedyBalance()`: [`LoadBalancingStrategy`](@ref) used to compute new
  virtual-bucket assignments.
* `min_walkers_per_rank = 8`: skip migration when total global load is smaller than
  `min_walkers_per_rank * mpi_size`, avoiding premature shuffling of tiny populations.

See also [`LoadBalancedCommunicator`](@ref), [`GlobalGreedyBalance`](@ref),
[`AgentDiffusiveBalance`](@ref).
"""
struct LoadBalancer{S<:LoadBalancingStrategy}
    imbalance_threshold::Float64
    check_frequency::Int
    buckets_per_rank::Int
    load_metric::Symbol
    strategy::S
    min_walkers_per_rank::Int
end

function LoadBalancer(;
    imbalance_threshold::Union{Real,Nothing}=nothing,
    variance_threshold::Union{Real,Nothing}=nothing,
    check_frequency::Integer=100,
    buckets_per_rank::Integer=64,
    load_metric::Symbol=:walkers,
    strategy::LoadBalancingStrategy=GlobalGreedyBalance(),
    min_walkers_per_rank::Integer=8,
)
    if isnothing(imbalance_threshold)
        if !isnothing(variance_threshold)
            # Legacy compatibility: map positive threshold values cleanly.
            imbalance_threshold = Float64(variance_threshold) > 1.0 ? 0.10 : max(0.0, Float64(variance_threshold))
        else
            imbalance_threshold = 0.10
        end
    end
    imbalance_threshold ≥ 0 ||
        throw(ArgumentError("`imbalance_threshold` must be non-negative, got $imbalance_threshold"))
    check_frequency ≥ 1 ||
        throw(ArgumentError("`check_frequency` must be ≥ 1, got $check_frequency"))
    buckets_per_rank ≥ 1 ||
        throw(ArgumentError("`buckets_per_rank` must be ≥ 1, got $buckets_per_rank"))
    load_metric ∈ (:walkers, :entries, :work_time) ||
        throw(ArgumentError("`load_metric` must be one of (:walkers, :entries, :work_time), got :$load_metric"))
    min_walkers_per_rank ≥ 0 ||
        throw(ArgumentError("`min_walkers_per_rank` must be ≥ 0, got $min_walkers_per_rank"))

    return LoadBalancer{typeof(strategy)}(
        Float64(imbalance_threshold),
        Int(check_frequency),
        Int(buckets_per_rank),
        load_metric,
        strategy,
        Int(min_walkers_per_rank),
    )
end

function Base.show(io::IO, lb::LoadBalancer)
    print(
        io,
        "LoadBalancer(imbalance_threshold=", lb.imbalance_threshold,
        ", check_frequency=", lb.check_frequency,
        ", buckets_per_rank=", lb.buckets_per_rank,
        ", load_metric=:", lb.load_metric,
        ", strategy=", lb.strategy, ")",
    )
end

"""
    PartitionTable

Immutable snapshot of the virtual-bucket-to-MPI-rank hash partition at a given `epoch`.
The 64-bit key hash is split into:
- top `m_bits` bits selecting a virtual bucket `b in 1:num_buckets`, mapped to an owner MPI
  rank via `bucket_to_rank[b]`, and
- remaining `64 - m_bits` lower bits selecting the local thread segment `s in 1:n_segments`
  independently of which MPI rank owns bucket `b`.
"""
struct PartitionTable
    epoch::Int
    num_buckets::Int
    m_bits::Int
    bucket_shift::Int
    bucket_to_rank::Vector{Int32}
end

function initial_partition_table(mpi_size::Int, buckets_per_rank::Int)
    if mpi_size ≤ 1
        return PartitionTable(0, 1, 0, 64, Int32[0])
    end
    target = max(mpi_size * buckets_per_rank, mpi_size, 2)
    # Clamp to at most 2^20 buckets (~4 MiB table) even for extreme rank counts.
    num_buckets = min(nextpow(2, target), 1 << 20)
    m_bits = trailing_zeros(num_buckets)
    bucket_shift = 64 - m_bits
    bucket_to_rank = Vector{Int32}(undef, num_buckets)
    for b in 1:num_buckets
        bucket_to_rank[b] = Int32(div((b - 1) * mpi_size, num_buckets))
    end
    return PartitionTable(0, num_buckets, m_bits, bucket_shift, bucket_to_rank)
end

@inline function bucket_index(pt::PartitionTable, h::UInt64)
    pt.m_bits == 0 && return 1
    return Int(h >> pt.bucket_shift) + 1
end

@inline function local_segment_index(h::UInt64, m_bits::Int, n_segments::Int)
    n_segments == 1 && return 1
    # Strip the top `m_bits` used for virtual bucket selection so intra-bucket
    # keys remain uniformly distributed across all local thread segments.
    h_loc = (h << m_bits) * 0x9e3779b97f4a7c15
    return (((h_loc % UInt128) * (n_segments % UInt128)) >> 64) % Int + 1
end

@inline function target_rank_and_segment(pt::PartitionTable, k, n_segments::Int)
    h = hash(k)
    b = bucket_index(pt, h)
    r = Int(@inbounds pt.bucket_to_rank[b])
    s = local_segment_index(h, pt.m_bits, n_segments)
    return r, s
end

"""
    discover_node_topology(comm::MPI.Comm) -> Vector{Int32}

Discover physical shared-memory node groups across `comm` using MPI-3 shared-memory
communicator splitting (`MPI.COMM_TYPE_SHARED`). Returns a 0-based dense node index for
each rank `0:(mpi_size - 1)`.
"""
function discover_node_topology(comm::MPI.Comm)
    sz = MPI.Comm_size(comm)
    sz ≤ 1 && return Int32[0]
    rk = MPI.Comm_rank(comm)
    shared_comm = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, rk)
    # Use the world rank of each shared-memory island's local root as its unique label,
    # then compress labels into contiguous 0-based node IDs across all ranks.
    node_leader_ref = Ref(Int32(rk))
    MPI.Bcast!(node_leader_ref, 0, shared_comm)
    node_leader = node_leader_ref[]
    MPI.free(shared_comm)

    all_leaders = MPI.Allgather(node_leader, comm)
    unique_leaders = sort!(unique(all_leaders))
    leader_to_id = Dict{Int32,Int32}(l => Int32(i - 1) for (i, l) in enumerate(unique_leaders))
    return Int32[leader_to_id[l] for l in all_leaders]
end

"""
    build_agent_neighbors(rank::Int, mpi_size::Int, rank_to_node::Vector{Int32}, topology_aware::Bool)

Constructing  a symmetric, connected, logarithmic-degree neighbor list for `rank` (0-based),
ordering intra-node shared-memory peers before inter-node chordal peers.
"""
function build_agent_neighbors(
    rank::Int, mpi_size::Int, rank_to_node::Vector{Int32}, topology_aware::Bool
)
    mpi_size ≤ 1 && return Int[]
    neighbors_set = Set{Int}()

    # Bidirectional ring + power-of-two chordal jumps ensure symmetry and O(log P) diameter
    # for arbitrary (including non-power-of-two) MPI rank counts.
    step = 1
    while step < mpi_size
        push!(neighbors_set, mod(rank + step, mpi_size))
        push!(neighbors_set, mod(rank - step, mpi_size))
        step <<= 1
    end

    if topology_aware
        my_node = rank_to_node[rank + 1]
        for peer in 0:(mpi_size - 1)
            if peer != rank && rank_to_node[peer + 1] == my_node
                push!(neighbors_set, peer)
            end
        end
    end
    delete!(neighbors_set, rank)
    neighbors = collect(neighbors_set)
    my_node = rank_to_node[rank + 1]
    sort!(neighbors; by = p -> (topology_aware && rank_to_node[p + 1] == my_node ? 0 : 1, p))
    return neighbors
end

mutable struct LoadBalancerState{K,V,S<:LoadBalancingStrategy}
    mpi_comm::MPI.Comm
    mpi_rank::Int
    mpi_size::Int
    n_segments::Int
    rank_to_node::Vector{Int32}
    agent_graphs::Vector{Vector{Int}}
    load_balancer::LoadBalancer{S}
    transport::Symbol
    report::Bool
    ata_send::NestedSegmentedBuffer{Pair{K,V}}
    ata_recv::NestedSegmentedBuffer{Pair{K,V}}
    ptp_sends::Vector{SegmentedBuffer{Pair{K,V}}}
    ptp_recv::SegmentedBuffer{Pair{K,V}}
    local_bucket_loads::Vector{Float64}
    global_bucket_loads::Vector{Float64}
    active_partition::PartitionTable
    step::Int
    last_work_time::Float64
    ema_work_time::Float64
    last_imbalance::Float64
    total_rebalances::Int
    total_migrated_buckets::Int
    total_migrated_entries::Int
end

"""
    LoadBalancedCommunicator{K,V}(;
        mpi_comm = MPI.COMM_WORLD,
        n_segments = Threads.nthreads(),
        load_balancer = nothing,
        transport = :alltoall,
        report = false,
        kwargs...,
    ) <: Communicator

MPI [`Communicator`](@ref) with dynamic virtual-bucket load balancing for [`PDVec`](@ref).

Monitors the computational load of every MPI rank during projector Monte Carlo propagation
and dynamically migrates virtual hash buckets from overloaded ranks to underloaded ranks
while preserving single-owner configuration uniqueness (essential for exact walker
annihilation in FCIQMC) and intra-node thread-segment balance.

For convenience, instead of constructing `LoadBalancedCommunicator{K,V}` manually with internal
initiator value types, you can pass a [`LoadBalancer`](@ref) directly as
`PDVec(...; communicator = LoadBalancer(...))` or
`ProjectorMonteCarloProblem(...; load_balancer = LoadBalancer(...))`.

See also [`LoadBalancer`](@ref), [`GlobalGreedyBalance`](@ref),
[`AgentDiffusiveBalance`](@ref), [`Communicator`](@ref).
"""
mutable struct LoadBalancedCommunicator{K,V,S<:LoadBalancingStrategy} <: Communicator
    state::LoadBalancerState{K,V,S}
    partition::PartitionTable
    mpi_rank::Int 
    mpi_size::Int
end

function LoadBalancedCommunicator{K,V}(;
    mpi_comm::MPI.Comm=MPI.COMM_WORLD,
    n_segments::Integer=Threads.nthreads(),
    load_balancer::Union{LoadBalancer,Nothing}=nothing,
    transport::Symbol=:alltoall,
    report::Bool=false,
    kwargs...,
) where {K,V}
    transport ∈ (:alltoall, :pointtopoint) ||
        throw(ArgumentError("`transport` must be `:alltoall` or `:pointtopoint`, got :$transport"))
    n_segs = Int(n_segments)
    n_segs ≥ 1 || throw(ArgumentError("`n_segments` must be ≥ 1, got $n_segs"))

    lb = isnothing(load_balancer) ? LoadBalancer(; kwargs...) : load_balancer
    rk = MPI.Comm_rank(mpi_comm)
    sz = MPI.Comm_size(mpi_comm)
    pt = initial_partition_table(sz, lb.buckets_per_rank)
    rank_to_node = discover_node_topology(mpi_comm)
    topo_aware = hasproperty(lb.strategy, :topology_aware) ? lb.strategy.topology_aware : true
    agent_graphs = [build_agent_neighbors(r, sz, rank_to_node, topo_aware) for r in 0:(sz - 1)]

    ata_send = NestedSegmentedBuffer{Pair{K,V}}(n_segs)
    ata_recv = NestedSegmentedBuffer{Pair{K,V}}(n_segs)
    ptp_sends = [SegmentedBuffer{Pair{K,V}}() for _ in 1:max(sz - 1, 0)]
    ptp_recv = SegmentedBuffer{Pair{K,V}}()

    st = LoadBalancerState{K,V,typeof(lb.strategy)}(
        mpi_comm,
        rk,
        sz,
        n_segs,
        rank_to_node,
        agent_graphs,
        lb,
        transport,
        report,
        ata_send,
        ata_recv,
        ptp_sends,
        ptp_recv,
        zeros(Float64, pt.num_buckets + 1),
        zeros(Float64, pt.num_buckets + 1),
        pt,
        0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        0,
    )
    return LoadBalancedCommunicator{K,V,typeof(lb.strategy)}(st, pt,rk,sz)
end

@inline function Base.getproperty(c::LoadBalancedCommunicator, sym::Symbol)
    if sym === :state || sym === :partition || sym === :mpi_rank || sym === :mpi_size
        return getfield(c, sym)
    elseif sym === :load_balancer
        return getfield(c, :state).load_balancer
    elseif sym === :mpi_comm
        return getfield(c, :state).mpi_comm
    elseif sym === :mpi_rank
        return getfield(c, :state).mpi_rank
    elseif sym === :mpi_size
        return getfield(c, :state).mpi_size
    elseif sym === :report
        return getfield(c, :state).report
    elseif sym === :transport
        return getfield(c, :state).transport
    else
        return getfield(c, sym)
    end
end

function Base.show(io::IO, c::LoadBalancedCommunicator{K,V}) where {K,V}
    st = c.state
    print(
        io,
        "LoadBalancedCommunicator{$K,$V}(mpi_comm=", st.mpi_comm,
        ", transport=:", st.transport,
        ", report=", st.report,
        ", load_balancer=", st.load_balancer, ")",
    )
end

function Base.deepcopy_internal(c::LoadBalancedCommunicator{K,V,S}, stackdict::IdDict) where {K,V,S}
    if haskey(stackdict, c)
        return stackdict[c]::LoadBalancedCommunicator{K,V,S}
    end
    # Derived replica/copy vectors get their own partition handle while sharing the
    # communicator state (MPI buffers, topology, and active partition).
    new_c = LoadBalancedCommunicator{K,V,S}(c.state, c.partition,c.mpi_rank,c.mpi_size)
    stackdict[c] = new_c
    return new_c
end

@inline clone_communicator(c::Communicator) = c
@inline function clone_communicator(c::LoadBalancedCommunicator{K,V,S}) where {K,V,S}
    return LoadBalancedCommunicator{K,V,S}(c.state, c.partition,c.mpi_rank,c.mpi_size)
end

function adapt_communicator(
    c::LoadBalancedCommunicator{K,V}, ::Type{K2}, ::Type{IW}, n_segments::Int
) where {K,V,K2,IW}
    st = c.state
    if K === K2 && V === IW && st.n_segments == n_segments
        return clone_communicator(c)
    end
    adapted = LoadBalancedCommunicator{K2,IW}(;
        mpi_comm=st.mpi_comm,
        n_segments=n_segments,
        load_balancer=st.load_balancer,
        transport=st.transport,
        report=st.report,
    )
    if adapted.partition.num_buckets == c.partition.num_buckets
        adapted.state.active_partition = c.partition
        adapted.partition = c.partition
    end
    return adapted
end

@inline mpi_rank(c::LoadBalancedCommunicator) = getfield(c,:mpi_rank)
@inline mpi_size(c::LoadBalancedCommunicator) = getfield(c,:mpi_size)
@inline mpi_comm(c::LoadBalancedCommunicator) = getfield(c,:state).mpi_comm
@inline is_distributed(c::LoadBalancedCommunicator) = getfield(c,:mpi_size) > 1

function merge_remote_reductions(c::LoadBalancedCommunicator, op, x)
    c.state.mpi_size == 1 && return x
    return MPI.Allreduce!(Ref(x), op, c.state.mpi_comm)[]
end

@inline function target_segment(c::LoadBalancedCommunicator, k, num_segments::Int)
    if getfield(c,:mpi_size) == 1
        return fastrange_hash(k, num_segments), true
    end
    r, s = target_rank_and_segment(getfield(c,:partition),k,num_segments)
    return s, (r == getfield(c,:mpi_rank))
end

@inline function target_row(c::LoadBalancedCommunicator, k, nrows::Int, n_local::Int)
    getfield(c,:mpi_size) == 1 && return fastrange_hash(k,nrows)
    r, s = target_rank_and_segment(getfield(c, :partition), k, n_local)
    return r * n_local + s
end

@inline record_work_time!(::Communicator, ::Float64) = nothing
@inline function record_work_time!(c::LoadBalancedCommunicator, dt::Float64)
    st = c.state
    st.last_work_time = dt
    st.ema_work_time = st.ema_work_time == 0.0 ? dt : (0.7 * st.ema_work_time + 0.3 * dt)
    return nothing
end

@inline sync_working_memory_partition!(w) = _sync_wm_partition!(w.communicator, w)
@inline _sync_wm_partition!(::Communicator, _) = nothing
@inline function _sync_wm_partition!(c::LoadBalancedCommunicator, w)
    active_pt = c.state.active_partition
    c.partition = active_pt
    for col in w.columns
        col.communicator.partition = active_pt
    end
    return nothing
end

@inline sync_target_partition!(dst, src_wm) = _sync_target_partition!(dst.communicator, src_wm.communicator)
@inline _sync_target_partition!(::Communicator, ::Communicator) = nothing
@inline function _sync_target_partition!(dst_c::LoadBalancedCommunicator, wm_c::LoadBalancedCommunicator)
    dst_c.partition = wm_c.state.active_partition
    return nothing
end

@inline sync_overwrite_partition!(dst, src) = _sync_overwrite_partition!(dst.communicator, src.communicator)
@inline _sync_overwrite_partition!(::Communicator, ::Communicator) = nothing
@inline function _sync_overwrite_partition!(dst_c::LoadBalancedCommunicator, src_c::LoadBalancedCommunicator)
    if dst_c.state === src_c.state
        dst_c.partition = src_c.partition
    end
    return nothing
end

###
### Workload measurement & imbalance metric
###

@inline _entry_amplitude(::Type{V}, w::AbstractInitiatorValue{V}) where {V} = abs(convert(V, w))
@inline _entry_amplitude(::Type{V}, w) where {V} = abs(w)

"""
    compute_imbalance(rank_loads::AbstractVector{<:Real}) -> Float64

Returns the dimensionless peak-to-mean load imbalance ``(\\max_r L_r - \\bar{L}) / \\bar{L}``
across MPI ranks, or `0.0` when total load is zero.
"""
function compute_imbalance(rank_loads::AbstractVector{<:Real})
    isempty(rank_loads) && return 0.0
    mean_load = mean(rank_loads)
    mean_load ≤ 0 && return 0.0
    max_load = maximum(rank_loads)
    return (max_load - mean_load) / mean_load
end

function gather_global_bucket_loads!(
    st::LoadBalancerState{K,W}, w::PDWorkingMemory{K,V,W}
) where {K,V,W}
    pt = st.active_partition
    B = pt.num_buckets
    local_buf = st.local_bucket_loads
    global_buf = st.global_bucket_loads
    fill!(local_buf, 0.0)

    metric = st.load_balancer.load_metric
    local_structural_sum = 0.0
    for seg in local_segments(w)
        for (k, val) in seg
            b = bucket_index(pt, hash(k))
            weight = metric === :entries ? 1.0 : (1.0 + Float64(_entry_amplitude(V, val)))
            @inbounds local_buf[b] += weight
            local_structural_sum += weight
        end
    end

    if metric === :work_time
        # Attribute this rank's smoothed measured CPU spawn time across its buckets
        # proportional to each bucket's structural weight.
        t_work = max(st.ema_work_time, 1e-9)
        if local_structural_sum > 0
            scale_factor = t_work / local_structural_sum
            @inbounds for b in 1:B
                local_buf[b] *= scale_factor
            end
        end
    end

    # Pack unscaled structural count in slot B + 1 so `min_walkers_per_rank` is checked
    # in walker/entry units without requiring a second MPI collective.
    local_buf[B + 1] = local_structural_sum
    MPI.Allreduce!(local_buf, global_buf, +, st.mpi_comm)
    # Ensure slot B + 1 is bitwise identical across >2 ranks regardless of Allreduce tree order.
    if st.mpi_size > 2
        MPI.Bcast!(view(global_buf, (B + 1):(B + 1)), 0, st.mpi_comm)
    end
    return view(global_buf, 1:B), global_buf[B + 1]
end

function aggregate_rank_loads(
    bucket_to_rank::Vector{Int32}, bucket_loads::AbstractVector{Float64}, mpi_size::Int
)
    rank_loads = zeros(Float64, mpi_size)
    @inbounds for b in eachindex(bucket_loads)
        r = Int(bucket_to_rank[b]) + 1
        rank_loads[r] += bucket_loads[b]
    end
    return rank_loads
end

###
### Partition Rebalancing Algorithms (Deterministic across all MPI ranks)
###

function compute_rebalanced_owners(
    strat::GlobalGreedyBalance,
    lb::LoadBalancer,
    pt::PartitionTable,
    bucket_loads::AbstractVector{Float64},
    rank_to_node::Vector{Int32},
    agent_graphs::Vector{Vector{Int}},
    global_structural_sum::Float64=sum(bucket_loads),
)
    P = length(rank_to_node)
    B = pt.num_buckets
    raw_rank_loads = aggregate_rank_loads(pt.bucket_to_rank, bucket_loads, P)
    total_raw = sum(raw_rank_loads)

    if global_structural_sum < lb.min_walkers_per_rank * P || total_raw ≤ 0
        return nothing, compute_imbalance(raw_rank_loads)
    end
    imbalance = compute_imbalance(raw_rank_loads)
    if imbalance ≤ lb.imbalance_threshold
        return nothing, imbalance
    end

    # Effective bucket weights include a small prior on every bucket so empty hash space
    # remains distributed rather than collapsing onto a single rank.
    prior = strat.empty_bucket_prior * (total_raw / B)
    eff_w = Float64[bucket_loads[b] + prior for b in 1:B]
    new_owners = copy(pt.bucket_to_rank)
    eff_rank_loads = aggregate_rank_loads(new_owners, eff_w, P)
    buckets_on_rank = [Int[] for _ in 1:P]
    for b in 1:B
        push!(buckets_on_rank[Int(new_owners[b]) + 1], b)
    end

    mean_eff = mean(eff_rank_loads)
    tol = strat.target_tolerance
    min_buckets = max(1, B ÷ (4 * P))

    overloaded = [r for r in 0:(P - 1) if eff_rank_loads[r + 1] > mean_eff * (1.0 + tol)]
    sort!(overloaded; by = r -> (-eff_rank_loads[r + 1], r))

    underloaded = [r for r in 0:(P - 1) if eff_rank_loads[r + 1] < mean_eff * (1.0 - tol)]
    if isempty(underloaded)
        underloaded = [r for r in 0:(P - 1) if eff_rank_loads[r + 1] < mean_eff]
    end
    isempty(underloaded) && return nothing, imbalance

    changed = false
    for src in overloaded
        excess = eff_rank_loads[src + 1] - mean_eff
        excess ≤ 0 && continue
        src_buckets = buckets_on_rank[src + 1]
        length(src_buckets) ≤ min_buckets && continue

        # Sort candidate buckets descending by effective weight (best-fit decreasing)
        # with deterministic tie-breaking by bucket index.
        sort!(src_buckets; by = b -> (-eff_w[b], b))
        src_node = rank_to_node[src + 1]

        # Order candidate receivers: intra-node underloaded peers first (if topology_aware),
        # then by largest deficit.
        sort!(
            underloaded;
            by = dst -> (
                strat.topology_aware && rank_to_node[dst + 1] == src_node ? 0 : 1,
                -(mean_eff - eff_rank_loads[dst + 1]),
                dst,
            ),
        )

        kept_count = length(src_buckets)
        for b in src_buckets
            kept_count ≤ min_buckets && break
            eff_rank_loads[src + 1] ≤ mean_eff * (1.0 + tol) && break
            wb = eff_w[b]
            src_load = eff_rank_loads[src + 1]

            best_dst = -1
            for dst in underloaded
                dst_load = eff_rank_loads[dst + 1]
                dst_load ≥ mean_eff && continue
                # Strict max-reduction guard: moving bucket `b` from `src` to `dst` must
                # strictly lower max(L_src, L_dst) without reversing the overload.
                if dst_load + wb < src_load - 1e-12 &&
                   (dst_load + wb ≤ mean_eff + 0.5 * (src_load - mean_eff) ||
                    dst_load + wb ≤ src_load - 0.1 * (src_load - dst_load))
                    best_dst = dst
                    break
                end
            end

            if best_dst >= 0
                new_owners[b] = Int32(best_dst)
                eff_rank_loads[src + 1] -= wb
                eff_rank_loads[best_dst + 1] += wb
                kept_count -= 1
                changed = true
            end
        end
    end

    changed || return nothing, imbalance
    return new_owners, imbalance
end

function compute_rebalanced_owners(
    strat::AgentDiffusiveBalance,
    lb::LoadBalancer,
    pt::PartitionTable,
    bucket_loads::AbstractVector{Float64},
    rank_to_node::Vector{Int32},
    agent_graphs::Vector{Vector{Int}},
    global_structural_sum::Float64=sum(bucket_loads),
)
    P = length(rank_to_node)
    B = pt.num_buckets
    raw_rank_loads = aggregate_rank_loads(pt.bucket_to_rank, bucket_loads, P)
    total_raw = sum(raw_rank_loads)

    if global_structural_sum < lb.min_walkers_per_rank * P || total_raw ≤ 0
        return nothing, compute_imbalance(raw_rank_loads)
    end
    imbalance = compute_imbalance(raw_rank_loads)
    if imbalance ≤ lb.imbalance_threshold
        return nothing, imbalance
    end

    prior = strat.empty_bucket_prior * (total_raw / B)
    eff_w = Float64[bucket_loads[b] + prior for b in 1:B]
    new_owners = copy(pt.bucket_to_rank)
    eff_rank_loads = aggregate_rank_loads(new_owners, eff_w, P)
    snapshot_loads = copy(eff_rank_loads)

    buckets_on_rank = [Int[] for _ in 1:P]
    for b in 1:B
        push!(buckets_on_rank[Int(new_owners[b]) + 1], b)
    end

    max_deg = maximum(length, agent_graphs)
    alpha = strat.damping / (max_deg + 1)
    min_buckets = max(1, B ÷ (4 * P))

    # Process agents in deterministic descending load order so heaviest agents shed load first.
    agents = collect(0:(P - 1))
    sort!(agents; by = u -> (-snapshot_loads[u + 1], u))

    changed = false
    for u in agents
        neighbors = agent_graphs[u + 1]
        isempty(neighbors) && continue
        u_buckets = buckets_on_rank[u + 1]
        length(u_buckets) ≤ min_buckets && continue
        sort!(u_buckets; by = b -> (-eff_w[b], b))
        used_mask = falses(length(u_buckets))
        kept_count = length(u_buckets)

        for v in neighbors
            kept_count ≤ min_buckets && break
            grad = snapshot_loads[u + 1] - snapshot_loads[v + 1]
            grad ≤ 0 && continue
            # Desired diffusive flux along edge u -> v
            flux_budget = alpha * grad
            transferred = 0.0

            for (idx, b) in enumerate(u_buckets)
                kept_count ≤ min_buckets && break
                used_mask[idx] && continue
                wb = eff_w[b]
                u_cur = eff_rank_loads[u + 1]
                v_cur = eff_rank_loads[v + 1]
                u_cur ≤ v_cur && break

                # Accept bucket if it fits remaining diffusive flux, or if no finer bucket
                # fit yet and a single coarse bucket reduces the pairwise gap without
                # reversing the overload (strictly decreasing L2 Lyapunov energy).
                if (transferred + wb ≤ flux_budget * 1.25 ||
                    (transferred == 0.0 && wb ≤ 0.9 * (u_cur - v_cur))) &&
                   v_cur + wb < u_cur - 1e-12
                    new_owners[b] = Int32(v)
                    eff_rank_loads[u + 1] -= wb
                    eff_rank_loads[v + 1] += wb
                    transferred += wb
                    used_mask[idx] = true
                    kept_count -= 1
                    changed = true
                    transferred ≥ flux_budget && break
                end
            end
        end
    end

    changed || return nothing, imbalance
    return new_owners, imbalance
end

###
### Sparse Non-Blocking Segment-Preserving Bucket Migration
###

const _MIGRATION_TAG_OFFSETS = 20
const _MIGRATION_TAG_DATA = 21

"""
    exchange_migrating_segments!(
        mpi_comm::MPI.Comm,
        my_rank::Int,
        n_segments::Int,
        seg_dicts,
        ::Type{PairType},
        old_pt::PartitionTable,
        new_pt::PartitionTable,
    ) -> Int

Migrating  all `(k, v)` entries whose virtual bucket changed owner between `old_pt` and
`new_pt`, using sparse non-blocking point-to-point MPI communication ONLY between rank pairs
that actually exchange buckets. Preserves local thread-segment indices `1:n_segments`.
Returns the local count of sent entries.
"""
function exchange_migrating_segments!(
    mpi_comm::MPI.Comm,
    my_rank::Int,
    n_segments::Int,
    seg_dicts,
    ::Type{Pair{K,T}},
    old_pt::PartitionTable,
    new_pt::PartitionTable,
) where {K,T}
    old_map = old_pt.bucket_to_rank
    new_map = new_pt.bucket_to_rank

    send_ranks_set = Set{Int}()
    recv_ranks_set = Set{Int}()
    @inbounds for b in eachindex(old_map)
        o = Int(old_map[b])
        n = Int(new_map[b])
        if o != n
            if o == my_rank
                push!(send_ranks_set, n)
            elseif n == my_rank
                push!(recv_ranks_set, o)
            end
        end
    end

    # Bystander ranks that neither send nor receive any virtual buckets perform zero MPI calls!
    if isempty(send_ranks_set) && isempty(recv_ranks_set)
        return 0
    end

    send_ranks = sort!(collect(send_ranks_set))
    recv_ranks = sort!(collect(recv_ranks_set))

    # Extract migrating keys per destination rank and per local thread segment.
    rank_to_send_idx = Dict{Int,Int}(r => i for (i, r) in enumerate(send_ranks))
    outgoing_per_dest = [[Pair{K,T}[] for _ in 1:n_segments] for _ in 1:length(send_ranks)]
    keys_to_delete = K[]
    sent_entries = 0

    for s in 1:n_segments
        seg = seg_dicts[s]
        isempty(seg) && continue
        empty!(keys_to_delete)
        for (k, v) in seg
            b = bucket_index(new_pt, hash(k))
            dst = Int(@inbounds new_map[b])
            if dst != my_rank
                dest_idx = rank_to_send_idx[dst]
                push!(outgoing_per_dest[dest_idx][s], k => v)
                push!(keys_to_delete, k)
            end
        end
        for k in keys_to_delete
            delete!(seg, k)
        end
        sent_entries += length(keys_to_delete)
    end

    # Post non-blocking offset receives first (exact length `n_segments` known in advance).
    recv_offsets = [Vector{Int}(undef, n_segments) for _ in 1:length(recv_ranks)]
    offset_reqs = Vector{MPI.Request}(undef, length(recv_ranks) + length(send_ranks))
    req_idx = 0

    for (i, src) in enumerate(recv_ranks)
        req_idx += 1
        offset_reqs[req_idx] = MPI.Irecv!(
            recv_offsets[i], mpi_comm; source=src, tag=_MIGRATION_TAG_OFFSETS
        )
    end

    send_buffers = [SegmentedBuffer{Pair{K,T}}() for _ in 1:length(send_ranks)]
    data_reqs = MPI.Request[]

    for (i, dst) in enumerate(send_ranks)
        sbuf = replace_collections!(send_buffers[i], outgoing_per_dest[i])
        req_idx += 1
        offset_reqs[req_idx] = MPI.Isend(
            sbuf.offsets, mpi_comm; dest=dst, tag=_MIGRATION_TAG_OFFSETS
        )
        if !isempty(sbuf.buffer)
            push!(data_reqs, MPI.Isend(sbuf.buffer, mpi_comm; dest=dst, tag=_MIGRATION_TAG_DATA))
        end
    end

    MPI.Waitall(offset_reqs)

    recv_buffers = [SegmentedBuffer{Pair{K,T}}() for _ in 1:length(recv_ranks)]
    recv_data_reqs = MPI.Request[]
    for (i, src) in enumerate(recv_ranks)
        rbuf = recv_buffers[i]
        copy!(rbuf.offsets, recv_offsets[i])
        total_recv = isempty(rbuf.offsets) ? 0 : last(rbuf.offsets)
        resize!(rbuf.buffer, total_recv)
        if total_recv > 0
            push!(
                recv_data_reqs,
                MPI.Irecv!(rbuf.buffer, mpi_comm; source=src, tag=_MIGRATION_TAG_DATA),
            )
        end
    end

    isempty(recv_data_reqs) || MPI.Waitall(recv_data_reqs)
    isempty(data_reqs) || MPI.Waitall(data_reqs)

    # Merge received pairs directly into their preserved local thread segments in parallel.
    for rbuf in recv_buffers
        isempty(rbuf.buffer) && continue
        Folds.foreach(dict_add!, seg_dicts, rbuf)
    end

    return sent_entries
end

function perform_load_balancing!(
    c::LoadBalancedCommunicator{K,W}, w::PDWorkingMemory{K,V,W}
) where {K,V,W}
    st = c.state
    st.mpi_size ≤ 1 && return 0

    global_loads, global_structural_sum = gather_global_bucket_loads!(st, w)
    old_pt = st.active_partition
    new_owners, imbalance = compute_rebalanced_owners(
        st.load_balancer.strategy,
        st.load_balancer,
        old_pt,
        global_loads,
        st.rank_to_node,
        st.agent_graphs,
        global_structural_sum,
    )
    st.last_imbalance = imbalance

    isnothing(new_owners) && return 0

    migrated_buckets = count(b -> old_pt.bucket_to_rank[b] != new_owners[b], 1:old_pt.num_buckets)
    migrated_buckets == 0 && return 0

    new_pt = PartitionTable(
        old_pt.epoch + 1,
        old_pt.num_buckets,
        old_pt.m_bits,
        old_pt.bucket_shift,
        new_owners,
    )

    local_sent = exchange_migrating_segments!(
        st.mpi_comm,
        st.mpi_rank,
        num_columns(w),
        local_segments(w),
        Pair{K,W},
        old_pt,
        new_pt,
    )

    st.active_partition = new_pt
    c.partition = new_pt
    for col in w.columns
        col.communicator.partition = new_pt
    end
    st.total_rebalances += 1
    st.total_migrated_buckets += migrated_buckets
    st.total_migrated_entries += local_sent

    return migrated_buckets
end

"""
    repartition!(v::PDVec, target_pt::PartitionTable) -> v

Migrating entries of `v` in-place from `v.communicator.partition` to `target_pt`. Used
automatically when two `PDVec`s at different partition epochs interact in binary linear
algebra operations (such as `dot`, `add!`, or `isequal`, e.g. across Krylov basis vectors).
"""
function repartition!(v::PDVec{K,V,N}, target_pt::PartitionTable) where {K,V,N}
    c = v.communicator
    c isa LoadBalancedCommunicator || return v
    old_pt = c.partition
    (old_pt === target_pt || c.state.mpi_size ≤ 1) && return v
    if old_pt.bucket_to_rank == target_pt.bucket_to_rank
        c.partition = target_pt
        return v
    end
    exchange_migrating_segments!(
        c.state.mpi_comm,
        c.state.mpi_rank,
        N,
        v.segments,
        Pair{K,V},
        old_pt,
        target_pt,
    )
    c.partition = target_pt
    return v
end

@inline function reconcile_communicators!(l::PDVec, r::PDVec)
    if l.communicator isa LoadBalancedCommunicator &&
       r.communicator isa LoadBalancedCommunicator
        _reconcile_lb_communicators!(l, r)
    end
    return nothing
end

function _reconcile_lb_communicators!(l::PDVec, r::PDVec)
    lc = l.communicator::LoadBalancedCommunicator
    rc = r.communicator::LoadBalancedCommunicator
    (lc.partition === rc.partition) && return nothing
    target_pt = lc.state.active_partition
    lc.partition === target_pt || repartition!(l, target_pt)
    rc.partition === target_pt || repartition!(r, target_pt)
    return nothing
end

###
### Core Communicator Operations: `synchronize_remote!` and `copy_to_local!`
###

function _exchange_spawns_alltoall!(st::LoadBalancerState, w::PDWorkingMemory)
    empty!(st.ata_send)
    for i in 0:(st.mpi_size - 1)
        if i == st.mpi_rank
            append_empty_column!(st.ata_send)
        else
            append_collections!(st.ata_send, remote_segments(w, i))
        end
    end
    mpi_time = @elapsed mpi_exchange_alltoall!(st.ata_send, st.ata_recv, st.mpi_comm)
    for i in 1:st.mpi_size
        Folds.foreach(dict_add!, local_segments(w), view(st.ata_recv, :, i))
    end
    return mpi_time
end

function _exchange_spawns_pointtopoint!(st::LoadBalancerState, w::PDWorkingMemory)
    mpi_time = @elapsed begin
        n_peers = st.mpi_size - 1
        send_reqs = Vector{MPI.Request}(undef, 2 * n_peers)
        req_idx = 0
        for offset in 1:n_peers
            dst_rank = mod(st.mpi_rank + offset, st.mpi_size)
            send_buffer = st.ptp_sends[offset]
            replace_collections!(send_buffer, remote_segments(w, dst_rank))
            req_idx += 1
            send_reqs[req_idx] = MPI.Isend(
                send_buffer.offsets, st.mpi_comm; dest=dst_rank, tag=0
            )
            req_idx += 1
            send_reqs[req_idx] = MPI.Isend(
                send_buffer.buffer, st.mpi_comm; dest=dst_rank, tag=1
            )
        end
        for _ in 1:n_peers
            mpi_recv_any!(st.ptp_recv, st.mpi_comm)
            Folds.foreach(dict_add!, local_segments(w), st.ptp_recv)
        end
        MPI.Waitall(send_reqs)
    end
    return mpi_time
end

function synchronize_remote!(
    c::LoadBalancedCommunicator{K,W}, w::PDWorkingMemory{K,V,W}
) where {K,V,W}
    st = c.state
    st.step += 1

    if st.mpi_size == 1
        if st.report
            return (
                (:mpi_comm_time, :total_comm_time, :lb_imbalance, :lb_migrations),
                (0.0, 0.0, 0.0, 0),
            )
        else
            return (), ()
        end
    end

    migrated_buckets = 0
    mpi_time = 0.0
    comm_time = @elapsed begin
        if st.transport === :alltoall
            mpi_time = _exchange_spawns_alltoall!(st, w)
        else
            mpi_time = _exchange_spawns_pointtopoint!(st, w)
        end

        if st.step % st.load_balancer.check_frequency == 0
            lb_time = @elapsed begin
                migrated_buckets = perform_load_balancing!(c, w)
            end
            mpi_time += lb_time
        end
    end

    if st.report
        return (
            (:mpi_comm_time, :total_comm_time, :lb_imbalance, :lb_migrations),
            (mpi_time, comm_time, st.last_imbalance, migrated_buckets),
        )
    else
        return (), ()
    end
end

function copy_to_local!(
    c::LoadBalancedCommunicator{K,W}, w::PDWorkingMemory{K,V,W}, p::PDVec
) where {K,V,W}
    st = c.state
    st.mpi_size == 1 && return p

    # Record `p`'s exact partition on column 1 so `first_column(w)[k]` locates keys in O(1)
    # even if `p` is at an older partition epoch than `st.active_partition`.
    src_pt = p.communicator isa LoadBalancedCommunicator ? p.communicator.partition : st.active_partition
    w.columns[1].communicator.partition = src_pt

    empty!(st.ata_send)
    append_collections!(st.ata_send, p.segments)
    mpi_exchange_allgather!(st.ata_send, st.ata_recv, st.mpi_comm)

    for i in 1:st.mpi_size
        Folds.foreach(remote_segments(w, i - 1), view(st.ata_recv, :, i)) do seg, buff
            empty!(seg)
            dict_add!(seg, buff)
        end
    end

    return first_column(w)
end

###
### Migration-Safe Frozen Projector for Load-Balanced `PDVec`
###

"""
    LoadBalancedFrozenPDVec{K,V} <: AbstractProjector

Migration-safe frozen projector created by [`freeze`](@ref) on a [`PDVec`](@ref) backed by a
[`LoadBalancedCommunicator`](@ref). Stores the gathered non-zero reference pairs across MPI
ranks so inner products (such as [`ProjectedEnergy`](@ref Main.ProjectedEnergy) and
[`Projector`](@ref Main.Projector)) remain exact across arbitrary future virtual-bucket
migrations without additional per-step MPI transfers.
"""
struct LoadBalancedFrozenPDVec{K,V} <: AbstractProjector
    pairs::Vector{Pair{K,V}}
end

Base.keytype(::LoadBalancedFrozenPDVec{K,V}) where {K,V} = K
Base.valtype(::LoadBalancedFrozenPDVec{K,V}) where {K,V} = V
Base.eltype(::LoadBalancedFrozenPDVec{K,V}) where {K,V} = Pair{K,V}
Base.pairs(fd::LoadBalancedFrozenPDVec) = fd.pairs
Base.length(fd::LoadBalancedFrozenPDVec) = length(fd.pairs)
Base.keys(fd::LoadBalancedFrozenPDVec) = getindex.(fd.pairs, 1)
Base.values(fd::LoadBalancedFrozenPDVec) = getindex.(fd.pairs, 2)
Base.iterate(fd::LoadBalancedFrozenPDVec, args...) = iterate(fd.pairs, args...)
Base.:(==)(a::LoadBalancedFrozenPDVec, b::LoadBalancedFrozenPDVec) = a.pairs == b.pairs
function walkernumber(fd::LoadBalancedFrozenPDVec{K,V}) where {K,V}
    return float(sum(p -> abs(p[2]), fd.pairs; init=zero(real(V))))
end

function gather_all_pairs(dv::PDVec{K,V}) where {K,V}
    c = dv.communicator
    local_ps = Pair{K,V}[]
    for seg in dv.segments
        append!(local_ps, pairs(seg))
    end
    if !is_distributed(c) || mpi_size(c) ≤ 1
        return local_ps
    end
    buf_src = NestedSegmentedBuffer{Pair{K,V}}(1)
    buf_dst = NestedSegmentedBuffer{Pair{K,V}}(1)
    append_collections!(buf_src, (local_ps,))
    mpi_exchange_allgather!(buf_src, buf_dst, mpi_comm(c))
    return copy(buf_dst.buffer)
end

function VectorInterface.inner(fd::LoadBalancedFrozenPDVec, dv::AbstractDVec)
    T = promote_type(valtype(fd), valtype(dv))
    return sum(fd.pairs; init=zero(T)) do (k, v)
        conj(v) * dv[k]
    end
end

function VectorInterface.inner(fd::LoadBalancedFrozenPDVec, dv::PDVec)
    T = promote_type(valtype(fd), valtype(dv))
    res = zero(T)
    for (k, v) in fd.pairs
        seg_id, is_local = target_segment(dv, k)
        if is_local
            res += T(conj(v) * get(dv.segments[seg_id], k, zero(valtype(dv))))
        end
    end
    return merge_remote_reductions(dv.communicator, +, res)
end
