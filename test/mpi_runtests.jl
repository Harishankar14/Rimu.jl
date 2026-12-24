using LinearAlgebra
using Random
using Rimu
using Test
using KrylovKit
using StaticArrays
using MPI

using Rimu.StatsTools
using Rimu.DictVectors: PointToPoint, AllToAll, copy_to_local!, NonInitiatorValue
using Rimu.DictVectors: PDWorkingMemory
using Rimu.Interfaces

const N_REPEATS = 5

"""
    rand_onr(N, M)

Generate random ONR with N particles in M sites.
"""
function rand_onr(N, M)
    result = zeros(MVector{M,Int})
    for _ in 1:N
        result[rand(1:M)] += 1
    end
    return result.data
end

@mpi_root @info "Running MPI tests..."
mpi_allprintln("hello")

# Ignore all printing on ranks other than root. Passing an argument to this script disables
# this.
if isnothing(get(ARGS, 1, nothing)) && mpi_rank() != mpi_root
    redirect_stderr(devnull)
    redirect_stdout(devnull)
end
if !isnothing(get(ARGS, 1, nothing))
    @mpi_root @info "Debug printing enabled"
end

@testset "MPI tests" begin
    @testset "PDVec" begin
        addr = FermiFS2C((1,1,1,0,0,0),(1,1,1,0,0,0))
        ham = HubbardRealSpace(addr)

        dv = DVec(addr => 1.0)
        if mpi_size() > 1
            K = typeof(addr)
            V = Rimu.DictVectors.NonInitiatorValue{Float64}
            for communicator in (
                AllToAll{K,V}(report=true),
                PointToPoint{K,V}(report=true),
                LoadBalancedCommunicator{K,V}(report=true, check_frequency=2, imbalance_threshold=0.02),
                LoadBalancedCommunicator{K,V}(
                    report=true, transport=:pointtopoint, check_frequency=2,
                    imbalance_threshold=0.02, strategy=AgentDiffusiveBalance(),
                ),
            )
                @testset "$(nameof(typeof(communicator)))" begin
                    pv = PDVec(addr => 1.0; communicator)
                    @test pv.communicator isa typeof(communicator)

                    res_dv = eigsolve(ham, dv, 1, :SR; issymmetric=true)
                    res_pv = eigsolve(ham, pv, 1, :SR; issymmetric=true)
                    # `issymmetric` kwarg only needed for pre v1.9 julia versions

                    @test res_pv[2][1].communicator isa typeof(communicator)

                    @test res_dv[1][1] ≈ res_pv[1][1] || res_dv[1][1] ≈ -res_pv[1][1]

                    wm = working_memory(pv)
                    local_copy = DVec(copy_to_local!(wm, res_pv[2][1]))
                    @test res_dv[2][1] ≈ local_copy || res_dv[2][1] ≈ -local_copy

                    dv = copy(res_dv[2][1])
                    pv = copy(res_pv[2][1])
                    @test norm(pv) ≈ 1
                    @test length(pv) == length(dv)
                    @test sum(values(pv)) ≈ sum(values(dv)) ||
                        sum(values(pv)) ≈ -sum(values(dv))
                    normalize!(pv, 1)
                    @test norm(pv, 1) ≈ 1
                    rmul!(pv, 2)
                    @test norm(pv, 1) ≈ 2

                    pv1 = copy(res_pv[2][1])
                    pv2 = mul!(similar(pv), ham, pv)

                    @test dot(pv2, pv1) ≈ dot(pv2, dv)
                    @test dot(pv1, pv2) ≈ dot(dv, pv2)
                    @test dot(freeze(pv2), pv1) ≈ dot(pv2, pv1)
                    @test dot(pv1, freeze(pv2)) ≈ dot(pv1, pv2)

                    @test mpi_size() == mpi_size(pv.communicator)
                    @test_throws DictVectors.CommunicatorError iterate(pairs(pv))

                    local_pairs = collect(pairs(localpart(pv)))
                    local_vals = sum(abs2, values(localpart(pv)))

                    total_len = MPI.Allreduce(length(local_pairs), +, MPI.COMM_WORLD)
                    total_vals = MPI.Allreduce(local_vals, +, MPI.COMM_WORLD)

                    @test total_len == length(dv)
                    @test total_vals == sum(abs2, values(pv))
                end
            end

            @testset "dot" begin
                addr = BoseFS((0,0,10,0,0))
                H = HubbardMom1D(addr)
                D = DensityMatrixDiagonal(1)
                G2 = G2RealSpace(PeriodicBoundaries(5))

                K = typeof(addr)
                V = Rimu.DictVectors.NonInitiatorValue{Float64}
                for communicator in (
                    AllToAll{K,V}(),
                    PointToPoint{K,V}(),
                    LoadBalancedCommunicator{K,V}(check_frequency=1, imbalance_threshold=0.02),
                )
                    @testset "$(nameof(typeof(communicator)))" begin
                        # Need to seed here to get the same random vectors on all ranks.
                        Random.seed!(1)
                        pairs_v = [BoseFS(rand_onr(10, 5)) => 2 - 4rand() for _ in 1:100]
                        pairs_w = [BoseFS(rand_onr(10, 5)) => 2 - 4rand() for _ in 1:20]

                        v = DVec(pairs_v)
                        w = DVec(pairs_w)
                        pv = PDVec(pairs_v; communicator)
                        pw = PDVec(pairs_w; communicator)

                        @test norm(v) ≈ norm(pv)
                        @test length(w) == length(pw)

                        @test dot(v, w) ≈ dot(pv, pw)

                        @test dot(freeze(pw), pv) ≈ dot(w, v) ≈ dot(pw, freeze(pv))
                        @test dot(freeze(pv), pw) ≈ dot(v, w) ≈ dot(pv, freeze(pw))
                        wm = PDWorkingMemory(pv)

                        for op in (H, D)
                            @test dot(v, op, w) ≈ dot(pv, op, pw)
                            @test dot(w, op, v) ≈ dot(pw, op, pv)

                            @test dot(v, op, w) ≈ dot(pv, op, pw, wm)
                            @test dot(w, op, v) ≈ dot(pw, op, pv, wm)

                            pu = op * pv
                            u = op * v
                            @test length(u) == length(pu)
                            @test norm(u, 1) ≈ norm(pu, 1)
                            @test norm(u, 2) ≈ norm(pu, 2)
                            @test norm(u, Inf) ≈ norm(pu, Inf)
                        end
                        # dot only for G2
                        @test dot(v, G2, w) ≈ dot(pv, G2, pw)
                        @test dot(w, G2, v) ≈ dot(pw, G2, pv)

                        @test dot(v, G2, w) ≈ dot(pv, G2, pw, wm)
                        @test dot(w, G2, v) ≈ dot(pw, G2, pv, wm)

                        @test dot(pv, (H, D), pw, wm) == (dot(pv, H, pw), dot(pv, D, pw))
                        @test dot(pv, (H, D), pw) == (dot(pv, H, pw), dot(pv, D, pw))
                    end
                end
            end
        end
    end

    @testset "Ground state energy estimates" begin
        # H1 = HubbardReal1D(BoseFS((1,1,1,1,1,1,1)); u=6.0)
        # E0 = eigvals(Matrix(H1))[1]
        E0 = -4.628524493494574
        mpi_seed!(1000_000_000)

        @testset "Regular FCIQMC with post-steps" begin
            H = HubbardReal1D(BoseFS((1,1,1,1,1,1,1)); u=6.0)
            dv = PDVec(starting_address(H) => 3; style=IsDynamicSemistochastic())

            post_step_strategy = (
                ProjectedEnergy(H, dv),
                SignCoherence(copy(localpart(dv))),
                WalkerLoneliness(),
                Projector(proj_1=Norm2Projector()),
            )
            prob = ProjectorMonteCarloProblem(
                H; start_at=dv, post_step_strategy, last_step=5000, random_seed=17
            )
            df = DataFrame(solve(prob))

            # Shift estimate.
            Es, σs = mean_and_se(df.shift[2000:end])
            s_low, s_high = Es - 3σs, Es + 3σs
            # Projected estimate.
            r = ratio_of_means(df.hproj[2000:end], df.vproj[2000:end])
            p_low, p_high = pquantile(r, [0.0005, 0.9995])

            @test s_low < E0 < s_high
            @test p_low < E0 < p_high
            @test all(-1 .≤ df.coherence .≤ 1)
            @test all(0 .≤ df.loneliness .≤ 1)
        end
        @testset "Initiator FCIQMC" begin
            H = HubbardMom1D(BoseFS((0,0,0,7,0,0,0)); u=6.0)
            addr = starting_address(H)

            dv = PDVec(addr => 3; initiator_threshold=1)
            shift_strategy = DoubleLogUpdate(target_walkers=100)
            prob = ProjectorMonteCarloProblem(
                H; start_at=dv, last_step=5000, shift_strategy, random_seed=13
            )
            df = DataFrame(solve(prob))

            # Shift estimate.
            Es, _ = mean_and_se(df.shift[2000:end])
            @test E0 ≤ Es
        end
        for initiator in (true, false)
            @testset "AllOverlaps with initiator=$initiator" begin
                H = HubbardMom1D(BoseFS((0,0,5,0,0)))
                addr = starting_address(H)
                N = num_particles(addr)
                M = num_modes(addr)

                dv = PDVec(addr => 3; style=IsDynamicSemistochastic(), initiator)

                # Diagonal
                replica_strategy = AllOverlaps(2; operator=ntuple(DensityMatrixDiagonal, M))
                prob = ProjectorMonteCarloProblem(
                    H; start_at=dv, replica_strategy, last_step=10_000, random_seed=13
                )
                df = DataFrame(solve(prob))

                density_sum = sum(1:M) do i
                    top = df[!, Symbol("r1s1_Op", i, "_r2s1")]
                    bot = df.r1s1_dot_r2s1
                    pmean(ratio_of_means(top, bot; skip=5000))
                end
                @test density_sum ≈ N rtol=1e-3

                # Not Diagonal
                ops = ntuple(x -> G2MomCorrelator(x - cld(M, 2)), M)
                replica_strategy = AllOverlaps(2; operator=ops)
                prob = ProjectorMonteCarloProblem(
                    H; start_at=dv, replica_strategy, last_step=10_000, random_seed=13
                )
                df = DataFrame(solve(prob))

                g2s = map(1:M) do i
                    top = df[!, Symbol("r1s1_Op", i, "_r2s1")]
                    bot = df.r1s1_dot_r2s1
                    pmean(ratio_of_means(top, bot; skip=5000))
                end
                for i in 1:cld(M, 2)
                    @test real(g2s[i]) ≈ real(g2s[end - i + 1]) rtol=1e-3
                    @test imag(g2s[i]) ≈ -imag(g2s[end - i + 1]) rtol=1e-3
                end
                @test real(sum(g2s)) ≈ N^2 rtol=1e-2
                @test imag(sum(g2s)) ≈ 0 atol=1e-3
            end
        end
    end

    @testset "Active MPI Load Balancing" begin
        if mpi_size() > 1
            addr = BoseFS((2, 2, 2, 1, 1, 0, 0))
            H = HubbardReal1D(addr; u=4.0)

            for (label, strat, transport, metric) in (
                ("GlobalGreedy + alltoall + walkers", GlobalGreedyBalance(), :alltoall, :walkers),
                ("AgentDiffusive + pointtopoint + entries", AgentDiffusiveBalance(damping=0.6), :pointtopoint, :entries),
                ("GlobalGreedy + alltoall + work_time", GlobalGreedyBalance(), :alltoall, :work_time),
            )
                @testset "$label" begin
                    lb = LoadBalancer(
                        imbalance_threshold=0.05,
                        check_frequency=2,
                        buckets_per_rank=32,
                        load_metric=metric,
                        strategy=strat,
                        min_walkers_per_rank=2,
                    )
                    K = typeof(addr)
                    IW = Rimu.DictVectors.NonInitiatorValue{Float64}
                    comm = LoadBalancedCommunicator{K,IW}(;
                        load_balancer=lb, transport=transport, report=true
                    )

                    # Skew the initial partition so rank 0 starts owning almost all virtual
                    # buckets (creating genuine >7x imbalance across entries, walkers, and CPU work_time).
                    B = comm.partition.num_buckets
                    skewed_owners = fill(Int32(0), B)
                    for r in 1:(mpi_size() - 1)
                        skewed_owners[B - r + 1] = Int32(r)
                    end
                    skewed_pt = Rimu.DictVectors.PartitionTable(
                        0, B, comm.partition.m_bits, comm.partition.bucket_shift, skewed_owners
                    )
                    comm.state.active_partition = skewed_pt
                    comm.partition = skewed_pt

                    basis_dv = H * (H * DVec(addr => 1.0))
                    rank0_pairs = [
                        k => v for (k, v) in pairs(basis_dv)
                        if Rimu.DictVectors.target_rank_and_segment(skewed_pt, k, 1)[1] == 0
                    ]
                    @test length(rank0_pairs) ≥ 8

                    pv = PDVec(rank0_pairs; communicator=comm)
                    dv = DVec(rank0_pairs)

                    # Snapshot before any rebalancing to test cross-epoch vector reconciliation!
                    pv_epoch0 = copy(pv)
                    dv_epoch0 = copy(dv)

                    init_local_len = length(localpart(pv))
                    init_counts = MPI.Allgather(init_local_len, mpi_comm())
                    @test init_counts[1] == length(rank0_pairs)
                    @test all(==(0), init_counts[2:end])

                    wm = PDWorkingMemory(pv)
                    for step_idx in 1:6
                        pv = mul!(similar(pv), H, pv, wm)
                        dv = H * dv
                    end

                    # Rebalancing must have triggered and distributed entries across all ranks
                    @test pv.communicator.state.total_rebalances > 0
                    @test pv.communicator.state.total_migrated_buckets > 0
                    balanced_counts = MPI.Allgather(length(localpart(pv)), mpi_comm())
                    @test all(>(0), balanced_counts)

                    # Exact mathematical equivalence & single-owner invariant (no duplicate keys!)
                    @test sum(balanced_counts) == length(dv)
                    @test length(pv) == length(dv)
                    @test norm(pv, 1) ≈ norm(dv, 1)
                    @test norm(pv, 2) ≈ norm(dv, 2)
                    @test DVec(copy_to_local!(wm, pv)) ≈ dv

                    # Persistence test: run 1 non-rebalancing step (step 7, since check_frequency=2)
                    # and verify non-root ranks retain their migrated partition & workload!
                    epoch_at_6 = pv.communicator.partition.epoch
                    pv = mul!(similar(pv), H, pv, wm)
                    dv = H * dv
                    @test pv.communicator.partition.epoch == epoch_at_6
                    persisted_counts = MPI.Allgather(length(localpart(pv)), mpi_comm())
                    @test all(>(0), persisted_counts)
                    @test sum(persisted_counts) == length(dv)
                    @test norm(pv, 2) ≈ norm(dv, 2)

                    # Cross-epoch binary linear algebra reconciliation (`pv_epoch0` vs `pv`)
                    @test pv_epoch0.communicator.partition.epoch == 0
                    @test dot(pv_epoch0, pv) ≈ dot(dv_epoch0, dv)
                    @test pv_epoch0.communicator.partition.epoch == pv.communicator.partition.epoch
                end
            end

            @testset "Load-balanced FCIQMC energy & observables" begin
                E0 = -4.628524493494574
                mpi_seed!(1000_000_000)
                H_fci = HubbardReal1D(BoseFS((1,1,1,1,1,1,1)); u=6.0)
                K = typeof(starting_address(H_fci))
                IW = Rimu.DictVectors.NonInitiatorValue{Float64}
                comm = LoadBalancedCommunicator{K,IW}(
                    check_frequency=50, imbalance_threshold=0.08, report=true
                )
                dv = PDVec(starting_address(H_fci) => 3.0; style=IsDynamicSemistochastic(), communicator=comm)

                post_step_strategy = (
                    ProjectedEnergy(H_fci, dv),
                    SignCoherence(copy(localpart(dv))),
                    WalkerLoneliness(),
                    Projector(proj_1=Norm2Projector()),
                )
                prob = ProjectorMonteCarloProblem(
                    H_fci; start_at=dv, post_step_strategy, last_step=5000, random_seed=17
                )
                sim = solve(prob)
                df = DataFrame(sim)

                @test :lb_imbalance ∈ propertynames(df)
                @test :lb_migrations ∈ propertynames(df)

                Es, σs = mean_and_se(df.shift[2000:end])
                @test (Es - 3.5σs) < E0 < (Es + 3.5σs)
                r = ratio_of_means(df.hproj[2000:end], df.vproj[2000:end])
                p_low, p_high = pquantile(r, [0.0005, 0.9995])
                @test p_low < E0 < p_high
                @test all(-1 .≤ df.coherence .≤ 1)

                # Test `load_balancer` keyword directly on ProjectorMonteCarloProblem with AllOverlaps
                H_ov = HubbardMom1D(BoseFS((0,0,5,0,0)))
                M = num_modes(starting_address(H_ov))
                prob_ov = ProjectorMonteCarloProblem(
                    H_ov;
                    load_balancer=LoadBalancer(
                        check_frequency=100, strategy=AgentDiffusiveBalance()
                    ),
                    replica_strategy=AllOverlaps(2; operator=ntuple(DensityMatrixDiagonal, M)),
                    last_step=4000,
                    random_seed=19,
                )
                df_ov = DataFrame(solve(prob_ov))
                density_sum = sum(1:M) do i
                    top = df_ov[!, Symbol("r1s1_Op", i, "_r2s1")]
                    bot = df_ov.r1s1_dot_r2s1
                    pmean(ratio_of_means(top, bot; skip=2000))
                end
                @test density_sum ≈ 5 rtol=2e-2
            end
        end
    end

    @testset "RimuIO" begin
        @testset "save_state, load_state" begin
            file = joinpath(mktempdir(), "tmp.arrow")
            @mpi_root rm(file; force=true)

            @testset "vectors" begin
                ham = HubbardReal1D(BoseFS(1,1,1,1,1))

                pdvec = ham * PDVec([BoseFS(1,1,1,1,1) => 1.0, BoseFS(0,3,0,1,1) => ℯ])
                save_state(file, pdvec)
                output, _ = load_state(file)
                @test output == pdvec
                @test output isa PDVec

                @mpi_root rm(file)
            end
        end
    end

    # Make sure all ranks came this far.
    @testset "Finish" begin
        # MPI.jl currently doesn't properly map logical operators (MPI v0.20.8)
        @test MPI.Allreduce(true, MPI.LAND, mpi_comm())
        # @test MPI.Allreduce(true, &, mpi_comm())
    end
end

if mpi_rank() ≠ mpi_root
    redirect_stderr(stderr)
    redirect_stdout(stdout)
end
