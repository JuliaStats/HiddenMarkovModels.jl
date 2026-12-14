using Distributions
using HiddenMarkovModels
import HiddenMarkovModels as HMMs
using HiddenMarkovModels: LightDiagNormal, LightCategorical
using HMMTest
using LinearAlgebra
using Random: Random, AbstractRNG, default_rng, seed!
using SparseArrays
using StableRNGs
using Test

TEST_SUITE = get(ENV, "JULIA_HMM_TEST_SUITE", "Standard")

## Settings

T, K = 100, 200

init = [0.4, 0.6]
init_guess = [0.5, 0.5]

trans = [0.7 0.3; 0.3 0.7]
trans_guess = [0.6 0.4; 0.4 0.6]

p = [[0.8, 0.2], [0.2, 0.8]]
p_guess = [[0.7, 0.3], [0.3, 0.7]]

μ = [-ones(2), +ones(2)]
μ_guess = [-0.8 * ones(2), +0.8 * ones(2)]

σ = ones(2)

rng = StableRNG(63)
control_seqs = [fill(nothing, rand(rng, T:(2T))) for k in 1:K];
control_seq = reduce(vcat, control_seqs);
seq_ends = cumsum(length.(control_seqs));

## Uncontrolled

@testset verbose = true "Normal" begin
    dists = [Normal(μ[1][1]), Normal(μ[2][1])]
    dists_guess = [Normal(μ_guess[1][1]), Normal(μ_guess[2][1])]

    hmm = HMM(init, trans, dists)
    hmm_guess = HMM(init_guess, trans_guess, dists_guess)

    rng = StableRNG(63)
    if TEST_SUITE == "HMMBase"
        test_identical_hmmbase(rng, hmm, T; hmm_guess)
    else
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
        test_type_stability(rng, hmm, control_seq; seq_ends, hmm_guess)
        test_allocations(rng, hmm, control_seq; seq_ends, hmm_guess)
    end
end

@testset verbose = true "DiagNormal" begin
    dists = [MvNormal(μ[1], Diagonal(abs2.(σ))), MvNormal(μ[2], Diagonal(abs2.(σ)))]
    dists_guess = [
        MvNormal(μ_guess[1], Diagonal(abs2.(σ))), MvNormal(μ_guess[2], Diagonal(abs2.(σ)))
    ]

    hmm = HMM(init, trans, dists)
    hmm_guess = HMM(init_guess, trans_guess, dists_guess)

    rng = StableRNG(63)
    if TEST_SUITE == "HMMBase"
        test_identical_hmmbase(rng, hmm, T; hmm_guess)
    else
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
        test_type_stability(rng, hmm, control_seq; seq_ends, hmm_guess)
    end
end

@testset verbose = true "LightCategorical" begin
    dists = [LightCategorical(p[1]), LightCategorical(p[2])]
    dists_guess = [LightCategorical(p_guess[1]), LightCategorical(p_guess[2])]

    hmm = HMM(init, trans, dists)
    hmm_guess = HMM(init_guess, trans_guess, dists_guess)

    rng = StableRNG(63)
    if TEST_SUITE != "HMMBase"
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
        test_type_stability(rng, hmm, control_seq; seq_ends, hmm_guess)
        test_allocations(rng, hmm, control_seq; seq_ends, hmm_guess)
    end
end

@testset verbose = true "LightDiagNormal" begin
    dists = [LightDiagNormal(μ[1], σ), LightDiagNormal(μ[2], σ)]
    dists_guess = [LightDiagNormal(μ_guess[1], σ), LightDiagNormal(μ_guess[2], σ)]

    hmm = HMM(init, trans, dists)
    hmm_guess = HMM(init_guess, trans_guess, dists_guess)

    rng = StableRNG(63)
    if TEST_SUITE != "HMMBase"
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
        test_type_stability(rng, hmm, control_seq; seq_ends, hmm_guess)
        test_allocations(rng, hmm, control_seq; seq_ends, hmm_guess)
    end
end

@testset verbose = true "Normal (sparse)" begin
    dists = [Normal(μ[1][1]), Normal(μ[2][1])]
    dists_guess = [Normal(μ_guess[1][1]), Normal(μ_guess[2][1])]

    hmm = HMM(init, sparse(trans), dists)
    hmm_guess = HMM(init_guess, trans_guess, dists_guess)

    rng = StableRNG(63)
    if TEST_SUITE == "HMMBase"
        test_identical_hmmbase(rng, hmm, T; hmm_guess)
    else
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
        test_type_stability(rng, hmm, control_seq; seq_ends, hmm_guess)
        @test_skip test_allocations(rng, hmm, control_seq; seq_ends, hmm_guess)
    end
end

# Some sparse matrices apply unary broadcasts to their stored entries only.
struct StoredEntryMatrix{T} <: AbstractSparseMatrix{T,Int}
    entries::SparseMatrixCSC{T,Int}
end

Base.size(A::StoredEntryMatrix) = size(A.entries)
Base.getindex(A::StoredEntryMatrix, i::Int, j::Int) = A.entries[i, j]

function Base.Broadcast.broadcasted(::typeof(log), A::StoredEntryMatrix)
    entries = copy(A.entries)
    nonzeros(entries) .= log.(nonzeros(A.entries))
    return StoredEntryMatrix(entries)
end

function Base.Broadcast.broadcasted(::typeof(log), A::Transpose{<:Any,<:StoredEntryMatrix})
    return transpose(log.(parent(A)))
end

struct UniformHMM <: AbstractHMM
    n::Int
end

HMMs.initialization(hmm::UniformHMM) = HMMs.Fill(inv(hmm.n), hmm.n)
HMMs.transition_matrix(hmm::UniformHMM) = HMMs.Fill(inv(hmm.n), hmm.n, hmm.n)
HMMs.obs_distributions(hmm::UniformHMM) = HMMs.Fill(Normal(), hmm.n)

function viterbi_allocations(hmm, obs, controls)
    seq_ends = (length(obs),)
    storage = HMMs.initialize_viterbi(hmm, obs, controls; seq_ends)
    HMMs.viterbi!(storage, hmm, obs, controls; seq_ends)
    return @allocated HMMs.viterbi!(storage, hmm, obs, controls; seq_ends)
end

@testset "Lazy transition log broadcast" begin
    hmm = UniformHMM(2)
    obs = [0.5, 0.0, -1.0]
    @test HMMs.log_transition_matrix(hmm) === log.(transition_matrix(hmm))
    @test viterbi_allocations(hmm, obs, fill(nothing, length(obs))) == 0
end

@testset "Refreshing sparse transition logs" begin
    A = sparse([0.5 0.0; 0.0 0.25])
    log_A = HMMs.elementwise_log(A)
    fill!(nonzeros(log_A), 0.0)
    @test HMMs.update_transition_logs!(log_A, A) === log_A
    @test nonzeros(log_A) == log.(nonzeros(A))

    # The cache shares the CSC indices, but has its own values.
    for change! in (A -> (A[1, 2] = 0.25), A -> dropzeros!(fill!(A, 0.0)))
        B = copy(A)
        log_B = HMMs.elementwise_log(B)
        previous = copy(nonzeros(log_B))
        change!(B)
        @test_throws ArgumentError HMMs.update_transition_logs!(log_B, B)
        @test nonzeros(log_B) == previous
    end
end

@testset "Structural zeros in transition probabilities" begin
    init = [1.0, 0.0, 0.0, 0.0]
    trans = [0.0 1.0 0.0 0.0; 1.0 0.0 0.0 0.0; 0.0 0.0 0.0 1.0; 0.0 0.0 1.0 0.0]
    dists = [Categorical([i == j ? 0.94 : 0.02 for j in 1:4]) for i in 1:4]
    durations = fill(Binomial(0, 0.5), 4)
    obs = [1, 3, 4]
    path = [1, 2, 1]
    logp = log(0.94) + 2log(0.02)
    dense = HSMM(init, trans, dists, durations)

    stored = StoredEntryMatrix(sparse(trans))
    for A in (stored, transpose(stored), sparse(trans))
        hmm = HMM(init, A, dists)
        hsmm = HSMM(init, A, dists, durations)
        log_A = HMMs.log_transition_matrix(hmm)
        fill!(HMMs.mynonzeros(log_A), NaN)
        HMMs.update_transition_logs!(log_A, A)
        for model in (hmm, hsmm)
            q, logL = viterbi(model, obs)
            @test q == path
            @test only(logL) ≈ logp
        end
        for inference in (forward, forward_backward)
            @test all(inference(hsmm, obs) .≈ inference(dense, obs))
        end
    end
end

@testset verbose = true "Normal transposed" begin  # issue 99
    dists = [Normal(μ[1][1]), Normal(μ[2][1])]
    dists_guess = [Normal(μ_guess[1][1]), Normal(μ_guess[2][1])]

    hmm = transpose_hmm(HMM(init, trans, dists))
    hmm_guess = transpose_hmm(HMM(init_guess, trans_guess, dists_guess))

    rng = StableRNG(63)
    if TEST_SUITE == "HMMBase"
        test_identical_hmmbase(rng, hmm, T; hmm_guess)
    else
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
        test_type_stability(rng, hmm, control_seq; seq_ends, hmm_guess)
        test_allocations(rng, hmm, control_seq; seq_ends, hmm_guess)
    end
end

@testset verbose = true "Normal and Exponential" begin  # issue 101
    dists = [Normal(μ[1][1]), Exponential(1.0)]
    dists_guess = [Normal(μ_guess[1][1]), Exponential(0.8)]

    hmm = HMM(init, trans, dists)
    hmm_guess = HMM(init_guess, trans_guess, dists_guess)

    rng = StableRNG(63)
    if TEST_SUITE == "HMMBase"
        test_identical_hmmbase(rng, hmm, T; hmm_guess)
    else
        test_coherent_algorithms(rng, hmm, control_seq; seq_ends, hmm_guess, init=false)
    end
end

if TEST_SUITE != "HMMBase"
    @testset verbose = true "GaussianGLM - Controlled HMM" begin
        using DensityInterface
        using StatsAPI

        mutable struct GLMNormalModel{T} <: ControlledEmission
            β0::T
            β1::T
            logσ::T
        end

        # Control-aware logdensity: accept any Real types and promote
        function DensityInterface.logdensityof(
            mod::GLMNormalModel, obs::Real, control::Real
        )
            T = promote_type(typeof(mod.β0), typeof(obs), typeof(control))
            μ = T(mod.β0) + T(mod.β1) * T(control)
            s = exp(T(mod.logσ))
            z = (T(obs) - μ) / s
            return -T(0.5) * log(T(2) * T(pi)) - log(s) - T(0.5) * z * z
        end

        # Control-aware sampling: accept any Real control
        function Random.rand(rng::AbstractRNG, mod::GLMNormalModel, control::Real)
            T = promote_type(typeof(mod.β0), typeof(control))
            μ = T(mod.β0) + T(mod.β1) * T(control)
            s = exp(T(mod.logσ))
            return μ + s * randn(rng, T)
        end

        function StatsAPI.fit!(
            mod::GLMNormalModel,
            data::AbstractVector{<:Real},
            control_seq::AbstractVector{<:Real},
            weights::AbstractVector{<:Real},
        )
            n = length(data)
            @assert length(control_seq) == n
            @assert length(weights) == n

            T = promote_type(
                typeof(mod.β0), eltype(data), eltype(control_seq), eltype(weights)
            )

            S0 = zero(T)  # Σ w
            S1 = zero(T)  # Σ w x
            S2 = zero(T)  # Σ w x^2
            T0 = zero(T)  # Σ w y
            T1 = zero(T)  # Σ w x y

            for i in 1:n
                wi = T(weights[i])
                xi = T(control_seq[i])
                yi = T(data[i])
                S0 += wi
                S1 += wi * xi
                S2 += wi * xi * xi
                T0 += wi * yi
                T1 += wi * xi * yi
            end

            D = S0 * S2 - S1 * S1

            β0 = (T0 * S2 - T1 * S1) / D
            β1 = (T1 * S0 - T0 * S1) / D

            sse = zero(T)
            for i in 1:n
                wi = T(weights[i])
                xi = T(control_seq[i])
                yi = T(data[i])
                r = yi - (β0 + β1 * xi)
                sse += wi * r * r
            end

            σ = sqrt(sse / S0)

            mod.β0 = β0
            mod.β1 = β1
            mod.logσ = log(σ)
            return nothing
        end

        #=
        create a true model and a guess model
        =#
        dists = [GLMNormalModel(-1.0, 2.0, log(0.5)), GLMNormalModel(0.0, -1.0, log(1.0))]

        dists_guess = [
            GLMNormalModel(-0.5, 1.0, log(1.0)), GLMNormalModel(0.0, 0.0, log(1.0))
        ]

        hmm_true = ControlledEmissionHMM(init, trans, dists)
        hmm_guess = ControlledEmissionHMM(init_guess, trans_guess, dists_guess)

        Tmin, Tmax = 50, 250
        lens = rand(rng, Tmin:Tmax, K)
        seq_ends_glm = cumsum(lens)

        control_seq_glm = rand(rng, Uniform(-5.0, 5.0), sum(lens))
        test_coherent_algorithms(
            rng,
            hmm_true,
            control_seq_glm;
            seq_ends=seq_ends_glm,
            hmm_guess=hmm_guess,
            init=false,
        )
        test_type_stability(
            rng, hmm_true, control_seq_glm; seq_ends=seq_ends_glm, hmm_guess=hmm_guess
        )
        test_allocations(
            rng, hmm_true, control_seq_glm; seq_ends=seq_ends_glm, hmm_guess=hmm_guess
        )
    end
end

## HSMMs

# Three states, since two leave no choice of transitions, and shorter sequences, since the cost
# grows with the square of their length.
init3 = [0.5, 0.3, 0.2]
init3_guess = fill(1 / 3, 3)

trans3 = [0.0 0.7 0.3; 0.4 0.0 0.6; 0.5 0.5 0.0]
trans3_guess = [0.0 0.5 0.5; 0.5 0.0 0.5; 0.5 0.5 0.0]

control_seqs_hsmm = [fill(nothing, rand(rng, 50:100)) for k in 1:K];
control_seq_hsmm = reduce(vcat, control_seqs_hsmm);
seq_ends_hsmm = cumsum(length.(control_seqs_hsmm));

if TEST_SUITE != "HMMBase"
    @testset verbose = true "HSMM - Normal and Poisson" begin
        dists = [Normal(-5.0), Normal(0.0), Normal(5.0)]
        dists_guess = [Normal(-4.0), Normal(0.5), Normal(4.0)]
        durs = [Poisson(4.0), Poisson(1.0), Poisson(7.0)]
        durs_guess = [Poisson(2.0), Poisson(2.0), Poisson(2.0)]

        hsmm = HSMM(init3, trans3, dists, durs)
        hsmm_guess = HSMM(init3_guess, trans3_guess, dists_guess, durs_guess)

        rng = StableRNG(63)
        test_coherent_algorithms(
            rng,
            hsmm,
            control_seq_hsmm;
            seq_ends=seq_ends_hsmm,
            hmm_guess=hsmm_guess,
            init=false,
        )
        test_type_stability(
            rng, hsmm, control_seq_hsmm; seq_ends=seq_ends_hsmm, hmm_guess=hsmm_guess
        )
    end

    @testset verbose = true "HSMM - LightDiagNormal and Geometric" begin
        dists = [LightDiagNormal(fill(m, 2), σ) for m in (-5.0, 0.0, 5.0)]
        dists_guess = [LightDiagNormal(fill(m, 2), σ) for m in (-4.0, 0.5, 4.0)]
        durs = [Geometric(0.2), Geometric(0.5), Geometric(0.1)]
        durs_guess = [Geometric(0.3), Geometric(0.3), Geometric(0.3)]

        hsmm = HSMM(init3, trans3, dists, durs)
        hsmm_guess = HSMM(init3_guess, trans3_guess, dists_guess, durs_guess)

        rng = StableRNG(63)
        test_coherent_algorithms(
            rng,
            hsmm,
            control_seq_hsmm;
            seq_ends=seq_ends_hsmm,
            hmm_guess=hsmm_guess,
            init=false,
        )
        test_type_stability(
            rng, hsmm, control_seq_hsmm; seq_ends=seq_ends_hsmm, hmm_guess=hsmm_guess
        )
        test_allocations(
            rng, hsmm, control_seq_hsmm; seq_ends=seq_ends_hsmm, hmm_guess=hsmm_guess
        )
    end

    @testset verbose = true "HSMM - Normal and Geometric (sparse)" begin
        dists = [Normal(-5.0), Normal(0.0), Normal(5.0)]
        dists_guess = [Normal(-4.0), Normal(0.5), Normal(4.0)]
        durs = [Geometric(0.2), Geometric(0.5), Geometric(0.1)]
        durs_guess = [Geometric(0.3), Geometric(0.3), Geometric(0.3)]

        hsmm = HSMM(init3, sparse(trans3), dists, durs)
        hsmm_guess = HSMM(init3_guess, sparse(trans3_guess), dists_guess, durs_guess)

        rng = StableRNG(63)
        test_coherent_algorithms(
            rng,
            hsmm,
            control_seq_hsmm;
            seq_ends=seq_ends_hsmm,
            hmm_guess=hsmm_guess,
            init=false,
        )
        test_type_stability(
            rng, hsmm, control_seq_hsmm; seq_ends=seq_ends_hsmm, hmm_guess=hsmm_guess
        )
        @test_skip test_allocations(
            rng, hsmm, control_seq_hsmm; seq_ends=seq_ends_hsmm, hmm_guess=hsmm_guess
        )
    end
end
