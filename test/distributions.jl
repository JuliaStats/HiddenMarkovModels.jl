using Distributions
using HiddenMarkovModels:
    LightCategorical, LightDiagNormal, logdensityof, rand_prob_vec, rand_trans_mat
using LinearAlgebra
using Statistics
using StatsAPI: fit!
using StableRNGs
using Test

rng = StableRNG(63)

function test_randprobvec(p)
    @test all(>=(0), p)
    @test sum(p) ≈ 1
end

function test_randtransmat(A)
    foreach(eachrow(A)) do p
        test_randprobvec(p)
    end
end

@testset "Rand prob" begin
    n = 10
    test_randprobvec(rand_prob_vec(n))
    test_randprobvec(rand_prob_vec(rng, n))
    test_randprobvec(rand_prob_vec(Float32, n))
    test_randprobvec(rand_prob_vec(rng, Float32, n))
    test_randtransmat(rand_trans_mat(n))
    test_randtransmat(rand_trans_mat(rng, n))
    test_randtransmat(rand_trans_mat(Float32, n))
    test_randtransmat(rand_trans_mat(rng, Float32, n))
end

function test_fit_allocs(dist, x, w)
    dist_copy = deepcopy(dist)
    allocs = @allocated fit!(dist_copy, x, w)
    @test allocs == 0
end

@testset "LightCategorical" begin
    p = rand_prob_vec(rng, 10)
    dist = LightCategorical(p)
    @test startswith(string(dist), "LightCategorical")
    x = [(@inferred rand(rng, dist)) for _ in 1:100_000]
    # Simulation
    val_count = zeros(Int, length(p))
    for k in x
        val_count[k] += 1
    end
    @test val_count ./ length(x) ≈ p atol = 2e-2
    # Fitting
    dist_est = LightCategorical(rand_prob_vec(rng, 10))
    w = ones(length(x))
    fit!(dist_est, x, w)
    @test dist_est.p ≈ p atol = 2e-2
    if VERSION >= v"1.11"
        @test_skip test_fit_allocs(dist, x, w)
    else
        test_fit_allocs(dist, x, w)
    end
    # Logdensity
    @test logdensityof(dist, x[1]) ≈ logdensityof(Categorical(p), x[1])
end

@testset "LightDiagNormal" begin
    μ = randn(rng, 10)
    σ = rand(rng, 10)
    dist = LightDiagNormal(μ, σ)
    @test startswith(string(dist), "LightDiagNormal")
    x = [(@inferred rand(rng, dist)) for _ in 1:100_000]
    # Simulation
    @test mean(x) ≈ μ atol = 2e-2
    @test std(x) ≈ σ atol = 2e-2
    # Fitting
    dist_est = LightDiagNormal(randn(rng, 10), rand(rng, 10))
    w = ones(length(x))
    fit!(dist_est, x, w)
    @test dist_est.μ ≈ μ atol = 2e-2
    @test dist_est.σ ≈ σ atol = 2e-2
    test_fit_allocs(dist, x, w)
    # Logdensity
    @test logdensityof(dist, x[1]) ≈ logdensityof(MvNormal(μ, Diagonal(abs2.(σ))), x[1])
end

#= Fitting concrete `MvNormal` types fails since Distributions v0.25.129, so the
Distributions extension fits the `DiagNormal`, `IsoNormal` or `FullNormal` alias
instead (see JuliaStats/Distributions.jl#2074). =#
@testset "MvNormal fit_in_sequence!" begin
    x = [randn(rng, 3) for _ in 1:1000]
    w = rand(rng, 1000)
    μ_ref = sum(w .* x) / sum(w)
    for dist in (
        MvNormal(zeros(3), Diagonal(ones(3))),
        MvNormal(zeros(3), 1.0I),
        MvNormal(zeros(3), [2.0 0.5 0.0; 0.5 1.0 0.0; 0.0 0.0 1.0]),
    )
        dists = [dist, dist]
        @inferred HiddenMarkovModels.fit_in_sequence!(dists, 1, x, w)
        @test dists[1] isa typeof(dist)
        @test mean(dists[1]) ≈ μ_ref
        @test dists[2] === dist
    end
end
