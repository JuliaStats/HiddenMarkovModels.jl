module HMMTestHMMBaseExt

using HiddenMarkovModels
import HiddenMarkovModels as HMMs
using HMMBase: HMMBase
using HMMBase.Distributions:
    MvNormal, DiagNormal, IsoNormal, FullNormal, PDMat, PDiagMat, ScalMat, fit_mle
using HMMTest
using Random: AbstractRNG
using Statistics: mean
using Test: @test, @testset, @test_broken

#=
Fitting concrete `MvNormal` types fails since Distributions v0.25.129 with
`suffstats is not implemented` (see JuliaStats/Distributions.jl#2074), but fitting
the `DiagNormal`, `IsoNormal` and `FullNormal` aliases still works and returns
the same concrete type. This mirrors the workaround in `HiddenMarkovModelsDistributionsExt`,
and is passed to `HMMBase.fit_mle` as its `estimator`.
TODO: remove once the upstream fix is released.
=#
fit_type(::Type{D}) where {D} = D
fit_type(::Type{<:MvNormal{<:Real,<:PDiagMat}}) = DiagNormal
fit_type(::Type{<:MvNormal{<:Real,<:ScalMat}}) = IsoNormal
fit_type(::Type{<:MvNormal{<:Real,<:PDMat}}) = FullNormal

hmmbase_estimator(::Type{D}, x, w) where {D} = fit_mle(fit_type(D), x, w)

function HMMTest.test_identical_hmmbase(
    rng::AbstractRNG,
    hmm::AbstractHMM,
    T::Integer;
    atol::Real=1e-5,
    hmm_guess::Union{Nothing,AbstractHMM}=nothing,
)
    @testset "HMMBase" begin
        sim = rand(rng, hmm, T)
        obs_mat = collect(reduce(hcat, sim.obs_seq)')

        obs_seq = vcat(sim.obs_seq, sim.obs_seq)
        seq_ends = [length(sim.obs_seq), 2 * length(sim.obs_seq)]

        hmm_base = HMMBase.HMM(deepcopy(hmm.init), deepcopy(hmm.trans), deepcopy(hmm.dists))

        logL_base = HMMBase.forward(hmm_base, obs_mat)[2]
        logL = logdensityof(hmm, obs_seq; seq_ends)
        @test sum(logL) ≈ 2logL_base

        α_base, logL_forward_base = HMMBase.forward(hmm_base, obs_mat)
        α, logL_forward = forward(hmm, obs_seq; seq_ends)
        @test isapprox(α[:, 1:T], α_base') && isapprox(α[:, (T + 1):(2T)], α_base')
        @test sum(logL_forward) ≈ 2logL_forward_base

        q_base = HMMBase.viterbi(hmm_base, obs_mat)
        q, logL_viterbi = viterbi(hmm, obs_seq; seq_ends)
        @test all(q[1:T] .== q_base) && all(q[(T + 1):(2T)] .== q_base)

        γ_base = HMMBase.posteriors(hmm_base, obs_mat)
        γ, logL_forward_backward = forward_backward(hmm, obs_seq; seq_ends)
        @test isapprox(γ[:, 1:T], γ_base') && isapprox(γ[:, (T + 1):(2T)], γ_base')

        if !isnothing(hmm_guess)
            hmm_guess_base = HMMBase.HMM(
                deepcopy(hmm_guess.init),
                deepcopy(hmm_guess.trans),
                deepcopy(hmm_guess.dists),
            )

            hmm_est_base, hist_base = HMMBase.fit_mle(
                hmm_guess_base, obs_mat; maxiter=10, tol=(-Inf), estimator=hmmbase_estimator
            )
            logL_evolution_base = hist_base.logtots
            hmm_est, logL_evolution = baum_welch(
                hmm_guess, obs_seq; seq_ends, max_iterations=10, atol=(-Inf)
            )
            @test isapprox(
                logL_evolution[(begin + 1):end], 2 * logL_evolution_base[begin:(end - 1)]
            )
            hmm_est_base_converted = HMM(hmm_est_base.a, hmm_est_base.A, hmm_est_base.B)
            test_equal_hmms(hmm_est, hmm_est_base_converted, [nothing]; atol, init=true)
        end
    end
end

end
