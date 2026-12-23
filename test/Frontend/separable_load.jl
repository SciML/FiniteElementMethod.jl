# A load `Σ g(t) h(x)` is stored as one vector per `g`. Each residual is compared with the problem whose load has
# `t` replaced by that time, which has nothing to separate.
using FiniteElementMethod, Test
include(joinpath(@__DIR__, "..", "shared", "frontend.jl"))

using ModelingToolkit: t_nounits as t
using Symbolics: @register_symbolic, substitute

@variables x y u(..)
@parameters κ
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
const PROFILE = Ref(1.0)
profile(x) = PROFILE[] * x
@register_symbolic profile(x)

const Ω = MeshDomain(Ferrite.generate_grid(Ferrite.Triangle, (4, 4)))

function loaded(source; ps = [])
    U = u(t, x, y)
    @named s = PDESystem(
        [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U)) + source], [u(0, x, y) ~ 0.0], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U], ps
    )
    return discretize(s, FEMDiscretization(Ω, t; boundary_check = :off))
end

# The residual at a zero state is minus the load.
function residual(prob, τ)
    z = zeros(length(prob.u0))
    r = similar(z)
    prob.f(r, z, z, prob.p, τ)
    return r
end

frozen(source, τ) = residual(loaded(substitute(source, Dict(t => τ)); ps = [κ => 2.0]), 0.0)

const S = 0.5
on(s) = ifelse(t > s, 1.0, 0.0)

@testset "time-separable loads" begin
    times = (0.0, 0.25, nextfloat(0.25), prevfloat(S), S, nextfloat(S), 1.0)
    @testset "$name" for (name, source) in (
            ">" => ifelse(t > S, 1.0, 0.0) * x,
            ">=" => ifelse(t >= S, 1.0, 0.0) * x,
            "window" => ifelse((t > 0.25) & (t <= S), 1.0, 0.0) * x * y,
            "Bool factor" => (t >= S) * (x + y),
            "time and space in one switch" => ifelse((t > S) & (x > 0.5), 1.0, 0.0) + on(S) * y,
            "time and space in one branch" => ifelse(t > S, t * x, y),
            "parameters" => sin(κ * t) * κ * x + κ * y + exp(-t),
            "more factors than are stored" => sum(sin(k * t) * x^k for k in 1:10),
        )
        prob = loaded(source; ps = [κ => 2.0])
        for τ in times
            @test residual(prob, τ) ≈ frozen(source, τ) atol = 1.0e-13
        end
    end

    @testset "cancelling terms are assembled in full" begin
        # `(t - c)` and `x` are both exact at the quadrature points, their separate integrals are not.
        source = t * x - 1.0e6 * x
        prob = loaded(source)
        for τ in (1.0e6, 1.0e6 + 0.5)
            @test residual(prob, τ) ≈ frozen(source, τ) rtol = 1.0e-9 atol = 0
        end
        @test iszero(residual(prob, 1.0e6))
    end

    @testset "a NaN or infinite factor reaches the rows that full assembly reaches" begin
        U = u(t, x, y)
        left = boundarypiece(Ω, :left)
        for factor in (sqrt(0.5 - t), 1 / (t - 1))
            @named s = PDESystem(
                [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U))], [NormalDerivative(left)(u(t, left)) ~ factor * y, u(0, x, y) ~ 0.0],
                [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U], []
            )
            r = residual(discretize(s, FEMDiscretization(Ω, t; boundary_check = :off)), 1.0)
            @test 0 < count(!isfinite, r) < length(r) ÷ 2
        end
    end

    @testset "a registered function is evaluated at every call" begin
        prob = loaded(sin(t) * profile(x))
        before = residual(prob, 1.0)
        PROFILE[] = 2.0
        @test residual(prob, 1.0) ≈ 2 .* before
        PROFILE[] = 1.0
    end

    @testset "a separable load does not allocate per cell" begin
        prob = loaded(sin(t) * exp(-x * y) + x)
        z = zeros(length(prob.u0))
        r = similar(z)
        prob.f(r, z, z, prob.p, 0.3)
        @test (@allocations prob.f(r, z, z, prob.p, 0.3)) < 20
    end
end
