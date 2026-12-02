# An environment that pins OrdinaryDiffEqBDF to 2.4.0 (the Project.toml beside this file) resolves with the package,
# the precompile extension loads and its workload solves, and DFBDF reproduces the exact solution of both heat equations.
using SciMLTesting: activate_group_env
activate_group_env(@__DIR__; parent = joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(@__DIR__, "..", "..", "solver_precompile.jl"))

using ModelingToolkit, DomainSets
using ModelingToolkit: t_nounits as t
using Ferrite: Triangle, Vec, generate_grid
using SciMLBase: discretize

@test pkgversion(OrdinaryDiffEqBDF) == v"2.4.0"

@variables x y u(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
Ω = MeshDomain(generate_grid(Triangle, (4, 4), Vec(0.0, 0.0), Vec(1.0, 1.0)))
sides = boundarypiece.(Ω, (:left, :right, :bottom, :top))
U = u(t, x, y)
# P1 holds this exactly, so the numerical solution has no spatial error.
exact(t, x, y) = x + 2y + 3t

@testset "exact solution, nonlinear = $nonlinear" for nonlinear in (false, true)
    source = nonlinear ? 3 + exact(t, x, y)^3 - U^3 : 3
    @named heat = PDESystem(
        [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U)) + source], [[u(t, Γ) ~ exact(t, x, y) for Γ in sides]; u(0, x, y) ~ exact(0, x, y)],
        [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U], []
    )
    sol = solve(discretize(heat, FEMDiscretization(Ω, t)), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test successful_retcode(sol)
    @test sol.t[end] == 1.0
    @test maximum(abs, sol[U] .- exact.(sol.t, sol[x]', sol[y]')) ≤ 1.0e-6
end
