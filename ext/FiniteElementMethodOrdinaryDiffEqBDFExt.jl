module FiniteElementMethodOrdinaryDiffEqBDFExt

using FiniteElementMethod: FiniteElementMethod, FEMDiscretization, MeshDomain, boundarypiece
using DomainSets: DomainSets
using Ferrite: Ferrite
using ModelingToolkit: ModelingToolkit, @variables, Differential
using OrdinaryDiffEqBDF: DFBDF, solve
using PrecompileTools: PrecompileTools
using SciMLBase: SciMLBase

# Discretize and solve a heat equation, with a cubic sink when `nonlinear`, on a 2 × 2 triangle grid with `DFBDF`.
function workload_solve(; nonlinear)
    @variables x y u(..)
    t = ModelingToolkit.t_nounits
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    Ω = MeshDomain(Ferrite.generate_grid(Ferrite.Triangle, (2, 2)))
    sides = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    U = u(t, x, y)
    eq = Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U)) + (nonlinear ? 1 - U^3 : 1)
    bcs = [[u(t, Γ) ~ 0 for Γ in sides]; u(0, x, y) ~ 0]
    domains = [(x, y) ∈ Ω, t ∈ DomainSets.Interval(0.0, 0.1)]
    sys = ModelingToolkit.PDESystem([eq], bcs, domains, [t, x, y], [U], []; name = :workload_solve)
    return solve(SciMLBase.discretize(sys, FEMDiscretization(Ω, t)), DFBDF())
end

PrecompileTools.@compile_workload begin
    workload_solve(; nonlinear = false)
    workload_solve(; nonlinear = true)
end

end # module
