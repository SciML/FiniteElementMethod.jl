# Nonzero Neumann and traction data when the flux mixes derivative directions. `NormalDerivative`
# is the geometric derivative n·∇u, which is the conormal only when the flux is isotropic. The
# conormal itself is written with `facet_normal(Γ)`.
using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF, Test
using Ferrite: generate_grid, Triangle, Vec
using ModelingToolkit: t_nounits as t
include(joinpath(@__DIR__, "..", "shared", "interface_helpers.jl"))

@variables x y u(..) v(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)

unit_square(n) = MeshDomain(generate_grid(Triangle, (n, n), Vec(0.0, 0.0), Vec(1.0, 1.0)))

# PDE:    u_t = ∂x(2 u_x + u_y) + ∂y(u_x + 2 u_y), the anisotropic flux K∇u with K = [2 1; 1 2]
# Domain: the unit square, t in (0, 0.1), 4 x 4 triangle mesh, P1
# BCs:    Dirichlet u = x + 2y on the left and bottom; n·(K∇u) = 4 on the right and 5 on the top
# Exact:  u = x + 2y, so ∇u = (1, 2) and K∇u = (4, 5)
# Shows:  nonzero Neumann data for a flux whose normal is not an eigenvector of K is written with
#         `facet_normal`, and P1 recovers the linear solution.
@testset "anisotropic Neumann data written with facet_normal recovers the linear solution" begin
    Ω = unit_square(4)
    left, right, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    n_right, n_top = facet_normal(right), facet_normal(top)
    U = u(t, x, y)
    eq = Dt(U) ~ Dx(2 * Dx(U) + Dy(U)) + Dy(Dx(U) + 2 * Dy(U))
    conormal(Γ, n) =
        n[1] * (2 * Dx(u(t, Γ)) + Dy(u(t, Γ))) + n[2] * (Dx(u(t, Γ)) + 2 * Dy(u(t, Γ)))
    bcs = [
        u(t, left) ~ 2y, u(t, bottom) ~ x,
        conormal(right, n_right) ~ 4, conormal(top, n_top) ~ 5,
        u(0, x, y) ~ x + 2y,
    ]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)], [t, x, y], [U], [])
    sol = solve(
        discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 1}()))),
        DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10
    )
    @test l2_error(sol, U, (x_, y_) -> x_ + 2y_, 0.1, sample_points(20), sample_points(20)) < 1.0e-7
end

# PDE:    two-component isotropic linear elasticity, λ = μ = 1, written as a first-order system in t
# Domain: the unit square, t in (0, 0.1), 4 x 4 triangle mesh, P1 for both fields
# BCs:    Dirichlet u = x, v = y on the left and bottom; traction σn = (4, 0) on the right and (0, 4) on the top
# Exact:  u = x, v = y, so σ_xx = σ_yy = 4 and σ_xy = 0
# Shows:  a traction that mixes derivatives of both displacement components is written with `facet_normal`.
@testset "elasticity traction written with facet_normal recovers the linear displacement" begin
    Ω = unit_square(4)
    left, right, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    λ, μ = 1.0, 1.0
    U, V = u(t, x, y), v(t, x, y)
    eqs = [
        Dt(U) ~ Dx((λ + 2μ) * Dx(U) + λ * Dy(V)) + Dy(μ * (Dy(U) + Dx(V))),
        Dt(V) ~ Dx(μ * (Dy(U) + Dx(V))) + Dy(λ * Dx(U) + (λ + 2μ) * Dy(V)),
    ]
    function traction(Γ)
        n = facet_normal(Γ)
        tx = n[1] * ((λ + 2μ) * Dx(u(t, Γ)) + λ * Dy(v(t, Γ))) + n[2] * (μ * (Dy(u(t, Γ)) + Dx(v(t, Γ))))
        ty = n[1] * (μ * (Dy(u(t, Γ)) + Dx(v(t, Γ)))) + n[2] * (λ * Dx(u(t, Γ)) + (λ + 2μ) * Dy(v(t, Γ)))
        return tx, ty
    end
    tx_right, ty_right = traction(right)
    tx_top, ty_top = traction(top)
    bcs = [
        u(t, left) ~ x, v(t, left) ~ y, u(t, bottom) ~ x, v(t, bottom) ~ y,
        tx_right ~ 4, ty_right ~ 0, tx_top ~ 0, ty_top ~ 4,
        u(0, x, y) ~ x, v(0, x, y) ~ y,
    ]
    @named pdesys = PDESystem(eqs, bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)], [t, x, y], [U, V], [])
    disc = FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 1}(), v => Lagrange{RefTriangle, 1}()))
    sol = solve(discretize(pdesys, disc), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    points = (sample_points(20), sample_points(20))
    @test l2_error(sol, U, (x_, y_) -> x_, 0.1, points...) < 1.0e-7
    @test l2_error(sol, V, (x_, y_) -> y_, 0.1, points...) < 1.0e-7
end
