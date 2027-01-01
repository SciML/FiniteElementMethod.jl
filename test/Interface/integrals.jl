# Scalar mesh integrals through the full interface. Each `Symbolics.Integral` covers every spatial
# coordinate, and its limits are the bounding box of the mesh. The expected solutions are manufactured
# by hand: the integral of the exact field is a closed-form number, and the PDE residual is zero there.
using FiniteElementMethod, ModelingToolkit, DomainSets, NonlinearSolveFirstOrder, OrdinaryDiffEqBDF, Test
using Symbolics: Integral
using Ferrite: generate_grid, Line, Triangle, Vec
include(joinpath(@__DIR__, "..", "shared", "interface_helpers.jl"))

@variables x y u(..)
Dx, Dy = Differential(x), Differential(y)
Dt = Differential(ModelingToolkit.t_nounits)
Ix = Integral(x in ClosedInterval(0.0, 1.0))
integral_y = Integral(y in ClosedInterval(0.0, 1.0))

function solve_line(eq, bcs, n, order; time = nothing, tspan = (0.0, 0.1))
    Ω = MeshDomain(generate_grid(Line, (n,), Vec(0.0), Vec(1.0)))
    ivs = time === nothing ? [x] : [time, x]
    domains = time === nothing ? [(x,) ∈ Ω] : [(x,) ∈ Ω, time ∈ Interval(tspan...)]
    @named pdesys = PDESystem([eq], bcs(Ω), domains, ivs, [time === nothing ? u(x) : u(time, x)], [])
    disc = FEMDiscretization(Ω, time; spaces = Dict(u => Lagrange{RefLine, order}()))
    prob = discretize(pdesys, disc)
    sol = time === nothing ? solve(prob, NewtonRaphson(); abstol = 1.0e-12) :
        solve(prob, DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    return sol, pdesys, disc
end

# PDE:    u_xx + 9 ∫_0^1 x^2 dx = 1
# Domain: x in (0, 1), 4 line cells, P2
# BCs:    u(0) = u(1) = 0
# Exact:  u = x (1 - x). u_xx = -2 and ∫_0^1 x^2 dx = 1/3, so -2 + 9/3 = 1.
#          Symbolics evaluates Integral of a numeric literal before discretize, so the integrand is the
#          coordinate polynomial, which stays an Integral. Quadrature order 4 integrates that quadratic exactly.
# Shows:  a state-free integral is folded into the linear operators, P2 reproduces the quadratic, and Newton takes one step.
@testset "a state-free integral of x^2 over the mesh is reproduced by P2 elements" begin
    bcs(Ω) = [u(Γ) ~ 0 for Γ in boundarypiece.(Ω, (:left, :right))]
    sol, pdesys, disc = solve_line(Dx(Dx(u(x))) + 9 * Ix(x^2) ~ 1, bcs, 4, 2)
    @test sol.stats.nsteps == 1
    @test l2_error(sol, u(x), x_ -> x_ * (1 - x_), sample_points(400)) < 1.0e-8
    @test FiniteElementMethod.operators(pdesys, disc).K isa AbstractMatrix
end

# PDE:    u_xx = -∫_0^1 u dx - (π² sin(π x) - 2/π)
# Domain: x in (0, 1), meshes of 4, 8 and 16 line cells, P1
# BCs:    u(0) = u(1) = 0
# Exact:  u = sin(π x); ∫ u dx = 2/π and u_xx = -π² sin(π x)
# Shows:  an integral of the unknown is linear, so Newton takes one step, and P1 converges above rate 1.8.
@testset "an integral of the unknown converges above rate 1.8 for P1 elements" begin
    bcs(Ω) = [u(Γ) ~ 0 for Γ in boundarypiece.(Ω, (:left, :right))]
    eq = Dx(Dx(u(x))) ~ -Ix(u(x)) - (pi^2 * sin(pi * x) - 2 / pi)
    ns = (4, 8, 16)
    sols = [first(solve_line(eq, bcs, n, 1)) for n in ns]
    @test all(sol -> sol.stats.nsteps == 1, sols)
    errors = [l2_error(sol, u(x), x_ -> sin(pi * x_), sample_points(400)) for sol in sols]
    @test all(observed_rate(errors, 1 ./ ns) .> 1.8)
end

# PDE:    u_xx = -∫_0^1 u² dx - (π² sin(π x) - 1/2)
# Domain: x in (0, 1), meshes of 4, 8 and 16 line cells, P1
# BCs:    u(0) = u(1) = 0
# Exact:  u = sin(π x); ∫ sin²(π x) dx = 1/2
# Shows:  a nonlinear integral converges above rate 1.8, and the dense Jacobian matches a forward difference.
@testset "an integral of u squared converges above rate 1.8 and its Jacobian matches a finite difference" begin
    bcs(Ω) = [u(Γ) ~ 0 for Γ in boundarypiece.(Ω, (:left, :right))]
    eq = Dx(Dx(u(x))) ~ -Ix(u(x)^2) - (pi^2 * sin(pi * x) - 1 / 2)
    ns = (4, 8, 16)
    sols = [first(solve_line(eq, bcs, n, 1)) for n in ns]
    errors = [l2_error(sol, u(x), x_ -> sin(pi * x_), sample_points(400)) for sol in sols]
    @test all(observed_rate(errors, 1 ./ ns) .> 1.8)
    Ω = MeshDomain(generate_grid(Line, (4,), Vec(0.0), Vec(1.0)))
    @named pdesys = PDESystem([eq], bcs(Ω), [(x,) ∈ Ω], [x], [u(x)], [])
    prob = discretize(pdesys, FEMDiscretization(Ω))
    state = fill(0.25, length(prob.u0))
    residual, shifted = zeros(length(state)), zeros(length(state))
    prob.f(residual, state, prob.p)
    J = copy(prob.f.jac_prototype)
    prob.f.jac(J, state, prob.p)
    ε = 1.0e-6
    for j in eachindex(state)
        up = copy(state)
        up[j] += ε
        prob.f(shifted, up, prob.p)
        @test (shifted .- residual) ./ ε ≈ J[:, j] atol = 1.0e-4
    end
end

# PDE:    u_xx = ∫_0^1 u dx - 1
# Domain: x in (0, 1), 8 line cells, P1
# BCs:    u(left) ~ u(right), no Dirichlet data
# Exact:  u = 1. The integral of u_xx is zero, so the integral of u is 1, and u_xx = 0 forces a constant.
# Shows:  a periodic tie and a state-dependent integral together pin the mean, in one Newton step.
@testset "a periodic integral pins the mean at 1 in one Newton step" begin
    bcs(Ω) = begin
        left, right = boundarypiece.(Ω, (:left, :right))
        [u(left) ~ u(right)]
    end
    sol, _, _ = solve_line(Dx(Dx(u(x))) ~ Ix(u(x)) - 1, bcs, 8, 1)
    @test sol.stats.nsteps == 1
    @test l2_error(sol, u(x), _ -> 1.0, sample_points(400)) < 1.0e-8
end

# PDE:    u_t = u_xx + ∫_0^1 u dx + exp(-t) (-x (1 - x) + 2 - 1/6)
# Domain: x in (0, 1), t in (0, 0.1), 4 line cells, P2
# BCs:    u(t, 0) = u(t, 1) = 0; IC u(0, x) = x (1 - x)
# Exact:  u = exp(-t) x (1 - x). It is in the P2 space, ∫ u dx = exp(-t) / 6 and u_xx = -2 exp(-t).
# Shows:  a time-dependent integral of the unknown stays on the manufactured solution.
@testset "a transient integral of the unknown stays within 1e-6 of a P2 solution" begin
    t = ModelingToolkit.t_nounits
    bcs(Ω) = begin
        left, right = boundarypiece.(Ω, (:left, :right))
        [u(t, left) ~ 0, u(t, right) ~ 0, u(0, x) ~ x * (1 - x)]
    end
    forcing = exp(-t) * (-x * (1 - x) + 2 - 1 / 6)
    sol, _, _ = solve_line(Dt(u(t, x)) ~ Dx(Dx(u(t, x))) + Ix(u(t, x)) + forcing, bcs, 4, 2; time = t)
    exact(x_) = exp(-0.1) * x_ * (1 - x_)
    @test l2_error(sol, u(t, x), exact, 0.1, sample_points(400)) < 1.0e-6
end

# PDE:    u_xx + u_yy = -∬ u dx dy - (2 π² sin(π x) sin(π y) - 4/π²)
# Domain: the unit square, meshes of 4 x 4 and 8 x 8 triangle pairs, P1
# BCs:    u = 0 on every side
# Exact:  u = sin(π x) sin(π y); the double integral is 4/π² and the Laplacian is -2 π² u
# Shows:  a nested integral over both coordinates converges above rate 1.5.
@testset "a nested integral over both coordinates of a square converges above rate 1.5" begin
    eq = Dx(Dx(u(x, y))) + Dy(Dy(u(x, y))) ~ -Ix(integral_y(u(x, y))) -
        (2 * pi^2 * sin(pi * x) * sin(pi * y) - 4 / pi^2)
    ns = (4, 8)
    errors = map(ns) do n
        Ω = MeshDomain(generate_grid(Triangle, (n, n), Vec(0.0, 0.0), Vec(1.0, 1.0)))
        bcs = [u(Γ) ~ 0 for Γ in boundarypiece.(Ω, (:left, :right, :bottom, :top))]
        @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], [])
        sol = solve(discretize(pdesys, FEMDiscretization(Ω)), NewtonRaphson(); abstol = 1.0e-12)
        l2_error(sol, u(x, y), (x_, y_) -> sin(pi * x_) * sin(pi * y_), sample_points(40), sample_points(40))
    end
    @test all(observed_rate(errors, 1 ./ ns) .> 1.5)
end
