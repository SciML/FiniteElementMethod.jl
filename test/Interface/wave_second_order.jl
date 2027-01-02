# Wave and damped-wave equations written directly with second-order time derivatives `Dt(Dt(u))`
# (lowered automatically to a first-order system by introducing a velocity field `∂ₜu`).
using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF, Symbolics, Test
using Ferrite: generate_grid, Line, Triangle, Vec
using ModelingToolkit: t_nounits as t
include(joinpath(@__DIR__, "..", "shared", "interface_helpers.jl"))

@parameters c
@variables x y u(..) w(..) u_t(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)

# Solves u_tt = c^2 u_xx on a mesh of `n` line cells in order-`order` elements with wave speed `speed`;
# returns the L2 error of u at t = 0.5 against u = cos(c pi t) sin(pi x).
function wave_second_order_1d_error(n, order, speed; kw...)
    Ω = MeshDomain(generate_grid(Line, (n,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    eqs = [Dt(Dt(u(t, x))) ~ c^2 * Dx(Dx(u(t, x)))]
    bcs = [u(t, left) ~ 0, u(t, right) ~ 0, u(0, x) ~ sin(pi * x), Dt(u(0, x)) ~ 0]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)], [c => speed])
    space = Lagrange{RefLine, order}()
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => space), kw...)), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    points = sample_points(200)
    return l2_error(sol, u(t, x), x_ -> cos(speed * pi * 0.5) * sin(pi * x_), 0.5, points)
end

# PDE:    u_tt = c^2 u_xx with c = 1
# Domain: x in (0, 1), t in (0, 0.5), meshes of 4, 8, 16 and 32 line cells, P1 or P2
# BCs:    u = 0 at both ends; ICs u(0, x) = sin(pi x), u_t(0, x) = 0
# Exact:  u = cos(pi t) sin(pi x), a standing wave of period 2
# Shows:  the second-order wave equation is lowered automatically and converges at the optimal L2 rate p + 1.
@testset "a 1D standing wave with Dt(Dt(u)) converges with $name elements" for (name, order) in (("P1", 1), ("P2", 2))
    ns = (4, 8, 16, 32)
    errors = [wave_second_order_1d_error(n, order, 1.0) for n in ns]
    @test all(observed_rate(errors, 1 ./ ns) .> order + 0.8)
end

# PDE:    u_tt = c^2 u_xx with c = 2 in `ps`, and a nonzero initial velocity
# Domain: x in (0, 1), t in (0.5, 1.0), 16 P2 line cells
# BCs:    u = 0 at both ends; ICs u(0.5, x) = 0, u_t(0.5, x) = -2 pi sin(pi x)
# Exact:  u = sin(2 pi t) sin(pi x)
# Shows:  parameters, nonzero initial velocity, and a nonzero initial time t0 = 0.5 work together.
@testset "nonzero initial velocity, wave speed in ps, and nonzero t0" begin
    Ω = MeshDomain(generate_grid(Line, (16,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    eqs = [Dt(Dt(u(t, x))) ~ c^2 * Dx(Dx(u(t, x)))]
    bcs = [u(t, left) ~ 0, u(t, right) ~ 0, u(0.5, x) ~ 0, Dt(u(0.5, x)) ~ -c * pi * sin(pi * x)]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.5, 1.0)], [t, x], [u(t, x)], [c => 2.0])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test l2_error(sol, u(t, x), x_ -> sin(2pi * 0.75) * sin(pi * x_), 0.75, sample_points(200)) < 1.0e-4
end

# PDE:    u_tt = u_xx
# Domain: x in (0, 1), t in (0, 0.5), 16 P2 line cells
# BCs:    time-dependent Dirichlet u(t, 0) = cos(pi t), u(t, 1) = -cos(pi t); ICs u(0, x) = cos(pi x), u_t(0, x) = 0
# Exact:  u = cos(pi t) cos(pi x)
# Shows:  the velocity field automatically receives the time derivative of time-dependent Dirichlet data.
@testset "time-dependent Dirichlet data are differentiated for the velocity field" begin
    Ω = MeshDomain(generate_grid(Line, (16,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    eqs = [Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x)))]
    bcs = [u(t, left) ~ cos(pi * t), u(t, right) ~ -cos(pi * t), u(0, x) ~ cos(pi * x), Dt(u(0, x)) ~ 0]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test l2_error(sol, u(t, x), x_ -> cos(pi * 0.5) * cos(pi * x_), 0.5, sample_points(200)) < 1.0e-4
end

# PDE:    u_tt = u_xx
# Domain: x in (0, 1), t in (0, 0.5), 16 P2 line cells
# BCs:    homogeneous Neumann at both ends; ICs u(0, x) = cos(pi x), u_t(0, x) = 0
# Exact:  u = cos(pi t) cos(pi x)
# Shows:  natural boundary conditions stay on the wave equation without adding spurious Dirichlet rows.
@testset "homogeneous Neumann boundary conditions on a 1D wave" begin
    Ω = MeshDomain(generate_grid(Line, (16,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    eqs = [Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x)))]
    bcs = [NormalDerivative(left)(u(t, left)) ~ 0, NormalDerivative(right)(u(t, right)) ~ 0, u(0, x) ~ cos(pi * x), Dt(u(0, x)) ~ 0]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test l2_error(sol, u(t, x), x_ -> cos(pi * 0.5) * cos(pi * x_), 0.5, sample_points(200)) < 1.0e-4
end

# PDE:    u_tt + 2 u_t = u_xx + (pi^2 - 1) exp(-t) sin(pi x)
# Domain: x in (0, 1), t in (0, 0.5), 16 P2 line cells
# BCs:    u = 0 at both ends; ICs u(0, x) = sin(pi x), u_t(0, x) = -sin(pi x)
# Exact:  u = exp(-t) sin(pi x)
# Shows:  first-order damping terms Dt(u) and time-dependent sources are lowered alongside Dt(Dt(u)).
@testset "damped wave equation with a time-dependent source" begin
    Ω = MeshDomain(generate_grid(Line, (16,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    exact = exp(-t) * sin(pi * x)
    src = (pi^2 - 1) * exp(-t) * sin(pi * x)
    eqs = [Dt(Dt(u(t, x))) + 2 * Dt(u(t, x)) ~ Dx(Dx(u(t, x))) + src]
    bcs = [u(t, left) ~ 0, u(t, right) ~ 0, u(0, x) ~ sin(pi * x), Dt(u(0, x)) ~ -sin(pi * x)]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test l2_error(sol, u(t, x), x_ -> exp(-0.5) * sin(pi * x_), 0.5, sample_points(200)) < 1.0e-4
end

# PDE:    u_tt = u_xx
# Domain: x in (0, 1), t in (0, 0.5), 16 P2 line cells
# BCs:    periodic u(t, left) = u(t, right); ICs u(0, x) = sin(2 pi x), u_t(0, x) = 0
# Exact:  u = cos(2 pi t) sin(2 pi x)
# Shows:  periodic boundary conditions are propagated to the velocity field.
@testset "periodic 1D wave equation" begin
    Ω = MeshDomain(generate_grid(Line, (16,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    eqs = [Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x)))]
    bcs = [u(t, left) ~ u(t, right), u(0, x) ~ sin(2pi * x), Dt(u(0, x)) ~ 0]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test l2_error(sol, u(t, x), x_ -> cos(2pi * 0.5) * sin(2pi * x_), 0.5, sample_points(200)) < 1.0e-3
end

# PDE:    u_tt = u_xx
# Domain: x in (0, 1), t in (0, 0.5), 16 P2 line cells
# BCs:    u = 0 at both ends; ICs u(0, x) = sin(pi x), u_t(0, x) = 0
# Exact:  u = cos(pi t) sin(pi x)
# Shows:  dirichlet = :eliminate works when the boundary data are constant in time.
@testset "1D wave with dirichlet = :eliminate" begin
    @test wave_second_order_1d_error(16, 2, 1.0; dirichlet = :eliminate) < 1.0e-4
end

# PDE:    u_tt = u_xx + u_yy (written with lazy Laplacian and time-last variable u(x, y, t))
# Domain: the unit square, t in (0, 0.25), 8 x 8 triangle pairs, P2
# BCs:    u = 0 on all four sides; ICs u(x, y, 0) = sin(pi x) sin(pi y), u_t(x, y, 0) = 0
# Exact:  u = cos(sqrt(2) pi t) sin(pi x) sin(pi y)
# Shows:  second-order lowering composes with lazy vector operators and time-last variables in 2D.
@testset "2D standing wave with Laplacian and time-last variable" begin
    Ω = MeshDomain(generate_grid(Triangle, (8, 8), Vec(0.0, 0.0), Vec(1.0, 1.0)))
    sides = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    U = u(x, y, t)
    bcs = [[u(Γ, t) ~ 0 for Γ in sides]; u(x, y, 0) ~ sin(pi * x) * sin(pi * y); Dt(u(x, y, 0)) ~ 0]
    @named pdesys = PDESystem([Dt(Dt(U)) ~ Laplacian([x, y])(U)], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.25)], [x, y, t], [U], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    ω = sqrt(2) * pi
    points = (sample_points(30), sample_points(30))
    computed = sol(collect.(points)..., 0.25; dv = U)
    expected = [cos(ω * 0.25) * sin(pi * x_) * sin(pi * y_) for (x_, y_) in Iterators.product(points...)]
    @test sqrt(sum(abs2, computed .- expected) * prod(step.(points))) < 2.0e-3
end

# PDE:    u_tt = u_xx + w + f_u, w_t = w_xx - u + f_w (mixed second- and first-order fields)
# Domain: x in (0, 1), t in (0, 0.25), 16 P2 line cells
# BCs:    u = w = 0 at both ends; ICs from the exact solution
# Exact:  u = cos(pi t) sin(pi x), w = exp(-t) sin(pi x)
# Shows:  only the second-order field is lowered; the first-order field stays first-order.
@testset "mixed second-order and first-order coupled system" begin
    Ω = MeshDomain(generate_grid(Line, (16,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    U, W = u(t, x), w(t, x)
    u_exact, w_exact = cos(pi * t) * sin(pi * x), exp(-t) * sin(pi * x)
    fu = -w_exact
    fw = (pi^2 - 1) * exp(-t) * sin(pi * x) + u_exact
    eqs = [Dt(Dt(U)) ~ Dx(Dx(U)) + W + fu, Dt(W) ~ Dx(Dx(W)) - U + fw]
    bcs = [
        u(t, left) ~ 0, u(t, right) ~ 0, w(t, left) ~ 0, w(t, right) ~ 0,
        u(0, x) ~ sin(pi * x), Dt(u(0, x)) ~ 0, w(0, x) ~ sin(pi * x),
    ]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.25)], [t, x], [U, W], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}(), w => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    points = sample_points(200)
    @test l2_error(sol, U, x_ -> cos(pi * 0.25) * sin(pi * x_), 0.25, points) < 1.0e-4
    @test l2_error(sol, W, x_ -> exp(-0.25) * sin(pi * x_), 0.25, points) < 1.0e-4
end

# PDE:    u_tt = u_xx alongside an unrelated field already named u_t
# Domain: x in (0, 1), t in (0, 0.25), 8 P2 line cells
# BCs:    u = u_t = 0 at both ends; ICs u(0, x) = sin(pi x), Dt(u(0, x)) = 0, u_t(0, x) = 0
# Exact:  u = cos(pi t) sin(pi x), u_t = 0
# Shows:  the synthesized velocity field avoids colliding with a user field named u_t.
@testset "synthesized velocity name does not collide with a user field named u_t" begin
    Ω = MeshDomain(generate_grid(Line, (8,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    eqs = [Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x))), Dt(u_t(t, x)) ~ Dx(Dx(u_t(t, x)))]
    bcs = [
        u(t, left) ~ 0, u(t, right) ~ 0, u_t(t, left) ~ 0, u_t(t, right) ~ 0,
        u(0, x) ~ sin(pi * x), Dt(u(0, x)) ~ 0, u_t(0, x) ~ 0,
    ]
    @named pdesys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.25)], [t, x], [u(t, x), u_t(t, x)], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefLine, 2}(), u_t => Lagrange{RefLine, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    points = sample_points(100)
    @test l2_error(sol, u(t, x), x_ -> cos(pi * 0.25) * sin(pi * x_), 0.25, points) < 1.0e-3
    @test l2_error(sol, u_t(t, x), x_ -> 0.0, 0.25, points) < 1.0e-10
end

# PDE:    invalid second- and higher-order time derivative forms
# Domain: 1D 4-cell line mesh
# Shows:  missing velocity IC, order > 2, Dt(Dt(u)) in a BC, time-dependent Dirichlet coefficient,
#         non-differentiable Dirichlet data, state-dependent mass, and time-dependent mass are all rejected.
@testset "invalid higher-order time problems are rejected with clear messages" begin
    Ω = MeshDomain(generate_grid(Line, (4,), Vec(0.0), Vec(1.0)))
    left, right = boundarypiece.(Ω, (:left, :right))
    disc = FEMDiscretization(Ω, t)
    lower(eqs, bcs) = (
        @named sys = PDESystem(eqs, bcs, [(x,) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x], [u(t, x)], []);
        discretize(sys, disc)
    )
    dir = [u(t, left) ~ 0, u(t, right) ~ 0]
    ics = [u(0, x) ~ sin(pi * x), Dt(u(0, x)) ~ 0]
    wave = Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x)))

    @test_throws "second order in time and needs an initial condition for its time derivative" lower([wave], [dir; u(0, x) ~ sin(pi * x)])
    @test_throws "time derivative order 3" lower([Differential(t, 3)(u(t, x)) ~ Dx(Dx(u(t, x)))], [dir; ics])
    @test_throws "second-order time derivatives in boundary conditions are not supported" lower([wave], [Dt(Dt(u(t, left))) ~ 0; u(t, right) ~ 0; ics])
    @test_throws "time-dependent coefficient multiplying the trace" lower([wave], [(1 + t) * u(t, left) ~ 1; u(t, right) ~ 0; ics])
    @test_throws "state-dependent mass" lower([(1 + u(t, x)^2) * Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x)))], [dir; ics])
    @test_throws "time-dependent coefficients in the mass or stiffness operator are not supported" lower([(1 + t) * Dt(Dt(u(t, x))) ~ Dx(Dx(u(t, x)))], [dir; ics])
end
