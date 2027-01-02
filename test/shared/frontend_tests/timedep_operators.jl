# Tests for time-dependent coefficients in mass, stiffness, advection, reaction, and Robin operators.
using Test
using FiniteElementMethod: FiniteElementMethod, rectangle_grid
using Ferrite: Triangle
using LinearAlgebra: norm
using SciMLBase: SciMLBase, remake

include(joinpath(@__DIR__, "..", "frontend.jl"))

using ModelingToolkit: t_nounits as t

@variables x y u(..) v(..)
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
Δ(f) = Dx(Dx(f)) + Dy(Dy(f))
const P2 = Dict(u => Lagrange{RefTriangle, 2}())
const tight = (; abstol = 1.0e-10, reltol = 1.0e-10)

@testset verbose = true "time-dependent mass and stiffness operators" begin
    Ω = MeshDomain(rectangle_grid(Triangle, (4, 4)))
    Γl, Γr, Γb, Γt = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    u_exact(t_, x_, y_) = (1 + t_) * (x_^2 + y_^2)
    bcs_dirichlet(Γs) = [[u(t, Γ) ~ (1 + t) * (x^2 + y^2) for Γ in Γs]; u(0, x, y) ~ x^2 + y^2]

    @testset "time-dependent diffusion: Dt(u) ~ (1 + t) * Δ(u) + f" begin
        f = (x^2 + y^2) - 4 * (1 + t)^2
        eq = Dt(u(t, x, y)) ~ (1 + t) * Δ(u(t, x, y)) + f
        sol, prob = fem_solve([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
        # Divergence form Dx((1 + t) * Dx(u)) + Dy((1 + t) * Dy(u))
        eq_div = Dt(u(t, x, y)) ~ Dx((1 + t) * Dx(u(t, x, y))) + Dy((1 + t) * Dy(u(t, x, y))) + f
        sol_div, _ = fem_solve([eq_div], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol_div)
        @test nodal_error(sol_div, u(t, x, y), u_exact) <= 1.0e-8
        # Initial residual with consistent_du0 is zero at t0
        res = similar(prob.u0)
        prob.f(res, prob.du0, prob.u0, prob.p, 0.0)
        @test norm(res, Inf) <= 1.0e-10
    end

    @testset "homogeneous Dt(u) ~ (1 + t) * Δ(u) decays along sin(πx)sin(πy)" begin
        Ωf = MeshDomain(rectangle_grid(Triangle, (16, 16)))
        eq = Dt(u(t, x, y)) ~ (1 + t) * Δ(u(t, x, y))
        bcs = [[u(t, Γ) ~ 0 for Γ in boundarypieces(Ωf)]; u(0, x, y) ~ sin(pi * x) * sin(pi * y)]
        sol, _ = fem_solve([eq], bcs, Ωf, (x, y), t, [u(t, x, y)]; tspan = (0.0, 0.1), solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        exact(t_, x_, y_) = exp(-2 * pi^2 * (t_ + t_^2 / 2)) * sin(pi * x_) * sin(pi * y_)
        @test nodal_error(sol, u(t, x, y), exact) <= 5.0e-3
    end

    @testset "time-dependent mass: (1 + t) * Dt(u) ~ Δ(u) + f" begin
        f = (1 + t) * (x^2 + y^2 - 4)
        eq = (1 + t) * Dt(u(t, x, y)) ~ Δ(u(t, x, y)) + f
        sol, prob = fem_solve([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
        @test all(prob.differential_vars[setdiff(1:length(prob.u0), FiniteElementMethod.prescribed_dofs(sol.disc_data.space))])
        res = similar(prob.u0)
        prob.f(res, prob.du0, prob.u0, prob.p, 0.0)
        @test norm(res, Inf) <= 1.0e-10
    end

    @testset "time-dependent mass vanishing at t = 0 keeps differential_vars true" begin
        eq = sin(t) * Dt(u(t, x, y)) ~ Δ(u(t, x, y)) + sin(t) * (x^2 + y^2) - 4 * (1 + t)
        bcs_t0 = [[u(t, Γ) ~ (1 + t) * (x^2 + y^2) for Γ in (Γl, Γr, Γb, Γt)]; u(0.5, x, y) ~ 1.5 * (x^2 + y^2)]
        sol, prob = fem_solve(
            [eq], bcs_t0, Ω, (x, y), t, [u(t, x, y)];
            spaces = P2, tspan = (0.5, 1.5), solve_kwargs = tight
        )
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
        free = setdiff(1:length(prob.u0), FiniteElementMethod.prescribed_dofs(sol.disc_data.space))
        @test all(prob.differential_vars[free])
        # Even when t0 = 0 makes sin(t) vanish at t0, differential_vars stays true on free dofs.
        @named sys0 = PDESystem([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
        ops0 = FiniteElementMethod._lower(sys0, FEMDiscretization(Ω, t; spaces = P2)).ops
        @test all(ops0.differential_vars[free])
    end

    @testset "time-dependent reaction: Dt(u) ~ Δ(u) + sin(t) * u + f" begin
        f = (x^2 + y^2) - 4 * (1 + t) - sin(t) * (1 + t) * (x^2 + y^2)
        eq = Dt(u(t, x, y)) ~ Δ(u(t, x, y)) + sin(t) * u(t, x, y) + f
        sol, _ = fem_solve([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
    end

    @testset "time-dependent advection velocity (Galerkin and SUPG)" begin
        bx = 1 + t
        by = 2 - t
        f = (x^2 + y^2) - 4 * (1 + t) + bx * 2x * (1 + t) + by * 2y * (1 + t)
        eq = Dt(u(t, x, y)) ~ Δ(u(t, x, y)) - bx * Dx(u(t, x, y)) - by * Dy(u(t, x, y)) + f
        sol, _ = fem_solve([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8

        sol_supg, _ = fem_solve(
            [eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)];
            spaces = P2, test_space = SUPG((h, b) -> h / (2 * sqrt(sum(abs2, b)))), solve_kwargs = tight
        )
        @test SciMLBase.successful_retcode(sol_supg)
        @test nodal_error(sol_supg, u(t, x, y), u_exact) <= 1.0e-8
    end

    @testset "time-dependent Robin coefficient" begin
        f = (x^2 + y^2) - 4 * (1 + t)
        eq = Dt(u(t, x, y)) ~ Δ(u(t, x, y)) + f
        α = 1 + t + y
        g = 2 * (1 + t) + α * (1 + t) * (1 + y^2)
        bcs = [
            u(t, Γl) ~ (1 + t) * (x^2 + y^2), u(t, Γb) ~ (1 + t) * (x^2 + y^2), u(t, Γt) ~ (1 + t) * (x^2 + y^2),
            NormalDerivative(Γr)(u(t, Γr)) + α * u(t, Γr) ~ g, u(0, x, y) ~ x^2 + y^2,
        ]
        sol, _ = fem_solve([eq], bcs, Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
    end

    @testset "combined time-dependent mass, stiffness, Robin, source and Dirichlet" begin
        α = 1 + t
        f = (1 + t) * (x^2 + y^2) - 4 * (1 + t)^2 + (1 + t) * 2x * (1 + t) - sin(t) * (1 + t) * (x^2 + y^2)
        eq = (1 + t) * Dt(u(t, x, y)) ~ Dx((1 + t) * Dx(u(t, x, y))) + Dy((1 + t) * Dy(u(t, x, y))) - (1 + t) * Dx(u(t, x, y)) + sin(t) * u(t, x, y) + f
        g = (1 + t) * 2 * (1 + t) + α * (1 + t) * (1 + y^2)
        bcs = [
            u(t, Γl) ~ (1 + t) * (x^2 + y^2), u(t, Γb) ~ (1 + t) * (x^2 + y^2), u(t, Γt) ~ (1 + t) * (x^2 + y^2),
            (1 + t) * NormalDerivative(Γr)(u(t, Γr)) + α * u(t, Γr) ~ g, u(0, x, y) ~ x^2 + y^2,
        ]
        sol, _ = fem_solve([eq], bcs, Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
    end

    @testset "dirichlet = :eliminate with time-dependent mass and stiffness" begin
        # u*(t, x, y) = 1 + x + 2y + x(1 - x)(1 + t): Dirichlet data on left/right are constant in time.
        u_el(t_, x_, y_) = 1 + x_ + 2y_ + x_ * (1 - x_) * (1 + t_)
        f = (1 + t) * x * (1 - x) + 2 * (1 + t)^2
        eq = (1 + t) * Dt(u(t, x, y)) ~ Dx((1 + t) * Dx(u(t, x, y))) + Dy((1 + t) * Dy(u(t, x, y))) + f
        bcs = [
            u(t, Γl) ~ 1 + 2y, u(t, Γr) ~ 2 + 2y,
            (1 + t) * NormalDerivative(Γb)(u(t, Γb)) ~ -2 * (1 + t),
            (1 + t) * NormalDerivative(Γt)(u(t, Γt)) ~ 2 * (1 + t),
            u(0, x, y) ~ 1 + x + 2y + x * (1 - x),
        ]
        el_kwargs = (; tight..., saveat = 0.1)
        sol_alg, _ = fem_solve([eq], bcs, Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = el_kwargs)
        sol_el, prob_el = fem_solve([eq], bcs, Ω, (x, y), t, [u(t, x, y)]; spaces = P2, dirichlet = :eliminate, solve_kwargs = el_kwargs)
        @test SciMLBase.successful_retcode(sol_el)
        @test sol_el.t ≈ sol_alg.t
        @test nodal_error(sol_el, u(t, x, y), u_el) <= 1.0e-8
        @test maximum(abs, sol_el[u(t, x, y)] - sol_alg[u(t, x, y)]) <= 1.0e-8
        res = similar(prob_el.u0)
        prob_el.f(res, prob_el.du0, prob_el.u0, prob_el.p, 0.0)
        @test norm(res, Inf) <= 1.0e-10
    end

    @testset "periodic boundary conditions with time-dependent diffusion" begin
        Ωp = MeshDomain(rectangle_grid(Triangle, (12, 12)))
        Γlp, Γrp, Γbp, Γtp = boundarypiece.(Ωp, (:left, :right, :bottom, :top))
        eq = Dt(u(t, x, y)) ~ (1 + t) * Δ(u(t, x, y))
        bcs = [
            u(t, Γlp) ~ u(t, Γrp), u(t, Γbp) ~ u(t, Γtp),
            u(0, x, y) ~ sin(2pi * x) * sin(2pi * y),
        ]
        sol, _ = fem_solve([eq], bcs, Ωp, (x, y), t, [u(t, x, y)]; spaces = P2, tspan = (0.0, 0.05), solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        exact(t_, x_, y_) = exp(-8 * pi^2 * (t_ + t_^2 / 2)) * sin(2pi * x_) * sin(2pi * y_)
        @test nodal_error(sol, u(t, x, y), exact) <= 1.0e-3
    end

    @testset "nonlinear term combined with time-dependent diffusion" begin
        f = (x^2 + y^2) - 4 * (1 + t)^2 + ((1 + t) * (x^2 + y^2))^3
        eq = Dt(u(t, x, y)) ~ (1 + t) * Δ(u(t, x, y)) - u(t, x, y)^3 + f
        sol, _ = fem_solve([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), Ω, (x, y), t, [u(t, x, y)]; spaces = P2, solve_kwargs = tight)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
    end

    @testset "coupled system with time-dependent algebraic coefficient" begin
        eq_u = Dt(u(t, x, y)) ~ Δ(u(t, x, y)) + v(t, x, y) + (x^2 + y^2) - 4 * (1 + t) - (1 + t) * (x^2 + y^2)
        eq_v = 0 ~ Δ(v(t, x, y)) + sin(t) * v(t, x, y) - u(t, x, y) + (1 + t) * (x^2 + y^2) - 4 * (1 + t) - sin(t) * (1 + t) * (x^2 + y^2)
        bcs = [
            [u(t, Γ) ~ (1 + t) * (x^2 + y^2) for Γ in (Γl, Γr, Γb, Γt)];
            [v(t, Γ) ~ (1 + t) * (x^2 + y^2) for Γ in (Γl, Γr, Γb, Γt)];
            u(0, x, y) ~ x^2 + y^2;
        ]
        sol, prob = fem_solve(
            [eq_u, eq_v], bcs, Ω, (x, y), t, [u(t, x, y), v(t, x, y)];
            spaces = Dict(u => Lagrange{RefTriangle, 2}(), v => Lagrange{RefTriangle, 2}()),
            pairing = Dict(eq_v => v), solve_kwargs = tight
        )
        @test SciMLBase.successful_retcode(sol)
        @test !haskey(prob.kwargs, :abstol) # v is present via sin(t)*v, so not index-2 even at t = 0
        @test nodal_error(sol, u(t, x, y), u_exact) <= 1.0e-8
        @test nodal_error(sol, v(t, x, y), u_exact) <= 1.0e-8
    end

    @testset "Jacobian matches finite differences at multiple times and overlapping calls" begin
        eq = (1 + t) * Dt(u(t, x, y)) ~ (1 + 2t) * Δ(u(t, x, y)) + sin(t) * u(t, x, y)
        @named sys = PDESystem([eq], bcs_dirichlet((Γl, Γr, Γb, Γt)), [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
        prob = discretize(sys, FEMDiscretization(Ω, t))
        n = length(prob.u0)
        u_test = randn(n)
        du_test = randn(n)
        for tk in (0.0, 0.37, 0.91)
            J = copy(prob.f.jac_prototype)
            γ = 2.5
            prob.f.jac(J, du_test, u_test, prob.p, γ, tk)
            ε = 1.0e-7
            r0, rp, rm = zeros(n), zeros(n), zeros(n)
            prob.f(r0, du_test, u_test, prob.p, tk)
            for j in 1:n
                du_p, u_p = copy(du_test), copy(u_test)
                du_m, u_m = copy(du_test), copy(u_test)
                u_p[j] += ε; du_p[j] += γ * ε
                u_m[j] -= ε; du_m[j] -= γ * ε
                prob.f(rp, du_p, u_p, prob.p, tk)
                prob.f(rm, du_m, u_m, prob.p, tk)
                @test norm((rp - rm) / (2ε) - J[:, j]) <= 1.0e-6
            end
        end
        # Overlapping / concurrent evaluations on remakes at different t
        prob2 = remake(prob; u0 = copy(prob.u0))
        r1, r2 = zeros(n), zeros(n)
        t1_task = Threads.@spawn prob.f(r1, du_test, u_test, prob.p, 0.2)
        t2_task = Threads.@spawn prob2.f(r2, du_test, u_test, prob2.p, 0.8)
        wait(t1_task); wait(t2_task)
        r1_ref, r2_ref = zeros(n), zeros(n)
        prob.f(r1_ref, du_test, u_test, prob.p, 0.2)
        prob2.f(r2_ref, du_test, u_test, prob2.p, 0.8)
        @test r1 == r1_ref
        @test r2 == r2_ref
        # symbolic_discretize exposes DLop
        sym, tspan = symbolic_discretize(sys, FEMDiscretization(Ω, t))
        @test tspan == (0.0, 1.0)
        @test hasproperty(sym, :DLop)
    end

    @testset "operators rejects time-dependent mass, stiffness, and Robin coefficients" begin
        bcs_d = bcs_dirichlet((Γl, Γr, Γb, Γt))
        for eq in (
                Dt(u(t, x, y)) ~ (1 + t) * Δ(u(t, x, y)),
                (1 + t) * Dt(u(t, x, y)) ~ Δ(u(t, x, y)),
                Dt(u(t, x, y)) ~ Δ(u(t, x, y)) + sin(t) * u(t, x, y),
            )
            @named sys = PDESystem([eq], bcs_d, [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
            @test_throws "operators needs time-independent mass and stiffness operators" FiniteElementMethod.operators(sys, FEMDiscretization(Ω, t))
        end
        bcs_rob = [
            u(t, Γl) ~ 0, u(t, Γb) ~ 0, u(t, Γt) ~ 0,
            NormalDerivative(Γr)(u(t, Γr)) + (1 + t) * u(t, Γr) ~ 0, u(0, x, y) ~ 0,
        ]
        @named sys_rob = PDESystem([Dt(u(t, x, y)) ~ Δ(u(t, x, y))], bcs_rob, [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
        @test_throws "operators needs time-independent mass and stiffness operators" FiniteElementMethod.operators(sys_rob, FEMDiscretization(Ω, t))
    end
end
