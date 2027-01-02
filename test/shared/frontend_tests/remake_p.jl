# `remake(prob; p)` rebuilds the operators and Dirichlet data that depend on the new parameter
# values. The expected solutions are discrete identities or polynomials in the finite-element
# space, so a solve that kept the operators from the original value fails them.
using Test
using FiniteElementMethod: FiniteElementMethod, FEMOperators, numeric_dae_problem, rectangle_grid
using Ferrite: Triangle, RefTriangle
using LinearAlgebra: I
using SparseArrays: sparse
using SciMLBase: SciMLBase, remake
using SciMLBase.SymbolicIndexingInterface: getp
using NonlinearSolveFirstOrder: NewtonRaphson
using ForwardDiff: ForwardDiff

include(joinpath(@__DIR__, "..", "frontend.jl"))

using ModelingToolkit: t_nounits as t

@parameters D g c
@variables x y u(..)
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)

square(n = 3) = MeshDomain(rectangle_grid(Triangle, (n, n)))
sides(Ω) = boundarypiece.(Ω, (:left, :right, :bottom, :top))
p2(u) = Dict(u => Lagrange{RefTriangle, 2}())

function steady_values(sol)
    return sol[only(sol.dvs)]
end

@testset verbose = true "remake(prob; p) reassembles a steady diffusivity" begin
    Ω = square()
    # 0 = ∇·(k ∇u) + 1 with u = 0 on the boundary. For constant k the discrete system is
    # k K u = F, so the nodal vector at k scales exactly as 1/k.
    eq = Dx(D * Dx(u(x, y))) + Dy(D * Dy(u(x, y))) ~ -1
    bcs = [u(Γ) ~ 0 for Γ in sides(Ω)]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], [D => 1.0])
    prob = discretize(pdesys, FEMDiscretization(Ω))
    alg = NewtonRaphson()
    sol1 = solve(prob, alg; abstol = 1.0e-12)
    @test SciMLBase.successful_retcode(sol1)
    u1 = steady_values(sol1)
    @testset "the same p, and a new u0, still solve" begin
        same = solve(remake(prob; p = [D => 1.0]), alg; abstol = 1.0e-12)
        @test SciMLBase.successful_retcode(same)
        @test maximum(abs, steady_values(same) - u1) <= 1.0e-8
        @test SciMLBase.successful_retcode(solve(remake(prob; u0 = copy(prob.u0)), alg; abstol = 1.0e-12))
    end
    @testset "k = 2 gives half the solution" begin
        sol2 = solve(remake(prob; p = [D => 2.0]), alg; abstol = 1.0e-12)
        u2 = steady_values(sol2)
        @test SciMLBase.successful_retcode(sol2)
        @test maximum(abs, u2 - u1 ./ 2) <= 1.0e-8
        @test maximum(abs, u2 - u1) > 1.0e-3
        soln = solve(remake(prob; p = [2.0]), alg; abstol = 1.0e-12)
        @test maximum(abs, steady_values(soln) - u1 ./ 2) <= 1.0e-8
    end
    @testset "editing prob.p in place is reassembled too" begin
        edited = discretize(pdesys, FEMDiscretization(Ω))
        edited.p[1] = 3.0
        sol3 = solve(edited, alg; abstol = 1.0e-12)
        @test maximum(abs, steady_values(sol3) - u1 ./ 3) <= 1.0e-8
    end
    @testset "a parameter sweep retains one cached assembly per vector" begin
        edited = discretize(pdesys, FEMDiscretization(Ω))
        for value in (2.0, 3.0, 4.0, 5.0, 2.0)
            edited.p[1] = value
            sol = solve(edited, alg; abstol = 1.0e-12)
            @test SciMLBase.successful_retcode(sol)
            @test maximum(abs, steady_values(sol) - u1 ./ value) <= 1.0e-8
        end
        @test length(edited.f.f.asm.cache) == 1
    end
end

@testset verbose = true "remake of a constant Dirichlet value, dirichlet = $mode" for mode in (:algebraic, :eliminate)
    # Laplace's equation with u = g on the boundary is solved by the constant g, at every node.
    Ω = square()
    eq = Dx(Dx(u(x, y))) + Dy(Dy(u(x, y))) ~ 0
    bcs = [u(Γ) ~ g for Γ in sides(Ω)]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], [g => 1.0])
    prob = discretize(pdesys, FEMDiscretization(Ω; dirichlet = mode))
    sol = solve(remake(prob; p = [g => 3.0]), NewtonRaphson(); abstol = 1.0e-12)
    @test SciMLBase.successful_retcode(sol)
    @test maximum(abs, steady_values(sol) .- 3) <= 1.0e-8
    original = solve(prob, NewtonRaphson(); abstol = 1.0e-12)
    @test maximum(abs, steady_values(sol) - steady_values(original)) > 1
end

@testset verbose = true "an unused parameter can be remade" begin
    Ω = square()
    eq = Dx(Dx(u(x, y))) + Dy(Dy(u(x, y))) ~ -1
    bcs = [u(Γ) ~ 0 for Γ in sides(Ω)]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], [c => 1.0])
    prob = discretize(pdesys, FEMDiscretization(Ω))
    sol = solve(prob, NewtonRaphson(); abstol = 1.0e-12)
    moved = solve(remake(prob; p = [c => 5.0]), NewtonRaphson(); abstol = 1.0e-12)
    @test SciMLBase.successful_retcode(moved)
    @test maximum(abs, steady_values(moved) - steady_values(sol)) <= 1.0e-8
end

@testset verbose = true "an array parameter" begin
    # u = q₁ x² + q₂ y² solves q₁ u_xx + q₂ u_yy = 2(q₁² + q₂²), and it lies in the P2 space.
    # q = [2, 3] and q = [3, 2] are different solutions, so a remake that ignores the array fails.
    Ω = square(4)
    @parameters q[1:2]
    eq = q[1] * Dx(Dx(u(x, y))) + q[2] * Dy(Dy(u(x, y))) ~ 2 * (q[1]^2 + q[2]^2)
    function problem(ps)
        bcs = [u(Γ) ~ q[1] * x^2 + q[2] * y^2 for Γ in sides(Ω)]
        @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], ps)
        return discretize(pdesys, FEMDiscretization(Ω; spaces = p2(u)))
    end
    prob = problem([q => [1.0, 1.0]])
    sol = solve(remake(prob; p = [q => [2.0, 3.0]]), NewtonRaphson(); abstol = 1.0e-12)
    @test SciMLBase.successful_retcode(sol)
    xs = sol[Num(x)]
    ys = sol[Num(y)]
    expect = 2 .* xs .^ 2 .+ 3 .* ys .^ 2
    @test maximum(abs, steady_values(sol) - expect) <= 1.0e-8
    swapped = solve(remake(prob; p = [q => [3.0, 2.0]]), NewtonRaphson(); abstol = 1.0e-12)
    @test maximum(abs, steady_values(swapped) - expect) > 0.1
    from_elements = problem([q[1] => 2.0, q[2] => 3.0])
    direct = solve(from_elements, NewtonRaphson(); abstol = 1.0e-12)
    @test maximum(abs, steady_values(direct) - expect) <= 1.0e-8
end

@testset verbose = true "remake of a transient diffusivity and its Dirichlet data" begin
    # u = x² + y² + 4 D t lies in the P2 space and solves u_t = D Δu. The initial value does not
    # depend on D; the boundary value does, and it depends on time, so the rows stay algebraic.
    Ω = square(4)
    eq = Dt(u(t, x, y)) ~ D * (Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y))))
    bcs = [[u(t, Γ) ~ x^2 + y^2 + 4 * D * t for Γ in sides(Ω)]; u(0, x, y) ~ x^2 + y^2]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.25)], [t, x, y], [u(t, x, y)], [D => 1.0])
    prob = discretize(pdesys, FEMDiscretization(Ω, t; spaces = p2(u)))
    exact(t_, x_, y_) = x_^2 + y_^2 + 4 * 2.0 * t_
    kop = getp(prob.f.sys, prob.f.sys.Kop)(prob.p)
    same = remake(prob; p = [D => 1.0])
    @test getp(same.f.sys, same.f.sys.Kop)(same.p) === kop
    changed = remake(prob; p = [D => 2.0])
    sol = solve(changed, EXACT_ROWS; abstol = 1.0e-10, reltol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol)
    @test nodal_error(sol, u(t, x, y), exact) <= 1.0e-6
    @test getp(changed.f.sys, changed.f.sys.Kop)(changed.p) !== kop
    @test SciMLBase.successful_retcode(solve(remake(prob; u0 = copy(prob.u0)), EXACT_ROWS; abstol = 1.0e-8, reltol = 1.0e-8))
end

@testset verbose = true "remake of an array diffusivity" begin
    # u = x² + y² + 2(q₁ + q₂) t solves u_t = q₁ u_xx + q₂ u_yy and lies in the P2 space.
    Ω = square(3)
    @parameters q[1:2]
    eq = Dt(u(t, x, y)) ~ q[1] * Dx(Dx(u(t, x, y))) + q[2] * Dy(Dy(u(t, x, y)))
    bcs = [[u(t, Γ) ~ x^2 + y^2 + 2 * (q[1] + q[2]) * t for Γ in sides(Ω)]; u(0, x, y) ~ x^2 + y^2]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.2)], [t, x, y], [u(t, x, y)], [q => [1.0, 1.0]])
    prob = discretize(pdesys, FEMDiscretization(Ω, t; spaces = p2(u)))
    sol = solve(remake(prob; p = [q => [2.0, 3.0]]), EXACT_ROWS; abstol = 1.0e-10, reltol = 1.0e-10)
    exact(t_, x_, y_) = x_^2 + y_^2 + 2 * (2.0 + 3.0) * t_
    @test SciMLBase.successful_retcode(sol)
    @test nodal_error(sol, u(t, x, y), exact) <= 1.0e-6
end

@testset verbose = true "numeric_dae_problem without a recipe still rejects a new p" begin
    K = sparse(1.0I, 1, 1)
    ops = FEMOperators(K, copy(K), [0.0], [:u => 1:1])
    prob = numeric_dae_problem(ops, [0.0], (0.0, 1.0); parameters = [D => 1.0])
    moved = remake(prob; p = [D => 2.0])
    err = try
        prob.f(zeros(1), [0.0], [0.0], moved.p, 0.0)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("parameter D", sprint(showerror, err))
    @test occursin("discretize", sprint(showerror, err))
end

@testset verbose = true "a Dual parameter is rejected when an operator depends on it" begin
    Ω = square()
    eq = Dx(D * Dx(u(x, y))) + Dy(D * Dy(u(x, y))) ~ -1
    bcs = [u(Γ) ~ 0 for Γ in sides(Ω)]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], [D => 1.0])
    prob = discretize(pdesys, FEMDiscretization(Ω))
    err = try
        solve(remake(prob; p = [D => ForwardDiff.Dual(2.0, 1.0)]), NewtonRaphson())
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Dual", sprint(showerror, err))
end
