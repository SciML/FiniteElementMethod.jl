# The data API for callers that build their own system around the operators: `operators`,
# `facet_dofs`, `dof_coordinates` and `cell_dofs`.
using Test
using FiniteElementMethod: FiniteElementMethod, rectangle_grid, facet_dofs, dof_coordinates, cell_dofs, prescribed_dofs
using Ferrite: Quadrilateral, Triangle

include(joinpath(@__DIR__, "..", "frontend.jl"))

using ModelingToolkit: t_nounits as t
using SparseArrays: nnz
using Symbolics: Symbolics, @register_symbolic

@variables x y u(..)
twice(u) = 2u
@register_symbolic twice(u)
Symbolics.@register_derivative twice(u) 1 Symbolics.unwrap(Num(2))
shifted(u) = 2u + 1
@register_symbolic shifted(u)
Symbolics.@register_derivative shifted(u) 1 Symbolics.unwrap(Num(2))
positive(u) = u > 0 ? u : throw(DomainError(u))
@register_symbolic positive(u)
Symbolics.@register_derivative positive(u) 1 Symbolics.unwrap(Num(1))
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
heat = Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))

function heat_system(Ω, bcs; eq = heat)
    @named pdesys = PDESystem([eq], [bcs; u(0, x, y) ~ x], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
    return pdesys
end

@testset verbose = true "operators" begin
    @testset "Neumann heat on a rectangle, P1 quadrilaterals" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (4, 3); hi = (2.0, 1.0)))
        ops = @test_logs (:warn,) match_mode = :any FiniteElementMethod.operators(heat_system(Ω, Equation[]), FEMDiscretization(Ω, t))
        n = 5 * 4
        @test size(ops.M) == size(ops.K) == (n, n)
        @test ops.fields == [:u => 1:n]
        @test sum(ops.M) ≈ 2.0                      # ∫ 1 dΩ
        @test maximum(abs, ops.K * ones(n)) < 1.0e-12   # constants are in the kernel
        @test ops.M ≈ ops.M' && ops.K ≈ ops.K'
        @test all(ops.differential_vars)
        @test iszero(ops.F) && isempty(ops.prescribed)
        X = dof_coordinates(ops.metadata)
        @test ops.u0 ≈ X[1, :]
    end

    @testset "Dirichlet rows are left unconstrained" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (4, 3)))
        left, right = boundarypiece.(Ω, (:left, :right))
        pdesys = heat_system(Ω, [u(t, left) ~ 2.0, u(t, right) ~ 0.0])
        disc = FEMDiscretization(Ω, t; natural = [:top, :bottom])
        ops = FiniteElementMethod.operators(pdesys, disc)
        md = ops.metadata
        @test sort(ops.prescribed) == sort([facet_dofs(md, left, u); facet_dofs(md, right, u)])
        @test maximum(abs, ops.K * ones(size(ops.K, 1))) < 1.0e-12
        @test ops.u0[facet_dofs(md, left, u)] ≈ fill(2.0, 4)
        # u0 is the full dof vector, so it lines up with the rows of M and K.
        @test length(ops.u0) == size(ops.K, 1)
        # Off the Dirichlet rows the operators are those of the DAEProblem.
        prob = discretize(pdesys, disc)
        free = setdiff(1:size(ops.K, 1), ops.prescribed)
        res = zeros(length(prob.u0))
        du = randn(length(prob.u0))
        prob.f(res, du, prob.u0, prob.p, 0.0)
        @test res[free] ≈ (ops.M * du + ops.K * prob.u0 - ops.F)[free]
    end

    @testset "dirichlet = :eliminate still returns the full dof vector" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (4, 3)))
        left, right = boundarypiece.(Ω, (:left, :right))
        pdesys = heat_system(Ω, [u(t, left) ~ 2.0, u(t, right) ~ 0.0])
        disc = FEMDiscretization(Ω, t; dirichlet = :eliminate, natural = [:top, :bottom])
        ops = FiniteElementMethod.operators(pdesys, disc)
        # operators ignores the elimination: all dofs, with the Dirichlet values on the prescribed ones.
        @test length(ops.u0) == size(ops.K, 1) == 5 * 4
        @test ops.u0[facet_dofs(ops.metadata, left, u)] ≈ fill(2.0, 4)
        @test ops.u0[facet_dofs(ops.metadata, right, u)] ≈ zeros(4)
        # The eliminated problem drops exactly the prescribed dofs.
        prob = discretize(pdesys, disc)
        @test length(prob.u0) == length(ops.u0) - length(ops.prescribed)
    end

    @testset "facet_dofs, dof_coordinates and cell_dofs" begin
        Ω = MeshDomain(rectangle_grid(Triangle, (4, 3)))
        left, top = boundarypiece.(Ω, (:left, :top))
        for (order, nleft, ntop) in ((1, 4, 5), (2, 7, 9))
            ops = @test_logs (:warn,) match_mode = :any FiniteElementMethod.operators(
                heat_system(Ω, Equation[]), FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, order}()))
            )
            md = ops.metadata
            X = dof_coordinates(md)
            @test size(X) == (2, size(ops.K, 1))
            dl = facet_dofs(md, left, u)
            @test length(dl) == nleft && issorted(dl)
            @test all(iszero, X[1, dl])
            @test facet_dofs(md, "top", :u) == facet_dofs(md, top, u)
            @test length(facet_dofs(md, top, u(t, x, y))) == ntop
            @test all(≈(1.0), X[2, facet_dofs(md, :top, u)])
            C = cell_dofs(md, u)
            @test size(C) == (order == 1 ? 3 : 6, 4 * 3 * 2)
            @test sort!(unique(vec(C))) == 1:size(ops.K, 1)
        end
    end

    @testset "a coordinate switch between affine reactions stays linear" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (4, 4)))
        left = boundarypiece(Ω, :left)
        U = u(t, x, y)
        lap = Dx(Dx(U)) + Dy(Dy(U))
        disc = FEMDiscretization(Ω, t; natural = [:right, :top, :bottom])
        stiffness(reaction) = FiniteElementMethod.operators(heat_system(Ω, [u(t, left) ~ 0]; eq = Dt(U) ~ lap - reaction), disc).K
        K_ref = stiffness(ifelse(x < 0.5, 1, 2) * U)
        @test stiffness(ifelse(x < 0.5, U, 2U)) ≈ K_ref
        @test stiffness(ifelse(x >= 0.5, 2U, U)) ≈ K_ref
        for switch in (Symbolics.ifelse_eager, Symbolics.ifelse_branching)
            @test stiffness(switch(x < 0.5, U, 2U)) ≈ K_ref
            @test stiffness(switch(x >= 0.5, 2U, U)) ≈ K_ref
        end
        @test_throws "operators returns linear operators only" stiffness(ifelse(U > 1.5, U, 2U))
        # Elementwise-linear heads of the state are bilinear; any other head of the state is nonlinear.
        @test stiffness(deg2rad(U)) ≈ stiffness((pi / 180) * U)
        @test stiffness(rad2deg(U)) ≈ stiffness((180 / pi) * U)
        @test stiffness(real(U)) ≈ stiffness(U)
        for g in (sign, floor, ceil)
            @test_throws "operators returns linear operators only" stiffness(g(U))
        end
    end

    @testset "fma and a registered function with a constant derivative stay linear" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (2, 2)))
        U = u(t, x, y)
        disc = FEMDiscretization(Ω, t; boundary_check = :off)
        stiffness(reaction) = FiniteElementMethod.operators(heat_system(Ω, Equation[]; eq = Dt(U) ~ -reaction), disc).K
        K_ref = stiffness(2U)
        @test sum(K_ref) ≈ 2                        # ∫ 2 dΩ
        @test stiffness(twice(U)) ≈ K_ref
        @test_throws "operators returns linear operators only" stiffness(twice(floor(U)))
        # `fma` has a symbolic method from Symbolics 7.51 on.
        if pkgversion(Symbolics) >= v"7.51"
            @test stiffness(fma(2.0, U, 0.0)) ≈ K_ref
            @test_throws "operators returns linear operators only" stiffness(fma(2.0, floor(U), 0.0))
        end
    end

    @testset "the offset of an affine reaction goes to the load vector" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (2, 2)))
        U = u(t, x, y)
        disc = FEMDiscretization(Ω, t; boundary_check = :off)
        ops(reaction) = FiniteElementMethod.operators(heat_system(Ω, Equation[]; eq = Dt(U) ~ -reaction), disc)
        cases = Any[
            (ifelse(x < 0.5, U + 1, 2U + 2), ifelse(x < 0.5, 1, 2) * U + ifelse(x < 0.5, 1, 2), 1.5, -1.5),
            (ifelse(x < 0.5, U + 1, U), U + ifelse(x < 0.5, 1, 0), 1.0, -0.5),
            (shifted(U), 2U + 1, 2.0, -1.0),
        ]
        pkgversion(Symbolics) >= v"7.51" && push!(cases, (fma(2.0, U, 1.0), 2U + 1, 2.0, -1.0))
        @testset "$reaction" for (reaction, separated, sumK, sumF) in cases
            got, ref = ops(reaction), ops(separated)
            @test sum(got.K) ≈ sumK
            @test sum(got.F) ≈ sumF
            @test got.K ≈ ref.K && got.F ≈ ref.F
        end
        # x > 0 on the whole mesh, so `positive` is never called.
        @test ops(Symbolics.ifelse_branching(x < 0, positive(U), U)).K ≈ ops(U).K
    end

    @testset "a state-free coefficient may use any head, wherever the mesh sits" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (4, 4); lo = (101.0, 0.0), hi = (102.0, 1.0)))
        left = boundarypiece(Ω, :left)
        U = u(t, x, y)
        disc = FEMDiscretization(Ω, t; natural = [:right, :top, :bottom])
        stiffness(reaction) = FiniteElementMethod.operators(heat_system(Ω, [u(t, left) ~ 0]; eq = Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U)) - reaction), disc).K
        @test stiffness(sqrt(x - 100) * deg2rad(U)) ≈ stiffness(sqrt(x - 100) * (pi / 180) * U)
    end

    @testset "rejections" begin
        Ω = MeshDomain(rectangle_grid(Quadrilateral, (2, 2)))
        left = boundarypiece(Ω, :left)
        msg(f) = errmsg(f)
        nonlinear = Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y))) - u(t, x, y)^3
        @test occursin("nonlinear", msg(() -> FiniteElementMethod.operators(heat_system(Ω, [u(t, left) ~ 0]; eq = nonlinear), FEMDiscretization(Ω, t; natural = [:right, :top, :bottom]))))
        @test_throws "operators returns linear operators only" FiniteElementMethod.operators(
            heat_system(Ω, [u(t, left) ~ 0]; eq = nonlinear), FEMDiscretization(Ω, t; natural = [:right, :top, :bottom])
        )
        @test occursin("constant in time", msg(() -> FiniteElementMethod.operators(heat_system(Ω, [u(t, left) ~ sin(t)]), FEMDiscretization(Ω, t; natural = [:right, :top, :bottom]))))
        sourced = Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y))) + t
        @test occursin("time-independent", msg(() -> FiniteElementMethod.operators(heat_system(Ω, [u(t, left) ~ 0]; eq = sourced), FEMDiscretization(Ω, t; natural = [:right, :top, :bottom]))))
        ops = FiniteElementMethod.operators(heat_system(Ω, [u(t, left) ~ 0]), FEMDiscretization(Ω, t; natural = [:right, :top, :bottom]))
        @test occursin("not a facet set", msg(() -> facet_dofs(ops.metadata, "nope", u)))
        @test occursin("not a field", msg(() -> facet_dofs(ops.metadata, left, :v)))
    end
end
