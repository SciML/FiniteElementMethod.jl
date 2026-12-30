# End-to-end SUPG through the PDESystem front end (spec §1 goal 4, §10.1 SUPG row, §11.1 M4):
# FEMDiscretization(Ω, t; test_space = SUPG(τ)) on a convection-dominated problem, against Galerkin.
using Test
using FiniteElementMethod: FiniteElementMethod, rectangle_grid
using Ferrite: Ferrite, Triangle, Quadrilateral, Line, Vec, RefQuadrilateral
using LinearAlgebra: norm, tr, ⋅

include(joinpath(@__DIR__, "..", "frontend.jl"))

using ModelingToolkit: t_nounits as t
using Symbolics: Symbolics, @register_symbolic, expand_derivatives
using SymbolicUtils: SymbolicUtils

@variables x y u(..) w(..)
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
Dx_(r) = Differential(r)
sides(Ω) = boundarypiece.(Ω, (:left, :right, :bottom, :top))

# u_t = εu″ − u′ on (0, 1), u(0) = 0, u(1) = 1, u(0, x) = x, marched to its steady state, the boundary layer
# (e^{x/ε} − 1)/(e^{1/ε} − 1). With 20 cells the cell Péclet number is 2.5.
const EPS = 0.01
layer(x_) = expm1(x_ / EPS) / expm1(1 / EPS)
optimal_τ(hK, b) = (Pe = abs(b[1]) * hK / (2EPS); hK / (2abs(b[1])) * (coth(Pe) - 1 / Pe))

function boundary_layer(test_space; nel = 20)
    Ω = MeshDomain(rectangle_grid(Line, (nel,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    eq = Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - Dx(u(t, x))
    sol, _ = fem_solve([eq], [u(t, lo) ~ 0.0, u(t, hi) ~ 1.0, u(0, x) ~ x], Ω, (x,), t, [u(t, x)]; tspan = (0.0, 5.0), test_space)
    @test SciMLBase.successful_retcode(sol)
    steady = sol[u(t, x)][end, :]
    return steady, maximum(abs.(steady .- layer.(sol[x])))
end

# M and K of ∂ₜu = ε Δu − b·∇u on a P1 quadrilateral grid, assembled with Ferrite as the SUPG weak form
# ∫ (v + τ b·∇v)(u_t) + ε ∇v·∇u + v b·∇u + τ (b·∇v)(−ε Δu + b·∇u), with the cell diameter hK and the front end's
# quadrature order 2. A τ of 0 is Galerkin.
function supg_reference(grid, τ, b)
    ip = Ferrite.Lagrange{RefQuadrilateral, 1}()
    dh = Ferrite.DofHandler(grid)
    Ferrite.add!(dh, :u, ip)
    Ferrite.close!(dh)
    cv = Ferrite.CellValues(Ferrite.QuadratureRule{RefQuadrilateral}(2), ip; update_hessians = true)
    M, K = Ferrite.allocate_matrix(dh), Ferrite.allocate_matrix(dh)
    n = Ferrite.getnbasefunctions(cv)
    Me, Ke = zeros(n, n), zeros(n, n)
    for cell in Ferrite.CellIterator(dh)
        Ferrite.reinit!(cv, cell)
        fill!(Me, 0)
        fill!(Ke, 0)
        xs = Ferrite.getcoordinates(cell)
        hK = maximum(norm(xs[i] - xs[j]) for i in eachindex(xs) for j in eachindex(xs))
        for q in 1:Ferrite.getnquadpoints(cv)
            dΩ = Ferrite.getdetJdV(cv, q)
            bq = b(Ferrite.spatial_coordinate(cv, q, xs))
            τq = τ(hK, bq)
            for i in 1:n
                v, ∇v = Ferrite.shape_value(cv, q, i), Ferrite.shape_gradient(cv, q, i)
                for j in 1:n
                    ψ, ∇ψ, Hψ = Ferrite.shape_value(cv, q, j), Ferrite.shape_gradient(cv, q, j), Ferrite.shape_hessian(cv, q, j)
                    Me[i, j] += (v + τq * (bq ⋅ ∇v)) * ψ * dΩ
                    Ke[i, j] += (EPS * (∇v ⋅ ∇ψ) + v * (bq ⋅ ∇ψ) + τq * (bq ⋅ ∇v) * (-EPS * tr(Hψ) + bq ⋅ ∇ψ)) * dΩ
                end
            end
        end
        dofs = Ferrite.celldofs(cell)
        M[dofs, dofs] += Me
        K[dofs, dofs] += Ke
    end
    return M, K
end

@testset "SUPG operators on quadrilaterals against a hand assembly" begin
    Ω = MeshDomain(rectangle_grid(Quadrilateral, (8, 8)))
    U = u(t, x, y)
    bcs = [[u(t, g) ~ 0 for g in boundarypieces(Ω)]; u(0, x, y) ~ 0]
    dom = [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)]
    # coordinate-dependent advection velocity (1 + y, x), and a constant one (1, 1/2)
    @named varying = PDESystem(
        [Dt(U) ~ EPS * (Dx(Dx(U)) + Dy(Dy(U))) - (1 + y) * Dx(U) - x * Dy(U)], bcs, dom, [t, x, y], [U], []
    )
    @named constant = PDESystem(
        [Dt(U) ~ EPS * (Dx(Dx(U)) + Dy(Dy(U))) - Dx(U) - 0.5 * Dy(U)], bcs, dom, [t, x, y], [U], []
    )
    b_varying(X) = Vec(1 + X[2], X[1])
    b_constant(X) = Vec(1.0, 0.5)
    quotient(hK, b) = hK / (2 * sqrt(b[1]^2 + b[2]^2))
    # (name, system, test space, τ(hK, b), b(X)); every case discretizes and matches its hand assembly.
    cases = [
        ("Galerkin", varying, Galerkin(), (hK, b) -> 0.0, b_varying),
        ("τ = hK / 2, b from the equation", varying, SUPG((hK, b) -> 0.5 * hK), (hK, b) -> 0.5 * hK, b_varying),
        ("τ = hK / 2|b|, constant b", constant, SUPG(quotient), quotient, b_constant),
        ("explicit b holding the coordinates", varying, SUPG(0.05; b = [1 + y, x]), (hK, b) -> 0.05, b_varying),
        ("τ = hK / 2|b|, b from the equation", varying, SUPG(quotient), quotient, b_varying),
        ("number τ, constant b", constant, SUPG(0.05), (hK, b) -> 0.05, b_constant),
        ("τ function without hK", varying, SUPG((hK, b) -> 0.05), (hK, b) -> 0.05, b_varying),
        ("τ an expression in the coordinates", varying, SUPG(0.05 * (1 + y)), (hK, b) -> 0.05 * b[1], b_varying),
    ]
    @testset "$name" for (name, pdesys, space, τ, b) in cases
        disc = FEMDiscretization(Ω, t; test_space = space)
        @test discretize(pdesys, disc) isa SciMLBase.DAEProblem
        ops = FiniteElementMethod.operators(pdesys, disc)
        M, K = supg_reference(Ω.mesh, τ, b)
        @test norm(ops.M - M) <= 1.0e-12 * norm(M)
        @test norm(ops.K - K) <= 1.0e-12 * norm(K)
    end
end

@testset "SUPG τ(hK, b) keeps its cell-size argument when a coordinate is named hK" begin
    # A coordinate declared as `hK` is the symbol the kernels use for the cell size, so rewriting the coordinates of
    # τ's result must not touch the argument τ was called with: renaming the coordinate leaves both operators unchanged.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    function operators_with(r)
        eq = Dt(u(t, r)) ~ EPS * Dx_(r)(Dx_(r)(u(t, r))) - Dx_(r)(u(t, r))
        @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, r) ~ 0], [r ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, r], [u(t, r)], [])
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = SUPG((h, b) -> h / 2)))
    end
    @variables z hK
    renamed, collided = operators_with(z), operators_with(hK)
    @test collided.M ≈ renamed.M atol = 1.0e-14
    @test collided.K ≈ renamed.K atol = 1.0e-14
end

@testset "SUPG τ(hK, b) keeps a symbolic b when a coordinate is named like a coordinate slot" begin
    # b = [y, 0] is mapped onto the second coordinate slot X₂; a first coordinate named X₂ must not capture it again.
    Ω = MeshDomain(rectangle_grid(Quadrilateral, (3, 3)))
    function operators_with(r, s, τ, b)
        U = u(t, r, s)
        eq = Dt(U) ~ EPS * (Differential(r)(Differential(r)(U)) + Differential(s)(Differential(s)(U))) - Differential(r)(U)
        bcs = [[u(t, g) ~ 0 for g in boundarypieces(Ω)]; u(0, r, s) ~ 0]
        @named pdesys = PDESystem([eq], bcs, [(r, s) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, r, s], [U], [])
        space = SUPG(τ; b = b(s))
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = space))
    end
    X₂ = Symbolics.variable(:X, 2)
    # the second τ compares the components of b, which stay equal when both read the same coordinate
    for (τ, b) in (((h, b) -> h * b[1], s -> [s, 0]), ((h, b) -> isequal(b[1], b[2]) ? h : h / 2, s -> [s, s]))
        renamed, collided = operators_with(x, y, τ, b), operators_with(X₂, y, τ, b)
        @test collided.M ≈ renamed.M atol = 1.0e-14
        @test collided.K ≈ renamed.K atol = 1.0e-14
    end
end

@testset "SUPG τ(hK, b) keeps the relations within an inferred b when a coordinate is named like a coordinate slot" begin
    # b = (2y, y) is read from the equation onto the second coordinate slot X₂; with the first coordinate named X₂,
    # τ must still see b[1] equal to 2b[2], so both operators match the hand assembly with τ = 1.
    Ω = MeshDomain(rectangle_grid(Quadrilateral, (3, 3)))
    τ(h, b) = isequal(b[1], 2b[2]) ? 1.0 : 0.5
    function operators_with(r, s)
        U = u(t, r, s)
        Dr, Ds = Differential(r), Differential(s)
        eq = Dt(U) ~ EPS * (Dr(Dr(U)) + Ds(Ds(U))) - 2s * Dr(U) - s * Ds(U)
        bcs = [[u(t, g) ~ 0 for g in boundarypieces(Ω)]; u(0, r, s) ~ 0]
        @named pdesys = PDESystem([eq], bcs, [(r, s) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, r, s], [U], [])
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = SUPG(τ)))
    end
    M, K = supg_reference(Ω.mesh, (h, b) -> 1.0, X -> Vec(2X[2], X[2]))
    for r in (x, Symbolics.variable(:X, 2))
        ops = operators_with(r, y)
        @test norm(ops.M - M) <= 1.0e-12 * norm(M)
        @test norm(ops.K - K) <= 1.0e-12 * norm(K)
    end
end

@testset "SUPG on distorted quadrilaterals against a hand assembly" begin
    # On an axis-aligned grid every Q1 shape function has a zero Laplacian, so only a distorted grid checks the
    # diffusion part −ε Δψ of the SUPG residual.
    grid = rectangle_grid(Quadrilateral, (6, 6))
    for (i, nd) in enumerate(grid.nodes)
        X = nd.x
        interior = all(c -> 1.0e-12 < c < 1 - 1.0e-12, X)
        interior && (grid.nodes[i] = Ferrite.Node(X + 0.04 * Vec(sin(7i), cos(5i))))
    end
    Ω = MeshDomain(grid)
    U = u(t, x, y)
    bcs = [[u(t, g) ~ 0 for g in boundarypieces(Ω)]; u(0, x, y) ~ 0]
    @named pdesys = PDESystem(
        [Dt(U) ~ EPS * (Dx(Dx(U)) + Dy(Dy(U))) - (1 + y) * Dx(U) - x * Dy(U)], bcs,
        [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U], []
    )
    ops = FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = SUPG(0.05)))
    M, K = supg_reference(grid, (hK, b) -> 0.05, X -> Vec(1 + X[2], X[1]))
    @test norm(ops.M - M) <= 1.0e-12 * norm(M)
    @test norm(ops.K - K) <= 1.0e-12 * norm(K)
end

@testset "SUPG τ(hK, b) sees an explicit b in the coordinates of the PDESystem" begin
    # τ = h ∂b₁/∂x with b = [1 + x] is τ = h, which holds only if τ is called on b as written, in x.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    eq = Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - (1 + x) * Dx(u(t, x))
    @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, x) ~ 0], [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)], [])
    ops(τ) = FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = SUPG(τ; b = [1 + x])))
    derived, direct = ops((h, b) -> h * Symbolics.derivative(b[1], x)), ops((h, b) -> h)
    @test derived.M ≈ direct.M atol = 1.0e-14
    @test derived.K ≈ direct.K atol = 1.0e-14
end

@testset "SUPG τ and b may use PDESystem parameters" begin
    # Parameter values are known at discretization, and the kernels receive them, so τ = k, an explicit
    # b = [c] and a velocity c Dx(u) read from the equation match the same SUPG written with the numbers.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    @parameters c k
    function ops(eq, space, ps)
        @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, x) ~ 0], [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)], ps)
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = space))
    end
    advected(β) = Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - β * Dx(u(t, x))
    numbered = ops(advected(1), SUPG(0.05), [])
    @testset "τ = $τ" for τ in (k, (h, b) -> k)
        named = ops(advected(1), SUPG(τ), [k => 0.05])
        @test named.M ≈ numbered.M atol = 1.0e-14
        @test named.K ≈ numbered.K atol = 1.0e-14
    end
    explicit = ops(advected(1), SUPG(0.05; b = [c]), [c => 1.0])
    inferred = ops(advected(c), SUPG((h, b) -> h / (2abs(b[1]))), [c => 1.0])
    literal_b = ops(advected(1), SUPG(0.05; b = [1]), [])
    literal_inferred = ops(advected(1), SUPG((h, b) -> h / (2abs(b[1]))), [])
    @test explicit.M ≈ literal_b.M atol = 1.0e-14
    @test explicit.K ≈ literal_b.K atol = 1.0e-14
    @test inferred.M ≈ literal_inferred.M atol = 1.0e-14
    @test inferred.K ≈ literal_inferred.K atol = 1.0e-14
    # τ sees the parameter in b under the name of the PDESystem, as it sees a coordinate.
    seen = ops(advected(c), SUPG((h, b) -> isequal(b[1], c) ? 0.05 : 0.25), [c => 1.0])
    @test seen.M ≈ numbered.M atol = 1.0e-14
    @test seen.K ≈ numbered.K atol = 1.0e-14
    # A different value of the velocity parameter changes the operators.
    faster = ops(advected(c), SUPG(0.05), [c => 2.0])
    slower = ops(advected(1), SUPG(0.05), [])
    @test !(faster.K ≈ slower.K)
    # A parameter named like a coordinate slot is still the parameter when τ uses it.
    X₁ = Symbolics.variable(:X, 1)
    named_τ = ops(advected(1), SUPG(X₁), [X₁ => 0.05])
    @test named_τ.M ≈ numbered.M atol = 1.0e-14
    @test named_τ.K ≈ numbered.K atol = 1.0e-14
end

@testset "SUPG with zero advection parameters stays Galerkin" begin
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    U = u(t, x)
    @parameters c d
    bcs = [u(t, lo) ~ 0, u(t, hi) ~ 1, u(0, x) ~ x]
    dom = [x ∈ Ω, t ∈ Interval(0.0, 1.0)]
    diffusion = EPS * Dx(Dx(U))
    @named constant = PDESystem([Dt(U) ~ diffusion - c * Dx(U)], bcs, dom, [t, x], [U], [c => 0.0])
    @named varying = PDESystem([Dt(U) ~ diffusion - c * x * Dx(U)], bcs, dom, [t, x], [U], [c => 0.0])
    @named rounded = PDESystem([Dt(U) ~ diffusion - c * Dx(U)], bcs, dom, [t, x], [U], [c => big"1e-400"])
    τ(h, b) = h / (2sqrt(sum(abs2, b)))
    unused_τ(h, b) = error("τ is undefined at zero advection velocity")
    ops(sys, mesh, space) = FiniteElementMethod.operators(sys, FEMDiscretization(mesh, t; test_space = space))
    @testset "$name" for (name, sys, space) in (
            ("inferred", constant, SUPG(τ)), ("explicit", constant, SUPG(τ; b = [c])),
            ("optimal τ", constant, SUPG(optimal_τ)), ("coordinate dependence", varying, SUPG(unused_τ)),
            ("rounds to zero at assembly precision", rounded, SUPG(τ)),
        )
        expected, actual = ops(sys, Ω, Galerkin()), ops(sys, Ω, space)
        @test actual.M == expected.M
        @test actual.K == expected.K
    end
    Ω₂ = MeshDomain(rectangle_grid(Quadrilateral, (3, 3)))
    V = u(t, x, y)
    bcs₂ = [[u(t, g) ~ 0 for g in boundarypieces(Ω₂)]; u(0, x, y) ~ 0]
    @named diffusion₂ = PDESystem(
        [Dt(V) ~ EPS * (Dx(Dx(V)) + Dy(Dy(V))) - c * Dx(V) - d * Dy(V)],
        bcs₂, [(x, y) ∈ Ω₂, t ∈ Interval(0.0, 1.0)], [t, x, y], [V], [c => 0.0, d => 0.0]
    )
    expected, actual = ops(diffusion₂, Ω₂, Galerkin()), ops(diffusion₂, Ω₂, SUPG(τ))
    @test actual.M == expected.M
    @test actual.K == expected.K

    prob = discretize(constant, FEMDiscretization(Ω, t; test_space = SUPG(τ)))
    sol = solve(prob, DFBDF())
    @test SciMLBase.successful_retcode(sol)
end

@testset "SUPG zero proof scans a shared velocity once" begin
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    U = u(t, x)
    @parameters c
    β = c
    for _ in 1:20
        β = Symbolics.term(hypot, β, β)
    end
    children = SymbolicUtils.arguments(Symbolics.unwrap(β))
    @test children[1] === children[2]

    eq = Dt(U) ~ EPS * Dx(Dx(U)) - β * Dx(U)
    bcs = [u(t, lo) ~ 0, u(t, hi) ~ 1, u(0, x) ~ x]
    @named pdesys = PDESystem([eq], bcs, [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [U], [c => 0.0])
    expected = FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = Galerkin()))
    actual = FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = SUPG((h, b) -> h / (2abs(b[1])))))
    @test actual.M == expected.M
    @test actual.K == expected.K

    variable = only(Symbolics.get_variables(Symbolics.unwrap(β)))
    values = Dict{Any, Float64}(variable => 0.0)
    @test FiniteElementMethod._is_zero_supg_velocity(β, values)
    bytes = @allocated FiniteElementMethod._is_zero_supg_velocity(β, values)
    @test bytes < 1_000_000
end

supg_velocity_lookup(z) = sqrt(z)
@register_symbolic supg_velocity_lookup(z)

@testset "SUPG keeps guarded velocity branches lazy" begin
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    U = u(t, x)
    @parameters c k
    function ops(β, space, ps)
        eq = Dt(U) ~ k * Dx(Dx(U)) - β * Dx(U)
        @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, x) ~ 0], [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [U], [k => EPS; ps])
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = space))
    end

    @testset "spatial guard without velocity parameters" begin
        b = ifelse(x >= 0, 0.5, Symbolics.term(supg_velocity_lookup, -1.0))
        expected = ops(1, SUPG(0.05; b = [0.5]), [])
        actual = ops(1, SUPG(0.05; b = [b]), [])
        @test actual.M ≈ expected.M atol = 1.0e-14
        @test actual.K ≈ expected.K atol = 1.0e-14
    end

    @testset "spatial guard with a velocity parameter" begin
        b = ifelse(x >= 0, 0.5, sqrt(c))
        expected = ops(1, SUPG(0.05; b = [0.5]), [])
        actual = ops(1, SUPG(0.05; b = [b]), [c => -1.0])
        @test actual.M ≈ expected.M atol = 1.0e-14
        @test actual.K ≈ expected.K atol = 1.0e-14
    end

    @testset "parameter guard at c = $value" for (value, speed) in ((-1.0, 0.5), (4.0, 2.0))
        b = ifelse(c > 0, sqrt(c), 0.5)
        expected = ops(speed, SUPG(0.05), [])
        for space in (SUPG(0.05; b = [b]), SUPG(0.05))
            actual = ops(b, space, [c => value])
            @test actual.M ≈ expected.M atol = 1.0e-14
            @test actual.K ≈ expected.K atol = 1.0e-14
        end
    end

    @testset "guard selects zero in a spatial velocity" begin
        b = x * ifelse(c > 0, sqrt(c), 0.0)
        expected = ops(0, Galerkin(), [])
        actual = ops(b, SUPG((h, b) -> h / (2abs(b[1]))), [c => -1.0])
        @test actual.M == expected.M
        @test actual.K == expected.K
    end
end

@testset "SUPG accepts a parameter named like a coordinate slot when τ and b do not use it" begin
    # The diffusion parameter X₁ is the name of the first coordinate slot; τ = 0.05(1 + x) does not reference it.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    X₁ = Symbolics.variable(:X, 1)
    function ops(κ, ps)
        eq = Dt(u(t, x)) ~ κ * Dx(Dx(u(t, x))) - Dx(u(t, x))
        @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, x) ~ 0], [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)], ps)
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = SUPG(0.05 * (1 + x))))
    end
    named, literal = ops(X₁, [X₁ => EPS]), ops(EPS, [])
    @test named.M ≈ literal.M atol = 1.0e-14
    @test named.K ≈ literal.K atol = 1.0e-14
end

@testset "SUPG accepts a coordinate named like a parameter slot" begin
    # The coordinate P₁ is the name of the first parameter slot, and τ and b in P₁ depend on position only.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    @parameters κ
    function ops(r, space)
        eq = Dt(u(t, r)) ~ κ * Dx_(r)(Dx_(r)(u(t, r))) - Dx_(r)(u(t, r))
        @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, r) ~ 0], [r ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, r], [u(t, r)], [κ => EPS])
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = space(r)))
    end
    for space in (r -> SUPG(0.05 * (1 + r)), r -> SUPG((h, b) -> 0.05 * b[1]; b = [1 + r]))
        named, plain = ops(Symbolics.variable(:P, 1), space), ops(x, space)
        @test named.M ≈ plain.M atol = 1.0e-14
        @test named.K ≈ plain.K atol = 1.0e-14
    end
end

@testset "SUPG accepts coordinates and parameters named like the state and test slots" begin
    # V, W₁ and U₁ name the test function, its gradient and the state inside the weak form; a PDESystem may use them
    # for a coordinate in τ and b, or for a parameter that τ and b do not use.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    function ops(r, space, κ = 1, ps = [])
        eq = Dt(u(t, r)) ~ κ * Dx_(r)(Dx_(r)(u(t, r))) - r * Dx_(r)(u(t, r))
        @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, r) ~ 0], [r ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, r], [u(t, r)], ps)
        return FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = space))
    end
    names = (Symbolics.variable(:V), Symbolics.variable(:W, 1), Symbolics.variable(:U, 1))
    @testset "coordinate $r" for r in names
        for space in (s -> SUPG((h, b) -> b[1]), s -> SUPG(0.05 * (1 + s); b = [s]))
            renamed, plain = ops(r, space(r)), ops(x, space(x))
            @test renamed.M ≈ plain.M atol = 1.0e-14
            @test renamed.K ≈ plain.K atol = 1.0e-14
        end
    end
    @testset "parameter $κ" for κ in names
        space = SUPG((h, b) -> h / 2; b = [1])
        named, literal = ops(x, space, κ, [κ => EPS]), ops(x, space, EPS)
        @test named.M ≈ literal.M atol = 1.0e-14
        @test named.K ≈ literal.K atol = 1.0e-14
    end
end

@testset "SUPG calls τ(hK, b) on the folded b of the weak form" begin
    # Ordinary numbers in an explicit b reach τ with their types, also when the front end checks τ for parameters.
    Ω = MeshDomain(rectangle_grid(Line, (4,)))
    lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
    eq = Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - Dx(u(t, x))
    @named pdesys = PDESystem([eq], [u(t, lo) ~ 0, u(t, hi) ~ 0, u(0, x) ~ 0], [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)], [])
    ops(space) = FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t; test_space = space))
    speed_τ(h, speed::Float64) = h / (2speed)
    typed, direct = ops(SUPG((h, b) -> speed_τ(h, b[1]); b = [1.0])), ops(SUPG((h, b) -> h / 2; b = [1.0]))
    @test typed.M ≈ direct.M atol = 1.0e-14
    @test typed.K ≈ direct.K atol = 1.0e-14
    # h = 1/4 on this grid, so each τ below is 0.125; a b converted to Float64 misses the method or takes the other branch.
    typed_τs = (
        ([1], (h, b::Vector{Int}) -> h / 2),
        ([1.0f0], (h, b::Vector{Float32}) -> h / 2),
        ([1 // 2], (h, b) -> b[1] isa Rational ? 0.125 : 0.25),
    )
    @testset "explicit b = $b" for (b, τ) in typed_τs
        kept, constant = ops(SUPG(τ; b)), ops(SUPG(0.125; b))
        @test kept.M ≈ constant.M atol = 1.0e-14
        @test kept.K ≈ constant.K atol = 1.0e-14
    end
    # b reaches τ in the container it was given in.
    tupled = ops(SUPG((h, b::Tuple) -> h / (2b[1]); b = (1.0,)))
    @test tupled.M ≈ direct.M atol = 1.0e-14
    @test tupled.K ≈ direct.K atol = 1.0e-14
end

@testset verbose = true "SUPG front end" begin
    @testset "boundary layer: Galerkin oscillates, SUPG is monotone" begin
        steady, err = boundary_layer(Galerkin())
        @test minimum(steady) < -0.4
        @test err > 0.4
        # The optimal τ makes the steady state nodally exact in 1D.
        steady, err = boundary_layer(SUPG(optimal_τ))
        @test minimum(steady) >= -1.0e-10 && maximum(steady) <= 1 + 1.0e-10
        @test err <= 1.0e-9
        # τ = h/(2|b|) is monotone too, with the layer smeared over a cell.
        steady, err = boundary_layer(SUPG((hK, b) -> hK / (2abs(b[1]))))
        @test minimum(steady) >= -1.0e-10 && maximum(steady) <= 1 + 1.0e-10
        @test err < 0.2
        # An explicit b and a constant τ give the same as the inferred b with τ = h/(2|b|) at h = 1/20.
        steady_b, _ = boundary_layer(SUPG(1 / 40; b = [1.0]))
        @test steady_b ≈ steady atol = 1.0e-8
    end

    @testset "smooth manufactured solution, $(ct) P$(order): rate p + 1/2 or better" for (ct, order, rate) in
        ((Quadrilateral, 1, 1.4), (Triangle, 2, 1.9))
        # u* = sin πx sin πy with b = (1, 1/2), ε = 0.01: the cell Péclet number falls from 7 to 1.7 over the
        # refinements. The optimal τ tends to h²/(12ε) once diffusion dominates a cell; τ = h/(2|b|) would not.
        U = u(t, x, y)
        us = sin(pi * x) * sin(pi * y)
        f = expand_derivatives(-EPS * (Dx(Dx(us)) + Dy(Dy(us))) + Dx(us) + 0.5 * Dy(us))
        eq = Dt(U) ~ EPS * (Dx(Dx(U)) + Dy(Dy(U))) - Dx(U) - 0.5 * Dy(U) + f
        nb = sqrt(1.25)
        τ(hK, b) = (Pe = nb * hK / (2EPS); hK / (2nb) * (coth(Pe) - 1 / Pe))
        shape = ct === Triangle ? RefTriangle : RefQuadrilateral
        errs = map((8, 16, 32)) do n
            Ω = MeshDomain(rectangle_grid(ct, (n, n)))
            sol, _ = fem_solve(
                [eq], [[u(t, Γ) ~ 0 for Γ in sides(Ω)]; u(0, x, y) ~ us], Ω, (x, y), t, [U];
                tspan = (0.0, 0.5), test_space = SUPG(τ), spaces = Dict(u => Lagrange{shape, order}())
            )
            @test SciMLBase.successful_retcode(sol)
            pts = [Vec(a, c) for a in range(0.01, 0.99, 40) for c in range(0.01, 0.99, 40)]
            vals = sol(0.5, pts; dv = U)
            sqrt(sum(abs2, vals .- [sin(pi * q[1]) * sin(pi * q[2]) for q in pts]) / length(pts))
        end
        @test all(>(rate), [log2(errs[i] / errs[i + 1]) for i in 1:2])
    end

    @testset "an equation without advection stays Galerkin" begin
        # u is advected, w only diffuses: SUPG(τ(hK, b)) leaves w's equation as Galerkin, even though τ(hK, 0) is
        # not finite, and the two fields are uncoupled, so w matches a Galerkin solve.
        Ω = MeshDomain(rectangle_grid(Line, (20,)))
        lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
        eqs = [Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - Dx(u(t, x)), Dt(w(t, x)) ~ Dx(Dx(w(t, x))) + 1]
        bcs = [u(t, lo) ~ 0.0, u(t, hi) ~ 1.0, w(t, lo) ~ 0.0, w(t, hi) ~ 0.0, u(0, x) ~ x, w(0, x) ~ 0]
        solve_with(ts) = first(fem_solve(eqs, bcs, Ω, (x,), t, [u(t, x), w(t, x)]; tspan = (0.0, 5.0), test_space = ts))
        supg, galerkin = solve_with(SUPG(optimal_τ)), solve_with(Galerkin())
        @test supg[w(t, x)][end, :] ≈ galerkin[w(t, x)][end, :] atol = 1.0e-8
        @test maximum(abs.(supg[u(t, x)][end, :] .- layer.(supg[x]))) <= 1.0e-9
    end

    @testset "error paths" begin
        Ω = MeshDomain(rectangle_grid(Line, (10,)))
        lo, hi = boundarypiece.(Ω, (:x1_lo, :x1_hi))
        @parameters k
        bcs = [u(t, lo) ~ 0.0, u(t, hi) ~ 1.0, u(0, x) ~ x]
        lower(eq, ts; ps = []) = discretize(
            PDESystem([eq], bcs, [x ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)], ps; name = :sys),
            FEMDiscretization(Ω, t; test_space = ts)
        )
        @test_throws ArgumentError("test_space must be Galerkin() or SUPG(τ; b = nothing), got :supg") FEMDiscretization(
            Ω, t; test_space = :supg
        )
        # The kernels bind the parameter slot P₁ to the first parameter, so writing it names that parameter too.
        P1 = Symbolics.variable(:P, 1)
        diffused = Dt(u(t, x)) ~ k * Dx(Dx(u(t, x))) - Dx(u(t, x))
        @testset "parameter slot in $name" for (name, space) in (
                ("a number τ", SUPG(P1; b = [1])), ("τ(hK, b)", SUPG((hK, b) -> P1; b = [1])),
                ("τ(hK, b) with an inferred b", SUPG((hK, b) -> P1)), ("b", SUPG(0.05; b = [P1])),
            )
            msg = errmsg(() -> lower(diffused, space; ps = [k => 0.01]))
            @test startswith(msg, "ArgumentError: SUPG: equation 1 has τ = ")
            @test occursin("which reference parameter slots; write the parameter of the PDESystem", msg)
        end
        # A parameter elsewhere in the equation is fine.
        sol = solve(lower(Dt(u(t, x)) ~ k * Dx(Dx(u(t, x))) - Dx(u(t, x)), SUPG(0.05); ps = [k => 0.01]), EXACT_ROWS)
        @test SciMLBase.successful_retcode(sol)
        # b = [U₁] in the analysis' state slot, printed as the error prints it (module-qualified under Pkg.test).
        b = Num[Symbolics.variable(:U, 1)]
        @test_throws ArgumentError(
            "SUPG: the advection velocity ∂R/∂∇u of equation 1 is $b, which depends on the state; pass SUPG(τ; b = ...)"
        ) lower(Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - u(t, x) * Dx(u(t, x)), SUPG(0.05))
        # Nonlinear terms are allowed with Galerkin, but SUPG stabilises linear terms only.
        @test_throws ArgumentError("SUPG stabilises linear terms only, but the system has a nonlinear term; use test_space = Galerkin()") lower(
            Dt(u(t, x)) ~ EPS * Dx(Dx(u(t, x))) - Dx(u(t, x)) - u(t, x)^2, SUPG(0.05)
        )
    end
end
