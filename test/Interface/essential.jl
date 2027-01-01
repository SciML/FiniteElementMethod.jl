# Essential conditions that couple fields, are nonlinear in the field, or use the facet normal.
# Each case builds a PDESystem, discretizes it and compares the solve with an exact solution that
# satisfies the condition. The facet normal is `PDEBase.normal(Γ)`, which this package does not export.
using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF, Test
using NonlinearSolveFirstOrder: NewtonRaphson
using Ferrite: Ferrite, Grid, Node, QuadraticTriangle, Triangle, Vec, generate_grid
using ModelingToolkit: t_nounits as t
import PDEBase
include(joinpath(@__DIR__, "..", "shared", "interface_helpers.jl"))

@variables x y u(..) v(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
U, V = u(t, x, y), v(t, x, y)
laplacian(f) = Dx(Dx(f)) + Dy(Dy(f))

unit_square(n) = MeshDomain(generate_grid(Triangle, (n, n), Vec(0.0, 0.0), Vec(1.0, 1.0)))
sides(Ω) = boundarypiece.(Ω, (:left, :right, :bottom, :top))

# The quarter annulus 1 <= r <= 2, 0 <= θ <= π/2 of `n` quadratic cells per direction; see curved_geometry.jl.
function quarter_annulus(n)
    m = 2n + 1
    node_index(i, j) = i + 1 + j * m
    position(i, j) = Vec((1 + i / 2n) * cos(pi / 2 * j / 2n), (1 + i / 2n) * sin(pi / 2 * j / 2n))
    nodes = [Node(position(i, j)) for j in 0:(2n) for i in 0:(2n)]
    cells = QuadraticTriangle[]
    for a in 0:(n - 1), b in 0:(n - 1)
        i, j = 2a, 2b
        ids = (di, dj) -> node_index(i + di, j + dj)
        push!(cells, QuadraticTriangle((ids(0, 0), ids(2, 0), ids(2, 2), ids(1, 0), ids(2, 1), ids(1, 1))))
        push!(cells, QuadraticTriangle((ids(0, 0), ids(2, 2), ids(0, 2), ids(1, 1), ids(1, 2), ids(0, 1))))
    end
    grid = Grid(cells, nodes)
    radius(p) = sqrt(p[1]^2 + p[2]^2)
    Ferrite.addfacetset!(grid, "inner", p -> radius(p) ≈ 1)
    Ferrite.addfacetset!(grid, "outer", p -> radius(p) ≈ 2)
    Ferrite.addfacetset!(grid, "bottom", p -> abs(p[2]) < 1.0e-12)
    Ferrite.addfacetset!(grid, "left", p -> abs(p[1]) < 1.0e-12)
    return grid
end

# PDE:    u_t = Δu
# Domain: the unit square, t in (0, 0.1), 4 x 4 triangle pairs, P1
# BCs:    u^2 = 1 on the left; u = 1 on the other sides; IC u = 1
# Exact:  u = 1
# Shows:  a Dirichlet condition nonlinear in the field is imposed at the nodes of the piece.
@testset "a nonlinear Dirichlet condition u^2 = 1 keeps the constant solution" begin
    Ω = unit_square(4)
    left, right, bottom, top = sides(Ω)
    bcs = [u(t, left)^2 ~ 1, u(t, right) ~ 1, u(t, bottom) ~ 1, u(t, top) ~ 1, u(0, x, y) ~ 1]
    @named pdesys = PDESystem([Dt(U) ~ laplacian(U)], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)], [t, x, y], [U], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t)), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test l2_error(sol, U, (x_, y_) -> 1.0, 0.1, sample_points(20), sample_points(20)) < 1.0e-7
end

# PDE:    u_t = Δu, v_t = Δv
# Domain: the unit square, t in (0, 0.1), 4 x 4 triangle pairs, P1 for both fields
# BCs:    u + v = 1 and u = 1 on the left; u = 1 and v = 0 on the other sides; IC u = 1, v = 0
# Exact:  u = 1, v = 0
# Shows:  a Dirichlet condition that couples two fields is imposed, with u prescribed so that v is determined.
@testset "a Dirichlet condition u + v = 1 coupling two fields keeps the constant solution" begin
    Ω = unit_square(4)
    left, right, bottom, top = sides(Ω)
    bcs = [
        u(t, left) + v(t, left) ~ 1, u(t, left) ~ 1,
        [u(t, Γ) ~ 1 for Γ in (right, bottom, top)]..., [v(t, Γ) ~ 0 for Γ in (right, bottom, top)]...,
        u(0, x, y) ~ 1, v(0, x, y) ~ 0,
    ]
    @named pdesys = PDESystem(
        [Dt(U) ~ laplacian(U), Dt(V) ~ laplacian(V)], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)], [t, x, y], [U, V], []
    )
    sol = solve(discretize(pdesys, FEMDiscretization(Ω, t)), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    points = (sample_points(20), sample_points(20))
    @test l2_error(sol, U, (x_, y_) -> 1.0, 0.1, points...) < 1.0e-7
    @test l2_error(sol, V, (x_, y_) -> 0.0, 0.1, points...) < 1.0e-7
end

# PDE:    u_t = Δu, v_t = Δv
# Domain: the quarter annulus 1 <= r <= 2, 0 <= θ <= π/2, t in (0, 0.05), 2 x 2 quadratic triangles, P2
# BCs:    u = -y, v = x on the straight sides; u·n = 0 and u = -y on the arcs; IC from the exact field
# Exact:  u = -y, v = x, a harmonic field whose velocity is tangent to the circles
# Shows:  the impermeability condition u·n = 0 on a curved wall, written with `PDEBase.normal`.
@testset "impermeability u·n = 0 on the arcs of a quarter annulus recovers the rotating harmonic field" begin
    Ω = MeshDomain(quarter_annulus(2))
    inner, outer, bottom, left = boundarypiece.(Ω, (:inner, :outer, :bottom, :left))
    n_inner, n_outer = PDEBase.normal(inner), PDEBase.normal(outer)
    bcs = [
        u(t, bottom) ~ -y, v(t, bottom) ~ x, u(t, left) ~ -y, v(t, left) ~ x,
        n_inner[1] * u(t, inner) + n_inner[2] * v(t, inner) ~ 0, u(t, inner) ~ -y,
        n_outer[1] * u(t, outer) + n_outer[2] * v(t, outer) ~ 0, u(t, outer) ~ -y,
        u(0, x, y) ~ -y, v(0, x, y) ~ x,
    ]
    @named pdesys = PDESystem(
        [Dt(U) ~ laplacian(U), Dt(V) ~ laplacian(V)], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.05)], [t, x, y], [U, V], []
    )
    P2 = Lagrange{RefTriangle, 2}()
    sol = solve(
        discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => P2, v => P2))),
        DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10
    )
    @test maximum(abs, sol[U][end, :] .- (-sol[y])) < 1.0e-7
    @test maximum(abs, sol[V][end, :] .- sol[x]) < 1.0e-7
end

# PDE:    u_t = Δu, v_t = Δv
# Domain: the quarter annulus 1 <= r <= 2, 0 <= θ <= π/2, t in (0, 0.05), 2 x 2 quadratic triangles, P2
# BCs:    u = -y, v = x on the straight sides; u·n = 0 on the arcs; IC from the rotating field
# Exact:  the impermeability residual u·n vanishes on the arcs; the harmonic field itself is not the solution,
#         because the free tangential component takes the natural condition on those arcs
# Shows:  u·n = 0 is imposed on a curved wall without prescribing either velocity component there.
@testset "impermeability u·n = 0 on the arcs of a quarter annulus holds at the arc nodes" begin
    Ω = MeshDomain(quarter_annulus(2))
    inner, outer, bottom, left = boundarypiece.(Ω, (:inner, :outer, :bottom, :left))
    n_inner, n_outer = PDEBase.normal(inner), PDEBase.normal(outer)
    bcs = [
        u(t, bottom) ~ -y, v(t, bottom) ~ x, u(t, left) ~ -y, v(t, left) ~ x,
        n_inner[1] * u(t, inner) + n_inner[2] * v(t, inner) ~ 0,
        n_outer[1] * u(t, outer) + n_outer[2] * v(t, outer) ~ 0,
        u(0, x, y) ~ -y, v(0, x, y) ~ x,
    ]
    @named pdesys = PDESystem(
        [Dt(U) ~ laplacian(U), Dt(V) ~ laplacian(V)], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.05)], [t, x, y], [U, V], []
    )
    P2 = Lagrange{RefTriangle, 2}()
    sol = solve(
        discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => P2, v => P2))),
        DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10
    )
    nodes_in, nodes_out = piece_nodes(sol, inner), piece_nodes(sol, outer)
    un_in = (-sol[x][nodes_in]) .* sol(0.05, inner; dv = U) .+ (-sol[y][nodes_in]) .* sol(0.05, inner; dv = V)
    un_out = (sol[x][nodes_out] ./ 2) .* sol(0.05, outer; dv = U) .+ (sol[y][nodes_out] ./ 2) .* sol(0.05, outer; dv = V)
    @test maximum(abs, un_in) < 1.0e-7
    @test maximum(abs, un_out) < 1.0e-7
end

# PDE:    Δu = 0
# Domain: the unit square, 4 x 4 triangle pairs, P1
# BCs:    u^2 = 1 on every side; the default initial guess is zero
# Exact:  u = 1
# Shows:  a nonlinear Dirichlet condition is imposed on a steady problem whose guess has a vanishing derivative.
@testset "a steady nonlinear Dirichlet condition u^2 = 1 recovers the constant solution from a zero guess" begin
    Ω = unit_square(4)
    left, right, bottom, top = sides(Ω)
    bcs = [u(left)^2 ~ 1, u(right)^2 ~ 1, u(bottom)^2 ~ 1, u(top)^2 ~ 1]
    @named pdesys = PDESystem([laplacian(u(x, y)) ~ 0], bcs, [(x, y) ∈ Ω], [x, y], [u(x, y)], [])
    sol = solve(discretize(pdesys, FEMDiscretization(Ω)), NewtonRaphson(); abstol = 1.0e-10)
    @test l2_error(sol, u(x, y), (x_, y_) -> 1.0, sample_points(20), sample_points(20)) < 1.0e-7
end

@testset "overlapping essential conditions cannot silently lose a residual" begin
    Ω = unit_square(2)
    left, right, bottom, top = sides(Ω)
    other_bcs = [
        [u(t, Γ) ~ 1 for Γ in (right, top)]..., [v(t, Γ) ~ 2 for Γ in (right, bottom, top)]...,
        u(0, x, y) ~ 1, v(0, x, y) ~ 2,
    ]
    eqs = [Dt(U) ~ laplacian(U), Dt(V) ~ laplacian(V)]
    domains = [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)]
    @named same_piece = PDESystem(
        eqs, [u(t, left) + v(t, left) ~ 3; u(t, left)^2 ~ 1; u(t, bottom) ~ 1; other_bcs],
        domains, [t, x, y], [U, V], []
    )
    @test_throws "general essential conditions on the same piece share a field" discretize(same_piece, FEMDiscretization(Ω, t))

    @named prescribed = PDESystem(
        eqs, [u(t, left)^2 ~ 1; u(t, left) ~ 2; u(t, bottom) ~ 1; other_bcs],
        domains, [t, x, y], [U, V], []
    )
    @test_throws "all its fields already have Dirichlet data on the same piece" discretize(prescribed, FEMDiscretization(Ω, t))

    @named corner = PDESystem(
        eqs, [u(t, left)^2 ~ 1; u(t, bottom)^2 ~ 4; other_bcs],
        domains, [t, x, y], [U, V], []
    )
    @test_throws "no free dof at a node shared with another general essential condition" discretize(corner, FEMDiscretization(Ω, t))
end

@testset "splitting an inclined wall preserves its normal-dependent essential rows" begin
    square = generate_grid(Triangle, (4, 3), Vec(0.0, 0.0), Vec(1.0, 1.0))
    nodes = map(Ferrite.getnodes(square)) do node
        a, b = Ferrite.get_node_coordinate(node)
        Node(Vec(a, b + 0.1a))
    end
    grid = Grid(Ferrite.getcells(square), nodes)
    Ferrite.addfacetset!(grid, "left", p -> p[1] == 0)
    Ferrite.addfacetset!(grid, "right", p -> p[1] == 1)
    Ferrite.addfacetset!(grid, "bottom", p -> abs(p[2] - 0.1p[1]) < 1.0e-12)
    is_top(p) = abs(p[2] - 0.1p[1] - 1) < 1.0e-12
    Ferrite.addfacetset!(grid, "top", is_top)
    Ferrite.addfacetset!(grid, "top_left", p -> is_top(p) && p[1] <= 0.5)
    Ferrite.addfacetset!(grid, "top_right", p -> is_top(p) && p[1] >= 0.5)
    Ω = MeshDomain(grid)
    left, right, bottom, top = sides(Ω)
    top_left, top_right = boundarypiece.(Ω, (:top_left, :top_right))
    domains = [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)]
    eqs = [Dt(U) ~ laplacian(U)]
    data = [u(t, Γ) ~ 1 for Γ in (left, right, bottom)]
    push!(data, u(0, x, y) ~ 1)

    @testset "normal component $component" for component in (1, 2)
        condition(Γ) = PDEBase.normal(Γ)[component] * u(t, Γ)^2 ~ PDEBase.normal(Γ)[component]
        @named whole = PDESystem(eqs, [data; condition(top)], domains, [t, x, y], [U], [])
        @named split = PDESystem(eqs, [data; condition(top_left); condition(top_right)], domains, [t, x, y], [U], [])
        disc = FEMDiscretization(Ω, t)
        whole_prob = discretize(whole, disc)
        split_prob = discretize(split, disc)
        @test split_prob.differential_vars == whole_prob.differential_vars
        @test count(split_prob.differential_vars) == 6
        sol = solve(split_prob, DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
        @test maximum(abs, sol[U][end, :] .- 1) < 1.0e-7
    end
end

@testset "time-dependent essential rows require a nonsingular initial root" begin
    Ω = unit_square(2)
    left, right, bottom, top = sides(Ω)
    domains = [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)]
    eqs = [Dt(U) ~ 1]
    disc = FEMDiscretization(Ω, t)

    data = [u(t, Γ) ~ t for Γ in (right, bottom, top)]
    @named singular = PDESystem(
        eqs, [data; u(t, left)^2 ~ t^2; u(0, x, y) ~ 0], domains, [t, x, y], [U], []
    )
    @test_throws "time-dependent essential condition has a singular initial root" discretize(singular, disc)

    data = [u(t, Γ) ~ 1 + t for Γ in (right, bottom, top)]
    @named regular = PDESystem(
        eqs, [data; u(t, left)^2 ~ (1 + t)^2; u(0, x, y) ~ 1], domains, [t, x, y], [U], []
    )
    sol = solve(discretize(regular, disc), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test maximum(abs, sol[U][end, :] .- 1.1) < 1.0e-7
end

@testset "coupled transient essential rows reject a singular initial root" begin
    Ω = unit_square(2)
    left, right, bottom, top = sides(Ω)
    domains = [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)]
    eqs = [Dt(U) ~ 1, Dt(V) ~ 1]
    disc = FEMDiscretization(Ω, t)

    data = [
        [u(t, Γ) ~ t for Γ in (right, bottom, top)]...,
        [v(t, Γ) ~ t for Γ in (left, right, bottom, top)]...,
        u(0, x, y) ~ 0, v(0, x, y) ~ 0,
    ]
    @named singular = PDESystem(
        eqs, [data; u(t, left)^2 ~ v(t, left)^2], domains, [t, x, y], [U, V], []
    )
    @test_throws "time-dependent essential condition has a singular initial root" discretize(singular, disc)

    data = [
        [u(t, Γ) ~ 1 + t for Γ in (right, bottom, top)]...,
        [v(t, Γ) ~ 1 + t for Γ in (left, right, bottom, top)]...,
        u(0, x, y) ~ 1, v(0, x, y) ~ 1,
    ]
    @named regular = PDESystem(
        eqs, [data; u(t, left)^2 ~ v(t, left)^2], domains, [t, x, y], [U, V], []
    )
    sol = solve(discretize(regular, disc), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol)
    @test sol.t[end] == 0.1
    nodes = piece_nodes(sol, left)
    residual = sol[U][end, nodes] .^ 2 .- sol[V][end, nodes] .^ 2
    @test maximum(abs, residual) < 1.0e-7
    @test maximum(abs, sol[U][end, :] .- 1.1) < 1.0e-7
    @test maximum(abs, sol[V][end, :] .- 1.1) < 1.0e-7
end
