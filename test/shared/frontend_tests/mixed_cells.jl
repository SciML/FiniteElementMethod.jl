# End-to-end tests for meshes with mixed cell types (issue #168): triangles + quadrilaterals
# (default P1/Q1 and higher-order P2/Q2 tuples), mixed cell types sharing one reference shape
# (Triangle + QuadraticTriangle), multi-field systems, regions, periodic BCs, nonlinear PDEs,
# steady problems, dirichlet = :eliminate, operators, SUPG, and solution accessors.
using Test
using FiniteElementMethod: FiniteElementMethod, piece_nodes, normal_flux, write_vtk, facet_dofs, dof_coordinates, cell_dofs, operators
using Ferrite: Ferrite, Triangle, QuadraticTriangle, Quadrilateral, Grid, Node, Vec, addfacetset!, addcellset!
using NonlinearSolveFirstOrder: NewtonRaphson

include(joinpath(@__DIR__, "..", "frontend.jl"))

using ModelingToolkit: t_nounits as t

@variables x y u(..) v(..) w(..)
const Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
Δ(f) = Dx(Dx(f)) + Dy(Dy(f))

# Unit square [0, 1]^2 split at x = 0.5: triangles on the left, quadrilaterals on the right.
function mixed_tri_quad_grid(nx = 4, ny = 4)
    iseven(nx) || throw(ArgumentError("nx must be even"))
    nodes = [Node(Vec(i / nx, j / ny)) for j in 0:ny for i in 0:nx]
    vid(i, j) = j * (nx + 1) + i + 1
    cells = Ferrite.AbstractCell[]
    for j in 0:(ny - 1), i in 0:(nx - 1)
        a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
        if i < nx ÷ 2
            push!(cells, Triangle((a, b, c)))
            push!(cells, Triangle((a, c, d)))
        else
            push!(cells, Quadrilateral((a, b, c, d)))
        end
    end
    grid = Grid(cells, nodes)
    addfacetset!(grid, "bottom", p -> p[2] ≈ 0.0)
    addfacetset!(grid, "top", p -> p[2] ≈ 1.0)
    addfacetset!(grid, "left", p -> p[1] ≈ 0.0)
    addfacetset!(grid, "right", p -> p[1] ≈ 1.0)
    addcellset!(grid, "triangles", p -> p[1] <= 0.5 + 1.0e-12)
    return grid
end

# Unit square [0, 1]^2 with Triangle on the left half and QuadraticTriangle on the right half.
function mixed_tri_qtri_grid()
    nodes = [
        Node(Vec(0.0, 0.0)), Node(Vec(0.5, 0.0)), Node(Vec(1.0, 0.0)),
        Node(Vec(0.0, 1.0)), Node(Vec(0.5, 1.0)), Node(Vec(1.0, 1.0)),
        Node(Vec(0.75, 0.0)), Node(Vec(1.0, 0.5)), Node(Vec(0.75, 0.5)),
        Node(Vec(0.75, 1.0)), Node(Vec(0.5, 0.5)),
    ]
    cells = Ferrite.AbstractCell[
        Triangle((1, 2, 5)),
        Triangle((1, 5, 4)),
        QuadraticTriangle((2, 3, 6, 7, 8, 9)),
        QuadraticTriangle((2, 6, 5, 9, 10, 11)),
    ]
    grid = Grid(cells, nodes)
    addfacetset!(grid, "bottom", p -> p[2] ≈ 0.0)
    addfacetset!(grid, "top", p -> p[2] ≈ 1.0)
    addfacetset!(grid, "left", p -> p[1] ≈ 0.0)
    addfacetset!(grid, "right", p -> p[1] ≈ 1.0)
    return grid
end

sides(Ω) = boundarypiece.(Ω, (:left, :right, :bottom, :top))

@testset verbose = true "mixed cell types" begin
    @testset "2D Triangle + Quadrilateral heat equation (default P1/Q1)" begin
        grid = mixed_tri_quad_grid(4, 4)
        Ω = MeshDomain(grid)
        Γl, Γr, Γb, Γt = sides(Ω)
        exact(t_, x_, y_) = 1 + x_ + 2y_ + 3t_
        U = u(t, x, y)
        eq = Dt(U) ~ Δ(U) + 3
        bcs = [
            u(t, Γl) ~ 1 + 2y + 3t,
            u(t, Γb) ~ 1 + x + 3t,
            NormalDerivative(Γr)(u(t, Γr)) ~ 1,
            NormalDerivative(Γt)(u(t, Γt)) + 2 * u(t, Γt) ~ 2 + 2 * (1 + x + 2 + 3t),
            u(0, x, y) ~ 1 + x + 2y,
        ]
        sol, prob = fem_solve([eq], bcs, Ω, (x, y), t, [U])
        @test SciMLBase.successful_retcode(sol)
        @test length(sol.disc_data.space.dh.subdofhandlers) == 2
        @test nodal_error(sol, U, exact) <= 1.0e-8
        @test sol(0.5, 0.25, 0.6; dv = U) ≈ exact(0.5, 0.25, 0.6) atol = 1.0e-8
        @test sol(0.5, 0.75, 0.6; dv = U) ≈ exact(0.5, 0.75, 0.6) atol = 1.0e-8
        @test sol[Dx(U)][end, :] ≈ ones(Ferrite.getnnodes(grid)) atol = 1.0e-8
        @test sol[Dy(U)][end, :] ≈ fill(2.0, Ferrite.getnnodes(grid)) atol = 1.0e-8
        @test sol(0.5, [0.2, 0.8], 0.4; dv = Dx(U)) ≈ [1.0, 1.0] atol = 1.0e-8
        @test sol(0.5, [0.2, 0.8], 0.4; dv = Dy(U)) ≈ [2.0, 2.0] atol = 1.0e-8
        @test all(v -> isapprox(v, 1.0; atol = 1.0e-8), normal_flux(sol, U, Γr)[end, :])
        @test all(v -> isapprox(v, 2.0; atol = 1.0e-8), normal_flux(sol, U, Γt)[end, :])
        @test length(piece_nodes(sol, Γl)) == 5
        @test length(piece_nodes(sol, Γr)) == 5
        @test length(facet_dofs(sol.disc_data, Γb, u)) == 5
        @test size(dof_coordinates(sol.disc_data)) == (2, 25)
        @test_throws ArgumentError("cell_dofs needs a mesh with a single cell type; this mesh has 2 cell types") cell_dofs(sol.disc_data, u)
        mktempdir() do dir
            pvd = write_vtk(sol, joinpath(dir, "mixed"))
            @test isfile(pvd)
            @test count(endswith(".vtu"), readdir(dir)) == length(sol.t)
        end
    end

    @testset "2D Triangle + Quadrilateral P2/Q2 exact quadratic solution" begin
        grid = mixed_tri_quad_grid(4, 4)
        Ω = MeshDomain(grid)
        exact(t_, x_, y_) = x_^2 + y_^2 + 4t_
        U = u(t, x, y)
        eq = Dt(U) ~ Δ(U)
        bcs = [[u(t, Γ) ~ x^2 + y^2 + 4t for Γ in sides(Ω)]; u(0, x, y) ~ x^2 + y^2]
        spaces = Dict(u => (Lagrange{RefTriangle, 2}(), Lagrange{RefQuadrilateral, 2}()))
        sol, _ = fem_solve([eq], bcs, Ω, (x, y), t, [U]; spaces)
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, U, exact) <= 1.0e-7
        @test sol(0.5, 0.23, 0.67; dv = U) ≈ exact(0.5, 0.23, 0.67) atol = 1.0e-7
        @test sol(0.5, 0.77, 0.31; dv = U) ≈ exact(0.5, 0.77, 0.31) atol = 1.0e-7
        @test sol[Dx(U)][end, :] ≈ 2 .* sol[x] atol = 1.0e-7
        @test sol[Dy(U)][end, :] ≈ 2 .* sol[y] atol = 1.0e-7
        @test sol(0.5, [0.23, 0.77], 0.4; dv = Dx(U)) ≈ [0.46, 1.54] atol = 1.0e-7
    end

    @testset "mixed cell types sharing one reference shape (Triangle + QuadraticTriangle)" begin
        grid = mixed_tri_qtri_grid()
        Ω = MeshDomain(grid)
        exact(t_, x_, y_) = x_ + 2y_ + 3t_
        U = u(t, x, y)
        eq = Dt(U) ~ Δ(U) + 3
        bcs = [[u(t, Γ) ~ x + 2y + 3t for Γ in sides(Ω)]; u(0, x, y) ~ x + 2y]
        sol, _ = fem_solve([eq], bcs, Ω, (x, y), t, [U]; spaces = Dict(u => Lagrange{RefTriangle, 1}()))
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, U, exact) <= 1.0e-8
        @test sol(0.5, 0.2, 0.3; dv = U) ≈ exact(0.5, 0.2, 0.3) atol = 1.0e-8
        @test sol(0.5, 0.8, 0.3; dv = U) ≈ exact(0.5, 0.8, 0.3) atol = 1.0e-8
    end

    @testset "multi-field and region on mixed cell types" begin
        grid = mixed_tri_quad_grid(4, 4)
        Ω = MeshDomain(grid)
        Γl, Γr, Γb, Γt = sides(Ω)
        # Split bottom/top so region field w only takes conditions on its triangle cells.
        delete!(grid.facetsets, "bottom")
        delete!(grid.facetsets, "top")
        addfacetset!(grid, "bottom_l", p -> p[2] ≈ 0.0 && p[1] <= 0.5 + 1.0e-12)
        addfacetset!(grid, "bottom_r", p -> p[2] ≈ 0.0 && p[1] >= 0.5 - 1.0e-12)
        addfacetset!(grid, "top_l", p -> p[2] ≈ 1.0 && p[1] <= 0.5 + 1.0e-12)
        addfacetset!(grid, "top_r", p -> p[2] ≈ 1.0 && p[1] >= 0.5 - 1.0e-12)
        all_pieces = boundarypiece.(Ω, (:left, :right, :bottom_l, :bottom_r, :top_l, :top_r))
        tri_pieces = boundarypiece.(Ω, (:left, :bottom_l, :top_l))
        U, W = u(t, x, y), w(t, x, y)
        u_exact(t_, x_, y_) = (1 + x_ + 2y_) * (1 + t_)
        w_exact(t_, x_, y_) = (1 + 2y_) * (1 + t_)
        eqs = [Dt(U) ~ Δ(U) + (1 + x + 2y), Dt(W) ~ Δ(W) + U - (1 + x + 2y) * (1 + t) + (1 + 2y)]
        bcs = [
            [u(t, Γ) ~ (1 + x + 2y) * (1 + t) for Γ in all_pieces];
            [w(t, Γ) ~ (1 + 2y) * (1 + t) for Γ in tri_pieces];
            u(0, x, y) ~ 1 + x + 2y; w(0, x, y) ~ 1 + 2y
        ]
        # w lives only on Triangle cells, so a single RefTriangle interpolation is sufficient for w.
        sol, _ = fem_solve(
            eqs, bcs, Ω, (x, y), t, [U, W];
            spaces = Dict(u => (Lagrange{RefTriangle, 1}(), Lagrange{RefQuadrilateral, 1}()), w => Lagrange{RefTriangle, 2}()),
            regions = Dict(w => Region(Ω, :triangles)),
        )
        @test SciMLBase.successful_retcode(sol)
        @test nodal_error(sol, U, u_exact) <= 1.0e-8
        xs, ys = sol[x], sol[y]
        inside = findall(<=(0.5 + 1.0e-12), xs)
        outside = findall(>(0.5 + 1.0e-12), xs)
        @test all(isnan, sol[W][:, outside])
        @test maximum(abs(sol[W][k, i] - w_exact(sol.t[k], xs[i], ys[i])) for k in eachindex(sol.t), i in inside) <= 1.0e-8
    end

    @testset "steady, nonlinear, eliminate, operators and periodic on mixed cell types" begin
        grid = mixed_tri_quad_grid(4, 4)
        Ω = MeshDomain(grid)
        Γl, Γr, Γb, Γt = sides(Ω)
        # Steady nonlinear problem with exact linear solution u = 1 + x + 2y.
        U0 = u(x, y)
        eq_nl = Δ(U0) - U0^2 ~ -(1 + x + 2y)^2
        bcs_nl = [u(Γ) ~ 1 + x + 2y for Γ in (Γl, Γr, Γb, Γt)]
        @named sys_nl = PDESystem([eq_nl], bcs_nl, [(x, y) ∈ Ω], [x, y], [U0], [])
        sol_nl = solve(discretize(sys_nl, FEMDiscretization(Ω)), NewtonRaphson())
        @test SciMLBase.successful_retcode(sol_nl)
        @test maximum(abs, sol_nl[U0] .- (1 .+ sol_nl[x] .+ 2 .* sol_nl[y])) <= 1.0e-9

        # Steady linear with dirichlet = :eliminate and operators().
        @named sys_lin = PDESystem([Δ(U0) ~ 0], bcs_nl, [(x, y) ∈ Ω], [x, y], [U0], [])
        sol_elim = solve(discretize(sys_lin, FEMDiscretization(Ω; dirichlet = :eliminate)), NewtonRaphson())
        @test SciMLBase.successful_retcode(sol_elim)
        @test maximum(abs, sol_elim[U0] .- (1 .+ sol_elim[x] .+ 2 .* sol_elim[y])) <= 1.0e-9
        ops = operators(sys_lin, FEMDiscretization(Ω))
        @test size(ops.K) == (25, 25)
        @test length(ops.prescribed) == 16

        # Periodic in y (bottom ~ top) with Dirichlet on left and right.
        U = u(t, x, y)
        exact_p(t_, x_, y_) = 1 + 2x_ + 3t_
        @named sys_p = PDESystem(
            [Dt(U) ~ Δ(U) + 3],
            [u(t, Γb) ~ u(t, Γt), u(t, Γl) ~ 1 + 3t, u(t, Γr) ~ 3 + 3t, u(0, x, y) ~ 1 + 2x],
            [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, x, y], [U], [],
        )
        sol_p = solve(discretize(sys_p, FEMDiscretization(Ω, t)), EXACT_ROWS; abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol_p)
        @test nodal_error(sol_p, U, exact_p) <= 1.0e-8

        # SUPG (requires update_hessians = true across all SubDofHandlers).
        eq_supg = Dt(U) ~ 0.1 * Δ(U) - Dx(U)
        @named sys_supg = PDESystem(
            [eq_supg], [[u(t, Γ) ~ 0 for Γ in (Γl, Γr, Γb, Γt)]; u(0, x, y) ~ sin(pi * x) * sin(pi * y)],
            [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.2)], [t, x, y], [U], [],
        )
        sol_supg = solve(discretize(sys_supg, FEMDiscretization(Ω, t; test_space = SUPG(0.05))), EXACT_ROWS)
        @test SciMLBase.successful_retcode(sol_supg)
    end

    @testset "invalid spaces specifications for mixed cell types" begin
        grid = mixed_tri_quad_grid(2, 2)
        Ω = MeshDomain(grid)
        @named pdesys = PDESystem([Dt(u(t, x, y)) ~ Δ(u(t, x, y))], [u(0, x, y) ~ 0], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
        @test_throws ArgumentError("`spaces` gives more than one interpolation on reference shape $(RefTriangle) for field u") discretize(
            pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => (Lagrange{RefTriangle, 1}(), Lagrange{RefTriangle, 2}())))
        )
        @test_throws ArgumentError(
            "field u is missing an interpolation in `spaces` for reference shape $(RefQuadrilateral) " *
                "of the mesh cells (given: $(Lagrange{RefTriangle, 1}()))"
        ) discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => (Lagrange{RefTriangle, 1}(),))))
        @test_throws ArgumentError("`spaces` entry for u must be a Ferrite.Interpolation or a collection of them; got Symbol") FEMDiscretization(
            Ω, t; spaces = Dict(u => :bad)
        )
    end
end
