using FiniteElementMethod, ModelingToolkit, DomainSets, NonlinearSolveFirstOrder, Test
using FiniteElementMethod: FEMSpace, rectangle_grid
using ModelingToolkit: t_nounits as t
using Ferrite: Ferrite, Lagrange, RefQuadrilateral, Grid, Node, Tetrahedron, Hexahedron, Quadrilateral, addfacetset!, Vec
using LinearAlgebra: det

@variables x y z u(..)
Dx, Dy, Dz = Differential(x), Differential(y), Differential(z)

# The unit cube as 5 tetrahedra, whose opposite faces are split along opposite diagonals, with the six facet sets of
# `rectangle_grid`.
function five_tetrahedra_cube()
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    nodes = [Node(Vec(Float64.(c)...)) for c in corners]
    cells = Ferrite.Tetrahedron[]
    for t in ((2, 4, 5, 7), (1, 2, 4, 5), (3, 2, 4, 7), (6, 2, 5, 7), (8, 4, 5, 7))
        p = [collect(Float64, corners[i]) for i in t]
        positive = det(hcat(p[2] - p[1], p[3] - p[1], p[4] - p[1])) > 0
        push!(cells, Ferrite.Tetrahedron(positive ? t : (t[1], t[3], t[2], t[4])))
    end
    grid = Grid(cells, nodes)
    for (name, axis, value) in (("x1_lo", 1, 0.0), ("x1_hi", 1, 1.0), ("x2_lo", 2, 0.0), ("x2_hi", 2, 1.0), ("x3_lo", 3, 0.0), ("x3_hi", 3, 1.0))
        addfacetset!(grid, name, X -> X[axis] == value)
    end
    return grid
end

@testset "periodic faces triangulated along different diagonals are rejected" begin
    function steady(grid)
        Ω = MeshDomain(grid)
        left, right, front, back, bottom, top = boundarypiece.(Ω, (:x1_lo, :x1_hi, :x2_lo, :x2_hi, :x3_lo, :x3_hi))
        bcs = [u(left) ~ u(right), [u(Γ) ~ y * z for Γ in (front, back, bottom, top)]...]
        @named pdesys = PDESystem([Dx(Dx(u(x, y, z))) + Dy(Dy(u(x, y, z))) + Dz(Dz(u(x, y, z))) ~ 0], bcs, [(x, y, z) ∈ Ω], [x, y, z], [u(x, y, z)], [])
        return discretize(pdesys, FEMDiscretization(Ω))
    end
    @test_throws "periodic pieces Γ_x1_lo and Γ_x1_hi of u do not match under a translation: the facet of Γ_x1_lo" steady(five_tetrahedra_cube())
    @test_throws "triangulated differently" steady(five_tetrahedra_cube())
    @test steady(rectangle_grid(Tetrahedron, (2, 2, 2))) isa SciMLBase.NonlinearProblem
    @test steady(rectangle_grid(Hexahedron, (2, 2, 2))) isa SciMLBase.NonlinearProblem
end

periodic_square(corner, size; n = (1, 1)) = rectangle_grid(Quadrilateral, n; lo = corner, hi = corner .+ size)

# Integer keys of absolute coordinates would overflow at x0 = 1e14, so the matching uses coordinates relative to the mesh.
@testset "periodic matching does not depend on the distance of the mesh from the origin" begin
    ties(corner) = FEMSpace(periodic_square(corner, (1.0, 1.0); n = (3, 3)), [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "left", "right")]).ties
    @test !isempty(ties((0.0, 0.0)))
    @test ties((1.0e14, 0.0)) == ties((0.0, 0.0))
    function solution(x0)
        Ω = MeshDomain(periodic_square((x0, 0.0), (1.0, 1.0); n = (2, 2)))
        left, right, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
        @named pdesys = PDESystem([Dy(Dy(u(x, y))) - u(x, y) ~ sin(pi * y) * (-pi^2 - 1)], [u(left) ~ u(right), u(bottom) ~ 0, u(top) ~ 0], [(x, y) ∈ Ω], [x, y], [u(x, y)], [])
        return solve(discretize(pdesys, FEMDiscretization(Ω)), NewtonRaphson(); abstol = 1.0e-12)[u(x, y)]
    end
    @test solution(1.0e14) ≈ solution(0.0) atol = 1.0e-8
end

# The tolerance follows each axis, so an exact translation of 1e-7 along a thin axis is kept.
@testset "periodic matching on a thin domain, and coincident pieces" begin
    grid = periodic_square((0.0, 0.0), (1.0e-7, 1.0); n = (1, 4))
    space = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "left", "right")])
    @test length(space.ties) == 5
    # Two disjoint pieces with the same centroid: the lower left with the upper right, and the upper left with the lower right.
    square = periodic_square((0.0, 0.0), (1.0, 1.0); n = (2, 2))
    addfacetset!(square, "diagonal_a", X -> (X[1] == 0.0 && X[2] <= 0.5) || (X[1] == 1.0 && X[2] >= 0.5))
    addfacetset!(square, "diagonal_b", X -> (X[1] == 0.0 && X[2] >= 0.5) || (X[1] == 1.0 && X[2] <= 0.5))
    @test_throws "periodic pieces Γ_diagonal_a and Γ_diagonal_b of u coincide" FEMSpace(square, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "diagonal_a", "diagonal_b")])
end

function periodic_pair(grid)
    Ω = MeshDomain(grid)
    left, right, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    @named steady = PDESystem([Dx(Dx(u(x, y))) + Dy(Dy(u(x, y))) ~ 0], [u(left) ~ u(right), u(bottom) ~ 0, u(top) ~ 0], [(x, y) ∈ Ω], [x, y], [u(x, y)], [])
    @named heat = PDESystem(
        [Differential(t)(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))],
        [u(t, left) ~ u(t, right), u(t, bottom) ~ 0, u(t, top) ~ 0, u(0, x, y) ~ 0], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], []
    )
    return () -> discretize(steady, FEMDiscretization(Ω)), () -> FiniteElementMethod.operators(heat, FEMDiscretization(Ω, t); periodic_identification = true)
end

const SIDES = Dict("bottom" => [Ferrite.FacetIndex(1, 1)], "right" => [Ferrite.FacetIndex(1, 2)], "top" => [Ferrite.FacetIndex(1, 3)], "left" => [Ferrite.FacetIndex(1, 4)])

# One Q1 cell of height 1 with its left side at x0 and its right vertices at x0 + bottom and x0 + top.
quadrilateral(x0, bottom, top) = Grid([Quadrilateral((1, 2, 3, 4))], Node.([Vec(x0, 0.0), Vec(x0 + bottom, 0.0), Vec(x0 + top, 1.0), Vec(x0, 1.0)]); facetsets = SIDES)

const MISMATCH = "periodic pieces Γ_left and Γ_right of u do not match under a translation"

# The tolerance follows the extent of the mesh, not the size of its coordinates: a cell four ulps wide is matched, a skew of two ulps refused.
@testset "periodic matching of a mesh a few ulps wide far from the origin" begin
    x0 = 1.0e12
    w = 4 * eps(x0)
    ties(grid) = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "left", "right")]).ties
    @test length(ties(quadrilateral(0.0, w, w))) == 2
    @test ties(quadrilateral(x0, w, w)) == ties(quadrilateral(0.0, w, w))
    for corner in (0.0, x0)
        steady, ops = periodic_pair(quadrilateral(corner, w, w))
        @test steady() isa SciMLBase.NonlinearProblem
        @test size(ops().P) == (4, 2)
    end
    steady, ops = periodic_pair(quadrilateral(x0, 2w, 3w))
    @test_throws MISMATCH steady()
    @test_throws MISMATCH ops()
    # A slanted cell with a Q2 field: the midside dofs are interpolated from the vertices, which far from the origin would round
    # them to whole ulps and break the exact translation of 5 ulps.
    e = eps(x0)
    slanted(x) = Grid([Quadrilateral((1, 2, 3, 4))], Node.([Vec(x, 0.0), Vec(x + 5e, 0.0), Vec(x + 6e, 100.0), Vec(x + e, 100.0)]); facetsets = SIDES)
    q2ties(grid) = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 2}()]; periodic = [(:u, "left", "right")]).ties
    @test length(q2ties(slanted(0.0))) == 3
    @test q2ties(slanted(x0)) == q2ties(slanted(0.0))
    # A field restricted to a cell 1e-14 wide at x = 1, in a mesh that reaches x = 0: positions are measured from the corner of
    # the pair's cells, whose extent gives the tolerance, not from the corner of the mesh.
    d = 1.0e-14
    narrow = Grid(
        [Quadrilateral((1, 2, 5, 4)), Quadrilateral((2, 3, 6, 5))], Node.([Vec(0.0, 0.0), Vec(1.0, 0.0), Vec(1.0 + d, 0.0), Vec(0.0, 1.0), Vec(1.0, 1.0), Vec(1.0 + d, 1.0)]);
        cellsets = Dict("narrow" => Set([2])), facetsets = Dict("bottom" => [Ferrite.FacetIndex(2, 1)], "top" => [Ferrite.FacetIndex(2, 3)])
    )
    @test length(FEMSpace(narrow, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "bottom", "top")], regions = Dict(:u => "narrow")).ties) == 2
end

# A cell at -2^54 rounds 0.5 away in any frame that contains it; the pair is matched in the frame of its own cells.
@testset "a distant cell does not erase the separation of a periodic pair's nodes" begin
    @variables v(..)
    function distant(x0)
        nodes = Node.([Vec(0.0, 0.0), Vec(0.5, 0.0), Vec(0.5, 2.0^40), Vec(0.0, 2.0^40), Vec(x0, 0.0), Vec(x0 + 16, 0.0), Vec(x0 + 16, 1.0), Vec(x0, 1.0)])
        return Grid(
            [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))], nodes;
            cellsets = Dict("rectangle" => Set([1]), "far" => Set([2])), facetsets = Dict(k => f for (k, f) in SIDES if k in ("bottom", "top"))
        )
    end
    ip = Lagrange{RefQuadrilateral, 1}()
    layouts = [([:u => ip], Dict()), ([:u => ip, :v => ip], Dict(:u => "rectangle", :v => "far")), ([:u => ip], Dict(:u => "rectangle"))]
    for x0 in (-32.0, -2.0^54), (fields, regions) in layouts
        @test FEMSpace(distant(x0), fields; periodic = [(:u, "bottom", "top")], regions).ties == [3 => 2, 4 => 1]
    end
    for x0 in (-32.0, -2.0^54), shared in (true, false)
        Ω = MeshDomain(distant(x0))
        bottom, top = boundarypiece.(Ω, (:bottom, :top))
        Dt = Differential(t)
        equations = [Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))]
        bcs = [u(t, bottom) ~ u(t, top), u(0, x, y) ~ 0]
        shared || (push!(equations, Dt(v(t, x, y)) ~ Dx(Dx(v(t, x, y)))); push!(bcs, v(0, x, y) ~ 0))
        regions = shared ? Dict() : Dict(u => Region(Ω, :rectangle), v => Region(Ω, :far))
        @named heat = PDESystem(equations, bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], shared ? [u(t, x, y)] : [u(t, x, y), v(t, x, y)], [])
        disc = FEMDiscretization(Ω, t; regions, boundary_check = :off)
        @test discretize(heat, disc) isa SciMLBase.DAEProblem
        ops = FiniteElementMethod.operators(heat, disc; periodic_identification = true)
        coords = FiniteElementMethod._dof_coordinates(ops.metadata.space)
        @test all((ops.P[d, :] == ops.P[e, :]) == (coords[d][1] == coords[e][1]) for d in 1:4, e in 1:4)
    end
end

# A slanted cell has a wide bounding box, but moving it to the corner of the pair's cells still rounds its short edges away.
@testset "a distant cell does not erase the nodes of a sheared periodic pair" begin
    height = 2.0^40
    function sheared(x0, s)
        nodes = Node.([Vec(0.0, 0.0), Vec(0.5, 0.0), Vec(0.5 + s, height), Vec(s, height), Vec(x0, 0.0), Vec(x0 + 16, 0.0), Vec(x0 + 16 + s, height), Vec(x0 + s, height)])
        return Grid(
            [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))], nodes;
            facetsets = Dict("bottom" => [Ferrite.FacetIndex(1, 1), Ferrite.FacetIndex(2, 1)], "top" => [Ferrite.FacetIndex(1, 3), Ferrite.FacetIndex(2, 3)])
        )
    end
    for x0 in (-32.0, -2.0^54), s in (0.0, 2.0^21, 2.0^22, 2.0^30, -2.0^30)
        Ω = MeshDomain(sheared(x0, s))
        bottom, top = boundarypiece.(Ω, (:bottom, :top))
        Dt = Differential(t)
        @named heat = PDESystem(
            [Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))], [u(t, bottom) ~ u(t, top), u(0, x, y) ~ 0],
            [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], []
        )
        disc = FEMDiscretization(Ω, t; boundary_check = :off)
        @test discretize(heat, disc) isa SciMLBase.DAEProblem
        ops = FiniteElementMethod.operators(heat, disc; periodic_identification = true)
        @test ops.metadata.space.ties == [3 => 2, 4 => 1, 7 => 6, 8 => 5]
        @test size(ops.P) == (8, 4)
        @test all(ops.P[a, :] == ops.P[b, :] for (a, b) in ops.metadata.space.ties)
    end
end

# One cell spans from the near nodes to 2^54, so no origin keeps both of them apart from its far vertex in Float64.
@testset "a periodic cell that itself reaches far keeps its near nodes apart" begin
    height = 2.0^40
    function triangles(far, order)
        near = [Vec(0.0, 0.0), Vec(0.5, 0.0), Vec(far, 2.0^38), Vec(0.5, height), Vec(0.0, height), Vec(far, 3 * 2.0^38)]
        # The same two triangles for every choice of the vertex listed first.
        cells = [Ferrite.Triangle(Tuple(circshift([1, 2, 3], order))), Ferrite.Triangle(Tuple(circshift([4, 5, 6], order)))]
        grid = Grid(cells, Node.(near))
        for (name, y) in (("bottom", 0.0), ("top", height))
            addfacetset!(grid, name, X -> X[2] == y)
        end
        return grid
    end
    for far in (-2.0^54, 2.0^54), order in 0:2, degree in 1:3
        ties(grid) = FEMSpace(grid, [:u => Lagrange{Ferrite.RefTriangle, degree}()]; periodic = [(:u, "bottom", "top")]).ties
        @test length(ties(triangles(far, order))) == degree + 1
    end
    @test FEMSpace(triangles(-2.0^54, 0), [:u => Lagrange{Ferrite.RefTriangle, 1}()]; periodic = [(:u, "bottom", "top")]).ties == [4 => 2, 5 => 1]
end

# On faces narrower than the tolerance every sample point is near every other, so the diagonals are told apart by their nodes.
@testset "periodic facets must join corresponding nodes, however narrow they are" begin
    # The cube twice, 1e-7 thin in y and one above the other, pairing the face at x = 0 of the lower one with `set` of the upper one.
    function cubes(set)
        cube = five_tetrahedra_cube()
        nodes = [Node(Vec(n.x[1], offset + 1.0e-7 * n.x[2], n.x[3])) for offset in (0.0, 1.0) for n in cube.nodes]
        cells = [cube.cells; [Ferrite.Tetrahedron(c.nodes .+ 8) for c in cube.cells]]
        upper = [Ferrite.FacetIndex(c + 5, f) for (c, f) in Ferrite.getfacetset(cube, set)]
        return Grid(cells, nodes; facetsets = Dict("lo" => Set(Ferrite.getfacetset(cube, "x1_lo")), "hi" => Set(upper)))
    end
    space(grid) = FEMSpace(grid, [:u => Lagrange{Ferrite.RefTetrahedron, 1}()]; periodic = [(:u, "lo", "hi")])
    @test length(space(cubes("x1_lo")).ties) == 4
    @test_throws "joins nodes that no facet of Γ_hi joins" space(cubes("x1_hi"))
end

@testset "Float32 periodic pieces preserve small coordinate differences" begin
    function float32_pair(left_top, right_bottom, right_top; right_span = (31.0f0, 32.0f0))
        xlo, xhi = right_span
        nodes = Node.(
            [
                Vec(0.0f0, 0.0f0), Vec(1.0f0, 0.0f0), Vec(1.0f0, 1.0f0), Vec(0.0f0, left_top),
                Vec(xlo, 1.0f0), Vec(xlo, 0.0f0), Vec(xhi, right_bottom), Vec(xhi, right_top),
            ]
        )
        return Grid(
            [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))], nodes;
            facetsets = Dict("left" => [Ferrite.FacetIndex(1, 4)], "right" => [Ferrite.FacetIndex(2, 3)])
        )
    end
    ip = Lagrange{RefQuadrilateral, 1}()
    grid = float32_pair(1.0f0, 1.998f-6, 1.0f0)
    for (a, b) in (("left", "right"), ("right", "left"))
        @test FEMSpace(grid, [:u => ip]; periodic = [(:u, a, b)]).ties == [7 => 1, 8 => 4]
    end

    far = 2.0f0^54
    short_grid = float32_pair(2.0f0^-26, 0.0f0, 2.0f0^-26; right_span = (far, nextfloat(far)))
    dh = Ferrite.DofHandler(short_grid)
    Ferrite.add!(dh, :u, ip)
    Ferrite.close!(dh)
    _, _, scaled, _ = FiniteElementMethod._pair_frame(short_grid, dh, :u, ip, [1, 2])
    @test scaled[7][2] < scaled[8][2]
end

@testset "Float16 periodic pieces distinguish exact and skewed translations" begin
    δ = Float16(2.0^-13)
    right = [(31, 1), (31, 0), (32, δ), (32, 1)]
    function float16_pair(left, facet)
        return Grid(
            [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))],
            [Node(Vec(Float16.(p)...)) for p in [left; right]];
            facetsets = Dict("left" => [Ferrite.FacetIndex(1, facet)], "right" => [Ferrite.FacetIndex(2, 3)])
        )
    end
    exact = float16_pair([(1, 0), (1, 1), (0, 1), (0, δ)], 3)
    skewed = float16_pair([(0, 0), (1, 0), (1, 1), (0, 1)], 4)
    ip = Lagrange{RefQuadrilateral, 1}()
    for (a, b) in (("left", "right"), ("right", "left"))
        periodic = [(:u, a, b)]
        @test FEMSpace(exact, [:u => ip]; periodic).ties == [7 => 4, 8 => 3]
        @test_throws ArgumentError FEMSpace(skewed, [:u => ip]; periodic)
        @test_throws "periodic pieces Γ_$a and Γ_$b of u do not match under a translation" FEMSpace(skewed, [:u => ip]; periodic)
    end
end

@testset "disconnected periodic pieces preserve the node bijection" begin
    function disconnected(x0; far_height = 1.0)
        return Grid(
            [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))],
            Node.([Vec(0.0, 0.0), Vec(0.5, 0.0), Vec(0.5, 1.0), Vec(0.0, 1.0), Vec(x0, 0.0), Vec(x0 + 16, 0.0), Vec(x0 + 16, far_height), Vec(x0, far_height)]);
            facetsets = Dict("bottom" => [Ferrite.FacetIndex(1, 1), Ferrite.FacetIndex(2, 1)], "top" => [Ferrite.FacetIndex(1, 3), Ferrite.FacetIndex(2, 3)])
        )
    end
    ties(grid, order) = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, order}()]; periodic = [(:u, "bottom", "top")]).ties
    control = ties(disconnected(32.0), 2)
    @test control == [3 => 2, 4 => 1, 7 => 5, 12 => 11, 13 => 10, 16 => 14]
    for x0 in (-2.0^54, 2.0^54)
        @test ties(disconnected(x0), 1) == [3 => 2, 4 => 1, 7 => 6, 8 => 5]
        @test ties(disconnected(x0; far_height = 1 + 2.0^-24), 1) == [3 => 2, 4 => 1, 7 => 6, 8 => 5]
        @test ties(disconnected(x0), 2) == control
        @test_throws "periodic pieces Γ_bottom and Γ_top of u do not match under a translation" ties(disconnected(x0; far_height = 1.25), 1)
    end
end

@testset "periodic hash keys leave room for neighbouring cells" begin
    @test FiniteElementMethod._cell_key([-0.25, 1.25]) == (-1, 1)
    lower, upper = FiniteElementMethod._cell_key([-Inf, Inf])
    @test typemin(Int) < lower < -1
    @test 1 < upper < typemax(Int)
end

@testset "periodic matching accepts integer mesh coordinates" begin
    # `Float64` rounds `a + 9` to `a + 8`: only the original coordinates tell these two quadrilaterals apart.
    a = Int64(2)^54
    far_quad(width) = Grid([Quadrilateral((1, 2, 3, 4))], Node.([Vec(a, 0), Vec(a + width, 0), Vec(a + 9, 1), Vec(a, 1)]); facetsets = SIDES)
    far_space(width) = FEMSpace(far_quad(width), [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "left", "right")])
    @test far_space(9).ties == [2 => 1, 4 => 3]
    @test_throws ArgumentError far_space(8)

    grid = Grid([Quadrilateral((1, 2, 3, 4))], Node.([Vec(0, 0), Vec(1, 0), Vec(1, 1), Vec(0, 1)]); facetsets = SIDES)
    space = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "left", "right")])
    @test space.ties == [2 => 1, 4 => 3]

    wide_int16 = Grid(
        [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))],
        Node.(
            [
                Vec(Int16(-20000), Int16(0)), Vec(Int16(-19999), Int16(0)), Vec(Int16(-19999), Int16(1)), Vec(Int16(-20000), Int16(1)),
                Vec(Int16(19999), Int16(0)), Vec(Int16(20000), Int16(0)), Vec(Int16(20000), Int16(1)), Vec(Int16(19999), Int16(1)),
            ]
        );
        facetsets = Dict("left" => [Ferrite.FacetIndex(1, 4)], "right" => [Ferrite.FacetIndex(2, 2)])
    )
    @test FEMSpace(wide_int16, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "left", "right")]).ties == [6 => 1, 7 => 4]

    x0 = UInt64(2)^54
    unsigned_far = Grid(
        [Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))],
        Node.(
            [
                Vec(UInt64(1), UInt64(1)), Vec(UInt64(0), UInt64(1)), Vec(UInt64(0), UInt64(0)), Vec(UInt64(1), UInt64(0)),
                Vec(x0, UInt64(0)), Vec(x0 + UInt64(16), UInt64(0)), Vec(x0 + UInt64(16), UInt64(1)), Vec(x0, UInt64(1)),
            ]
        );
        facetsets = Dict("bottom" => [Ferrite.FacetIndex(1, 3), Ferrite.FacetIndex(2, 1)], "top" => [Ferrite.FacetIndex(1, 1), Ferrite.FacetIndex(2, 3)])
    )
    @test FEMSpace(unsigned_far, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "bottom", "top")]).ties == [3 => 2, 4 => 1, 7 => 6, 8 => 5]
end

@testset "rational periodic tolerance checks avoid Float64 boundary rounding" begin
    eps_q = Rational{BigInt}(1, BigInt(10)^20)
    @test FiniteElementMethod._within_unit(Rational{BigInt}[1 // 1, 0 // 1])
    @test !FiniteElementMethod._within_unit(Rational{BigInt}[1 // 1 + eps_q, 0 // 1])
    ends(h) = [Rational{BigInt}[-h, 0], Rational{BigInt}[h, 0]]
    pa = [ends(1 // 1)]
    pb = [ends(2 // 1 + eps_q)]
    problem = FiniteElementMethod._facet_problem(pa, pb, [1], Rational{BigInt}[0 // 1, 0 // 1], [0.0, 0.0], [1.0, 1.0], "a", "b")
    @test problem !== nothing && occursin("differ in shape", problem)
end

# Facets of a piece outside the field's region carry none of its dofs, so their geometry is not compared.
@testset "periodic facets are compared only inside the field's region" begin
    grid = Grid(
        [Quadrilateral((1, 2, 5, 4)), Quadrilateral((2, 3, 6, 5))], Node.([Vec(0.0, 0.0), Vec(1.0, 0.0), Vec(2.0, 0.0), Vec(0.0, 1.0), Vec(1.0, 1.0), Vec(2.3, 1.0)]);
        cellsets = Dict("left" => Set([1])), facetsets = Dict("bottom" => [Ferrite.FacetIndex(1, 1), Ferrite.FacetIndex(2, 1)], "top" => [Ferrite.FacetIndex(1, 3), Ferrite.FacetIndex(2, 3)])
    )
    space(regions) = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "bottom", "top")], regions)
    @test space(Dict(:u => "left")).ties == [3 => 2, 4 => 1]
    @test_throws "periodic pieces Γ_bottom and Γ_top of u do not match under a translation" space(Dict())
end

@testset "periodic pieces must be translates in the mesh geometry, not only at the field's dofs" begin
    straight = rectangle_grid(Ferrite.QuadraticQuadrilateral, (1, 1))
    nodes = map(n -> n.x == Vec(0.0, 0.5) ? Node(Vec(0.15, 0.5)) : n, straight.nodes)
    steady, ops = periodic_pair(straight)
    @test steady() isa SciMLBase.NonlinearProblem
    @test size(ops().P) == (4, 2)
    steady, ops = periodic_pair(Grid(straight.cells, nodes; facetsets = straight.facetsets))
    @test_throws "$MISMATCH: the facet of Γ_left" steady()
    @test_throws "$MISMATCH: the facet of Γ_left" ops()

    # The midside node lies between the quadrature points of its facet.
    bowed(x) = Grid(straight.cells, map(n -> n.x == Vec(0.0, 0.5) ? Node(Vec(x, 0.5)) : n, straight.nodes); facetsets = straight.facetsets)
    @test first(periodic_pair(bowed(9.0e-7)))() isa SciMLBase.NonlinearProblem
    @test_throws "$MISMATCH: the facet of Γ_left" first(periodic_pair(bowed(1.1e-6)))()

    # On a facet shorter than the tolerance, a midside node moved past it is near no node of the other piece, although
    # every point of the other piece is near one of its nodes: the answer must not depend on which piece is first.
    function stacked(x)
        heights = (0.0, 1.0e-7, 1.0)
        points = [Vec(a, b) for b in (0.0, 5.0e-8, 1.0e-7, 0.50000005, 1.0) for a in (0.0, 0.5, 1.0)]
        points[6] = Vec(x, 5.0e-8)
        cell(o) = Ferrite.QuadraticQuadrilateral((o + 1, o + 3, o + 9, o + 7, o + 2, o + 6, o + 8, o + 4, o + 5))
        return Grid([cell(0), cell(6)], Node.(points); facetsets = Dict("left" => [Ferrite.FacetIndex(c, 4) for c in 1:2], "right" => [Ferrite.FacetIndex(c, 2) for c in 1:2]))
    end
    space(grid, a, b) = FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, a, b)])
    for (a, b) in (("left", "right"), ("right", "left"))
        @test length(space(stacked(1.0), a, b).ties) == 3
        @test length(space(stacked(1.0 + 9.0e-7), a, b).ties) == 3
        @test_throws "differ in shape" space(stacked(1.0 + 1.1e-6), a, b)
    end
end

@testset "periodic field nodes that rounding would merge are kept apart" begin
    # The midpoint (0, 0) of one edge and the vertex (0, 1e-17) of another are the same point once measured from the box corner.
    points = [Vec(1.0, 0.0), Vec(-1.0, 0.0), Vec(0.0, -1.0), Vec(0.0, 1.0e-17), Vec(0.5, 0.5), Vec(-0.5, 0.5)]
    cells = [Ferrite.Triangle((3k + 1, 3k + 2, 3k + 3)) for k in 0:3]
    grid = Grid(cells, Node.([points; [p + Vec(10.0, 0.0) for p in points]]); facetsets = Dict("a" => [Ferrite.FacetIndex(c, 1) for c in 1:2], "b" => [Ferrite.FacetIndex(c, 1) for c in 3:4]))
    @test length(FEMSpace(grid, [:u => Lagrange{Ferrite.RefTriangle, 2}()]; periodic = [(:u, "a", "b")]).ties) == 6
end

@testset "periodic facets are chosen by the nodes they join" begin
    # Two edges closer than the tolerance, a long and a short one, whose translates swap levels: nearest centres pair a
    # long edge with a short one.
    rectangle(x0, x1, y0, y1) = [Vec(x0, y0), Vec(x1, y0), Vec(x1, y1), Vec(x0, y1)]
    points = [
        rectangle(-1.0, 1.0, -1.0, 0.0); rectangle(-0.5, 0.5, 1.0e-7, 1.0 + 1.0e-7)
        rectangle(9.0, 11.0, 1.0e-7, 1.0 + 1.0e-7); rectangle(9.5, 10.5, -1.0, 0.0)
    ]
    grid = Grid(
        [Quadrilateral(Tuple(4k .+ (1, 2, 3, 4))) for k in 0:3], Node.(points);
        facetsets = Dict("a" => [Ferrite.FacetIndex(1, 3), Ferrite.FacetIndex(2, 1)], "b" => [Ferrite.FacetIndex(3, 1), Ferrite.FacetIndex(4, 3)])
    )
    @test length(FEMSpace(grid, [:u => Lagrange{RefQuadrilateral, 1}()]; periodic = [(:u, "a", "b")]).ties) == 4
end

@testset "the periodic Jacobian scatter is type-stable and allocation-free" begin
    out, vals = zeros(6), collect(1.0:6.0)
    from, to = [1, 3, 5], [2, 4, 6]
    @inferred FiniteElementMethod.scatter_ties!(out, vals, from, to)
    @test out == [0.0, 1.0, 0.0, 3.0, 0.0, 5.0]
    FiniteElementMethod.scatter_ties!(out, vals, from, to)
    @test (@allocated FiniteElementMethod.scatter_ties!(out, vals, from, to)) == 0
    # A Jacobian with another value type (here Float32) is accepted too: inferred, allocation-free, the same scatter.
    out32, vals32 = zeros(Float32, 6), Float32.(vals)
    @inferred FiniteElementMethod.scatter_ties!(out32, vals32, from, to)
    @test out32 == Float32[0, 1, 0, 3, 0, 5]
    FiniteElementMethod.scatter_ties!(out32, vals32, from, to)
    @test (@allocated FiniteElementMethod.scatter_ties!(out32, vals32, from, to)) == 0
    # Mixed value types: the sum is formed in the wider type and converted on assignment, so a small difference survives.
    mixed = Float32[1.0, 0.0]
    FiniteElementMethod.scatter_ties!(mixed, [-1.0 + 2.0^-25], [1], [1])
    @test mixed[1] == Float32(2.0^-25)
    @inferred FiniteElementMethod.scatter_ties!(zeros(Float32, 6), vals, from, to)
    @test (@allocated FiniteElementMethod.scatter_ties!(out32, vals, from, to)) == 0
    # A complex destination (a complex Jacobian with real state values).
    outc = zeros(ComplexF64, 6)
    @inferred FiniteElementMethod.scatter_ties!(outc, vals, from, to)
    @test outc == ComplexF64[0, 1, 0, 3, 0, 5]
    @test (@allocated FiniteElementMethod.scatter_ties!(outc, vals, from, to)) == 0
end

@testset "operators with every periodic node prescribed" begin
    Ω = MeshDomain(periodic_square((0.0, 0.0), (1.0, 1.0)))
    left, right, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    Dt = Differential(t)
    @named pdesys = PDESystem(
        [Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))],
        [u(t, left) ~ u(t, right), u(t, bottom) ~ 0, u(t, top) ~ 0, u(0, x, y) ~ 0], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], []
    )
    ops = FiniteElementMethod.operators(pdesys, FEMDiscretization(Ω, t); periodic_identification = true)
    @test sort(ops.prescribed) == 1:4
    @test size(ops.P) == (4, 2)
    @test length(ops.tied) == 2 && issorted(ops.tied)
    @test all(sum(ops.P; dims = 2) .== 1)
    @test !any(d -> d in ops.tied, [argmax(Vector(ops.P[:, c])) for c in 1:2])
end
