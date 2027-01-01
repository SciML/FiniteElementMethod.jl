# Reading a Gmsh mesh file straight into a MeshDomain with `gmsh_domain`, as the one-liner for
# `MeshDomain(FerriteGmsh.togrid(path))`.
using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF, Test
using FerriteGmsh: FerriteGmsh
using Gmsh: Gmsh, gmsh
using ModelingToolkit: t_nounits as t

@parameters k α
@variables x y u(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)

function write_lshape(path; h = 0.5, groups = true, unnamed = false, order = 1, names = ("inlet", "outlet", "wall"))
    Gmsh.initialize()
    try
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("lshape")
        corners = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
        points = [gmsh.model.geo.addPoint(px, py, 0, h) for (px, py) in corners]
        lines = [gmsh.model.geo.addLine(points[i], points[mod1(i + 1, 6)]) for i in 1:6]
        surface = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(lines)])
        gmsh.model.geo.synchronize()
        if groups
            gmsh.model.addPhysicalGroup(1, [lines[6]], -1, unnamed ? "" : names[1])
            gmsh.model.addPhysicalGroup(1, [lines[2]], -1, unnamed ? "" : names[2])
            gmsh.model.addPhysicalGroup(1, lines[[1, 3, 4, 5]], -1, unnamed ? "" : names[3])
            gmsh.model.addPhysicalGroup(2, [surface], -1, "domain")
        end
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.model.mesh.generate(2)
        gmsh.write(path)
    finally
        Gmsh.finalize()
    end
    return path
end

const POINT, LINE, TRIANGLE, LINE3, TRIANGLE6 = 15, 1, 2, 8, 9 # Gmsh element types
const QUAD, TET, HEX, QUAD9, TET10, HEX27 = 3, 4, 5, 10, 11, 12

# An MSH 2.2 file: `elements` are (Gmsh element type, physical tag, node ids), each in the elementary entity of its
# physical tag; `names` are (dimension, physical tag, name), and a physical tag without one is unnamed.
function write_msh(path, nodes, elements, names = ())
    open(path, "w") do io
        println(io, "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$PhysicalNames\n", length(names))
        foreach(((d, tag, name),) -> println(io, d, " ", tag, " \"", name, "\""), names)
        println(io, "\$EndPhysicalNames\n\$Nodes\n", length(nodes))
        foreach(((i, x),) -> println(io, i, " ", join(x, " ")), enumerate(nodes))
        println(io, "\$EndNodes\n\$Elements\n", length(elements))
        foreach(((i, (type, tag, ns)),) -> println(io, i, " ", type, " 2 ", tag, " ", tag, " ", join(ns, " ")), enumerate(elements))
        println(io, "\$EndElements")
    end
    return path
end

const SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]

function lshape_solution(Ω)
    inlet, wall, outlet = boundarypiece.(Ω, (:inlet, :wall, :outlet))
    exact = x^2 + y^2 + 4k * t
    bcs = [
        u(t, inlet) ~ exact, u(t, wall) ~ exact,
        k * NormalDerivative(outlet)(u(t, outlet)) + α * u(t, outlet) ~ 4k + α * (4 + y^2 + 4k * t),
        u(0, x, y) ~ x^2 + y^2,
    ]
    @named pdesys = PDESystem(
        [Dt(u(t, x, y)) ~ k * (Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y))))], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [k => 2.0, α => 5.0]
    )
    return solve(discretize(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 2}()))), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)
end

# Shows: `gmsh_domain(path)` gives the domain of the manual route, with the physical groups as named pieces,
#        and the same solution through `discretize`; a missing file or a file without physical groups is an error.
@testset "gmsh_domain reads a Gmsh file as the manual route does" begin
    mktempdir() do dir
        path = write_lshape(joinpath(dir, "lshape.msh"))
        manual = MeshDomain(FerriteGmsh.togrid(path))
        Ω = gmsh_domain(path)
        @test Ω isa MeshDomain
        @test Ω.mesh.cells == manual.mesh.cells
        @test [n.x for n in Ω.mesh.nodes] == [n.x for n in manual.mesh.nodes]
        @test Ω.mesh.facetsets == manual.mesh.facetsets
        @test sort(string.(boundarypieces(Ω))) == sort(string.(boundarypieces(manual)))
        @test string(boundarypiece(Ω, :inlet)) == "Γ_inlet"
        @test_throws "has no facet set :outflow; valid names are :inlet, :outlet, :wall" boundarypiece(Ω, :outflow)
        sol, sol_manual = lshape_solution(Ω), lshape_solution(manual)
        @test maximum(abs, sol[u(t, x, y)][end, :] .- sol_manual[u(t, x, y)][end, :]) < 1.0e-12
        @test sol.t[end] == 1
        @test sol[u(t, x, y)][end, :] ≈ sol[x] .^ 2 .+ sol[y] .^ 2 .+ 8 atol = 1.0e-8

        @test_throws "no such file" gmsh_domain(joinpath(dir, "missing.msh"))
        bare = write_lshape(joinpath(dir, "bare.msh"); groups = false)
        @test_throws "no physical groups" gmsh_domain(bare)
        unnamed = write_lshape(joinpath(dir, "unnamed.msh"); unnamed = true)
        @test_throws "every physical group must be named" gmsh_domain(unnamed)

        padded = " " * path * " "
        @test boundarypieces(gmsh_domain(strip(padded))) |> length == 3
    end
end

# Shows: each element of a boundary physical group must have exactly the nodes of a cell facet, so that a group is
#        never imported as a part or another shape of what it marks: a detached line, a line on duplicates of the
#        nodes of a cell edge, or one with its own midside node is an error naming the group.
@testset "gmsh_domain rejects boundary elements that are not cell facets" begin
    mktempdir() do dir
        names = ((1, 1, "inlet"), (2, 10, "domain"))
        cell = (TRIANGLE, 10, (1, 2, 3))
        detached = write_msh(joinpath(dir, "detached.msh"), [SQUARE[[1, 2, 4]]; [(2, 0, 0), (3, 0, 0)]], [cell, (LINE, 1, (4, 5))], names)
        @test_throws "1 of the 1 elements of the physical group \"inlet\"" gmsh_domain(detached)
        duplicate = write_msh(joinpath(dir, "duplicate.msh"), SQUARE[[1, 2, 4, 1, 2]], [cell, (LINE, 1, (1, 3)), (LINE, 1, (4, 5))], names)
        @test_throws "1 of the 2 elements of the physical group \"inlet\"" gmsh_domain(duplicate)
        whole = write_msh(joinpath(dir, "whole.msh"), SQUARE[[1, 2, 4]], [cell, (LINE, 1, (1, 3)), (LINE, 1, (1, 2))], names)
        @test length(gmsh_domain(whole).mesh.facetsets["inlet"]) == 2
        # a quadratic line on the edge 2-3 with node 1 as its midside node: FerriteGmsh would select the edge 1-2
        misread = write_msh(joinpath(dir, "misread.msh"), SQUARE[[1, 2, 4]], [cell, (LINE3, 1, (2, 3, 1))], names)
        @test_throws "1 of the 1 elements of the physical group \"inlet\"" gmsh_domain(misread)
        # a curved line with the end nodes of the straight edge of a quadratic cell, but its own midside node
        six = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0)]
        quadratic = (TRIANGLE6, 10, (1, 2, 3, 4, 5, 6))
        curved = write_msh(joinpath(dir, "curved.msh"), [six; (0.5, -0.25, 0)], [quadratic, (LINE3, 1, (1, 2, 7))], names)
        @test_throws "1 of the 1 elements of the physical group \"inlet\"" gmsh_domain(curved)
        # the line is the edge of the quadratic cell, and FerriteGmsh would also select that of the linear cell below
        mixed = write_msh(joinpath(dir, "mixed.msh"), [six; (0, -1, 0)], [quadratic, (TRIANGLE, 11, (1, 7, 2)), (LINE3, 1, (1, 2, 4))], names)
        @test_throws "other cell facets" gmsh_domain(mixed)
    end
end

# The rotations and reflections of a facet element: its `n` corners, the midside node after each one, then the rest
function symmetries(element, n)
    midside = Dict(minmax(element[i], element[mod1(i + 1, n)]) => element[n + i] for i in 1:n)
    corners = [[element[mod1(k + s * i, n)] for i in 0:(n - 1)] for k in 1:n for s in (1, -1)]
    return [[c; [midside[minmax(c[i], c[mod1(i + 1, n)])] for i in 1:n]; element[(2n + 1):end]] for c in corners]
end

# Shows: each node of a boundary element must have its role in the cell facet (corner, midside of the same two
#        corners, centre), not only be one of its nodes; every rotation and reflection of the facet is the facet.
@testset "gmsh_domain matches the nodes of a boundary element by their roles" begin
    mktempdir() do dir
        six = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.5, -0.1, 0), (0.5, 0.5, 0), (0, 0.5, 0)]
        line(element) = gmsh_domain(write_msh(joinpath(dir, "line.msh"), six, [(TRIANGLE6, 10, 1:6), (LINE3, 1, element)], ((1, 1, "edge"), (2, 10, "domain"))))
        @test line((2, 1, 4)).mesh.facetsets == line((1, 2, 4)).mesh.facetsets
        @test_throws "same roles" line((1, 4, 2)) # the midside node as an end: another curve on the same nodes
        # a 2-node line is not the curved edge between its ends
        @test_throws "same roles" gmsh_domain(write_msh(joinpath(dir, "chord.msh"), six, [(TRIANGLE6, 10, 1:6), (LINE, 1, (1, 2))], ((1, 1, "edge"),)))

        face_import(nodes, cell, face) = gmsh_domain(write_msh(joinpath(dir, "face.msh"), nodes, [cell, face], ((2, 1, "face"), (3, 10, "domain"))))
        Gmsh.initialize()
        hex27 = try
            collect(Iterators.partition(gmsh.model.mesh.getElementProperties(HEX27)[5], 3)) # of the reference cube
        finally
            Gmsh.finalize()
        end
        tet10 = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0), (0, 0, 0.5), (0, 0.5, 0.5), (0.5, 0, 0.5)]
        for (nodes, celltype, facetype, face, n) in (
                (tet10, TET10, TRIANGLE6, [1, 2, 3, 5, 6, 7], 3), (hex27, HEX27, QUAD9, [1, 2, 3, 4, 9, 12, 14, 10, 21], 4),
            )
            facets(element) = face_import(nodes, (celltype, 10, eachindex(nodes)), (facetype, 1, element)).mesh.facetsets["face"]
            imported = facets.(symmetries(face, n))
            @test length(imported) == 2n && allequal(imported) && length(first(imported)) == 1
            swapped = copy(face)
            swapped[[n + 1, n + 2]] = face[[n + 2, n + 1]] # two midside nodes exchanged
            @test_throws "same roles" facets(swapped)
        end
        cube = hex27[1:8]
        @test_throws "same roles" face_import(cube, (HEX, 10, 1:8), (QUAD, 1, (1, 3, 2, 4))) # a bowtie on the corners
    end
end

# Shows: Gmsh holds elements of two orders in one entity but lists those of one order only, so the others would be
#        left out of the grid or of the boundary group: an error. Two shapes in one entity are listed and imported.
@testset "gmsh_domain rejects two element orders in one entity" begin
    mktempdir() do dir
        nodes = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0.5, 0), (0, -1, 0), (1, 1, 0)]
        import_elements(elements) = gmsh_domain(write_msh(joinpath(dir, "orders.msh"), nodes, elements, ((1, 1, "edge"),)))
        quadratic, linear = (TRIANGLE6, 10, 1:6), (TRIANGLE, 10, (1, 7, 2))
        edge, chord = (LINE3, 1, (1, 2, 4)), (LINE, 1, (2, 3))
        for elements in ([quadratic, linear, edge], [linear, quadratic, edge], [quadratic, edge, chord], [quadratic, chord, edge])
            @test_throws "lists only 1 of the 2" import_elements(elements)
        end
        hybrid = import_elements([(TRIANGLE, 10, (1, 7, 2)), (QUAD, 10, (1, 2, 8, 3)), (LINE, 1, (1, 7))])
        @test length(hybrid.mesh.cells) == 2
    end
end

# Shows: the domain of a 2D (1D) mesh is in the first two coordinates (the first), so the others must be equal at all
#        cell nodes, or within a `flatten_tol` that the caller states. A mesh in the plane z = 2 is read as it is.
@testset "gmsh_domain rejects a mesh that dropping coordinates would distort" begin
    mktempdir() do dir
        elements, names = [(TRIANGLE, 10, (1, 2, 3)), (LINE, 1, (1, 2))], ((1, 1, "edge"), (2, 10, "domain"))
        mesh(file, nodes, cells = elements) = write_msh(joinpath(dir, file), nodes, cells, names)
        @test_throws "z coordinate" gmsh_domain(mesh("tilted.msh", [(0, 0, 0), (1, 0, 1), (0, 1, 0)]))
        # each triangle is flat, but they would be projected onto each other
        stacked = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]
        @test_throws "z coordinate" gmsh_domain(mesh("stacked.msh", stacked, [elements; (TRIANGLE, 10, (4, 5, 6))]))
        # a spread of one ulp of 1 that is the whole width of the triangle in z: dropping it loses 29% of the area
        @test_throws "z coordinate" gmsh_domain(mesh("thin.msh", [(0, 0, 0), (1, 0, 0), (0, 2.0^-52, 2.0^-52)]))
        # one ulp of z was accepted as rounding; no tolerance tells it from a shape, so only the caller can state one
        rounded = mesh("rounded.msh", [(0, 0, 2), (1, 0, nextfloat(2.0)), (0, 1, 2)])
        @test_throws "flatten_tol" gmsh_domain(rounded)
        @test_throws "flatten_tol" gmsh_domain(rounded; flatten_tol = eps(2.0) / 2)
        @test gmsh_domain(rounded; flatten_tol = eps(2.0)) isa MeshDomain
        for bad in (-1.0, Inf, NaN)
            @test_throws "must be finite and nonnegative" gmsh_domain(rounded; flatten_tol = bad)
        end
        lifted = mesh("lifted.msh", [(0, 0, 2), (1, 0, 2), (0, 1, 2), (7, 7, 7)]) # node 4 is in no cell
        a, b, c = (n.x for n in gmsh_domain(lifted).mesh.nodes)
        @test ((b - a)[1] * (c - a)[2] - (b - a)[2] * (c - a)[1]) / 2 == 0.5
        bent = write_msh(joinpath(dir, "bent.msh"), [(0, 0, 0), (1, 0, 0), (2, 1, 0)], [(LINE, 10, (1, 2)), (LINE, 10, (2, 3)), (POINT, 1, (1,))], ((0, 1, "left"),))
        @test_throws "y coordinate" gmsh_domain(bent)
    end
end

# Shows: an entity of a physical group without elements (here one of the two curves of "wall") would leave the
#        group covering a part of what it names: an error naming the group and the entity.
@testset "gmsh_domain rejects a physical group with an unmeshed entity" begin
    mktempdir() do dir
        path = joinpath(dir, "wall.msh")
        write(
            path, """
            \$MeshFormat
            4.1 0 8
            \$EndMeshFormat
            \$PhysicalNames
            1
            1 1 "wall"
            \$EndPhysicalNames
            \$Entities
            0 2 1 0
            1 0 0 0 1 0 0 1 1 0
            2 0 0 0 0 1 0 1 1 0
            1 0 0 0 1 1 0 0 0
            \$EndEntities
            \$Nodes
            1 3 1 3
            2 1 0 3
            1
            2
            3
            0 0 0
            1 0 0
            0 1 0
            \$EndNodes
            \$Elements
            2 2 1 2
            1 1 1 1
            1 1 2
            2 1 2 1
            2 1 2 3
            \$EndElements
            """
        )
        @test_throws "physical group \"wall\"" gmsh_domain(path)
        @test_throws "tag 2" gmsh_domain(path)
    end
end

# Shows: a cell set is keyed by the name of its physical group, or by its tag if unnamed, so a group named "3" and
#        the unnamed group 3 would be merged into one region: an error naming both tags. Distinct keys keep the
#        cells of each group.
@testset "gmsh_domain rejects two cell physical groups with one key" begin
    mktempdir() do dir
        elements = [(TRIANGLE, 1, (1, 2, 3)), (TRIANGLE, 3, (1, 3, 4)), (LINE, 5, (1, 2))]
        collide = write_msh(joinpath(dir, "collide.msh"), SQUARE, elements, ((1, 5, "bottom"), (2, 1, "3")))
        @test_throws "physical groups 1 and 3" gmsh_domain(collide)
        distinct = write_msh(joinpath(dir, "distinct.msh"), SQUARE, elements, ((1, 5, "bottom"), (2, 1, "lower")))
        Ω = gmsh_domain(distinct)
        corners(set) = Set(Tuple(Ω.mesh.nodes[n].x) for c in Ω.mesh.cellsets[set] for n in Ω.mesh.cells[c].nodes)
        @test corners("lower") == Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
        @test corners("3") == Set([(0.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    end
end

# Shows: a boundary physical group on interior edges is still a facet set, with the facets of both cells, and
#        using it as an exterior boundary is the interior-facet error.
@testset "gmsh_domain keeps an interior physical group as a facet set" begin
    mktempdir() do dir
        elements = [(TRIANGLE, 10, (1, 2, 3)), (TRIANGLE, 10, (1, 3, 4)), (LINE, 5, (1, 2)), (LINE, 6, (1, 3))]
        Ω = gmsh_domain(write_msh(joinpath(dir, "diagonal.msh"), SQUARE, elements, ((1, 5, "bottom"), (1, 6, "diagonal"))))
        @test length(Ω.mesh.facetsets["diagonal"]) == 2
        @test_throws "is not on the boundary" FEMDiscretization(Ω; natural = [boundarypiece(Ω, :diagonal)])
    end
end

# Shows: `gmsh_domain` leaves the Gmsh session as it found it: a session of the caller keeps its models, and a
#        session started by `gmsh_domain` is finalized also when the conversion throws (cubic triangles).
@testset "gmsh_domain leaves the Gmsh session as it found it" begin
    mktempdir() do dir
        path = write_lshape(joinpath(dir, "lshape.msh"))
        cubic = write_lshape(joinpath(dir, "cubic.msh"); order = 3)
        corrupt = joinpath(dir, "corrupt.msh")
        write(corrupt, "\$MeshFormat\n4.1 0 8\n\$EndMeshFormat\n\$PhysicalNames\nnot a mesh\n") # Gmsh fails to load it
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("caller")
            models = gmsh.model.list()
            for _ in 1:2
                gmsh_domain(path)
                @test gmsh.model.list() == models
                @test gmsh.model.getCurrent() == "caller"
            end
            gmsh.option.setNumber("Mesh.SaveAll", 0)
            gmsh.model.setCurrent("") # Gmsh's default model has no name
            gmsh_domain(path)
            @test gmsh.model.getCurrent() == ""
            @test gmsh.model.list() == models
            gmsh.model.setCurrent("caller")
            @test_throws "does not support" gmsh_domain(cubic)
            @test gmsh.option.getNumber("Mesh.SaveAll") == 0
            @test gmsh.model.list() == models
            @test gmsh.model.getCurrent() == "caller"
            @test_throws "Error loading" gmsh_domain(corrupt)
            @test gmsh.model.list() == models
            @test gmsh.model.getCurrent() == "caller"
        finally
            Gmsh.finalize()
        end
        @test iszero(gmsh.isInitialized())
        @test_throws Exception gmsh_domain(cubic)
        @test iszero(gmsh.isInitialized())
        @test_throws "Error loading" gmsh_domain(corrupt)
        @test iszero(gmsh.isInitialized())
        @test gmsh_domain(path) isa MeshDomain
        @test iszero(gmsh.isInitialized())
        hooks = length(Base.atexit_hooks)
        for _ in 1:2
            @test gmsh_domain(path) isa MeshDomain
            @test iszero(gmsh.isInitialized())
        end
        @test length(Base.atexit_hooks) == hooks
    end
end

# Shows: Gmsh selects a model by name only, so a current model whose name another model has could not be restored:
#        `gmsh_domain` throws before it imports, and the caller's current model is the same one.
@testset "gmsh_domain rejects a current model whose name is not unique" begin
    mktempdir() do dir
        path = write_lshape(joinpath(dir, "part.msh"))
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("first")
            gmsh.model.add("part")
            gmsh.model.setCurrent("first")
            gmsh.open(path) # reuses the empty current model and names it "part", so the earlier "part" is current
            models, entities = gmsh.model.list(), gmsh.model.getEntities()
            @test gmsh.model.getCurrent() == "part"
            @test count(==("part"), models) == 2
            @test_throws "is not unique" gmsh_domain(path)
            @test gmsh.model.list() == models
            @test gmsh.model.getEntities() == entities
            gmsh.model.setCurrent("")
            @test gmsh_domain(path) isa MeshDomain # a duplicate that is not current is no obstacle
        finally
            Gmsh.finalize()
        end
    end
end

# Shows: the data sections of a file leave the caller's views as they were: none is added, and a view with the
#        name of a data section does not receive its values, whatever that name is.
@testset "gmsh_domain leaves the caller's views as they were" begin
    mktempdir() do dir
        path = write_lshape(joinpath(dir, "data.msh"))
        open(path, "a") do io # one value at node 1, time step 1; the second name is a guess at a name used meanwhile
            for name in ("temperature", "FiniteElementMethod gmsh_domain 7")
                print(io, "\$NodeData\n1\n\"$name\"\n1\n1.0\n3\n1\n1\n1\n1 2.0\n\$EndNodeData\n")
            end
        end
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("caller")
            gmsh.model.geo.addPoint(0, 0, 0, 1)
            gmsh.model.geo.synchronize()
            gmsh.model.mesh.generate(0)
            own = gmsh.view.add("temperature", 7)
            gmsh.view.addModelData(own, 0, "caller", "NodeData", [1], [[5.0]], 0.0, 1)
            views = gmsh.view.getTags()
            @test gmsh_domain(path) isa MeshDomain
            @test gmsh.view.getTags() == views
            @test gmsh.view.option.getString(own, "Name") == "temperature"
            @test gmsh.view.option.getNumber(own, "NbTimeStep") == 1
        finally
            Gmsh.finalize()
        end
    end
end

# Shows: Gmsh runs what it does not recognise as a mesh as a script, and after opening a file it does the same
#        with `<file>.opt`. `gmsh_domain` passes neither to Gmsh. The fixtures are plain text that does nothing.
@testset "gmsh_domain gives Gmsh nothing to run as a script" begin
    mktempdir() do dir
        text = "this is not a mesh\n"
        path = write_lshape(joinpath(dir, "sidecar.msh"))
        write(path * ".opt", text)
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.logger.start()
            for name in ("text.msh", "text.geo")
                write(joinpath(dir, name), text)
                @test_throws ArgumentError gmsh_domain(joinpath(dir, name))
            end
            @test !any(contains("Reading"), gmsh.logger.get())
            @test gmsh_domain(path) isa MeshDomain
            @test !any(contains(".opt"), gmsh.logger.get())
            gmsh.logger.stop()
        finally
            Gmsh.finalize()
        end
    end
end

const TRIANGLE_GEO = """
Point(1) = {0, 0, 0, 0.5}; Point(2) = {1, 0, 0, 0.5}; Point(3) = {0, 1, 0, 0.5};
Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 1};
Curve Loop(1) = {1, 2, 3}; Plane Surface(1) = {1};
Physical Curve("edge") = {1, 2, 3}; Physical Surface("domain") = {1};
"""

const SECOND_TRIANGLE_GEO = """
Point(4) = {2, 0, 0, 0.5}; Point(5) = {3, 0, 0, 0.5}; Point(6) = {2, 1, 0, 0.5};
Line(4) = {4, 5}; Line(5) = {5, 6}; Line(6) = {6, 4};
Curve Loop(2) = {4, 5, 6}; Plane Surface(2) = {2};
"""

# Shows: with `allow_scripts = true` Gmsh opens the file itself: a .geo script is run and meshed, and the option
#        file `<file>.opt` next to a mesh is applied. Without it the script is refused, naming the keyword, and the
#        option file is not applied.
@testset "gmsh_domain runs scripts only when allowed" begin
    mktempdir() do dir
        geo = joinpath(dir, "triangle.geo")
        write(geo, TRIANGLE_GEO)
        @test_throws "allow_scripts = true" gmsh_domain(geo)
        Ω = gmsh_domain(geo; allow_scripts = true)
        @test string.(boundarypieces(Ω)) == ["Γ_edge"]
        @test length(Ω.mesh.cells) > 1
        write(geo, TRIANGLE_GEO * "Mesh 2;\n")
        @test gmsh_domain(geo; allow_scripts = true).mesh.cells == Ω.mesh.cells
        write(geo, TRIANGLE_GEO * "Mesh 2;\n" * SECOND_TRIANGLE_GEO) # the second surface is left unmeshed
        @test_throws "dimension 2 and tag 2" gmsh_domain(geo; allow_scripts = true)
        path = write_lshape(joinpath(dir, "sidecar.msh"))
        write(path * ".opt", "Print.Width = 1234;\n")
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            width = gmsh.option.getNumber("Print.Width")
            @test gmsh_domain(path) isa MeshDomain
            @test gmsh.option.getNumber("Print.Width") == width
            @test gmsh_domain(path; allow_scripts = true) isa MeshDomain
            @test gmsh.option.getNumber("Print.Width") == 1234
        finally
            Gmsh.finalize()
        end
    end
end

# Shows: in a session of the caller, an import removes every model that it creates, also those that a trusted script
#        adds with `NewModel` and one with the name of a model of the caller ("mesh", the name Gmsh gives the model
#        of the copy `mesh.msh`), and the caller's models keep their entities.
@testset "gmsh_domain removes every model that it creates" begin
    mktempdir() do dir
        geo = joinpath(dir, "models.geo")
        write(geo, "NewModel;\nNewModel;\n" * TRIANGLE_GEO)
        path = write_lshape(joinpath(dir, "lshape.msh"))
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("mesh")
            gmsh.model.geo.addPoint(0, 0, 0, 1)
            gmsh.model.geo.synchronize()
            gmsh.model.add("caller")
            models = gmsh.model.list()
            for (file, allow_scripts) in ((geo, true), (path, false), (path, true))
                @test gmsh_domain(file; allow_scripts) isa MeshDomain
                @test gmsh.model.list() == models
                @test gmsh.model.getCurrent() == "caller"
            end
            gmsh.model.setCurrent("mesh")
            @test length(gmsh.model.getEntities(0)) == 1
        finally
            Gmsh.finalize()
        end
    end
end

# Shows: FerriteGmsh takes the node tags as indices, and Gmsh renumbers them from `Mesh.FirstNodeTag`, which a
#        session of the caller or a trusted script can set: the grid is the same, and the caller's option is as it
#        was, also after an error that follows the conversion.
@testset "gmsh_domain numbers the nodes from 1 whatever Mesh.FirstNodeTag is" begin
    mktempdir() do dir
        path = write_lshape(joinpath(dir, "lshape.msh"))
        tilted = write_msh(joinpath(dir, "tilted.msh"), [(0, 0, 0), (1, 0, 1), (0, 1, 0)], [(TRIANGLE, 10, (1, 2, 3)), (LINE, 1, (1, 2))], ((1, 1, "edge"),))
        geo = joinpath(dir, "triangle.geo")
        write(geo, TRIANGLE_GEO)
        expected = gmsh_domain(path).mesh
        expected_geo = gmsh_domain(geo; allow_scripts = true).mesh
        same(a, b) = a.cells == b.cells && [n.x for n in a.nodes] == [n.x for n in b.nodes] &&
            a.facetsets == b.facetsets && a.cellsets == b.cellsets
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.FirstNodeTag", 100)
            @test same(gmsh_domain(path).mesh, expected)
            @test gmsh.option.getNumber("Mesh.FirstNodeTag") == 100
            @test_throws "z coordinate" gmsh_domain(tilted)
            @test gmsh.option.getNumber("Mesh.FirstNodeTag") == 100
        finally
            Gmsh.finalize()
        end
        write(geo, "Mesh.FirstNodeTag = 100;\n" * TRIANGLE_GEO)
        @test same(gmsh_domain(geo; allow_scripts = true).mesh, expected_geo)
    end
end

# Shows: the supported element types import, one cell with one of its facets, and what else a Gmsh mesh can hold is
#        refused by name: another format or section, another element type, partitions, periodic links, lines off the
#        cells, a cell listed twice.
@testset "gmsh_domain imports only what it supports" begin
    mktempdir() do dir
        types = (LINE, LINE3, TRIANGLE, TRIANGLE6, QUAD, QUAD9, TET, TET10, HEX, HEX27, 16)
        Gmsh.initialize()
        reference = try
            Dict(
                map(types) do type
                    _, d, _, _, x, _ = gmsh.model.mesh.getElementProperties(type)
                    type => (Int(d), [(c..., zeros(3 - d)...) for c in Iterators.partition(x, d)])
                end
            )
        finally
            Gmsh.finalize()
        end
        function import_cell(type, facettype, facet)
            d, nodes = reference[type]
            elements = [(type, 10, eachindex(nodes)), (facettype, 1, facet)]
            return gmsh_domain(write_msh(joinpath(dir, "cell.msh"), nodes, elements, ((d - 1, 1, "side"),)))
        end
        for (type, facettype, facet) in (
                (LINE, POINT, 1), (LINE3, POINT, 1), (TRIANGLE, LINE, (1, 2)), (TRIANGLE6, LINE3, (1, 2, 4)),
                (QUAD, LINE, (1, 2)), (QUAD9, LINE3, (1, 2, 5)), (TET, TRIANGLE, (1, 2, 3)), (TET10, TRIANGLE6, (1, 2, 3, 5, 6, 7)),
                (HEX, QUAD, (1, 2, 3, 4)), (HEX27, QUAD9, (1, 2, 3, 4, 9, 12, 14, 10, 21)),
            )
            grid = import_cell(type, facettype, facet).mesh
            @test length(grid.cells) == 1 && length(grid.facetsets["side"]) == 1
        end
        @test_throws "does not support" import_cell(16, LINE3, (1, 2, 5)) # the 8-node quadrilateral

        nodes = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        elements, names = [(TRIANGLE, 10, (1, 2, 3)), (LINE, 1, (1, 2))], ((1, 1, "edge"),)
        path = write_msh(joinpath(dir, "plain.msh"), nodes, elements, names)
        @test gmsh_domain(path) isa MeshDomain
        function changed(change)
            file = joinpath(dir, "changed.msh")
            write(file, change(read(path, String)))
            return file
        end
        lshape = write_lshape(joinpath(dir, "lshape.msh")) # MSH 4.1
        for (canonical, version) in ((path, "2.2"), (lshape, "4.1"))
            padded = joinpath(dir, "padded.msh")
            write(padded, replace(read(canonical, String), "$version 0 8" => "$version    0\t8 "))
            grid, expected = gmsh_domain(padded).mesh, gmsh_domain(canonical).mesh
            @test grid.cells == expected.cells
            @test grid.facetsets == expected.facetsets
        end
        for version in ("4.0 0 8", "2.2 1 8", "4.1    1\t8 ", "2.2 0 4")
            @test_throws "MSH format $(repr(version))" gmsh_domain(changed(msh -> replace(msh, "2.2 0 8" => version)))
        end
        for section in ("Periodic", "Parametrizations", "GhostElements", "Comments")
            @test_throws "section \$$section" gmsh_domain(changed(msh -> msh * "\$$section\n0\n\$End$section\n"))
        end
        twice = write_msh(joinpath(dir, "twice.msh"), nodes, [elements; (TRIANGLE, 11, (1, 2, 3))], names)
        @test_throws "a cell listed twice" gmsh_domain(twice)
        geo = joinpath(dir, "model.geo")
        stray = "Point(4) = {2, 0, 0, 0.5}; Point(5) = {3, 0, 0, 0.5}; Line(4) = {4, 5};\n" # a line off the surface
        for (script, feature) in (("Mesh 2;\nPartitionMesh 2;\n", "partitions"), ("Periodic Curve {1} = {-3};\n", "periodic links"), (stray, "mixed dimension"))
            write(geo, TRIANGLE_GEO * script)
            @test_throws feature gmsh_domain(geo; allow_scripts = true)
        end
    end
end

# Shows: the facet set of a boundary element is the cell facet with the nodes of that element, for every local facet
#        of every supported cell type. Mesh only, without a function space.
@testset "gmsh_domain names the facet of each boundary element" begin
    mktempdir() do dir
        function import_facet(nodes, cells, facettype, facet, facedim)
            file = write_msh(joinpath(dir, "facet.msh"), nodes, [cells; (facettype, 1, facet)], ((facedim, 1, "side"),))
            return gmsh_domain(file).mesh
        end
        grid = import_facet(SQUARE, [(TRIANGLE, 10, (1, 2, 3)), (TRIANGLE, 10, (1, 3, 4))], LINE, (3, 4), 1)
        cell, lf = only(grid.facetsets["side"])
        @test cell == 2
        corners = FiniteElementMethod._facet_corners(grid.cells[cell], lf)
        @test Set(Tuple(grid.nodes[n].x) for n in corners) == Set([(1.0, 1.0), (0.0, 1.0)])

        Ferrite = FiniteElementMethod.Ferrite
        for (type, shape, facettype, order) in (
                (LINE, Ferrite.RefLine, POINT, 1), (LINE3, Ferrite.RefLine, POINT, 2),
                (TRIANGLE, Ferrite.RefTriangle, LINE, 1), (TRIANGLE6, Ferrite.RefTriangle, LINE3, 2),
                (QUAD, Ferrite.RefQuadrilateral, LINE, 1), (QUAD9, Ferrite.RefQuadrilateral, LINE3, 2),
                (TET, Ferrite.RefTetrahedron, TRIANGLE, 1), (TET10, Ferrite.RefTetrahedron, TRIANGLE6, 2),
                (HEX, Ferrite.RefHexahedron, QUAD, 1), (HEX27, Ferrite.RefHexahedron, QUAD9, 2),
            )
            Gmsh.initialize()
            dim, nodes = try
                _, d, _, _, x, _ = gmsh.model.mesh.getElementProperties(type)
                Int(d), [(c..., zeros(3 - d)...) for c in Iterators.partition(x, d)]
            finally
                Gmsh.finalize()
            end
            at(ids) = findfirst(==(Tuple(sum(collect.(nodes[collect(ids)])) / length(ids))), nodes)
            # Gmsh's reference cell has its corners first, in the order of Ferrite's reference vertices
            for (f, corners) in enumerate(Ferrite.reference_facets(shape))
                n = length(corners)
                facet = collect(corners)
                if order == 2 && n > 1
                    append!(facet, [at((corners[i], corners[mod1(i + 1, n)])) for i in 1:(n == 2 ? 1 : n)])
                    n == 4 && push!(facet, at(corners))
                end
                grid = import_facet(nodes, [(type, 10, eachindex(nodes))], facettype, facet, dim - 1)
                @test only(grid.facetsets["side"]) == Ferrite.FacetIndex(1, f)
                imported = FiniteElementMethod._facet_corners(grid.cells[1], f) # Gmsh renumbers the nodes
                @test Set(Tuple(grid.nodes[i].x) for i in imported) == Set(nodes[i][1:dim] for i in corners)
            end
        end
    end
end

# Shows: imports from several tasks take turns, so each returns the groups of its own file and the caller's
#        model stays. The test holds the lock of the extension, so that both imports are pending at once.
@testset "gmsh_domain imports take turns" begin
    mktempdir() do dir
        names = (("inlet", "outlet", "wall"), ("west", "east", "rest"))
        paths = [write_lshape(joinpath(dir, "$(first(n)).msh"); names = n) for n in names]
        gmsh_lock = Base.get_extension(FiniteElementMethod, :FiniteElementMethodFerriteGmshExt).GMSH_LOCK
        Gmsh.initialize()
        try
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("caller")
            models = gmsh.model.list()
            imports = lock(gmsh_lock) do
                tasks = [Threads.@spawn(gmsh_domain(p)) for p in paths]
                @test timedwait(() -> any(istaskdone, tasks), 1.0) == :timed_out
                tasks
            end
            for (task, n) in zip(imports, names)
                @test issetequal(keys(fetch(task).mesh.facetsets), n)
            end
            @test gmsh.model.list() == models
            @test gmsh.model.getCurrent() == "caller"
        finally
            Gmsh.finalize()
        end
    end
end
