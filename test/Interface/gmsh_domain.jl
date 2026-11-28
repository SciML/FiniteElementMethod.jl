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

# Shows: `gmsh_domain` leaves the Gmsh session as it found it: a session of the caller keeps its models, and a
#        session started by `gmsh_domain` is finalized also when the conversion throws (cubic triangles).
@testset "gmsh_domain leaves the Gmsh session as it found it" begin
    mktempdir() do dir
        path = write_lshape(joinpath(dir, "lshape.msh"))
        cubic = write_lshape(joinpath(dir, "cubic.msh"); order = 3)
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
            @test_throws "unsupported gmsh element type" gmsh_domain(cubic)
            @test gmsh.option.getNumber("Mesh.SaveAll") == 0
            @test gmsh.model.list() == models
            @test gmsh.model.getCurrent() == "caller"
        finally
            Gmsh.finalize()
        end
        @test iszero(gmsh.isInitialized())
        @test_throws Exception gmsh_domain(cubic)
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
