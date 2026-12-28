# The frequency-polynomial operator, PEC traces, material assignment and point evaluation of the Maxwell model.
using FiniteElementMethod, Ferrite, SparseArrays, LinearAlgebra, Test
include(joinpath(@__DIR__, "..", "shared", "maxwell.jl"))

# Two-material cube: the lower half lossy, the rest vacuum (unnamed).
function two_material_model(n; kwargs...)
    grid = unit_cube(n)
    addcellset!(grid, "lossy", x -> x[3] <= 0.5)
    lossy = MaxwellMaterial(; eps_r = 4.0 - 0.3im, mu_r = 1.5, sigma = 0.02)
    return MaxwellModel(grid; materials = Dict("lossy" => lossy), pec = CUBE_FACES, kwargs...), lossy
end

# Direct complex assembly of the SI operator at ω, independent of the stored blocks.
function direct_operator(model, ω)
    (; eps0, mu0, length_scale) = model
    L = length_scale
    A = allocate_matrix(SparseMatrixCSC{ComplexF64, Int}, model.dh)
    asm = start_assemble(A)
    cv = model.cellvalues
    n = getnbasefunctions(cv)
    Ae = zeros(ComplexF64, n, n)
    for cc in CellIterator(model.dh)
        reinit!(cv, cc)
        (; eps_r, mu_r, sigma) = model.materials[cellid(cc)]
        fill!(Ae, 0)
        for q in 1:getnquadpoints(cv), i in 1:n, j in 1:n
            dΩ = getdetJdV(cv, q)
            Ni, Nj = shape_value(cv, q, i), shape_value(cv, q, j)
            Ci, Cj = shape_curl(cv, q, i), shape_curl(cv, q, j)
            # Mesh lengths are length_scale metres: curl scales by 1/L and volumes by L^3, divided through by L.
            Ae[i, j] += (Ci ⋅ Cj / mu_r + L^2 * (im * ω * mu0 * sigma - ω^2 * mu0 * eps0 * eps_r) * (Ni ⋅ Nj)) * dΩ
        end
        assemble!(asm, celldofs(cc), Ae)
    end
    return A
end

@testset "A(ω) by nzval combination equals direct assembly" begin
    model, _ = two_material_model(3; length_scale = 1.0e-2)
    for ω in (2π * 1.0e9, 2π * 7.3e9)
        A = maxwell_operator(model, ω)
        Ad = direct_operator(model, ω)
        @test A.colptr == Ad.colptr && A.rowval == Ad.rowval
        @test nonzeros(A) ≈ nonzeros(Ad) rtol = 1.0e-12
        @test transpose(A) == A
        # In place on the same pattern.
        B = maxwell_operator(model, 1.0)
        nz = nonzeros(B)
        maxwell_operator!(B, model, ω)
        @test nonzeros(B) === nz && B == A
    end
    # Integer frequencies are promoted before squaring: (10^10)^2 overflows Int64.
    @test maxwell_operator(model, 10_000_000_000) == maxwell_operator(model, 1.0e10)
    @test FiniteElementMethod.maxwell_rhs(model, 10_000_000_000, x -> [1.0, 0.0, 0.0]) ==
        FiniteElementMethod.maxwell_rhs(model, 1.0e10, x -> [1.0, 0.0, 0.0])
    @test solve_driven(model, 10_000_000_000, x -> [1.0, 0.0, 0.0]).u ==
        solve_driven(model, 1.0e10, x -> [1.0, 0.0, 0.0]).u
    # A further term with a general coefficient function, as boundary blocks are added; an asymmetric block
    # keeps its asymmetric part.
    extra = copy(model.blocks.sigma)
    nonzeros(extra) .= 1:nnz(extra)
    @test !issymmetric(extra)
    c(ω) = im * sqrt(ω) - 2.0
    A0 = maxwell_operator(model, 5.0)
    FiniteElementMethod.add_term!(model, extra, c)
    @test maxwell_operator(model, 5.0) ≈ A0 + c(5.0) * extra
    @test maxwell_operator(model, 5.0) - transpose(maxwell_operator(model, 5.0)) ≈ c(5.0) * (extra - transpose(extra))
    @test_throws "sparsity pattern" FiniteElementMethod.add_term!(model, sprand(size(extra)..., 0.01), c)
end

@testset "materials" begin
    model, lossy = two_material_model(2)
    for cc in CellIterator(model.dh)
        z = sum(x -> x[3], getcoordinates(cc)) / 4
        @test model.materials[cellid(cc)] == (z <= 0.5 ? lossy : MaxwellMaterial())
    end
    grid = unit_cube(2)
    addcellset!(grid, "a", x -> x[1] <= 0.5)
    addcellset!(grid, "b", x -> x[2] <= 0.5)
    @test_throws "in more than one material cell set" MaxwellModel(
        grid; materials = Dict("a" => MaxwellMaterial(), "b" => MaxwellMaterial(; eps_r = 2))
    )
    @test_throws "no cell set \"nope\"" MaxwellModel(grid; materials = Dict("nope" => MaxwellMaterial()))
    @test_throws "no facet set \"nope\"" MaxwellModel(grid; pec = ["nope"])
    @test_throws "Tetrahedron" MaxwellModel(generate_grid(Hexahedron, (2, 2, 2)))
end

@testset "PEC: tangential E vanishes on PEC facets" begin
    model, _ = two_material_model(4; eps0 = 1.0, mu0 = 1.0)
    # A current that does not itself vanish at the walls.
    sol = solve_driven(model, 3.0, x -> [1.0, x[1], x[2] * x[3]])
    @test maximum(abs, sol.u) > 1.0e-3
    ip = Nedelec{RefTetrahedron, 1}()
    fv = FacetValues(FacetQuadratureRule{RefTetrahedron}(3), ip)
    worst = 0.0
    for name in CUBE_FACES, fc in FacetIterator(model.dh, getfacetset(model.grid, name))
        reinit!(fv, fc)
        u_cell = sol.u[celldofs(fc)]
        for q in 1:getnquadpoints(fv)
            n = getnormal(fv, q)
            worst = max(worst, norm(collect(n × function_value(fv, q, u_cell))))
        end
    end
    @test worst < 1.0e-12 * maximum(abs, sol.u)
end

@testset "point evaluation" begin
    grid = unit_cube(8)
    model = MaxwellModel(grid; pec = CUBE_FACES, eps0 = 1.0, mu0 = 1.0)
    f(x) = curlcurl_exact(E_smooth, x) .- E_smooth(x)
    sol = solve_driven(model, 1.0, x -> im .* f(x))
    points = [Vec(0.31, 0.47, 0.62), Vec(0.5, 0.25, 0.75), Vec(2.0, 0.0, 0.0)]
    vals = field_values(sol, points)
    for k in 1:2
        @test norm(collect(vals.E[k]) - E_smooth(points[k])) < 0.1 * norm(E_smooth(points[k]))
        @test norm(collect(vals.curlE[k]) - curl_exact(E_smooth, points[k])) < 0.3 * norm(curl_exact(E_smooth, points[k]))
    end
    @test all(isnan, vals.E[3]) && all(isnan, vals.curlE[3])
    # SI curl with a length scale: the same dofs on a mesh in centimetres have 100 times the curl.
    cm = MaxwellModel(unit_cube(8); pec = CUBE_FACES, length_scale = 1.0e-2)
    vcm = field_values(MaxwellSolution(cm, 1.0, sol.u), points[1:1])
    @test collect(vcm.E[1]) ≈ collect(vals.E[1])
    @test collect(vcm.curlE[1]) ≈ 100 .* collect(vals.curlE[1])
end

@testset "LinearProblem path" begin
    model, _ = two_material_model(3; eps0 = 1.0, mu0 = 1.0)
    J(x) = [0.0, 0.0, 1.0]
    prob = driven_problem(model, 2.0, J)
    @test prob isa FiniteElementMethod.SciMLBase.LinearProblem
    @test prob.A \ prob.b ≈ solve_driven(model, 2.0, J).u
    # The solution of a problem built at any real frequency wraps with that same frequency, stored as Float64.
    for ω in (2, 2.0f0, big"2.0")
        prob = driven_problem(model, ω, J)
        sol = MaxwellSolution(model, ω, prob.A \ prob.b)
        @test sol.omega === 2.0
        @test sol.u ≈ solve_driven(model, ω, J).u
        @test solve_driven(model, ω, J).omega === 2.0
    end
    # Per-cell-set constant currents equal the function form. With 4 cells per side, the cells of "src" are
    # exactly those with every quadrature point at x < 0.5.
    model2, _ = two_material_model(4; eps0 = 1.0, mu0 = 1.0)
    addcellset!(model2.grid, "src", x -> x[1] <= 0.5)
    Jfun(x) = x[1] < 0.5 ? [0.0, 1.0, 0.0] : [0.0, 0.0, 0.0]
    b = FiniteElementMethod.maxwell_rhs(model2, 2.0, Dict("src" => [0.0, 1.0, 0.0]))
    @test norm(b) > 0
    @test b ≈ FiniteElementMethod.maxwell_rhs(model2, 2.0, Jfun)
    @test_throws "no cell set \"nope\"" FiniteElementMethod.maxwell_rhs(model2, 2.0, Dict("nope" => [1, 0, 0]))
    # The SI load: -iωμ0 L² ∫ J·v.
    m = MaxwellModel(unit_cube(2); length_scale = 0.5)
    @test FiniteElementMethod.maxwell_rhs(m, 3.0, J) ≈
        -im * 3.0 * FiniteElementMethod.MU0 * 0.25 .* FiniteElementMethod.maxwell_rhs(MaxwellModel(unit_cube(2); mu0 = 1.0), 1.0, x -> im .* J(x))
end

@testset "a current callback may assemble on the same model" begin
    model = MaxwellModel(unit_cube(2); eps0 = 1.0, mu0 = 1.0)
    J(x) = [1.0 + x[2], x[3], x[1] * x[2]]
    nested_calls = Ref(0)
    function nested(x)
        nested_calls[] += 1
        nested_calls[] == 1 && driven_problem(model, 2.0, J)
        return J(x)
    end
    prob = driven_problem(model, 2.0, nested)
    @test nested_calls[] > 1
    @test prob.b == driven_problem(model, 2.0, J).b
end

@testset "point evaluation takes the side of a normal jump that contains the point" begin
    # Constant per half, normal to the interface x = 0.5: the edge space holds it exactly.
    model = MaxwellModel(unit_cube(2); eps0 = 1.0, mu0 = 1.0)
    E_jump(x) = x[1] < 0.5 ? [1.0, 0.0, 0.0] : [-2.0, 0.0, 0.0]
    sol = solve_driven(model, 2.0, x -> -2im .* E_jump(x))
    for δ in (1.0e-3, 1.0e-7)
        vals = field_values(sol, [Vec(0.5 - δ, 0.3, 0.6), Vec(0.5 + δ, 0.3, 0.6), Vec(1 + δ, 0.3, 0.6)])
        @test collect(vals.E[1]) ≈ [1, 0, 0] atol = 1.0e-10
        @test collect(vals.E[2]) ≈ [-2, 0, 0] atol = 1.0e-10
        @test all(isnan, vals.E[3]) && all(isnan, vals.curlE[3])
    end
end

@testset "real input types" begin
    grid = unit_cube(2)
    reference = MaxwellModel(grid; length_scale = 0.125, eps0 = 1.0, mu0 = 1.0)
    for kw in ((; length_scale = 0.125f0), (; eps0 = 1.0f0), (; mu0 = 1.0f0))
        model = MaxwellModel(grid; length_scale = 0.125, eps0 = 1.0, mu0 = 1.0, kw...)
        @test maxwell_operator(model, 3.0) == maxwell_operator(reference, 3.0)
        @test FiniteElementMethod.maxwell_rhs(model, 3.0, x -> [1.0, 0.0, 0.0]) ==
            FiniteElementMethod.maxwell_rhs(reference, 3.0, x -> [1.0, 0.0, 0.0])
    end
    si = MaxwellModel(grid)
    A16 = maxwell_operator(si, Float16(1000))
    @test all(isfinite, nonzeros(A16)) && A16 == maxwell_operator(si, 1000.0)
    @test maxwell_operator(si, Complex{Float16}(1000)) == maxwell_operator(si, 1000.0 + 0.0im)
    @test FiniteElementMethod.maxwell_rhs(si, Float16(1000), x -> [1.0, 0.0, 0.0]) ==
        FiniteElementMethod.maxwell_rhs(si, 1000.0, x -> [1.0, 0.0, 0.0])
    @test driven_problem(si, Float16(1000), x -> [1.0, 0.0, 0.0]).b == driven_problem(si, 1000.0, x -> [1.0, 0.0, 0.0]).b
    for L in (0.0, -1.0, Inf, NaN, big"1e400", big"1e-400")
        @test_throws "length_scale" MaxwellModel(grid; length_scale = L)
    end
end

@testset "overlapping named currents superpose" begin
    model = MaxwellModel(unit_cube(2); eps0 = 1.0, mu0 = 1.0)
    addcellset!(model.grid, "a", x -> x[1] <= 0.5)
    addcellset!(model.grid, "b", x -> x[2] <= 0.5)
    Ja, Jb = [1.0, 0.0, 0.0], [0.5, 2.0, 0.0]
    summed(x) = (x[1] < 0.5 ? Ja : zeros(3)) .+ (x[2] < 0.5 ? Jb : zeros(3))
    forward = Base.ImmutableDict("a" => Ja, "b" => Jb)
    backward = Base.ImmutableDict("b" => Jb, "a" => Ja)
    @test collect(keys(forward)) == reverse(collect(keys(backward)))
    b_forward, b_backward = (FiniteElementMethod.maxwell_rhs(model, 2.0, J) for J in (forward, backward))
    @test b_forward == b_backward
    @test b_forward ≈ FiniteElementMethod.maxwell_rhs(model, 2.0, summed)
end

@testset "point evaluation on a 1e-11 and a metre-scale tetrahedron" begin
    # a + b × x/h is in the lowest-order edge space, so its L2 projection reproduces it and its curl 2b/h exactly.
    a, b = ComplexF64[1 + 0.2im, -2 + 0.3im, 3 - 0.4im], ComplexF64[0.5, -1 + 0.1im, 2]
    for h in (1.0e-11, 1.0)
        x2, x3, x4 = Vec(h, 0.1h, 0.0), Vec(0.2h, h, 0.0), Vec(0.1h, 0.3h, h)
        grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([Vec(0.0, 0.0, 0.0), x2, x3, x4]))
        model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
        E(x) = a .+ cross(b, collect(x) ./ h)
        u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E(x))
        inside = 0.2 * x2 + 0.3 * x3 + 0.1 * x4
        outside = 0.5 * (x2 + x3 + x4)    # reference coordinates (0.5, 0.5, 0.5)
        vals = field_values(MaxwellSolution(model, 1.0, u), [inside, outside])
        @test collect(vals.E[1]) ≈ E(inside) rtol = 1.0e-10
        @test collect(vals.curlE[1]) ≈ 2 .* b ./ h rtol = 1.0e-10
        @test all(isnan, vals.E[2]) && all(isnan, vals.curlE[2])
    end
end

@testset "point evaluation on a facet of a Float32 tetrahedron" begin
    x2, x3, x4 = Vec{3, Float32}.(((-867, -407, -176), (-15, -389, 698), (136, 930, 870))) ./ 1024
    grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([zero(x2), x2, x3, x4]))
    model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
    a, b = ComplexF64[1 + 0.2im, -2 + 0.3im, 3 - 0.4im], ComplexF64[0.5, -1 + 0.1im, 2]
    E(x) = a .+ cross(b, collect(x))
    u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E(x))
    on_facet = x2 / 2 + x3 / 4 + x4 / 4    # reference coordinates (0.5, 0.25, 0.25), summing to 1 + eps(Float32)
    # A Float64 copy of the point is no more precise than the Float32 mesh it lies on.
    for p in (on_facet, Vec{3, Float64}(on_facet))
        vals = field_values(MaxwellSolution(model, 1.0, u), [p])
        @test collect(vals.E[1]) ≈ E(on_facet) rtol = 1.0e-5
    end
end

@testset "point evaluation picks the containing cell for mixed and integer point types" begin
    # Two Float32 tetrahedra on either side of x = 0, with normal fields 1 and -2: the edge space holds the jump.
    nodes = Node.(Vec{3, Float32}.([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0)]))
    model = MaxwellModel(Grid(Tetrahedron.([(1, 2, 3, 4), (1, 3, 5, 4)]), nodes); eps0 = 1.0, mu0 = 1.0)
    E(x) = x[1] < 0 ? [1.0, 0.0, 0.0] : [-2.0, 0.0, 0.0]
    u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E(x))
    sol = MaxwellSolution(model, 1.0, u)
    @testset "strictly inside the negative cell, within roundoff of the positive one" begin
        @test collect(field_values(sol, [Vec{3, Float32}((-1.0e-6, 0.125, 0.125))]).E[1]) ≈ [1, 0, 0] atol = 1.0e-5
    end
    @testset "integer point" begin
        @test all(isfinite, field_values(sol, [Vec(0, 0, 0)]).E[1])
    end
    @testset "Float64 and Float32 points in one vector" begin
        vals = field_values(sol, Vec{3}[Vec(-1.0e-6, 0.125, 0.125), Vec{3, Float32}((1.0e-6, 0.125, 0.125))])
        @test collect(vals.E[1]) ≈ [1, 0, 0] atol = 1.0e-5
        @test collect(vals.E[2]) ≈ [-2, 0, 0] atol = 1.0e-5
    end
end

@testset "a Float32 point in the batch does not widen the tolerance of a Float64 point" begin
    grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([Vec(0.0, 0.0, 0.0), Vec(1.0, 0.0, 0.0), Vec(0.0, 1.0, 0.0), Vec(0.0, 0.0, 1.0)]))
    model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
    u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* [1.0, 0.0, 0.0])
    sol = MaxwellSolution(model, 1.0, u)
    outside = Vec(0.25, 0.25, 0.500001)    # least barycentric coordinate -1e-6
    for vals in (field_values(sol, [outside]), field_values(sol, Vec{3}[outside, Vec{3, Float32}((0.25, 0.25, 0.25))]))
        @test all(isnan, vals.E[1]) && all(isnan, vals.curlE[1])
    end
    @test collect(field_values(sol, Vec{3}[outside, Vec{3, Float32}((0.25, 0.25, 0.25))]).E[2]) ≈ [1, 0, 0] atol = 1.0e-10
end

@testset "point evaluation on a Float32 mesh finds a Float64 point within its rounding of a facet" begin
    # Two Float32 tetrahedra sharing the face x + 1 = (1 + δ)(y + z), whose edges round to a different plane in Float32.
    δ = 2.0^-25
    vertices = [(0, 0, 0), (-1, 0, 0), (δ, 1, 0), (δ, 0, 1), (-2, 0, 0)]
    nodes = Node.(Vec{3, Float32}.(vertices))
    @test all(Vec{3, Float64}.(Ferrite.get_node_coordinate.(nodes)) .== Vec{3, Float64}.(vertices))
    model = MaxwellModel(Grid(Tetrahedron.([(2, 3, 4, 1), (2, 4, 3, 5)]), nodes); eps0 = 1.0, mu0 = 1.0)
    side(x) = x[1] + 1 - (1 + δ) * (x[2] + x[3])
    normal = [1, -(1 + δ), -(1 + δ)]
    # Constant per cell along the face normal: the edge space holds the jump exactly.
    E(x) = side(x) < 0 ? normal : -2 .* normal
    u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E(x))
    sol = MaxwellSolution(model, 1.0, u)
    near_face = Vec(-0.5 + δ / 4, 0.25, 0.25)
    @test side(near_face) == -δ / 4 && side(Vec(0.0, 0.0, 0.0)) > 0 && side(Vec(-2.0, 0.0, 0.0)) < 0
    vals = field_values(sol, [near_face, Vec(-0.75, 0.25, 0.25), Vec(-0.25, 0.25, 0.25)])
    @test collect(vals.E[1]) ≈ normal rtol = 1.0e-8
    @test collect(vals.E[2]) ≈ normal rtol = 1.0e-8
    @test collect(vals.E[3]) ≈ -2 .* normal rtol = 1.0e-8
end

@testset "point evaluation takes the containing side of a facet within Float64 roundoff of the point" begin
    # Two tetrahedra on either side of the facet n ⋅ x = n ⋅ facet[1], with the normal field n below it and -2n above: the edge
    # space holds the jump exactly. Each point lies strictly on one side, closer to the facet than a Float64
    # barycentric coordinate resolves.
    function jump_solution(facet, below, above, n, order)
        cells = Tetrahedron.([(1, 3, 2, 4), (1, 2, 3, 5)])
        model = MaxwellModel(Grid(cells[order], Node.([facet..., below, above])); eps0 = 1.0, mu0 = 1.0)
        E(x) = dot(x, n) < dot(collect(facet[1]), n) ? n : -2 .* n
        u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E(x))
        return MaxwellSolution(model, 1.0, u)
    end
    for order in ([1, 2], [2, 1])
        n = [1.0, 1.0, 1.0]
        sol = jump_solution(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n, order)
        vals = field_values(sol, [Vec(prevfloat(0.125), 0.375, 0.5), Vec(nextfloat(0.125), 0.375, 0.5)])
        @test collect(vals.E[1]) ≈ n rtol = 1.0e-10
        @test collect(vals.E[2]) ≈ -2 .* n rtol = 1.0e-10
        n = [0.0, 0.0, 1.0]
        sol = jump_solution(((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0), n, order)
        vals = field_values(sol, [Vec{3, BigFloat}((0.25, 0.25, 1 - big"1e-18")), Vec{3, BigFloat}((0.25, 0.25, 1 + big"1e-18"))])
        @test collect(vals.E[1]) ≈ n atol = 1.0e-10
        @test collect(vals.E[2]) ≈ -2 .* n atol = 1.0e-10
        # On the facet either trace; outside both cells by less than the tolerance, the cell it misses by the least.
        Ez = real(field_values(sol, [Vec(0.25, 0.25, 1.0)]).E[1][3])
        @test isapprox(Ez, 1; rtol = 1.0e-10) || isapprox(Ez, -2; rtol = 1.0e-10)
        @test collect(field_values(sol, [Vec(-1.0e-14, 0.5, 0.75)]).E[1]) ≈ n atol = 1.0e-10
        # The facet x - y = O far from the origin, at a rational point that Float64 rounds across it.
        O = 100_000_000
        n = [1.0, -1.0, 0.0]
        x0 = Float64(O)
        sol = jump_solution(((x0, 0.0, 0.0), (x0 + 1, 1.0, 0.0), (x0, 0.0, 1.0)), (x0, 1.0, 0.0), (x0 + 1, 0.0, 0.0), n, order)
        above = Vec{3, Rational{Int}}((O + 1 // 4 + 1 // 2^29, 1 // 4 + 1 // 2^30, 1 // 4))
        rounded = Rational{BigInt}.(Tuple(Vec{3, Float64}(above)))
        @test above[1] - above[2] > O && rounded[1] - rounded[2] < O
        @test collect(field_values(sol, [above]).E[1]) ≈ -2 .* n rtol = 1.0e-6
    end
end

@testset "point evaluation within the tolerance of the grid's bounding box, and of non-finite points" begin
    grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([Vec(0.0, 0.0, 0.0), Vec(1.0, 0.0, 0.0), Vec(1.0, 1.0, 0.0), Vec(0.0, 0.0, 1.0)]))
    model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
    E0 = ComplexF64[1 + 0.2im, -2 + 0.3im, 3 - 0.4im]
    u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E0)
    sol = MaxwellSolution(model, 1.0, u)
    # Barycentric coordinates (-δ, 0.5 + 2δ, 0.5, -δ), within the tolerance 1e-12, with x beyond the box by 2δ.
    δ = 7.5e-13
    @test collect(field_values(sol, [Vec(1 + 2δ, 0.5, -δ)]).E[1]) ≈ E0 rtol = 1.0e-10
    # Points that are not finite, or so far away that squared distances overflow, get NaNs in a batch with an interior point.
    far = Vec{3}[Vec(NaN, 0.0, 0.0), Vec(0.0, Inf, 0.0), Vec{3, BigFloat}((big"1e400", 0, 0)), Vec(1.0e200, 0.0, 0.0)]
    vals = field_values(sol, Vec{3}[Vec(0.5, 0.25, 0.25), far...])
    @test collect(vals.E[1]) ≈ E0 rtol = 1.0e-10
    @test all(k -> all(isnan, vals.E[k]) && all(isnan, vals.curlE[k]), 2:5)
end

@testset "point evaluation applies the tolerance to the exact barycentric coordinate of a sliver" begin
    # Float64 rounds the least barycentric coordinate of the point, about -1.91e-6, to zero.
    grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 0.0), Vec(1.0, 1.0 + 2.0^-40, 0.0), Vec(0.0, 0.0, 1.1)]))
    model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
    sol = MaxwellSolution(model, 1.0, ones(ComplexF64, Ferrite.ndofs(model.dh)))
    x = 0.0146484375
    vals = field_values(sol, [Vec(x, prevfloat(x), 0.275), Vec(0.25, 0.25 + 2.0^-43, 0.25)])
    @test all(isnan, vals.E[1]) && all(isnan, vals.curlE[1])
    @test all(isfinite, vals.E[2])
end

@testset "point evaluation keeps the reference coordinates of a point Float64 rounds" begin
    # A unit tetrahedron at x = 2^52, where Float64 rounds x to integers, and at the origin, with the same edge dofs.
    O = 2^52
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    sols = map((0, O)) do shift
        grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([Vec{3, Float64}((x + shift, y, z)) for (x, y, z) in corners]))
        MaxwellSolution(MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0), 1.0, ComplexF64[1, -2, 3, 0.5, 1im, -1])
    end
    offsets = [Vec(1 // 4, 1 // 4, 1 // 4), Vec(3 // 8, 1 // 4, 1 // 4)]
    near = field_values(sols[1], offsets)
    far = field_values(sols[2], [Vec{3, Rational{Int}}((O + ξ[1], ξ[2], ξ[3])) for ξ in offsets])
    @test !(collect(near.E[1]) ≈ collect(near.E[2]))
    @test collect(far.E[1]) ≈ collect(near.E[1]) rtol = 1.0e-12
    @test collect(far.E[2]) ≈ collect(near.E[2]) rtol = 1.0e-12
end

@testset "point evaluation at irrational coordinates" begin
    # A constant field is in the edge space; (π, π, π) is on a diagonal facet of the cube and in the box of the
    # tetrahedron but beyond its slanted face.
    E0 = ComplexF64[1 + 0.2im, -2 + 0.3im, 3 - 0.4im]
    cube = generate_grid(Tetrahedron, (2, 2, 2), Vec(0.0, 0.0, 0.0), Vec(4.0, 4.0, 4.0))
    tet = Grid([Tetrahedron((1, 2, 3, 4))], Node.([Vec(0.0, 0.0, 0.0), Vec(4.0, 0.0, 0.0), Vec(0.0, 4.0, 0.0), Vec(0.0, 0.0, 4.0)]))
    for (grid, inside) in ((cube, true), (tet, false))
        model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
        u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E0)
        vals = field_values(MaxwellSolution(model, 1.0, u), [Vec(π, π, π)])
        if inside
            @test collect(vals.E[1]) ≈ E0 rtol = 1.0e-10
        else
            @test all(isnan, vals.E[1]) && all(isnan, vals.curlE[1])
        end
    end
end

@testset "point evaluation at irrational coordinates ignores the BigFloat precision" begin
    # (π, π, π) is inside, 4.6e-8 from the face x = 3.1415927, which π rounded to 24 bits lies beyond.
    nodes = Node.([Vec(3.1415927, 2.0, 2.0), Vec(3.1415927, 2.0, 5.0), Vec(3.1415927, 5.0, 2.0), Vec(2.0, 3.0, 3.0)])
    model = MaxwellModel(Grid([Tetrahedron((1, 2, 3, 4))], nodes); eps0 = 1.0, mu0 = 1.0)
    # a + b × x is in the lowest-order edge space and, unlike a constant, depends on the reference coordinates.
    a, b = ComplexF64[1 + 0.2im, -2 + 0.3im, 3 - 0.4im], ComplexF64[0.5, -1 + 0.1im, 2]
    E(x) = a .+ cross(b, collect(x))
    u = Matrix(model.blocks.eps_real) \ FiniteElementMethod.maxwell_rhs(model, 1.0, x -> im .* E(x))
    vals = setprecision(BigFloat, 24) do
        field_values(MaxwellSolution(model, 1.0, u), [Vec(π, π, π)])
    end
    @test collect(vals.E[1]) ≈ E(Float64.([π, π, π])) rtol = 1.0e-10
end

@testset "PEC elimination keeps a nonzero diagonal when every diagonal entry of A(ω) is zero" begin
    model = MaxwellModel(generate_grid(Tetrahedron, (1, 1, 1)); pec = ["left"], eps0 = 1.0, mu0 = 1.0)
    A0 = maxwell_operator(model, 2.0)
    minus_diagonal = copy(model.blocks.curlcurl)
    nonzeros(minus_diagonal) .= 0
    foreach(i -> minus_diagonal[i, i] = -real(A0[i, i]), axes(A0, 1))
    FiniteElementMethod.add_term!(model, minus_diagonal, Returns(1.0 + 0.0im))
    A = maxwell_operator(model, 2.0)
    @test all(iszero, diag(A))
    J(x) = [1.0, x[1], x[2]]
    prob = driven_problem(model, 2.0, J)
    free = free_dofs(model.ch)
    pec = setdiff(axes(A, 1), free)
    @test !isempty(pec)
    @test all(isone, diag(prob.A)[pec])
    @test prob.A[free, free] == A[free, free]
    @test rank(Matrix(A[free, free])) == length(free)
    u = prob.A \ prob.b
    @test all(iszero, u[pec])
    @test A[free, free] * u[free] ≈ FiniteElementMethod.maxwell_rhs(model, 2.0, J)[free]
    # The field adjoint of J = Σ|u|² on the same operator, against central differences of the driven solve.
    addcellset!(model.grid, "all", x -> true)
    function objective(eps_r)
        shifted = MaxwellModel(
            model.grid; materials = Dict("all" => MaxwellMaterial(; eps_r)), pec = ["left"], eps0 = 1.0, mu0 = 1.0
        )
        FiniteElementMethod.add_term!(shifted, minus_diagonal, Returns(1.0 + 0.0im))
        p = driven_problem(shifted, 2.0, J)
        return sum(abs2, p.A \ p.b)
    end
    δ = 1.0e-5
    grad = adjoint_gradient(model, 2.0, u, 2 .* u, [(:eps_r, "all")])
    @test only(grad) ≈ (objective(1 + δ) - objective(1 - δ)) / 2δ rtol = 1.0e-6
end

@testset "point evaluation finds points the nearest-node search misses" begin
    nodes = Node.([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.35, 0.35, 0.35), (0.36, 0.35, 0.35), (0.35, 0.36, 0.35), (0.35, 0.35, 0.36)])
    grid = Grid(Tetrahedron.([(1, 2, 3, 4), (5, 6, 7, 8)]), nodes)
    model = MaxwellModel(grid; eps0 = 1.0, mu0 = 1.0)
    E0 = ComplexF64[1 + 0.2im, -2 + 0.3im, 3 - 0.4im]
    sol = solve_driven(model, 2.0, x -> -2im .* E0)
    vals = field_values(sol, [Vec(0.3, 0.3, 0.3), Vec(5.0, 5.0, 5.0)])
    @test collect(vals.E[1]) ≈ E0 atol = 1.0e-12
    @test all(isnan, vals.E[2]) && all(isnan, vals.curlE[2])
end

@testset "facet edge dof and node tables match the geometry and the tangential traces of a tetrahedron" begin
    # A skewed single tetrahedron, so that no facet is axis-aligned.
    nodes = Node.([(0.1, 0.0, 0.0), (1.2, 0.2, 0.0), (0.0, 0.9, 0.1), (0.3, 0.2, 1.1)])
    grid = Grid([Tetrahedron((1, 2, 3, 4))], nodes)
    dh = DofHandler(grid)
    add!(dh, :E, FiniteElementMethod._NEDELEC)
    close!(dh)
    fv = FacetValues(FacetQuadratureRule{RefTetrahedron}(3), FiniteElementMethod._NEDELEC)
    cell = first(CellIterator(dh))
    coords = getcoordinates(cell)
    for lf in 1:4
        reinit!(fv, cell, lf)
        facet = collect(FiniteElementMethod._TET_FACET_NODES[lf])
        # The facet nodes are on the facet: their centroid is the quadrature centroid of the facet, and the
        # remaining node is on the inner side of the facet normal.
        area = sum(getdetJdV(fv, q) for q in 1:getnquadpoints(fv))
        centroid = sum(getdetJdV(fv, q) * spatial_coordinate(fv, q, coords) for q in 1:getnquadpoints(fv)) / area
        @test sum(coords[facet]) / 3 ≈ centroid atol = 1.0e-12
        n = getnormal(fv, 1)
        @test dot(coords[only(setdiff(1:4, facet))] - coords[facet[1]], n) < 0
        # The edge dofs of the facet carry its tangential trace; every other edge basis function has none on it.
        on_facet = collect(FiniteElementMethod._TET_FACET_EDGE_DOFS[lf])
        trace(j) = maximum(norm(cross(n, shape_value(fv, q, j))) for q in 1:getnquadpoints(fv))
        @test all(trace(j) < 1.0e-12 for j in setdiff(1:6, on_facet))
        @test all(trace(j) > 1.0e-3 for j in on_facet)
    end
end

@testset "the linear Lagrange facet dofs are the facet nodes" begin
    ip = Lagrange{RefTetrahedron, 1}()
    fv = FacetValues(FacetQuadratureRule{RefTetrahedron}(2), ip)
    grid = Grid([Tetrahedron((1, 2, 3, 4))], Node.([(0.1, 0.0, 0.0), (1.2, 0.2, 0.0), (0.0, 0.9, 0.1), (0.3, 0.2, 1.1)]))
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
    cell = first(CellIterator(dh))
    for lf in 1:4
        reinit!(fv, cell, lf)
        nonzero = [j for j in 1:4 if any(abs(shape_value(fv, q, j)) > 1.0e-12 for q in 1:getnquadpoints(fv))]
        @test Set(FiniteElementMethod._TET_FACET_NODES[lf]) == Set(nonzero)
    end
end
