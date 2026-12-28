# Lumped ports against transmission-line closed forms (exp(+iωt)): a parallel-plate line with PMC sides,
# x ∈ [0, W], y ∈ [0, h], z ∈ [0, len] mm, PEC plates at y = 0 and y = h, carries an exact TEM wave of
# impedance Zc = η0 h / (W sqrt(εr)), and lumped ports across the plates (direction +y) are its terminals.
using FiniteElementMethod, Ferrite, SparseArrays, LinearAlgebra, Test

const ETA0 = FiniteElementMethod.MU0 * FiniteElementMethod.C0
const F3 = 2π * 3.0e9
const PLATE_W, PLATE_H, PLATE_LEN = 10.0, 5.0, 20.0  # mm

function plates(hz; ncross = 2, len = PLATE_LEN, Z0 = (50.0, 50.0), top = :port, materials = Dict{String, MaxwellMaterial}())
    grid = generate_grid(Tetrahedron, (ncross, ncross, ceil(Int, len / hz)), Vec(0.0, 0.0, 0.0), Vec(PLATE_W, PLATE_H, len))
    isempty(materials) || addcellset!(grid, "fill", x -> true)
    ports = [LumpedPort("bottom"; direction = (0, 1, 0), Z0 = Z0[1])]
    top === :port && push!(ports, LumpedPort("top"; direction = (0, 1, 0), Z0 = Z0[2]))
    pec = top === :pec ? ["front", "back", "top"] : ["front", "back"]
    return MaxwellModel(grid; pec, ports, length_scale = 1.0e-3, materials)
end

# ABCD matrix of a line of length `len` mm with relative permittivity `eps_r` (complex for loss).
function line_abcd(ω, len, eps_r = 1.0)
    θ = ω / FiniteElementMethod.C0 * sqrt(complex(eps_r)) * len * 1.0e-3
    Zc = ETA0 * PLATE_H / (PLATE_W * sqrt(complex(eps_r)))
    return [cos(θ) im * Zc * sin(θ); im * sin(θ) / Zc cos(θ)]
end
# Scattering matrix of a two-port ABCD matrix with real reference impedances Z0.
function abcd_to_s(T, Z0)
    (A, B), (C, D) = T[1, :], T[2, :]
    Z = [A / C (A * D - B * C) / C; 1 / C D / C]
    G = Diagonal(collect(float.(Z0)))
    return sqrt(G) \ (Z - G) / (Z + G) * sqrt(G)
end

lumped_S(model, ω) = solve_sweep(model, [ω]).S[:, :, 1]
passive(S) = maximum(eigvals(Hermitian(S' * S))) <= 1 + 1.0e-8

@testset "transmission-line closed forms of the self-check" begin
    # The numbers quoted for W = 10 mm, h = 5 mm, Z0 = 50 Ω, L = 20 mm at 3 GHz.
    Zc = ETA0 * PLATE_H / PLATE_W
    @test Zc ≈ 188.365 atol = 1.0e-3
    S = abcd_to_s(line_abcd(F3, PLATE_LEN), (50, 50))
    @test S[1, 1] ≈ 0.84651 + 0.136im atol = 1.0e-5
    @test S[2, 1] ≈ 0.08165 - 0.5082im atol = 1.0e-5
    θ = F3 / FiniteElementMethod.C0 * PLATE_LEN * 1.0e-3
    Γ, P = (Zc - 50) / (Zc + 50), exp(-im * θ)
    @test S[1, 1] ≈ Γ * (1 - P^2) / (1 - Γ^2 * P^2) && S[2, 1] ≈ P * (1 - Γ^2) / (1 - Γ^2 * P^2)
    @test im * Zc * tan(θ) ≈ 581.45im atol = 1.0e-2
end

@testset "parallel-plate two-port" begin
    expected = abcd_to_s(line_abcd(F3, PLATE_LEN), (50, 50))
    errs = Float64[]
    # Refined in all three directions: the dispersion of the tetrahedra depends on their transverse size too.
    for (ncross, hz) in ((2, 4.0), (4, 2.0), (8, 1.0))
        model = plates(hz; ncross)
        S = lumped_S(model, F3)
        push!(errs, maximum(abs, S - expected))
        @info "PMC parallel plates, lumped ports" hz ndofs(model.dh) S[1, 1] S[2, 1] errs[end]
        @test S[1, 2] ≈ S[2, 1] rtol = 1.0e-8
        @test S[1, 1] ≈ S[2, 2] rtol = 1.0e-6
        @test passive(S)
        # Lossless: the two Z0 loads take all the source power.
        @test abs2(S[1, 1]) + abs2(S[2, 1]) ≈ 1 atol = 1.0e-8
    end
    @test errs[end] < 2.0e-4
    @test errs[1] / errs[3] > 10  # dispersion error O(h²)
    # Z = G^½(I + S)(I - S)⁻¹G^½ recovers the line's open-circuit impedances, -iZc cot θ and -iZc / sin θ.
    model = plates(1.0)
    T = line_abcd(F3, PLATE_LEN)
    Z = FiniteElementMethod.z_parameters(model, lumped_S(model, F3))
    @test Z ≈ [T[1, 1] / T[2, 1] 1 / T[2, 1]; 1 / T[2, 1] T[2, 2] / T[2, 1]] rtol = 3.0e-3
end

@testset "matched and short-circuited lines" begin
    # Ports referred to Zc: no reflection, transmission exp(-ik0 L).
    Zc = ETA0 * PLATE_H / PLATE_W
    model = plates(1.0; Z0 = (Zc, Zc))
    sweep = solve_sweep(model, [F3]; fields = true)
    S = sweep.S[:, :, 1]
    @info "matched parallel plates" S
    @test abs(S[1, 1]) < 2.0e-3 && abs(S[2, 2]) < 2.0e-3
    @test S[2, 1] ≈ exp(-im * F3 / FiniteElementMethod.C0 * PLATE_LEN * 1.0e-3) atol = 2.0e-3
    # The driven port sees Zc: V = Zc I_in with I_in = 1 A - V/Z0 = 1/2 A.
    u = sweep.fields[1][:, 1]
    V = FiniteElementMethod.port_voltage(model, 1, u)
    @test V ≈ Zc / 2 rtol = 2.0e-3
    @test FiniteElementMethod.port_current(model, 1, u; source = 1) ≈ 0.5 rtol = 2.0e-3
    @test abs(FiniteElementMethod.port_voltage(model, 2, u)) ≈ Zc / 2 rtol = 2.0e-3
    # One port, PEC short at z = L: Zin = iZc tan(k0 L).
    model = plates(1.0; top = :pec)
    Zin = only(FiniteElementMethod.z_parameters(model, lumped_S(model, F3)))
    @info "shorted parallel plates" Zin
    @test Zin ≈ im * Zc * tan(F3 / FiniteElementMethod.C0 * PLATE_LEN * 1.0e-3) rtol = 5.0e-3
end

@testset "lossy line with unequal reference impedances" begin
    lossy = MaxwellMaterial(; eps_r = 2.2 - 0.3im, sigma = 0.05)
    model = plates(1.0; Z0 = (50.0, 75.0), materials = Dict("fill" => lossy))
    S = lumped_S(model, F3)
    eps_eff = lossy.eps_r - im * lossy.sigma / (F3 * FiniteElementMethod.EPS0)
    expected = abcd_to_s(line_abcd(F3, PLATE_LEN, eps_eff), (50, 75))
    @info "lossy parallel plates" S expected
    @test S[1, 2] ≈ S[2, 1] rtol = 1.0e-8
    @test passive(S) && maximum(eigvals(Hermitian(S' * S))) < 0.9
    @test S ≈ expected atol = 5.0e-3
end

@testset "lumped port inside the mesh" begin
    # Port 2 on the plane z = L inside the line, listed from the cells on both sides; beyond it an open stub
    # of length d (the natural condition at z = L + d is a PMC: an open circuit) in parallel with its load.
    len, d, hz = PLATE_LEN, 6.0, 1.0
    grid = generate_grid(Tetrahedron, (2, 2, round(Int, (len + d) / hz)), Vec(0.0, 0.0, 0.0), Vec(PLATE_W, PLATE_H, len + d))
    plane = FacetIndex[]
    for cell in 1:getncells(grid), (k, facet) in pairs(FiniteElementMethod._TET_FACET_NODES)
        x = getcoordinates(grid, cell)
        all(i -> x[i][3] ≈ len, facet) && push!(plane, FacetIndex(cell, k))
    end
    addfacetset!(grid, "gap", plane)
    ports = [LumpedPort("bottom"; direction = (0, 1, 0)), LumpedPort("gap"; direction = (0, 1, 0))]
    model = MaxwellModel(grid; pec = ["front", "back"], ports, length_scale = 1.0e-3)
    gap = model.ports[2]
    @test length(plane) == 2 * 8  # 2 × 2 squares of 2 triangles, each from both sides
    @test gap.length ≈ PLATE_H && gap.width ≈ PLATE_W && abs(gap.normal[3]) ≈ 1
    @test length(FiniteElementMethod._unique_facets(grid, plane)) == 8
    # The same sheet listed from either side is one sheet: two ports on it overlap.
    below = [f for f in plane if sum(getcoordinates(grid, f[1]))[3] / 4 < len]
    addfacetset!(grid, "gap_below", below)
    addfacetset!(grid, "gap_above", setdiff(plane, below))
    @test_throws "a facet can carry at most one absorbing or port condition" MaxwellModel(
        grid; pec = ["front", "back"], length_scale = 1.0e-3,
        ports = [LumpedPort("gap_below"; direction = (0, 1, 0)), LumpedPort("gap_above"; direction = (0, 1, 0))]
    )
    # One listing and both sides are the same sheet: the same dofs and operator.
    one_side, both_sides = map(("gap_below", "gap")) do name
        MaxwellModel(grid; pec = ["front", "back"], ports = [LumpedPort(name; direction = (0, 1, 0))], length_scale = 1.0e-3)
    end
    @test one_side.ports[1].dofs == both_sides.ports[1].dofs
    @test allunique(both_sides.ports[1].dofs)
    @test maxwell_operator(one_side, F3) ≈ maxwell_operator(both_sides, F3) rtol = 1.0e-12
    # A PEC facet on the sheet, listed from either side, would short the gap.
    @test_throws "would short the gap" MaxwellModel(
        grid; pec = ["gap_above"], length_scale = 1.0e-3, ports = [LumpedPort("gap_below"; direction = (0, 1, 0))]
    )
    S = lumped_S(model, F3)
    Zc = ETA0 * PLATE_H / PLATE_W
    Ystub = im * tan(F3 / FiniteElementMethod.C0 * d * 1.0e-3) / Zc
    expected = abcd_to_s(line_abcd(F3, len) * [1 0; Ystub 1], (50, 50))
    @info "interior lumped port with an open stub" S expected
    @test S[1, 2] ≈ S[2, 1] rtol = 1.0e-8
    @test S ≈ expected atol = 3.0e-3
end

@testset "mixed wave and lumped ports in one sweep" begin
    # WR-90, 30 mm long: the TE10 wave port at z = 0, a lumped port across the guide (along y) at z = L.
    a, b, len = 22.86, 10.16, 30.0
    grid = generate_grid(Tetrahedron, (8, 4, 15), Vec(0.0, 0.0, 0.0), Vec(a, b, len))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), LumpedPort("top"; direction = (0, 1, 0), Z0 = 100.0)]
    model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, length_scale = 1.0e-3)
    @test map(typeof, model.ports) == [FiniteElementMethod.WavePortData, FiniteElementMethod.LumpedPortData]
    ωs = 2π .* [9.0e9, 10.0e9, 11.0e9]
    calls = Symbol[]
    function counting(A, B, cache)
        push!(calls, cache === nothing ? :lu : :refactor)
        return FiniteElementMethod.umfpack_solver(A, B, cache)
    end
    sweep = solve_sweep(model, ωs; fields = true, solver = counting)
    @test calls == [:lu, :refactor, :refactor]
    for (k, ω) in pairs(ωs)
        S = sweep.S[:, :, k]
        @info "WR-90 wave port to lumped port" ω / 2π S abs2(S[1, 1]) + abs2(S[2, 1])
        # Reciprocity holds only if both kinds of port are normalised to the same power waves.
        @test S[1, 2] ≈ S[2, 1] rtol = 1.0e-8
        @test passive(S)
        @test abs2(S[1, 1]) + abs2(S[2, 1]) ≈ 1 atol = 1.0e-2
        # Every column from the one factorisation equals an independent solve.
        A = maxwell_operator(model, ω)
        B = FiniteElementMethod.port_excitations(model, ω)
        for j in axes(B, 2)
            bj = B[:, j]
            Aj = copy(A)
            apply!(Aj, bj, model.ch)
            @test Aj \ bj ≈ sweep.fields[k][:, j] rtol = 1.0e-10
        end
    end
    # At a subnormal ω the mixed normalisation must not underflow: with zero fields S = -I.
    U = zeros(ComplexF64, ndofs(model.dh), 2)
    @test FiniteElementMethod.s_parameters(model, 1.0e-320, U) ≈ -I
    @test_throws "not a lumped port" FiniteElementMethod.z_parameters(model, sweep.S[:, :, 1])
    @test_throws "not a wave port" FiniteElementMethod.propagation_constant(model, 2, ωs[1])
end

@testset "extraction matches the SI amplitude ratios" begin
    a, b, len = 22.86, 10.16, 30.0
    grid = generate_grid(Tetrahedron, (4, 2, 6), Vec(0.0, 0.0, 0.0), Vec(a, b, len))
    addfacetset!(
        grid, "gap", FacetIndex[
            FacetIndex(cell, k) for cell in 1:getncells(grid) for (k, facet) in pairs(FiniteElementMethod._TET_FACET_NODES)
                if all(i -> getcoordinates(grid, cell)[i][3] ≈ len / 2, facet)
        ]
    )
    d = 5.0
    ports = [
        WavePort("bottom"; a_direction = (1, 0, 0), deembed = d), LumpedPort("top"; direction = (0, 1, 0), Z0 = 100.0),
        LumpedPort("gap"; direction = (0, 1, 0), Z0 = 30.0),
    ]
    L = 1.0e-3
    model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, length_scale = L)
    ω = 2π * 10.0e9
    U = ComplexF64[cis(0.7n * j) for n in 1:ndofs(model.dh), j in 1:3]
    wave = model.ports[1]
    β = FiniteElementMethod.propagation_constant(model, 1, ω)
    P, Z = wave.norm, ω * model.mu0 * wave.mu_r / β
    incident = [L * sqrt(P / Z) * exp(-im * β * L * d), sqrt(100.0) / 2, sqrt(30.0) / 2]
    function outgoing(i, j)
        i == 1 && return (sum(wave.profile .* U[:, j]) / P - (i == j)) * L * sqrt(P / Z) * exp(im * β * L * d)
        Z0 = model.ports[i].port.Z0
        return (2 * FiniteElementMethod.port_voltage(model, i, U[:, j]) - Z0 * (i == j)) / (2 * sqrt(Z0))
    end
    @test FiniteElementMethod.s_parameters(model, ω, U) ≈ [outgoing(i, j) / incident[j] for i in 1:3, j in 1:3] rtol = 1.0e-12
end

# A line with a 0.610 mm square cross-section on the integer frame (2, -1, 2), (2, 2, -1), (-1, 2, 2), in metres.
# Node coordinates are multiples of 2⁻²⁴ below 2²⁰, so translating by integers is exact.
function rotated_line(origin)
    grid = generate_grid(Tetrahedron, (2, 2, 4), Vec(0.0, 0.0, 0.0), Vec(2.0, 2.0, 4.0))
    ex, ey, ez = Vec(2.0, -1.0, 2.0), Vec(2.0, 2.0, -1.0), Vec(-1.0, 2.0, 2.0)
    s = 1706 * 2.0^-24
    transform_coordinates!(grid, x -> origin + s * (round(x[1]) * ex + round(x[2]) * ey + round(x[3]) * ez))
    ports = [LumpedPort("bottom"; direction = ey), LumpedPort("top"; direction = ey)]
    return MaxwellModel(grid; pec = ["front", "back"], ports)
end

@testset "a translated rotated sheet keeps its geometry" begin
    here = rotated_line(Vec(0.0, 0.0, 0.0))
    there = rotated_line(Vec(512345.0, 0.0, 723456.0))
    for (a, b) in zip(here.ports, there.ports)
        @test a.length ≈ 6 * 1706 * 2.0^-24 rtol = 1.0e-14
        @test a.width ≈ 6 * 1706 * 2.0^-24 rtol = 1.0e-14
        @test b.length ≈ a.length rtol = 1.0e-14
        @test b.width ≈ a.width rtol = 1.0e-14
    end
    ω = 2π * 10.0e9
    S = lumped_S(here, ω)
    @test abs(S[2, 1]) > 0.1
    @test lumped_S(there, ω) ≈ S atol = 1.0e-12
end

@static if VERSION >= v"1.11.0-DEV.469"
    @testset "documented lumped-port names are public" begin
        for name in (:LumpedPort, :LumpedPortData, :port_voltage, :port_current, :z_parameters)
            @test Base.ispublic(FiniteElementMethod, name)
        end
    end
end

@testset "the port profile takes only the tangential trace" begin
    # One unit sheet under cells of height h: its edge traces, so its profile, do not depend on h or on an accepted
    # tilt of the direction out of the plane.
    sheet(h, tilt) = MaxwellModel(
        generate_grid(Tetrahedron, (1, 1, 1), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, h));
        ports = [LumpedPort("bottom"; direction = (0, 1, tilt))], eps0 = 1.0, mu0 = 1.0
    )
    control = sheet(1.0, 0.0)
    g = control.ports[1].profile
    U = ones(ComplexF64, ndofs(control.dh), 1)
    for h in (1.0e-5, 1.0e-9), tilt in (0.0, 5.0e-9)
        model = sheet(h, tilt)
        @test model.ports[1].profile ≈ g rtol = 1.0e-12
        @test model.ports[1].block ≈ control.ports[1].block rtol = 1.0e-12
        @test FiniteElementMethod.port_excitations(model, 3.0) ≈ FiniteElementMethod.port_excitations(control, 3.0) rtol = 1.0e-12
        @test FiniteElementMethod.port_voltage(model, 1, vec(U)) ≈ FiniteElementMethod.port_voltage(control, 1, vec(U)) rtol = 1.0e-12
        @test FiniteElementMethod.s_parameters(model, 3.0, U) ≈ FiniteElementMethod.s_parameters(control, 3.0, U) rtol = 1.0e-12
    end
end

@testset "lumped port arguments" begin
    grid = generate_grid(Tetrahedron, (2, 2, 2))
    # The reference impedance of a power wave is finite and positive, through either constructor.
    for Z0 in (0, -50.0, Inf, -Inf, NaN)
        @test_throws "positive and finite" LumpedPort("bottom"; direction = (0, 1, 0), Z0)
        @test_throws ArgumentError LumpedPort("bottom", Vec(0.0, 1.0, 0.0), Z0)
    end
    @test LumpedPort("bottom", Vec(0.0, 1.0, 0.0), 75).Z0 === 75.0
    @test all(isfinite, lumped_S(plates(4.0), F3))
    @test_throws "not in the port plane" MaxwellModel(grid; ports = [LumpedPort("bottom"; direction = (0, 0, 1))])
    @test_throws "not a rectangle" MaxwellModel(grid; ports = [LumpedPort("bottom"; direction = (1, 1, 0))])
    # Parallel normals and a matching projected area, but two halves at different heights.
    split = generate_grid(Tetrahedron, (2, 1, 1))
    halves = [
        [f for f in getfacetset(split, "bottom") if all(x -> x[1] <= 0, getcoordinates(split, f[1])[collect(FiniteElementMethod._TET_FACET_NODES[f[2]])])];
        [f for f in getfacetset(split, "top") if all(x -> x[1] >= 0, getcoordinates(split, f[1])[collect(FiniteElementMethod._TET_FACET_NODES[f[2]])])]
    ]
    addfacetset!(split, "steps", halves)
    @test_throws "not planar" MaxwellModel(split; ports = [LumpedPort("steps"; direction = (0, 1, 0))])
    @test_throws "no facet set" MaxwellModel(grid; ports = [LumpedPort("nope"; direction = (0, 1, 0))])
    # Lumped ports widen the pattern; every block and further term shares it.
    model = MaxwellModel(grid; ports = [LumpedPort("bottom"; direction = (0, 1, 0))])
    @test nnz(model.blocks.curlcurl) > nnz(allocate_matrix(model.dh))
    @test model.ports[1].block.colptr == model.blocks.sigma.colptr
    @test FiniteElementMethod.tangential_mass(model, ["top"]).colptr == model.blocks.curlcurl.colptr
end

@testset "sweep fields survive a solver that reuses its output buffer" begin
    model = plates(5.0)
    ωs = 2π .* [2.0e9, 3.0e9]
    function buffer_reusing_solver(A, B, cache)
        U = cache === nothing ? similar(B) : cache
        copyto!(U, lu(A) \ B)
        return U, U
    end
    sweep = solve_sweep(model, ωs; fields = true, solver = buffer_reusing_solver)
    @test sweep.fields[1] !== sweep.fields[2]
    for (k, ω) in pairs(ωs)
        A = maxwell_operator(model, ω)
        Ferrite.apply!(A, model.ch)
        B = FiniteElementMethod.port_excitations(model, ω)
        B[model.ch.prescribed_dofs, :] .= 0
        @test norm(A * sweep.fields[k] - B) / norm(B) < 1.0e-8
    end
end

@testset "zero frequency is rejected for lumped ports" begin
    model = plates(4.0)
    @test_throws "no static" solve_sweep(model, [F3, 0.0])
    @test_throws "ω = 0 is not supported for lumped port" FiniteElementMethod.port_excitations(model, 0.0)
    @test_throws "ω = 0 is not supported for lumped port" FiniteElementMethod.s_parameters(model, 0.0, zeros(ComplexF64, ndofs(model.dh), 2))
end

@testset "lumped ports need finite positive frequencies" begin
    # A passive lossy fill: its εr = ε' - iε'' holds for ω > 0, so a negative ω would give gain.
    model = plates(4.0; materials = Dict("fill" => MaxwellMaterial(; eps_r = 2.2 - 0.3im)))
    U = zeros(ComplexF64, ndofs(model.dh), 2)
    calls = Ref(0)
    counting(A, B, cache) = (calls[] += 1; FiniteElementMethod.umfpack_solver(A, B, cache))
    for ω in (-F3, NaN, Inf, -Inf)
        @test_throws "finite positive frequencies" solve_sweep(model, [F3, ω]; solver = counting)
    end
    @test calls[] == 0
    @test_throws "is negative" FiniteElementMethod.port_excitations(model, -F3)
    @test_throws "is negative" FiniteElementMethod.s_parameters(model, -F3, U)
    for ω in (NaN, Inf, -Inf)
        @test_throws "finite positive frequencies" FiniteElementMethod.port_excitations(model, ω)
        @test_throws "finite positive frequencies" FiniteElementMethod.s_parameters(model, ω, U)
    end
    @test passive(lumped_S(model, F3))
end

@testset "mixed ports promote the frequency like the operator" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), LumpedPort("top"; direction = (0, 1, 0))]
    model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, eps0 = 1.0, mu0 = 1.0)
    ω = Float16(300)  # ω^2 overflows in Float16
    @test FiniteElementMethod.port_excitations(model, ω) == FiniteElementMethod.port_excitations(model, 300.0)
    U = ones(ComplexF64, ndofs(model.dh), 2)
    @test FiniteElementMethod.s_parameters(model, ω, U) == FiniteElementMethod.s_parameters(model, 300.0, U)
    @test solve_sweep(model, [ω]).S == solve_sweep(model, [300.0]).S
end
