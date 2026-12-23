# WR-90 waveguide checks of the TE10 wave ports, the first-order absorbing boundary and the frequency sweep,
# against closed forms (exp(+iωt), ports at z = 0 and z = L, broad wall along x).
using FiniteElementMethod, Ferrite, SparseArrays, LinearAlgebra, Test

const WR90_A, WR90_B = 22.86, 10.16  # mm
const F10 = 2π * 10.0e9
const BETA10 = 158.2383  # rad/m, TE10 at 10 GHz
const K010 = F10 / FiniteElementMethod.C0

# A WR-90 section of length `len` mm with cells of about `h` mm; the bottom face z = 0 is a wave port, the top
# face a wave port too unless `top` names another termination.
function wr90(h, len; top = :port, kwargs...)
    n = ceil.(Int, (WR90_A, WR90_B, len) ./ h)
    grid = generate_grid(Tetrahedron, Tuple(n), Vec(0.0, 0.0, 0.0), Vec(WR90_A, WR90_B, float(len)))
    walls = ["left", "right", "front", "back"]
    ports = [WavePort("bottom"; a_direction = (1, 0, 0), kwargs...)]
    top === :port && push!(ports, WavePort("top"; a_direction = (1, 0, 0), kwargs...))
    return MaxwellModel(
        grid; pec = top === :pec ? [walls; "top"] : walls, absorbing = top === :abc ? ["top"] : String[],
        ports, length_scale = 1.0e-3,
    )
end

phase_deg(z) = rad2deg(angle(z))
wrap_deg(x) = mod(x + 180, 360) - 180

@testset "facet blocks share the cell pattern" begin
    model = wr90(5.0, 10.0)
    B = FiniteElementMethod.tangential_mass(model, ["bottom", "top"])
    @test B.colptr == model.blocks.curlcurl.colptr && rowvals(B) == rowvals(model.blocks.curlcurl)
    @test issymmetric(B)
    # Each port block is the tangential mass of its own face.
    @test model.ports[1].block + model.ports[2].block ≈ B
    # The norm of the projected mode approaches ∮ e⋅e = ab/2 from below.
    port = model.ports[1]
    @test port.a ≈ WR90_A && port.b ≈ WR90_B && port.normal ≈ Vec(0.0, 0.0, -1.0)
    @test 0.97 * WR90_A * WR90_B / 2 < port.norm < WR90_A * WR90_B / 2
end

@testset "TE10 mode constants" begin
    model = wr90(5.0, 10.0)
    @test FiniteElementMethod.cutoff_frequency(model, 1) ≈ 6.5571e9 rtol = 1.0e-4
    @test FiniteElementMethod.propagation_constant(model, 1, F10) ≈ BETA10 rtol = 1.0e-5
    # Below cutoff the mode decays away from the port: β = -iα.
    β5 = FiniteElementMethod.propagation_constant(model, 2, 2π * 5.0e9)
    @test real(β5) == 0 && imag(β5) ≈ -sqrt((π / 22.86e-3)^2 - (2π * 5.0e9 / FiniteElementMethod.C0)^2)
    @test_throws "not in the port plane" wr90(5.0, 10.0; a_direction = (0, 0, 1))
    @test_throws "not a planar rectangle" MaxwellModel(
        generate_grid(Tetrahedron, (2, 2, 2)); ports = [WavePort("bottom"; a_direction = (1, 1, 0))]
    )
    @test_throws "no facet set" MaxwellModel(generate_grid(Tetrahedron, (2, 2, 2)); absorbing = ["nope"])
end

@testset "empty WR-90 guide, two ports" begin
    len = 50.0
    for (h, tol_deg) in ((2.0, 2.0), (1.5, 1.0))
        model = wr90(h, len)
        S = solve_sweep(model, [F10]).S[:, :, 1]
        err = wrap_deg(phase_deg(S[2, 1]) - wrap_deg(-rad2deg(BETA10 * len * 1.0e-3)))
        @info "WR-90 straight guide" h ndofs(model.dh) S[1, 1] abs(S[2, 1]) phase_deg(S[2, 1]) err
        @test abs(S[1, 1]) < 0.05 && abs(S[2, 2]) < 0.05
        @test abs(S[2, 1]) ≈ 1 atol = 0.01
        @test abs(err) < tol_deg
        @test S[1, 2] ≈ S[2, 1] rtol = 1.0e-8
        @test abs2(S[1, 1]) + abs2(S[2, 1]) ≈ 1 atol = 1.0e-3
    end
    # De-embedding both reference planes to the middle of the guide leaves no transmission phase.
    model = wr90(2.0, len; deembed = len / 2)
    S = solve_sweep(model, [F10]).S[:, :, 1]
    @test abs(S[2, 1] - 1) < 0.05
end

@testset "exactly at cutoff the wave impedance is infinite: a clear error, not NaN" begin
    # With eps0 = mu0 = 1 and unit scale, ω = kc is exactly the cutoff and β is exactly zero.
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    model = MaxwellModel(
        grid; pec = ["left", "right", "front", "back"], eps0 = 1.0, mu0 = 1.0,
        ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))],
    )
    ωc = model.ports[1].kc
    @test FiniteElementMethod.propagation_constant(model, 1, ωc) == 0
    @test_throws "cutoff of wave port 1" solve_sweep(model, [ωc])
    @test_throws "cutoff of wave port 1" FiniteElementMethod.port_excitations(model, ωc)
    @test all(isfinite, solve_sweep(model, [ωc * (1 + 1.0e-6)]).S)
end

@testset "PEC covering part of a port face is rejected" begin
    n = (5, 3, 4)
    grid = generate_grid(Tetrahedron, n, Vec(0.0, 0.0, 0.0), Vec(WR90_A, WR90_B, 10.0))
    addfacetset!(grid, "patch", [first(Ferrite.getfacetset(grid, "bottom"))])
    walls = ["left", "right", "front", "back"]
    @test_throws "part of the face of port" MaxwellModel(
        grid; pec = [walls; "patch"], ports = [WavePort("bottom"; a_direction = (1, 0, 0))], length_scale = 1.0e-3
    )
end

@testset "evanescent TE10 below cutoff" begin
    len = 10.0
    model = wr90(2.0, len)
    ω = 2π * 5.0e9
    α = -imag(FiniteElementMethod.propagation_constant(model, 1, ω))
    S = solve_sweep(model, [ω]).S[:, :, 1]
    @info "WR-90 below cutoff" S exp(-α * len * 1.0e-3)
    @test S[2, 1] ≈ exp(-α * len * 1.0e-3) rtol = 0.03
    @test abs(S[1, 1]) < 0.03
end

@testset "absorbing boundary terminating a guide" begin
    len = 30.0
    model = wr90(2.0, len; top = :abc)
    S11 = only(solve_sweep(model, [F10]).S)
    Γ = (BETA10 - K010) / (BETA10 + K010)
    expected = Γ * exp(-2im * BETA10 * len * 1.0e-3)
    @info "WR-90 with ABC" S11 abs(S11) Γ expected wrap_deg(phase_deg(S11) - phase_deg(expected))
    @test Γ ≈ -0.1396 atol = 1.0e-4
    @test abs(S11) ≈ abs(Γ) rtol = 0.03
    @test abs(wrap_deg(phase_deg(S11) - phase_deg(expected))) < 3
    # A PEC short instead reflects everything: S11 = -exp(-2iβL).
    S11 = only(solve_sweep(wr90(2.0, len; top = :pec), [F10]).S)
    @test abs(S11) ≈ 1 atol = 1.0e-3
    @test abs(wrap_deg(phase_deg(S11) - phase_deg(-exp(-2im * BETA10 * len * 1.0e-3)))) < 3
end

@testset "sweep equals single-frequency solves" begin
    model = wr90(3.0, 30.0)
    ωs = 2π .* [8.0e9, 10.0e9, 12.0e9]
    calls = Symbol[]
    function counting(A, B, cache)
        push!(calls, cache === nothing ? :lu : :refactor)
        return FiniteElementMethod.umfpack_solver(A, B, cache)
    end
    sweep = solve_sweep(model, ωs; fields = true, solver = counting)
    @test calls == [:lu, :refactor, :refactor]
    @test size(sweep.S) == (2, 2, 3) && length(sweep.fields) == 3
    @test solve_sweep(model, ωs).fields === nothing
    for (k, ω) in pairs(ωs)
        # An independent solve: a fresh operator, constraints and factorisation.
        A = maxwell_operator(model, ω)
        B = FiniteElementMethod.port_excitations(model, ω)
        for j in axes(B, 2)
            b = B[:, j]
            Aj = copy(A)
            apply!(Aj, b, model.ch)
            @test Aj \ b ≈ sweep.fields[k][:, j] rtol = 1.0e-10
        end
        @test solve_sweep(model, [ω]).S[:, :, 1] ≈ sweep.S[:, :, k] rtol = 1.0e-10
    end
    # The driven field is the TE10 mode, E_y ∝ sin(πx/a).
    sol = MaxwellSolution(model, ωs[2], sweep.fields[2][:, 1])
    E = field_values(sol, [Vec(WR90_A / 2, WR90_B / 2, 0.0), Vec(WR90_A / 8, WR90_B / 2, 0.0)]).E
    @test abs(E[1][2]) ≈ abs(1 + sweep.S[1, 1, 2]) rtol = 0.05  # incident plus reflected at the port face
    @test abs(E[2][2]) / abs(E[1][2]) ≈ sin(π / 8) rtol = 0.1
    @test_throws "no wave ports" solve_sweep(MaxwellModel(generate_grid(Tetrahedron, (1, 1, 1))), [1.0])
end

@testset "port rim must be PEC" begin
    grid = generate_grid(Tetrahedron, (4, 2, 4), Vec(0.0, 0.0, 0.0), Vec(WR90_A, WR90_B, 20.0))
    @test_throws "is not PEC" MaxwellModel(grid; ports = [WavePort("bottom"; a_direction = (1, 0, 0))])
    @test_throws "is not PEC" MaxwellModel(
        grid; pec = ["left", "right", "front"], ports = [WavePort("bottom"; a_direction = (1, 0, 0))]
    )
    @test_throws "cannot also be in `pec`" MaxwellModel(
        generate_grid(Tetrahedron, (2, 2, 2)); pec = ["left", "right", "front", "back", "bottom"],
        ports = [WavePort("bottom"; a_direction = (1, 0, 0))]
    )
end

# Transmission-line answer for a vacuum guide (port at z = 0) with a lossy filling over the last `len2` mm and
# the ABC of admittance `y_abc` (k0 sqrt(εc) for the correct ABC) at its end; E-field admittances scale with β.
function lossy_abc_s11(len1, len2, εc, y_abc = K010 * sqrt(εc))
    β2 = sqrt(complex(K010^2 * εc - (π / (WR90_A * 1.0e-3))^2))
    β2 = imag(β2) > 0 ? -β2 : β2
    Γ2 = (β2 - y_abc) / (β2 + y_abc) * exp(-2im * β2 * len2 * 1.0e-3)
    y = β2 * (1 - Γ2) / (1 + Γ2)
    return (BETA10 - y) / (BETA10 + y) * exp(-2im * BETA10 * len1 * 1.0e-3)
end

@testset "absorbing boundary on a conducting material" begin
    len1, len2, σ = 20.0, 10.0, 0.2
    εc = 1 - im * σ / (F10 * FiniteElementMethod.EPS0)
    grid = generate_grid(Tetrahedron, (12, 6, 15), Vec(0.0, 0.0, 0.0), Vec(WR90_A, WR90_B, len1 + len2))
    addcellset!(grid, "lossy", x -> x[3] >= len1 - 1.0e-9)
    model = MaxwellModel(
        grid; materials = Dict("lossy" => MaxwellMaterial(; sigma = σ)), pec = ["left", "right", "front", "back"],
        absorbing = ["top"], ports = [WavePort("bottom"; a_direction = (1, 0, 0))], length_scale = 1.0e-3,
    )
    S11 = only(solve_sweep(model, [F10]).S)
    expected = lossy_abc_s11(len1, len2, εc)
    ignoring_σ = lossy_abc_s11(len1, len2, εc, K010)  # an ABC blind to the conductivity of its cells
    @info "WR-90 ABC on a conducting load" εc S11 expected abs(S11 - expected) abs(ignoring_σ - expected)
    @test abs(S11 - expected) < 0.01
    @test abs(ignoring_σ - expected) > 0.03
end

@testset "sweep keeps an independent field per frequency, even from a solver that reuses its output" begin
    model = wr90(5.0, 10.0)
    ωs = F10 .* [0.9, 1.1]
    reused = Matrix{ComplexF64}(undef, 0, 0)
    function one_buffer_solver(A, B, cache)
        U, cache = FiniteElementMethod.umfpack_solver(A, B, cache)
        size(reused) == size(U) || (reused = similar(U))
        copyto!(reused, U)
        return reused, cache
    end
    sweep = solve_sweep(model, ωs; fields = true, solver = one_buffer_solver)
    fresh = [solve_sweep(model, [ω]; fields = true).fields[1] for ω in ωs]
    @test sweep.fields[1] !== sweep.fields[2]
    @test sweep.fields[1] ≈ fresh[1] && sweep.fields[2] ≈ fresh[2]
end

@testset "an empty frequency vector gives an empty sweep" begin
    sweep = solve_sweep(wr90(5.0, 10.0), Float64[]; fields = true)
    @test isempty(sweep.omegas) && size(sweep.S) == (2, 2, 0) && isempty(sweep.fields)
end

@testset "the absorbing operator is finite at ω = 0" begin
    grid = generate_grid(Tetrahedron, (1, 1, 1))
    addcellset!(grid, "all", x -> true)
    for material in (MaxwellMaterial(), MaxwellMaterial(; sigma = 0.5))
        m = MaxwellModel(grid; absorbing = ["top"], materials = Dict("all" => material), eps0 = 1.0, mu0 = 1.0)
        @test all(isfinite, maxwell_operator(m, 0.0).nzval)
    end
end

@testset "lossy port materials are rejected" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    addcellset!(grid, "lossy", x -> x[3] >= 0.0)
    walls = ["left", "right", "front", "back"]
    @test_throws "lossy" MaxwellModel(
        grid; pec = walls, eps0 = 1.0, mu0 = 1.0, materials = Dict("lossy" => MaxwellMaterial(; eps_r = 1 - 2im)),
        ports = [WavePort("bottom"; a_direction = (1, 0, 0))]
    )
end

@testset "a facet cannot carry two absorbing or wave port conditions" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    addfacetset!(grid, "bottom_alias", x -> x[3] ≈ 0.0)
    walls = ["left", "right", "front", "back"]
    for name in ("bottom", "bottom_alias")
        @test_throws "share facets" MaxwellModel(
            grid; pec = walls, eps0 = 1.0, mu0 = 1.0, absorbing = [name],
            ports = [WavePort("bottom"; a_direction = (1, 0, 0))]
        )
    end
    @test_throws "share facets" MaxwellModel(
        grid; pec = walls, eps0 = 1.0, mu0 = 1.0,
        ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("bottom_alias"; a_direction = (1, 0, 0))]
    )
end

@testset "one-pass port iterators are materialised once" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))]
    walls = ["left", "right", "front", "back"]
    model = MaxwellModel(grid; pec = walls, ports = Iterators.Stateful(ports), eps0 = 1.0, mu0 = 1.0)
    @test length(model.ports) == 2
end

@testset "axial power of the incident mode: propagating ports carry it, evanescent ones do not" begin
    # Normalised guide with broad dimension a = 2, cutoff ω = π/2; the incident mode of unit amplitude is the
    # L² projection of the TE10 mode onto the discrete traces, with H = β/(ωμ) n × E.
    grid = generate_grid(Tetrahedron, (4, 2, 4), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))]
    model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, eps0 = 1.0, mu0 = 1.0)
    data = first(model.ports)
    face = setdiff(findall(!iszero, diag(data.block)), model.ch.prescribed_dofs)
    c = Matrix(data.block[face, face]) \ data.profile[face]
    @test dot(data.profile[face], c) ≈ data.norm
    flux(ω) = real(FiniteElementMethod.propagation_constant(model, 1, ω)) / ω / 2 * real(dot(c, data.block[face, face] * c))
    wave_power(ω) = data.norm * abs(FiniteElementMethod.propagation_constant(model, 1, ω)) / ω / 2  # |a|²/2
    @test flux(2.0) ≈ wave_power(2.0) rtol = 1.0e-12
    @test flux(1.0) == 0
    @test wave_power(1.0) > 0.1
end

@testset "wave ports reject non-positive frequencies before any solve" begin
    model = wr90(5.0, 10.0)
    @test_throws "positive frequencies" solve_sweep(model, [2π * 10.0e9, -2π * 10.0e9])
    @test_throws "positive frequencies" solve_sweep(model, [-2.0])
    @test_throws "not supported for wave ports" FiniteElementMethod.port_excitations(model, -2.0)
end

@testset "the absorbing boundary of a lossless negative-permittivity material is outgoing" begin
    # eps_r = -1 at ω = 1: -E'' + E = 1, E'(0) = 0, E'(1) + E(1) = 0, so E(z) = 1 - exp(-1) cosh(z).
    grid = generate_grid(Tetrahedron, (4, 4, 8), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0))
    addcellset!(grid, "all", x -> true)
    midpoint(eps_r) = begin
        model = MaxwellModel(
            grid; materials = Dict("all" => MaxwellMaterial(; eps_r)), pec = ["front", "back"], absorbing = ["top"],
            eps0 = 1.0, mu0 = 1.0
        )
        sol = solve_driven(model, 1.0, x -> (0.0, 1.0im, 0.0))
        return field_values(sol, [Vec(0.5, 0.5, 0.5)]).E[1][2]
    end
    exact = 1 - exp(-1) * cosh(0.5)
    @test midpoint(-1.0) ≈ exact atol = 0.015  # the discretisation error; the incoming branch gives -2.08
    @test midpoint(-1.0 - 1.0e-12im) ≈ exact atol = 0.015
    @test midpoint(-1.0) ≈ midpoint(-1.0 - 1.0e-12im) atol = 1.0e-6
end

@testset "the absorbing operator is conjugate symmetric in ω" begin
    grid = generate_grid(Tetrahedron, (2, 2, 2))
    addcellset!(grid, "all", x -> true)
    for material in (MaxwellMaterial(), MaxwellMaterial(; eps_r = -1.0), MaxwellMaterial(; mu_r = -1.0), MaxwellMaterial(; eps_r = -1.0, mu_r = -1.0), MaxwellMaterial(; eps_r = 2.0, mu_r = 1.5, sigma = 0.3))
        model = MaxwellModel(grid; materials = Dict("all" => material), pec = ["front", "back"], absorbing = ["top"], eps0 = 1.0, mu0 = 1.0)
        @test maxwell_operator(model, -1.3).nzval ≈ conj.(maxwell_operator(model, 1.3).nzval)
    end
end

@testset "the lossless absorbing admittance is the lossy-side limit for every sign of eps_r, mu_r and ω" begin
    admittance(eps_r, mu_r, ω, σ) = FiniteElementMethod._admittance(eps_r - im * σ / ω, mu_r, ω)
    for (eps_r, mu_r, ω) in ((1.0, -1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, 1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0), (-1.0, -1.0, -1.0), (2.0, 1.5, 1.0), (2.0, 1.5, -1.0))
        y = admittance(eps_r, mu_r, ω, 0.0)
        @test y ≈ admittance(eps_r, mu_r, ω, 1.0e-12) atol = 1.0e-9
        @test real(y) >= 0  # passive: the exterior wave carries power outwards or decays
        @test y ≈ conj(admittance(eps_r, mu_r, -ω, 0.0))
    end
    # eps_r = 1, mu_r = -1: -E'' / mu_r - E = E'' - E = 1, E'(0) = 0 and the decaying exterior E'(1) = -E(1) give
    # E(z) = -1 + exp(-1) cosh(z); the wrong sign would impose E'(1) = +E(1).
    grid = generate_grid(Tetrahedron, (4, 4, 8), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0))
    addcellset!(grid, "all", x -> true)
    model = MaxwellModel(
        grid; materials = Dict("all" => MaxwellMaterial(; mu_r = -1.0)), pec = ["front", "back"], absorbing = ["top"],
        eps0 = 1.0, mu0 = 1.0
    )
    sol = solve_driven(model, 1.0, x -> (0.0, 1.0im, 0.0))
    @test field_values(sol, [Vec(0.5, 0.5, 0.5)]).E[1][2] ≈ -1 + exp(-1) * cosh(0.5) atol = 0.015
end

@testset "wave-port operators reject non-positive frequencies like the sweeps" begin
    model = wr90(5.0, 10.0)
    @test_throws "negative frequencies" maxwell_operator(model, -2.0)
    @test_throws "negative frequencies" solve_driven(model, -2.0, x -> (0.0, 1.0, 0.0))
end

@testset "a wave port needs positive permittivity and permeability" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    addcellset!(grid, "fill", x -> true)
    walls = ["left", "right", "front", "back"]
    ports = [WavePort("bottom"; a_direction = (1, 0, 0))]
    build(eps_r, mu_r) = MaxwellModel(grid; materials = Dict("fill" => MaxwellMaterial(; eps_r, mu_r)), pec = walls, ports, eps0 = 1.0, mu0 = 1.0)
    for (eps_r, mu_r) in ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0))
        @test_throws "positive real permittivity and a positive permeability" build(eps_r, mu_r)
    end
    @test build(2.0, 1.5) isa MaxwellModel
end

@testset "a wave port conserves power in lossless single-mode structures" begin
    walls = ["left", "right", "front", "back"]
    ports = [WavePort(f; a_direction = (1, 0, 0)) for f in ("bottom", "top")]
    function power(grid, materials = Dict{String, MaxwellMaterial}())
        model = MaxwellModel(grid; materials, pec = walls, ports, eps0 = 1.0, mu0 = 1.0)
        S = solve_sweep(model, [2.0]).S[:, :, 1]  # only TE10 propagates at ω = 2
        @test S[1, 2] ≈ S[2, 1] atol = 1.0e-12
        return sum(abs2, S[:, 1])
    end
    # A taper from width 2 to 3.
    n = 2
    taper = generate_grid(Tetrahedron, (2n, n, n), Vec(0.0, 0.0, 0.0), Vec(2.0, 0.5, 0.5))
    for i in eachindex(taper.nodes)
        x = taper.nodes[i].x
        taper.nodes[i] = Node(Vec(x[1] * (1 + x[3]), x[2], x[3]))
    end
    @test power(taper) ≈ 1 atol = 1.0e-8
    # A dielectric insert in a guide.
    guide = generate_grid(Tetrahedron, (8, 4, 8), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    addcellset!(guide, "insert", x -> x[1] <= 1 && 0.25 <= x[3] <= 1.75)
    @test power(guide) ≈ 1 atol = 1.0e-8
    @test power(guide, Dict("insert" => MaxwellMaterial(; eps_r = 4.0))) ≈ 1 atol = 1.0e-8
    # A short inclusion next to the ports.
    short = generate_grid(Tetrahedron, (6, 3, 4), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 1.0))
    addcellset!(short, "load", x -> x[1] <= 1 + 1.0e-10 && 0.25 - 1.0e-10 <= x[3] <= 0.75 + 1.0e-10; all = true)
    @test power(short, Dict("load" => MaxwellMaterial(; eps_r = 9.0))) ≈ 1 atol = 1.0e-8
end

@testset "frequencies that are not finite are rejected before any solve" begin
    model = wr90(5.0, 10.0)
    for ω in (NaN, Inf, -Inf)
        @test_throws "finite positive frequencies" solve_sweep(model, [2π * 10.0e9, ω])
    end
end

@testset "wave ports promote the frequency like the operator" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))]
    model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, eps0 = 1.0, mu0 = 1.0)
    ω = Float16(300)  # ω^2 overflows in Float16
    @test FiniteElementMethod.propagation_constant(model, 1, ω) == FiniteElementMethod.propagation_constant(model, 1, 300.0)
    @test FiniteElementMethod.port_excitations(model, ω) == FiniteElementMethod.port_excitations(model, 300.0)
    U = ones(ComplexF64, ndofs(model.dh), 2)
    @test FiniteElementMethod.s_parameters(model, ω, U) == FiniteElementMethod.s_parameters(model, 300.0, U)
    @test solve_sweep(model, [ω]).S == solve_sweep(model, [300.0]).S
end

@testset "wave ports and absorbing sets must lie on the boundary" begin
    grid = generate_grid(Tetrahedron, (2, 1, 4), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    addfacetset!(grid, "mid", x -> x[3] ≈ 1.0)  # both facet indices of each interior triangle
    below(f) = sum(x -> x[3], getcoordinates(grid, f[1])) / 4 < 1
    addfacetset!(grid, "mid_below", Set(filter(below, collect(getfacetset(grid, "mid")))))
    walls = ["left", "right", "front", "back"]
    port(name) = WavePort(name; a_direction = (1, 0, 0))
    build(; kwargs...) = MaxwellModel(grid; pec = walls, eps0 = 1.0, mu0 = 1.0, kwargs...)
    for name in ("mid_below", "mid")
        @test_throws "facet set :$name is not on the boundary" build(ports = [port("bottom"), port(name)])
        @test_throws "facet set :$name is not on the boundary" build(ports = [port("bottom")], absorbing = [name])
    end
    @test build(ports = [port("bottom"), port("top")]) isa MaxwellModel
    @test build(ports = [port("bottom")], absorbing = ["top"]) isa MaxwellModel
end

@testset "a sweep keeps a nonzero PEC diagonal when every diagonal entry of A(ω) is zero" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))]
    model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, eps0 = 1.0, mu0 = 1.0)
    ω = 1.0  # below cutoff, where A is real
    A0 = maxwell_operator(model, ω)
    minus_diagonal = copy(model.blocks.curlcurl)
    nonzeros(minus_diagonal) .= 0
    foreach(i -> minus_diagonal[i, i] = -real(A0[i, i]), axes(A0, 1))
    FiniteElementMethod.add_term!(model, minus_diagonal, Returns(1.0 + 0.0im))
    @test all(iszero, diag(maxwell_operator(model, ω)))
    A = driven_problem(model, ω, x -> (0.0, 0.0, 0.0)).A  # the constrained matrix
    B = FiniteElementMethod.port_excitations(model, ω)
    B[model.ch.prescribed_dofs, :] .= 0
    U = Matrix(A) \ B
    sweep = solve_sweep(model, [ω]; fields = true)
    @test sweep.fields[1] ≈ U
    @test sweep.S[:, :, 1] ≈ FiniteElementMethod.s_parameters(model, ω, U)
end

@testset "the default polarisation of a rotated guide is the same at both ends" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 0.4, 1.0))
    # Rotated by 45° about x: the y and z components of the polarisation tie up to roundoff.
    for i in eachindex(grid.nodes)
        x = grid.nodes[i].x
        grid.nodes[i] = Node(Vec(x[1], x[2] + x[3], x[3] - x[2]))
    end
    function S(; kwargs...)
        ports = [WavePort(face; a_direction = (1, 0, 0), kwargs...) for face in ("bottom", "top")]
        model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, eps0 = 1.0, mu0 = 1.0)
        return solve_sweep(model, [2.0]).S
    end
    @test S() ≈ S(; e_direction = (0, 1, -1))
end

@testset "a sweep solves at the Float64 frequency it records" begin
    model = wr90(5.0, 10.0)
    ωc = model.ports[1].kc / sqrt(model.mu0 * model.eps0)
    ω = 1.2ωc
    @test solve_sweep(model, [big(ω) * (1 + big"1e-30")]).S == solve_sweep(model, [ω]).S
    # Above cutoff as a BigFloat, but at it once rounded.
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))]
    unit = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, eps0 = 1.0, mu0 = 1.0)
    @test_throws "cutoff of wave port 1" solve_sweep(unit, [big(unit.ports[1].kc) * (1 + big"1e-30")])
end

@testset "wave ports take a real frequency of any number type" begin
    model = wr90(5.0, 10.0)
    @test maxwell_operator(model, F10 + 0.0im) == maxwell_operator(model, F10)
    @test solve_sweep(model, [F10 + 0.0im]).S == solve_sweep(model, [F10]).S
    @test maxwell_operator(model, 1000.0 + 0.0im) == maxwell_operator(model, 1000.0)
    @test all(isfinite, nonzeros(maxwell_operator(model, 2.0 + 0.3im)))
    @test_throws "need a real frequency" solve_sweep(model, [F10 + 1.0im])
end

@testset "the outgoing branch of a wave port at complex frequencies" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    ports = [WavePort("bottom"; a_direction = (1, 0, 0))]
    walls = ["left", "right", "front", "back"]
    build(; kwargs...) = MaxwellModel(grid; pec = walls, eps0 = 1.0, mu0 = 1.0, kwargs...)
    model, bare = build(; ports), build()
    ωc = model.ports[1].kc  # π / 2, since c = 1
    # The port coefficient is iβ, and the volume operator has the same values on the wider pattern of the port.
    β(ω) = model.terms[end].coefficient(complex(ω)) / im
    A(ω) = maxwell_operator(model, ω)
    port(ω) = A(ω) - maxwell_operator(bare, ω)

    propagating(ω) = sqrt(complex(ω^2 - ωc^2))
    evanescent(ω) = -im * sqrt(complex(ωc^2 - ω^2))
    for ω in (0.5 + 0.3im, 0.5 - 0.3im, 0.3im, -0.3im)
        @test β(ω) ≈ evanescent(ω) && imag(β(ω)) < 0
    end
    for ω in (3.0 + 0.3im, 3.0 - 0.3im)
        @test β(ω) ≈ propagating(ω) && real(β(ω)) > 0 && sign(imag(β(ω))) == sign(imag(ω))
    end
    @test port(3.0 + 0.3im) ≈ im * propagating(3.0 + 0.3im) .* model.ports[1].coupling
    @test port(0.5 + 0.3im) ≈ im * evanescent(0.5 + 0.3im) .* model.ports[1].coupling
    # Continuous across the real axis, above and below cutoff.
    for ω in (0.5ωc, 1.5ωc), δ in (1.0e-9im, -1.0e-9im)
        @test A(ω + δ) ≈ A(ω) rtol = 1.0e-7
    end
    # A real system: A(-conj(ω)) = conj(A(ω)).
    for ω in (0.5 + 0.3im, 3.0 + 0.3im, 3.0 - 0.3im)
        @test A(-conj(ω)) ≈ conj(A(ω))
    end
    @test A(big(3.0) + big(0.3)im) ≈ A(3.0 + 0.3im)
    @test A(3 + 1im) == A(3.0 + 1.0im)
    for ω in (complex(2.0, NaN), complex(Inf, 1.0))
        @test_throws "finite frequency" A(ω)
    end
end

@testset "the cutoff guard allows for the roundoff of cutoff_frequency" begin
    model = wr90(5.0, 10.0)
    ω = 2π * FiniteElementMethod.cutoff_frequency(model, 1)
    @test_throws "cutoff of wave port 1" solve_sweep(model, [ω])
    @test_throws "cutoff of wave port 1" FiniteElementMethod.port_excitations(model, ω)
end

@testset "the absorbing admittance is a square root at complex frequencies" begin
    for (eps_r, mu_r) in ((-1.0, 1.0), (1.0, -1.0), (-4.0, 1.0)), ω in (1.0 + 1.0im, -1.0 + 1.0im, 1.0im)
        @test FiniteElementMethod._admittance(complex(eps_r), mu_r, ω)^2 ≈ eps_r / mu_r
    end
end

@testset "a facet cannot be both PEC and absorbing" begin
    grid = generate_grid(Tetrahedron, (2, 1, 2), Vec(0.0, 0.0, 0.0), Vec(2.0, 1.0, 2.0))
    addfacetset!(grid, "top_alias", x -> x[3] ≈ 2.0)
    for name in ("top", "top_alias")
        @test_throws "share facets" MaxwellModel(grid; pec = [name], absorbing = ["top"], eps0 = 1.0, mu0 = 1.0)
    end
end

@testset "a sweep flattens its frequencies and records the operator only with fields" begin
    model = wr90(5.0, 10.0)
    sweep = solve_sweep(model, [F10 1.1F10])
    @test sweep.omegas == [F10, 1.1F10]
    @test sweep.S == solve_sweep(model, [F10, 1.1F10]).S
    @test sweep.operator === nothing
    @test solve_sweep(model, Float64[]).operator === nothing
    @test solve_sweep(model, [F10]; fields = true).operator == model.terms
end

@testset "the tangential mass of a thin tetrahedron does not cancel" begin
    function diagonal(h)
        nodes = Node.([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, h)])
        grid = Grid([Tetrahedron((1, 2, 3, 4))], nodes)
        addfacetset!(grid, "base", x -> x[3] == 0)
        return diag(FiniteElementMethod.tangential_mass(MaxwellModel(grid), ["base"]))
    end
    @test count(>(0.1), diagonal(1.0)) == 3
    @test diagonal(1.0e-10) ≈ diagonal(1.0)
end

@testset "a port direction must be finite and nonzero" begin
    for a_direction in ((0, 0, 0), (Inf, 0, 0), (NaN, 0, 0))
        @test_throws "a_direction of port \"bottom\" must be finite and nonzero" wr90(5.0, 10.0; a_direction)
    end
end
