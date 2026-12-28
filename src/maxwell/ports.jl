# Boundary terms of a MaxwellModel: tangential facet mass blocks, the first-order absorbing boundary and
# rectangular-waveguide TE10 wave ports.

"""
    WavePort(facetset; a_direction, e_direction = nothing, deembed = 0.0)

A TE10 wave port of a rectangular waveguide on the planar boundary facet set `facetset` of a
[`MaxwellModel`](@ref). The port face must be the full guide cross-section, a rectangle with PEC on its rim,
filled with one ordinary passive material: positive real permittivity (`real(eps_r) > 0`, no imaginary part), positive
permeability (`mu_r > 0`) and zero conductivity. A complex `eps_r` (a lossy dielectric), a nonzero conductivity and a
non-positive `eps_r` or `mu_r` (a negative-index or double-negative filling, whose outward power does not follow
`β/μr`) are rejected.

`a_direction` is a vector along the broad wall (the side of length `a`); the mode is
`e = ê sin(π ξ / a)`, with `ξ` the distance from the edge of the rectangle along `a_direction` and `ê` the
in-plane unit vector perpendicular to it. By default `ê` is `n × â` with its sign chosen so that its largest
Cartesian component (the first of them, where several tie up to roundoff) is positive, which gives both ends of a
straight guide the same polarisation; pass
`e_direction` to fix it explicitly. `deembed` moves the reference plane of the port a distance (in mesh units)
from the port face into the device.

The port is a single-mode termination: the outgoing TE10 admittance acts on the TE10 amplitude of the trace only,
through the rank-one term `p pᵀ / norm` (see [`FiniteElementMethod.WavePortData`](@ref)), which couples all the dofs of
the port face. The rest of the trace, the evanescent higher modes, sees the natural (magnetic-wall) boundary at the port
plane: it is reflected, not absorbed, so a lossless single-mode structure with no `absorbing` boundary conserves power.
A discontinuity near the port then excites evanescent modes that the port does not terminate, and `S` depends on the
lead length unless at least about one decay length of uniform guide, `1 / sqrt(kc² - k²)` for the first evanescent mode
(`kc = 2π/a` for TE20, `π/b` for TE01, `k = ω sqrt(μ0 ε0 εr μr)`), separates the discontinuity from the port.

Above cutoff the wave coefficients are power waves: the incident mode carries real axial power, and a lossless structure
with only propagating ports and no `absorbing` boundary has a unitary `S`. Below cutoff (`β = -iα`) the mode is
evanescent and carries no real axial power, so the coefficients are generalized traveling-wave coefficients, normalised
the same way and supported, but without an individual incident or outgoing power; `S` is then not power conserving.
"""
struct WavePort
    facetset::String
    a_direction::Ferrite.Vec{3, Float64}
    e_direction::Union{Nothing, Ferrite.Vec{3, Float64}}
    deembed::Float64
end
function WavePort(facetset; a_direction, e_direction = nothing, deembed::Real = 0.0)
    e = e_direction === nothing ? nothing : Ferrite.Vec{3, Float64}(Tuple(e_direction))
    return WavePort(String(facetset), Ferrite.Vec{3, Float64}(Tuple(a_direction)), e, float(deembed))
end

"""
    WavePortData

A [`WavePort`](@ref) assembled on a [`MaxwellModel`](@ref), in `model.ports`. Fields: `port`, `block` (the
tangential mass `∮ (n × Nᵢ)⋅(n × Nⱼ) dS` of the port face), `profile` (`pᵢ = ∮ e⋅Nᵢ dS`), `norm`
(`pᵀ B⁻¹ p` over the unconstrained edge dofs of the face: `∮ e_h⋅e_h dS` of the L² projection `e_h` of the
mode onto the discrete tangential traces, so that a port-face field `c e_h` gives exactly `pᵀu / norm = c`),
`coupling` (the rank-one `p pᵀ / norm` on the face dofs, the port's boundary term: it acts on the TE10 amplitude
`pᵀu / norm` only), `normal` (outward), `a`, `b` (mesh units), `kc` (`π / (a L)`, rad/m),
`eps_r` and `mu_r` of the port material (lossless: complex `eps_r` is rejected).
"""
struct WavePortData
    port::WavePort
    block::SparseMatrixCSC{Float64, Int}
    coupling::SparseMatrixCSC{Float64, Int}
    profile::Vector{Float64}
    norm::Float64
    normal::Ferrite.Vec{3, Float64}
    a::Float64
    b::Float64
    kc::Float64
    eps_r::ComplexF64
    mu_r::Float64
end

function _check_facetset(grid, name)
    return haskey(grid.facetsets, name) ||
        throw(ArgumentError("no facet set $(repr(name)) in the grid; it has $(sort!(collect(keys(grid.facetsets))))"))
end

_facet_values() = Ferrite.FacetValues(Ferrite.FacetQuadratureRule{RefTetrahedron}(2), _NEDELEC)

# ∮ w (n × Nᵢ)⋅(n × Nⱼ) dS over the named facet sets, with a real weight per cell, on the pattern of `pattern`.
# Every edge dof of a facet belongs to the facet's cell, so the cell-based pattern holds every entry.
function _tangential_mass(dh, pattern, names, weight)
    block = copy(pattern)
    asm = Ferrite.start_assemble(block)
    fv = _facet_values()
    n = Ferrite.getnbasefunctions(fv)
    Be = zeros(n, n)
    for name in names, fc in Ferrite.FacetIterator(dh, Ferrite.getfacetset(dh.grid, name))
        Ferrite.reinit!(fv, fc)
        fill!(Be, 0.0)
        for q in 1:Ferrite.getnquadpoints(fv)
            nq = Ferrite.getnormal(fv, q)
            dS = Ferrite.getdetJdV(fv, q)
            for i in 1:n, j in 1:n
                Ni, Nj = Ferrite.shape_value(fv, q, i), Ferrite.shape_value(fv, q, j)
                # Not Ni⋅Nj - (nq⋅Ni)(nq⋅Nj), which cancels where the normal parts dwarf the traces (thin cells).
                Be[i, j] += dot(cross(nq, Ni), cross(nq, Nj)) * dS
            end
        end
        Ferrite.assemble!(asm, Ferrite.celldofs(fc), Be .*= weight(Ferrite.cellid(fc)))
    end
    return block
end

"""
    tangential_mass(model::MaxwellModel, facetsets; weight = cell -> 1.0)

The real block `∮ w (n × Nᵢ)⋅(n × Nⱼ) dS` over the named facet sets of `model.grid` (in mesh units), with the
weight `w = weight(cellid)` of the cell each facet belongs to, on the sparsity pattern of `model.blocks`, ready
for [`FiniteElementMethod.add_term!`](@ref).
"""
function tangential_mass(model, facetsets; weight = Returns(1.0))
    names = String.(collect(facetsets))
    foreach(name -> _check_facetset(model.grid, name), names)
    return _tangential_mass(model.dh, model.blocks.curlcurl, names, weight)
end

# y = sqrt(εc / μr), the admittance of the outgoing wave of the exterior medium, which is passive: Re y ≥ 0. That is
# the principal root, except when εc / μr is a negative real (no loss), where the root is the limit of the lossy
# side. A loss -iε'' in εc, -iμ'' in μr (their signs flip with ω) moves εc / μr off the axis by
# -i sign(ω) (ε'' μr - εc μ'') / μr², whose sign is -sign(ω) sign(μr) when εc and μr have opposite signs. So
# y = -i sign(ω) sign(μr) sqrt(|εc / μr|) there, which makes the exterior field decay, the term continuous in the loss
# and A(-ω) = conj(A(ω)). A complex ω takes the sign of its real part, so that y stays a square root of εc / μr.
function _admittance(εc, μr, ω)
    z = εc / μr
    return imag(z) == 0 && real(z) < 0 ? -im * (real(ω) < 0 ? -1 : 1) * sign(real(μr)) * sqrt(-real(z)) : sqrt(z)
end

# First-order absorbing boundary n × (μr⁻¹ ∇ × E) = -i k0 ηr⁻¹ n × (n × E), with ηr⁻¹ = sqrt(εc / μr) and
# εc = εr - iσ/(ωε0) of the adjacent cell: the term +i k0 L ηr⁻¹ ∮ (n × E)⋅(n × v) dS, one block per material.
function _absorbing_terms(dh, pattern, names, cell_materials, mu0, eps0, L)
    materials = unique(cell_materials[facet[1]] for name in names for facet in Ferrite.getfacetset(dh.grid, name))
    return map(materials) do m
        block = _tangential_mass(dh, pattern, names, cell -> Float64(cell_materials[cell] == m))
        # The coefficient is ω √εc with εc ~ 1/ω for a conductor, so it tends to 0 as ω → 0.
        MaxwellTerm(
            block,
            ω -> iszero(ω) ? 0.0im : im * ω * sqrt(mu0 * eps0) * L * _admittance(m.eps_r - im * m.sigma / (ω * eps0), m.mu_r, ω)
        )
    end
end

function _port_frame(port, normal)
    a_dir = port.a_direction
    isfinite(norm(a_dir)) && !iszero(norm(a_dir)) ||
        throw(ArgumentError(lazy"a_direction of port $(repr(port.facetset)) must be finite and nonzero, got $a_dir"))
    abs(dot(a_dir, normal)) <= 1.0e-8 * norm(a_dir) ||
        throw(ArgumentError("a_direction of port $(repr(port.facetset)) is not in the port plane"))
    â = a_dir / norm(a_dir)
    if port.e_direction === nothing
        ê = cross(normal, â)
        # The two ends have opposite normals, computed with their own roundoff, which must not pick among tied components.
        largest = maximum(abs, Tuple(ê))
        ê = ê[findfirst(c -> abs(c) >= (1 - 1.0e-6) * largest, Tuple(ê))] < 0 ? -ê : ê
    else
        ê = port.e_direction / norm(port.e_direction)
        abs(dot(ê, normal)) + abs(dot(ê, â)) <= 1.0e-8 ||
            throw(ArgumentError("e_direction of port $(repr(port.facetset)) must be in the port plane and normal to a_direction"))
    end
    return â, ê
end

function _wave_port(port::WavePort, dh, pattern, cell_materials, length_scale, constrained)
    grid = dh.grid
    _check_facetset(grid, port.facetset)
    facets = Ferrite.getfacetset(grid, port.facetset)
    isempty(facets) && throw(ArgumentError("port facet set $(repr(port.facetset)) is empty"))
    fv = _facet_values()
    # Geometry: one outward normal, the facet nodes and the area.
    normal = nothing
    nodes = Ferrite.Vec{3, Float64}[]
    area = 0.0
    for fc in Ferrite.FacetIterator(dh, facets)
        Ferrite.reinit!(fv, fc)
        nq = Ferrite.getnormal(fv, 1)
        normal === nothing && (normal = nq)
        norm(nq - normal) <= 1.0e-8 || throw(ArgumentError("port facet set $(repr(port.facetset)) is not planar"))
        area += sum(q -> Ferrite.getdetJdV(fv, q), 1:Ferrite.getnquadpoints(fv))
    end
    for (cell, local_facet) in facets
        x = Ferrite.getcoordinates(grid, cell)
        append!(nodes, x[i] for i in _TET_FACET_NODES[local_facet])
    end
    â, ê = _port_frame(port, normal)
    ξ, η, ζ = [dot(x, â) for x in nodes], [dot(x, ê) for x in nodes], [dot(x, normal) for x in nodes]
    (ξ0, ξ1), (η0, η1) = extrema(ξ), extrema(η)
    a, b = ξ1 - ξ0, η1 - η0
    if maximum(ζ) - minimum(ζ) > 1.0e-8 * a || abs(area - a * b) > 1.0e-6 * a * b
        throw(ArgumentError("port facet set $(repr(port.facetset)) is not a planar rectangle with a side along a_direction"))
    end
    materials = unique(cell_materials[f[1]] for f in facets)
    length(materials) == 1 || throw(ArgumentError("port $(repr(port.facetset)) touches more than one material"))
    material = only(materials)
    iszero(material.sigma) || throw(ArgumentError("port $(repr(port.facetset)) is in a conducting material"))
    iszero(imag(material.eps_r)) ||
        throw(ArgumentError("port $(repr(port.facetset)) is in a lossy material (complex eps_r); the S-parameter power normalisation of a wave port assumes a lossless one"))
    real(material.eps_r) > 0 && material.mu_r > 0 || throw(
        ArgumentError(lazy"port $(repr(port.facetset)) is in a material with eps_r = $(material.eps_r) and mu_r = $(material.mu_r); a wave port needs a positive real permittivity and a positive permeability")
    )

    e(x) = ê * sin(π * (dot(x, â) - ξ0) / a)
    profile = zeros(Ferrite.ndofs(dh))
    n = Ferrite.getnbasefunctions(fv)
    pe = zeros(n)
    for fc in Ferrite.FacetIterator(dh, facets)
        Ferrite.reinit!(fv, fc)
        x = Ferrite.getcoordinates(fc)
        fill!(pe, 0.0)
        for q in 1:Ferrite.getnquadpoints(fv)
            eq = e(Ferrite.spatial_coordinate(fv, q, x))
            dS = Ferrite.getdetJdV(fv, q)
            for i in 1:n
                pe[i] += dot(eq, Ferrite.shape_value(fv, q, i)) * dS
            end
        end
        Ferrite.assemble!(profile, Ferrite.celldofs(fc), pe)
    end
    block = _tangential_mass(dh, pattern, [port.facetset], Returns(1.0))
    # The TE10 mode needs a PEC rim: every edge dof on just one port facet must be constrained.
    count = Dict{Int, Int}()
    for (cell, local_facet) in facets
        cell_dofs = Ferrite.celldofs(dh, cell)
        for i in _TET_FACET_EDGE_DOFS[local_facet]
            count[cell_dofs[i]] = get(count, cell_dofs[i], 0) + 1
        end
    end
    all(dof -> count[dof] > 1 || dof in constrained, keys(count)) ||
        throw(ArgumentError("the rim of port $(repr(port.facetset)) is not PEC; name the guide walls in `pec`"))
    free = setdiff(_pec_dofs(dh, grid, [port.facetset]), constrained)
    isempty(free) && throw(ArgumentError("every edge dof of port $(repr(port.facetset)) is PEC-constrained; a port face cannot also be in `pec`"))
    # An interior edge of the face in `pec` blocks part of the aperture, which the full-rectangle TE10 mode ignores.
    any(dof -> count[dof] > 1 && dof in constrained, keys(count)) && throw(
        ArgumentError("part of the face of port $(repr(port.facetset)) is in `pec`; only its rim may be PEC")
    )
    face = _wave_port_dofs(port, dh)
    keep = falses(length(profile))
    keep[face] .= true
    profile[.!keep] .= 0  # the traces of the other edge functions vanish on the face, up to roundoff
    norm_h = dot(profile[free], block[free, free] \ profile[free])
    norm_h > 0 || throw(ArgumentError("the TE10 mode of port $(repr(port.facetset)) has no projection onto its free edge dofs"))
    coupling = copy(pattern)
    fill!(nonzeros(coupling), 0.0)
    for j in face, k in nzrange(coupling, j)
        i = rowvals(coupling)[k]
        keep[i] && (nonzeros(coupling)[k] = profile[i] * profile[j] / norm_h)
    end
    return WavePortData(port, block, coupling, profile, norm_h, normal, a, b, π / (a * length_scale), material.eps_r, material.mu_r)
end

# The edge dofs of the facets of the port.
function _wave_port_dofs(port, dh)
    dofs = Set{Int}()
    for (cell, local_facet) in Ferrite.getfacetset(dh.grid, port.facetset), i in _TET_FACET_EDGE_DOFS[local_facet]
        push!(dofs, Ferrite.celldofs(dh, cell)[i])
    end
    return sort!(collect(dofs))
end

# β = sqrt(k² - kc²) on the branch Im β ≤ 0, so that the outgoing exp(-iβζ) decays below cutoff.
function _propagation_constant(data::WavePortData, mu0eps0, ω)
    β = sqrt(complex(ω^2 * mu0eps0 * data.eps_r * data.mu_r - data.kc^2))
    return imag(β) > 0 ? -β : β
end

function _wave(model, port::Integer)
    data = model.ports[port]
    data isa WavePortData || throw(ArgumentError(lazy"port $port of the model is not a wave port"))
    return data
end

"""
    propagation_constant(model::MaxwellModel, port, ω)

The TE10 propagation constant `β` (rad/m) of wave port number `port` of `model` at angular frequency `ω`.
Below cutoff `β = -iα` with `α > 0`, so the mode `exp(-iβζ)` decays away from the port.
"""
propagation_constant(model, port::Integer, ω::Real) =
    _propagation_constant(_wave(model, port), model.mu0 * model.eps0, _frequency(ω))

"""
    cutoff_frequency(model::MaxwellModel, port)

The TE10 cutoff frequency in Hz, `kc / (2π sqrt(μ0 ε0 Re(εr) μr))`, of wave port number `port` of `model`.
"""
function cutoff_frequency(model, port::Integer)
    data = _wave(model, port)
    return data.kc / (2π * sqrt(model.mu0 * model.eps0 * real(data.eps_r) * data.mu_r))
end

# For the outgoing exp(-iβζ) convention the port adds +(iβ/μr) c e - 2(iβ/μr) E0 e to the boundary residual, with
# c = pᵀu / norm the TE10 amplitude of the trace, e the mode and E0 = 1 the incident amplitude: +(iβ/μr) L p pᵀ / norm
# on the operator and +2(iβ/μr) L E0 p on the load. Only the TE10 amplitude sees the port: the rest of the trace, which
# is evanescent, has the natural boundary condition and absorbs no power.
function _port_term(data::WavePortData, mu0, eps0, L)
    return MaxwellTerm(data.coupling, ω -> im * _propagation_constant(data, mu0 * eps0, _nonnegative_frequency(ω)) * L / data.mu_r)
end
# β depends on ω², so it is the outgoing condition for ω ≥ 0 only; the operator is finite at ω = 0 (the S-parameter
# normalisation is not, and the sweeps reject it).
function _nonnegative_frequency(ω)
    ω = _real_frequency(ω)
    ω >= 0 || throw(ArgumentError(lazy"wave ports are not defined for negative frequencies (ω = $ω): their propagation constant depends on ω² and is the outgoing condition for ω ≥ 0 only"))
    return ω
end
_real_frequency(ω) = iszero(imag(ω)) ? real(ω) : throw(ArgumentError(lazy"ports need a real frequency, got ω = $ω"))

# The load of a port is this factor times its profile.
_excitation_scale(model, data::WavePortData, ω) =
    2im * _propagation_constant(data, model.mu0 * model.eps0, ω) * model.length_scale / data.mu_r
# The S-parameter normalisation scales a wave port by sqrt(β/(ωμ)). At cutoff β = 0 the wave impedance ωμ/β is
# infinite and the scale is 0/0; at ω = 0, β = -i kc and Z = ωμ/β is 0, and the scale diverges. Both are an error
# rather than a NaN matrix. β² = k² - kc² cancels at cutoff, so a β² within the roundoff of kc² is cutoff too.
function _check_not_at_cutoff(model, ω)
    isfinite(ω) && (ω > 0 || !isempty(model.ports)) ||
        throw(ArgumentError(lazy"ports need finite positive frequencies, got ω = $ω"))
    for (j, data) in pairs(model.ports)
        data isa LumpedPortData && iszero(ω) && throw(
            ArgumentError(lazy"ω = 0 is not supported for lumped port $j: its excitation and loading vanish there and there is no static formulation; use a positive frequency")
        )
        data isa WavePortData && iszero(ω) && throw(
            ArgumentError(lazy"ω = 0 is not supported for wave port $j: the amplitude factor sqrt(β/(ωμ)) of its S-parameter normalisation diverges there; use a positive frequency")
        )
        ω < 0 && throw(
            ArgumentError(lazy"ω = $ω is negative: port $j needs a positive frequency, since the port and material laws are those of ω > 0 and a real system has S(-ω) = conj(S(ω))")
        )
        data isa WavePortData && abs2(_propagation_constant(data, model.mu0 * model.eps0, _frequency(ω))) <= 16 * eps() * data.kc^2 && throw(
            ArgumentError(lazy"ω = $ω is at the TE10 cutoff of wave port $j to roundoff, where its wave impedance is infinite and its S-parameters are undefined; use a nearby frequency")
        )
    end
    return nothing
end
# A 1 A Norton source, -(1/w) l̂ sheet current, gives +iωμ0 L² g / (w L) after division by L.
_excitation_scale(model, data::LumpedPortData, ω) = im * ω * model.mu0 / data.width

"""
    port_excitations(model::MaxwellModel, ω)

The load vectors of the ports of `model` at `ω`, one column per port, without the PEC constraints: for a
wave port the TE10 mode of unit amplitude (1 V/m) incident on it, for a lumped port a 1 A current source in
parallel with its `Z0`. `ω` must be finite and positive (an `ArgumentError` otherwise).
"""
function port_excitations(model, ω::Real)
    B = zeros(ComplexF64, Ferrite.ndofs(model.dh), length(model.ports))
    _check_not_at_cutoff(model, ω)
    for (j, data) in pairs(model.ports)
        B[:, j] .= _excitation_scale(model, data, _frequency(ω)) .* data.profile
    end
    return B
end

# Wave coefficients of a port for the excitation of `port_excitations`, power waves (peak phasors, |a|²/2 watts) for a
# lumped port and a propagating wave port, generalized traveling-wave coefficients below cutoff. With port j driven, the
# incident wave is aⱼ = kⱼ wⱼ / shiftⱼ and the outgoing wave of port i is bᵢ = (cᵢ - δᵢⱼ) kᵢ wᵢ shiftᵢ, where
# `_port_factors` gives (w, shift, k), which depend on the port and ω only, and `_port_projection` gives c. k is the
# same for all wave ports and is large or small with ω, so it is kept apart and cancelled between ports of one kind
# rather than divided out. The square roots are taken separately, since ω μ0 underflows for a subnormal ω.
function _port_factors(model, data::WavePortData, ω)
    β = _propagation_constant(data, model.mu0 * model.eps0, ω)
    # k w = sqrt(∮ e⋅e dS / Z) with the TE10 wave impedance Z = ωμ0μr / β.
    shift = exp(im * β * data.port.deembed * model.length_scale)
    return sqrt(data.norm * β / data.mu_r), shift, model.length_scale / (sqrt(ω) * sqrt(model.mu0))
end
_port_factors(model, data::LumpedPortData, ω) = sqrt(data.port.Z0) / 2, 1.0, 1.0
_port_projection(model, data::WavePortData, u) = dot(data.profile, u) / data.norm
# a = (V + Z0 I)/(2 sqrt Z0) with I = driven - V/Z0 delivered into the structure.
_port_projection(model, data::LumpedPortData, u) = 2 * _gap_voltage(data, model.length_scale, u) / data.port.Z0

# A function barrier: `model.ports` has a concrete element type for a model of wave ports only.
function _scattering!(S, model, ports, ω, U)
    factors = [_port_factors(model, data, ω) for data in ports]
    for j in eachindex(ports)
        wj, shiftj, kj = factors[j]
        u = view(U, :, j)
        for i in eachindex(ports)
            wi, shifti, ki = factors[i]
            S[i, j] = (_port_projection(model, ports[i], u) - (i == j)) * wi / wj * shifti * shiftj
            typeof(ports[i]) === typeof(ports[j]) || (S[i, j] *= ki / kj)
        end
    end
    return S
end

"""
    s_parameters(model::MaxwellModel, ω, U)

The scattering matrix `Sᵢⱼ = bᵢ / aⱼ` from the solutions `U[:, j]` with port `j` driven by
[`port_excitations`](@ref), in wave coefficients, which are power waves for lumped ports and propagating wave ports. A wave port has `aⱼ = L sqrt(Pⱼ / Zⱼ) exp(-iβⱼLdⱼ)` and
`bᵢ = (pᵢᵀuⱼ / Pᵢ - δᵢⱼ) L sqrt(Pᵢ / Zᵢ) exp(iβᵢLdᵢ)`, with `L = model.length_scale`, `Pᵢ` the discrete TE10 trace norm
`pᵢᵀ Bᵢ⁻¹ pᵢ` over the free port dofs (`model.ports[i].norm`), the TE10 wave impedance
`Zᵢ = ωμ0μr / βᵢ` and the de-embedding distances `dᵢ` (mesh units). A lumped port has `aⱼ = sqrt(Z0ⱼ) / 2` and
`bᵢ = (2Vᵢ - Z0ᵢ δᵢⱼ) / (2 sqrt(Z0ᵢ))`, so between lumped ports `Sᵢⱼ = 2Vᵢ / sqrt(Z0ᵢ Z0ⱼ) - δᵢⱼ`. At a wave port's cutoff (`βᵢ = 0` to roundoff), `Zᵢ` is
infinite and the S-parameters are undefined, so this throws an `ArgumentError`; so does `ω = 0` with a wave port, where the
normalisation factor `sqrt(βᵢ / (ωμ0μr))` diverges (`βᵢ = -iπ/(aL)` and `Zᵢ = 0` there).
The wave coefficients are power waves for propagating ports only; below cutoff they are generalized traveling-wave
coefficients (see [`WavePort`](@ref)). A zero, negative or nonfinite `ω` is an `ArgumentError` for either kind of port.
"""
function s_parameters(model, ω::Real, U::AbstractMatrix)
    ω = _frequency(ω)
    _check_not_at_cutoff(model, ω)
    np = length(model.ports)
    return _scattering!(zeros(ComplexF64, np, np), model, model.ports, ω, U)
end
