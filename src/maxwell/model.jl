# Frequency-domain Maxwell model: lowest-order Nédélec edge elements on tetrahedra, assembled directly with
# Ferrite. Independent of the PDESystem front end.

"""
Vacuum permeability in H/m (CODATA 2022).
"""
const MU0 = 1.25663706127e-6
"""
Speed of light in vacuum in m/s (exact).
"""
const C0 = 299792458.0
"""
Vacuum permittivity in F/m, `1 / (MU0 * C0^2)`.
"""
const EPS0 = 1 / (MU0 * C0^2)

# The edge element of every MaxwellModel.
const _NEDELEC = Ferrite.Nedelec{RefTetrahedron, 1}()

"""
    MaxwellMaterial(; eps_r = 1, mu_r = 1, sigma = 0)

An isotropic linear material: relative permittivity `eps_r = ε' - iε''` (real or complex; with the
`exp(+iωt)` convention a passive medium has `ε'' ≥ 0`), real relative permeability `mu_r` and
conductivity `sigma` in S/m. The default is vacuum.
"""
struct MaxwellMaterial
    eps_r::ComplexF64
    mu_r::Float64
    sigma::Float64
end
MaxwellMaterial(; eps_r = 1.0, mu_r = 1.0, sigma = 0.0) = MaxwellMaterial(eps_r, mu_r, sigma)

"""
    MaxwellTerm(block, coefficient)

One term `coefficient(ω) * block` of the system matrix of a [`MaxwellModel`](@ref): `block` is a real sparse
matrix on the model's sparsity pattern and `coefficient` maps the angular frequency to a complex number.
"""
struct MaxwellTerm
    block::SparseMatrixCSC{Float64, Int}
    coefficient::Function
end

"""
    MaxwellModel(grid; materials = Dict(), pec = String[], absorbing = String[], ports = WavePort[],
                 length_scale = 1.0, eps0 = EPS0, mu0 = MU0, quadrature = 2)

The time-harmonic electric-field model on a Ferrite `grid` of `Tetrahedron` cells, with the field `:E` in
`Nedelec{RefTetrahedron, 1}`. The equation, for fields varying as `exp(+iωt)`, is

    ∇ × (μr⁻¹ ∇ × E) + iωμ0 σ E - ω² μ0 ε0 εr E = -iωμ0 J,

with `n × E = 0` on the facet sets named in `pec` and the natural condition `n × (μr⁻¹ ∇ × E) = 0` on the
rest of the boundary, except for the facet sets named in `absorbing`, which carry the first-order
Silver-Müller absorbing condition `n × (μr⁻¹ ∇ × E) = -i k0 sqrt(εc/μr) n × (n × E)` with `εc = εr - iσ/(ωε0)` (the outgoing root: for a negative real `εc/μr`, `-i sign(ω) sign(μr) sqrt(|εc/μr|)`), and the
[`WavePort`](@ref)s in `ports`.

`materials` maps cell set names of `grid` (as `FerriteGmsh.togrid` makes from Gmsh physical groups) to
[`MaxwellMaterial`](@ref)s; cells in no named set are vacuum, and a cell in two named sets is an error.
It may also be a vector of `MaxwellMaterial`s, one per cell of `grid` in cell order.
Mesh coordinates are in units of `length_scale` metres, which must be finite and positive. `length_scale`, `eps0`
and `mu0` are stored as `Float64`; `eps0` and `mu0` default to their SI values;
`eps0 = mu0 = 1` with `length_scale = 1` gives normalised units with `c = 1`.

Galerkin discretisation divided through by `length_scale` (`L`) gives `A(ω) u = b`, where `A` is a sum of real
sparse blocks on one sparsity pattern, each with a complex coefficient that is a function of `ω`:

    A(ω) = Kc - ω² μ0 ε0 L² (Mε' + i Mε'') + iω μ0 L² Mσ,

`Kc = ∫ μr⁻¹ ∇×Nᵢ ⋅ ∇×Nⱼ`, `Mε' = ∫ Re(εr) Nᵢ⋅Nⱼ`, `Mε'' = ∫ Im(εr) Nᵢ⋅Nⱼ` and `Mσ = ∫ σ Nᵢ⋅Nⱼ` over the
mesh (so `Im(εr) = -ε''` gives the `+iω²μ0ε0L² ε''` loss term). The absorbing boundary adds
`+i k0 L ∮ sqrt(εc/μr) (n × Nᵢ)⋅(n × Nⱼ) dS` (`k0 = ω sqrt(μ0 ε0)`, material of the adjacent cell) and each
wave port `+i (β(ω)/μr) L p pᵀ / norm`, the rank-one term of the TE10 projection of its face (see [`WavePort`](@ref) and
[`FiniteElementMethod.WavePortData`](@ref)). That term couples every pair of dofs of the port face, so it is not a block:
the model stores the vector `p`, and the solves keep the cell sparsity by carrying one extra unknown per port (see
[`driven_problem`](@ref)). The blocks are symmetric: `A` is complex symmetric, not Hermitian, and terms added later
preserve symmetry when their blocks are symmetric.

Fields: `grid`, `dh`, `ch` (zero `AffineConstraint`s on the PEC edge dofs), `cellvalues`, `materials` (one
per cell), `pec`, `eps0`, `mu0`, `length_scale`, `blocks` (the volume blocks `curlcurl`, `eps_real`,
`eps_imag` and `sigma` above), `absorbing`, `ports` (the [`FiniteElementMethod.WavePortData`](@ref) in the
order given) and `terms`, the [`MaxwellTerm`](@ref)s of everything but the ports, that [`maxwell_operator!`](@ref)
combines; [`FiniteElementMethod.add_term!`](@ref) appends further blocks, such as boundary terms.
"""
struct MaxwellModel{G, DH, CH, CV}
    grid::G
    dh::DH
    ch::CH
    cellvalues::CV
    materials::Vector{MaxwellMaterial}
    pec::Vector{String}
    eps0::Float64
    mu0::Float64
    length_scale::Float64
    blocks::NamedTuple{(:curlcurl, :eps_real, :eps_imag, :sigma), NTuple{4, SparseMatrixCSC{Float64, Int}}}
    terms::Vector{MaxwellTerm}
    absorbing::Vector{String}
    ports::Vector{WavePortData}
end

function MaxwellModel(
        grid::Ferrite.Grid; materials = Dict{String, MaxwellMaterial}(), pec = String[], absorbing = String[],
        ports = WavePort[], length_scale::Real = 1.0, eps0::Real = EPS0, mu0::Real = MU0, quadrature::Int = 2
    )
    Ferrite.getcelltype(grid) === Ferrite.Tetrahedron ||
        throw(ArgumentError("MaxwellModel needs a grid of Tetrahedron cells, got $(Ferrite.getcelltype(grid))"))
    L = Float64(length_scale)
    isfinite(L) && L > 0 || throw(ArgumentError("length_scale must be finite and positive as a Float64, got $length_scale"))
    length_scale, eps0, mu0 = L, Float64(eps0), Float64(mu0)
    pec = String.(collect(pec))
    absorbing = String.(collect(absorbing))
    ports = collect(ports)
    foreach(name -> _check_facetset(grid, name), pec)
    foreach(name -> _check_facetset(grid, name), absorbing)
    _check_disjoint_boundary_terms(grid, [absorbing; [String(port.facetset) for port in ports]])
    cell_materials = _cell_materials(grid, materials)

    ip = _NEDELEC
    dh = Ferrite.DofHandler(grid)
    Ferrite.add!(dh, :E, ip)
    Ferrite.close!(dh)
    ch = Ferrite.ConstraintHandler(dh)
    for dof in _pec_dofs(dh, grid, pec)
        Ferrite.add!(ch, Ferrite.AffineConstraint(dof, Pair{Int, Float64}[], 0.0))
    end
    Ferrite.close!(ch)
    cv = Ferrite.CellValues(Ferrite.QuadratureRule{RefTetrahedron}(quadrature), ip)

    blocks = _assemble_blocks(Ferrite.allocate_matrix(dh), dh, cv, cell_materials)
    L2 = float(length_scale)^2
    k2 = mu0 * eps0 * L2
    terms = [
        MaxwellTerm(blocks.curlcurl, Returns(1.0 + 0.0im)),
        MaxwellTerm(blocks.eps_real, ω -> complex(-k2 * ω^2)),
        MaxwellTerm(blocks.eps_imag, ω -> -im * k2 * ω^2),
        MaxwellTerm(blocks.sigma, ω -> im * mu0 * L2 * ω),
    ]
    isempty(absorbing) || append!(terms, _absorbing_terms(dh, blocks.curlcurl, absorbing, cell_materials, mu0, eps0, L))
    port_data = WavePortData[_wave_port(port, dh, blocks.curlcurl, cell_materials, L, ch.prescribed_dofs) for port in ports]
    return MaxwellModel(
        grid, dh, ch, cv, cell_materials, pec, float(eps0), float(mu0), L, blocks, terms, absorbing, port_data
    )
end

# Each absorbing facet set and port face adds a term over its facets, so a facet in two of them (or a name given
# twice) would be counted twice.
function _check_disjoint_boundary_terms(grid, names)
    for i in eachindex(names), j in (i + 1):lastindex(names)
        _check_facetset(grid, names[j])
        isdisjoint(Ferrite.getfacetset(grid, names[i]), Ferrite.getfacetset(grid, names[j])) || throw(
            ArgumentError("the facet sets $(repr(names[i])) and $(repr(names[j])) of `absorbing` and `ports` share facets, whose boundary terms would be added twice; give each facet one absorbing condition or port")
        )
    end
    return nothing
end

function _check_cellset(grid, name)
    return haskey(grid.cellsets, name) ||
        throw(ArgumentError("no cell set $(repr(name)) in the grid; it has $(sort!(collect(keys(grid.cellsets))))"))
end

function _cell_materials(grid, materials)
    cell_materials = fill(MaxwellMaterial(), Ferrite.getncells(grid))
    assigned = falses(Ferrite.getncells(grid))
    for (name, material) in materials
        _check_cellset(grid, String(name))
        for cell in Ferrite.getcellset(grid, String(name))
            assigned[cell] && throw(ArgumentError("cell $cell is in more than one material cell set"))
            assigned[cell] = true
            cell_materials[cell] = material
        end
    end
    return cell_materials
end

function _cell_materials(grid, materials::AbstractVector{MaxwellMaterial})
    length(materials) == Ferrite.getncells(grid) || throw(
        ArgumentError("materials has $(length(materials)) entries but the grid has $(Ferrite.getncells(grid)) cells; give one MaxwellMaterial per cell")
    )
    return collect(materials)
end

# The local edge dofs and the local nodes of each face of a tetrahedron, in Ferrite's facet order (checked against
# Ferrite in the tests): Ferrite's own spellings of these are not public.
const _TET_FACET_EDGE_DOFS = ((3, 2, 1), (1, 5, 4), (2, 6, 5), (4, 6, 3))
const _TET_FACET_NODES = ((1, 3, 2), (1, 2, 4), (2, 3, 4), (1, 4, 3))

# The edge dofs on the PEC facets: the tangential traces there are exactly these dofs.
function _pec_dofs(dh, grid, pec)
    local_dofs = _TET_FACET_EDGE_DOFS
    dofs = Set{Int}()
    cell_dofs = zeros(Int, Ferrite.ndofs_per_cell(dh))
    for name in pec, facet in Ferrite.getfacetset(grid, name)
        cell, local_facet = facet[1], facet[2]
        Ferrite.celldofs!(cell_dofs, dh, cell)
        for i in local_dofs[local_facet]
            push!(dofs, cell_dofs[i])
        end
    end
    return sort!(collect(dofs))
end

function _assemble_blocks(pattern, dh, cv, cell_materials)
    mats = (curlcurl = pattern, eps_real = copy(pattern), eps_imag = copy(pattern), sigma = copy(pattern))
    assemblers = map(Ferrite.start_assemble, mats)
    n = Ferrite.getnbasefunctions(cv)
    kc, m, ke = zeros(n, n), zeros(n, n), zeros(n, n)
    for cc in Ferrite.CellIterator(dh)
        Ferrite.reinit!(cv, cc)
        fill!(kc, 0.0)
        fill!(m, 0.0)
        for q in 1:Ferrite.getnquadpoints(cv)
            dΩ = Ferrite.getdetJdV(cv, q)
            for i in 1:n
                Ni, Ci = Ferrite.shape_value(cv, q, i), Ferrite.shape_curl(cv, q, i)
                for j in 1:n
                    kc[i, j] += dot(Ci, Ferrite.shape_curl(cv, q, j)) * dΩ
                    m[i, j] += dot(Ni, Ferrite.shape_value(cv, q, j)) * dΩ
                end
            end
        end
        (; eps_r, mu_r, sigma) = cell_materials[Ferrite.cellid(cc)]
        dofs = Ferrite.celldofs(cc)
        Ferrite.assemble!(assemblers.curlcurl, dofs, ke .= kc ./ mu_r)
        Ferrite.assemble!(assemblers.eps_real, dofs, ke .= real(eps_r) .* m)
        Ferrite.assemble!(assemblers.eps_imag, dofs, ke .= imag(eps_r) .* m)
        Ferrite.assemble!(assemblers.sigma, dofs, ke .= sigma .* m)
    end
    return mats
end

# The angular frequency in at least Float64, real or complex: ω^2 overflows above ~3e9 rad/s for an integer and
# above 255 rad/s for a Float16.
_frequency(ω::Number) = convert(promote_type(typeof(float(ω)), Float64), ω)

_same_pattern(A, B) = A.colptr == B.colptr && rowvals(A) == rowvals(B)

"""
    add_term!(model::MaxwellModel, block, coefficient)

Append the term `coefficient(ω) * block` to the system matrix of `model`. `block` must have the sparsity
pattern of `model.blocks`, that of `Ferrite.allocate_matrix(model.dh)`: make it as a copy of `model.blocks.curlcurl`
with its values zeroed, or with `tangential_mass` for a boundary term. The block need not be symmetric, and
the system matrix stays complex symmetric only if it is. `coefficient` receives `ω` promoted to at least `Float64`.
"""
function add_term!(model::MaxwellModel, block::SparseMatrixCSC{Float64, Int}, coefficient)
    _same_pattern(block, model.blocks.curlcurl) ||
        throw(ArgumentError("the block must have the sparsity pattern of the model's blocks"))
    push!(model.terms, MaxwellTerm(block, coefficient))
    return model
end

"""
    maxwell_operator!(A, model::MaxwellModel, ω)

Overwrite the nonzero values of the complex sparse matrix `A`, which must have the sparsity pattern of
[`maxwell_operator`](@ref)`(model, ω)`, with that operator: `Σₖ cₖ(ω) Bₖ` over the [`MaxwellTerm`](@ref)s of `model`,
plus the rank-one terms of its wave ports. No constraints are applied.
"""
function maxwell_operator!(A::SparseMatrixCSC{<:Complex}, model::MaxwellModel, ω::Number)
    isempty(model.ports) && return _combine_terms!(A, model, ω)
    full = maxwell_operator(model, ω)
    _same_pattern(A, full) || throw(ArgumentError("A must have the sparsity pattern of maxwell_operator(model, ω)"))
    copyto!(nonzeros(A), nonzeros(full))
    return A
end

# Σₖ cₖ(ω) Bₖ over the terms, without the ports.
function _combine_terms!(A, model, ω)
    _same_pattern(A, model.blocks.curlcurl) ||
        throw(ArgumentError("A must have the sparsity pattern of the model's blocks"))
    ω = _frequency(ω)
    nz = nonzeros(A)
    fill!(nz, 0)
    for term in model.terms
        nz .+= term.coefficient(ω) .* nonzeros(term.block)
    end
    return A
end

"""
    maxwell_operator(model::MaxwellModel, ω)

The system matrix `A(ω)` of [`MaxwellModel`](@ref), without the PEC constraints, as a new
`SparseMatrixCSC{ComplexF64}` on the pattern of `model.blocks`. The volume operator is complex symmetric.
Additional terms preserve symmetry when their blocks are symmetric.

With wave ports the matrix also stores every pair of dofs of each port face, a dense block that is expensive on a fine
port. No solve of this package forms it; [`driven_problem`](@ref) gives the equivalent sparse system.
"""
function maxwell_operator(model::MaxwellModel, ω::Number)
    A = _combine_terms!(_cell_matrix(model), model, ω)
    isempty(model.ports) && return A
    rows, cols, vals = findnz(A)
    for data in model.ports
        γ = _port_coefficient(model, data, ω)
        face = findall(!iszero, data.profile)
        for j in face, i in face
            push!(rows, i)
            push!(cols, j)
            push!(vals, γ * data.profile[i] * data.profile[j])
        end
    end
    return sparse(rows, cols, vals, size(A)...)
end

# A complex zero matrix on the pattern of the blocks.
function _cell_matrix(model)
    pattern = model.blocks.curlcurl
    return SparseMatrixCSC(size(pattern)..., copy(pattern.colptr), copy(rowvals(pattern)), zeros(ComplexF64, nnz(pattern)))
end

# The constrained `A` of the terms with the wave ports, which add Σⱼ γⱼ pⱼ pⱼᵀ. Storing that would couple each port face
# densely, so each port gets an unknown yⱼ = sⱼ pⱼᵀ u with sⱼ = sqrt(γⱼ) instead,
#     [A  P S; S Pᵀ  -I] [u; y] = [b; 0],
# whose elimination of y gives (A + P S² Pᵀ) u = b. The matrix stays complex symmetric, and unlike a low-rank update of
# A⁻¹ it does not need A itself to be regular. `P` is zero on the constrained dofs, as their rows and columns are.
function _bordered(A, model, ω)
    isempty(model.ports) && return A
    np = length(model.ports)
    P = reduce(hcat, [data.profile for data in model.ports])
    P[model.ch.prescribed_dofs, :] .= 0
    PS = sparse(P) * Diagonal(ComplexF64[sqrt(_port_coefficient(model, data, ω)) for data in model.ports])
    return [A PS; sparse(transpose(PS)) sparse(-one(ComplexF64) * I, np, np)]
end

# The load `b`, a vector or one column per right-hand side, with the zeros of the port unknowns of `_bordered`.
_bordered_load(b, model) = isempty(model.ports) ? b : [b; zeros(eltype(b), length(model.ports), size(b)[2:end]...)]
