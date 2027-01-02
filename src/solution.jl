"""
    FieldInfo(dv, name::Symbol, unknown, ip::Ferrite.Interpolation)

One dependent variable of a FEM discretization: the `PDESystem` dependent variable `dv`
(for example `u(t, x, y)`), the name of its field in the `DofHandler`, the array unknown
of the discretized system (for example `u(t)[1:n]`, or `nothing` for a field that
`dirichlet = :eliminate` prescribes entirely) and the field's interpolation.
"""
struct FieldInfo
    dv::Any
    name::Symbol
    unknown::Any
    ip::Ferrite.Interpolation
end

"""
    FEMMetadata(space, time, x̄, fields, pieces, pdesys; u0 = Float64[], elimination = nothing)

Discretization metadata passed as the `problem_type` of the `DAEProblem` (or, for a steady
problem with `time === nothing`, the `NonlinearProblem`), so that `solve` returns a
`SciMLBase.PDETimeSeriesSolution` (or `SciMLBase.PDENoTimeSolution`) that is indexed and
called in the variables of the `PDESystem`.

  - `space`: the discrete space. The periodic ties (`mirror => master` dof pairs) are read from the
    `FEMSpace` of a `FEMDiscretization`; of any other space only `space.dh::Ferrite.DofHandler` is used.
  - `time`: the time independent variable, or `nothing` for a steady problem.
  - `x̄`: the spatial independent variables in the order of the `(x, y) ∈ Ω` pairing;
    position `i` is coordinate component `i` of the mesh.
  - `fields`: one [`FieldInfo`](@ref) per dependent variable.
  - `pieces`: maps each boundary piece to the name of its Ferrite facet set.
  - `pdesys`: the `PDESystem` that was discretized.
  - `elimination`: `nothing`, or for `dirichlet = :eliminate` the data that rebuild the full
    dof vector from the solver's free dofs, so every accessor returns full fields.
"""
struct FEMMetadata{hasTime, DH, PDE, Sp} <: SciMLBase.AbstractDiscretizationMetadata{hasTime}
    space::Sp
    time::Any
    x̄::Vector{Any}
    fields::Vector{FieldInfo}
    pieces::Dict{Any, String}
    pdesys::PDE
    metadata::Ref{Any}
    u0::Vector
    elimination::Union{Nothing, DirichletElimination}
end

function FEMMetadata(space, time, x̄, fields, pieces, pdesys; u0 = Float64[], elimination = nothing)
    hasTime = time === nothing ? Val(false) : Val(true)
    return FEMMetadata{hasTime, typeof(space.dh), typeof(pdesys), typeof(space)}(
        space, time, collect(Any, x̄), collect(FieldInfo, fields),
        Dict{Any, String}(pieces), pdesys, Ref{Any}(nothing), u0, elimination
    )
end

function Base.show(io::IO, md::FEMMetadata{hasTime}) where {hasTime}
    names = join((f.name for f in md.fields), ", ")
    return print(io, "FEMMetadata(fields = [", names, "], ndofs = ", Ferrite.ndofs(md.space.dh), ", hasTime = ", hasTime === Val(true), ")")
end

const FEMTimeSolution = SciMLBase.PDETimeSeriesSolution{T, N, S, <:FEMMetadata} where {T, N, S}
const FEMSteadySolution = SciMLBase.PDENoTimeSolution{T, N, S, <:FEMMetadata} where {T, N, S}
const FEMSolution = Union{FEMTimeSolution, FEMSteadySolution}

"""
    FEMInterpolant(original_sol, md::FEMMetadata)

The `interp` of a FEM solution. It caches the `Ferrite.PointEvalHandler` of the last point
set it evaluated, because building one searches the mesh.
"""
struct FEMInterpolant{S, M}
    sol::S
    md::M
    cache::Ref{Any}
end
FEMInterpolant(sol, md) = FEMInterpolant(sol, md, Ref{Any}(nothing))

function _handler(interp::FEMInterpolant, pts)
    cached = interp.cache[]
    cached !== nothing && cached.pts == pts && return cached.ph
    ph = _locate(_grid(interp.md), pts)
    interp.cache[] = (; pts = copy(pts), ph)
    return ph
end

# Ferrite searches only the cells around the few nearest nodes, which misses points on graded
# meshes, so every point it does not find is searched again among the cells whose bounding
# box contains it.
function _locate(grid, pts)
    ph = Ferrite.PointEvalHandler(grid, pts; warn = false)
    lost = findall(isnothing, ph.cells)
    isempty(lost) && return ph
    boxes = map(1:Ferrite.getncells(grid)) do c
        xs = Ferrite.getcoordinates(grid, c)
        ntuple(d -> extrema(x[d] for x in xs), length(first(xs)))
    end
    for i in lost
        p = pts[i]
        candidates = findall(boxes) do box
            all(d -> (slack = sqrt(eps()) * (box[d][2] - box[d][1]); box[d][1] - slack <= p[d] <= box[d][2] + slack), eachindex(box))
        end
        isempty(candidates) && continue
        found = Ferrite.PointEvalHandler(
            grid, [p]; cellset = candidates, search_nneighbors = Ferrite.getnnodes(grid), warn = false
        )
        ph.cells[i] = found.cells[1]
        ph.local_coords[i] = found.local_coords[1]
    end
    return ph
end

_dh(md::FEMMetadata) = md.space.dh
_ties(md::FEMMetadata) = _ties(md.space)
_ties(space::FEMSpace) = space.ties
_ties(space) = ()
# The full dof vector of a solver state. Every tied (non-prescribed) dof of a periodic class reads as its
# master's value, whatever residual the solve left on the tie rows; prescribed dofs keep their Dirichlet data.
function _full(md::FEMMetadata, U)
    md.elimination === nothing || (U = full_state(md.elimination, U))
    ties = _ties(md)
    isempty(ties) && return U
    out = collect(U)    # `copy` of a range is read-only
    foreach(((m, s),) -> out[m] = out[s], ties)
    return out
end
function _full_deriv(md::FEMMetadata, U)
    md.elimination === nothing || (U = full_state_deriv(md.elimination, U))
    ties = _ties(md)
    isempty(ties) && return U
    out = collect(U)
    foreach(((m, s),) -> out[m] = out[s], ties)
    return out
end
_grid(md::FEMMetadata) = _dh(md).grid
# Ferrite's FE values default to linear geometry, which breaks on quadratic cells.
_geometry(md::FEMMetadata) = Ferrite.geometric_interpolation(Ferrite.getcelltype(_grid(md)))
# Local dofs of field `name` in `cell`, `nothing` where the field has no dofs (outside its region).
function _cell_range(dh, cell, name)
    sdh = dh.cell_to_subdofhandler[cell]
    sdh == 0 && return nothing
    names = dh.subdofhandlers[sdh].field_names
    return name in names ? Ferrite.dof_range(dh.subdofhandlers[sdh], name) : nothing
end
# The cells where field `name` has dofs.
_field_cells(dh, name) = sort!([c for sdh in dh.subdofhandlers if name in sdh.field_names for c in sdh.cellset])
_vertex_coordinates(md, d) = [Ferrite.get_node_coordinate(n)[d] for n in Ferrite.getnodes(_grid(md))]

# The time axis of a field's arrays and call arguments goes first or last as in its declared
# arguments, `u(t, x, y)` or `u(x, y, t)`, as in MethodOfLines (MOL timedep.jl:74-86).
_time_last(md::FEMMetadata, f::FieldInfo) =
    md.time !== nothing && isequal(last(SymbolicUtils.arguments(Symbolics.unwrap(f.dv))), Symbolics.unwrap(md.time))

function _wrap_parts(sol, md::FEMMetadata, states)
    nt = length(states)
    T = eltype(eltype(states))
    umap = Dict{Any, Matrix{T}}()
    for f in md.fields
        out = Matrix{T}(undef, nt, Ferrite.getnnodes(_grid(md)))
        for (k, U) in enumerate(states)
            out[k, :] .= Ferrite.evaluate_at_grid_nodes(_dh(md), _full(md, U), f.name)
        end
        umap[Num(f.dv)] = _time_last(md, f) ? permutedims(out) : out
    end
    xs = ntuple(d -> _vertex_coordinates(md, d), length(md.x̄))
    dvs = [Num(f.dv) for f in md.fields]
    return umap, xs, dvs, FEMInterpolant(sol, md)
end

SciMLBase.PDETimeSeriesSolution(sol::SciMLBase.PDETimeSeriesSolution, ::FEMMetadata) = sol

function SciMLBase.PDETimeSeriesSolution(sol::SciMLBase.AbstractTimeseriesSolution{T}, md::FEMMetadata) where {T}
    umap, xs, dvs, interp = _wrap_parts(sol, md, sol.u)
    ivdomain = (sol.t, xs...)
    ivs = [Num(md.time), Num.(md.x̄)...]
    return SciMLBase.PDETimeSeriesSolution{
        T, length(dvs), typeof(umap), typeof(md), typeof(sol), typeof(sol.errors), typeof(sol.t),
        typeof(ivdomain), typeof(ivs), typeof(dvs), typeof(sol.prob), typeof(sol.alg),
        typeof(interp), typeof(sol.stats),
    }(
        umap, sol, sol.errors, sol.t, ivdomain, ivs, dvs, md, sol.prob, sol.alg, interp,
        sol.dense, sol.tslocation, sol.retcode, sol.stats
    )
end

SciMLBase.PDENoTimeSolution(sol::SciMLBase.PDENoTimeSolution, ::FEMMetadata) = sol

function SciMLBase.PDENoTimeSolution(sol::SciMLBase.NonlinearSolution{T}, md::FEMMetadata) where {T}
    umap, xs, dvs, interp = _wrap_parts(sol, md, [sol.u])
    umap = Dict{Any, Vector{eltype(sol.u)}}(k => vec(v) for (k, v) in umap)
    ivs = Num.(md.x̄)
    return SciMLBase.PDENoTimeSolution{
        T, length(dvs), typeof(umap), typeof(md), typeof(sol), typeof(xs), typeof(ivs),
        typeof(dvs), typeof(sol.prob), typeof(sol.alg), typeof(interp), typeof(sol.stats),
    }(umap, sol, xs, ivs, dvs, md, sol.prob, sol.alg, interp, sol.retcode, sol.stats)
end

# `u` is a Dict of field => array, not a vector of states, as in MethodOfLines.
Base.length(A::FEMTimeSolution) = length(A.t)
Base.size(A::FEMTimeSolution) = (length(A.t),)
Base.ndims(::FEMTimeSolution) = 1
Base.axes(A::FEMTimeSolution) = (Base.OneTo(length(A.t)),)
Base.firstindex(::FEMTimeSolution) = 1
Base.lastindex(A::FEMTimeSolution) = length(A.t)
function Base.lastindex(::FEMSolution, ::Integer)
    throw(ArgumentError("`end` cannot be resolved in `sol[dv, inds...]`; index the field instead: `sol[dv][end, :]`."))
end

# Lazy for a time series, so that a periodic solution (whose `_full` copies) holds one folded vector at a time, not every saved one.
_states(A::FEMTimeSolution) = _states(A.disc_data, A.original_sol.u)
# A method of its own, so that the generator captures `md` and not the solution: its type, and with it the code of every
# read that consumes it, then does not depend on the solver's solution type, and the precompile workload covers it.
_states(md::FEMMetadata, saved) = (_full(md, U) for U in saved)
_states(A::FEMSteadySolution) = [_full(A.disc_data, A.original_sol.u)]
# `rows` holds one row per saved time.
_stack(A::FEMTimeSolution, f, rows) = _time_last(A.disc_data, f) ? reduce(hcat, rows) : permutedims(reduce(hcat, rows))
_stack(::FEMSteadySolution, f, rows) = only(rows)
_columns(A, f, values::AbstractMatrix, idxs) = _time_last(A.disc_data, f) ? values[idxs, :] : values[:, idxs]
_columns(A, f, values::AbstractVector, idxs) = values[idxs]

function _fieldinfo(md, s)
    SymbolicUtils.iscall(s) || return nothing
    i = findfirst(f -> isequal(SymbolicUtils.operation(Symbolics.unwrap(f.dv)), SymbolicUtils.operation(s)), md.fields)
    return i === nothing ? nothing : md.fields[i]
end

# Trace arguments come back from `arguments` wrapped as constants.
function _piece_arg(s)
    args = map(SymbolicUtils.unwrap_const, SymbolicUtils.arguments(s))
    i = findfirst(a -> a isa DomainSets.Domain, args)
    return i === nothing ? nothing : args[i]
end

# `_fieldinfo` matches the function name only; these check the arguments. A trace keeps the
# dependent variable's other arguments in place and replaces its coordinates by one piece,
# `u(t, Γ)` or `u(Γ, t)`.
_is_canonical(f::FieldInfo, s) = isequal(s, Symbolics.unwrap(f.dv))
function _is_trace(md, f::FieldInfo, s)
    spatial(a) = any(x -> isequal(a, Symbolics.unwrap(x)), md.x̄)
    dvargs = SymbolicUtils.arguments(Symbolics.unwrap(f.dv))
    i = findfirst(spatial, dvargs)
    i === nothing && return false
    expected = Any[dvargs[1:(i - 1)]..., :piece, filter(!spatial, dvargs[i:end])...]
    args = map(SymbolicUtils.unwrap_const, SymbolicUtils.arguments(s))
    length(args) == length(expected) || return false
    return all(((a, e),) -> e === :piece ? a isa DomainSets.Domain : isequal(a, e), zip(args, expected))
end

_fixed_args_message(ex, f::FieldInfo) = "$ex fixes arguments of $(f.dv); write the dependent variable as $(f.dv)"

# A dependent variable, or the field differentiated in `s`, at fixed arguments such as
# `u(t, 0, y)` is rejected rather than evaluated as the whole field.
function _reject_fixed(md, s)
    while SymbolicUtils.iscall(s) && SymbolicUtils.operation(s) isa Symbolics.Differential
        s = Symbolics.unwrap(only(SymbolicUtils.arguments(s)))
    end
    f = _fieldinfo(md, s)
    (f === nothing || _piece_arg(s) !== nothing || _is_canonical(f, s)) && return nothing
    throw(ArgumentError(_fixed_args_message(s, f)))
end

function _facetset(md, Γ)
    haskey(md.pieces, Γ) ||
        throw(ArgumentError("$Γ is not a boundary piece of this mesh; the pieces are $(collect(keys(md.pieces)))"))
    return Ferrite.getfacetset(_grid(md), md.pieces[Γ])
end

# `FacetIndex` has no `isless`.
_sorted_facets(md, Γ) = sort!(collect(_facetset(md, Γ)); by = fi -> (fi[1], fi[2]))

"""
    piece_nodes(sol, Γ)

Sorted vertex ids of the boundary piece `Γ`. They are the columns of `sol[u(t, Γ)]` and
`sol(t, Γ; dv)` (the rows of `sol[u(Γ, t)]` for a time-last `u(x, y, t)`), and they index
`sol[x]`, so `sol[x][piece_nodes(sol, Γ)]` are the coordinates of the trace values.
"""
piece_nodes(A::FEMSolution, Γ) = piece_nodes(A.disc_data, Γ)
function piece_nodes(md::FEMMetadata, Γ)
    grid = _grid(md)
    # The geometric interpolation's facet dofs are the facet's local nodes, mid-edge nodes included.
    facet_nodes = Ferrite.dirichlet_facetdof_indices(_geometry(md))
    ids = Int[]
    for fi in _sorted_facets(md, Γ)
        cell_nodes = Ferrite.getcells(grid, fi[1]).nodes
        append!(ids, (cell_nodes[i] for i in facet_nodes[fi[2]]))
    end
    return sort!(unique!(ids))
end

# A field as its `Symbol`/`String` name or as the dependent variable (`u`, `u(..)` or `u(t, x, y)`).
function _field_name(md::FEMMetadata, field)
    name = field isa Union{Symbol, AbstractString} ? Symbol(field) : begin
            s = Symbolics.unwrap(field)
            nameof(SymbolicUtils.iscall(s) ? SymbolicUtils.operation(s) : s)
        end
    any(f -> f.name === name, md.fields) ||
        throw(ArgumentError("$field is not a field of this discretization; the fields are $(map(f -> f.name, md.fields))"))
    return name
end

# A boundary piece of the discretization, or a facet set named by `String` or `Symbol`.
function _facetset_name(md::FEMMetadata, Γ)
    Γ isa Union{Symbol, AbstractString} || (_facetset(md, Γ); return md.pieces[Γ])
    name = String(Γ)
    haskey(_grid(md).facetsets, name) ||
        throw(ArgumentError("$(repr(name)) is not a facet set of the mesh; they are $(sort!(collect(keys(_grid(md).facetsets))))"))
    return name
end

"""
    facet_dofs(md::FEMMetadata, Γ, field) -> Vector{Int}

Sorted global dof indices of `field` on the boundary piece `Γ` (a piece of the discretization, or a
facet-set name as `String` or `Symbol`): every dof whose basis function is nonzero on a facet of
`Γ`, so for order 2 the mid-edge dofs as well as the vertices. `field` is the field name or its
dependent variable. These are the rows a boundary term on `Γ` enters, and the trace of the field
on `Γ` is determined by the values there. A field that lives in no cell next to `Γ` (a field on a
region) has no dofs there, and the result is empty.
"""
function facet_dofs(md::FEMMetadata, Γ, field)
    dh = _dh(md)
    name = _field_name(md, field)
    facets = Ferrite.getfacetset(_grid(md), _facetset_name(md, Γ))
    # Ferrite throws when no facet of the set lies in a cell that holds the field.
    any(fi -> _cell_range(dh, fi[1], name) !== nothing, facets) || return Int[]
    ch = Ferrite.ConstraintHandler(dh)
    Ferrite.add!(ch, Ferrite.Dirichlet(name, facets, Returns(0.0)))
    Ferrite.close!(ch)
    return sort!(copy(ch.prescribed_dofs))
end

"""
    dof_coordinates(md::FEMMetadata) -> Matrix{Float64}

`dim × ndofs` matrix whose column `d` is the coordinate of global dof `d` (Lagrange dofs are nodal,
so the field's value at that point is the dof value). Dofs of a field restricted to a region have
coordinates only where the field lives; this covers every dof of every field.
"""
function dof_coordinates(md::FEMMetadata)
    dh = _dh(md)
    dim = length(Ferrite.get_node_coordinate(first(Ferrite.getnodes(_grid(md)))))
    X = zeros(dim, Ferrite.ndofs(dh))
    for name in map(f -> f.name, md.fields), d in 1:dim
        a = fill(NaN, Ferrite.ndofs(dh))
        Ferrite.apply_analytical!(a, dh, name, x -> x[d])
        r = field_range(md.space, name)
        X[d, r] .= view(a, r)
    end
    return X
end

"""
    cell_dofs(md::FEMMetadata, field) -> Matrix{Int}

`nbasis × ncells` matrix of the global dofs of `field` in each cell, in the local order of the
field's interpolation (vertices first, as Ferrite numbers them). A discretization with regions
throws, since its fields do not live on every cell.
"""
function cell_dofs(md::FEMMetadata, field)
    name = _field_name(md, field)
    dh = _dh(md)
    (length(dh.subdofhandlers) == 1 && length(only(dh.subdofhandlers).cellset) == Ferrite.getncells(_grid(md))) ||
        throw(ArgumentError("cell_dofs needs a discretization without regions; this one has regions covering $(length(dh.subdofhandlers)) subdomains, not the whole mesh"))
    r = Ferrite.dof_range(dh, name)
    return stack(c -> Ferrite.celldofs(dh, c)[r], 1:Ferrite.getncells(_grid(md)))
end

function _facet_normal_flux(md, f::FieldInfo, Γ, U)
    dh = _dh(md)
    grid = _grid(md)
    geometry = _geometry(md)
    # The order grows with both interpolations: on a curved facet the integrand is rational in the facet coordinate.
    order = 2 * (_order(f.ip) + _order(geometry))
    fv = Ferrite.FacetValues(Ferrite.FacetQuadratureRule{Ferrite.getrefshape(f.ip)}(order), f.ip, geometry)
    return map(_sorted_facets(md, Γ)) do fi
        r = _cell_range(dh, fi[1], f.name)
        r === nothing && return convert(eltype(U), NaN)
        Ferrite.reinit!(fv, Ferrite.getcoordinates(grid, fi[1]), fi[2])
        u_cell = U[Ferrite.celldofs(dh, fi[1])[r]]
        flux = zero(eltype(U))
        area = 0.0
        for q in 1:Ferrite.getnquadpoints(fv)
            dΓ = Ferrite.getdetJdV(fv, q)
            flux += dot(Ferrite.function_gradient(fv, q, u_cell), Ferrite.getnormal(fv, q)) * dΓ
            area += dΓ
        end
        flux / area
    end
end

"""
    normal_flux(sol, dv, Γ)

Facet-mean outward normal derivative `∇u·n` of the field `dv` on every facet of the boundary
piece `Γ`, `nt × nfacets` (`nfacets × nt` for a time-last `u(x, y, t)`, a vector for a steady
solution). Facets are ordered by
`(cell, local facet)`. This is a post-processed flux, not the imposed boundary datum.
"""
function normal_flux(A::FEMSolution, dv, Γ)
    md = A.disc_data
    s = Symbolics.unwrap(dv)
    _reject_fixed(md, s)
    f = _fieldinfo(md, s)
    (f === nothing || !_is_canonical(f, s)) && throw(ArgumentError("$dv is not a dependent variable of this solution; they are $(A.dvs)"))
    return _stack(A, f, [_facet_normal_flux(md, f, Γ, U) for U in _states(A)])
end

# L2 projection of the cellwise gradient onto the field's own space, assembled and factorised once
# per field. Order 2p integrates both the mass matrix and the (p - 1)-degree gradient against
# p-degree tests.
function _gradient_projector(md, f::FieldInfo)
    qr = Ferrite.QuadratureRule{Ferrite.getrefshape(f.ip)}(2 * _order(f.ip))
    proj = Ferrite.L2Projector(f.ip, _grid(md); qr_lhs = qr, set = _field_cells(_dh(md), f.name))
    return (; proj, qr, cv = Ferrite.CellValues(qr, f.ip, _geometry(md)))
end

# Gradient component `d` of field `f` for dof vector `U`, projected and read at the vertices.
function _nodal_gradient(md, f::FieldInfo, d, U, projector)
    (; proj, qr, cv) = projector
    dh = _dh(md)
    qpvals = [zeros(eltype(U), Ferrite.getnquadpoints(cv)) for _ in 1:Ferrite.getncells(_grid(md))]
    for cell in Ferrite.CellIterator(dh, _field_cells(dh, f.name))
        Ferrite.reinit!(cv, cell)
        u_cell = U[Ferrite.celldofs(cell)[_cell_range(dh, Ferrite.cellid(cell), f.name)]]
        for q in 1:Ferrite.getnquadpoints(cv)
            qpvals[Ferrite.cellid(cell)][q] = Ferrite.function_gradient(cv, q, u_cell)[d]
        end
    end
    return _project_at_nodes(proj, qpvals, qr)
end

# Bound the table storage held for an entire gradient query.
const GRADIENT_TABLE_MAX_BYTES = 2^28
# The tables allocate less than they save from 4 states on Q2 quadrilaterals and 2 on P1 and P2 triangles; 8 leaves a margin.
const GRADIENT_TABLE_MIN_STATES = 8

# The dofs of field `f` and the gradient component `d` of its basis functions at the quadrature points of each of its
# `cells`, in the order `_nodal_gradient` reads them.
function _gradient_tables(md, f::FieldInfo, d, cv, cells)
    dh = _dh(md)
    nbasis, nq = Ferrite.getnbasefunctions(cv), Ferrite.getnquadpoints(cv)
    dofs, dφ = zeros(Int, nbasis, length(cells)), zeros(nbasis, nq, length(cells))
    for (k, cell) in enumerate(Ferrite.CellIterator(dh, cells))
        Ferrite.reinit!(cv, cell)
        dofs[:, k] .= Ferrite.celldofs(cell)[_cell_range(dh, Ferrite.cellid(cell), f.name)]
        for q in 1:nq, j in 1:nbasis
            dφ[j, q, k] = Ferrite.shape_gradient(cv, q, j)[d]
        end
    end
    return (; cells, dofs, dφ)
end

# `_nodal_gradient` from the tables, with the same products summed in the same order, so the result is identical.
function _tabulated_gradient!(qpvals, tables, U::AbstractVector{Float64}, projector)
    (; cells, dofs, dφ) = tables
    checkbounds(U, dofs)
    @inbounds for (k, c) in enumerate(cells), q in axes(dφ, 2)
        g = 0.0
        for j in axes(dφ, 1)
            g += dφ[j, q, k] * U[dofs[j, k]]
        end
        qpvals[c][q] = g
    end
    return _project_at_nodes(projector.proj, qpvals, projector.qr)
end

# `_nodal_gradient` of every state, tabulating the state-independent basis gradients once, at the first `Float64` state,
# when there are at least `GRADIENT_TABLE_MIN_STATES` states. `states` may be lazy: each is read once.
function _nodal_gradients(md, f::FieldInfo, d, states; max_bytes = GRADIENT_TABLE_MAX_BYTES)
    projector = _gradient_projector(md, f)
    cv = projector.cv
    cells = _field_cells(_dh(md), f.name)
    nbasis, nq = Ferrite.getnbasefunctions(cv), Ferrite.getnquadpoints(cv)
    tabulate = length(states) >= GRADIENT_TABLE_MIN_STATES && 8 * nbasis * (nq + 1) * length(cells) <= max_bytes
    buffers = nothing
    return map(states) do U
        (tabulate && U isa AbstractVector{Float64}) || return _nodal_gradient(md, f, d, U, projector)
        buffers === nothing && (buffers = (_gradient_tables(md, f, d, cv, cells), [zeros(nq) for _ in 1:Ferrite.getncells(_grid(md))]))
        return _tabulated_gradient!(buffers[2], buffers[1], U, projector)
    end
end

_project_at_nodes(proj, qpvals, qr) = Ferrite.evaluate_at_grid_nodes(proj, Ferrite.project(proj, qpvals, qr))
# Ferrite's projection assembles into real buffers, so complex data is projected part by part.
function _project_at_nodes(proj, qpvals::Vector{<:Vector{<:Complex}}, qr)
    re = _project_at_nodes(proj, [real.(v) for v in qpvals], qr)
    im = _project_at_nodes(proj, [imag.(v) for v in qpvals], qr)
    return complex.(re, im)
end

# Single-field mass matrix and Cholesky factorisation on a `DofHandler` we own (public Ferrite API only),
# so higher spatial derivatives can iterate L2 projections without touching `Ferrite.L2Projector` internals.
function _field_projector(md, f::FieldInfo)
    grid = _grid(md)
    cells = _field_cells(_dh(md), f.name)
    pdh = Ferrite.DofHandler(grid)
    sdh = Ferrite.SubDofHandler(pdh, Set(cells))
    Ferrite.add!(sdh, f.name, f.ip)
    Ferrite.close!(pdh)
    qr = Ferrite.QuadratureRule{Ferrite.getrefshape(f.ip)}(2 * _order(f.ip))
    cv = Ferrite.CellValues(qr, f.ip, _geometry(md))
    M = Ferrite.allocate_matrix(pdh)
    assembler = Ferrite.start_assemble(M)
    nb = Ferrite.getnbasefunctions(cv)
    Me = zeros(nb, nb)
    for cell in Ferrite.CellIterator(pdh, cells)
        Ferrite.reinit!(cv, cell)
        fill!(Me, 0.0)
        for q in 1:Ferrite.getnquadpoints(cv)
            dV = Ferrite.getdetJdV(cv, q)
            for i in 1:nb, j in 1:nb
                Me[i, j] += Ferrite.shape_value(cv, q, i) * Ferrite.shape_value(cv, q, j) * dV
            end
        end
        Ferrite.assemble!(assembler, Ferrite.celldofs(cell), Me)
    end
    return (; grid, dh = pdh, cells, cv, M = cholesky(Symmetric(M)))
end

_solve_mass(M, rhs) = M \ rhs
_solve_mass(M, rhs::AbstractVector{<:Complex}) = complex.(M \ real.(rhs), M \ imag.(rhs))

function _project_gradient_step(proj, src_dh, fname, d, U, rhs)
    (; grid, dh, cells, cv, M) = proj
    fill!(rhs, zero(eltype(rhs)))
    nb = Ferrite.getnbasefunctions(cv)
    nq = Ferrite.getnquadpoints(cv)
    re = zeros(eltype(rhs), nb)
    for c in cells
        Ferrite.reinit!(cv, Ferrite.getcoordinates(grid, c))
        u_cell = U[Ferrite.celldofs(src_dh, c)[_cell_range(src_dh, c, fname)]]
        fill!(re, zero(eltype(rhs)))
        for q in 1:nq
            g = Ferrite.function_gradient(cv, q, u_cell)[d]
            dV = Ferrite.getdetJdV(cv, q)
            for i in 1:nb
                re[i] += Ferrite.shape_value(cv, q, i) * g * dV
            end
        end
        dofs = Ferrite.celldofs(dh, c)
        for i in 1:nb
            rhs[dofs[i]] += re[i]
        end
    end
    return _solve_mass(M, rhs)
end

function _project_deriv(md, f::FieldInfo, dirs, U, proj)
    src_dh = _dh(md)
    cur = U
    T = float(eltype(U))
    rhs = zeros(T, Ferrite.ndofs(proj.dh))
    for d in dirs
        cur = _project_gradient_step(proj, src_dh, f.name, d, cur, rhs)
        src_dh = proj.dh
    end
    return cur
end

function _nodal_higher_derivs(md, f::FieldInfo, dirs, states)
    isempty(states) && return Vector{float(eltype(eltype(states)))}[]
    proj = _field_projector(md, f)
    return [Ferrite.evaluate_at_grid_nodes(proj.dh, _project_deriv(md, f, dirs, U, proj), f.name) for U in states]
end

# Any nesting of `Differential`s over a canonical dependent variable gives `(field, time_order, dirs)`
# with `dirs` listing spatial coordinate indices from innermost to outermost; anything else `nothing`.
# Symbolics folds `Dy(Dy(u))` into `Differential(y, 2)`, so the order is read, not the nesting.
function _derivkey(md, s)
    (SymbolicUtils.iscall(s) && SymbolicUtils.operation(s) isa Symbolics.Differential) || return nothing
    time_order = 0
    dirs = Int[]
    cur = s
    while SymbolicUtils.iscall(cur) && SymbolicUtils.operation(cur) isa Symbolics.Differential
        D = SymbolicUtils.operation(cur)
        var = Symbolics.unwrap(D.x)
        if md.time !== nothing && isequal(var, Symbolics.unwrap(md.time))
            time_order += D.order
        else
            d = findfirst(x -> isequal(Symbolics.unwrap(x), var), md.x̄)
            d === nothing && return nothing
            for _ in 1:(D.order)
                push!(dirs, d)
            end
        end
        cur = Symbolics.unwrap(only(SymbolicUtils.arguments(cur)))
    end
    f = _fieldinfo(md, cur)
    (f === nothing || !_is_canonical(f, cur)) && return nothing
    reverse!(dirs)
    return (f, time_order, dirs)
end

function _key_error(A, sym)
    throw(
        ArgumentError(
            "$sym is not a key of this solution. Index with an independent variable $(A.ivs), " *
                "a dependent variable $(A.dvs), a trace u(t, Γ) on a boundary piece, or a " *
                "derivative of a dependent variable with respect to $(A.ivs). Facet normal fluxes " *
                "come from sol[Dn_Γ(u(t, Γ))] or normal_flux(sol, dv, Γ), and the dof coefficients " *
                "from sol.original_sol[<array unknown>]."
        )
    )
end

function Base.getindex(A::FEMSolution, sym::Num)
    md = A.disc_data
    s = Symbolics.unwrap(sym)
    i = findfirst(iv -> isequal(Symbolics.unwrap(iv), s), A.ivs)
    i === nothing || return A.ivdomain[i]
    haskey(A.u, sym) && return A.u[sym]
    _reject_fixed(md, s)
    dk = _derivkey(md, s)
    if dk !== nothing
        f, time_order, dirs = dk
        states = time_order == 0 ? _states(A) : [_dofs_at(A, tk, time_order) for tk in A.t]
        if isempty(dirs)
            return _stack(A, f, [Ferrite.evaluate_at_grid_nodes(_dh(md), U, f.name) for U in states])
        elseif length(dirs) == 1
            return _stack(A, f, _nodal_gradients(md, f, only(dirs), states))
        else
            return _stack(A, f, _nodal_higher_derivs(md, f, dirs, states))
        end
    end
    if SymbolicUtils.iscall(s) && _is_normal_derivative(SymbolicUtils.operation(s))
        trace = Symbolics.unwrap(only(SymbolicUtils.arguments(s)))
        f = _fieldinfo(md, trace)
        Γ = _piece_arg(trace)
        (f === nothing || !_is_trace(md, f, trace) || !isequal(Γ, SymbolicUtils.operation(s).piece)) && _key_error(A, sym)
        return normal_flux(A, f.dv, Γ)
    end
    f = _fieldinfo(md, s)
    if f === nothing
        _is_expression(s) || _key_error(A, sym)
        compiled = _compile_observed(A, sym)
        fn, terms, kinds = compiled
        timed = A isa FEMTimeSolution
        # Evaluated time-first (`nt × nvertices`), then turned as the expression's fields declare.
        function value(term, kind)
            kind === :time && return A.t
            v = A[Num(term)]
            kind === :coord && return timed ? permutedims(v) : v
            return timed && _time_last(md, _leaf_field(md, term)) ? permutedims(v) : v
        end
        nv = Ferrite.getnnodes(_grid(md))
        out = _broadcast_observed(fn, timed ? (length(A.t), nv) : (nv,), map(value, terms, kinds))
        return _observed_time_last(A, sym, compiled) ? permutedims(out) : out
    end
    _is_trace(md, f, s) || throw(ArgumentError(_fixed_args_message(s, f)))
    Γ = _piece_arg(s)
    return _columns(A, f, A.u[Num(f.dv)], piece_nodes(md, Γ))
end

Base.getindex(A::FEMSolution, sym::Num, args...) = A[sym][args...]

function _dofs_at(A::FEMTimeSolution, t::Real, order::Int = 0)
    lo, hi = minmax(A.t[1], A.t[end])
    lo <= t <= hi || throw(DomainError(t, "outside the saved time span $(A.t[1]) .. $(A.t[end])"))
    order == 0 && return _full(A.disc_data, A.original_sol(t))
    A.dense || throw(
        ArgumentError(
            "time derivative of order $order requires a dense solution; solve without `saveat` so the solver keeps its dense interpolant"
        )
    )
    deriv = order == 1 ? A.original_sol(t, Val{1}) :
        order == 2 ? A.original_sol(t, Val{2}) :
        A.original_sol(t, Val{order})
    return _full_deriv(A.disc_data, deriv)
end

_axis(a) = a isa AbstractVector ? collect(a) : [a]

function _point_gradient(ph, md, f, d, U)
    dh = _dh(md)
    pv = Ferrite.PointValues(f.ip, _geometry(md))
    out = fill(convert(eltype(U), NaN), length(ph.cells))
    for (i, loc) in enumerate(Ferrite.PointIterator(ph))
        loc === nothing && continue
        r = _cell_range(dh, Ferrite.cellid(loc), f.name)
        r === nothing && continue
        Ferrite.reinit!(pv, loc)
        out[i] = Ferrite.function_gradient(pv, 1, U[Ferrite.celldofs(dh, Ferrite.cellid(loc))[r]])[d]
    end
    return out
end

# Scattered points `pts` and the shape their values take: vector arguments give a tensor product
# and scalar arguments drop their axis.
function _points(md, xs)
    if length(xs) == 1 && only(xs) isa AbstractVector{<:Ferrite.Vec}
        pts = collect(only(xs))
        return pts, (length(pts),)
    end
    length(xs) == length(md.x̄) ||
        throw(ArgumentError("expected $(length(md.x̄)) spatial arguments $(md.x̄), got $(length(xs))"))
    axes_ = map(_axis, xs)
    pts = vec([Ferrite.Vec{length(xs)}(Float64.(Tuple(c))) for c in Iterators.product(axes_...)])
    return pts, Tuple(length(a) for (a, x) in zip(axes_, xs) if x isa AbstractVector)
end

function _located(A::FEMSolution, pts, outside)
    ph = _handler(A.interp, pts)
    if outside === :error
        i = findfirst(isnothing, ph.cells)
        i === nothing || throw(DomainError(pts[i], "$(count(isnothing, ph.cells)) point(s) are outside the mesh"))
    elseif outside !== :nan
        throw(ArgumentError("outside must be :nan or :error, got $(repr(outside))"))
    end
    return ph
end

_trace_call(md, f::FieldInfo) = md.time === nothing ? "sol(Γ; dv = $(f.dv))" :
    _time_last(md, f) ? "sol(Γ, t; dv = $(f.dv))" : "sol(t, Γ; dv = $(f.dv))"

# The field `f`, time derivative order and spatial derivative directions `dirs` (innermost to outermost)
# that `dv` names; `(nothing, 0, Int[])` for an observed expression.
function _dvfield(A::FEMSolution, dv)
    md = A.disc_data
    s = Symbolics.unwrap(dv)
    _reject_fixed(md, s)
    dk = _derivkey(md, s)
    dk === nothing || return dk
    f = _fieldinfo(md, s)
    if f === nothing
        _is_expression(s) && return nothing, 0, Int[]
        throw(ArgumentError("dv = $dv is not a dependent variable or a derivative of one with respect to $(A.ivs); the dependent variables are $(A.dvs)"))
    end
    _is_canonical(f, s) ||
        throw(ArgumentError("dv = $dv is a trace; evaluate a trace as $(_trace_call(md, f))"))
    return f, 0, Int[]
end

# `states` holds one dof vector per requested time; `tshape` is `(nt,)` or `()`. The time axis of
# the result goes where field `f` declares its time argument.
function _evaluate(A::FEMSolution, states, tshape, xs, f, dirs, outside)
    md = A.disc_data
    if length(xs) == 1 && only(xs) isa DomainSets.Domain
        nodes = piece_nodes(md, only(xs))
        if isempty(states)
            return _time_last(md, f) ?
                Matrix{eltype(eltype(states))}(undef, length(nodes), 0) :
                Matrix{eltype(eltype(states))}(undef, 0, length(nodes))
        end
        rows = if isempty(dirs)
            [Ferrite.evaluate_at_grid_nodes(_dh(md), U, f.name)[nodes] for U in states]
        elseif length(dirs) == 1
            [v[nodes] for v in _nodal_gradients(md, f, only(dirs), states)]
        else
            [v[nodes] for v in _nodal_higher_derivs(md, f, dirs, states)]
        end
        return isempty(tshape) ? only(rows) : _stack(A, f, rows)
    end
    pts, pshape = _points(md, xs)
    ph = _located(A, pts, outside)
    out = Matrix{eltype(eltype(states))}(undef, length(states), length(pts))
    if isempty(dirs)
        for (k, U) in enumerate(states)
            out[k, :] .= Ferrite.evaluate_at_points(ph, _dh(md), U, f.name)
        end
    elseif length(dirs) == 1
        d = only(dirs)
        for (k, U) in enumerate(states)
            out[k, :] .= _point_gradient(ph, md, f, d, U)
        end
    else
        proj = _field_projector(md, f)
        for (k, U) in enumerate(states)
            out[k, :] .= Ferrite.evaluate_at_points(ph, proj.dh, _project_deriv(md, f, dirs, U, proj), f.name)
        end
    end
    return _shaped(out, tshape, pshape, _time_last(md, f))
end

# `out` is `nt × npoints`; the time axis goes last for a time-last result.
function _shaped(out, tshape, pshape, time_last)
    isempty((tshape..., pshape...)) && return out[1]
    !isempty(tshape) && time_last && return reshape(permutedims(out), (pshape..., tshape...))
    return reshape(out, (tshape..., pshape...))
end

const _CallArg = Union{Number, AbstractArray, DomainSets.Domain}

# Documented in docs/src/solution.md: a docstring on a call of SciMLBase's type has no
# binding of this package for Documenter to check against.
function (A::FEMTimeSolution)(args::Vararg{_CallArg}; dv = nothing, outside::Symbol = :nan)
    md = A.disc_data
    if dv === nothing
        allequal(_time_last(md, f) for f in md.fields) || throw(
            ArgumentError("the dependent variables $(A.dvs) put time in different argument positions; pass dv to choose one")
        )
        return map(d -> A(args...; dv = d, outside), A.dvs)
    end
    f, time_order, dirs = _dvfield(A, dv)
    compiled = f === nothing ? _compile_observed(A, dv) : nothing
    last_ = f === nothing ? _observed_time_last(A, dv, compiled) : _time_last(md, f)
    t = isempty(args) ? nothing : last_ ? last(args) : first(args)
    t isa Union{Real, AbstractVector{<:Real}} || throw(
        ArgumentError("the $(last_ ? "last" : "first") argument must be a time or a vector of times, as $(f === nothing ? "the dependent variables of $dv declare" : "$(f.dv) declares"); got $(repr(t))")
    )
    xs = last_ ? Base.front(args) : Base.tail(args)
    ts = _axis(t)
    states = [_dofs_at(A, tk, time_order) for tk in ts]
    tshape = t isa AbstractVector ? (length(t),) : ()
    f === nothing && return _evaluate_observed(A, ts, states, tshape, xs, compiled, last_, outside)
    return _evaluate(A, states, tshape, xs, f, dirs, outside)
end

function (A::FEMSteadySolution)(xs::Vararg{_CallArg}; dv = nothing, outside::Symbol = :nan)
    dv === nothing && return map(d -> A(xs...; dv = d, outside), A.dvs)
    f, _, dirs = _dvfield(A, dv)
    f === nothing && return _evaluate_observed(A, nothing, _states(A), (), xs, _compile_observed(A, dv), false, outside)
    return _evaluate(A, _states(A), (), xs, f, dirs, outside)
end

# Observed expressions (spec O9). Without `mtkcompile` there are no observed equations, so an
# expression is compiled once with `build_function` into a scalar function of its leaves (the
# fields, their derivatives, time and the coordinates) and broadcast over the
# leaves' values at every vertex or point; parameters are replaced by their PDESystem values.
_is_expression(s) = SymbolicUtils.iscall(s) && !(SymbolicUtils.operation(s) isa Symbolics.Differential)

function _observed_error(dv, why)
    throw(ArgumentError("cannot evaluate the expression $dv on this solution: $why"))
end

_check_field_call(dv, ex, f::FieldInfo) = _is_canonical(f, ex) || _observed_error(dv, _fixed_args_message(ex, f))

# Adds the leaves of `ex` to `terms` as `term => kind`, with kind `:field`, `:time` or `:coord`,
# and the value of each parameter to `params`.
function _observed_leaves!(terms, params, A, dv, ex)
    md = A.disc_data
    ex = SymbolicUtils.unwrap_const(Symbolics.unwrap(ex))
    ex isa Number && return nothing
    if md.time !== nothing && isequal(ex, Symbolics.unwrap(md.time))
        terms[ex] = :time
    elseif any(x -> isequal(ex, Symbolics.unwrap(x)), md.x̄)
        terms[ex] = :coord
    elseif _derivkey(md, ex) !== nothing
        terms[ex] = :field
    elseif SymbolicUtils.iscall(ex) && SymbolicUtils.operation(ex) isa Symbolics.Differential
        inner = ex
        while SymbolicUtils.iscall(inner) && SymbolicUtils.operation(inner) isa Symbolics.Differential
            inner = Symbolics.unwrap(only(SymbolicUtils.arguments(inner)))
        end
        f = _fieldinfo(md, inner)
        f === nothing || _piece_arg(inner) !== nothing || _check_field_call(dv, inner, f)
        _observed_error(dv, "$ex is not a derivative of a dependent variable with respect to $(join(A.ivs, ", "))")
    elseif (f = _fieldinfo(md, ex)) !== nothing
        _piece_arg(ex) === nothing ||
            _observed_error(dv, "it contains the trace $ex; an expression is evaluated at every vertex, so write $(f.dv) instead")
        _check_field_call(dv, ex, f)
        terms[ex] = :field
    elseif SymbolicUtils.issym(ex) || SymbolicUtils.issym(SymbolicUtils.operation(ex))
        # The front end requires a numeric value for every parameter of the PDESystem.
        ps = md.pdesys === nothing || md.pdesys.ps isa SciMLBase.NullParameters ? [] : md.pdesys.ps
        i = findfirst(p -> p isa Pair && isequal(Symbolics.unwrap(p.first), ex), ps)
        i === nothing && _observed_error(
            dv, "$ex is not a dependent variable, an independent variable or a parameter; the dependent variables are $(join(A.dvs, ", ")) and the independent variables $(join(A.ivs, ", "))"
        )
        params[ex] = ps[i].second
    else
        foreach(a -> _observed_leaves!(terms, params, A, dv, a), SymbolicUtils.arguments(ex))
    end
    return nothing
end

# `(fn, terms, kinds)`: `fn(values...)` evaluates `dv` given the value of each of `terms`.
function _compile_observed(A::FEMSolution, dv)
    terms, params = Dict{Any, Symbol}(), Dict{Any, Any}()
    _observed_leaves!(terms, params, A, dv, dv)
    leaves = collect(keys(terms))
    # Fixed names give an equal expression the same body, so the compiled function is reused.
    vars = [Symbolics.unwrap(Symbolics.variable(:leaf, i)) for i in eachindex(leaves)]
    body = substitute(Symbolics.unwrap(dv), merge(Dict{Any, Any}(zip(leaves, vars)), params))
    fn = Symbolics.build_function(body, vars...; expression = Val(false))
    return fn, leaves, [terms[l] for l in leaves]
end

# One call of `fn` per entry of an array of size `shape`; `values` broadcast against it.
_broadcast_observed(fn, shape, values) = broadcast((_, v...) -> fn(v...), falses(shape), values...)

_leaf_field(md, term) = (dk = _derivkey(md, term); dk === nothing ? _fieldinfo(md, term) : dk[1])

# Whether time goes last in the arrays of an expression: as its dependent variables declare or,
# when it names none, as all those of the system do.
function _observed_time_last(A::FEMSolution, dv, (_, terms, kinds))
    md = A.disc_data
    md.time === nothing && return false
    fields = [_leaf_field(md, term) for (term, kind) in zip(terms, kinds) if kind === :field]
    positions = unique(_time_last(md, f) for f in (isempty(fields) ? md.fields : fields))
    length(positions) == 1 || _observed_error(
        dv, "its dependent variables (all those of the system when it names none) put time in different argument positions; evaluate the time-first and the time-last parts separately"
    )
    return only(positions)
end

# Values on the points `xs` at the times `ts` of `states`, through the per-field point evaluation;
# coordinate-only expressions are `NaN` outside the mesh like field values.
function _evaluate_observed(A::FEMSolution, ts, states, tshape, xs, (fn, terms, kinds), time_last, outside)
    md = A.disc_data
    nt = length(states)
    if length(xs) == 1 && only(xs) isa DomainSets.Domain
        nodes = piece_nodes(md, only(xs))
        coords = [A[Num(x)][nodes] for x in md.x̄]
        pshape, lost = (length(nodes),), falses(length(nodes))
    else
        pts, pshape = _points(md, xs)
        lost = isnothing.(_located(A, pts, outside).cells)
        coords = [getindex.(pts, d) for d in eachindex(md.x̄)]
    end
    # The expression is evaluated only inside the mesh, where its domain (sqrt, log) may not
    # extend, and the output is floating point so that the outside points can hold NaN.
    inside = findall(!, lost)
    function value(term, kind)
        kind === :time && return ts
        kind === :coord && return permutedims(coords[findfirst(x -> isequal(term, Symbolics.unwrap(x)), md.x̄)][inside])
        dk = _derivkey(md, term)
        f, time_order, dirs = dk === nothing ? (_fieldinfo(md, term), 0, Int[]) : dk
        term_states = time_order == 0 ? states : [_dofs_at(A, tk, time_order) for tk in ts]
        v = _evaluate(A, term_states, (nt,), xs, f, dirs, outside)
        return (
            _time_last(md, f) ? permutedims(reshape(v, length(lost), nt)) :
                reshape(v, nt, length(lost))
        )[:, inside]
    end
    vals = _broadcast_observed(fn, (nt, length(inside)), map(value, terms, kinds))
    out = fill(eltype(vals) <: Number ? float(eltype(vals))(NaN) : NaN, nt, length(lost))
    out[:, inside] .= vals
    return _shaped(out, tshape, pshape, time_last)
end

_xml_escape(str) = replace(str, '&' => "&amp;", '<' => "&lt;", '>' => "&gt;", '"' => "&quot;", '\'' => "&apos;")

# A hand-written .pvd keeps WriteVTK, which Ferrite does not re-export publicly, out of the deps.
"""
    write_vtk(sol, base::AbstractString) -> String

Write one `.vtu` file per saved time, `"\$(base)_0001.vtu"` and so on, with every field as
point data, plus a ParaView collection `"\$(base).pvd"` that maps them to `sol.t`. Returns the
path of the `.pvd` file. A steady solution is written to the single file `"\$(base).vtu"`,
whose path is returned.
"""
function write_vtk(A::FEMTimeSolution, base::AbstractString)
    dh = _dh(A.disc_data)
    entries = String[]
    for (k, U) in enumerate(_states(A))
        name = "$(base)_$(lpad(k, 4, '0'))"
        Ferrite.VTKGridFile(name, dh) do vtk
            Ferrite.write_solution(vtk, dh, U)
        end
        push!(entries, "    <DataSet timestep=\"$(A.t[k])\" part=\"0\" file=\"$(_xml_escape(basename(name))).vtu\"/>")
    end
    pvd = base * ".pvd"
    write(
        pvd, """
        <?xml version="1.0"?>
        <VTKFile type="Collection" version="1.0" byte_order="LittleEndian">
          <Collection>
        $(join(entries, '\n'))
          </Collection>
        </VTKFile>
        """
    )
    return pvd
end

function write_vtk(A::FEMSteadySolution, base::AbstractString)
    dh = _dh(A.disc_data)
    Ferrite.VTKGridFile(base, dh) do vtk
        Ferrite.write_solution(vtk, dh, only(_states(A)))
    end
    return base * ".vtu"
end
