"""
    FEMSpace(grid, fields; dirichlet = (), periodic = (), quadrature = nothing, t0 = 0.0, regions = Dict(), hessians = false)

The Ferrite discrete space of a mesh discretization (spec §6.2-6.4). `fields` is an ordered collection of
`name => interpolation` pairs (or `name => interpolations` with one interpolation per reference shape for a
mesh with mixed cell shapes); after `renumber!(dh, DofOrder.FieldWise())` field `k` occupies a contiguous
block of the global dof vector, in declaration order. `dirichlet` is a collection of
`(field, facetset_name, g)` with `g(x, t)`. `periodic` is a collection of `(field, facetset_a, facetset_b)`
that identify the dofs of `field` on two facet sets that are translates of each other (see `periodic_ties`).
`tend` is the end time, with `t0` the range over which the Dirichlet data of a periodic class are checked for agreement. `quadrature` is the quadrature order shared by every field,
`2p` for the highest Lagrange order `p` by default (spec §5.6). The constraint handler is first
updated at `t0`, the initial time, since Dirichlet data need not be defined before it.

`regions` maps a field name to the name of a cell set of the grid: the field then lives only on those cells
(spec §6.2), through one `SubDofHandler` per distinct `(celltype, present_fields)` group. Fields not in `regions`
live on every cell. `hessians = true` builds the `CellValues` with `update_hessians = true`, which the SUPG
kernels need.

Fields: `grid`, `dh` (the `DofHandler`), `ch` (the closed `ConstraintHandler`), `fields` (names in
declaration order), `cellvalues` and `facetvalues` (`NamedTuple`s keyed by field, or per-`SubDofHandler` values
for a mesh with mixed cell types), `ranges` (global dof
range per field), `pieces` (piece name `=>` facet set name, for every facet set of the grid), `pattern`
(`allocate_matrix(dh, ch)` plus the entries of the periodic ties, to be copied for every operator) and `ties`
(`mirror => master` dofs of the periodic conditions) and `classes` (the prescribed dofs of each periodic class).
"""
struct _SubValues{T <: Tuple}
    values::T
end

struct FEMSpace{G, DH, CH, CV, FV, R <: NamedTuple, A} <:
    PDEBase.AbstractDiscreteSpace
    grid::G
    dh::DH
    ch::CH
    fields::Vector{Symbol}
    cellvalues::CV
    facetvalues::FV
    ranges::R
    pieces::Dict{Symbol, String}
    pattern::A
    gbuf::Vector{Float64}
    ties::Vector{Pair{Int, Int}}
    classes::DirichletClasses
    sdh_ips::Vector{Dict{Symbol, Ferrite.Interpolation}}
end

_order(::Ferrite.Interpolation{shape, order}) where {shape, order} = order

function _require_ip(ip::Ferrite.Interpolation, name, shape)
    Ferrite.getrefshape(ip) == shape ||
        throw(ArgumentError("the interpolation $ip for field $name is not on reference shape $shape"))
    return ip
end
function _require_ip(ips, name, shape)
    for ip in ips
        Ferrite.getrefshape(ip) == shape && return ip
    end
    throw(ArgumentError("field $name has no interpolation on reference shape $shape"))
end

function FEMSpace(
        grid::Ferrite.Grid, fields; dirichlet = (), periodic = (), quadrature::Union{Nothing, Int} = nothing,
        t0::Real = 0.0, tend::Real = t0, regions = Dict(), hessians::Bool = false
    )
    names = Symbol[first(f) for f in fields]
    ips = Tuple(last(f) for f in fields)
    allunique(names) || throw(ArgumentError("field names must be unique; got $(names)"))
    for (field, _, _) in dirichlet
        Symbol(field) in names ||
            throw(ArgumentError("Dirichlet condition on unknown field $(repr(Symbol(field))); fields are $(names)"))
    end
    check_facetsets(grid, [Symbol(set) for (_, set, _) in dirichlet])
    for (field, a, b) in periodic
        Symbol(field) in names ||
            throw(ArgumentError("periodic condition on unknown field $(repr(Symbol(field))); fields are $(names)"))
        check_facetsets(grid, [Symbol(a), Symbol(b)])
    end

    dh = _dofhandler(grid, names, ips, regions)
    # With regions, Ferrite lists the fields in sub-handler order, not declaration order; block k is field k.
    Ferrite.renumber!(dh, Ferrite.DofOrder.FieldWise([findfirst(==(f), names) for f in dh.field_names]))

    # `close!(ch)` calls `update!(ch, 0.0)` itself; until it returns, time-dependent data are evaluated at
    # `t0` instead. Time-independent `g(x)` is passed through for Ferrite's own arity detection.
    t0 = float(t0)
    closed = Ref(false)
    X = typeof(Ferrite.get_node_coordinate(grid, 1))
    ch = Ferrite.ConstraintHandler(dh)
    for (field, set, g) in dirichlet
        f = hasmethod(g, Tuple{X, typeof(t0)}) ? (x, t) -> g(x, closed[] ? t : t0) : g
        Ferrite.add!(ch, Ferrite.Dirichlet(Symbol(field), Ferrite.getfacetset(grid, String(set)), f))
    end
    Ferrite.close!(ch)
    closed[] = true
    Ferrite.update!(ch, t0)

    key = Tuple(names)
    sdh_ips = [
        Dict{Symbol, Ferrite.Interpolation}(
            names[k] => _require_ip(ips[k], names[k], Ferrite.getrefshape(Ferrite.getcelltype(sdh)))
                for k in eachindex(names) if names[k] in sdh.field_names
        ) for sdh in dh.subdofhandlers
    ]
    celltypes = unique(Ferrite.getcelltype(sdh) for sdh in dh.subdofhandlers)
    if length(celltypes) == 1
        CT = only(celltypes)
        shape = Ferrite.getrefshape(CT)
        ip_geo = Ferrite.geometric_interpolation(CT)
        field_ips = Tuple(_require_ip(ips[k], names[k], shape) for k in eachindex(names))
        order = something(quadrature, 2 * maximum(_order, field_ips))
        qr = Ferrite.QuadratureRule{shape}(order)
        fqr = Ferrite.FacetQuadratureRule{shape}(order)
        cellvalues = NamedTuple{key}(map(ip -> Ferrite.CellValues(qr, ip, ip_geo; update_hessians = hessians), field_ips))
        facetvalues = NamedTuple{key}(map(ip -> Ferrite.FacetValues(fqr, ip, ip_geo), field_ips))
    else
        all_ips = [ip for d in sdh_ips for ip in values(d)]
        order = something(quadrature, 2 * maximum(_order, all_ips))
        pairs = map(zip(dh.subdofhandlers, sdh_ips)) do (sdh, d)
            CT = Ferrite.getcelltype(sdh)
            shape = Ferrite.getrefshape(CT)
            ip_geo = Ferrite.geometric_interpolation(CT)
            qr = Ferrite.QuadratureRule{shape}(order)
            fqr = Ferrite.FacetQuadratureRule{shape}(order)
            cvs = NamedTuple{key}(Tuple(haskey(d, f) ? Ferrite.CellValues(qr, d[f], ip_geo; update_hessians = hessians) : nothing for f in names))
            fvs = NamedTuple{key}(Tuple(haskey(d, f) ? Ferrite.FacetValues(fqr, d[f], ip_geo) : nothing for f in names))
            (cvs, fvs)
        end
        cellvalues = _SubValues(Tuple(first.(pairs)))
        facetvalues = _SubValues(Tuple(last.(pairs)))
    end
    ranges = NamedTuple{key}(_global_ranges(dh, names))
    pieces = Dict(Symbol(name) => name for name in keys(grid.facetsets))
    owner = Dict{Int, Any}()
    for (field, set, g) in dirichlet, d in _piece_dofs(dh, Symbol(field), grid, set)
        owner[d] = (set, g)
    end
    times = range(t0, tend; length = 17)
    ties, classes = isempty(periodic) ? (Pair{Int, Int}[], DirichletClasses(Vector{Int}[], Dict{Int, Vector{Float64}}(), Dict{Int, String}(), Any[])) :
        periodic_ties(
            grid, dh, _dof_coordinates(grid, dh, names), [(Symbol(f), a, b) for (f, a, b) in periodic], ch.prescribed_dofs;
            dirichlet = owner, times
        )
    pattern = extend_pattern(Ferrite.allocate_matrix(dh, ch), ties, ch.prescribed_dofs)
    return FEMSpace(grid, dh, ch, names, cellvalues, facetvalues, ranges, pieces, pattern, zeros(Ferrite.ndofs(dh)), ties, classes, sdh_ips)
end

# One DofHandler for all fields on a single-cell-type grid, or one SubDofHandler per distinct
# (celltype, present_fields) group with regions or mixed cell types; a cell with no field is left out.
function _dofhandler(grid, names, ips, regions)
    dh = Ferrite.DofHandler(grid)
    if isempty(regions) && isconcretetype(Ferrite.getcelltype(grid))
        foreach((name, ip) -> Ferrite.add!(dh, name, ip), names, ips)
        return Ferrite.close!(dh)
    end
    cells = Dict{Symbol, Set{Int}}()
    for (field, set) in regions
        Symbol(field) in names ||
            throw(ArgumentError("region given for unknown field $(repr(Symbol(field))); fields are $(names)"))
        haskey(grid.cellsets, String(set)) || throw(
            ArgumentError("unknown cell set $(repr(Symbol(set))) for the region of field $(Symbol(field)); the mesh has cell sets $(join(sort(repr.(Symbol.(collect(keys(grid.cellsets))))), ", "))")
        )
        cells[Symbol(field)] = Set(Ferrite.getcellset(grid, String(set)))
        isempty(cells[Symbol(field)]) && throw(ArgumentError("the region $(repr(Symbol(set))) of field $(Symbol(field)) has no cells"))
    end
    groups = Dict{Tuple{DataType, Vector{Int}}, Vector{Int}}()
    for c in 1:Ferrite.getncells(grid)
        present = [k for (k, name) in enumerate(names) if !haskey(cells, name) || c in cells[name]]
        isempty(present) || push!(get!(groups, (Ferrite.getcelltype(grid, c), present), Int[]), c)
    end
    for key in sort!(collect(keys(groups)); by = ((ct, p),) -> (p, string(ct)))
        CT, present = key
        shape = Ferrite.getrefshape(CT)
        sdh = Ferrite.SubDofHandler(dh, groups[key])
        foreach(k -> Ferrite.add!(sdh, names[k], _require_ip(ips[k], names[k], shape)), present)
    end
    return Ferrite.close!(dh)
end

# FieldWise numbering makes each field one block; the blocks tiling 1:ndofs in order proves contiguity.
function _global_ranges(dh, names)
    ranges = map(Tuple(names)) do name
        lo, hi = typemax(Int), 0
        for sdh in dh.subdofhandlers
            name in sdh.field_names || continue
            local_range = Ferrite.dof_range(sdh, name)
            for cell in sdh.cellset
                for dof in view(Ferrite.celldofs(dh, cell), local_range)
                    lo, hi = min(lo, dof), max(hi, dof)
                end
            end
        end
        lo:hi
    end
    stops = (0, map(last, ranges)...)
    all(first(r) == stops[k] + 1 for (k, r) in enumerate(ranges)) && last(stops) == Ferrite.ndofs(dh) ||
        error("field-wise renumbering did not give contiguous blocks in declaration order: $(ranges)")
    return ranges
end

Ferrite.ndofs(space::FEMSpace) = Ferrite.ndofs(space.dh)

"""
    field_range(space::FEMSpace, name)

Global dof indices of field `name`, a contiguous `UnitRange`.
"""
function field_range(space::FEMSpace, name)
    haskey(space.ranges, Symbol(name)) ||
        throw(ArgumentError("unknown field $(repr(Symbol(name))); fields are $(space.fields)"))
    return space.ranges[Symbol(name)]
end

"""
    prescribed_dofs(space::FEMSpace)

Global indices of the Dirichlet dofs, in the `ConstraintHandler`'s order.
"""
prescribed_dofs(space::FEMSpace) = space.ch.prescribed_dofs

"""
    dirichlet_values!(vals, space::FEMSpace, t)

Fill `vals[i]` with the Dirichlet value at time `t` of dof `prescribed_dofs(space)[i]` and return `vals`.
"""
function dirichlet_values!(vals, space::FEMSpace, t)
    Ferrite.update!(space.ch, t)
    fill!(space.gbuf, 0)
    Ferrite.apply!(space.gbuf, space.ch)
    vals .= view(space.gbuf, prescribed_dofs(space))
    return vals
end
