# The PDESystem front end (spec §4.6, §5, §7): PDEBase classifies the conditions and analyses the
# strong form with its boundary conditions; this file projects with Galerkin, assembles with m1's
# driver and lowers to the numeric DAE path.
#
# This driver calls PDEBase's steps (make_pdesys_compatible, VariableMap, interface_errors,
# parse_bcs, split_ics_bcs, StrongForm.analyse) itself rather than through the generic
# `symbolic_discretize`, whose remaining hooks build an MTK system this numeric path does not use.
# Tracking: move to PDEBase's `symbolic_discretize` with hook methods once the numeric path builds
# its system through `generate_system` (PDEBase M0 release as the compat floor).

const _PERIODIC_FORM = "a condition relating traces on two boundary pieces must be a periodic pair of the form u(t, Γa) ~ u(t, Γb)"

_unwrap_arg(a) = SymbolicUtils.unwrap_const(unwrap(a))

# Calls `f` once on each distinct subexpression of `ex`: one that occurs many times is stored once, and following every
# occurrence takes time exponential in the depth of `c = sin(c) + cos(c)`.
function _walk(f, ex, seen = Base.IdSet{Any}(), skip = Returns(false))
    ex = _unwrap_arg(ex)
    ex in seen && return nothing
    push!(seen, ex)
    skip(ex) && return nothing
    f(ex)
    SymbolicUtils.iscall(ex) && foreach(a -> _walk(f, a, seen, skip), SymbolicUtils.arguments(ex))
    return nothing
end

# Pieces that the traces in `ex` are taken on.
function _trace_pieces(ex)
    pieces = []
    _walk(ex) do ex
        SymbolicUtils.iscall(ex) || return
        for a in SymbolicUtils.arguments(ex)
            a = _unwrap_arg(a)
            a isa PDEBase.BoundaryPiece && push!(pieces, a)
        end
    end
    return unique(pieces)
end

function _condition_pieces(bcs)
    pieces = []
    for eq in bcs
        append!(pieces, _trace_pieces(eq.lhs - eq.rhs))
        _walk(eq.lhs - eq.rhs) do ex
            SymbolicUtils.iscall(ex) && SymbolicUtils.operation(ex) isa PDEBase.NormalDerivative &&
                push!(pieces, SymbolicUtils.operation(ex).piece)
        end
    end
    return unique(pieces)
end

function _check_domains(pdesys, disc::FEMDiscretization)
    pairings = pdesys.domain
    i = findfirst(d -> d.domain isa PDEBase.MeshDomain, pairings)
    i === nothing && throw(
        ArgumentError(
            "the PDESystem has no spatial domain of the form (x, y) ∈ MeshDomain(mesh); " *
                "FEMDiscretization discretizes on a mesh"
        )
    )
    pairings[i].domain === disc.domain ||
        throw(ArgumentError("the PDESystem's MeshDomain is not the domain of the FEMDiscretization"))
    t = disc.time
    if t === nothing
        j = findfirst(d -> d.domain isa DomainSets.AbstractInterval, pairings)
        j === nothing || throw(
            ArgumentError(
                "the PDESystem pairs $(pairings[j].variables) with an interval, but the FEMDiscretization has no time " *
                    "variable; for a time-dependent problem write FEMDiscretization(Ω, $(pairings[j].variables))"
            )
        )
        return nothing
    end
    j = findfirst(d -> isequal(unwrap(d.variables), unwrap(t)), pairings)
    (j === nothing || !(pairings[j].domain isa DomainSets.AbstractInterval)) &&
        throw(ArgumentError("time $t must be paired with an interval, as in $t ∈ Interval(0.0, 1.0)"))
    return nothing
end

# Every unknown is a field on the mesh. A call of time alone, `v(t)`, is allowed only as a parameter with a numeric value.
function _check_time_only(pdesys, t, dvs)
    t === nothing && return nothing
    found = String[]
    function check(ex)
        SymbolicUtils.iscall(ex) && SymbolicUtils.issym(SymbolicUtils.operation(ex)) || return nothing
        args = SymbolicUtils.arguments(ex)
        length(args) == 1 && isequal(_unwrap_arg(only(args)), unwrap(t)) && push!(found, string(ex))
        return nothing
    end
    foreach(u -> check(_unwrap_arg(u)), dvs)
    given = _parameter_defaults(pdesys)
    skip(ex) = !isempty(given) && get(given, ex, nothing) isa Number
    seen = Base.IdSet{Any}()
    for eq in Iterators.flatten((pdesys.eqs, pdesys.bcs))
        _walk(check, eq.lhs - eq.rhs, seen, skip)
    end
    isempty(found) && return nothing
    throw(
        ArgumentError(
            "$(join(unique(found), ", ")) depends on time only, but unknowns that depend on time alone are not " *
                "supported: every unknown is a field on the mesh, so a lumped or global unknown cannot be coupled to the fields"
        )
    )
end

function PDEBase.interface_errors(pdesys::ModelingToolkit.PDESystem, v::PDEBase.VariableMap, disc::FEMDiscretization)
    _check_domains(pdesys, disc)
    dvs = PDEBase.depvars(v)
    ops = [_field_op(u) for u in dvs]
    for (kw, dict) in (("spaces", disc.spaces), ("regions", disc.regions))
        unknown = [k for k in keys(dict) if !any(op -> isequal(op, k), ops)]
        isempty(unknown) || throw(
            ArgumentError(
                "`$kw` has keys that are not dependent variables of the system: " *
                    "$(join(sort(string.(unknown)), ", ")); the dependent variables are $(join(sort(string.(dvs)), ", "))"
            )
        )
    end
    t = v.time
    _check_time_only(pdesys, t, dvs)
    for u in dvs
        args = SymbolicUtils.arguments(unwrap(u))
        t !== nothing && any(a -> isequal(a, t), args[2:(end - 1)]) &&
            throw(ArgumentError("time must be the first or the last argument of $u, as in u(t, x, y) or u(x, y, t)"))
    end
    grid = disc.domain.mesh
    if !isconcretetype(Ferrite.getcelltype(grid))
        unset = [u for u in PDEBase.depvars(v) if !haskey(disc.spaces, _field_op(u))]
        isempty(unset) || throw(
            ArgumentError(
                "the mesh has mixed cell types, so every dependent variable needs a space in " *
                    "`spaces`; $(join(unset, ", ")) has none"
            )
        )
        throw(ArgumentError("meshes with mixed cell types are not supported; use a mesh with a single cell type"))
    end
    check_facetsets(grid, [Γ.name for Γ in _condition_pieces(pdesys.bcs)])
    return nothing
end

# A condition on two pieces is a periodic pair `u(t, Γa) ~ u(t, Γb)` of one field (`u(Γa) ~ u(Γb)` without time); the
# pairs leave the conditions that PDEBase parses, as `(field, Γa, Γb)`. Both traces must take exactly the time variable
# (or nothing, for a steady system) besides the piece: any other time argument would be a different problem.
function _split_periodic(bcs, ctx, time)
    pairs, rest = Tuple{Int, Any, Any}[], []
    for eq in bcs
        length(_trace_pieces(eq.lhs - eq.rhs)) > 1 || (push!(rest, eq); continue)
        lhs, rhs = _unwrap_arg(eq.lhs), _unwrap_arg(eq.rhs)
        f = _field_index(ctx, lhs)
        (f !== nothing && _field_index(ctx, rhs) !== nothing && length(_trace_pieces(lhs)) == 1 && length(_trace_pieces(rhs)) == 1) ||
            throw(ArgumentError("$_PERIODIC_FORM: $eq"))
        f == _field_index(ctx, rhs) ||
            throw(ArgumentError("a periodic condition relates the traces of one field on two pieces, but $eq names two fields"))
        for trace in (lhs, rhs)
            others = [a for a in SymbolicUtils.arguments(trace) if !(_unwrap_arg(a) isa PDEBase.BoundaryPiece)]
            ok = time === nothing ? isempty(others) : length(others) == 1 && isequal(_unwrap_arg(only(others)), _unwrap_arg(time))
            ok || throw(
                ArgumentError(
                    "the trace $trace of the periodic condition $eq must take " *
                        (time === nothing ? "no time argument, as in u(Γa) ~ u(Γb), since the system is steady" : "the time variable $time as its only argument besides the piece, as in u($time, Γa) ~ u($time, Γb)") *
                        "; a fixed, shifted or scaled time is not supported"
                )
            )
        end
        push!(pairs, (f, only(_trace_pieces(lhs)), only(_trace_pieces(rhs))))
    end
    return pairs, rest
end

# A piece of a periodic pair carries no other condition on that field: the pair takes its place.
function _check_periodic_conflicts(periodic, an, ctx)
    for (f, Γa, Γb) in periodic, Γ in (Γa, Γb)
        for (kind, pieces) in (
                "Dirichlet" => [bc.piece for bc in an.essential if bc.field == f],
                "Neumann or Robin" => [bc.piece for bc in an.natural if bc.eq == f],
            )
            any(isequal(Γ), pieces) && throw(
                ArgumentError(
                    "$(nameof(ctx.ops[f])) has a periodic condition on $Γ and a $kind condition on the same piece; " *
                        "a periodic piece cannot carry another condition for that field"
                )
            )
        end
    end
    return nothing
end

function _boundary_map(bcs, v, disc)
    orders = Dict(x => PDEBase.d_orders(x, bcs) for x in PDEBase.all_ivs(v))
    return PDEBase.parse_bcs(bcs, v, orders, disc)
end

_field_index(ctx, ex) = SymbolicUtils.iscall(ex) ?
    findfirst(op -> isequal(op, SymbolicUtils.operation(ex)), ctx.ops) : nothing

_depends(ex, syms) = any(s -> any(isequal(unwrap(s)), Symbolics.get_variables(ex)), syms)

# Reorder the equations so that equation `f` is the one tested with field `f` (spec §5.4); a
# natural condition routed to equation `e` moves with it.
function _paired(an, eqs, ctx, disc)
    an.nfields == length(eqs) ||
        throw(ArgumentError("the system has $(length(eqs)) equations for $(an.nfields) dependent variables"))
    explicit = Dict{Int, Int}()
    for (eq, dv) in _lowered_options(disc.pairing)
        e = findfirst(x -> isequal(x, eq), eqs)
        e === nothing && throw(ArgumentError("pairing key $eq is not an equation of the system"))
        f = findfirst(op -> isequal(op, _field_op(dv)), ctx.ops)
        f === nothing && throw(ArgumentError("pairing value $dv is not a dependent variable of the system"))
        get!(explicit, e, f) == f ||
            throw(ArgumentError("the pairing keys name the equation $eq more than once, with different dependent variables"))
    end
    # A steady system has no time derivatives to pair by, so the unnamed equations take the
    # unnamed fields in declared order.
    if disc.time === nothing
        free = [f for f in eachindex(ctx.ops) if !(f in values(explicit))]
        for e in eachindex(eqs)
            haskey(explicit, e) || (explicit[e] = popfirst!(free))
        end
    end
    fields = StrongForm.pair_equations(an.mass, an.slots; pairing = explicit)
    order = invperm(fields)
    natural = [typeof(bc)(bc.piece, fields[bc.eq], bc.Φ) for bc in an.natural]
    return typeof(an)(
        an.slots, an.nfields, an.dim, an.strong[order], an.mass[order], an.flux[order],
        an.remainder[order], an.conormal[order], an.essential, natural, an.periodic
    )
end

function _slot_maps(ctx, slots)
    ivs = ctx.t === nothing ? ctx.sivs : [ctx.sivs; ctx.t]
    to_slots = Dict(unwrap(iv) => unwrap(s) for (iv, s) in zip(ivs, ctx.t === nothing ? slots.X : [slots.X; slots.T]))
    return to_slots, Dict(s => iv for (iv, s) in to_slots)
end

# τ(h, b) of a SUPG called as the user wrote it, in the names of the PDESystem: on the explicit `b`, whose ordinary
# numbers keep their types, or on `b` read from the equation renamed from its slots by `names`, with a constant entry
# as a number. The weak form and the parameter check both call τ through this, so it sees one representation of `b`.
function _user_τ(space::SUPG, h, b, names)
    user_b = space.b === nothing ? map(bd -> fold(Num(substitute(bd, names))), b) : map(fold, space.b)
    return space.τ(h, user_b)
end

function _slotted(space::SUPG, ctx, slots)
    to_slots, from_slots = _slot_maps(ctx, slots)
    slot(ex) = substitute(ex, to_slots)
    # τ is called on a fresh symbol for hK (a coordinate may be named like a slot), and one simultaneous substitution
    # puts the result onto the slots.
    function τ_of(hK, b)
        h = Symbolics.variable(gensym(:hK))
        return substitute(_user_τ(space, h, b, from_slots), Dict(to_slots..., unwrap(h) => unwrap(hK)))
    end
    τ = space.τ isa Function ? τ_of : slot(space.τ)
    return SUPG(τ, space.b === nothing ? nothing : map(slot, space.b))
end

# τ and b are compiled into the kernels as functions of the coordinates, time and hK only, so they cannot name a
# parameter, whose value the kernels would not see. On the slots a parameter and a coordinate named like each other's
# slot look alike, and the PDESystem may use the name of a state or test slot, so τ and b are checked in the names of
# the PDESystem: an inferred `b` renamed from its slots and τ given a fresh hK. A parameter slot still in τ or `b` there
# was written by hand, and the kernels bind it to a parameter unless it is also the name of a coordinate or time.
function _check_supg(space, an, ctx)
    test = TestSlots(an.dim)
    to_slots, from_slots = _slot_maps(ctx, an.slots)
    params = [ctx.params; filter(P -> !haskey(to_slots, unwrap(P)), an.slots.P)]
    named = merge(from_slots, Dict(unwrap(P) => unwrap(p) for (P, p) in zip(an.slots.P, ctx.params)))
    h = Symbolics.variable(gensym(:hK))
    for e in eachindex(an.flux)
        b = streamline_velocity(space, an, e)
        b === nothing && continue
        τ = space.τ isa Function ? _user_τ(space, h, b, named) : space.τ
        space.b === nothing && (b = map(bd -> substitute(bd, named), b))
        any(ex -> _depends(unwrap(Num(ex)), params), (τ, b...)) && throw(
            ArgumentError(
                "SUPG: equation $e has τ = $(substitute(τ, Dict(unwrap(h) => unwrap(test.hK)))) and " *
                    "b·∇v = $(sum(b[d] * test.W[d] for d in 1:(an.dim))), " *
                    "which reference parameters of the PDESystem; " *
                    "τ and b must be numbers or expressions in the coordinates, time and hK, so write the parameter's value"
            )
        )
    end
    return nothing
end

function _check_terms(wf)
    for term in vcat(wf.volume, wf.facet)
        term.kind in (:mass, :bilinear) && term.timedep && throw(
            ArgumentError("time-dependent coefficients in the mass or stiffness operator are not supported: equation $(term.eq) has $(term.integrand)")
        )
    end
    return nothing
end

function _parameter_defaults(pdesys)
    ps = pdesys.ps isa SciMLBase.NullParameters ? () : pdesys.ps
    return Dict{Any, Any}(unwrap(p.first) => p.second for p in ps if p isa Pair)
end

function _parameter_values(pdesys, ctx)
    given = _parameter_defaults(pdesys)
    return map(ctx.params) do p
        haskey(given, p) && given[p] isa Number ||
            throw(ArgumentError("parameter $p needs a numeric value in the PDESystem, as $p => value"))
        Float64(given[p])
    end
end

function _space(disc, ctx, analysis, dirichlet, periodic, pvals, t0, tend)
    grid = disc.domain.mesh
    shape = Ferrite.getrefshape(Ferrite.getcelltype(grid))
    names = Symbol[nameof(op) for op in ctx.ops]
    ips = [get(disc.spaces, op, Ferrite.Lagrange{shape, 1}()) for op in ctx.ops]
    for (name, ip) in zip(names, ips)
        Ferrite.getrefshape(ip) == shape ||
            throw(ArgumentError("the interpolation $ip is not on the reference shape $shape of the mesh cells"))
        applicable(Ferrite.getnbasefunctions, ip) ||
            throw(ArgumentError("Ferrite does not implement the interpolation $ip for field $name"))
    end
    bcs = [
        (names[bc.field], String(bc.piece.name), (x, t) -> g(x, t, pvals))
            for (bc, (_, _, g)) in zip(analysis.essential, dirichlet)
    ]
    regions = Dict(names[f] => String(disc.regions[op].name) for (f, op) in enumerate(ctx.ops) if haskey(disc.regions, op))
    _check_region_pieces(grid, regions, names, analysis, periodic)
    for (f, Γa, Γb) in periodic
        ips[f] isa Ferrite.Lagrange || throw(
            ArgumentError(
                "$(names[f]) has a periodic condition on $Γa and $Γb but the space $(ips[f]) is not a nodal Lagrange space; " *
                    "periodic conditions are supported for scalar Lagrange spaces only, since other spaces (such as edge elements) " *
                    "need orientation signs across the periodic map"
            )
        )
    end
    pairs = [(names[f], String(Γa.name), String(Γb.name)) for (f, Γa, Γb) in periodic]
    space = FEMSpace(
        grid, names .=> ips; dirichlet = bcs, periodic = pairs, quadrature = disc.quadrature, t0, tend, regions,
        hessians = disc.test_space isa SUPG
    )
    return space, names, ips
end

# A condition on a field restricted to a region must lie on the region: Ferrite would otherwise drop the facets
# outside it without a word.
function _check_region_pieces(grid, regions, names, analysis, periodic)
    conditions = [
        [(bc.field, bc.piece) for bc in analysis.essential]; [(bc.eq, bc.piece) for bc in analysis.natural];
        [(f, Γ) for (f, Γa, Γb) in periodic for Γ in (Γa, Γb)]
    ]
    for (f, Γ) in conditions
        haskey(regions, names[f]) || continue
        cells = Ferrite.getcellset(grid, regions[names[f]])
        all(fi -> fi[1] in cells, Ferrite.getfacetset(grid, String(Γ.name))) || throw(
            ArgumentError(
                "the condition on $(names[f]) on $Γ has facets outside the region :$(regions[names[f]]) of $(names[f]); " *
                    "a field on a region takes conditions only on pieces whose facets belong to the region's cells"
            )
        )
    end
    return nothing
end

# Nodal coordinates of every dof; Lagrange interpolation of `x_d` gives them exactly.
_dof_coordinates(space) = _dof_coordinates(space.grid, space.dh, space.fields)
function _dof_coordinates(grid, dh, names)
    dim = _meshdim(grid)
    comps = map(1:dim) do d
        a = zeros(Ferrite.ndofs(dh))
        for name in names
            Ferrite.apply_analytical!(a, dh, name, x -> x[d])
        end
        a
    end
    return [Ferrite.Vec{dim}(ntuple(d -> comps[d][i], dim)) for i in 1:Ferrite.ndofs(dh)]
end

# The Dirichlet values at `t` are evaluated from the symbolic data rather than through the
# ConstraintHandler so that `dirichlet_rates` can differentiate them; like Ferrite, the condition
# added last wins on a dof shared by two pieces.
function _dirichlet_values(space, dirichlet, coords, pvals, t0)
    owner = zeros(Int, Ferrite.ndofs(space.dh))
    for (i, (Γ, f, _)) in enumerate(dirichlet)
        ch = Ferrite.ConstraintHandler(space.dh)
        Ferrite.add!(ch, Ferrite.Dirichlet(space.fields[f], Ferrite.getfacetset(space.grid, String(Γ.name)), (x, t) -> 0.0))
        Ferrite.close!(ch)
        owner[ch.prescribed_dofs] .= i
    end
    gs = [g for (_, _, g) in dirichlet]
    dofs = prescribed_dofs(space)
    position = Dict(d => k for (k, d) in enumerate(dofs))
    function values!(out, t)
        foreach(((k, d),) -> out[k] = gs[owner[d]](coords[d], t, pvals), enumerate(dofs))
        check_agreement(space.classes, d -> out[position[d]], t)
        return out
    end
    return values!, values!(zeros(length(dofs)), t0)
end

# Source-only assembly through m1's cell loop: the time-dependent load is re-evaluated at every
# residual call, where assembling zero M and K blocks would dominate. A `LinearOp` without M and K
# assemblers only scatters `Fe`.
_finish_cell!(op::LinearOp{Nothing, Nothing}, dofs) = (Ferrite.assemble!(op.F, dofs, op.Fe); nothing)

"Write `F = −∫source` of the `:source` kernels at time `t` into `F`."
function assemble_sources!(F, ctx::AssemblyContext, kernels, p, t)
    fill!(F, 0)
    ne = _max_ndofs(ctx.dh)
    op = LinearOp(nothing, nothing, F, zeros(ne, ne), zeros(ne, ne), zeros(eltype(F), ne))
    _assemble!(op, ctx, _split(ctx, kernels, (:source,))..., p, t)
    return F
end

# The bilinear terms of one equation integrated against a constant test function, per trial dof. `magnitude` bounds
# the quadrature contributions summed into `signed`, so roundoff from cancellation is judged on that dof's own scale.
struct BalanceOp
    signed::Vector{Float64}
    magnitude::Vector{Float64}
    se::Vector{Float64}
    me::Vector{Float64}
end

_sized(op::BalanceOp, n) = op
_start_cell!(op::BalanceOp, dofs) = (fill!(op.se, 0); fill!(op.me, 0); nothing)
function _finish_cell!(op::BalanceOp, dofs)
    for (i, d) in enumerate(dofs)
        op.signed[d] += op.se[i]
        op.magnitude[d] += op.me[i]
    end
    return nothing
end

function _kernel!(op::BalanceOp, k, ::Val{E}, vals, xs, ranges::NTuple{NF}, p, t) where {E, NF}
    isempty(ranges[E]) && return nothing
    ve = vals[E]
    for q in 1:Ferrite.getnquadpoints(ve)
        dΩ = Ferrite.getdetJdV(ve, q)
        X = Ferrite.spatial_coordinate(ve, q, xs)
        dim = length(X)
        c = k.coeffs(X, t, _normal(ve, q, X), p)
        for b in 1:NF
            cu, g0 = c[b], NF + (b - 1) * dim
            cg = sum(d -> abs(c[g0 + d]), 1:dim)
            iszero(cu) && iszero(cg) && continue
            for (j, col) in enumerate(ranges[b])
                ∇φ = Ferrite.shape_gradient(vals[b], q, j)
                op.se[col] += (cu * Ferrite.shape_value(vals[b], q, j) + sum(d -> c[g0 + d] * ∇φ[d], 1:dim)) * dΩ
                op.me[col] += (abs(cu) + cg * sum(abs, ∇φ)) * abs(dΩ)
            end
        end
    end
    return nothing
end

function _balance_coefficients(balance, slots)
    state = [slots.U; slots.G]
    coeffs = [checked_derivative(Num(balance), s) for s in state]
    reconstructed = sum(coeffs .* state)
    isequal(_unwrap_arg(Symbolics.expand(balance - reconstructed)), 0) || return nothing
    return coeffs
end

function _total_derivative(coeffs, slots)
    n, dim = length(slots.U), length(slots.X)
    for b in 1:n
        divergence = sum(Symbolics.derivative(coeffs[n + (b - 1) * dim + d], slots.X[d]) for d in 1:dim)
        isequal(_unwrap_arg(Symbolics.simplify(Symbolics.expand(coeffs[b] - divergence))), 0) || return false
    end
    return true
end

function _flux_coefficients(coeffs, slots)
    n, dim = length(slots.U), length(slots.X)
    flux = [Num(0) for _ in 1:(n * (1 + dim))]
    for b in 1:n
        flux[b] = sum(coeffs[n + (b - 1) * dim + d] * slots.N[d] for d in 1:dim)
    end
    return flux
end

function _assemble_balance(groups, ctx, pvals, ties)
    n, ne = Ferrite.ndofs(ctx.dh), _max_ndofs(ctx.dh)
    op = BalanceOp(zeros(n), zeros(n), zeros(ne), zeros(ne))
    _assemble!(op, ctx, (), Tuple(groups), pvals, 0.0)
    for (m, s) in ties
        op.signed[s] += op.signed[m]
        op.magnitude[s] += op.magnitude[m]
    end
    return op
end

# Whether the rows of equation `f` sum to zero for every free dof, with tied dofs summed into their master.
function _redundant_rows(f, terms, test_rules, slots, ctx, free, ties, pvals)
    facet_groups, flux_groups = [], []
    pieces = Dict{Any, Any}(ctx.facetsets)
    boundary = _boundary_facets(ctx.dh.grid)
    pieces[:steady_boundary] = boundary
    rctx = AssemblyContext(ctx.dh, ctx.fields, ctx.cellvalues, ctx.facetvalues, pieces)
    for (term, ex) in terms
        term.eq == f || continue
        balance = Symbolics.expand(substitute(ex, test_rules))
        isequal(_unwrap_arg(balance), 0) && continue
        term.kind === :nonlinear && return false
        coeffs = _balance_coefficients(balance, slots)
        coeffs === nothing && return false
        if term isa FacetTerm
            compiled = compile_tuple(coeffs, (slots.X, slots.T, slots.N, slots.P))
            k = (; eq = f, coeffs = compiled)
            push!(facet_groups, (rctx.facetsets[term.piece], (k,), term.piece))
        else
            _total_derivative(coeffs, slots) || return false
            compiled = compile_tuple(_flux_coefficients(coeffs, slots), (slots.X, slots.T, slots.N, slots.P))
            k = (; eq = f, coeffs = compiled)
            push!(flux_groups, (boundary, (k,), :steady_boundary))
        end
    end
    n = Ferrite.ndofs(ctx.dh)
    free_mask = falses(n)
    free_mask[free] .= true
    if !isempty(facet_groups)
        op = _assemble_balance(facet_groups, rctx, pvals, ties)
        any(d -> free_mask[d] && !iszero(op.signed[d]), 1:n) && return false
    end
    isempty(flux_groups) && return true
    op = _assemble_balance(flux_groups, rctx, pvals, ties)
    return all(d -> !free_mask[d] || abs(op.signed[d]) <= 128 * eps(Float64) * op.magnitude[d], 1:n)
end

function _steady_pins!(prescribed, wf, fields, ctx, ties, coords, pvals, pins)
    slots = wf.analysis.slots
    rules = Dict{Any, Any}(unwrap(P) => v for (P, v) in zip(slots.P, pvals))
    terms = [(t, substitute(unwrap(t.integrand), rules)) for t in [wf.volume; wf.facet] if t.kind in (:bilinear, :nonlinear)]
    shift = Symbolics.variable(gensym(:shift))
    taken = [prescribed; first.(ties)]
    free = setdiff(1:Ferrite.ndofs(ctx.dh), taken)
    test_rules = Dict{Any, Any}(unwrap(w) => 0 for w in wf.test.W)
    test_rules[unwrap(wf.test.V)] = 1
    unpinned = Symbol[]
    for (f, (name, r)) in enumerate(fields)
        U = unwrap(slots.U[f])
        invariant = !isempty(r) && !any(in(r), prescribed) && all(terms) do (_, ex)
            !_depends(ex, (U,)) || isequal(
                _unwrap_arg(Symbolics.simplify(Symbolics.expand(substitute(ex, Dict(U => U + shift)) - ex))), 0
            )
        end
        if !haskey(pins, f)
            invariant && push!(unpinned, name)
            continue
        end
        invariant || throw(ArgumentError("cannot pin $(name): its constant is already fixed or its shift invariance cannot be proven, because of a Dirichlet condition on it, a weak reaction, or a nonlinear term in its value"))
        _redundant_rows(f, terms, test_rules, slots, ctx, free, ties, pvals) ||
            throw(ArgumentError("cannot pin $(name): replacing one of its equation rows is unsupported; row redundancy could not be established from the weak form"))
        point = pins[f]
        push!(prescribed, argmin(d -> sum(k -> (coords[d][k] - point[k])^2, eachindex(point)), intersect(r, free)))
    end
    isempty(unpinned) || @warn "the steady problem is singular: no condition fixes the constant of $(join(unpinned, ", ")), so a solution is determined only up to an additive constant (and has none if the data are incompatible). Pin one point with `FEMDiscretization(…; pin = [$(first(unpinned)) => point])` or add a Dirichlet condition"
    return nothing
end

function _operators(space, wf, names, dirichlet, pvals, t0, timedep_dirichlet, steady, pins)
    kernels = emit_kernels(wf)
    # `emit_kernels` sums the terms sharing an equation, kind and piece, so a kernel is dynamic when any of its terms is.
    terms = [[(t, nothing) for t in wf.volume]; [(t, t.piece) for t in wf.facet]]
    dynamic_keys = Set((t.eq, t.kind, piece) for (t, piece) in terms if t.kind === :source && t.timedep)
    timedep = [(eq, kind, piece) in dynamic_keys for (eq, kind, piece, _) in fused_terms(wf)]
    static = Tuple(k for (k, td) in zip(kernels, timedep) if !td)
    dynamic = Tuple(k for (k, td) in zip(kernels, timedep) if td)
    pieces = Dict(bc.piece => space.pieces[bc.piece.name] for bc in wf.analysis.natural)
    ctx = AssemblyContext(space.dh, space.fields, space.cellvalues, space.facetvalues, pieces)
    n = Ferrite.ndofs(space.dh)
    M, K, F = copy(space.pattern), copy(space.pattern), zeros(n)
    assemble_linear!(M, K, F, ctx, static, pvals; t = t0)
    load = isempty(dynamic) ? F : (out, t) -> (assemble_sources!(out, _fresh_values(ctx), dynamic, pvals, t); out .+= F)
    nonlinear = any(k -> k.kind === :nonlinear, kernels) ?
        FEMNonlinear(NonlinearOperator(_fresh_values(ctx), kernels; pattern = space.pattern), pvals) : nothing
    coords = _dof_coordinates(space)
    values!, values0 = _dirichlet_values(space, dirichlet, coords, pvals, t0)
    fields = [name => field_range(space, name) for name in names]
    prescribed = copy(prescribed_dofs(space))
    if steady
        _steady_pins!(prescribed, wf, fields, ctx, space.ties, coords, pvals, pins)
        append!(values0, zeros(length(prescribed) - length(values0)))
    end
    ops = FEMOperators(
        M, K, load, fields; prescribed, dirichlet_values = timedep_dirichlet ? values! : values0, nonlinear, ties = space.ties
    )
    raw = (; M, K, load, nonlinear = nonlinear !== nothing, prescribed, dirichlet_values = values0, timedep_dirichlet)
    return ops, coords, raw
end

function _initial_values(ics, ctx, space, coords, an, names, pvals)
    u0 = zeros(Ferrite.ndofs(space.dh))
    first_condition = zeros(Int, length(names))
    first_values = Dict{Int, Vector{Float64}}()
    params = Dict{Any, Any}(p => v for (p, v) in zip(ctx.params, pvals))
    for (i, ic) in enumerate(ics)
        ex = unwrap(ic.lhs - ic.rhs)
        calls = Any[]
        _walk(e -> _field_index(ctx, e) === nothing || push!(calls, e), ex)
        length(unique(calls)) == 1 ||
            throw(ArgumentError("initial condition $ic must give the initial value of one dependent variable"))
        call = first(calls)
        f = _field_index(ctx, call)
        z = Symbolics.variable(gensym(:ic))
        r = substitute(Num(ex), Dict(call => z))
        a = Symbolics.derivative(r, z)
        (_depends(a, [z]) || isequal(a, 0)) && throw(ArgumentError("initial condition $ic must be linear in $(Num(call))"))
        value = substitute(-substitute(r, Dict(z => 0)) / a, params)
        fun = Symbolics.build_function(value, ctx.sivs...; expression = Val(false))
        name = names[f]
        dofs = field_range(space, name)
        previous = first_condition[f]
        reference = nothing
        if iszero(previous)
            first_condition[f] = i
        else
            reference = get!(first_values, f) do
                u0[dofs]
            end
        end
        for (j, d) in enumerate(dofs)
            nodal_value = convert(eltype(u0), fun(coords[d]...))
            isfinite(nodal_value) ||
                throw(ArgumentError("initial condition $ic is not finite at the node coordinate $(Tuple(coords[d])): $nodal_value"))
            if reference !== nothing && !isapprox(nodal_value, reference[j]; atol = 1.0e-8, rtol = 1.0e-8)
                throw(ArgumentError("initial conditions $(ics[previous]) and $ic give different values for $name at the node coordinate $(Tuple(coords[d]))"))
            end
            u0[d] = nodal_value
        end
    end
    for (f, op) in enumerate(ctx.ops)
        !iszero(first_condition[f]) || !any(m -> _depends(m, [an.slots.Ud[f]]), an.mass) ||
            throw(ArgumentError("$op has a time derivative but no initial condition"))
    end
    return u0
end

# Boundary facets that carry no condition for a field whose equation has a flux get the natural zero-flux condition
# silently, which hides a forgotten piece. A piece is covered for a field by a Dirichlet condition on that field, a
# Neumann or Robin condition in its equation, a periodic pair, or an entry in `disc.natural`.
function _check_boundary_conditions(disc::FEMDiscretization, an, ctx, periodic)
    disc.boundary_check === :off && return nothing
    grid = disc.domain.mesh
    boundary = _boundary_facets(grid)
    facetsets = Dict(name => Set(Ferrite.getfacetset(grid, String(name))) for name in _facetset_names(grid))
    lines = String[]
    for (f, op) in enumerate(ctx.ops)
        all(c -> isequal(c, 0), an.conormal[f]) && continue
        covered = Set{Ferrite.FacetIndex}()
        for name in [disc.natural; [bc.piece.name for bc in an.essential if bc.field == f]; [bc.piece.name for bc in an.natural if bc.eq == f]; [Γ.name for (g, Γa, Γb) in periodic if g == f for Γ in (Γa, Γb)]]
            union!(covered, facetsets[name])
        end
        cells = haskey(disc.regions, op) ? Set(Ferrite.getcellset(grid, String(disc.regions[op].name))) : nothing
        open = Set(fi for fi in boundary if fi ∉ covered && (cells === nothing || fi[1] in cells))
        isempty(open) && continue
        pieces = [(name, length(intersect(open, set))) for (name, set) in sort!(collect(facetsets); by = first)]
        listed = ["Γ_$name ($n facets)" for (name, n) in pieces if n > 0]
        unnamed = length(setdiff(open, union(Set{Ferrite.FacetIndex}(), values(facetsets)...)))
        unnamed > 0 && push!(listed, "$unnamed facets in no piece")
        push!(lines, "  $(nameof(op)): $(length(open)) of $(length(boundary)) boundary facets have no condition: $(join(listed, ", "))")
    end
    isempty(lines) && return nothing
    msg = "boundary facets with no condition get the natural zero-flux condition:\n" * join(lines, "\n") *
        "\nDeclare them with `FEMDiscretization(…; natural = [pieces])` or a zero Neumann condition, or set `boundary_check = :off`"
    disc.boundary_check === :error && throw(ArgumentError(msg))
    @warn msg
    return nothing
end

# Warn once per call when an algebraic saddle-point field (zero own diagonal block in K, coupled both ways to
# another field) uses a Lagrange space of order <= that of the coupled field, such as the default P1/P1 or Q1/Q1
# for Stokes or Navier-Stokes.
function _check_equal_order_saddle(ops::FEMOperators, ips, selfnonlinear)
    nf = length(ops.fields)
    nf < 2 && return nothing
    n = size(ops.K, 1)
    free = trues(n)
    free[ops.prescribed] .= false
    free[first.(ops.ties)] .= false
    row_field = zeros(Int, n)
    has_free = falses(nf)
    has_mass = falses(nf)
    for (f, (_, r)) in enumerate(ops.fields), i in r
        free[i] || continue
        row_field[i] = f
        has_free[f] = true
        ops.differential_vars[i] && (has_mass[f] = true)
    end
    coupled = falses(nf, nf)
    rv, vals = rowvals(ops.K), nonzeros(ops.K)
    for (g, (_, grange)) in enumerate(ops.fields), col in grange, k in nzrange(ops.K, col)
        iszero(vals[k]) && continue
        f = row_field[rv[k]]
        f != 0 && (coupled[f, g] = true)
    end
    lines = String[]
    for (f, (fname, _)) in enumerate(ops.fields)
        fip = ips[f]
        fip isa Ferrite.Lagrange || continue
        (!has_free[f] || fname in selfnonlinear || has_mass[f] || coupled[f, f]) && continue
        forder = _order(fip)
        bad = [
            "$(ops.fields[g][1]) ($(ips[g]))" for g in 1:nf
                if g != f && has_free[g] && ips[g] isa Ferrite.Lagrange && _order(ips[g]) <= forder &&
                coupled[f, g] && coupled[g, f]
        ]
        isempty(bad) && continue
        push!(lines, "  $fname ($fip) paired with $(join(bad, ", "))")
    end
    isempty(lines) && return nothing
    shape = Ferrite.getrefshape(first(ips))
    @warn "saddle-point system uses equal- or lower-order Lagrange spaces, which are not inf-sup (LBB) stable and " *
        "there is no pressure stabilisation (e.g. PSPG):\n" * join(lines, "\n") *
        "\nPass an inf-sup-stable pair in `FEMDiscretization(…; spaces = Dict(…))`, such as Taylor-Hood " *
        "$(Ferrite.Lagrange{shape, 2}()) for the primal/velocity fields and $(Ferrite.Lagrange{shape, 1}()) for the multiplier/pressure."
    return nothing
end

function _lower(pdesys, disc::FEMDiscretization)
    _check_domains(pdesys, disc)
    lowered, spans = _lowered_system(pdesys)
    sys, replaced = PDEBase.make_pdesys_compatible(lowered)
    v = PDEBase.VariableMap(sys, disc; replaced_vars = replaced)
    PDEBase.interface_errors(sys, v, disc)
    ctx = StrongForm.SlotContext(sys, v)
    periodic, bcs = _split_periodic(sys.bcs, ctx, disc.time)
    boundarymap = _boundary_map(bcs, v, disc)
    ics, _ = PDEBase.split_ics_bcs(boundarymap, v, disc)
    strong = StrongForm.analyse(sys, v, boundarymap; ibp = _lowered_options(disc.ibp, spans))
    an = _paired(strong, lowered.eqs, ctx, disc)
    isempty(an.periodic) || throw(ArgumentError(_PERIODIC_FORM))
    _check_periodic_conflicts(periodic, an, ctx)
    test_space = disc.test_space isa SUPG ? _slotted(disc.test_space, ctx, an.slots) : disc.test_space
    disc.test_space isa SUPG && _check_supg(disc.test_space, an, ctx)
    wf = weak_form(an; test_space)
    steady = disc.time === nothing
    _check_terms(wf)
    disc.test_space isa SUPG && any(term -> term.kind === :nonlinear, wf.volume) && throw(
        ArgumentError("SUPG stabilises linear terms only, but the system has a nonlinear term; use test_space = Galerkin()")
    )
    pvals = _parameter_values(sys, ctx)
    dirichlet = emit_dirichlet(an)
    t0, t1 = steady ? (0.0, 0.0) : v.intervals[v.time]
    space, names, ips = _space(disc, ctx, an, dirichlet, periodic, pvals, t0, t1)
    _check_boundary_conditions(disc, an, ctx, periodic)
    timedep = findfirst(bc -> _depends(bc.g, [an.slots.T]), an.essential)
    disc.dirichlet === :eliminate && timedep !== nothing && throw(
        ArgumentError(
            "dirichlet = :eliminate needs Dirichlet data that are constant in time, but the condition on boundary piece " *
                "$(an.essential[timedep].piece.name) depends on time; use the default dirichlet = :algebraic"
        )
    )
    disc.dirichlet === :eliminate && !isempty(periodic) && throw(
        ArgumentError("dirichlet = :eliminate does not support periodic conditions; use the default dirichlet = :algebraic")
    )
    all(k -> any(isequal(k), ctx.ops), keys(disc.pin)) || throw(ArgumentError("pin must name a dependent variable of the system"))
    pins = Dict(f => disc.pin[op] for (f, op) in enumerate(ctx.ops) if haskey(disc.pin, op))
    ops, coords, raw = _operators(space, wf, names, dirichlet, pvals, t0, timedep !== nothing, steady, pins)
    u0 = _initial_values(Equation[b.eq for b in ics], ctx, space, coords, an, names, pvals)
    dirichlet_values!(view(u0, ops.prescribed), ops.load, t0)
    for (m, s) in ops.ties
        u0[m] = u0[s]
    end
    selfnonlinear = Set(names[f] for f in 1:an.nfields if _nonlinear_in_own_field(wf, an, f))
    _check_equal_order_saddle(ops, ips, selfnonlinear)
    elimination = nothing
    unknown_u0 = u0
    if disc.dirichlet === :eliminate
        ops, elimination = eliminate_dirichlet(ops)
        unknown_u0 = u0[elimination.free]
    end
    iv = disc.time
    unknowns = map(ops.fields) do (name, r)
        steady ? only(@variables $name[1:length(r)]) : only(@variables $name(iv)[1:length(r)])
    end
    unknown_of = Dict(zip(first.(ops.fields), unknowns))
    fields = [
        FieldInfo(dv, name, get(unknown_of, name, nothing), ip)
            for (dv, name, ip) in zip(StrongForm.declared_fields(sys, v), names, ips)
    ]
    pieces = Dict{Any, String}(Γ => String(Γ.name) for Γ in PDEBase.boundarypieces(disc.domain))
    md = FEMMetadata(space, iv, v.x̄, fields, pieces, pdesys; u0, elimination)
    parameters = [q => v for (q, v) in zip(ctx.params, pvals)]
    return (; ops, u0 = unknown_u0, tspan = (t0, t1), md, iv, unknowns, name = nameof(pdesys), parameters, selfnonlinear, raw, full_u0 = u0)
end

# The parameters of a steady problem as a symbolic container, so `remake(prob; p = [k => 3.0])` resolves `k` to its
# slot in `p` and reaches the same check as `remake(prob; p = [3.0])`, instead of leaving `p` unchanged.
struct SteadyParameters
    syms::Vector{Any}
end

SymbolicIndexingInterface.parameter_symbols(sys::SteadyParameters) = sys.syms
SymbolicIndexingInterface.is_parameter(sys::SteadyParameters, sym) = parameter_index(sys, sym) !== nothing
SymbolicIndexingInterface.parameter_index(sys::SteadyParameters, sym) = findfirst(q -> isequal(q, sym), sys.syms)
SymbolicIndexingInterface.variable_symbols(::SteadyParameters) = []
SymbolicIndexingInterface.is_variable(::SteadyParameters, sym) = false
SymbolicIndexingInterface.variable_index(::SteadyParameters, sym) = nothing
SymbolicIndexingInterface.is_independent_variable(::SteadyParameters, sym) = false
SymbolicIndexingInterface.independent_variable_symbols(::SteadyParameters) = []
SymbolicIndexingInterface.is_time_dependent(::SteadyParameters) = false
SymbolicIndexingInterface.is_observed(::SteadyParameters, sym) = false
SymbolicIndexingInterface.constant_structure(::SteadyParameters) = true

# `K u + N(u, t0) - F` with the Dirichlet rows `u_d - g_d`: `K` holds `e_d`, `F` holds `g_d` and `N` is zero there.
function _steady_problem(parts; kwargs...)
    (; ops) = parts
    t0 = first(parts.tspan)
    F = load!(zeros(length(parts.u0)), ops.load, t0)
    N = ops.nonlinear
    syms = [q for (q, _) in parts.parameters]
    assembled = [v for (_, v) in parts.parameters]
    check_parameters(p) = isempty(syms) || check_assembled_values(syms, assembled, p)
    function f!(res, u, p)
        check_parameters(p)
        mul!(res, ops.K, u)
        res .-= F
        N === nothing || add_nonlinear!(res, N, u, t0)
        return nothing
    end
    function jac!(J, u, p)
        check_parameters(p)
        check_pattern(J, ops.K, "the Jacobian")
        copyto!(nonzeros(J), nonzeros(ops.K))
        N === nothing || add_nonlinear_jacobian!(J, N, u, t0)
        return nothing
    end
    f = SciMLBase.NonlinearFunction{true}(f!; jac = jac!, jac_prototype = copy(ops.K), sys = isempty(syms) ? nothing : SteadyParameters(syms))
    return SciMLBase.NonlinearProblem{true}(f, parts.u0, isempty(syms) ? SciMLBase.NullParameters() : copy(assembled), parts.md; kwargs...)
end

"""
    discretize(pdesys::PDESystem, disc::FEMDiscretization; kwargs...)

Discretize `pdesys` with `disc` and return the `DAEProblem` `M du + K u + N(u, t) = F(t)` of
the Galerkin operators, with Dirichlet rows `u_d = g_d(t)` as algebraic equations (or, with
`dirichlet = :eliminate`, restricted to the free dofs), a sparse
analytic Jacobian (the nonlinear part `N` from the terms whose coefficients depend on the
state, with its symbolic tangent) and the `FEMMetadata` as its `problem_type`, so `solve` returns a
`PDETimeSeriesSolution` (`SciMLBase.wrap_sol` of the solver's solution). Nothing calls
`mtkcompile`; anything it cannot discretize raises. A `disc` without a time variable lowers instead to the steady
`NonlinearProblem` documented under `NonlinearProblem(pdesys, disc)`. Keywords are passed to
the `DAEProblem` after `disc.kwargs`, so a keyword given here wins; the keywords the discretization sets (`iv`, `unknowns`, `du0`, `coordinate`,
`name`, `parameters`) are rejected, and so are `tspan` (the `PDESystem`'s time domain), `u0` (its
initial conditions; use `remake(prob; u0)`), `p` (its parameter defaults) and `differential_vars`
(computed from the weak form). The problem carries an `abstol` vector when `disc.algebraic_abstol`
applies (see [`FEMDiscretization`](@ref)). Any other SciML problem or solver keyword (`saveat`,
`tstops`, `callback`, ...) is forwarded. Further positional arguments, a first argument that is not
a `PDESystem`, and an equation, domain or boundary condition the discretization does not support
raise an `ArgumentError` before the operators are assembled.
[`symbolic_discretize`](@ref SciMLBase.symbolic_discretize(::ModelingToolkit.PDESystem, ::FEMDiscretization))
returns the symbolic system of the same discretization.

The Dirichlet rows are linear with identity Jacobian rows, so a Newton step with a current
Jacobian satisfies them exactly. OrdinaryDiffEq's BDF methods reuse the Jacobian across
step-size changes and then rescale the Newton step, which leaves these rows off by about the
solver tolerance; `DFBDF(nlsolve = NLNewton(new_W_dt_cutoff = 0))` refreshes it on every step
size change and holds `u(t, Γ) ~ g(t)` to round-off.
"""
function SciMLBase.discretize(pdesys::ModelingToolkit.PDESystem, disc::FEMDiscretization; kwargs...)
    _check_reserved(kwargs)
    parts = _lower(pdesys, disc)
    disc.time === nothing && return _steady_problem(parts; disc.kwargs..., kwargs...)
    kwargs = merge(disc.kwargs, values(kwargs))
    return numeric_dae_problem(
        parts.ops, parts.u0, parts.tspan, parts.md;
        iv = parts.iv, unknowns = parts.unknowns, name = parts.name, parameters = parts.parameters, kwargs...,
        _abstol(disc.algebraic_abstol, parts.ops, parts.selfnonlinear, get(kwargs, :abstol, nothing))...
    )
end

# An algebraic field whose own unknowns are absent from its equation (the pressure in the continuity equation) is
# fixed only through the other fields, which makes the DAE index 2. The nonlinear Jacobian shares K's pattern and
# says nothing about which blocks are zero, so a field in `selfnonlinear`, whose equation has a nonlinear term in
# the field itself (0 = v² − u), counts as present.
function _index2(ops::FEMOperators, selfnonlinear)
    free = trues(size(ops.K, 1))
    free[ops.prescribed] .= false
    free[first.(ops.ties)] .= false   # the identification rows of a periodic pair are not part of the saddle structure
    return any(ops.fields) do (name, r)
        rows = filter(i -> free[i], r)
        !isempty(rows) && !(name in selfnonlinear) && !any(ops.differential_vars[rows]) && iszero(ops.K[rows, r])
    end
end

# Whether a nonlinear term of equation `f` (paired with field `f`) reads field `f`'s value, gradient or Hessian.
function _nonlinear_in_own_field(wf, an, f)
    d = an.dim
    own = [an.slots.U[f]; an.slots.G[((f - 1) * d + 1):(f * d)]; an.slots.H[((f - 1) * d * d + 1):(f * d * d)]]
    return any(term -> term.kind === :nonlinear && term.eq == f && _depends(unwrap(term.integrand), own), [wf.volume; wf.facet])
end

# The `abstol` keyword of the `DAEProblem` (see `FEMDiscretization`'s `algebraic_abstol`); empty when none is set.
function _abstol(algebraic, ops, selfnonlinear, abstol)
    algebraic === :auto && (algebraic = _index2(ops, selfnonlinear) ? 1.0e8 : nothing)
    (algebraic === nothing || !(abstol isa Union{Nothing, Real})) && return (;)
    differential = something(abstol, 1.0e-6)
    return (; abstol = [d ? differential : algebraic for d in ops.differential_vars])
end

function SciMLBase.DAEProblem(pdesys::ModelingToolkit.PDESystem, disc::FEMDiscretization; kwargs...)
    Base.depwarn("`DAEProblem(pdesys, disc)` is deprecated, use `discretize(pdesys, disc)` instead", :DAEProblem)
    return _daeproblem(pdesys, disc; kwargs...)
end

_daeproblem(pdesys, disc; kwargs...) =
    disc.time === nothing ?
    throw(
        ArgumentError(
            "the FEMDiscretization has no time variable, so it lowers to a NonlinearProblem, not a DAEProblem; " *
            "call discretize(pdesys, disc)"
        )
    ) : SciMLBase.discretize(pdesys, disc; kwargs...)

"""
    NonlinearProblem(pdesys::PDESystem, disc::FEMDiscretization; kwargs...)

Deprecated: use `discretize(pdesys, disc; kwargs...)`, which returns the same problem.

Discretize the steady `pdesys` with a `disc` that has no time variable and return the
`NonlinearProblem` `K u + N(u) - F = 0` of the Galerkin operators, with Dirichlet rows
`u_d - g_d` as algebraic equations, the sparse analytic Jacobian `K + ∂N/∂u` and the
`FEMMetadata` as its `problem_type`, so `solve` returns a `PDENoTimeSolution`. `N` holds the
terms whose coefficients depend on the state, as on the time-dependent path; without them
Newton solves the problem in one step.

The initial guess `u0` is zero, with the Dirichlet data `g_d` wherever the problem's unknown
vector holds Dirichlet dofs; a steady `PDESystem` has no initial conditions. To start Newton
elsewhere, `remake(prob; u0)` with a vector laid out like `prob.u0`, the problem's unknown
vector (with the default `dirichlet = :algebraic` it holds every dof, and field `name`
occupies `FiniteElementMethod.field_range(prob.problem_type.space, name)`).
Keywords are passed to the `NonlinearProblem` after `disc.kwargs`; the keywords
`iv`, `unknowns`, `du0`, `coordinate`, `name`, `parameters`, `tspan`, `u0`, `p` and
`differential_vars` are rejected, as for the `DAEProblem`.
"""
function SciMLBase.NonlinearProblem(pdesys::ModelingToolkit.PDESystem, disc::FEMDiscretization; kwargs...)
    Base.depwarn("`NonlinearProblem(pdesys, disc)` is deprecated, use `discretize(pdesys, disc)` instead", :NonlinearProblem)
    return _nonlinearproblem(pdesys, disc; kwargs...)
end

function _nonlinearproblem(pdesys, disc; kwargs...)
    disc.time === nothing || throw(
        ArgumentError(
            "the FEMDiscretization has the time variable $(disc.time), so it lowers to a DAEProblem; " *
                "for a steady problem write FEMDiscretization(Ω) without a time variable"
        )
    )
    return SciMLBase.discretize(pdesys, disc; kwargs...)
end

SciMLBase.discretize(::ModelingToolkit.PDESystem, ::FEMDiscretization, arg, args...; kwargs...) =
    throw(ArgumentError("discretize(pdesys, disc; kwargs...) takes no further positional arguments; got $(length(args) + 1)"))

SciMLBase.discretize(x, ::FEMDiscretization, args...; kwargs...) =
    throw(ArgumentError("FEMDiscretization discretizes a ModelingToolkit.PDESystem; got $(typeof(x))"))

"""
    symbolic_discretize(pdesys::PDESystem, disc::FEMDiscretization; kwargs...)

Return `(sys, tspan)`, the shape PDEBase and MethodOfLines return, for the discretization that
`discretize(pdesys, disc; kwargs...)` builds: it runs the same code path, so it assembles the
Galerkin operators, and returns the `DAEProblem`'s `prob.f.sys` and `prob.tspan`. `sys` is the
completed `ModelingToolkit.System` of [`FiniteElementMethod.fem_system`](@ref), whose unknowns are
the arrays of field values, with the operators as parameters and the `FEMMetadata` (the
problem's `problem_type`) attached for rebuilding the solution; `tspan` is the time interval of
`pdesys`. Keywords are passed to that problem construction as for `discretize`,
so the reserved keywords raise the same `ArgumentError`. Further positional arguments raise an
`ArgumentError`.

A steady `disc` (no time variable) raises an `ArgumentError`: its `NonlinearProblem` is built
from a numeric `NonlinearFunction` with no `System`, so there is no symbolic system describing
it; call `discretize(pdesys, disc)` for the `NonlinearProblem`.
"""
function SciMLBase.symbolic_discretize(pdesys::ModelingToolkit.PDESystem, disc::FEMDiscretization, args...; kwargs...)
    isempty(args) || throw(
        ArgumentError(
            "symbolic_discretize(pdesys, disc; kwargs...) takes no further positional arguments; got $(length(args))"
        )
    )
    disc.time === nothing && throw(
        ArgumentError(
            "a steady FEMDiscretization builds no symbolic System, so it has no symbolic_discretize; " *
                "call discretize(pdesys, disc) for its NonlinearProblem"
        )
    )
    prob = SciMLBase.discretize(pdesys, disc; kwargs...)
    return prob.f.sys, prob.tspan
end

"""
    operators(pdesys::PDESystem, disc::FEMDiscretization; periodic_identification = false) -> NamedTuple

The assembled Galerkin operators of `discretize(pdesys, disc)` as plain data, for a caller that
builds its own system around them (such as a component with boundary ports). Returns

  - `M`, `K`: the mass and stiffness matrices with one sparsity pattern, before any Dirichlet row
    is replaced, so a caller can impose its own conditions or read reactions from them;
  - `F`: the load vector, the volume sources and natural boundary data, without Dirichlet values;
  - `fields`: `name => dof range` per field, in declared order;
  - `differential_vars`: rows of `M` with a nonzero entry;
  - `prescribed`, `dirichlet_values`: the dofs of the `PDESystem`'s Dirichlet conditions, followed by
    the dofs of the `pin` of the discretization, and their values (the rows `M` and `K` would have replaced);
  - `u0`: the initial dof vector, with the Dirichlet values on the prescribed dofs. It always has
    every dof, also under `dirichlet = :eliminate`, where the `DAEProblem`'s own `u0` holds the
    free dofs only;
  - `metadata`: the [`FEMMetadata`](@ref), for [`facet_dofs`](@ref),
    [`dof_coordinates`](@ref) and [`cell_dofs`](@ref).

It is the linear, time-independent case only, and anything else raises an `ArgumentError`: a
nonlinear term ("operators returns linear operators only, but the PDESystem has nonlinear
terms"), a time-dependent source ("operators needs time-independent sources, but a source
depends on time") and time-dependent Dirichlet data ("operators needs Dirichlet data that are
constant in time"). Parameters are substituted by their values, as for the `DAEProblem`.

By default a periodic condition `u(t, Γa) ~ u(t, Γb)` that ties dofs raises an `ArgumentError`
("operators does not support periodic conditions"); a pair whose dofs are all prescribed ties
none and is accepted, with the fields above as given. With `periodic_identification = true`,
periodic conditions are accepted under the pairing, bijection, master and Dirichlet-agreement rules
of `discretize`. `M`, `K` and `F` stay the operators over all dofs; the identification is returned
in two further fields, after those above:

  - `P`: a sparse `ndofs × n_independent` matrix with one column per dof that is not tied to
    another (each periodic class master and each untied dof, in dof order) and a 1 in each row for
    the column of that dof's master. Without periodic pairs it is the identity;
  - `tied`: the sorted dofs that are not the master of their periodic class, including the prescribed
    members of a class beyond its master.

`P' * M * P`, `P' * K * P` and `P' * F` are the periodic system. It is the condensation `discretize`
uses: the row of each tied dof is added to its master's row (`discretize` then replaces the tied
row by `u_tied - u_master`, and skips the sum into a prescribed master, whose row the Dirichlet
condition replaces). Dirichlet conditions are not imposed on `P' * K * P`: a master is a prescribed
dof of its class when it has one, and the other prescribed dofs of a class share its column, so
`prescribed` indexes columns of `P` through `findfirst(!iszero, P[d, :])`, and `u0` is the dof vector with each tied dof equal to its master.
Values at periodically equivalent dofs that agree only within the agreement tolerance are replaced by the master's, in
`u0` and in `dirichlet_values`, so `P * c == u0` for `c = u0[masters]`. This replacement happens only with
`periodic_identification = true`.

The reduced free equations agree with `discretize` when prescribed values are exactly equal within each periodic class.
For data that agree only within tolerance, the reduced system uses the class master's value, while `discretize` retains
each prescribed value. The free equations can therefore differ.
"""
function operators(pdesys::ModelingToolkit.PDESystem, disc::FEMDiscretization; periodic_identification::Bool = false)
    parts = _lower(pdesys, disc)
    (; M, K, load, nonlinear, prescribed, dirichlet_values, timedep_dirichlet) = parts.raw
    nonlinear && throw(ArgumentError("operators returns linear operators only, but the PDESystem has nonlinear terms"))
    load isa AbstractVector || throw(ArgumentError("operators needs time-independent sources, but a source depends on time"))
    timedep_dirichlet && throw(ArgumentError("operators needs Dirichlet data that are constant in time"))
    periodic_identification || isempty(parts.md.space.ties) ||
        throw(ArgumentError("operators does not support periodic conditions; use discretize, or pass periodic_identification = true"))
    differential_vars = falses(size(M, 1))
    for (k, i) in enumerate(rowvals(M))
        iszero(nonzeros(M)[k]) || (differential_vars[i] = true)
    end
    md = parts.md
    fields = [f.name => field_range(md.space, f.name) for f in md.fields]
    ops = (;
        M = copy(M), K = copy(K), F = copy(load), fields, differential_vars, prescribed = copy(prescribed),
        dirichlet_values = copy(dirichlet_values), u0 = parts.full_u0, metadata = md,
    )
    periodic_identification || return ops
    ties = class_ties(md.space.ties, md.space.classes)
    u0, dirichlet_values = copy(ops.u0), ops.dirichlet_values
    position = Dict(d => i for (i, d) in enumerate(prescribed))
    for (member, master) in ties
        u0[member] = u0[master]
        haskey(position, member) && (dirichlet_values[position[member]] = dirichlet_values[position[master]])
    end
    isempty(ties) || (md = FEMMetadata(md.space, md.time, md.x̄, md.fields, md.pieces, md.pdesys; u0 = copy(u0), md.elimination))
    return merge(ops, (; u0, metadata = md, P = periodic_projection(size(M, 1), ties), tied = sort!(first.(ties))))
end
