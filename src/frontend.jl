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
function _walk(f, ex, seen = Base.IdSet{Any}())
    ex = _unwrap_arg(ex)
    ex in seen && return nothing
    push!(seen, ex)
    f(ex)
    SymbolicUtils.iscall(ex) && foreach(a -> _walk(f, a, seen), SymbolicUtils.arguments(ex))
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

function _parameter_values(pdesys, ctx)
    ps = pdesys.ps isa SciMLBase.NullParameters ? () : pdesys.ps
    given = Dict{Any, Any}()
    for p in ps
        p isa Pair || continue
        key, val = unwrap(p.first), p.second
        if SymbolicUtils.symtype(key) <: AbstractArray
            elems = unwrap.(vec(collect(Symbolics.scalarize(key))))
            val isa AbstractArray || throw(
                ArgumentError(
                    "parameter $key is an array, so its value must be an array of numbers with one entry per element, as $key => [...]"
                )
            )
            flat = vec(collect(val))
            length(flat) == length(elems) || throw(
                ArgumentError(
                    "parameter $key has $(length(elems)) elements but the value has length $(length(flat))"
                )
            )
            for (e, v) in zip(elems, flat)
                v isa Number || throw(ArgumentError("parameter $e needs a numeric value in the PDESystem, as $e => value"))
                given[e] = v
            end
        else
            given[key] = val
        end
    end
    out = Vector{Float64}(undef, length(ctx.params))
    for (i, p) in enumerate(ctx.params)
        haskey(given, p) && given[p] isa Number ||
            throw(ArgumentError("parameter $p needs a numeric value in the PDESystem, as $p => value"))
        out[i] = Float64(given[p])
    end
    return out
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
# added last wins on a dof shared by two pieces. The owner of each dof is fixed by the mesh, so
# reassembly reuses it and only re-evaluates `g(x, t, p)`.
function _dirichlet_owner(space, dirichlet)
    owner = zeros(Int, Ferrite.ndofs(space.dh))
    for (i, (Γ, f, _)) in enumerate(dirichlet)
        ch = Ferrite.ConstraintHandler(space.dh)
        Ferrite.add!(ch, Ferrite.Dirichlet(space.fields[f], Ferrite.getfacetset(space.grid, String(Γ.name)), (x, t) -> 0.0))
        Ferrite.close!(ch)
        owner[ch.prescribed_dofs] .= i
    end
    return owner
end

# What a later parameter value needs in order to assemble the same operators again. The kernels,
# the sparsity pattern and the Dirichlet ownership are fixed at discretization; only `p` changes.
struct AssemblyPrep
    ctx::Any
    static::Any
    dynamic::Any
    pattern::SparseMatrixCSC{Float64, Int}
    fields::Vector{Pair{Symbol, UnitRange{Int}}}
    prescribed::Vector{Int}
    ties::Vector{Pair{Int, Int}}
    gs::Vector{Any}
    owner::Vector{Int}
    coords::Any
    classes::Any
    position::Dict{Int, Int}
    t0::Float64
    timedep_dirichlet::Bool
    nonlinear_template::Any
    eliminate::Bool
    affects::Bool
end

struct OperatorRecipe
    prep::AssemblyPrep
    syms::Vector{Any}
    assembled::Vector{Float64}
    differential_vars::BitVector
    lock::ReentrantLock
end

const _DUAL_PARAMETER = "a parameter value is a Dual number and an operator or boundary value depends on it; reassembling at Float64(value) would drop the partials, so parameter derivatives through assembly are not supported. Evaluate the residual at floating-point parameter values"
const _DIFFVAR_PARAMETER = "the new parameter values change which unknowns are differential; differential_vars is fixed when the problem is built, so discretize again at these values"

# A parameter that occurs in a volume or facet integrand, or in Dirichlet data. An unused
# parameter is accepted by `remake` and does not rebuild the operators.
function _parameters_affect(wf, an)
    any(term -> term.paramdep, vcat(wf.volume, wf.facet)) && return true
    return any(bc -> _depends(bc.g, an.slots.P), an.essential)
end

function _parameter_parent(q)
    q = unwrap(q)
    SymbolicUtils.iscall(q) && SymbolicUtils.operation(q) === getindex || return nothing
    return unwrap(first(SymbolicUtils.arguments(q)))
end

function _parameter_floats(vals)
    if vals isa Number
        vals isa ForwardDiff.Dual && throw(ArgumentError(_DUAL_PARAMETER))
        return Float64[Float64(vals)]
    end
    out = Vector{Float64}(undef, length(vals))
    for (i, v) in enumerate(vals)
        v isa ForwardDiff.Dual && throw(ArgumentError(_DUAL_PARAMETER))
        out[i] = Float64(v)
    end
    return out
end

_values_match(assembled, floats) = length(assembled) == length(floats) && all(isequal(a, c) for (a, c) in zip(assembled, floats))

function _assemble_raw(prep::AssemblyPrep, pvals)
    ctx = _fresh_values(prep.ctx)
    n = size(prep.pattern, 1)
    M, K, F = copy(prep.pattern), copy(prep.pattern), zeros(n)
    assemble_linear!(M, K, F, ctx, prep.static, pvals; t = prep.t0)
    load = if isempty(prep.dynamic)
        F
    else
        dynamic, base = prep.dynamic, prep.ctx
        function (out, t)
            assemble_sources!(out, _fresh_values(base), dynamic, pvals, t)
            out .+= F
            return out
        end
    end
    nonlinear = prep.nonlinear_template === nothing ? nothing : FEMNonlinear(prep.nonlinear_template, pvals)
    dofs, gs, owner, coords = prep.prescribed, prep.gs, prep.owner, prep.coords
    classes, position = prep.classes, prep.position
    function values!(out, t)
        for (k, d) in enumerate(dofs)
            out[k] = gs[owner[d]](coords[d], t, pvals)
        end
        check_agreement(classes, d -> out[position[d]], t)
        return out
    end
    values0 = values!(zeros(length(dofs)), prep.t0)
    return (; M, K, load, nonlinear, values!, values0)
end

function _stamp_load(ops::FEMOperators, assembled, boundary)
    F = ops.load
    stamped = FEMLoad(F.load, F.prescribed, F.values, F.n; assembled = collect(Float64, assembled), boundary = collect(Float64, boundary))
    return FEMOperators(ops.M, ops.K, stamped, ops.fields, ops.prescribed, ops.differential_vars, ops.jac_prototype, ops.nonlinear, ops.ties)
end

# Full operators at `pvals`, then the same Dirichlet elimination the problem was built with.
# The reduced load records `assembled` and the full Dirichlet data in `boundary`.
function problem_operators(prep::AssemblyPrep, pvals)
    raw = _assemble_raw(prep, pvals)
    gfun = prep.timedep_dirichlet ? raw.values! : raw.values0
    ops = FEMOperators(
        raw.M, raw.K, raw.load, prep.fields;
        prescribed = prep.prescribed, dirichlet_values = gfun, nonlinear = raw.nonlinear, ties = prep.ties,
    )
    boundary = raw.values0
    if prep.eliminate
        ops, elimination = eliminate_dirichlet(ops)
        boundary = elimination.values
    end
    return _stamp_load(ops, pvals, boundary)
end

function _install_operators(setter, p, ops)
    values = ops.nonlinear === nothing ? (FEMOp(ops.M), FEMOp(ops.K), ops.load) :
        (FEMOp(ops.M), FEMOp(ops.K), ops.load, ops.nonlinear)
    setter(p, values)
    return nothing
end

# Rebuild the operators stored in this problem's `p` when its PDE parameter values differ from
# the ones recorded on its load. A load that records none is a user replacement: keep it and
# require the original parameter values. The lock covers only the read and the write of `p`;
# two threads may assemble the same value, and each installs its own operators.
function materialize_operators(recipe::OperatorRecipe, p, get_params, get_load, setter)
    recipe.prep.affects || return nothing
    floats = _parameter_floats(get_params(p))
    F = get_load(p)
    if !(F isa FEMLoad) || isempty(F.assembled)
        check_assembled_values(recipe.syms, recipe.assembled, floats)
        return nothing
    end
    _values_match(F.assembled, floats) && return nothing
    ops = problem_operators(recipe.prep, floats)
    ops.differential_vars == recipe.differential_vars || throw(ArgumentError(_DIFFVAR_PARAMETER))
    @lock recipe.lock begin
        F2 = get_load(p)
        if F2 isa FEMLoad && !isempty(F2.assembled) && _values_match(F2.assembled, floats)
            return nothing
        end
        _install_operators(setter, p, ops)
    end
    return nothing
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

function _operators(space, wf, names, dirichlet, pvals, t0, timedep_dirichlet, eliminate, affects)
    kernels = emit_kernels(wf)
    # `emit_kernels` sums the terms sharing an equation, kind and piece, so a kernel is dynamic when any of its terms is.
    terms = [[(t, nothing) for t in wf.volume]; [(t, t.piece) for t in wf.facet]]
    dynamic_keys = Set((t.eq, t.kind, piece) for (t, piece) in terms if t.kind === :source && t.timedep)
    timedep = [(eq, kind, piece) in dynamic_keys for (eq, kind, piece, _) in fused_terms(wf)]
    static = Tuple(k for (k, td) in zip(kernels, timedep) if !td)
    dynamic = Tuple(k for (k, td) in zip(kernels, timedep) if td)
    pieces = Dict(bc.piece => space.pieces[bc.piece.name] for bc in wf.analysis.natural)
    ctx = AssemblyContext(space.dh, space.fields, space.cellvalues, space.facetvalues, pieces)
    prescribed = collect(Int, prescribed_dofs(space))
    coords = _dof_coordinates(space)
    fields = Pair{Symbol, UnitRange{Int}}[name => field_range(space, name) for name in names]
    template = any(k -> k.kind === :nonlinear, kernels) ?
        NonlinearOperator(_fresh_values(ctx), kernels; pattern = copy(space.pattern)) : nothing
    prep = AssemblyPrep(
        ctx, static, dynamic, SparseMatrixCSC{Float64, Int}(space.pattern), fields, prescribed,
        collect(Pair{Int, Int}, space.ties), Any[g for (_, _, g) in dirichlet], _dirichlet_owner(space, dirichlet),
        coords, space.classes, Dict(d => k for (k, d) in enumerate(prescribed)), Float64(t0), timedep_dirichlet,
        template, eliminate, affects,
    )
    raw_asm = _assemble_raw(prep, pvals)
    gfun = timedep_dirichlet ? raw_asm.values! : raw_asm.values0
    ops = FEMOperators(
        raw_asm.M, raw_asm.K, raw_asm.load, fields;
        prescribed, dirichlet_values = gfun, nonlinear = raw_asm.nonlinear, ties = prep.ties,
    )
    raw = (;
        M = raw_asm.M, K = raw_asm.K, load = raw_asm.load, nonlinear = raw_asm.nonlinear !== nothing,
        prescribed, dirichlet_values = raw_asm.values0, timedep_dirichlet,
    )
    return ops, coords, raw, prep
end

function _initial_values(ics, ctx, space, coords, an, names, pvals)
    u0 = zeros(Ferrite.ndofs(space.dh))
    given = falses(length(names))
    params = Dict{Any, Any}(p => v for (p, v) in zip(ctx.params, pvals))
    for ic in ics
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
        for d in field_range(space, names[f])
            u0[d] = fun(coords[d]...)
            isfinite(u0[d]) ||
                throw(ArgumentError("initial condition $ic is not finite at the node coordinate $(Tuple(coords[d])): $(u0[d])"))
        end
        given[f] = true
    end
    for (f, op) in enumerate(ctx.ops)
        given[f] || !any(m -> _depends(m, [an.slots.Ud[f]]), an.mass) ||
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
    affects = _parameters_affect(wf, an)
    ops, coords, raw, prep = _operators(space, wf, names, dirichlet, pvals, t0, timedep !== nothing, disc.dirichlet === :eliminate, affects)
    u0 = _initial_values(Equation[b.eq for b in ics], ctx, space, coords, an, names, pvals)
    dirichlet_values!(view(u0, ops.prescribed), ops.load, t0)
    for (m, s) in ops.ties
        u0[m] = u0[s]
    end
    elimination = nothing
    unknown_u0 = u0
    boundary = raw.dirichlet_values
    if disc.dirichlet === :eliminate
        ops, elimination = eliminate_dirichlet(ops)
        unknown_u0 = u0[elimination.free]
        boundary = elimination.values
    end
    isempty(pvals) || (ops = _stamp_load(ops, pvals, boundary))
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
    # Scalar elements of one array stay in this order. ModelingToolkit groups them under the
    # parent, so `remake(prob; p = [q => ...])` addresses that parent; the kernel vector does not.
    recipe = isempty(pvals) ? nothing :
        OperatorRecipe(prep, Any[q for (q, _) in parameters], copy(pvals), copy(ops.differential_vars), ReentrantLock())
    selfnonlinear = Set(names[f] for f in 1:an.nfields if _nonlinear_in_own_field(wf, an, f))
    return (; ops, u0 = unknown_u0, tspan = (t0, t1), md, iv, unknowns, name = nameof(pdesys), parameters, recipe, selfnonlinear, raw, full_u0 = u0)
end

# The parameters of a steady problem as a symbolic container, so `remake(prob; p = [k => 3.0])` resolves `k` to its
# slot in `p` and reaches the same reassembly as `remake(prob; p = [3.0])`, instead of leaving `p` unchanged.
# An array parameter is stored as its scalar elements; `parameter_index` of the parent returns those slots.
struct SteadyParameters
    syms::Vector{Any}
end

SymbolicIndexingInterface.parameter_symbols(sys::SteadyParameters) = sys.syms
SymbolicIndexingInterface.is_parameter(sys::SteadyParameters, sym) = parameter_index(sys, sym) !== nothing
function SymbolicIndexingInterface.parameter_index(sys::SteadyParameters, sym)
    i = findfirst(q -> isequal(q, sym), sys.syms)
    i !== nothing && return i
    parent = unwrap(sym)
    idxs = Int[]
    for (k, q) in enumerate(sys.syms)
        p = _parameter_parent(q)
        p !== nothing && isequal(p, parent) && push!(idxs, k)
    end
    return isempty(idxs) ? nothing : idxs
end
SymbolicIndexingInterface.variable_symbols(::SteadyParameters) = []
SymbolicIndexingInterface.is_variable(::SteadyParameters, sym) = false
SymbolicIndexingInterface.variable_index(::SteadyParameters, sym) = nothing
SymbolicIndexingInterface.is_independent_variable(::SteadyParameters, sym) = false
SymbolicIndexingInterface.independent_variable_symbols(::SteadyParameters) = []
SymbolicIndexingInterface.is_time_dependent(::SteadyParameters) = false
SymbolicIndexingInterface.is_observed(::SteadyParameters, sym) = false
SymbolicIndexingInterface.constant_structure(::SteadyParameters) = true

struct SteadyCacheEntry
    parameters::WeakRef
    vals::Vector{Float64}
    ops::FEMOperators
    F::Vector{Float64}
end

# One steady problem and its remakes share this assembly. The cache keys track parameter
# identity, and the stored values catch in-place edits. The lock covers the dictionary only.
struct SteadyAssembly
    prep::AssemblyPrep
    ops0::FEMOperators
    F0::Vector{Float64}
    vals0::Vector{Float64}
    t0::Float64
    lock::ReentrantLock
    cache::Dict{UInt, SteadyCacheEntry}
end

struct SteadyResidual
    asm::SteadyAssembly
end

struct SteadyJacobian
    asm::SteadyAssembly
end

function _steady_cached(asm::SteadyAssembly, p, floats)
    ismutable(p) || return nothing
    @lock asm.lock begin
        cached = get(asm.cache, objectid(p), nothing)
        if cached !== nothing && cached.parameters.value === p && _values_match(cached.vals, floats)
            return cached.ops, cached.F
        end
    end
    return nothing
end

function _steady_store!(asm::SteadyAssembly, p, floats, ops, F)
    ismutable(p) || return nothing
    @lock asm.lock begin
        filter!(pair -> last(pair).parameters.value !== nothing, asm.cache)
        asm.cache[objectid(p)] = SteadyCacheEntry(WeakRef(p), copy(floats), ops, F)
    end
    return nothing
end

function _steady_current(asm::SteadyAssembly, p)
    floats = _parameter_floats(p)
    _values_match(asm.vals0, floats) && return asm.ops0, asm.F0
    cached = _steady_cached(asm, p, floats)
    cached === nothing || return cached
    ops = problem_operators(asm.prep, floats)
    ops.differential_vars == asm.ops0.differential_vars || throw(ArgumentError(_DIFFVAR_PARAMETER))
    F = load!(zeros(ops.load.n), ops.load, asm.t0)
    _steady_store!(asm, p, floats, ops, F)
    return ops, F
end

function (r::SteadyResidual)(res, u, p)
    ops, F = _steady_current(r.asm, p)
    mul!(res, ops.K, u)
    res .-= F
    N = ops.nonlinear
    N === nothing || add_nonlinear!(res, N, u, r.asm.t0)
    return nothing
end

function (j::SteadyJacobian)(J, u, p)
    ops, _ = _steady_current(j.asm, p)
    check_pattern(J, ops.K, "the Jacobian")
    copyto!(nonzeros(J), nonzeros(ops.K))
    N = ops.nonlinear
    N === nothing || add_nonlinear_jacobian!(J, N, u, j.asm.t0)
    return nothing
end

function steady_boundary(f::SteadyResidual, prob)
    ops, _ = _steady_current(f.asm, prob.p)
    return isempty(ops.load.boundary) ? nothing : ops.load.boundary
end

# NonlinearSolve differentiates a Dual-parameter solve after assembling at `Float64(p)`.
# That drops the derivative of every operator that depends on `p`, and it also reads
# `sol.u` after the PDE wrapper has replaced the state vector. Reject it first.
function SciMLBase.__solve(
        prob::SciMLBase.NonlinearProblem{
            <:Any, <:Any, <:AbstractVector{<:ForwardDiff.Dual}, <:Any, <:Any, <:FEMMetadata,
        },
        alg::NonlinearSolveFirstOrder.GeneralizedFirstOrderAlgorithm,
        args...; kwargs...
    )
    residual = _residual_callable(prob.f)
    if residual isa SteadyResidual && residual.asm.prep.affects
        throw(ArgumentError(_DUAL_PARAMETER))
    end
    base = NonlinearSolveFirstOrder.NonlinearSolveBase
    sol, partials = base.nonlinearsolve_forwarddiff_solve(prob, alg, args...; kwargs...)
    dual_soln = base.nonlinearsolve_dual_solution(sol.u, partials, prob.p)
    return SciMLBase.build_solution(
        prob, alg, dual_soln, sol.resid; sol.retcode, sol.stats, sol.original
    )
end

# `K u + N(u, t0) - F` with the Dirichlet rows `u_d - g_d`: `K` holds `e_d`, `F` holds `g_d` and `N` is zero there.
# Parameters that do not appear in the operators leave `K` and `F` as assembled. The others are reassembled
# into new matrices for the parameter vector that is passed in, including after `remake` and after `prob.p[i] = `.
function _steady_problem(parts; kwargs...)
    (; ops) = parts
    t0 = first(parts.tspan)
    syms = Any[q for (q, _) in parts.parameters]
    assembled = Float64[v for (_, v) in parts.parameters]
    recipe = parts.recipe
    sys = isempty(syms) ? nothing : SteadyParameters(syms)
    p0 = isempty(syms) ? SciMLBase.NullParameters() : copy(assembled)
    if recipe === nothing || !recipe.prep.affects
        F = load!(zeros(length(parts.u0)), ops.load, t0)
        N = ops.nonlinear
        function f!(res, u, p)
            mul!(res, ops.K, u)
            res .-= F
            N === nothing || add_nonlinear!(res, N, u, t0)
            return nothing
        end
        function jac!(J, u, p)
            check_pattern(J, ops.K, "the Jacobian")
            copyto!(nonzeros(J), nonzeros(ops.K))
            N === nothing || add_nonlinear_jacobian!(J, N, u, t0)
            return nothing
        end
        f = SciMLBase.NonlinearFunction{true}(f!; jac = jac!, jac_prototype = copy(ops.K), sys)
        return SciMLBase.NonlinearProblem{true}(f, parts.u0, p0, parts.md; kwargs...)
    end
    asm = SteadyAssembly(recipe.prep, ops, load!(zeros(ops.load.n), ops.load, t0), copy(assembled), Float64(t0), ReentrantLock(), Dict{UInt, SteadyCacheEntry}())
    f = SciMLBase.NonlinearFunction{true}(SteadyResidual(asm); jac = SteadyJacobian(asm), jac_prototype = copy(ops.K), sys)
    return SciMLBase.NonlinearProblem{true}(f, parts.u0, copy(assembled), parts.md; kwargs...)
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
initial conditions; use `remake(prob; u0)`), `p` (its parameter defaults; change them with
`remake(prob; p = ...)`, which reassembles the operators that depend on them) and `differential_vars`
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
    merged = merge(disc.kwargs, values(kwargs))
    user = NamedTuple(k => v for (k, v) in pairs(merged) if k !== :reassemble)
    return numeric_dae_problem(
        parts.ops, parts.u0, parts.tspan, parts.md;
        iv = parts.iv, unknowns = parts.unknowns, name = parts.name, parameters = parts.parameters, user...,
        reassemble = parts.recipe,
        _abstol(disc.algebraic_abstol, parts.ops, parts.selfnonlinear, get(user, :abstol, nothing))...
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
  - `prescribed`, `dirichlet_values`: the dofs of the `PDESystem`'s Dirichlet conditions and
    their values (the rows `M` and `K` would have replaced);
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
