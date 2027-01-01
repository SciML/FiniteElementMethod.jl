# Essential conditions that PDEBase's analysis rejects: a residual that couples fields, is nonlinear in the
# field, or uses the facet normal without a derivative (`u·n = 0`). They leave the conditions PDEBase parses,
# the same way periodic pairs do, and become algebraic rows `B(u, t) = 0` at the nodes of the piece.

# One compiled condition `B(U, N, X, T, P) = 0` on a piece, before the mesh is known.
struct CompiledEssential
    eq::Equation
    piece::Any
    fields::Vector{Int}
    normal_components::Vector{Int}
    time_dependent::Bool
    residual::Num
    B::Any
    dB::Vector{Any}
end

# One node of a piece: the slave dof whose row becomes `B = 0`, the dof of each field at that node (`0` if the
# field has none), the node coordinate and the outward unit normal.
struct EssentialNode
    slave::Int
    dofs::Vector{Int}
    X::Vector{Float64}
    N::Vector{Float64}
end

struct EssentialCondition
    compiled::CompiledEssential
    nodes::Vector{EssentialNode}
end

# The algebraic essential conditions of a discretization, with the parameter values they were compiled with.
struct EssentialConstraints
    conditions::Vector{EssentialCondition}
    pvals::Vector{Float64}
    slaves::Vector{Int}
end

essential_slaves(::Nothing) = Int[]
essential_slaves(c::EssentialConstraints) = c.slaves

function _trace_fields(eq, ctx)
    fields = Int[]
    for side in (eq.lhs, eq.rhs)
        _walk(side) do ex
            f = _field_index(ctx, ex)
            f === nothing || push!(fields, f)
        end
    end
    return unique!(fields)
end

function _condition_has_normal(eq)
    found = false
    for side in (eq.lhs, eq.rhs)
        _walk(side) do ex
            SymbolicUtils.iscall(ex) && SymbolicUtils.operation(ex) isa PDEBase.FacetNormal && (found = true)
        end
    end
    return found
end

# Linear in one field after the traces of that field become a dummy unknown.
function _linear_in_one_field(eq, ctx, f)
    z = Symbolics.variable(gensym(:U))
    rules = Dict{Any, Any}()
    for side in (eq.lhs, eq.rhs)
        _walk(side) do ex
            _field_index(ctx, ex) == f && (rules[_unwrap_arg(ex)] = z)
        end
    end
    B = Num(PDEBase.substitute_traces(eq.lhs, rules)) - Num(PDEBase.substitute_traces(eq.rhs, rules))
    a = Symbolics.derivative(B, z)
    return !_depends(a, [z])
end

# Intercept an essential condition on one piece that PDEBase cannot turn into `U[f] = g(X, T, P)`.
function _is_general_essential(eq, ctx)
    kind = try
        PDEBase.bckind(eq)
    catch
        return false
    end
    kind isa PDEBase.Essential || return false
    pieces = _trace_pieces(eq.lhs - eq.rhs)
    length(pieces) == 1 || return false
    fields = _trace_fields(eq, ctx)
    isempty(fields) && return false
    length(fields) > 1 && return true
    _condition_has_normal(eq) && return true
    return !_linear_in_one_field(eq, ctx, only(fields))
end

function _split_general_essential(bcs, ctx, v)
    general, rest = Tuple{Equation, PDEBase.BoundaryPiece, Vector{Int}}[], Equation[]
    seen = Set{Tuple{PDEBase.BoundaryPiece, Int}}()
    for eq in bcs
        if !_is_general_essential(eq, ctx)
            push!(rest, eq)
            continue
        end
        PDEBase.classify_condition(v, eq)
        piece = only(_trace_pieces(eq.lhs - eq.rhs))
        fields = _trace_fields(eq, ctx)
        for f in fields
            (piece, f) in seen && throw(ArgumentError(lazy"general essential conditions on the same piece share a field: $(nameof(ctx.ops[f])) on $piece in $eq"))
            push!(seen, (piece, f))
        end
        push!(general, (eq, piece, fields))
    end
    return general, rest
end

function _check_general_essential_conflicts(general, an, ctx)
    for (eq, piece, fields) in general
        for bc in an.natural
            isequal(bc.piece, piece) && bc.eq in fields || continue
            field = nameof(ctx.ops[bc.eq])
            throw(ArgumentError(lazy"boundary conditions impose both an essential and a natural condition on field $field on $piece: $eq"))
        end
        if all(f -> any(bc -> isequal(bc.piece, piece) && bc.field == f, an.essential), fields)
            throw(ArgumentError(lazy"the general essential condition $eq on $piece cannot be imposed because all its fields already have Dirichlet data on the same piece"))
        end
    end
    return nothing
end

function _essential_rules!(rules, ex, piece, ctx, slots)
    ex = _unwrap_arg(ex)
    haskey(rules, ex) && return rules
    if !SymbolicUtils.iscall(ex)
        d = findfirst(x -> isequal(_unwrap_arg(x), ex), ctx.sivs)
        d !== nothing && (rules[ex] = unwrap(slots.X[d]); return rules)
        ctx.t !== nothing && isequal(ex, _unwrap_arg(ctx.t)) && (rules[ex] = unwrap(slots.T); return rules)
        j = findfirst(p -> isequal(_unwrap_arg(p), ex), ctx.params)
        j !== nothing && (rules[ex] = unwrap(slots.P[j]))
        return rules
    end
    op = SymbolicUtils.operation(ex)
    if op isa PDEBase.FacetNormal
        isequal(op.piece, piece) || throw(
            ArgumentError("$(ex) is the normal of $(op.piece), but the condition is on $piece; write the condition on the normal's piece")
        )
        d = Int(SymbolicUtils.unwrap_const(only(SymbolicUtils.arguments(ex))))
        d <= length(slots.N) || throw(ArgumentError("$(ex) is component $d of the normal, but the system has $(length(slots.N)) spatial independent variables"))
        rules[ex] = unwrap(slots.N[d])
        return rules
    end
    f = _field_index(ctx, ex)
    if f !== nothing
        args = SymbolicUtils.arguments(ex)
        any(a -> _unwrap_arg(a) isa PDEBase.BoundaryPiece && isequal(_unwrap_arg(a), piece), args) || throw(
            ArgumentError("the trace $ex of an essential condition on $piece must lie on that piece")
        )
        rules[ex] = unwrap(slots.U[f])
        return rules
    end
    if op isa Union{Differential, PDEBase.NormalDerivative}
        throw(ArgumentError("an essential condition cannot contain a derivative of a trace: $ex"))
    end
    foreach(a -> _essential_rules!(rules, a, piece, ctx, slots), SymbolicUtils.arguments(ex))
    return rules
end

function _slot_essential(eq, piece, ctx, slots)
    rules = Dict{Any, Any}()
    _essential_rules!(rules, eq.lhs, piece, ctx, slots)
    _essential_rules!(rules, eq.rhs, piece, ctx, slots)
    B = Num(PDEBase.substitute_traces(eq.lhs, rules)) - Num(PDEBase.substitute_traces(eq.rhs, rules))
    PDEBase.assert_no_traces(B)
    variables = Symbolics.get_variables(B)
    allowed = Set(unwrap.(vcat(slots.U, slots.X, [slots.T], slots.N, slots.P)))
    leftover = unique(filter(s -> !(unwrap(s) in allowed), variables))
    isempty(leftover) || throw(
        ArgumentError("unresolved symbols $(Num.(leftover)) in essential condition $eq on $piece; declare them as parameters")
    )
    (_depends(B, slots.G) || _depends(B, slots.Ud)) && throw(
        ArgumentError("an essential condition cannot contain a derivative of a trace: $eq")
    )
    return B, variables
end

function _compile_general_essential(general, ctx, slots)
    compiled = CompiledEssential[]
    for (eq, piece, fields) in general
        B, variables = _slot_essential(eq, piece, ctx, slots)
        depends_on(s) = any(isequal(unwrap(s)), variables)
        normal_components = findall(depends_on, slots.N)
        time_dependent = depends_on(slots.T)
        slotargs = (slots.U, slots.N, slots.X, slots.T, slots.P)
        push!(
            compiled,
            CompiledEssential(
                eq, piece, fields, normal_components, time_dependent, B,
                compile(assert_differentiated(B), slotargs),
                Any[compile(checked_derivative(B, Uf), slotargs) for Uf in slots.U],
            ),
        )
    end
    return compiled
end

function _mesh_tol(coords)
    pts = [collect(Float64, Tuple(x)) for x in coords]
    lo = reduce((a, b) -> min.(a, b), pts)
    hi = reduce((a, b) -> max.(a, b), pts)
    return 1.0e-6 * max(norm(hi - lo), eps())
end

function _coord_key(x, tol)
    return Tuple(round.(Int, collect(Float64, Tuple(x)) / tol))
end

function _match_dof(coords, dofs, x, tol)
    best, bestdist = 0, Inf
    for d in dofs
        dist = norm(coords[d] - x)
        dist < bestdist && ((best, bestdist) = (d, dist))
    end
    return bestdist <= tol ? best : 0
end

# Outward unit normals at the nodes of a facet set, averaged where several facets of the set meet and then
# renormalised. FacetValues needs one quadrature rule per cell facet; inactive facets get a dummy point.
function _piece_nodal_normals(grid, setname)
    dim = _meshdim(grid)
    ip_geo = Ferrite.geometric_interpolation(Ferrite.getcelltype(grid))
    shape = Ferrite.getrefshape(ip_geo)
    dummy = zero(Ferrite.Vec{dim, Float64})
    acc = Dict{Any, Vector{Float64}}()
    nacc = Dict{Any, Int}()
    at = Dict{Any, Vector{Float64}}()
    tol = _mesh_tol([n.x for n in Ferrite.getnodes(grid)])
    for fi in Ferrite.getfacetset(grid, String(setname))
        cellcoords = Ferrite.getcoordinates(grid, fi[1])
        lids = Ferrite.dirichlet_facetdof_indices(ip_geo)[fi[2]]
        pts = Ferrite.Vec{dim, Float64}[cellcoords[i] for i in lids]
        ph = Ferrite.PointEvalHandler(grid, pts; cellset = Set([fi[1]]), search_nneighbors = Ferrite.getnnodes(grid))
        ξs = Ferrite.Vec{dim, Float64}[pl.local_coord for pl in Ferrite.PointIterator(ph)]
        qrs = [
            f == fi[2] ? Ferrite.QuadratureRule{shape}(ones(length(ξs)), ξs) :
                Ferrite.QuadratureRule{shape}(ones(1), [dummy])
                for f in 1:Ferrite.nfacets(shape)
        ]
        fv = Ferrite.FacetValues(Ferrite.FacetQuadratureRule{shape}(qrs), Ferrite.Lagrange{shape, 1}(), ip_geo)
        Ferrite.reinit!(fv, cellcoords, fi[2])
        for q in 1:Ferrite.getnquadpoints(fv)
            x = Ferrite.spatial_coordinate(fv, q, cellcoords)
            n = collect(Float64, Ferrite.getnormal(fv, q))
            key = _coord_key(x, tol)
            if haskey(acc, key)
                acc[key] .+= n
                nacc[key] += 1
            else
                acc[key] = n
                nacc[key] = 1
                at[key] = collect(Float64, Tuple(x))
            end
        end
    end
    out = Tuple{Vector{Float64}, Vector{Float64}}[]
    for (key, n) in acc
        n ./= nacc[key]
        nrm = norm(n)
        nrm > 0 || throw(ArgumentError("the averaged facet normal on Γ_$setname vanished at a node"))
        push!(out, (at[key], n ./ nrm))
    end
    return out
end

function _node_normal(normals, x, tol)
    xv = collect(Float64, Tuple(x))
    best, bestdist = nothing, Inf
    for (px, n) in normals
        dist = norm(px - xv)
        dist < bestdist && ((best, bestdist) = (n, dist))
    end
    (best === nothing || bestdist > max(tol, 1.0e-8)) &&
        throw(ArgumentError("no facet normal at node $(_tuple_str(Tuple(x)))"))
    return best
end

function _eval_essential(fun, node, u, pvals, t)
    U = [d == 0 ? zero(eltype(u)) : u[d] for d in node.dofs]
    return fun(U, node.N, node.X, t, pvals)
end

# `|∂B/∂U|` of each free involved field at `u`. A nonlinear residual such as `u^2 - 1` can have a
# vanishing derivative at the default guess `u = 0`, so a zero score is retried with those dofs set to 1.
function _slave_score(compiled, node, u, pvals, t, unavailable)
    best, bestabs, free = 0, 0.0, false
    for f in compiled.fields
        d = node.dofs[f]
        d == 0 && continue
        d in unavailable && continue
        free = true
        a = abs(ForwardDiff.value(_eval_essential(compiled.dB[f], node, u, pvals, t)))
        a > bestabs && ((best, bestabs) = (d, a))
    end
    return best, bestabs, free
end

function _trial_state(u, compiled, dofs, unavailable)
    trial = copy(u)
    for f in compiled.fields
        d = dofs[f]
        d == 0 || d in unavailable || iszero(trial[d]) && (trial[d] = one(eltype(trial)))
    end
    return trial
end

# A free involved dof with the largest `|∂B/∂U|`. Returns `0` when every involved dof is unavailable.
function _pick_slave(compiled, dofs, X, N, u, pvals, t, unavailable, piece, names)
    node = EssentialNode(0, dofs, X, N)
    best, bestabs, free = _slave_score(compiled, node, u, pvals, t, unavailable)
    if bestabs == 0 && free
        best, bestabs, free = _slave_score(compiled, node, _trial_state(u, compiled, dofs, unavailable), pvals, t, unavailable)
    end
    bestabs > 0 && return best
    free || return 0
    throw(
        ArgumentError(
            "the essential condition $(compiled.eq) on $piece has no free dof with a nonzero derivative at a node; " *
                "the involved fields are $(join(names[compiled.fields], ", "))"
        )
    )
end

function _newton_essential!(u, compiled, node, pvals, t)
    slave_field = findfirst(==(node.slave), node.dofs)
    for _ in 1:12
        B = ForwardDiff.value(_eval_essential(compiled.B, node, u, pvals, t))
        abs(B) <= 1.0e-12 && return true
        dB = ForwardDiff.value(_eval_essential(compiled.dB[slave_field], node, u, pvals, t))
        abs(dB) > 0 || return false
        u[node.slave] -= B / dB
    end
    B = ForwardDiff.value(_eval_essential(compiled.B, node, u, pvals, t))
    return abs(B) <= 1.0e-10 * max(1.0, abs(u[node.slave]))
end

function _project_node!(u, compiled, node, pvals, t)
    _newton_essential!(u, compiled, node, pvals, t) && return nothing
    saved = u[node.slave]
    for seed in (one(saved), -one(saved))
        u[node.slave] = seed
        _newton_essential!(u, compiled, node, pvals, t) && return nothing
    end
    u[node.slave] = saved
    B = ForwardDiff.value(_eval_essential(compiled.B, node, u, pvals, t))
    throw(ArgumentError("the essential condition $(compiled.eq) did not converge at a node; the residual is $B"))
end

function build_essential_constraints(compiled, space, coords, u0, pvals, t0, prescribed, ties, names, ips)
    isempty(compiled) && return nothing
    for c in compiled, f in c.fields
        ips[f] isa Ferrite.Lagrange || throw(
            ArgumentError(
                "$(names[f]) has an essential condition on $(c.piece) but the space $(ips[f]) is not a nodal Lagrange space"
            )
        )
    end
    tol = _mesh_tol(coords)
    unavailable = Set{Int}(prescribed)
    foreach(((m, _),) -> push!(unavailable, m), ties)
    imposed = Dict{Int, Tuple{Num, EssentialNode}}()
    conditions = EssentialCondition[]
    slaves = Int[]
    nfields = length(names)
    dim = _meshdim(space.grid)
    for c in compiled
        set = String(c.piece.name)
        piece_dofs = [_piece_dofs(space.dh, names[f], space.grid, set) for f in 1:nfields]
        seeds = unique(vcat((piece_dofs[f] for f in c.fields)...))
        normals = isempty(c.normal_components) ? nothing : _piece_nodal_normals(space.grid, set)
        nodes = EssentialNode[]
        seen = Set{Any}()
        for seed in seeds
            x = coords[seed]
            key = _coord_key(x, tol)
            key in seen && continue
            push!(seen, key)
            dofs = [_match_dof(coords, piece_dofs[f], x, tol) for f in 1:nfields]
            for f in c.fields
                dofs[f] == 0 && throw(
                    ArgumentError(
                        "the fields of $(c.eq) on $(c.piece) do not share a node at $(_tuple_str(Tuple(x))); " *
                            "a condition that couples fields needs the same nodes of each involved field"
                    )
                )
            end
            X = collect(Float64, Tuple(x))
            N = normals === nothing ? zeros(dim) : _node_normal(normals, x, tol)
            shared = false
            redundant = false
            for f in c.fields
                prior = get(imposed, dofs[f], nothing)
                prior === nothing && continue
                shared = true
                residual, node = prior
                if isequal(residual, c.residual) &&
                        all(g -> node.dofs[g] == dofs[g], c.fields) &&
                        all(g -> isapprox(node.N[g], N[g]; atol = 32eps(Float64), rtol = 0), c.normal_components)
                    redundant = true
                    break
                end
            end
            redundant && continue
            slave = _pick_slave(c, dofs, X, N, u0, pvals, t0, unavailable, c.piece, names)
            if slave == 0
                shared && throw(ArgumentError(lazy"the essential condition $(c.eq) on $(c.piece) has no free dof at a node shared with another general essential condition"))
                continue
            end
            push!(unavailable, slave)
            push!(slaves, slave)
            node = EssentialNode(slave, dofs, X, collect(Float64, N))
            imposed[slave] = (c.residual, node)
            _project_node!(u0, c, node, pvals, t0)
            push!(nodes, node)
        end
        push!(conditions, EssentialCondition(c, nodes))
    end
    return EssentialConstraints(conditions, collect(Float64, pvals), slaves)
end

function extend_essential_pattern(pattern::SparseMatrixCSC, constraints)
    constraints === nothing && return pattern
    I, J, V = findnz(pattern)
    for cond in constraints.conditions, node in cond.nodes
        for d in node.dofs
            d == 0 && continue
            push!(I, node.slave); push!(J, d); push!(V, 0)
        end
        push!(I, node.slave); push!(J, node.slave); push!(V, 0)
    end
    return sparse(I, J, V, size(pattern)...)
end

function apply_essential_residual!(res, constraints, u, t)
    constraints === nothing && return res
    pvals = constraints.pvals
    for cond in constraints.conditions, node in cond.nodes
        res[node.slave] = _eval_essential(cond.compiled.B, node, u, pvals, t)
    end
    return res
end

function _zero_row!(J, i)
    rows = rowvals(J)
    for j in axes(J, 2), k in nzrange(J, j)
        rows[k] == i && (nonzeros(J)[k] = 0)
    end
    return J
end

function apply_essential_jacobian!(J, constraints, u, t)
    constraints === nothing && return J
    pvals = constraints.pvals
    uf = ForwardDiff.value.(u)
    for cond in constraints.conditions, node in cond.nodes
        _zero_row!(J, node.slave)
        for (f, d) in enumerate(node.dofs)
            d == 0 && continue
            val = _eval_essential(cond.compiled.dB[f], node, uf, pvals, t)
            iszero(val) && continue
            J[node.slave, d] = val
        end
    end
    return J
end

function replace_essential_mass_rows!(M, slaves)
    isempty(slaves) && return M
    rows = rowvals(M)
    slave = falses(size(M, 1))
    slave[slaves] .= true
    for j in axes(M, 2), k in nzrange(M, j)
        slave[rows[k]] && (nonzeros(M)[k] = 0)
    end
    return M
end

function project_essential!(u, constraints, t, transient)
    constraints === nothing && return u
    for cond in constraints.conditions, node in cond.nodes
        c = cond.compiled
        _project_node!(u, c, node, constraints.pvals, t)
        if transient
            field = findfirst(==(node.slave), node.dofs)
            derivative = _eval_essential(c.dB[field], node, u, constraints.pvals, t)
            iszero(derivative) && throw(
                ArgumentError(lazy"time-dependent essential condition has a singular initial root in $(c.eq) on $(c.piece) at $(Tuple(node.X))")
            )
        end
    end
    return u
end

# Pieces of general essential conditions, as `(field, piece)` for coverage and region checks.
function _general_piece_fields(compiled)
    return [(f, c.piece) for c in compiled for f in c.fields]
end
