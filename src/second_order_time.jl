# Automatic first-order reduction for equations with second-order time derivatives.
# Each dependent variable `u` that appears in a `Differential(t, 2)` term is paired with an
# auxiliary velocity field `v = ∂ₜu` having the same argument order, space and region:
#   - `Differential(t, 2)(u)` becomes `Differential(t)(v)` and `Differential(t)(u)` becomes `v`;
#   - the kinematic equation `Differential(t)(u) ~ v` is appended;
#   - initial conditions `Differential(t)(u(t0, ...)) ~ g` become `v(t0, ...) ~ g`;
#   - Dirichlet conditions `u(t, Γ) ~ g(t, x)` gain `v(t, Γ) ~ ∂ₜg(t, x)` and periodic pairs
#     `u(t, Γa) ~ u(t, Γb)` gain `v(t, Γa) ~ v(t, Γb)` unless the user already supplied a
#     velocity condition on that piece.
# Runs after `_lowered_system` (so vector operators are already expanded) and before PDEBase's
# `StrongForm.analyse`, which handles first-order time derivatives only. Systems without a
# second-order time derivative pass through unchanged.

# Collect `(max_order, ops)` for `Differential` terms in `t` across `eqs`.
function _time_derivative_scan(eqs, t)
    t_unwrapped = unwrap(t)
    order2_ops = Any[]
    seen = Base.IdSet{Any}()
    for eq in eqs, side in (eq.lhs, eq.rhs)
        _walk(side, seen) do ex
            SymbolicUtils.iscall(ex) || return
            op = SymbolicUtils.operation(ex)
            (op isa Differential && isequal(unwrap(op.x), t_unwrapped)) || return
            op.order > 2 && throw(
                ArgumentError(
                    "$(Num(ex)) has time derivative order $(op.order); only first- and second-order time derivatives are supported"
                )
            )
            op.order == 2 || return
            inner = only(SymbolicUtils.arguments(ex))
            if SymbolicUtils.iscall(inner)
                uop = SymbolicUtils.operation(inner)
                any(isequal(uop), order2_ops) || push!(order2_ops, uop)
            end
        end
    end
    return order2_ops
end

# Pick a fresh field name for the velocity companion of `u_op` that does not clash with any
# symbol already declared in `used`.
function _fresh_velocity_name(u_op, used::Set{Symbol})
    base = Symbol(nameof(u_op), :_t)
    name = base
    k = 1
    while name in used
        name = Symbol(base, :_, k)
        k += 1
    end
    push!(used, name)
    return name
end

# Collect symbol names already used by dependent variables, independent variables and parameters
# so synthesized velocity names never collide with user names.
function _used_names(pdesys)
    names = Set{Symbol}()
    for x in Iterators.flatten((pdesys.dvs, pdesys.ivs))
        s = unwrap(x)
        push!(names, nameof(SymbolicUtils.iscall(s) ? SymbolicUtils.operation(s) : s))
    end
    ps = pdesys.ps isa SciMLBase.NullParameters ? () : pdesys.ps
    for p in ps
        s = unwrap(p isa Pair ? p.first : p)
        push!(names, nameof(SymbolicUtils.iscall(s) ? SymbolicUtils.operation(s) : s))
    end
    return names
end

# Index (1 or `length(args)`) of time variable `t` in the declared dependent variable `dv`,
# or `nothing` if `t` is absent or sits between spatial arguments.
function _time_position(dv, t)
    args = SymbolicUtils.arguments(unwrap(dv))
    t_unwrapped = unwrap(t)
    pos = findall(a -> isequal(unwrap(a), t_unwrapped), args)
    length(pos) == 1 || return nothing
    i = only(pos)
    (i == 1 || i == length(args)) || return nothing
    return i
end

# Does `ex` contain any `Differential` with respect to `t`?
function _has_time_diff(ex, t)
    t_unwrapped = unwrap(t)
    found = false
    _walk(ex) do e
        found && return
        SymbolicUtils.iscall(e) || return
        op = SymbolicUtils.operation(e)
        op isa Differential && isequal(unwrap(op.x), t_unwrapped) && (found = true)
    end
    return found
end

# Does `ex` contain any `NormalDerivative` or spatial `Differential`?
function _has_spatial_diff(ex, t)
    t_unwrapped = unwrap(t)
    found = false
    _walk(ex) do e
        found && return
        SymbolicUtils.iscall(e) || return
        op = SymbolicUtils.operation(e)
        if op isa PDEBase.NormalDerivative || (op isa Differential && !isequal(unwrap(op.x), t_unwrapped))
            found = true
        end
    end
    return found
end

# Helper to pass symbolic args to a `CallAndWrap` without wrapping numbers or `BoundaryPiece`s in `Num`.
_call_args(args) = map(a -> (u = _unwrap_arg(a); u isa Number || u isa PDEBase.BoundaryPiece ? u : Num(a)), args)

# Memoized bottom-up rewrite replacing `Dt(u(...)) -> v(...)` and `Dt^2(u(...)) -> Dt(v(...))`
# for every field `u` in `vmap`. Does not touch `Differential.x`.
function _rewrite_time(ex, t, vmap, cache, on_time_deriv = nothing)
    ex = _unwrap_arg(ex)
    SymbolicUtils.iscall(ex) || return ex
    return get!(cache, ex) do
        op, args = SymbolicUtils.operation(ex), SymbolicUtils.arguments(ex)
        if op isa Differential
            inner = only(args)
            if isequal(unwrap(op.x), unwrap(t))
                if op.order <= 2 && SymbolicUtils.iscall(inner)
                    uop = SymbolicUtils.operation(inner)
                    if haskey(vmap, uop)
                        info = vmap[uop]
                        uargs = SymbolicUtils.arguments(inner)
                        if on_time_deriv !== nothing
                            on_time_deriv(uop, info, op.order, uargs)
                        end
                        vcall = unwrap(info.vop(_call_args(uargs)...))
                        return op.order == 1 ? vcall : unwrap(Differential(t)(vcall))
                    end
                end
                new_inner = _rewrite_time(inner, t, vmap, cache, on_time_deriv)
                return new_inner === inner ? ex : unwrap(op(new_inner))
            else
                new_inner = _rewrite_time(inner, t, vmap, cache, on_time_deriv)
                return new_inner === inner ? ex : unwrap(op(new_inner))
            end
        end
        newargs = map(a -> _rewrite_time(a, t, vmap, cache, on_time_deriv), args)
        all(splat(===), zip(newargs, args)) && return ex
        return unwrap(substitute(ex, Dict(zip(args, newargs)); fold = Val(true)))
    end
end

# Rewrite an equation with `_rewrite_time`.
function _rewrite_time_eq(eq::Equation, t, vmap, on_time_deriv = nothing)
    cache = IdDict{Any, Any}()
    lhs = _rewrite_time(eq.lhs, t, vmap, cache, on_time_deriv)
    rhs = _rewrite_time(eq.rhs, t, vmap, cache, on_time_deriv)
    return Num(lhs) ~ Num(rhs)
end

# Lower second-order-in-time dependent variables of `pdesys` (already passed through
# `_lowered_system`) to first-order systems. Returns `(pdesys, disc, ibp_pairs)`.
function _lower_second_order_time(pdesys, disc::FEMDiscretization, ibp_pairs)
    t = disc.time
    t === nothing && return pdesys, disc, ibp_pairs
    eqs = _flat_equations(pdesys.eqs)
    order2_ops = _time_derivative_scan(eqs, t)
    isempty(order2_ops) && return pdesys, disc, ibp_pairs

    # Match each second-order operator to its declared dependent variable (preserving declared order).
    # If any such field has time in the middle, leave the system untouched so `PDEBase.interface_errors`
    # reports the argument-order error.
    dv_of = Dict{Any, Any}()
    for dv in pdesys.dvs
        uop = _field_op(dv)
        any(isequal(uop), order2_ops) || continue
        _time_position(dv, t) === nothing && return pdesys, disc, ibp_pairs
        dv_of[uop] = dv
    end
    # Only lower operators that are actually declared dependent variables.
    targets = [uop for uop in (_field_op(dv) for dv in pdesys.dvs) if haskey(dv_of, uop)]
    isempty(targets) && return pdesys, disc, ibp_pairs

    # Create a fresh velocity operator `vop` and canonical call `v(args...)` for each target field.
    used = _used_names(pdesys)
    vmap = Dict{Any, NamedTuple}()
    for uop in targets
        dv_u = dv_of[uop]
        t_pos = _time_position(dv_u, t)
        vname = _fresh_velocity_name(uop, used)
        vop = Symbolics.variable(vname; T = SymbolicUtils.symtype(uop))
        uargs = SymbolicUtils.arguments(unwrap(dv_u))
        dv_v = vop(_call_args(uargs)...)
        vmap[uop] = (; dv_u, dv_v, vop, t_pos)
    end

    # Time interval start `t0` for identifying velocity initial conditions `Dt(u(t0, ...)) ~ g`.
    j = findfirst(d -> isequal(unwrap(d.variables), unwrap(t)), pdesys.domain)
    t0 = DomainSets.infimum(pdesys.domain[j].domain)

    # Rewrite PDE equations; keep original equations at indices `1:length(eqs)` so integer `ibp`
    # keys still refer to the same equation, and append the kinematic equations `Dt(u) ~ v`.
    eqs_rewritten = Equation[_rewrite_time_eq(eq, t, vmap) for eq in eqs]
    kinematic_eqs = Equation[Differential(t)(vmap[uop].dv_u) ~ vmap[uop].dv_v for uop in targets]

    # Rewrite `bcs`: velocity ICs become ICs on `v`; explicit velocity trace BCs become BCs on `v`;
    # Dirichlet and periodic BCs on `u` gain matching BCs on `v` (unless explicitly supplied).
    all_ops = Set{Any}(_field_op(dv) for dv in pdesys.dvs)
    bcs_in = _flat_equations(pdesys.bcs)
    bcs_out = Equation[]
    has_vel_ic = Dict{Any, Bool}(uop => false for uop in targets)
    explicit_vel_pieces = Set{Tuple{Any, Any}}()
    derived_bcs = Tuple{Equation, Vector{Tuple{Any, Any}}}[]

    for bc in bcs_in
        saw_vel_bc = false
        saw_order2_bc = false
        function classify_td(uop, info, order, uargs)
            order == 2 && (saw_order2_bc = true; return)
            pieces = [_unwrap_arg(a) for a in uargs if _unwrap_arg(a) isa PDEBase.BoundaryPiece]
            if !isempty(pieces)
                saw_vel_bc = true
                for Γ in pieces
                    push!(explicit_vel_pieces, (uop, Γ))
                end
            else
                targ = _unwrap_arg(uargs[info.t_pos])
                if targ isa Number && targ == t0
                    has_vel_ic[uop] = true
                end
            end
            return
        end
        bc_new = _rewrite_time_eq(bc, t, vmap, classify_td)
        saw_order2_bc && throw(
            ArgumentError("second-order time derivatives in boundary conditions are not supported: $bc")
        )
        push!(bcs_out, bc_new)
        saw_vel_bc && continue

        # Derive matching velocity condition for periodic and Dirichlet BCs on a lowered field.
        ex = unwrap(bc.lhs - bc.rhs)
        pieces = _trace_pieces(ex)
        if length(pieces) == 2
            lhs, rhs = _unwrap_arg(bc.lhs), _unwrap_arg(bc.rhs)
            if SymbolicUtils.iscall(lhs) && SymbolicUtils.iscall(rhs)
                luop, ruop = SymbolicUtils.operation(lhs), SymbolicUtils.operation(rhs)
                if isequal(luop, ruop) && haskey(vmap, luop) &&
                        length(_trace_pieces(lhs)) == 1 && length(_trace_pieces(rhs)) == 1
                    info = vmap[luop]
                    largs = SymbolicUtils.arguments(lhs)
                    rargs = SymbolicUtils.arguments(rhs)
                    Γa, Γb = only(_trace_pieces(lhs)), only(_trace_pieces(rhs))
                    vbc = info.vop(_call_args(largs)...) ~ info.vop(_call_args(rargs)...)
                    push!(derived_bcs, (vbc, [(luop, Γa), (luop, Γb)]))
                end
            end
            continue
        end
        length(pieces) == 1 || continue
        _has_spatial_diff(ex, t) && continue
        _has_time_diff(ex, t) && continue

        # Check that this single-piece condition is a Dirichlet BC linear in one lowered field.
        calls = Any[]
        _walk(ex) do e
            SymbolicUtils.iscall(e) && SymbolicUtils.operation(e) in all_ops && push!(calls, e)
        end
        calls = unique(calls)
        length(calls) == 1 || continue
        call = only(calls)
        uop = SymbolicUtils.operation(call)
        haskey(vmap, uop) || continue
        info = vmap[uop]
        Γ = only(pieces)
        z = Symbolics.variable(gensym(:dbc))
        r = substitute(Num(ex), Dict(call => z))
        a = Symbolics.derivative(r, z)
        (_depends(a, [z]) || isequal(a, 0)) && continue
        if _depends(a, [t])
            throw(
                ArgumentError(
                    "Dirichlet condition $bc on second-order-in-time field $(nameof(uop)) has a time-dependent " *
                        "coefficient multiplying the trace; rewrite as $(Num(call)) ~ g($t) so its time derivative can be formed"
                )
            )
        end
        g = -substitute(r, Dict(z => 0)) / a
        dgdt = Symbolics.expand_derivatives(Differential(t)(g))
        if _has_time_diff(unwrap(dgdt), t)
            throw(
                ArgumentError(
                    "cannot differentiate Dirichlet data $g of $bc in time for second-order-in-time field $(nameof(uop))"
                )
            )
        end
        vcall = info.vop(_call_args(SymbolicUtils.arguments(call))...)
        push!(derived_bcs, (vcall ~ dgdt, [(uop, Γ)]))
    end

    for (vbc, keys) in derived_bcs
        any(k -> k in explicit_vel_pieces, keys) || push!(bcs_out, vbc)
    end

    for uop in targets
        if !has_vel_ic[uop]
            info = vmap[uop]
            uargs = collect(Any, SymbolicUtils.arguments(unwrap(info.dv_u)))
            uargs[info.t_pos] = t0
            example_ic = "Differential($t)($(nameof(uop))($(join(uargs, ", ")))) ~ 0"
            throw(
                ArgumentError(
                    "$(info.dv_u) is second order in time and needs an initial condition for its time derivative, " *
                        "such as $example_ic"
                )
            )
        end
    end

    # Propagate `spaces` and `regions` from each lowered field to its velocity companion.
    new_spaces = copy(disc.spaces)
    new_regions = copy(disc.regions)
    for uop in targets
        vop = _field_op(vmap[uop].dv_v)
        haskey(disc.spaces, uop) && (new_spaces[vop] = disc.spaces[uop])
        haskey(disc.regions, uop) && (new_regions[vop] = disc.regions[uop])
    end

    # Rewrite `Equation` keys in `ibp_pairs` and `disc.pairing`.
    new_ibp = [
        (k isa Equation ? _rewrite_time_eq(k, t, vmap) : k) => val for (k, val) in ibp_pairs
    ]
    new_pairing = Dict{Equation, Any}()
    for (eq, dv) in disc.pairing
        eq_new = _rewrite_time_eq(eq, t, vmap)
        uop = _field_op(dv)
        dv_new = if !isequal(eq_new, eq) && haskey(vmap, uop)
            vmap[uop].dv_v
        else
            dv
        end
        new_pairing[eq_new] = dv_new
    end

    new_disc = FEMDiscretization{typeof(disc.time)}(
        disc.domain, disc.time, new_spaces, new_regions, disc.quadrature, disc.test_space,
        disc.ibp, new_pairing, disc.codegen, disc.dirichlet, disc.natural,
        disc.boundary_check, disc.algebraic_abstol, disc.kwargs
    )
    new_dvs = [collect(Any, pdesys.dvs); Any[vmap[uop].dv_v for uop in targets]]
    new_pdesys = ModelingToolkit.PDESystem(
        [eqs_rewritten; kinematic_eqs], bcs_out, pdesys.domain, pdesys.ivs, new_dvs, pdesys.ps;
        pdesys.initial_conditions, pdesys.systems, pdesys.connector_type, pdesys.metadata,
        pdesys.gui_metadata, pdesys.description, name = nameof(pdesys)
    )
    return new_pdesys, new_disc, new_ibp
end
