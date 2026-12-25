# Scalar mesh integrals. A `Symbolics.Integral` whose variables are exactly the spatial coordinates,
# each over the bounding box of that mesh axis, is a scalar. It is removed from the equation before
# `StrongForm.analyse` and put back as `ι * r`, where `r` is the Galerkin residual of the scalar's
# coefficient (no boundary conditions, no periodic ties). State-free, time-free, linear coefficients are
# folded into `K` and `F`. Anything else is added in the residual, and a state-dependent integrand widens
# the Jacobian by the rank-1 term `r * (∂ι/∂u)'`.
#
# The residual contribution uses the same sign as the rest of the assembly: the discrete residual is
# `M du + K u − F + N`, and the coefficient residual `r` is that form for the equation `∂e/∂ι ~ 0`.

struct IntegralSpec
    eq::Int
    integrand::Any
    coef::Any
end

struct IntegralTerm
    f::Any
    df::Any
    time::Bool
    K::Any
    F::Any
    sources::Any
    nonlinear::Any
end

struct IntegralBuild
    terms::Vector{IntegralTerm}
    ctx::Any
    p::Vector{Float64}
    state::Bool
    time::Bool
    coef_nonlinear::Bool
end

struct MeshIntegrals
    terms::Vector{IntegralTerm}
    ctx::Any
    p::Vector{Float64}
    lock::ReentrantLock
    prescribed::BitVector
    ismirror::BitVector
    master::Vector{Int}
    ties::Vector{Pair{Int, Int}}
    k_to_j::Any
    r::Vector{Float64}
    g::Vector{Float64}
    acc::Vector{Float64}
    localJ::SparseMatrixCSC{Float64, Int}
    jbuf::SparseMatrixCSC{Float64, Int}
    sourcebuf::Vector{Float64}
end

function _equation_list(eqs)
    out = Equation[]
    for eq in eqs
        eq isa Equation && (push!(out, eq); continue)
        eq isa AbstractVector && (append!(out, _equation_list(eq)); continue)
        throw(ArgumentError(lazy"expected an equation, got $(typeof(eq))"))
    end
    return out
end

function _known_parameters(sys)
    ps = sys.ps isa SciMLBase.NullParameters ? () : sys.ps
    return Dict{Any, Any}(unwrap(p.first) => p.second for p in ps if p isa Pair && p.second isa Number)
end

function _structurally_zero(ex)
    x = unwrap(ex)
    # An integer `0` from the strong-form split, and the symbolic constant `0` that
    # `Symbolics.derivative` returns when the expression does not contain the variable.
    # That constant prints as `0` and is not `isequal` to the integer `0`. `iszero` and
    # `==` on it return a symbolic, so they cannot be used as a Bool. `_iszero` unwraps
    # the constant and returns a Bool, and it is false for a non-constant expression.
    isequal(x, 0) && return true
    return SymbolicUtils._iszero(x)
end

_contains_integral(ex) = let ex = unwrap(ex)
    SymbolicUtils.iscall(ex) &&
        (SymbolicUtils.operation(ex) isa Symbolics.Integral || any(_contains_integral, SymbolicUtils.arguments(ex)))
end

function _reject_condition_integrals(bcs)
    for bc in _equation_list(bcs)
        (_contains_integral(bc.lhs) || _contains_integral(bc.rhs)) && throw(
            ArgumentError(lazy"an Integral in a boundary or initial condition is not supported; write the integral in the equation")
        )
    end
    return nothing
end

function _finite_endpoint(x, params)
    x = unwrap(substitute(Num(x), params))
    SymbolicUtils.isconst(x) || return nothing
    v = SymbolicUtils.unwrap_const(x)
    return v isa Real && isfinite(v) ? Float64(v) : nothing
end

function _mesh_bounds(grid)
    nodes = Ferrite.getnodes(grid)
    dim = length(first(nodes).x)
    lo, hi = fill(Inf, dim), fill(-Inf, dim)
    for node in nodes, d in 1:dim
        lo[d] = min(lo[d], node.x[d])
        hi[d] = max(hi[d], node.x[d])
    end
    return lo, hi
end

function _check_integral_domain(vars, domains, ctx, disc, params)
    lo, hi = _mesh_bounds(disc.domain.mesh)
    covered = falses(length(ctx.sivs))
    seen = Any[]
    for (var, domain) in zip(vars, domains)
        any(isequal(unwrap(var)), unwrap.(seen)) && throw(ArgumentError(lazy"$(Num(var)) is integrated twice"))
        push!(seen, var)
        d = findfirst(s -> isequal(unwrap(s), unwrap(var)), ctx.sivs)
        d === nothing && throw(ArgumentError(lazy"Integral variable $(Num(var)) is not a spatial independent variable"))
        covered[d] && throw(ArgumentError(lazy"$(Num(var)) is integrated twice"))
        covered[d] = true
        domain isa DomainSets.ClosedInterval || throw(
            ArgumentError(lazy"Integral limits of $(Num(var)) must be a ClosedInterval, got $domain")
        )
        a, b = domain.left, domain.right
        fa, fb = _finite_endpoint(a, params), _finite_endpoint(b, params)
        (fa === nothing || fb === nothing) && throw(
            ArgumentError(lazy"a running Integral in $(Num(var)) is not supported; write it as a differential equation")
        )
        lo_i, hi_i = minmax(fa, fb)
        isapprox(lo_i, lo[d]; atol = 1.0e-8, rtol = 1.0e-8) && isapprox(hi_i, hi[d]; atol = 1.0e-8, rtol = 1.0e-8) ||
            throw(
            ArgumentError(
                lazy"Integral limits of $(Num(var)) are ($fa, $fb), but the mesh bounding box on that axis is ($(lo[d]), $(hi[d])); this release integrates over the whole mesh"
            )
        )
    end
    if !all(covered)
        sep = ", "
        got = join(string.(Num.(vars)), sep)
        missing = join(string.(Num.(ctx.sivs[.!covered])), sep)
        throw(ArgumentError(lazy"Integral over $got does not cover $missing"))
    end
    return nothing
end

function _peel_integral(ex)
    vars, domains = Any[], Any[]
    cur = unwrap(ex)
    while SymbolicUtils.iscall(cur) && SymbolicUtils.operation(cur) isa Symbolics.Integral
        pairing = SymbolicUtils.operation(cur).domain
        push!(vars, pairing.variables)
        push!(domains, pairing.domain)
        cur = unwrap(only(SymbolicUtils.arguments(cur)))
    end
    return vars, domains, cur
end

function _replace_integrals(ex, found, ctx, disc, params)
    ex = unwrap(ex)
    SymbolicUtils.iscall(ex) || return ex
    op, args = SymbolicUtils.operation(ex), SymbolicUtils.arguments(ex)
    if op isa Differential && any(_contains_integral, args)
        throw(ArgumentError(lazy"an Integral inside a derivative is not supported; write a running integral as a differential equation"))
    end
    if op isa Symbolics.Integral
        vars, domains, integrand = _peel_integral(ex)
        _contains_integral(integrand) && throw(
            ArgumentError(
                lazy"an Integral of another Integral that is not a nested integral over the remaining coordinates is not supported"
            )
        )
        _check_integral_domain(vars, domains, ctx, disc, params)
        ι = Symbolics.variable(gensym(:integral))
        push!(found, (; ι, integrand))
        return unwrap(ι)
    end
    newargs = map(a -> _replace_integrals(a, found, ctx, disc, params), args)
    all(splat(isequal), zip(args, newargs)) && return ex
    op isa Differential && return unwrap(op(only(newargs)))
    return unwrap(substitute(ex, Dict(zip(args, newargs)); fold = Val(true), filterer = Returns(true)))
end

function _zero_integrals(ex)
    ex = unwrap(ex)
    SymbolicUtils.iscall(ex) || return ex
    op, args = SymbolicUtils.operation(ex), SymbolicUtils.arguments(ex)
    op isa Symbolics.Integral && return 0
    newargs = map(_zero_integrals, args)
    all(splat(isequal), zip(args, newargs)) && return ex
    op isa Differential && return unwrap(op(only(newargs)))
    return unwrap(substitute(ex, Dict(zip(args, newargs)); fold = Val(true), filterer = Returns(true)))
end

function _rewrite_equation(eq, index, specs, ctx, disc, params)
    found = NamedTuple{(:ι, :integrand), Tuple{Any, Any}}[]
    lhs = _replace_integrals(eq.lhs, found, ctx, disc, params)
    rhs = _replace_integrals(eq.rhs, found, ctx, disc, params)
    isempty(found) && return eq
    e = unwrap(lhs - rhs)
    zeros_at = Dict(unwrap(item.ι) => 0 for item in found)
    for item in found
        d1 = Symbolics.derivative(e, unwrap(item.ι))
        for other in found
            _structurally_zero(Symbolics.derivative(d1, unwrap(other.ι))) || throw(
                ArgumentError(
                    lazy"an Integral is inside a nonlinear function of itself; add it as its own term or multiply it by an expression that does not contain it"
                )
            )
        end
        coef = substitute(d1, zeros_at)
        _structurally_zero(coef) && continue
        push!(specs, IntegralSpec(index, item.integrand, coef))
    end
    return Equation(substitute(e, zeros_at), 0)
end

function _replace_eqs(sys, eqs; bcs = sys.bcs, name = sys.name)
    return ModelingToolkit.PDESystem(
        eqs, bcs, sys.domain, sys.ivs, sys.dvs, sys.ps;
        initial_conditions = sys.initial_conditions, systems = sys.systems, metadata = sys.metadata,
        checks = false, description = sys.description, name
    )
end

function _strip_integrals(sys, ctx, disc)
    eqs = _equation_list(sys.eqs)
    specs = IntegralSpec[]
    params = _known_parameters(sys)
    new_eqs = Equation[]
    changed = false
    for (i, eq) in enumerate(eqs)
        neweq = _rewrite_equation(eq, i, specs, ctx, disc, params)
        push!(new_eqs, neweq)
        changed |= !isequal(neweq, eq)
    end
    return changed ? _replace_eqs(sys, new_eqs) : sys, specs
end

function _ibp_strip_integrals(ibp)
    return map(ibp) do (key, policy)
        key isa Equation || return key => policy
        return Equation(_zero_integrals(unwrap(key.lhs)), _zero_integrals(unwrap(key.rhs))) => policy
    end
end

function _analyse_scalar(ex, at, ctx, sys, v, disc)
    n = length(ctx.ops)
    eqs = Equation[i == at ? Equation(unwrap(ex), 0) : Equation(0, 0) for i in 1:n]
    tiny = _replace_eqs(sys, eqs; bcs = Equation[], name = :integral_piece)
    return StrongForm.analyse(tiny, v, _boundary_map(Equation[], v, disc))
end

_flux_or_mass(an, e) = !_structurally_zero(an.mass[e]) || any(!_structurally_zero, an.flux[e])

function _compile_integrand(spec, ctx, sys, v, disc)
    an = _analyse_scalar(spec.integrand, 1, ctx, sys, v, disc)
    if !_structurally_zero(an.mass[1])
        throw(ArgumentError(lazy"the integrand of an Integral contains a time derivative, which is not supported"))
    end
    any(!_structurally_zero, an.flux[1]) && throw(
        ArgumentError(
            lazy"the integrand of an Integral contains a second derivative; this release integrates field values and first derivatives"
        )
    )
    slots, rem = an.slots, an.remainder[1]
    arguments = (slots.U, slots.G, slots.X, slots.T, slots.P)
    f = compile(assert_differentiated(rem), arguments)
    dfex = [checked_derivative(rem, s) for s in [slots.U; slots.G]]
    state = any(!_structurally_zero, dfex)
    df = state ? compile_tuple(dfex, arguments) : nothing
    return f, df, depends(rem, [slots.T])
end

function _compile_coefficient(spec, field, space, pvals, ctx, sys, v, disc)
    an = _analyse_scalar(spec.coef, field, ctx, sys, v, disc)
    _flux_or_mass(an, field) && throw(
        ArgumentError(
            lazy"an Integral multiplies a second-order term or a time derivative; this release supports an Integral added to the equation or multiplying a term with no second derivative and no time derivative"
        )
    )
    wf = weak_form(an)
    for term in wf.volume
        term.kind in (:mass, :bilinear) && term.timedep && throw(
            ArgumentError(
                lazy"an Integral multiplies a term whose coefficient depends on time; write that coefficient outside the integral or keep it independent of time"
            )
        )
    end
    kernels = emit_kernels(wf)
    qctx = _fresh_values(AssemblyContext(space.dh, space.fields, space.cellvalues, space.facetvalues))
    n = Ferrite.ndofs(space.dh)
    Kc, Fc = copy(space.pattern), zeros(n)
    linear = Tuple(k for k in kernels if k.kind !== :nonlinear)
    isempty(linear) || assemble_linear!(copy(space.pattern), Kc, Fc, qctx, linear, pvals)
    nonlinear = nothing
    nk = Tuple(k for k in kernels if k.kind === :nonlinear)
    if !isempty(nk)
        op = NonlinearOperator(_fresh_values(qctx), nk; pattern = copy(space.pattern))
        nonlinear = FEMNonlinear(op, pvals, falses(n))
    end
    sources = any(term.kind === :source && term.timedep for term in wf.volume) ?
        Tuple(k for k in kernels if k.kind === :source) : nothing
    bilinear = any(k -> k.kind === :bilinear, kernels)
    return (; K = bilinear ? Kc : nothing, F = sources === nothing ? Fc : nothing, sources, nonlinear, time = sources !== nothing)
end

_as_float(x::StructuralZero) = 0.0
_as_float(x::Number) = Float64(x)

function _scatter_g!(g, dstate, vals, ranges, dofs, q, dΩ)
    ds = map(_as_float, dstate isa Tuple ? dstate : (dstate,))
    NF = length(ranges)
    DIM = length(Ferrite.shape_gradient(first(vals), q, 1))
    for b in 1:NF
        cols = ranges[b]
        isempty(cols) && continue
        vb = vals[b]
        base = NF + (b - 1) * DIM
        for (j, loc) in enumerate(cols)
            φ, ∇φ = Ferrite.shape_value(vb, q, j), Ferrite.shape_gradient(vb, q, j)
            val = ds[b] * φ
            for d in 1:DIM
                val += ds[base + d] * ∇φ[d]
            end
            g[dofs[loc]] += val * dΩ
        end
    end
    return nothing
end

function _cell_iota!(g, f, df, vals, xs, ranges, dofs, u_elem, t, p)
    ve = first(vals)
    ι = 0.0
    NF = length(ranges)
    for q in 1:Ferrite.getnquadpoints(ve)
        dΩ = Ferrite.getdetJdV(ve, q)
        X = Ferrite.spatial_coordinate(ve, q, xs)
        U = _field_values(vals, q, u_elem, ranges)
        grads = _field_gradients(vals, q, u_elem, ranges, X)
        DIM = length(X)
        G = ntuple(m -> grads[cld(m, DIM)][mod1(m, DIM)], NF * DIM)
        ι += f(U, G, X, t, p) * dΩ
        df === nothing || _scatter_g!(g, df(U, G, X, t, p), vals, ranges, dofs, q, dΩ)
    end
    return ι
end

function _iota_and_gradient!(g, f, df, ctx, u, t, p)
    g === nothing || fill!(g, 0)
    cvs = Tuple(values(ctx.cellvalues))
    u_elem = zeros(_max_ndofs(ctx.dh))
    ι = 0.0
    for sdh in ctx.dh.subdofhandlers
        ranges = ntuple(i -> _field_range(sdh, ctx.fields[i]), length(ctx.fields))
        for cell in Ferrite.CellIterator(sdh)
            _reinit_all!(cvs, cell)
            dofs = Ferrite.celldofs(cell)
            for (a, d) in enumerate(dofs)
                u_elem[a] = u[d]
            end
            xs = Ferrite.getcoordinates(cell)
            ι += _cell_iota!(g, f, df, cvs, xs, ranges, dofs, u_elem, t, p)
        end
    end
    return ι
end

function _prepare_integrals!(K, F, space, pvals, inputs)
    inputs === nothing && return nothing
    specs, eqfield, sys, v, disc, ctx = inputs
    isempty(specs) && return nothing
    qctx = _fresh_values(AssemblyContext(space.dh, space.fields, space.cellvalues, space.facetvalues))
    u0 = zeros(Ferrite.ndofs(space.dh))
    terms = IntegralTerm[]
    state = false
    time = false
    coef_nonlinear = false
    for spec in specs
        f, df, itime = _compile_integrand(spec, ctx, sys, v, disc)
        coef = _compile_coefficient(spec, eqfield[spec.eq], space, pvals, ctx, sys, v, disc)
        if df === nothing && !itime && !coef.time && coef.nonlinear === nothing
            ι = _iota_and_gradient!(nothing, f, nothing, qctx, u0, 0.0, pvals)
            coef.K === nothing || (nonzeros(K) .+= ι .* nonzeros(coef.K))
            coef.F === nothing || (F .+= ι .* coef.F)
            continue
        end
        push!(terms, IntegralTerm(f, df, itime || coef.time, coef.K, coef.F, coef.sources, coef.nonlinear))
        state |= df !== nothing
        time |= itime || coef.time
        coef_nonlinear |= coef.nonlinear !== nothing
    end
    return isempty(terms) ? nothing : IntegralBuild(terms, qctx, collect(Float64, pvals), state, time, coef_nonlinear)
end

function _widen_free_rows(K, prescribed, ties)
    n = size(K, 1)
    blocked = falses(n)
    blocked[prescribed] .= true
    for (m, _) in ties
        blocked[m] = true
    end
    I, J, V = findnz(K)
    for i in 1:n
        blocked[i] && continue
        for j in 1:n
            push!(I, i)
            push!(J, j)
            push!(V, 0.0)
        end
    end
    return sparse(I, J, V, n, n)
end

function _nnz_map(src::SparseMatrixCSC, dst::SparseMatrixCSC)
    src.colptr == dst.colptr && src.rowval == dst.rowval && return nothing
    rows_d, rows_s = rowvals(dst), rowvals(src)
    map = Vector{Int}(undef, nnz(src))
    for j in axes(src, 2)
        rd = nzrange(dst, j)
        for k in nzrange(src, j)
            kk = searchsortedfirst(view(rows_d, rd), rows_s[k])
            map[k] = rd[kk]
        end
    end
    return map
end

function _materialize_integrals(build, K, prescribed, ties)
    build === nothing && return nothing, copy(K)
    n = size(K, 1)
    proto = copy(K)
    k_to_j = nothing
    if build.state
        proto = _widen_free_rows(K, prescribed, ties)
        k_to_j = _nnz_map(K, proto)
    end
    prescribed_mask, ismirror, master = falses(n), falses(n), zeros(Int, n)
    prescribed_mask[prescribed] .= true
    for (m, s) in ties
        ismirror[m] = true
        master[m] = s
    end
    localJ = copy(K)
    fill!(nonzeros(localJ), 0)
    jbuf = copy(proto)
    fill!(nonzeros(jbuf), 0)
    mi = MeshIntegrals(
        build.terms, build.ctx, build.p, ReentrantLock(), prescribed_mask, ismirror, master,
        collect(Pair{Int, Int}, ties), k_to_j, zeros(n), zeros(n), zeros(n), localJ, jbuf, zeros(n)
    )
    return mi, proto
end

function _coef_residual!(r, term, mi, u, t)
    fill!(r, 0)
    term.K === nothing || mul!(r, term.K, u)
    term.F === nothing || (r .-= term.F)
    if term.sources !== nothing
        assemble_sources!(mi.sourcebuf, mi.ctx, term.sources, mi.p, t)
        r .-= mi.sourcebuf
    end
    term.nonlinear === nothing || add_nonlinear!(r, term.nonlinear, u, t)
    return r
end

function _iota!(mi, term, u, t)
    return _iota_and_gradient!(term.df === nothing ? nothing : mi.g, term.f, term.df, mi.ctx, u, t, mi.p)
end

function _accumulate!(res, r, ι, mi)
    for i in eachindex(r)
        (mi.prescribed[i] || mi.ismirror[i]) && continue
        res[i] += ι * r[i]
    end
    for (m, s) in mi.ties
        mi.prescribed[s] && continue
        res[s] += ι * r[m]
    end
    return res
end

function _add_folded_matrix!(J, A, scale, mi)
    (A === nothing || iszero(scale)) && return nothing
    rows, vals, out = rowvals(A), nonzeros(A), nonzeros(J)
    map = mi.k_to_j
    for j in axes(A, 2), k in nzrange(A, j)
        v = scale * vals[k]
        iszero(v) && continue
        i = rows[k]
        if mi.ismirror[i]
            s = mi.master[i]
            (s == 0 || mi.prescribed[s]) && continue
            out[_position(J, s, j)] += v
        elseif !mi.prescribed[i]
            out[map === nothing ? k : map[k]] += v
        end
    end
    return nothing
end

function _add_dense_row!(J, i, scale, g)
    iszero(scale) && return nothing
    rows, out = rowvals(J), nonzeros(J)
    for j in axes(J, 2)
        rj = nzrange(J, j)
        k = searchsortedfirst(view(rows, rj), i)
        out[rj[k]] += scale * g[j]
    end
    return nothing
end

function _add_rank1!(J, r, g, mi)
    for i in eachindex(r)
        (mi.prescribed[i] || mi.ismirror[i]) && continue
        _add_dense_row!(J, i, r[i], g)
    end
    for (m, s) in mi.ties
        mi.prescribed[s] && continue
        _add_dense_row!(J, s, r[m], g)
    end
    return nothing
end

function _jacobian_unlocked!(J, mi, u, t)
    for term in mi.terms
        ι = _iota!(mi, term, u, t)
        _coef_residual!(mi.r, term, mi, u, t)
        _add_folded_matrix!(J, term.K, ι, mi)
        if term.nonlinear !== nothing
            fill!(nonzeros(mi.localJ), 0)
            add_nonlinear_jacobian!(mi.localJ, term.nonlinear, u, t)
            _add_folded_matrix!(J, mi.localJ, ι, mi)
        end
        term.df === nothing || _add_rank1!(J, mi.r, mi.g, mi)
    end
    return J
end

function _residual_unlocked!(res, mi, u, t)
    for term in mi.terms
        ι = _iota!(mi, term, u, t)
        _coef_residual!(mi.r, term, mi, u, t)
        _accumulate!(res, mi.r, ι, mi)
    end
    return res
end

function add_integral_residual!(res, mi::MeshIntegrals, du, u::AbstractVector{<:AbstractFloat}, t)
    @lock mi.lock _residual_unlocked!(res, mi, u, t)
    return res
end

function add_integral_residual!(res, mi::MeshIntegrals, du, u::AbstractVector{ForwardDiff.Dual{Tg, V, P}}, t) where {Tg, V <: AbstractFloat, P}
    uv = ForwardDiff.value.(u)
    @lock mi.lock begin
        fill!(mi.acc, 0)
        _residual_unlocked!(mi.acc, mi, uv, t)
        fill!(nonzeros(mi.jbuf), 0)
        _jacobian_unlocked!(mi.jbuf, mi, uv, t)
        partials = [ForwardDiff.partials(x, k) for x in u, k in 1:P]
        dacc = mi.jbuf * partials
        for i in eachindex(res)
            res[i] += ForwardDiff.Dual{Tg}(mi.acc[i], ForwardDiff.Partials(ntuple(k -> dacc[i, k], Val(P))))
        end
    end
    return res
end

add_integral_residual!(res, mi::MeshIntegrals, du, u, t) = throw(
    ArgumentError(
        lazy"an Integral term evaluates AbstractFloat states and first-order ForwardDiff Duals of them; got $(eltype(u))"
    )
)

function _scatter_scaled!(J, A, scale, idx)
    out, vals = nonzeros(J), nonzeros(A)
    if idx === nothing
        out .+= scale .* vals
    else
        for k in eachindex(vals)
            out[idx[k]] += scale * vals[k]
        end
    end
    return J
end

function place_operator_jacobian!(J, K, M, γ, N, u, t, mi::MeshIntegrals)
    check_pattern(J, mi.jbuf, "the Jacobian")
    # Hold this lock before any nonlinear-operator lock: the residual path takes them in that order.
    @lock mi.lock begin
        if mi.k_to_j === nothing
            if M === nothing
                copyto!(nonzeros(J), nonzeros(K))
            else
                nonzeros(J) .= nonzeros(K) .+ γ .* nonzeros(M)
            end
            N === nothing || add_nonlinear_jacobian!(J, N, u, t)
        else
            fill!(nonzeros(J), 0)
            _scatter_scaled!(J, K, 1.0, mi.k_to_j)
            M === nothing || _scatter_scaled!(J, M, γ, mi.k_to_j)
            if N !== nothing
                fill!(nonzeros(mi.localJ), 0)
                add_nonlinear_jacobian!(mi.localJ, N, u, t)
                _scatter_scaled!(J, mi.localJ, 1.0, mi.k_to_j)
            end
        end
        _jacobian_unlocked!(J, mi, u, t)
    end
    return J
end
