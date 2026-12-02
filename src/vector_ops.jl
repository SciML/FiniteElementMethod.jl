# The vector-calculus operators of Symbolics (`Grad`, `Divergence`, `Curl`, `Laplacian`, written `grad = Grad(vars)`,
# `grad ⋅ u`, `grad × u`) rewritten to the `Differential` form that PDEBase and the kernels classify. The eager forms
# (`Grad{true}` and friends) are `Differential`s already; only the lazy ones, which build a term whose operation is the
# operator itself, are rewritten here. The product rule is not applied, so `∇⋅(ν∇u)` becomes `Dx(ν Dx(u)) + Dy(ν Dy(u))`,
# the divergence form the flux analysis reads.

const _LAZY_VECTOR_OPS = Union{Symbolics.Grad{false}, Symbolics.Divergence{false}, Symbolics.Curl{false}}

function _vector_ops(ex)
    ops = []
    _walk(e -> SymbolicUtils.iscall(e) && SymbolicUtils.operation(e) isa _LAZY_VECTOR_OPS && push!(ops, SymbolicUtils.operation(e)), ex)
    return ops
end

_has_vector_op(ex) = !isempty(_vector_ops(ex))

# The components of an array-valued expression in column-major order, as a 1-based array. `scalarize` indexes from 1,
# so an array over other axes (a field `A[0:1]`) is indexed by its own axes instead.
function _components(ex)
    axes_ = SymbolicUtils.shape(unwrap(ex))
    wrapped = Symbolics.wrap(ex)
    all(r -> first(r) == 1, axes_) || return reshape([wrapped[i...] for i in Iterators.product(axes_...)], length.(axes_)...)
    comps = Symbolics.scalarize(wrapped)
    return reshape(collect(Iterators.flatten(comps)), size(comps))
end

function _apply_vector_op(op::Symbolics.Grad, s)
    return SymbolicUtils.Const{SymbolicUtils.vartype(unwrap(s))}(unwrap.([Differential(x)(s) for x in op.vars]))
end

function _apply_vector_op(op::Symbolics.Divergence, v)
    comps = _components(v)
    return sum(i -> unwrap(Differential(op.vars[i])(comps[i])), eachindex(op.vars))
end

function _apply_vector_op(op::Symbolics.Curl{false, N}, v) where {N}
    comps = _components(v)
    D = Differential.(op.vars)
    N == 2 && return unwrap(D[1](comps[2]) - D[2](comps[1]))
    return SymbolicUtils.Const{SymbolicUtils.vartype(first(op.vars))}(
        unwrap.([D[2](comps[3]) - D[3](comps[2]), D[3](comps[1]) - D[1](comps[3]), D[1](comps[2]) - D[2](comps[1])])
    )
end

# Innermost first: a lazy term whose argument has no lazy operator is replaced, and the pass repeats on the result.
# `substitute` skips the arguments of a `Differential` unless told otherwise, and an operator can sit inside one
# (`Dx(∇(u)[1])`), so the filter admits every term; a pass that changes nothing is an error rather than a loop.
function _lower_vector_op(ex)
    ex = _unwrap_arg(ex)
    while true
        inner = nothing
        _walk(ex) do e
            inner === nothing && SymbolicUtils.iscall(e) && SymbolicUtils.operation(e) isa _LAZY_VECTOR_OPS &&
                !_has_vector_op(only(SymbolicUtils.arguments(e))) && (inner = e)
        end
        inner === nothing && return ex
        lowered = _apply_vector_op(SymbolicUtils.operation(inner), only(SymbolicUtils.arguments(inner)))
        next = _unwrap_arg(substitute(ex, Dict(inner => lowered); filterer = Returns(true)))
        isequal(next, ex) && throw(ArgumentError("cannot rewrite the vector operator $inner in $ex to Differentials"))
        ex = next
    end
    return
end

_is_array_valued(ex) = !isempty(SymbolicUtils.shape(unwrap(ex)))

# The first array term of `ex` other than the base of an index (`A[1]` of an array variable), which the analysis cannot read.
function _array_term(ex)
    ex = _unwrap_arg(ex)
    SymbolicUtils.iscall(ex) || return nothing
    args = SymbolicUtils.arguments(ex)
    SymbolicUtils.operation(ex) === getindex && (args = args[2:end])
    isempty(SymbolicUtils.shape(ex)) || return ex
    for a in args
        term = _array_term(a)
        term === nothing || return term
    end
    return nothing
end

# An array variable `A(x, y)` read through an index is a plain field; anything else with array shape is computed.
_is_field(a) = SymbolicUtils.iscall(a) && SymbolicUtils.issym(SymbolicUtils.operation(a))
_is_computed_array(a) = !isempty(SymbolicUtils.shape(a)) && !_is_field(a)

# The outermost scalar subterms of `ex` that read a computed array (`sum(∇u)`, `∇u ⋅ ∇u`, `(M * ∇u)[1]`), wherever they sit,
# also inside a `Differential`. Plain fields read through an index (`A[0]`) are not touched.
function _array_reads!(found, ex)
    SymbolicUtils.iscall(ex) || return found
    args = SymbolicUtils.arguments(ex)
    SymbolicUtils.operation(ex) === getindex && _is_field(args[1]) && (args = args[2:end])
    if isempty(SymbolicUtils.shape(ex)) && any(_is_computed_array, args)
        push!(found, ex)
    else
        foreach(a -> _array_reads!(found, a), args)
    end
    return found
end

# `ex` with each such subterm scalarized on its own, so that `scalarize`, which indexes arrays from 1, never sees an
# offset-indexed field elsewhere in the expression; an array term that remains is an error.
function _scalarized(ex)
    ex = _unwrap_arg(ex)
    # An outer read can hold an inner one that only shows once the outer is scalarized, so the pass repeats; each pass
    # removes an array operation, so the cap is only a guard.
    for _ in 1:100
        reads = _array_reads!(Any[], ex)
        isempty(reads) && break
        rules = Dict(r => _unwrap_arg(Symbolics.scalarize(Symbolics.wrap(r))) for r in reads)
        ex = _unwrap_arg(substitute(ex, rules; filterer = Returns(true)))
    end
    term = _array_term(ex)
    term === nothing || throw(ArgumentError("cannot rewrite to scalar Differentials: the array term $term remains in $ex"))
    return ex
end

# `Symbolics.scalarize` reads `A[i]` of an array variable or field over other axes than `1:n` at the wrong position, so
# lowering sees each such read in `ex` as a scalar of its own, a field of the same arguments. Its name is a `gensym`, so
# that it is no variable of the user's.
function _offset_reads!(hidden, ex)
    _walk(ex) do e
        SymbolicUtils.iscall(e) && SymbolicUtils.operation(e) === getindex && isempty(SymbolicUtils.shape(e)) || return
        base = first(SymbolicUtils.arguments(e))
        (_is_field(base) || SymbolicUtils.issym(base)) && any(r -> first(r) != 1, SymbolicUtils.shape(base)) || return
        name = gensym(Symbol(e))
        at = _is_field(base) ? SymbolicUtils.arguments(base) : []
        hidden[e] = unwrap(isempty(at) ? Symbolics.variable(name) : first(@variables $name(..))(at...))
    end
    return hidden
end

# The scalar equations that `eq` stands for: itself, or one per component when its sides are vectors (a 3D curl
# equation, written with a lazy or an eager operator). The sides must have the same number of components.
function _scalar_equations(eq::Equation)
    lazy = _has_vector_op(eq.lhs) || _has_vector_op(eq.rhs)
    lazy || _is_array_valued(eq.lhs) || _is_array_valued(eq.rhs) || return [eq]
    hidden = _offset_reads!(_offset_reads!(Dict(), eq.lhs), eq.rhs)
    shown = Dict(v => k for (k, v) in hidden)
    swap(ex, rules) = _unwrap_arg(substitute(ex, rules; filterer = Returns(true)))
    lhs, rhs = _lower_vector_op(swap(eq.lhs, hidden)), _lower_vector_op(swap(eq.rhs, hidden))
    if _is_array_valued(lhs) || _is_array_valued(rhs)
        (_is_array_valued(lhs) && _is_array_valued(rhs) && size(_components(lhs)) == size(_components(rhs))) ||
            throw(ArgumentError("equation $eq has sides with different shapes, so it cannot be split into scalar equations"))
        pairs = zip(vec(_components(lhs)), vec(_components(rhs)))
    else
        pairs = [(lhs, rhs)]
    end
    restored(ex) = Symbolics.wrap(swap(_scalarized(ex), shown))
    return Equation[restored(a) ~ restored(b) for (a, b) in pairs]
end

_flat_equations(eq::Equation) = [eq]
# Appended in place: a `reduce(vcat, ...)` with an `init` copies the accumulated prefix at every equation.
_flat_equations(eqs) = mapfoldl(_flat_equations, append!, eqs; init = Equation[])

# The equations of `eqs` with the lazy vector operators rewritten to `Differential`s, vector equations split into
# components. Anything else is returned as it is.
lower_vector_ops(eqs) = mapfoldl(_scalar_equations, append!, _flat_equations(eqs); init = Equation[])

# The `pdesys` itself when no equation or condition uses a lazy operator, so a system in the `Differential` form
# reaches PDEBase untouched. A rewritten system leaves out `analytic` and `analytic_func`, which assembly does not read:
# PDEBase splits array unknowns but not their vector analytic equations, and then rejects the count.
function lower_vector_ops(pdesys::ModelingToolkit.PDESystem)
    eqs = vcat(_flat_equations(pdesys.eqs), _flat_equations(pdesys.bcs))
    flat = all(e -> e isa Equation, pdesys.eqs) && all(e -> e isa Equation, pdesys.bcs)
    ops = mapfoldl(e -> [_vector_ops(e.lhs); _vector_ops(e.rhs)], append!, eqs; init = [])
    isempty(ops) && flat && !any(e -> _is_array_valued(e.lhs) || _is_array_valued(e.rhs), eqs) && return pdesys
    # Symbolics differentiates by any variable without complaint, which would leave a stray `Differential` for PDEBase.
    for op in ops, x in op.vars
        any(iv -> isequal(unwrap(iv), x), pdesys.ivs) ||
            throw(ArgumentError("the operator $op is taken in $(Num.(collect(op.vars))), but $(Num(x)) is not an independent variable of the PDESystem, whose are $(Num.(pdesys.ivs))"))
    end
    return ModelingToolkit.PDESystem(
        lower_vector_ops(pdesys.eqs), lower_vector_ops(pdesys.bcs), pdesys.domain, pdesys.ivs, pdesys.dvs, pdesys.ps;
        pdesys.initial_conditions, pdesys.systems, pdesys.connector_type, pdesys.metadata, pdesys.gui_metadata,
        pdesys.description, name = nameof(pdesys)
    )
end

# An equation key of `ibp` or `pairing`, lowered like the equations it names; other keys are left as they are. An
# integer key indexes the flattened input equations, so it names every component of a vector equation: `spans[i]` is
# the range of lowered equations that input equation `i` became.
_lowered_keys(key::Equation, spans) = lower_vector_ops([key])
function _lowered_keys(key::Integer, spans)
    spans === nothing && return [key]
    key in eachindex(spans) || throw(ArgumentError("the integer key $key is not the index of an equation of the system, which has $(length(spans))"))
    return collect(spans[Int(key)])   # `true` is the key 1 of a `Dict`, but does not index
end
_lowered_keys(key, spans) = [key]

function _lowering_spans(eqs)
    stop = 0
    return map(_flat_equations(eqs)) do eq
        start = stop + 1
        stop += length(_scalar_equations(eq))
        start:stop
    end
end

# The options of `ibp` or `pairing` with their equation keys lowered. Two keys that lower to one equation, a lazy
# equation and its expansion, must carry the same value (`same`), or one of them would win by dictionary order.
function _lowered_options(options, same, name, spans = nothing)
    lowered = Dict{Any, Any}()
    origin = Dict{Any, Any}()
    for (key, value) in options, k in _lowered_keys(key, spans)
        if haskey(lowered, k)
            same(lowered[k], value) || throw(
                ArgumentError("the $name keys $(origin[k]) and $key are the same equation once the vector operators are rewritten, but their values $(lowered[k]) and $value differ")
            )
        else
            lowered[k], origin[k] = value, key
        end
    end
    return lowered
end

# Two integration-by-parts policies are the same when they are of one type and, for `Weighted`, have equal weights.
_same_policy(a, b) = typeof(a) == typeof(b) && (!(a isa Weighted) || isequal(a.w, b.w))
