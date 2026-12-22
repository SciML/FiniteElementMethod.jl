# The vector-calculus operators of Symbolics (`Grad`, `Divergence`, `Curl`, `Laplacian`, written `grad = Grad(vars)`,
# `grad ⋅ u`, `grad × u`) rewritten to the `Differential` form that PDEBase and the kernels classify. The eager forms
# (`Grad{true}` and friends) are `Differential`s already; only the lazy ones, which build a term whose operation is the
# operator itself, are rewritten here. The product rule is not applied, so `∇⋅(ν∇u)` becomes `Dx(ν Dx(u)) + Dy(ν Dy(u))`,
# the divergence form the flux analysis reads.

# `Laplacian{false}` is an abstract type without instances until Symbolics 7.51, where `Laplacian(vars)` composes a
# `Divergence` with a `Grad`; from then on it is an operator of its own.
const _LAZY_VECTOR_OPS = Union{Symbolics.Grad{false}, Symbolics.Divergence{false}, Symbolics.Curl{false}, Symbolics.Laplacian{false}}

_is_vector_op(ex) = SymbolicUtils.iscall(ex) && SymbolicUtils.operation(ex) isa _LAZY_VECTOR_OPS
_has_vector_op(ex) = SymbolicUtils.query(_is_vector_op, unwrap(ex))

_op_vars(op) = op.vars
_op_vars(op::Symbolics.Laplacian) = [op.grad.vars; op.div.vars]

_eager(op::Symbolics.Grad) = Symbolics.Grad{true}(op.vars; check = false)
_eager(op::Symbolics.Divergence) = Symbolics.Divergence{true}(op.vars; check = false)
_eager(op::Symbolics.Curl{false, N}) where {N} = Symbolics.Curl{true, N}(op.vars; check = false)
_eager(op::Symbolics.Laplacian) = Symbolics.Laplacian{true}(_eager(op.grad), _eager(op.div); check = false)

_is_array_valued(ex) = SymbolicUtils.is_array_shape(SymbolicUtils.shape(unwrap(ex)))

# An array variable `A(x, y)[1:2]` or array parameter `q[1:2]`, whose elements are plain fields and parameters.
_is_array_variable(ex) = _is_array_valued(ex) &&
    (SymbolicUtils.issym(ex) || SymbolicUtils.iscall(ex) && SymbolicUtils.issym(SymbolicUtils.operation(ex)))

_symbolic(value, ex) = SymbolicUtils.Const{SymbolicUtils.vartype(ex)}(value)

# The components of a rewritten array term. Its axes start at 1, as `scalarize` assumes.
_components(ex) = map(c -> _symbolic(unwrap(c), ex), SymbolicUtils.scalarize(ex))

# The state of a rewrite, shared by the equations of a system. A subexpression that occurs many times is stored once,
# so `terms`, keyed by identity, makes the cost that of the stored graph and not of the written-out tree.
# `offset_reads` maps a stand-in symbol to the element it stands for of an array over other axes than `1:n`.
struct VectorLowering
    terms::IdDict{Any, Any}
    offset_reads::Dict{Any, Any}
end
VectorLowering() = VectorLowering(IdDict(), Dict())

function _rewrite(ex, state::VectorLowering)
    SymbolicUtils.iscall(ex) || _is_array_variable(ex) || return ex
    return get!(() -> _rewrite_term(ex, state), state.terms, ex)
end

# Bottom-up: a lazy operator becomes its `Differential`s and a scalar that reads an array (`sum(∇u)`, `(M * ∇u)[1]`)
# becomes scalar arithmetic, so an array term survives only as an operand of another array term.
function _rewrite_term(ex, state)
    if _is_array_variable(ex)
        SymbolicUtils.shape(ex) isa SymbolicUtils.Unknown &&
            throw(ArgumentError(lazy"the array $ex has no declared axes, so it cannot be split into components; declare it with its axes, as in `q[1:2]`"))
        return _symbolic([_element(ex, i, state) for i in Iterators.product(SymbolicUtils.shape(ex)...)], ex)
    end
    op, args = SymbolicUtils.operation(ex), SymbolicUtils.arguments(ex)
    op === getindex && return _rewrite_index(ex, args, state)
    newargs = map(a -> _rewrite(a, state), args)
    if op isa _LAZY_VECTOR_OPS
        operand = only(newargs)
        return _symbolic(_eager(op)(_is_array_valued(operand) ? _components(operand) : operand), ex)
    end
    all(splat(===), zip(newargs, args)) && return ex
    # Applied anew rather than rebuilt, so that nested derivatives in one variable merge as in a hand-written term.
    op isa Differential && return _is_array_valued(ex) ? _symbolic(map(op, _components(only(newargs))), ex) : op(only(newargs))
    # A gradient can cancel, which leaves a function of numbers; written by hand, such a term is a number.
    all(SymbolicUtils.isconst, newargs) && !(op isa SymbolicUtils.BasicSymbolic) &&
        return _symbolic(op(map(SymbolicUtils.unwrap_const, newargs)...), ex)
    rebuilt = SymbolicUtils.maketerm(typeof(ex), op, newargs, SymbolicUtils.metadata(ex))
    _is_array_valued(ex) || !any(_is_array_valued, newargs) || return _symbolic(SymbolicUtils.scalarize(rebuilt), ex)
    return rebuilt
end

function _rewrite_index(ex, args, state)
    base, index = args[1], map(SymbolicUtils.unwrap_const, args[2:end])
    static = all(i -> i isa Union{Integer, AbstractRange, Colon}, index)
    if _is_array_variable(base) && !_is_array_valued(ex)
        return static && !(SymbolicUtils.shape(base) isa SymbolicUtils.Unknown) ? _element(base, index, state) : ex
    end
    static || throw(ArgumentError(lazy"the index of $ex must be an integer or a range to rewrite it to scalar Differentials"))
    # The components are counted from 1 whatever the axes that the index refers to.
    positions = map((i, axis) -> i isa Colon ? i : i .- (first(axis) - 1), index, SymbolicUtils.shape(base))
    return _symbolic(_components(_rewrite(base, state))[positions...], ex)
end

# `A[i...]`. `scalarize` indexes arrays from 1 and would read an array over other axes at the wrong position, so such an
# element is replaced by a symbol, a `gensym` that is no variable of the user's, until the rewrite is done.
function _element(array, i, state)
    read = array[i...]
    all(axis -> first(axis) == 1, SymbolicUtils.shape(array)) && return read
    return get!(state.terms, read) do
        stand_in = unwrap(Symbolics.variable(gensym(:read)))
        state.offset_reads[stand_in] = read
        stand_in
    end
end

# Whether `ex` reads an array other than through an index, which the analysis cannot.
_reads_array(ex) = SymbolicUtils.iscall(ex) &&
    any(_is_array_valued, SymbolicUtils.operation(ex) === getindex ? SymbolicUtils.arguments(ex)[2:end] : SymbolicUtils.arguments(ex))

# The scalar equations that `eq` stands for: itself, or one per component when its sides are vectors (a 3D curl
# equation, written with a lazy or an eager operator). The sides must have the same number of components.
function _scalar_equations(eq::Equation, state = VectorLowering())
    any(ex -> _has_vector_op(ex) || _is_array_valued(ex), (eq.lhs, eq.rhs)) || return [eq]
    sides = map(ex -> _rewrite(unwrap(ex), state), (eq.lhs, eq.rhs))
    lhs, rhs = map(ex -> _is_array_valued(ex) ? _components(ex) : fill(ex), sides)
    size(lhs) == size(rhs) ||
        throw(ArgumentError(lazy"equation $eq has sides with different shapes, so it cannot be split into scalar equations"))
    function scalar(ex)
        ex = unwrap(substitute(ex, state.offset_reads; filterer = Returns(true)))
        SymbolicUtils.query(_reads_array, ex) && throw(ArgumentError(lazy"cannot rewrite to scalar Differentials: an array term remains in $ex"))
        return Symbolics.wrap(ex)
    end
    return Equation[scalar(a) ~ scalar(b) for (a, b) in zip(vec(lhs), vec(rhs))]
end

_flat_equations(eq::Equation) = [eq]
_flat_equations(eq::Pair) = throw(ArgumentError(lazy"$eq is a `Pair`; write equations and conditions with `~`"))
# Appended in place: a `reduce(vcat, ...)` with an `init` copies the accumulated prefix at every equation.
_flat_equations(eqs) = mapfoldl(_flat_equations, append!, eqs; init = Equation[])

# For each flattened equation of `eqs`, the scalar equations it became.
_lowered_groups(eqs, state = VectorLowering()) = [_scalar_equations(eq, state) for eq in _flat_equations(eqs)]

# The equations of `eqs` with the lazy vector operators rewritten to `Differential`s, vector equations split into
# components. Anything else is returned as it is.
lower_vector_ops(eqs) = _joined(_lowered_groups(eqs))
_joined(groups) = reduce(append!, groups; init = Equation[])

lower_vector_ops(pdesys::ModelingToolkit.PDESystem) = first(_lowered_system(pdesys))

# The rewritten system, and for each flattened input equation the range of rewritten equations it became. The `pdesys`
# itself when no equation or condition uses a lazy operator, so a system in the `Differential` form reaches PDEBase
# untouched. A rewritten system leaves out `analytic` and `analytic_func`, which assembly does not read: PDEBase splits
# array unknowns but not their vector analytic equations, and then rejects the count.
function _lowered_system(pdesys)
    eqs, bcs = _flat_equations(pdesys.eqs), _flat_equations(pdesys.bcs)
    ops, seen = [], Base.IdSet{Any}()
    for eq in Iterators.flatten((eqs, bcs)), side in (eq.lhs, eq.rhs)
        _walk(ex -> _is_vector_op(ex) && push!(ops, SymbolicUtils.operation(ex)), side, seen)
    end
    flat = all(e -> e isa Equation, pdesys.eqs) && all(e -> e isa Equation, pdesys.bcs)
    isempty(ops) && flat && !any(e -> _is_array_valued(e.lhs) || _is_array_valued(e.rhs), Iterators.flatten((eqs, bcs))) &&
        return pdesys, [i:i for i in eachindex(eqs)]
    # Symbolics differentiates by any variable without complaint, which would leave a stray `Differential` for PDEBase.
    for op in ops, x in _op_vars(op)
        any(iv -> isequal(unwrap(iv), x), pdesys.ivs) ||
            throw(ArgumentError(lazy"the operator $op is taken in $(Num.(unique(_op_vars(op)))), but $(Num(x)) is not an independent variable of the PDESystem, whose are $(Num.(pdesys.ivs))"))
    end
    state = VectorLowering()
    groups = _lowered_groups(eqs, state)
    stops = cumsum(length.(groups))
    lowered = ModelingToolkit.PDESystem(
        _joined(groups), _joined(_lowered_groups(bcs, state)), pdesys.domain, pdesys.ivs, pdesys.dvs, pdesys.ps;
        pdesys.initial_conditions, pdesys.systems, pdesys.connector_type, pdesys.metadata, pdesys.gui_metadata,
        pdesys.description, name = nameof(pdesys)
    )
    return lowered, [(stop - length(group) + 1):stop for (stop, group) in zip(stops, groups)]
end

# An equation key of `ibp` or `pairing`, lowered like the equations it names; other keys are left as they are. An
# integer key of `ibp` indexes the flattened input equations, so it names every component of a vector equation:
# `spans[i]` is the range of lowered equations that input equation `i` became. `pairing` has no `spans`.
_lowered_keys(key::Equation, spans) = lower_vector_ops([key])
function _lowered_keys(key::Integer, spans::Vector)
    key in eachindex(spans) || throw(ArgumentError(lazy"the integer key $key is not the index of an equation of the system, which has $(length(spans))"))
    return spans[Int(key)]   # `true` is the key 1 of a `Dict`, but does not index
end
_lowered_keys(key, spans) = [key]

# The options of `ibp` or `pairing` with their keys lowered, as pairs: a lazy equation and its expansion lower to one
# key, and whoever matches the keys to equations reports two values for one equation, which a `Dict` would hide.
_lowered_options(options, spans = nothing) = [k => value for (key, value) in options for k in _lowered_keys(key, spans)]
