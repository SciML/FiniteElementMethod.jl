"""
    FEMOp(A::SparseMatrixCSC)

Opaque wrapper for an assembled operator, used as a non-tunable `System` parameter so that
ModelingToolkit neither flattens it into the tunable vector nor scans it element by element.
`A` keeps its floating-point element type; any other matrix is converted to
`SparseMatrixCSC{Float64, Int}`.
"""
struct FEMOp{T <: AbstractFloat}
    A::SparseMatrixCSC{T, Int}
end
FEMOp(A) = FEMOp{Float64}(A)
Base.show(io::IO, ::FEMOp) = print(io, "FEMOp")

"""
    FEMLoad

The right-hand side `F(t)` of `M du + K u = F` with the Dirichlet rows `F[d] = g_d(t)`.
`timedep` is `true` when the volume load or the Dirichlet data is a function. It holds no
buffers: [`load!`](@ref) writes into the caller's vector, so problems that share a `FEMLoad`
(remakes, ensembles) never share mutable state through it.
"""
struct FEMLoad
    load::Any
    prescribed::Vector{Int}
    values::Any
    timedep::Bool
    n::Int
end
Base.show(io::IO, ::FEMLoad) = print(io, "FEMLoad")

function FEMLoad(load, prescribed, values, n)
    load isa AbstractVector && length(load) != n &&
        throw(DimensionMismatch("the load vector has length $(length(load)), the operators have $n rows"))
    values isa AbstractVector && length(values) != length(prescribed) &&
        throw(DimensionMismatch("dirichlet_values has length $(length(values)) for $(length(prescribed)) prescribed dofs"))
    timedep = !(load isa AbstractVector) || !(values isa Union{Number, AbstractVector})
    return FEMLoad(load, prescribed, values, timedep, n)
end

"""
    load!(out, F::FEMLoad, t)

Write the load vector at `t` into `out`, with `g(t)` on the prescribed rows, and return `out`.
"""
function load!(out, F::FEMLoad, t)
    if F.load isa AbstractVector
        copyto!(out, F.load)
    else
        F.load(out, t)
    end
    dirichlet_values!(view(out, F.prescribed), F, t)
    return out
end

# ForwardDiff residuals, as from the default initializer's NewtonRaphson: the load does not depend on the state
# and is assembled in `Float64`.
load!(out::AbstractVector{<:ForwardDiff.Dual}, F::FEMLoad, t) = (out .= load!(zeros(length(out)), F, t))

function dirichlet_values!(out, F::FEMLoad, t)
    g = F.values
    if g isa Union{Number, AbstractVector}
        out .= g
    else
        g(out, t)
    end
    return out
end

"""
    dirichlet_rates(F::FEMLoad, t)

`g'(t)` on the prescribed dofs: zero for constant data, `ForwardDiff` through the callback otherwise.
Throws an `ArgumentError` when the callback does not accept `Dual` numbers.
"""
function dirichlet_rates(F::FEMLoad, t)
    F.values isa Union{Number, AbstractVector} && return zeros(length(F.prescribed))
    try
        return ForwardDiff.derivative(τ -> dirichlet_values!(zeros(typeof(τ), length(F.prescribed)), F, τ), float(t))
    catch err
        err isa MethodError || rethrow()
        throw(ArgumentError("the default du0 differentiates the Dirichlet data with ForwardDiff, which needs boundary data that accept `Dual` numbers (a `FEMSpace` boundary callback stores into Float64); pass `du0` explicitly"))
    end
end

fem_apply(op::FEMOp, rows::UnitRange{Int}, cols::UnitRange{Int}, x::AbstractVector) = view(op.A, rows, cols) * x
@register_array_symbolic fem_apply(op::FEMOp, rows::UnitRange{Int}, cols::UnitRange{Int}, x::AbstractVector) begin
    size = (length(rows),)
    eltype = promote_type(Float64, eltype(x))
    ndims = 1
end

fem_load(op::FEMLoad, rows::UnitRange{Int}, t) = load!(zeros(op.n), op, t)[rows]
@register_array_symbolic fem_load(op::FEMLoad, rows::UnitRange{Int}, t) begin
    size = (length(rows),)
    eltype = Float64
    ndims = 1
end

"""
    FEMNonlinear(op, p)

Opaque wrapper for the nonlinear part `N(u, t)` of `M du + K u + N(u, t) = F(t)`, used as a
non-tunable `System` parameter like [`FEMOp`](@ref): `op` is a [`NonlinearOperator`](@ref)
and `p` the parameter values its kernels are evaluated with. [`FEMOperators`](@ref) marks the
prescribed dofs, whose rows of `N` and of its Jacobian are then zero. `op` is untyped so that
the parameter has one concrete type; each call dispatches on it once. `op` itself is never
evaluated: each evaluation borrows a copy with its own buffers and values objects from a pool,
so problems sharing this wrapper (remakes, ensembles) can be solved concurrently.
After [`eliminate_dirichlet`](@ref) the wrapper evaluates `N` at the full state rebuilt from
the free dofs with `u_d = g_d`, and keeps its free rows and its `[free, free]` Jacobian block.

`N` is evaluated at `AbstractFloat` states, such as `Float64` or `Float32`, and at first-order
`ForwardDiff.Dual`s of those (as the default initializer passes), whose partials go through the
analytic tangent; the element buffers of `op` keep their own element type, `Float64` from
[`NonlinearOperator`](@ref). Any other state, such as nested `Dual`s, throws
`ArgumentError("the nonlinear operator evaluates AbstractFloat states and first-order
ForwardDiff Duals of them; got T")` with `T` the state's element type; its Jacobian is
evaluated at `AbstractFloat` states only and otherwise throws `ArgumentError("the nonlinear
operator's Jacobian evaluates AbstractFloat states; got T")`. `p` keeps a floating-point
element type and is converted to `Float64` otherwise.
"""
struct FEMNonlinear{T <: AbstractFloat}
    op::Any
    p::Vector{T}
    prescribed::BitVector
    pool::Vector{Any}
    lock::ReentrantLock
    elimination::Any   # `nothing`, or `(e::DirichletElimination, nzmap)` with `nzmap` the positions of `J_N[free, free]` in `J_N`
    ties::Any          # `nothing`, or `(summed, from, to)`: the summed `mirror => master` ties and the positions in `J_N` of the entries of mirror rows and of the entries of the master rows they are added to
end
function FEMNonlinear(op, p, prescribed = falses(0), ties = nothing)
    T = eltype(p) <: AbstractFloat ? eltype(p) : Float64
    return FEMNonlinear(op, collect(T, p), prescribed, Any[], ReentrantLock(), nothing, ties)
end
Base.show(io::IO, ::FEMNonlinear) = print(io, "FEMNonlinear")

# `f(op)` with an operator no other running call holds; the pool grows to the number of concurrent calls.
function with_operator(f, N::FEMNonlinear)
    op = @lock N.lock isempty(N.pool) ? nothing : pop!(N.pool)
    op === nothing && (op = independent_copy(N.op))
    try
        return f(op)
    finally
        @lock N.lock push!(N.pool, op)
    end
end

check_state(::AbstractVector{<:AbstractFloat}) = nothing
check_state(::AbstractVector{<:ForwardDiff.Dual{<:Any, <:AbstractFloat}}) = nothing
check_state(u) = throw(ArgumentError("the nonlinear operator evaluates AbstractFloat states and first-order ForwardDiff Duals of them; got $(eltype(u))"))

# `r .+= N(u, t)` outside the prescribed rows. After elimination `u` and `r` hold the free dofs only.
function add_nonlinear!(r, N::FEMNonlinear, u, t)
    check_state(u)
    N.elimination === nothing && return add_full_nonlinear!(r, N, u, t)
    e = first(N.elimination)
    r .+= view(add_full_nonlinear!(zeros(eltype(r), e.n), N, full_state(e, u), t), e.free)
    return r
end

function add_full_nonlinear!(r, N::FEMNonlinear, u, t)
    return with_operator(N) do op
        residual!(op.r, op, u, N.p, t)
        for i in eachindex(r)
            N.prescribed[i] || (r[i] += op.r[i])
        end
        N.ties === nothing || foreach(((m, s),) -> r[s] += op.r[m], first(N.ties))
        r
    end
end

# ForwardDiff states, as from the default initializer's NewtonRaphson: the partials are pushed through the
# analytic tangent, `∂N(u) = J_N(value(u)) ∂u`, since the element buffers hold plain floats.
function add_full_nonlinear!(r, N::FEMNonlinear, u::AbstractVector{ForwardDiff.Dual{T, V, P}}, t) where {T, V <: AbstractFloat, P}
    du = [ForwardDiff.partials(x, k) for x in u, k in 1:P]
    return with_operator(N) do op
        J = jacobian!(op.J, op, ForwardDiff.value.(u), N.p, t)
        dr = J * du
        for i in eachindex(r)
            N.prescribed[i] || (r[i] += ForwardDiff.Dual{T}(op.r[i], ForwardDiff.Partials(ntuple(k -> dr[i, k], Val(P)))))
        end
        N.ties === nothing || foreach(((m, s),) -> r[s] += ForwardDiff.Dual{T}(op.r[m], ForwardDiff.Partials(ntuple(k -> dr[m, k], Val(P)))), first(N.ties))
        r
    end
end

nonlinear_residual!(r, N::FEMNonlinear, u, t) = add_nonlinear!(fill!(r, 0), N, u, t)

# `nonzeros(J) .+= nonzeros(∂N/∂u)` outside the prescribed rows; `J` must have the pattern of `N`'s Jacobian.
function add_nonlinear_jacobian!(J, N::FEMNonlinear, u, t)
    u isa AbstractVector{<:AbstractFloat} ||
        throw(ArgumentError("the nonlinear operator's Jacobian evaluates AbstractFloat states; got $(eltype(u))"))
    elimination = N.elimination
    return with_operator(N) do op
        if elimination === nothing
            JN = jacobian!(op.J, op, u, N.p, t)
            check_pattern(J, JN, "Nop")
            rows, vals, out = rowvals(JN), nonzeros(JN), nonzeros(J)
            for k in eachindex(rows)
                N.prescribed[rows[k]] || (out[k] += vals[k])
            end
            if N.ties !== nothing
                _, from, to = N.ties
                for (a, b) in zip(from, to)
                    out[b] += vals[a]
                end
            end
        else
            e, nzmap = elimination
            vals, out = nonzeros(jacobian!(op.J, op, full_state(e, u), N.p, t)), nonzeros(J)
            for k in eachindex(nzmap)
                out[k] += vals[nzmap[k]]
            end
        end
        J
    end
end

# `fem_nonlinear(op, rows, t, x)` is rows `rows` of `N(x, t)`, with `x` the whole state built from the
# field arrays by `fem_cat`. A registered function gets a method for every symbolic/numeric combination
# of its arguments, so it takes the state as one array rather than one argument per field (which made
# about 150·5ⁿ⁻¹ methods for n fields); `fem_cat` keeps the fields whole arrays instead of the scalars
# that `vcat` of symbolic arrays gives.
fem_cat(a::AbstractVector, b::AbstractVector) = vcat(a, b)
@register_array_symbolic fem_cat(a::AbstractVector, b::AbstractVector) begin
    size = (length(a) + length(b),)
    eltype = promote_type(eltype(a), eltype(b))
    ndims = 1
end

fem_nonlinear(op::FEMNonlinear, rows::UnitRange{Int}, t, x::AbstractVector) =
    nonlinear_residual!(zeros(promote_type(Float64, eltype(x)), length(x)), op, x, t)[rows]
@register_array_symbolic fem_nonlinear(op::FEMNonlinear, rows::UnitRange{Int}, t, x::AbstractVector) begin
    size = (length(rows),)
    eltype = Float64
    ndims = 1
end

"""
    FEMDynamicLinear(op, p, prescribed = falses(0), ties = nothing; differential_rows = falses(0))

Opaque wrapper for the time-dependent linear part `M_dyn(t) du + K_dyn(t) u` of
`M(t) du + K(t) u + N(u, t) = F(t)`, used as a non-tunable `System` parameter like [`FEMOp`](@ref)
and [`FEMNonlinear`](@ref). Each evaluation borrows an independent copy of `op` from a pool so
concurrent solves share no mutable state.
"""
struct FEMDynamicLinear{T <: AbstractFloat}
    op::Any
    p::Vector{T}
    prescribed::BitVector
    pool::Vector{Any}
    lock::ReentrantLock
    elimination::Any   # `nothing`, or `(e::DirichletElimination, nzmap)`
    ties::Any          # `nothing`, or `(summed, from, to)`
    differential_rows::BitVector
end
function FEMDynamicLinear(op, p, prescribed = falses(0), ties = nothing; differential_rows = falses(0))
    T = eltype(p) <: AbstractFloat ? eltype(p) : Float64
    return FEMDynamicLinear(op, collect(T, p), prescribed, Any[], ReentrantLock(), nothing, ties, BitVector(differential_rows))
end
Base.show(io::IO, ::FEMDynamicLinear) = print(io, "FEMDynamicLinear")

function with_dynamic_operator(f, DL::FEMDynamicLinear, t)
    op = @lock DL.lock isempty(DL.pool) ? nothing : pop!(DL.pool)
    op === nothing && (op = independent_copy(DL.op))
    try
        update_dynamic!(op, DL.p, t, DL.prescribed, DL.ties)
        return f(op)
    finally
        @lock DL.lock push!(DL.pool, op)
    end
end

function add_dynamic_linear!(res, DL::FEMDynamicLinear, du, u, t)
    elimination = DL.elimination
    return with_dynamic_operator(DL, t) do op
        if elimination === nothing
            op.has_mass && mul!(res, op.M, du, true, true)
            op.has_bilinear && mul!(res, op.K, u, true, true)
        else
            e, _ = elimination
            T = eltype(res)
            if T === Float64
                u_full, r_full = op.u_full, op.r
            else
                u_full, r_full = zeros(T, e.n), zeros(T, e.n)
            end
            if op.has_mass
                fill!(u_full, 0)
                for (i, d) in enumerate(e.free)
                    u_full[d] = du[i]
                end
                mul!(r_full, op.M, u_full)
                for (i, d) in enumerate(e.free)
                    res[i] += r_full[d]
                end
            end
            if op.has_bilinear
                for (i, d) in enumerate(e.free)
                    u_full[d] = u[i]
                end
                for (i, d) in enumerate(e.prescribed)
                    u_full[d] = e.values[i]
                end
                mul!(r_full, op.K, u_full)
                for (i, d) in enumerate(e.free)
                    res[i] += r_full[d]
                end
            end
        end
        res
    end
end

function add_dynamic_linear_jacobian!(J, DL::FEMDynamicLinear, γ, t)
    elimination = DL.elimination
    return with_dynamic_operator(DL, t) do op
        out = nonzeros(J)
        if elimination === nothing
            if op.has_mass
                check_pattern(J, op.M, "DLop.M")
                out .+= γ .* nonzeros(op.M)
            end
            if op.has_bilinear
                check_pattern(J, op.K, "DLop.K")
                out .+= nonzeros(op.K)
            end
        else
            _, nzmap = elimination
            if op.has_mass
                vals = nonzeros(op.M)
                for k in eachindex(nzmap)
                    out[k] += γ * vals[nzmap[k]]
                end
            end
            if op.has_bilinear
                vals = nonzeros(op.K)
                for k in eachindex(nzmap)
                    out[k] += vals[nzmap[k]]
                end
            end
        end
        J
    end
end

fem_dynamic_linear(op::FEMDynamicLinear, rows::UnitRange{Int}, t, x::AbstractVector, dx::AbstractVector) =
    add_dynamic_linear!(zeros(promote_type(Float64, eltype(x), eltype(dx)), length(x)), op, dx, x, t)[rows]
@register_array_symbolic fem_dynamic_linear(op::FEMDynamicLinear, rows::UnitRange{Int}, t, x::AbstractVector, dx::AbstractVector) begin
    size = (length(rows),)
    eltype = Float64
    ndims = 1
end

"""
    FEMOperators(M, K, load, fields; prescribed = Int[], dirichlet_values = 0.0, nonlinear = nothing, dynamic_linear = nothing)

Assembled operators of the semi-discrete system `M du + K u + N(u, t) = F(p, t)`, with Dirichlet
conditions applied by algebraic row replacement: for each prescribed dof `d`, row `d` of `M`
is zeroed, row `d` of `K` becomes `e_d` and `F[d] = g_d(t)`. `M` and `K` are copied, not
mutated, and must share one sparsity pattern (for example from `Ferrite.allocate_matrix(dh, ch)`)
that contains the diagonal entry of every prescribed dof.

  - `load`: a vector, or a function `(out, t) -> out` writing the full load vector. Loads do
    not see the parameters; parameter-dependent operators are reassembled instead (spec §8.3).
  - `fields`: `name => range` pairs in state order; the ranges must tile `1:size(M, 1)`.
  - `dirichlet_values`: a number, a vector over `prescribed`, or `(out, t) -> out`.
  - `nonlinear`: `nothing`, or a [`FEMNonlinear`](@ref) whose Jacobian has the sparsity
    pattern of `M` and `K`. Its rows at prescribed dofs are dropped, so the Dirichlet rows
    stay `u_d = g_d(t)`.

The fields `M`, `K`, `load`, `fields`, `prescribed`, `differential_vars` and `jac_prototype`
are read by [`numeric_dae_problem`](@ref). `differential_vars` is `false` on prescribed dofs
and on every row where `M` is zero, which covers algebraic equations such as `0 ~ Dxx(v) + f`.
"""
struct FEMOperators
    M::SparseMatrixCSC{Float64, Int}
    K::SparseMatrixCSC{Float64, Int}
    load::FEMLoad
    fields::Vector{Pair{Symbol, UnitRange{Int}}}
    prescribed::Vector{Int}
    differential_vars::BitVector
    jac_prototype::SparseMatrixCSC{Float64, Int}
    nonlinear::Union{Nothing, FEMNonlinear}
    ties::Vector{Pair{Int, Int}}
    dynamic_linear::Union{Nothing, FEMDynamicLinear}
end
FEMOperators(M, K, load, fields, prescribed, differential_vars, jac_prototype, nonlinear) =
    FEMOperators(M, K, load, fields, prescribed, differential_vars, jac_prototype, nonlinear, Pair{Int, Int}[], nothing)
FEMOperators(M, K, load, fields, prescribed, differential_vars, jac_prototype, nonlinear, ties) =
    FEMOperators(M, K, load, fields, prescribed, differential_vars, jac_prototype, nonlinear, ties, nothing)

function FEMOperators(
        M::SparseMatrixCSC, K::SparseMatrixCSC, load, fields;
        prescribed = Int[], dirichlet_values = 0.0, nonlinear = nothing, ties = Pair{Int, Int}[], dynamic_linear = nothing
    )
    n = size(K, 1)
    size(M) == size(K) == (n, n) || throw(DimensionMismatch("M and K must be square of the same size; got $(size(M)) and $(size(K))"))
    M.colptr == K.colptr && M.rowval == K.rowval ||
        throw(ArgumentError("M and K must share one sparsity pattern, e.g. both from Ferrite.allocate_matrix(dh, ch)"))
    fields = Pair{Symbol, UnitRange{Int}}[Symbol(name) => r for (name, r) in fields]
    stop = 0
    for (name, r) in fields
        first(r) == stop + 1 || throw(ArgumentError("field ranges must tile 1:$n in state order; field $name starts at $(first(r)), expected $(stop + 1)"))
        stop = last(r)
    end
    stop == n || throw(ArgumentError("field ranges cover 1:$stop but the operators have $n rows"))
    prescribed = collect(Int, prescribed)
    M, K = copy(SparseMatrixCSC{Float64, Int}(M)), copy(SparseMatrixCSC{Float64, Int}(K))
    ties = collect(Pair{Int, Int}, ties)
    apply_ties!(M, K, ties, prescribed)
    replace_dirichlet_rows!(M, K, prescribed)
    differential_vars = falses(n)
    for (k, i) in enumerate(rowvals(M))
        iszero(nonzeros(M)[k]) || (differential_vars[i] = true)
    end
    if dynamic_linear !== nothing
        DL_M, DL_K = dynamic_linear.op.M, dynamic_linear.op.K
        DL_M.colptr == K.colptr && DL_M.rowval == K.rowval && DL_K.colptr == K.colptr && DL_K.rowval == K.rowval ||
            throw(ArgumentError("the dynamic linear operator must have the sparsity pattern of M and K"))
        drows = dynamic_linear.differential_rows
        for i in eachindex(drows)
            drows[i] && (differential_vars[i] = true)
        end
        differential_vars[prescribed] .= false
        isempty(ties) || (differential_vars[first.(ties)] .= false)
        dynamic_linear = FEMDynamicLinear(
            dynamic_linear.op, dynamic_linear.p,
            isprescribed_mask(n, [prescribed; first.(ties)]),
            _tie_positions(K, ties, prescribed);
            differential_rows = copy(drows),
        )
    end
    tied_load = if isempty(ties)
        load
    elseif load isa AbstractVector
        apply_ties!(copy(load), ties, prescribed)
    else
        isprescribed = isprescribed_mask(n, prescribed)
        function (out, t)
            load(out, t)
            return apply_ties!(out, ties, isprescribed)
        end
    end
    F = FEMLoad(tied_load, prescribed, dirichlet_values, n)
    if nonlinear !== nothing
        J = nonlinear.op.J
        J.colptr == K.colptr && J.rowval == K.rowval ||
            throw(ArgumentError("the nonlinear operator's Jacobian must have the sparsity pattern of M and K, e.g. NonlinearOperator(ctx, kernels; ch) with the ConstraintHandler of allocate_matrix(dh, ch)"))
        nonlinear = FEMNonlinear(nonlinear.op, nonlinear.p, isprescribed_mask(n, [prescribed; first.(ties)]), _tie_positions(J, ties, prescribed))
    end
    return FEMOperators(M, K, F, fields, prescribed, differential_vars, copy(K), nonlinear, ties, dynamic_linear)
end

function isprescribed_mask(n, prescribed)
    mask = falses(n)
    mask[prescribed] .= true
    return mask
end

# One pass over the stored entries; the Jacobian then needs no row zeroing.
function replace_dirichlet_rows!(M, K, prescribed)
    isprescribed = isprescribed_mask(size(K, 1), prescribed)
    rows = rowvals(K)
    for j in axes(K, 2), k in nzrange(K, j)
        i = rows[k]
        isprescribed[i] || continue
        nonzeros(M)[k] = 0
        nonzeros(K)[k] = i == j
    end
    for d in prescribed
        isone(K[d, d]) || throw(ArgumentError("the sparsity pattern has no diagonal entry for prescribed dof $d"))
    end
    return M, K
end

# What the post-step needs to rebuild the full dof vector from the free dofs.
struct DirichletElimination
    n::Int
    free::Vector{Int}
    prescribed::Vector{Int}
    values::Vector{Float64}
end

function full_state(e::DirichletElimination, u_free)
    u = zeros(eltype(u_free), e.n)
    u[e.free] = u_free
    u[e.prescribed] = e.values
    return u
end

"""
    eliminate_dirichlet(ops::FEMOperators) -> (reduced::FEMOperators, elimination)

Restrict `ops` to its free dofs `fr` (spec §7.3): `M[fr, fr]`, `K[fr, fr]` and the load
`F[fr] - K[fr, cd] g` for the prescribed dofs `cd`. The Dirichlet data `g` must be constant in
time, so `g' = 0` and the term `M[fr, cd] g'` vanishes; time-dependent data, and operators
with every dof prescribed, throw an `ArgumentError`.
The field ranges of `reduced` count free dofs only, and a field whose dofs are all prescribed
is left out of them; `full_state(elimination, u_free)` rebuilds
the full dof vector with `u[cd] = g`. A nonlinear part `N` is kept: it is evaluated at that
full vector, with its rows `fr` and its Jacobian block `[fr, fr]`.
"""
function eliminate_dirichlet(ops::FEMOperators)
    F = ops.load
    F.values isa Union{Number, AbstractVector} ||
        throw(ArgumentError("eliminate_dirichlet needs Dirichlet data that are constant in time"))
    n = size(ops.K, 1)
    isfree = trues(n)
    isfree[ops.prescribed] .= false
    free = findall(isfree)
    isempty(free) && throw(
        ArgumentError("dirichlet = :eliminate leaves no unknowns because every dof is prescribed; use the default dirichlet = :algebraic")
    )
    g = dirichlet_values!(zeros(length(ops.prescribed)), F, 0.0)
    Kg = ops.K[free, ops.prescribed] * g
    load = F.load isa AbstractVector ? F.load[free] - Kg :
        (out, t) -> (out .= view(F.load(zeros(n), t), free) .- Kg; out)
    stop = 0
    fields = Pair{Symbol, UnitRange{Int}}[]
    for (name, r) in ops.fields
        nfree = count(view(isfree, r))
        # A field with every dof prescribed has no unknowns; MTK rejects an empty array unknown.
        nfree == 0 || push!(fields, name => (stop + 1):(stop + nfree))
        stop += nfree
    end
    reduced = FEMOperators(ops.M[free, free], ops.K[free, free], load, fields)
    elimination = DirichletElimination(n, free, ops.prescribed, g)
    N = ops.nonlinear
    DL = ops.dynamic_linear
    (N === nothing && DL === nothing) && return reduced, elimination
    # The positions of the stored entries of K[free, free], which has the pattern of N's and DL's Jacobian block.
    positions = SparseMatrixCSC(n, n, ops.K.colptr, ops.K.rowval, collect(eachindex(nonzeros(ops.K))))
    nzmap = nonzeros(positions[free, free])
    Nfree = N === nothing ? nothing :
        FEMNonlinear(N.op, N.p, N.prescribed, Any[], ReentrantLock(), (elimination, nzmap), nothing)
    DLfree = DL === nothing ? nothing :
        FEMDynamicLinear(DL.op, DL.p, DL.prescribed, Any[], ReentrantLock(), (elimination, nzmap), nothing, DL.differential_rows[free])
    (; M, K, load, fields, prescribed, differential_vars, jac_prototype) = reduced
    if DLfree !== nothing
        differential_vars = copy(differential_vars)
        differential_vars .|= DLfree.differential_rows
    end
    return FEMOperators(M, K, load, fields, prescribed, differential_vars, jac_prototype, Nfree, Pair{Int, Int}[], DLfree), elimination
end

"""
    check_finite_initial_condition(u0, fields; coordinate = nothing)

Throw an `ArgumentError` naming the first dof of `u0` that is not finite, its field and,
if `coordinate(dof)` is given, its node coordinate. A non-finite initial value (for example
`sin(r)/r` at `r = 0`) would otherwise give a `NaN` `du0` and an `Unstable` return at step 1.
"""
function check_finite_initial_condition(u0, fields; coordinate = nothing)
    for (d, val) in pairs(u0)
        isfinite(val) && continue
        name = first(fields[findfirst(f -> d in last(f), fields)])
        at = coordinate === nothing ? "" : " at coordinate $(coordinate(d))"
        throw(ArgumentError("the initial condition is not finite for dof $d of field $name$at: u0[$d] = $val"))
    end
    return nothing
end

"""
    fem_system(ops::FEMOperators, iv; unknowns = nothing, metadata = nothing, name = :fem)

The completed array-residual `System`: one array unknown per field, the operators as opaque
non-tunable parameters `Mop`, `Kop`, `Fop` (and `Nop` for `ops.nonlinear`), and one block
equation per field, `F_i(p, t) ~ Σ_j M_ij D(u_j) + K_ij u_j (+ N_i(u, t))`. `parameters` are `symbol => value` pairs
added as parameters with those values, which the operators were assembled with. `unknowns` defaults to `name(iv)[1:n]` per field.
Returns `(sys, unknowns, parameter_map)`.
"""
function fem_system(ops::FEMOperators, iv; unknowns = nothing, metadata = nothing, name = :fem, parameters = ())
    D = Differential(iv)
    us = unknowns === nothing ?
        [only(@variables $field(iv)[1:length(r)]) for (field, r) in ops.fields] : collect(unknowns)
    # MTKParameters needs a concrete (DataType) symtype for a non-numeric parameter, not the UnionAll `FEMOp`.
    OpT = FEMOp{eltype(ops.K)}
    @parameters Mop::OpT [tunable = false] Kop::OpT [tunable = false] Fop::FEMLoad [tunable = false]
    ranges = last.(ops.fields)
    linear(ri) = sum(fem_apply(Mop, ri, rj, D(uj)) + fem_apply(Kop, ri, rj, uj) for (rj, uj) in zip(ranges, us))
    ps = Any[Mop, Kop, Fop]
    append!(ps, first.(parameters))
    if ops.nonlinear === nothing && ops.dynamic_linear === nothing
        eqs = [fem_load(Fop, ri, iv) ~ linear(ri) for ri in ranges]
    else
        state = foldl(fem_cat, us)
        rhs = Any[linear(ri) for ri in ranges]
        if ops.dynamic_linear !== nothing
            DLT = typeof(ops.dynamic_linear)
            @parameters DLop::DLT [tunable = false]
            push!(ps, DLop)
            dstate = foldl(fem_cat, D.(us))
            for (k, ri) in enumerate(ranges)
                rhs[k] = rhs[k] + fem_dynamic_linear(DLop, ri, iv, state, dstate)
            end
        end
        if ops.nonlinear !== nothing
            NonlinearT = typeof(ops.nonlinear)
            @parameters Nop::NonlinearT [tunable = false]
            push!(ps, Nop)
            for (k, ri) in enumerate(ranges)
                rhs[k] = rhs[k] + fem_nonlinear(Nop, ri, iv, state)
            end
        end
        eqs = [fem_load(Fop, ri, iv) ~ r for (ri, r) in zip(ranges, rhs)]
    end
    md = metadata === nothing ? [] : [ProblemTypeCtx => metadata]
    sys = complete(System(eqs, iv, us, ps; name, metadata = md))
    for (u, r) in zip(us, ranges)
        variable_index(sys, u) == r || error("System reordered the unknowns: $u is at $(variable_index(sys, u)), expected $r")
    end
    pmap = Dict{Any, Any}(Mop => FEMOp(ops.M), Kop => FEMOp(ops.K), Fop => ops.load)
    ops.dynamic_linear === nothing || (pmap[sys.DLop] = ops.dynamic_linear)
    ops.nonlinear === nothing || (pmap[sys.Nop] = ops.nonlinear)
    foreach(((q, v),) -> pmap[q] = v, parameters)
    return sys, us, pmap
end

"""
    consistent_du0(ops::FEMOperators, u0, t0)

`du0` with `du_d = g'(t0)` on prescribed dofs, zero on the other algebraic rows, and
`M_ff du_f = (F(t0) - K u0 - N(u0, t0) - M_fd g'(t0))_f` on the differential rows. Throws an
`ArgumentError` when a non-prescribed algebraic variable has a nonzero column in `M`: its
`du` is then not zero, cannot be found without index reduction, and must be passed as `du0`.
The zero on a non-prescribed algebraic row is by contract: the residual does not define the derivative of an
algebraic variable, and the solution and its dense output do not depend on it.
"""
function consistent_du0(ops::FEMOperators, u0, t0)
    dd = ops.differential_vars
    n = length(u0)
    # `du` of a tied dof is its master's, so the columns of tied dofs fold into their masters'.
    mirrors, masters = first.(ops.ties), last.(ops.ties)
    kept = setdiff(1:n, mirrors)
    fold = isempty(ops.ties) ? I : sparse([kept; mirrors], [kept; masters], 1.0, n, n)
    M_eff = if ops.dynamic_linear === nothing || !ops.dynamic_linear.op.has_mass
        ops.M
    else
        DL = ops.dynamic_linear
        with_dynamic_operator(DL, t0) do op
            if DL.elimination === nothing
                ops.M + op.M
            else
                e, _ = DL.elimination
                ops.M + op.M[e.free, e.free]
            end
        end
    end
    M = M_eff * fold
    isprescribed = falses(n)
    isprescribed[ops.prescribed] .= true
    for j in axes(M, 2)
        dd[j] || isprescribed[j] || all(iszero, view(nonzeros(M), nzrange(M, j))) ||
            throw(ArgumentError("variable $j is algebraic (its row of M is zero) but its column of M is not, so a consistent du0 cannot be computed; pass du0 explicitly"))
    end
    du0 = zeros(promote_type(eltype(u0), eltype(ops.M)), n)
    du0[ops.prescribed] = dirichlet_rates(ops.load, t0)
    any(dd) || return fold * du0
    rhs = load!(zeros(n), ops.load, t0) - ops.K * u0 - M * du0
    ops.dynamic_linear === nothing || (rhs .-= add_dynamic_linear!(zeros(n), ops.dynamic_linear, zeros(n), u0, t0))
    ops.nonlinear === nothing || (rhs .-= nonlinear_residual!(zeros(n), ops.nonlinear, u0, t0))
    du0[dd] = M[dd, dd] \ rhs[dd]
    return fold * du0
end

function check_pattern(J, A, name)
    (A.colptr === J.colptr && A.rowval === J.rowval) || (A.colptr == J.colptr && A.rowval == J.rowval) ||
        throw(ArgumentError("$name no longer has the sparsity pattern of the Jacobian prototype; an operator with a new pattern (a remeshed problem) needs a new problem from numeric_dae_problem, not remake"))
    return nothing
end

# The operators hold the parameter values they were assembled with; a `remake` with other values would
# otherwise be solved silently with the old ones.
function assembled_parameter_check(sys, parameters)
    isempty(parameters) && return Returns(nothing)
    syms = [q for (q, _) in parameters]
    assembled = [v for (_, v) in parameters]
    get = getp(sys, syms)
    return function (p)
        current = get(p)
        check_assembled_values(syms, assembled, current)
        return nothing
    end
end

function check_assembled_values(syms, assembled, current)
    for (q, a, c) in zip(syms, assembled, current)
        isequal(a, c) || throw(
            ArgumentError(
                "parameter $q was $a when the operators were assembled but is $c in this problem; operators are not reassembled for new parameter values, so build a new problem with discretize(pdesys, disc)"
            )
        )
    end
    return nothing
end

default_initializealg() = BrownFullBasicInit(nlsolve = NewtonRaphson(autodiff = AutoForwardDiff()))

"""
    numeric_dae_problem(ops::FEMOperators, u0, tspan, metadata = nothing;
        iv = ModelingToolkit.t_nounits, unknowns = nothing, du0 = nothing,
        initializealg = BrownFullBasicInit(nlsolve = NewtonRaphson(autodiff = AutoForwardDiff())),
        coordinate = nothing, name = :fem, kwargs...)

Build the `DAEProblem` for `M du + K u + N(u, t) - F(p, t) = 0` with a numeric residual, an
analytic sparse Jacobian `K + γ M + ∂N/∂u` and the completed `System` of [`fem_system`](@ref) attached for
symbolic indexing. No initialization problem is built and nothing calls `mtkcompile`.

`parameters` (`symbol => value` pairs) become parameters of the `System` at the values the
operators were assembled with; the residual and Jacobian throw an `ArgumentError` naming the
parameter if a `remake` has changed one. `metadata` becomes the problem's `problem_type`; a `SciMLBase.AbstractDiscretizationMetadata`
first gets the `System` through `PDEBase.add_metadata!`. `du0` defaults to the consistent one of
[`consistent_du0`](@ref). `coordinate(dof)` is used in the error for a non-finite `u0`.
Remaining keywords are passed to `DAEProblem`.
"""
function numeric_dae_problem(
        ops::FEMOperators, u0, tspan, metadata = nothing;
        iv = ModelingToolkit.t_nounits, unknowns = nothing, du0 = nothing,
        initializealg = default_initializealg(), coordinate = nothing, name = :fem, parameters = (), kwargs...
    )
    length(u0) == size(ops.K, 1) || throw(DimensionMismatch("u0 has length $(length(u0)), the operators have $(size(ops.K, 1)) rows"))
    check_finite_initial_condition(u0, ops.fields; coordinate)
    sys, _, pmap = fem_system(ops, iv; unknowns, metadata, name, parameters)
    p = MTKParameters(sys, pmap)
    check_assembled = assembled_parameter_check(sys, parameters)
    getM, getK, getF = getp(sys, sys.Mop), getp(sys, sys.Kop), getp(sys, sys.Fop)
    getDL = ops.dynamic_linear === nothing ? Returns(nothing) : getp(sys, sys.DLop)
    getN = ops.nonlinear === nothing ? Returns(nothing) : getp(sys, sys.Nop)
    function residual!(res, du, u, p, t)
        check_assembled(p)
        ops.nonlinear === nothing || check_state(u)
        load!(res, getF(p), t)
        res .= .-res
        mul!(res, getM(p).A, du, true, true)
        mul!(res, getK(p).A, u, true, true)
        DL = getDL(p)
        DL === nothing || add_dynamic_linear!(res, DL, du, u, t)
        N = getN(p)
        N === nothing || add_nonlinear!(res, N, u, t)
        return nothing
    end
    # The Dirichlet rows of K + γM are already e_d and N's Jacobian skips them, so the
    # stored values are added as they are.
    function jac!(J, du, u, p, γ, t)
        check_assembled(p)
        Kp, Mp = getK(p).A, getM(p).A
        check_pattern(J, Kp, "Kop")
        check_pattern(J, Mp, "Mop")
        nonzeros(J) .= nonzeros(Kp) .+ γ .* nonzeros(Mp)
        DL = getDL(p)
        DL === nothing || add_dynamic_linear_jacobian!(J, DL, γ, t)
        N = getN(p)
        N === nothing || add_nonlinear_jacobian!(J, N, u, t)
        return nothing
    end
    u0 = collect(u0)
    du0 = du0 === nothing ? consistent_du0(ops, u0, first(tspan)) : collect(du0)
    f = DAEFunction{true}(residual!; jac = jac!, jac_prototype = ops.jac_prototype, sys)
    md = getmetadata(sys, ProblemTypeCtx, nothing)
    md isa SciMLBase.AbstractDiscretizationMetadata && PDEBase.add_metadata!(md, sys)
    differential_vars = copy(ops.differential_vars)
    return md === nothing ?
        DAEProblem(f, du0, u0, tspan, p; differential_vars, initializealg, kwargs...) :
        DAEProblem(f, du0, u0, tspan, p, md; differential_vars, initializealg, kwargs...)
end
