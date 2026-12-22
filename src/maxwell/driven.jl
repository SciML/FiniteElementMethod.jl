# Driven single-frequency solve of a MaxwellModel and evaluation of its solution.

# The current density as a function of (x, cell): `J(x)` for a function, for a dictionary the sum of the constants
# of the named cell sets that hold the cell (zero in no set).
_current_density(J, grid) = (x, cell) -> J(x)
function _current_density(J::AbstractDict, grid)
    per_cell = fill(zero(Ferrite.Vec{3, ComplexF64}), Ferrite.getncells(grid))
    for (name, value) in J
        _check_cellset(grid, String(name))
        Jset = Ferrite.Vec{3, ComplexF64}(Tuple(value))
        for cell in Ferrite.getcellset(grid, String(name))
            per_cell[cell] += Jset
        end
    end
    return (x, cell) -> per_cell[cell]
end

"""
    maxwell_rhs(model::MaxwellModel, ω, J)

The load vector `b = -iωμ0 L² ∫ J ⋅ Nᵢ` of [`MaxwellModel`](@ref) for the current density `J` in A/m², without
the PEC constraints. `J` is either a function of the mesh coordinate `x::Vec{3}` returning a 3-vector, or a
dictionary from cell set names to constant 3-vectors (zero outside the named sets); currents of overlapping sets
superpose on their common cells. `J` may itself assemble on `model`: each call has its own `CellValues`.
"""
function maxwell_rhs(model::MaxwellModel, ω::Number, J)
    ω = _frequency(ω)
    current = _current_density(J, model.grid)
    cv = _values_copy(model.cellvalues)
    n = Ferrite.getnbasefunctions(cv)
    b = zeros(ComplexF64, Ferrite.ndofs(model.dh))
    be = zeros(ComplexF64, n)
    scale = -im * ω * model.mu0 * model.length_scale^2
    for cc in Ferrite.CellIterator(model.dh)
        Ferrite.reinit!(cv, cc)
        fill!(be, 0)
        x = Ferrite.getcoordinates(cc)
        for q in 1:Ferrite.getnquadpoints(cv)
            Jq = Ferrite.Vec{3, ComplexF64}(Tuple(current(Ferrite.spatial_coordinate(cv, q, x), Ferrite.cellid(cc))))
            dΩ = Ferrite.getdetJdV(cv, q)
            for i in 1:n
                be[i] += scale * dot(Ferrite.shape_value(cv, q, i), Jq) * dΩ
            end
        end
        Ferrite.assemble!(b, Ferrite.celldofs(cc), be)
    end
    return b
end

# Eliminate the homogeneous PEC constraints from `A` and the load `b` (empty to leave the load to the caller). Ferrite's
# diagonal for the constrained dofs is the mean absolute diagonal of `A`, which is zero when every diagonal entry is.
function _apply_pec!(A, b, model)
    Ferrite.apply!(A, b, model.ch, true)
    for d in model.ch.prescribed_dofs
        iszero(A[d, d]) && (A[d, d] = 1)
    end
    return A
end

"""
    driven_problem(model::MaxwellModel, ω, J)

The SciMLBase `LinearProblem` `A(ω) u = b` of [`MaxwellModel`](@ref) at angular frequency `ω` (rad/s) with
current density `J` (as for [`FiniteElementMethod.maxwell_rhs`](@ref)) and the PEC constraints applied by
Ferrite's `apply!`: the constrained rows and columns are zeroed with a nonzero diagonal (Ferrite's mean
absolute diagonal, or one where that is zero). PEC elimination
preserves symmetry when the input operator is symmetric. Its solution `u` are the edge dofs of `E`; wrap them with
`MaxwellSolution(model, ω, u)` to evaluate the field.

A model with wave ports has one more unknown per port after the edge dofs, a multiple of the port's TE10 amplitude, which
applies the port as a matched termination without storing its dense coupling of the port face. `MaxwellSolution` drops it.
"""
function driven_problem(model::MaxwellModel, ω::Real, J)
    ω = _frequency(ω)
    A = _combine_terms!(_cell_matrix(model), model, ω)
    b = maxwell_rhs(model, ω, J)
    _apply_pec!(A, b, model)
    return SciMLBase.LinearProblem(_bordered(A, model, ω), _bordered_load(b, model))
end

"""
    driven_problem(model::MaxwellModel, ω; load)

The `LinearProblem` `A(ω) u = load` as for `driven_problem(model, ω, J)`, with the load vector given
directly instead of from a current density: `load` is indexed by the dofs of `model.dh`, holds
`∫ f ⋅ Nᵢ` for a source `f` of the equation divided through as in [`MaxwellModel`](@ref), and is
copied before the PEC constraints are applied.
"""
function driven_problem(model::MaxwellModel, ω::Real; load::AbstractVector{<:Number})
    length(load) == Ferrite.ndofs(model.dh) ||
        throw(ArgumentError("load has $(length(load)) entries but the model has $(Ferrite.ndofs(model.dh)) dofs"))
    A = _combine_terms!(_cell_matrix(model), model, ω)
    b = Vector{ComplexF64}(load)
    _apply_pec!(A, b, model)
    return SciMLBase.LinearProblem(_bordered(A, model, ω), _bordered_load(b, model))
end

"""
    MaxwellSolution(model, omega, u)

The electric field of a [`MaxwellModel`](@ref) at angular frequency `omega`: `u` is the complex vector of
`Nedelec` edge dofs in the order of `model.dh`. `omega` may be any real number, such as the frequency given to
[`driven_problem`](@ref); it is stored as `Float64`, and `u` as `Vector{ComplexF64}` without the trailing port unknowns
of a `driven_problem` solution. Evaluate the field at points
with [`field_values`](@ref).
"""
struct MaxwellSolution{M <: MaxwellModel}
    model::M
    omega::Float64
    u::Vector{ComplexF64}
    function MaxwellSolution(model::M, omega::Real, u) where {M <: MaxwellModel}
        n = Ferrite.ndofs(model.dh)
        return new{M}(model, omega, length(u) == n + length(model.ports) ? u[1:n] : u)
    end
end

"""
    solve_driven(model::MaxwellModel, ω, J)

Solve [`driven_problem`](@ref) with a sparse direct factorisation and return the [`MaxwellSolution`](@ref).
"""
function solve_driven(model::MaxwellModel, ω::Real, J)
    ω = _frequency(ω)
    prob = driven_problem(model, ω, J)
    return MaxwellSolution(model, ω, prob.A \ prob.b)
end

"""
    field_values(sol::MaxwellSolution, points)

`(; E, curlE)` at the mesh-coordinate `points` (`Vec{3}`s of any real type): vectors of `Vec{3, ComplexF64}`, with
`curlE` in SI units (per metre, not per mesh unit). Each point is evaluated in a tetrahedron that contains it, decided
exactly from the point's own coordinates, so a point on either side of a facet shared by two cells takes that side's
trace however close it is; a point on the facet takes the trace of one of them. A point that no cell contains is
evaluated in the cell it misses by the least, if that is within a barycentric roundoff of `max(1e-12, 64 eps(T))`
with `T` the coarsest of that point's and the mesh coordinate types, independently for each point; other points get
`NaN`s.
"""
function field_values(sol::MaxwellSolution, points::AbstractVector{<:Ferrite.Vec{3}})
    (; model, u) = sol
    grid = model.grid
    roundoff(x) = 64 * eps(float(eltype(x)))
    mesh_tol = max(1.0e-12, roundoff(Ferrite.get_node_coordinate(grid, 1)))
    tol(p) = max(mesh_tol, roundoff(p))
    # The Float64 copy only seeds the search; each point is classified with its own coordinates. A point outside the
    # widened bounding box, where Ferrite's search may overflow or reject a non-finite copy, is seeded at a node instead.
    box = _grid_box(grid)
    node = Ferrite.Vec{3, Float64}(Ferrite.get_node_coordinate(grid, 1))
    ph = _locate(grid, map(p -> _in_box(box, p, tol(p)) ? Ferrite.Vec{3, Float64}(p) : node, points))
    for (k, p) in pairs(points)
        _in_box(box, p, tol(p)) || ((ph.cells[k], ph.local_coords[k]) = (nothing, zero(node)); continue)
        cell = ph.cells[k]
        ξ, _, inside = cell === nothing ? (zero(p), -Inf, false) : _tet_coords(grid, cell, p)
        inside || ((cell, ξ) = _containing_tet(grid, p, tol(p)))
        # Narrowed to Float64 for Ferrite only once the cell is chosen.
        ph.cells[k], ph.local_coords[k] = cell, Ferrite.Vec{3, Float64}(ξ)
    end
    pv = Ferrite.PointValues(_NEDELEC)
    nan = Ferrite.Vec{3, ComplexF64}((NaN, NaN, NaN))
    E = fill(nan, length(points))
    curlE = fill(nan, length(points))
    for (k, cell) in pairs(ph.cells)
        cell === nothing && continue
        Ferrite.reinit!(pv, Ferrite.getcells(grid, cell), Ferrite.getcoordinates(grid, cell), ph.local_coords[k])
        u_cell = u[Ferrite.celldofs(model.dh, cell)]
        E[k] = Ferrite.function_value(pv, 1, u_cell)
        curlE[k] = Ferrite.function_curl(pv, 1, u_cell) / model.length_scale
    end
    return (; E, curlE)
end

# Ferrite's point search accepts a cell that misses the point by up to its own tolerance (an absolute residual, so on
# a small cell even its initial guess), which picks the wrong side of a normal jump near a facet or a cell beside the
# point. The Maxwell point evaluation decides exactly whether each of its linear tetrahedra contains the point instead.

# The reference coordinates `ξ` of `p` in the linear tetrahedron `cell`, its least barycentric coordinate `λ` (negative
# outside) and whether the closed cell contains `p`. The barycentric coordinates are signed volumes over the cell's
# volume, by Cramer's rule in at least Float64 so that the edges of a coarser mesh are not rounded before the point is
# compared with them. A volume whose sign its rounding error bound leaves open is decided exactly.
function _tet_coords(grid, cell, p)
    T = promote_type(Float64, eltype(p), eltype(Ferrite.get_node_coordinate(grid, 1)))
    x = map(n -> Ferrite.Vec{3, T}(Ferrite.get_node_coordinate(grid, n)), Ferrite.getcells(grid, cell).nodes)
    q = Ferrite.Vec{3, T}(p)
    # The rounding error bound holds only for a point that converts exactly, as binary floats and small integers do.
    exact = all(i -> q[i] == p[i], 1:3)
    # Otherwise the offsets from the vertices are taken exactly and rounded once, so that a point distinct from its
    # rounded copy keeps its own reference coordinates.
    r, r2, r3, r4 = map(xi -> exact ? q - xi : _exact_offset(p, xi, T), x)
    a, b, c = x[2] - x[1], x[3] - x[1], x[4] - x[1]
    volume = _det3(a, b, c)
    volumes = (_det3(-r2, -r3, -r4), _det3(r, b, c), _det3(a, r, c), _det3(a, b, r))
    ξ = Ferrite.Vec(volumes[2], volumes[3], volumes[4]) / volume
    λ = minimum(volumes) / volume
    # Shewchuk's bound on the rounding error of such a determinant of rounded differences is (7 + 56ϵ)ϵ times its
    # permanent, with ϵ = eps(T) / 2.
    bounds = (_perm3(r2, r3, r4), _perm3(r, b, c), _perm3(a, r, c), _perm3(a, b, r)) .* (4 * eps(T))
    s = sign(volume)
    outside = exact && any(s .* volumes .< .-bounds)
    inside = !outside && (exact && all(s .* volumes .> bounds) || (_exact_least_barycentric(x, p) >= 0)::Bool)
    return ξ, λ, inside
end
_exact_offset(p, x, T) = Ferrite.Vec{3, T}(ntuple(i -> T(Rational{BigInt}(p[i]) - Rational{BigInt}(x[i])), 3))
_det3(a, b, c) = a[1] * (b[2] * c[3] - b[3] * c[2]) - a[2] * (b[1] * c[3] - b[3] * c[1]) + a[3] * (b[1] * c[2] - b[2] * c[1])
_perm3(a, b, c) = abs(a[1]) * (abs(b[2] * c[3]) + abs(b[3] * c[2])) + abs(a[2]) * (abs(b[1] * c[3]) + abs(b[3] * c[1])) +
    abs(a[3]) * (abs(b[1] * c[2]) + abs(b[2] * c[1]))

# The least barycentric coordinate of `p` in the tetrahedron with vertices `x`, in exact rational arithmetic on the
# binary coordinates (which `Rational{BigInt}` represents exactly); -∞ for a non-finite point or a flat tetrahedron.
function _exact_least_barycentric(x, p)
    outside = -one(BigInt) // 0
    all(isfinite, p) || return outside
    v = map(xi -> Rational{BigInt}.(Tuple(xi)), x)
    q = Rational{BigInt}.(Tuple(p))
    d(i, j, k, l) = _det3(j .- i, k .- i, l .- i)
    volume = d(v...)
    volume == 0 && return outside
    return minimum((d(q, v[2], v[3], v[4]), d(v[1], q, v[3], v[4]), d(v[1], v[2], q, v[4]), d(v[1], v[2], v[3], q))) / volume
end

# The bounding box of the grid nodes, and whether `p` is in it widened by the relative roundoff `tol`. A point whose
# barycentric coordinates in a cell are all at least `-tol` is within `3tol` times the cell's extent of it in each
# direction, so the box is widened by `4tol` times its largest extent.
function _grid_box(grid)
    lo = hi = _coords(Ferrite.get_node_coordinate(first(Ferrite.getnodes(grid))))
    for node in Ferrite.getnodes(grid)
        x = _coords(Ferrite.get_node_coordinate(node))
        lo, hi = min.(lo, x), max.(hi, x)
    end
    return lo, hi
end
function _in_box((lo, hi), p, tol)
    slack = 4 * tol * maximum(hi .- lo)
    return all(lo .- slack .<= _coords(p) .<= hi .+ slack)
end
# The coordinates of a point as a tuple without allocating, unlike Base's generic `Tuple(::Vec)`: the box test runs for
# every point.
_coords(x) = ntuple(i -> x[i], Val(3))

# A cell of the tetrahedral `grid` that contains `p`, or else the cell `p` misses by the least (largest least barycentric
# coordinate) if that is by no more than `tol`, and the reference coordinates of `p` in it; `nothing` otherwise.
function _containing_tet(grid, p, tol)
    best, best_ξ, best_λ = nothing, zero(p), -Inf
    for cell in 1:Ferrite.getncells(grid)
        ξ, λ, inside = _tet_coords(grid, cell, p)
        inside && return cell, ξ
        λ > best_λ && ((best, best_ξ, best_λ) = (cell, ξ, λ))
    end
    best_λ >= -tol || return nothing, zero(p)
    # A floating-point λ can round across -tol (on a sliver, by far more than tol), so the tolerance is applied exactly.
    nodes = map(n -> Ferrite.get_node_coordinate(grid, n), Ferrite.getcells(grid, best).nodes)
    (_exact_least_barycentric(nodes, p) >= -tol)::Bool || return nothing, zero(p)
    return best, best_ξ
end
