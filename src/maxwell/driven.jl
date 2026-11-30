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

"""
    driven_problem(model::MaxwellModel, ω, J)

The SciMLBase `LinearProblem` `A(ω) u = b` of [`MaxwellModel`](@ref) at angular frequency `ω` (rad/s) with
current density `J` (as for [`FiniteElementMethod.maxwell_rhs`](@ref)) and the PEC constraints applied by
Ferrite's `apply!`: the constrained rows and columns are zeroed with a nonzero diagonal (Ferrite's mean
absolute diagonal, or one where that is zero). PEC elimination
preserves symmetry when the input operator is symmetric. Its solution `u` are the edge dofs of `E`; wrap them with
`MaxwellSolution(model, ω, u)` to evaluate the field.
"""
function driven_problem(model::MaxwellModel, ω::Real, J)
    ω = _frequency(ω)
    A = maxwell_operator(model, ω)
    b = maxwell_rhs(model, ω, J)
    Ferrite.apply!(A, b, model.ch)
    for d in setdiff(axes(A, 1), Ferrite.free_dofs(model.ch))
        iszero(A[d, d]) && (A[d, d] = 1)
    end
    return SciMLBase.LinearProblem(A, b)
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
    A = maxwell_operator(model, float(ω))
    b = Vector{ComplexF64}(load)
    Ferrite.apply!(A, b, model.ch)
    for d in model.ch.prescribed_dofs
        iszero(A[d, d]) && (A[d, d] = 1)
    end
    return SciMLBase.LinearProblem(A, b)
end

"""
    MaxwellSolution(model, omega, u)

The electric field of a [`MaxwellModel`](@ref) at angular frequency `omega`: `u` is the complex vector of
`Nedelec` edge dofs in the order of `model.dh`. Evaluate it at points with [`field_values`](@ref).
"""
struct MaxwellSolution{M <: MaxwellModel}
    model::M
    omega::Float64
    u::Vector{ComplexF64}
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

`(; E, curlE)` at the mesh-coordinate `points` (`Vec{3}`s): vectors of `Vec{3, ComplexF64}`, with `curlE` in
SI units (per metre, not per mesh unit). Each point is evaluated in the tetrahedron that contains it most deeply,
which may miss it by a barycentric roundoff of `max(1e-12, 64 eps(T))` with `T` the coarsest of that point's and the
mesh coordinate types, independently for each point; points outside the mesh get `NaN`s. A point on a facet shared by
two cells takes the trace of one of them, so a normal component that jumps there has either one-sided value.
"""
function field_values(sol::MaxwellSolution, points::AbstractVector{<:Ferrite.Vec{3}})
    (; model, u) = sol
    grid = model.grid
    roundoff(x) = 64 * eps(float(eltype(x)))
    mesh_tol = max(1.0e-12, roundoff(Ferrite.get_node_coordinate(grid, 1)))
    pts = Ferrite.Vec{3, Float64}.(points)
    ph = _locate(grid, pts)
    box = _grid_box(grid)
    for (k, p) in pairs(pts)
        tol = max(mesh_tol, roundoff(points[k]))
        cell = ph.cells[k]
        ξ = cell === nothing ? nothing : _tet_coords(grid, cell, p)
        if ξ === nothing || _barycentric_min(ξ) < 0
            cell, ξ = _in_box(box, p, tol) ? _containing_tet(grid, p, tol) : (nothing, zero(p))
        end
        ph.cells[k], ph.local_coords[k] = cell, ξ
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
# point. The Maxwell point evaluation computes the reference coordinates of its linear tetrahedra exactly instead.

# The least barycentric coordinate of the reference point `ξ` of a tetrahedron: negative outside.
_barycentric_min(ξ) = min(1 - sum(ξ), minimum(ξ))

# The reference coordinates of `p` in the linear tetrahedron `cell`: the inverse of its affine map, by Cramer's rule,
# in at least Float64 so that the edges of a coarser mesh are not rounded before the point is compared with them.
function _tet_coords(grid, cell, p)
    T = promote_type(Float64, eltype(p), eltype(Ferrite.get_node_coordinate(grid, 1)))
    x1, x2, x3, x4 = map(n -> Ferrite.Vec{3, T}(Ferrite.get_node_coordinate(grid, n)), Ferrite.getcells(grid, cell).nodes)
    a, b, c = x2 - x1, x3 - x1, x4 - x1
    r = p - x1
    return Ferrite.Vec(_det3(r, b, c), _det3(a, r, c), _det3(a, b, r)) / _det3(a, b, c)
end
_det3(a, b, c) = a[1] * (b[2] * c[3] - b[3] * c[2]) - a[2] * (b[1] * c[3] - b[3] * c[1]) + a[3] * (b[1] * c[2] - b[2] * c[1])

# The bounding box of the grid nodes, and whether `p` is in it widened by the relative roundoff `tol`.
function _grid_box(grid)
    lo = hi = Tuple(Ferrite.get_node_coordinate(first(Ferrite.getnodes(grid))))
    for node in Ferrite.getnodes(grid)
        x = Tuple(Ferrite.get_node_coordinate(node))
        lo, hi = min.(lo, x), max.(hi, x)
    end
    return lo, hi
end
function _in_box((lo, hi), p, tol)
    slack = tol * maximum(hi .- lo)
    return all(lo .- slack .<= Tuple(p) .<= hi .+ slack)
end

# The cell of the tetrahedral `grid` that contains `p` most deeply (largest least barycentric coordinate) and the
# reference coordinates of `p` in it; `nothing` if every cell misses `p` by more than `tol`.
function _containing_tet(grid, p, tol)
    best, best_ξ, best_λ = nothing, zero(p), -Inf
    for cell in 1:Ferrite.getncells(grid)
        ξ = _tet_coords(grid, cell, p)
        λ = _barycentric_min(ξ)
        λ > best_λ && ((best, best_ξ, best_λ) = (cell, ξ, λ))
    end
    best_λ >= -tol || return nothing, zero(p)
    return best, best_ξ
end
