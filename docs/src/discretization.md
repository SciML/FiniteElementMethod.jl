# Discretization

`FEMDiscretization`, `Galerkin`, `SUPG`, `add_boundary_pieces!`, `ferrite_grid` and `facet_normal` are exported, as are the PDEBase names a model needs
(`MeshDomain`, `Region`, `boundarypiece`, `boundarypieces`, `NormalDerivative`) and Ferrite's
`Lagrange` and reference shapes. [Getting started](@ref) shows them in use.

```@docs
FEMDiscretization
FiniteElementMethod.SciMLBase.discretize(::FiniteElementMethod.ModelingToolkit.PDESystem, ::FEMDiscretization)
FiniteElementMethod.SciMLBase.NonlinearProblem(::FiniteElementMethod.ModelingToolkit.PDESystem, ::FEMDiscretization)
FiniteElementMethod.AbstractTestSpace
FiniteElementMethod.Galerkin
FiniteElementMethod.SciMLBase.symbolic_discretize(::FiniteElementMethod.ModelingToolkit.PDESystem, ::FEMDiscretization)
FiniteElementMethod.assemble_sources!
FiniteElementMethod.operators
facet_normal
```

## Boundary pieces from submeshes

```@docs
add_boundary_pieces!
```

## Meshes from other packages

```@docs
ferrite_grid
```

`discretize(pdesys, disc)` returns the `DAEProblem` of the discretization (the `NonlinearProblem` of a steady one, see [Steady problems](@ref)). `symbolic_discretize(pdesys, disc)`
returns `(sys, tspan)`, where `sys` is the array-residual `System` attached to that problem
(see [`FiniteElementMethod.fem_system`](@ref)): one block equation per field over the
assembled operators, not scalar equations per node as MethodOfLines returns.

## Supported conditions

`PDEBase.supported_conditions(disc)` returns the conditions this discretization supports. For a
`FEMDiscretization` it renders as follows; [Boundary conditions and limitations](@ref)
explains each entry.

```@eval
using FiniteElementMethod, Markdown
using FiniteElementMethod: PDEBase, Ferrite, rectangle_grid
disc = FEMDiscretization(MeshDomain(rectangle_grid(Ferrite.Triangle, (1, 1))))
Markdown.parse(repr(MIME"text/markdown"(), PDEBase.supported_conditions(disc)))
```

## Multi-field systems, unequal orders and regions

Each dependent variable is one field with its own interpolation, given in `spaces`; fields
without an entry get `Lagrange{RefShape, 1}()`. All fields share one quadrature rule, of order
`2p` for the highest order `p` unless `quadrature` is given. A Taylor–Hood Stokes system pairs
a quadratic velocity with a linear pressure:

```julia
using LinearAlgebra: ⋅
@variables x y u1(..) u2(..) p(..)
grad = Grad([x, y])
Δ = Laplacian([x, y])
continuity = 0 ~ grad ⋅ [u1(t, x, y), u2(t, x, y)]
eqs = [
    Dt(u1(t, x, y)) ~ Δ(u1(t, x, y)) - grad(p(t, x, y))[1] + f1,
    Dt(u2(t, x, y)) ~ Δ(u2(t, x, y)) - grad(p(t, x, y))[2] + f2,
    continuity,
]
P2, P1 = Lagrange{RefTriangle, 2}(), Lagrange{RefTriangle, 1}()
disc = FEMDiscretization(Ω, t; spaces = Dict(u1 => P2, u2 => P2, p => P1), pairing = Dict(continuity => p))
```

The continuity equation has no time derivative and no pressure, so `pairing` names the field
it is tested with. The pressure rows are algebraic, and with Dirichlet velocity on the whole
boundary the pressure is fixed only up to a constant: give it a Dirichlet condition on one
small piece (a single facet set), or leave an outflow piece with the natural condition.

The pressure is absent from its own rows, so the DAE has index 2. Two things make `DFBDF` step
it: start from a velocity that is discretely divergence free (zero, with zero Dirichlet data
at the initial time) and a pressure initial condition, and leave the algebraic rows out of the
error control with a large absolute tolerance on them, since the pressure's local error does
not shrink with the step. `FEMDiscretization` does the second by default: with
`algebraic_abstol = :auto` it detects an algebraic field absent from its own equation and gives
the problem the `abstol` vector `1e8` on every algebraic row (the algebraic fields and the
Dirichlet rows of all fields) and `1e-6` elsewhere:

```julia
prob = discretize(pdesys, disc)        # prob.kwargs[:abstol] is the vector
sol = solve(prob, DFBDF(nlsolve = NLNewton(new_W_dt_cutoff = 0)); reltol = 1.0e-8)
```

A number `abstol` given to `FEMDiscretization` or `discretize` sets the differential rows'
entries, as in `discretize(pdesys, disc; abstol = 1.0e-8)`; an array is used as it is.
`algebraic_abstol = 1.0e4` sets another value on the algebraic rows, of any system, and
`algebraic_abstol = nothing` sets none. An `abstol` passed to `solve` replaces the whole vector
(SciMLBase merges the problem's keywords first and the `solve` keywords over them), so
`solve(prob, alg; abstol = 1.0e-8)` puts the algebraic rows back under error control; write the
vector by hand in that case, `abstol = [d ? 1.0e-8 : 1.0e8 for d in prob.differential_vars]`.
Systems without an index-2 field, such as `0 ~ Δv + u` paired with `v`, get no `abstol`.
The keyword applies to the time-dependent (DAE) path only: a steady `FEMDiscretization(Ω)`
accepts `:auto` and `nothing` and does nothing with them, and raises for a number.

Without the large tolerance, the step size collapses near the initial time (`dt` below `eps`
at `t ≈ 1e-10` on a 16 × 16 Taylor–Hood mesh). When the linear solver then reports the Newton
matrix as singular, LinearSolve falls back to a sparse QR factorization, which can take
minutes and tens of gigabytes on a saddle-point system.

`algebraic_abstol` is not in the spec (§7.1, §7.6 list the `FEMDiscretization` keywords
without it): it was added after the Taylor–Hood Stokes and DFG cylinder benchmarks needed the
tolerance in user code every time.

A field can live on part of the mesh: `regions = Dict(w => Region(Ω, :name))` restricts `w`
to the cell set `name`, through a Ferrite `SubDofHandler`. Outside its region the field has no
dofs, its equation is not assembled, it enters the other equations as zero, and the solution
reads `NaN` there (`sol[w(t, x, y)]` at vertices outside the region, `sol(t, x, y; dv)` at
points outside it). Its boundary conditions must be on pieces whose facets belong to the
region's cells; on the rest of the region's boundary, such as an interface with the other
cells, it has the natural zero-flux condition.

## Streamline-upwind Petrov–Galerkin

`test_space = SUPG(τ)` ([`SUPG`](@ref)) tests every equation with `v + τ b·∇v` on every cell, where `b` is the
advection velocity read from the equation (the coefficient of `∇u`), or `SUPG(τ; b = [b1, b2])`.
`τ` is a number, an expression, or a function `τ(hK, b)` of the cell diameter `hK` and `b`:

```julia
eq = Dt(u(t, x)) ~ ε * Dx(Dx(u(t, x))) - Dx(u(t, x))
τ(hK, b) = (Pe = abs(b[1]) * hK / (2ε); hK / (2abs(b[1])) * (coth(Pe) - 1 / Pe))
disc = FEMDiscretization(Ω, t; test_space = SUPG(τ))
```

The stabilisation is consistent: the strong residual, time derivative and source included, is
tested with `τ b·∇v`, which needs the shape-function Hessians, so the `CellValues` are built
with them. Limits: linear terms only, `τ` and `b` must be numbers or expressions in the
coordinates, time and `hK` (not parameters of the `PDESystem`), and boundary terms stay
Galerkin.

## Weighted and axisymmetric problems

`ibp = Dict(eq => Weighted(w))` (`Weighted` is exported from `PDEBase.StrongForm`) multiplies the equation `eq` by the
weight `w`, an expression in the coordinates, before it is integrated by parts; that is, `eq` is tested with `w v`
instead of `v`. In axisymmetric coordinates `(r, z)` the volume element is `r dr dz`, so `w = r` turns the radial
operator `(1/r) ∂ᵣ(r ∂ᵣu)` into the divergence `∇⋅(r ∇u)`. The weak form is then the symmetric `∫ r ∇u⋅∇v` with mass
`∫ r u v`, with no product-rule correction term; the default policy, `ProductRule()`, would split the `1/r` factor
and give a non-symmetric stiffness matrix. The weight kills the boundary term on the axis `r = 0`, so a field that
is regular there needs no condition on it: list the axis piece in `natural`. Other weights work the same way, such
as `Weighted(r^2)` for the spherical Laplacian. The continuity equation of axisymmetric flow is weighted by `r` in the same way, with `ibp = Dict(continuity => Weighted(r))`.

The axisymmetric heat equation `uₜ = (1/r) ∂ᵣ(r ∂ᵣu) + ∂ᶻᶻu + f` on the half-strip `(r, z) ∈ [0, 1] × [-1, 1]`, with
the source `f` chosen so that `exp(-t - r² - z²)` is the solution:

```julia
using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF
using ModelingToolkit: t_nounits as t
using Symbolics: expand_derivatives, substitute
using Ferrite: Triangle

@variables r z u(..)
Dt, Dr, Dz = Differential(t), Differential(r), Differential(z)
exact = exp(-t - r^2 - z^2)
f = expand_derivatives(Dt(exact) - (Dr(r * Dr(exact)) / r + Dz(Dz(exact))))

Ω = MeshDomain(FiniteElementMethod.rectangle_grid(Triangle, (16, 16); lo = (0.0, -1.0), hi = (1.0, 1.0)))
axis, outer, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
U = u(t, r, z)
eq = Dt(U) ~ Dr(r * Dr(U)) / r + Dz(Dz(U)) + f
bcs = [[u(t, Γ) ~ exact for Γ in (outer, bottom, top)]; u(0, r, z) ~ substitute(exact, t => 0)]
@named pdesys = PDESystem([eq], bcs, [(r, z) ∈ Ω, t ∈ Interval(0.0, 0.5)], [t, r, z], [U], [])

disc = FEMDiscretization(
    Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 2}()), ibp = Dict(eq => Weighted(r)), natural = (axis,),
)
sol = solve(discretize(pdesys, disc), DFBDF())
```

`test/shared/frontend_tests/weighted.jl` runs this problem on three meshes and checks the P2 convergence rate.

## Curved meshes

The geometry of every cell comes from the mesh: the space, the assembly (facet normals
included) and the solution interface map each cell with the geometric interpolation of its
Ferrite cell type. A second-order mesh therefore gives curved cells with no option to set.
To keep P2 at its full rate on a curved domain, mesh it at order 2 so the mid-side nodes lie
on the true boundary:

```julia
using FerriteGmsh, Gmsh

Gmsh.initialize()
gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)
outer, inner = gmsh.model.occ.addCircle(0, 0, 0, 1.0), gmsh.model.occ.addCircle(0, 0, 0, 0.5)
surface = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop([outer]), gmsh.model.occ.addCurveLoop([inner])])
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(1, [inner], -1, "inner")
gmsh.model.addPhysicalGroup(1, [outer], -1, "outer")
gmsh.model.addPhysicalGroup(2, [surface], -1, "domain")
gmsh.model.mesh.generate(2)
gmsh.model.mesh.setOrder(2)         # QuadraticTriangle cells, mid-side nodes on the circles
grid = FerriteGmsh.togrid()
Gmsh.finalize()

Ω = MeshDomain(grid)
Γi, Γo = boundarypiece.(Ω, (:inner, :outer))
disc = FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 2}()))
```

Conditions on the curved pieces are written as on any other piece, with `NormalDerivative(Γ)`
the derivative along the outward normal of the curved facets. With straight-sided cells
(`setOrder(1)`) the boundary is a polygon and P2 drops from L2 rate 3 to 2 once boundary data
or normals of the true curve enter; `test/shared/frontend_tests/curved.jl` measures both on
this annulus. Use a mesh generator that does not leave nodes outside every cell, such as the
centre point of Gmsh's built-in-kernel circle arcs: `sol[u]` is `NaN` at such nodes.

## Steady problems

A `PDESystem` with no time variable, discretized by a `FEMDiscretization` built without one,
lowers to a `NonlinearProblem` `K u + N(u) - F = 0`, where `N` holds the terms whose
coefficients depend on the state; without them Newton solves it in one step. Dirichlet rows
are the algebraic equations `u_d - g_d = 0`, the Jacobian `K + ∂N/∂u` is sparse, and `solve` returns a
`PDENoTimeSolution` with the same interface as a transient solution, without the time argument:
`sol[u(x, y)]`, `sol(x, y; dv)`, traces `sol[u(Γ)]`, derivatives such as `sol[Dx(u(x, y))]`,
`normal_flux` and `write_vtk` (one `.vtu` file). Traces are written `u(Γ)`, since the dependent
variables have no time argument.

```julia
using FiniteElementMethod, ModelingToolkit, NonlinearSolve
using Ferrite: Triangle
@variables x y u(..)
Ω = MeshDomain(FiniteElementMethod.rectangle_grid(Triangle, (16, 16)))
eq = Laplacian([x, y])(u(x, y)) ~ -1
@named pdesys = PDESystem([eq], [u(Γ) ~ 0 for Γ in boundarypieces(Ω)], [(x, y) ∈ Ω], [x, y], [u(x, y)], [])
prob = discretize(pdesys, FEMDiscretization(Ω))
sol = solve(prob, NewtonRaphson())
sol(0.5, 0.5; dv = u(x, y))
```

Newton starts from zero, with the Dirichlet data on any Dirichlet dofs the unknown vector
holds; another initial guess is a vector laid out like `prob.u0`, passed as `remake(prob; u0)`. With the
default `dirichlet = :algebraic` that vector holds every dof and field `name` occupies
`FiniteElementMethod.field_range(prob.problem_type.space, name)`. Equations with no entry in
`pairing` are tested with the remaining dependent variables in declared order.
`algebraic_abstol` belongs to the time-dependent (DAE) path: a steady discretization accepts
`:auto` and `nothing` and does nothing with them, and raises for a number.

## Device assembly

`FEMDiscretization(Ω, t; backend)` assembles `M`, `K` and `F` on a KernelAbstractions backend
and copies the operators back as host `Float64` `SparseMatrixCSC`s. `discretize` then returns
the same host problem as without a backend, and the solve runs on the host. `backend = nothing`
(the default) assembles on the host.

```julia
using KernelAbstractions, Adapt, GPUArrays, GPUArraysCore
disc = FEMDiscretization(Ω, t; backend = KernelAbstractions.CPU())
```

The extension loads when KernelAbstractions, Adapt, GPUArrays and GPUArraysCore are loaded,
together with Ferrite 1.7 or later. A vendor backend also needs its package: CUDA for
`CUDABackend()`. A backend without a sparse-matrix library uses GenericSparseArrays. `precision`
is `Float32` or `Float64` (default `Float64`). `assembly` is `:colored` (default, deterministic)
or `:atomic`. Device assembly covers volume terms of linear problems with sources constant in
time and Dirichlet conditions; facet terms, nonlinear terms, time-dependent sources, `SUPG` and
`dirichlet = :eliminate` raise an `ArgumentError`. `KernelAbstractions.CPU()` and JLArrays are
tested; CUDA, AMDGPU, oneAPI and Metal are untested here.

## Dirichlet conditions


`dirichlet = :algebraic` (the default) keeps every dof as an unknown and makes each prescribed
row the algebraic equation `u_d = g_d(t)`, so it accepts Dirichlet data of any time dependence.
`dirichlet = :eliminate` removes the prescribed dofs instead: the `DAEProblem` has only the free
dofs as unknowns, with `M[fr, fr]`, `K[fr, fr]` and the load `F[fr] - K[fr, cd] g`; nonlinear
terms are evaluated at the full state with `u_cd = g` and keep their rows `fr`. It needs
Dirichlet data that are constant in time, though they may vary in space; time-dependent data
raise an `ArgumentError` naming the boundary piece. The solution is the same either way:
`sol[u]`, `sol(t, x, y)`, traces `sol[u(t, Γ)]`, `normal_flux` and `write_vtk` all return the
full field with `g` at the prescribed nodes. Only `sol.original_sol` and the array unknowns
hold the free dofs alone.

```julia
disc = FEMDiscretization(Ω, t; dirichlet = :eliminate)
```
