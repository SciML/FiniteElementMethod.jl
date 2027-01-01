# Extension points

```@meta
CurrentModule = FiniteElementMethod
```

Each section below names what to change for one kind of extension and points to code on
`master` that already does it. The principal user-facing restrictions are listed in
`PDEBase.supported_conditions` in `src/discretization.jl` and on the
[Boundary conditions and limitations](@ref) page; update both with the code.
Interpolation-specific and internal limitations are listed in this guide.

## Working below the front end

Every stage below the `PDESystem` front end can be driven by hand, which is how a new term or
kernel is tested without PDEBase. [`weak_form`](@ref) reads the strong-form analysis by field
name only, so a `NamedTuple` with the fields it uses can stand in for PDEBase's analysis. The
equation is read as `mass + ∇·flux + remainder = 0`, and a natural condition gives the outward
flux `Φ` on a boundary piece. The slots are Symbolics variables; this is the chain that
[`workload_chain`](@ref) runs at precompile time, for
`∂ₜu = ∇·(2∇u) − u³ + xy + 1` with `2∇u·n = 2P₁` on the piece `"right"`:

```@example devchain
using FiniteElementMethod, Symbolics
using FiniteElementMethod: Ferrite, weak_form, emit_kernels, AssemblyContext, assemble_linear,
    NonlinearOperator, residual!

var(name, n) = [Symbolics.variable(name, i) for i in 1:n]
U, G, Ud, X, N, P = var(:U, 1), var(:G, 2), var(:Ud, 1), var(:X, 2), var(:N, 2), var(:P, 1)
slots = (; U, G, Ud, H = nothing, X, T = Symbolics.variable(:T), N, P)
k = 2.0
analysis = (;
    slots, nfields = 1, dim = 2, mass = [Ud[1]], flux = [[-k * G[1], -k * G[2]]],
    remainder = [U[1]^3 - X[1] * X[2] - 1], natural = [(; piece = "right", eq = 1, Φ = -k * P[1])],
)
kernels = emit_kernels(weak_form(analysis))
[(kernel.eq, kernel.kind, kernel.piece) for kernel in kernels]
```

The kernels are assembled on a Ferrite space through an [`AssemblyContext`](@ref), whose last
argument maps each boundary piece to a facet set of the grid:

```@example devchain
grid = Ferrite.generate_grid(Ferrite.Triangle, (2, 2))
ip = Ferrite.Lagrange{Ferrite.RefTriangle, 1}()
dh = Ferrite.DofHandler(grid)
Ferrite.add!(dh, :u, ip)
Ferrite.close!(dh)
cv = Ferrite.CellValues(Ferrite.QuadratureRule{Ferrite.RefTriangle}(2), ip)
fv = Ferrite.FacetValues(Ferrite.FacetQuadratureRule{Ferrite.RefTriangle}(2), ip)
ctx = AssemblyContext(dh, [:u], cv, fv, Dict("right" => "right"))
p = [1.5]
linear = assemble_linear(ctx, kernels, p)
n = Ferrite.ndofs(dh)
r = residual!(zeros(n), NonlinearOperator(ctx, kernels), ones(n), p, 0.0)
@assert sum(linear.M) ≈ 4 && sum(r) ≈ 4
(size(linear.K), sum(linear.M), sum(r))
```

The shape functions sum to one, so `sum(linear.M)` is the area of `[-1, 1]²`, the default domain
of `generate_grid`, and `sum(r)`, the nonlinear residual `∫ u³ v` summed over the test
functions `v` at `u = 1`, is that area too. The unit tests of the WeakForm, Kernels and Assembly
groups work this way, with the test-only analysis in `test/shared/strongform_seam.jl`.

## A new element or interpolation

A field's interpolation is a Ferrite interpolation given in `spaces` (see
[Multi-field systems, unequal orders and regions](@ref) for the defaults). `_space` in
`src/frontend.jl` and [`FEMSpace`](@ref), which reads the order of each interpolation
(`_order`) for the quadrature order, put these constraints on a new one:

  - it is on the reference shape of the mesh cells and Ferrite implements its
    `getnbasefunctions` (both checked in `_space`), and the mesh has one cell type (checked in
    the `PDEBase.interface_errors` method in `src/frontend.jl`);
  - it is scalar-valued: the kernel slots hold one scalar value per field, and the assembly
    reads `Ferrite.function_value` and `Ferrite.shape_value` of each field as a scalar
    (`_field_value`, `_test_basis` in `src/assembly.jl`);
  - its dofs are nodal for the parts that place dofs at coordinates: the initial conditions,
    [`dof_coordinates`](@ref) and the periodic matching use `Ferrite.apply_analytical!` with the
    coordinate functions (`_dof_coordinates`), and `_space` rejects periodic conditions on a
    field whose interpolation is not `Ferrite.Lagrange`.

The geometry is not a choice of the discretization (see [Curved meshes](@ref)). A new cell type
from another mesh package needs a conversion method; the Meshes.jl extension has one per
supported polytope, such as

```julia
function _cell(::Type{<:Meshes.Triangle}, (i, j, k), x)
    clockwise = length(x[i]) == 2 && _cross2(x[j] - x[i], x[k] - x[i]) < 0
    return Ferrite.Triangle(clockwise ? (i, k, j) : (i, j, k))
end
```

## A new weak-form term or test space

New PDE terms enter through PDEBase: the strong-form analysis decides what is mass, flux and
remainder, and [`weak_form`](@ref) and [`classify`](@ref) then handle any expression in the
slots. The kernels are differentiated symbolically with respect to the state slots, so a
registered function used in a differentiated, state-dependent expression needs a derivative
rule: `assert_differentiated` in `src/kernels.jl` rejects a derivative that Symbolics leaves
unevaluated. A coefficient that depends only on the coordinates needs a rule only where
something differentiates it: none in a Galerkin reaction term `a(x) u` or inside a divergence,
but one where it multiplies a second derivative outside a divergence, and, under SUPG with a
nonzero streamline velocity, one inside `∂ₓ(a(x) ∂ₓu)`, since SUPG tests the expanded strong
residual.

A new test space is a subtype of [`AbstractTestSpace`](@ref) with a method of `test_weight`,
which returns `nothing` (plain Galerkin testing) or `(τ, weight)`, the extra test function
`τ · weight` for equation `e`. The SUPG method in `src/weakform.jl` is the example:

```julia
test_weight(::Galerkin, analysis, e, test) = nothing
function test_weight(space::SUPG, analysis, e, test)
    b = streamline_velocity(space, analysis, e)
    b === nothing && return nothing
    τ = space.τ isa Function ? space.τ(test.hK, b) : space.τ
    depends(Num(τ), [state_slots(analysis.slots); test.V; test.W]) &&
        throw(ArgumentError("SUPG: τ = $τ depends on the state or the test function"))
    return τ, sum(b[d] * test.W[d] for d in 1:(analysis.dim))
end
```

The front end knows the two test spaces by name, so a third one also needs: the check
`test_space isa Union{Galerkin, SUPG}` in the [`FEMDiscretization`](@ref) constructor; the
SUPG-specific steps of `_lower` (`_slotted`, `_check_supg`, and the rejection of nonlinear
terms); and `hessians = disc.test_space isa SUPG` in `_space`, which builds the `CellValues`
with shape-function Hessians.

The four kinds `:mass`, `:bilinear`, `:source` and `:nonlinear` are fixed: [`_split`](@ref) in
`src/assembly.jl` rejects any other kind, and each kind has its own path through the element
routines. A term that fits none of them is a change to the assembly driver.

## A new boundary condition

Dirichlet, Neumann and Robin conditions come out of PDEBase's analysis. Each essential
condition `(piece, field, g)` is compiled by [`emit_dirichlet`](@ref) and becomes a
`Ferrite.Dirichlet` of the `ConstraintHandler` in [`FEMSpace`](@ref); its values at time `t` are
evaluated from the compiled data by `_dirichlet_values` in `src/frontend.jl`, so that
[`dirichlet_rates`](@ref) can differentiate them. Each natural condition `(piece, eq, Φ)`
becomes a [`FacetTerm`](@ref) and a facet kernel on that piece; `_operators` passes the facet
sets of the pieces to the [`AssemblyContext`](@ref).

A condition that PDEBase does not parse is taken out of the boundary conditions before PDEBase
parses them. Periodic conditions are one example: after PDEBase's compatibility, variable-mapping
and interface checks, `_split_periodic` removes the pairs, before `_boundary_map` and
`StrongForm.analyse`. They touch every layer:

| Step | Where |
|:---- |:----- |
| Recognise `u(t, Γa) ~ u(t, Γb)` and remove it from the conditions PDEBase parses | `_split_periodic`, `src/frontend.jl` |
| Reject a periodic piece that carries another condition for the field | `_check_periodic_conflicts`, `src/frontend.jl` |
| Reject non-Lagrange spaces; pass the pairs to the space | `_space`, `src/frontend.jl` |
| Match the dofs and form the ties; check Dirichlet agreement | `periodic_ties`, `check_agreement`, `src/periodic.jl` |
| Add the tie entries to the sparsity pattern | `extend_pattern`, called by [`FEMSpace`](@ref) |
| Fold the tied rows of `M`, `K` and `F` into their masters | `apply_ties!`, called by [`FEMOperators`](@ref) |
| Fold the tied rows of the nonlinear residual and Jacobian | `_tie_positions`, [`FEMNonlinear`](@ref) |
| Fold the columns of tied dofs in the initial derivative | [`consistent_du0`](@ref) |
| Count the pieces as covered; skip the tie rows in the index-2 test | `_check_boundary_conditions`, `_index2`, `src/frontend.jl` |
| Read the mirrors from their masters in the solution | `_full`, `src/solution.jl` |
| Return the projection `P` from `operators(...; periodic_identification = true)` | `periodic_projection`, [`operators`](@ref) |

Coupled, nonlinear and normal-dependent essential conditions take the same route:
`_split_general_essential` in `src/essential.jl` removes them, that file compiles `B`
and imposes `B = 0` on a slave dof at each free node of the piece, and the residual and
Jacobian closures of [`numeric_dae_problem`](@ref) write those rows.

A new condition also needs its entry in `PDEBase.supported_conditions` (in
`src/discretization.jl`), whose rendering the [Discretization](@ref) page shows and
`test/Frontend/documentation.jl` compares with the static copy in
`docs/src/boundary_conditions.md`.

## A new mesh source

[`FEMDiscretization`](@ref) accepts a `MeshDomain` of a `Ferrite.Grid` only, and the PDEBase
mesh hooks (`PDEBase.meshdim`, `facetset_names`, `cellset_names`, `contains_point`) are defined
for `Ferrite.Grid` in `src/discretization.jl`. A mesh from another package is therefore
converted to a `Ferrite.Grid` by a method of [`ferrite_grid`](@ref), defined in a package
extension so that the meshing package stays a weak dependency. The Meshes.jl extension,
`ext/FiniteElementMethodMeshesExt.jl`, is the example:

```julia
function FiniteElementMethod.ferrite_grid(mesh::Meshes.Mesh)
    Meshes.crs(mesh) <: Meshes.Cartesian ||
        throw(ArgumentError("ferrite_grid needs a mesh in Cartesian coordinates, got $(nameof(Meshes.crs(mesh)))"))
    dim = Meshes.embeddim(mesh)
    nodes = [Ferrite.Node(Ferrite.Vec{dim}(Tuple(Meshes.ustrip.(Meshes.to(p))))) for p in Meshes.vertices(mesh)]
    x = [node.x for node in nodes]
    cells = [_cell(Meshes.pltype(c), Meshes.indices(c), x) for c in Meshes.elements(Meshes.topology(mesh))]
    return Ferrite.Grid(cells, nodes)
end
```

The `_cell` methods reorder the nodes of cells with a negative orientation, since Ferrite needs
a positive Jacobian. A new source needs the same three pieces: the package under `[weakdeps]`
and `[extensions]` in `Project.toml` (with a `[compat]` entry), the extension module with its
`ferrite_grid` method, and the list of supported packages in the `ferrite_grid` docstring in
`src/mesh.jl`. [`add_boundary_pieces!`](@ref) calls `ferrite_grid` on each submesh, so boundary
meshes from the new source work with no further code.

Boundary pieces are the facet sets of the grid, so a source must name the boundary parts it
wants as pieces. Gmsh meshes need no conversion, since `FerriteGmsh.togrid` already returns a
`Ferrite.Grid`, and the FerriteGmsh extension `ext/FiniteElementMethodFerriteGmshExt.jl`
defines nothing.

## A new problem type or solver hook

`_lower` in `src/frontend.jl` returns what a problem needs as a `NamedTuple`, among it the
[`FEMOperators`](@ref) `ops`, the unknown vector `u0`, the time span `tspan`, the
[`FEMMetadata`](@ref) `md`, the array unknowns and the parameter values. `discretize` calls
`_lower`; it then calls `_steady_problem(parts)`, or passes the individual fields to
[`numeric_dae_problem`](@ref). [`operators`](@ref) is the other direct caller of `_lower`.

`_steady_problem` in `src/frontend.jl` is the short example of a new problem type: it builds the
residual `K u + N(u) - F` and its Jacobian as closures over `ops`, checks the parameter values
in both, and returns a `NonlinearProblem`. Passing `md` as the problem's `problem_type` is what
makes `solve` return a solution in the `PDESystem`'s variables: SciMLBase's `wrap_sol` calls the
`PDETimeSeriesSolution` or `PDENoTimeSolution` constructor that `src/solution.jl` defines for a
[`FEMMetadata`](@ref). The residual and Jacobian must call `check_assembled_values` (or, through
`numeric_dae_problem`, `assembled_parameter_check`), so that a changed `PDESystem` parameter
fails instead of the old operators being used.

How keywords reach the problem is stated on the [Extension contract](@ref) page;
`_RESERVED_KWARGS` and `_DERIVED_KWARGS` in `src/discretization.jl` list the ones the
discretization sets itself. [`numeric_dae_problem`](@ref) takes the initialisation algorithm
(`default_initializealg()`, `BrownFullBasicInit` with a ForwardDiff Newton solve) and `du0` (by
default [`consistent_du0`](@ref)), and `_abstol` adds the per-row `abstol` of
`algebraic_abstol`.
