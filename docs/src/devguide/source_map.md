# Source map

```@meta
CurrentModule = FiniteElementMethod
```

The files of `src/` in the order `src/FiniteElementMethod.jl` includes them, then the package
extensions in `ext/` and the other top-level directories. Each entry names the file's
responsibility and its main functions and types; the docstrings are on the [API](@ref) and
[Discretization](@ref) pages.

| File | Responsibility |
|:---- |:-------------- |
| `FiniteElementMethod.jl` | Module, imports, `include`s and exports |
| `numeric_dae.jl` | Semi-discrete operators to `DAEProblem` |
| `mesh.jl` | Mesh queries, box grids, facet-set checks, boundary pieces from submeshes |
| `periodic.jl` | Periodic dof matching and ties |
| `space.jl` | The Ferrite discrete space |
| `solution.jl` | Metadata and the solution wrapper |
| `weakform.jl` | Weak form, term classification, test spaces |
| `kernels.jl` | Compilation of terms to quadrature-point kernels |
| `assembly.jl` | The generic cell and facet loop, and the host stubs of device assembly |
| `operators.jl` | Nonlinear operator and linear-operator cache |
| `discretization.jl` | `FEMDiscretization` and the PDEBase mesh hooks |
| `frontend.jl` | `PDESystem` to problem: `discretize`, `symbolic_discretize`, `operators` |
| `precompile.jl` | Precompile workloads |

## `src/FiniteElementMethod.jl`

The module. It calls `RuntimeGeneratedFunctions.init(@__MODULE__)`, so that the generated
kernels belong to this module, and includes the files below. It exports the user API
(`FEMDiscretization`, `Galerkin`, `SUPG`, `add_boundary_pieces!`, `ferrite_grid`,
`facet_normal`, the solution helpers such as `normal_flux` and `write_vtk`) and re-exports
the PDEBase and Ferrite names a model needs (`MeshDomain`, `Region`, `boundarypiece`,
`boundarypieces`, `NormalDerivative`, `Weighted`, `Lagrange` and the reference shapes), so a
model script needs no `using PDEBase, Ferrite`.

## `src/numeric_dae.jl`

The bottom of the pipeline, independent of the `PDESystem` front end. [`FEMOperators`](@ref)
holds `M`, `K`, the load [`FEMLoad`](@ref), the field ranges, the prescribed dofs, the periodic
ties and an optional nonlinear part [`FEMNonlinear`](@ref); its constructor applies the ties and
replaces the Dirichlet rows (`replace_dirichlet_rows!`). [`eliminate_dirichlet`](@ref) restricts
the operators to the free dofs. [`fem_system`](@ref) builds the `System` with the operators as
opaque parameters, through the registered array functions `fem_apply`, `fem_load`,
`fem_nonlinear` and `fem_cat`. [`consistent_du0`](@ref) computes the initial derivative, and
[`numeric_dae_problem`](@ref) builds the `DAEProblem` with its residual and Jacobian closures.
`FEMNonlinear` keeps a pool of independent copies of its operator (`with_operator`), so that
problems sharing it can be solved concurrently.

## `src/mesh.jl`

The Ferrite side of PDEBase's mesh-domain interface (`_meshdim`, `_facetset_names`,
`_cellset_names`, `_contains_point`; the `PDEBase` methods that call them are in
`discretization.jl`). [`rectangle_grid`](@ref) wraps `Ferrite.generate_grid` on a box and renames
its facet sets to the face names of a DomainSets box. [`check_facetsets`](@ref) validates the facet
sets that conditions refer to: they must exist, be disjoint and lie on the boundary. On simplex
and 2D grids it can often prove that in one pass over the cells (`_none_shared`), and it builds
Ferrite's `ExclusiveTopology` only when that pass does not settle it.
[`ferrite_grid`](@ref) is the conversion hook for meshes from other packages, and
[`add_boundary_pieces!`](@ref) turns lower-dimensional submeshes into facet sets by matching
their nodes to the parent mesh (`_match_nodes`, `_submesh_facets`).

## `src/periodic.jl`

Periodic conditions as ties between dofs. `periodic_ties` matches the dofs of one field on two
boundary pieces under the translation between their centroids (`_match_translate`), checks that
the match is one-to-one (`_matching_problem`), and joins the matches into classes with one
master each, preferring a prescribed dof as master. `check_agreement` rejects Dirichlet data
that disagree within a class. `extend_pattern` adds the entries the ties write to the sparsity
pattern, `apply_ties!` folds tied rows of `M`, `K` and `F` into their masters, and
`periodic_projection` builds the projection `P` that [`operators`](@ref) returns with
`periodic_identification = true`.

## `src/space.jl`

[`FEMSpace`](@ref) builds the Ferrite discrete space from `name => interpolation` pairs: the
`DofHandler` (with one `SubDofHandler` per set of fields present on a cell when fields have
regions, `_dofhandler`), renumbered with `DofOrder.FieldWise` so that every field is one
contiguous block (`_global_ranges` checks it); the closed `ConstraintHandler`; per-field
`CellValues` and `FacetValues` on one quadrature rule (order `2p` for the highest order `p` by
default); the sparsity pattern; and the periodic ties. [`field_range`](@ref),
[`prescribed_dofs`](@ref) and [`dirichlet_values!`](@ref) read it.

## `src/solution.jl`

[`FEMMetadata`](@ref) is the `problem_type` of the problem and carries what the solution needs:
the space, the time and spatial variables, one [`FieldInfo`](@ref) per field, the boundary
pieces, the `PDESystem` and the Dirichlet elimination. The constructors
`SciMLBase.PDETimeSeriesSolution(sol, md::FEMMetadata)` and `PDENoTimeSolution(sol, md)` evaluate
every field at the grid nodes (including the mid-side nodes of quadratic cells);
`getindex` and the call methods on the aliases
`FEMTimeSolution` and `FEMSteadySolution` serve `sol[u(t, x, y)]`, traces `sol[u(t, Γ)]`, first
derivatives through an L2 projection (`_nodal_gradients`), point evaluation through Ferrite's
`PointEvalHandler` (`_locate`, cached in [`FEMInterpolant`](@ref)) and observed expressions
(`_compile_observed`). `_full` rebuilds the full dof vector from a solver state (eliminated dofs,
periodic mirrors). [`normal_flux`](@ref), [`piece_nodes`](@ref), [`facet_dofs`](@ref),
[`dof_coordinates`](@ref), [`cell_dofs`](@ref) and [`write_vtk`](@ref) are the exported helpers.

## `src/weakform.jl`

[`weak_form`](@ref) projects a strong-form analysis: equation `e` contributes its mass term,
the integrated-by-parts volume integrand `−G·W + R·V` and the natural data `Φ·V` on each
boundary piece. [`classify`](@ref) splits each integrand into `:bilinear`, `:source` and
`:nonlinear` terms. The test space is an [`AbstractTestSpace`](@ref): [`Galerkin`](@ref), or
[`SUPG`](@ref), whose `test_weight` adds the streamline weight `τ (b·∇v)` times the strong
residual. The file also defines the data types [`TestSlots`](@ref), [`VolumeTerm`](@ref),
[`FacetTerm`](@ref), [`WeakForm`](@ref) and [`KernelSpec`](@ref). The analysis is read by field
name only, so a hand-built `NamedTuple` works in its place (see [Extension points](@ref)).

## `src/kernels.jl`

[`emit_kernels`](@ref) sums the terms that share an equation, kind and piece
([`fused_terms`](@ref)) and compiles each into a [`KernelSpec`](@ref): the coefficient form of
[`compile_coeffs`](@ref) for linear kinds (a [`CellCoeffs`](@ref) when the term needs the
Hessian slots or the element size, as SUPG terms do) and `f` plus `tangent` for `:nonlinear`
ones. `build` calls `Symbolics.build_function`; with common-subexpression elimination, used for
`:source` kernels only, `inline_literals` puts numeric literals back so that `u^2` stays a
`literal_pow`. `assert_differentiated` rejects a term whose derivative Symbolics leaves
unevaluated, which `build_function` would otherwise compile to zero. [`emit_dirichlet`](@ref)
compiles the Dirichlet data and [`emit_strong`](@ref) the strong residual.

## `src/assembly.jl`

The generic assembly driver. [`AssemblyContext`](@ref) holds the `DofHandler`, the field names,
the per-field values and the facet sets of the boundary pieces. [`assemble_linear!`](@ref) and
`assemble_nonlinear!` make one pass over the cells of each `SubDofHandler` (`_assemble!`,
`_assemble_cells!`): the `CellValues` are reinitialised at most once per cell (not at all when
there are no volume kernels), and every volume kernel and every facet kernel whose piece
contains one of the cell's facets adds into one element scratch, which is assembled
once. [`_split`](@ref) validates the kernels and groups them by piece; `_fuse` groups the linear
kernels of one equation into a [`LinearBlock`](@ref). The element routines are
`_linear_element!` and `_nonlinear_element!`.

## `src/operators.jl`

[`NonlinearOperator`](@ref) preallocates the residual, the Jacobian and the element scratch of
the `:nonlinear` kernels, with [`residual!`](@ref), [`jacobian!`](@ref) and
[`residual_jacobian!`](@ref). `independent_copy` (with `_fresh_values`) gives each caller its
own assembly scratch, Jacobian and quadrature values; the mesh and facet bookkeeping (the
`DofHandler` and facet sets) stay shared.
[`LinearCache`](@ref) and its [`update!`](@ref) reassemble only the linear
operators whose terms depend on a changed time or parameter value; the `discretize` path does
not use it.

## `src/discretization.jl`

The PDEBase mesh hooks for `Ferrite.Grid` (`PDEBase.meshdim`, `facetset_names`,
`cellset_names`, `contains_point`), the [`FEMDiscretization`](@ref) type with the validation of
its keywords and the reserved problem keywords (`_check_reserved`), and
`PDEBase.supported_conditions`, the checklist rendered on the [Discretization](@ref) page.

## `src/frontend.jl`

The `PDESystem` front end: `_lower` and the stages listed in [Design overview](@ref), the
`PDEBase.interface_errors` method, the checks of periodic pairs, regions, SUPG parameters and
boundary completeness (`_check_boundary_conditions`), and the three entry points `discretize`,
`symbolic_discretize` and [`operators`](@ref). It also holds `_steady_problem`, the index-2
detection `_index2` with the `abstol` it implies, and the deprecated `DAEProblem(pdesys, disc)`
and `NonlinearProblem(pdesys, disc)` methods.

## `src/precompile.jl`

Three workloads run by PrecompileTools: [`workload_chain`](@ref) (weak form to assembled
operators from a hand-built analysis), [`workload_discretize`](@ref) (`PDESystem` to
`DAEProblem`) and [`workload_solution`](@ref) (reading a solution). The performance tests use
`workload_chain` with another coefficient to measure the cold latency of new kernels.

## Package extensions

`ext/FiniteElementMethodMeshesExt.jl` loads with Meshes.jl and adds the method
`ferrite_grid(mesh::Meshes.Mesh)`, which converts a mesh in Cartesian coordinates to a
`Ferrite.Grid` and reorders the nodes of cells with a negative orientation (`_cell`).

`ext/FiniteElementMethodFerriteGmshExt.jl` loads with FerriteGmsh.jl and defines nothing. Gmsh
meshes reach the package as the `Ferrite.Grid` that `FerriteGmsh.togrid` returns: physical
groups of boundary dimension (one below the mesh's) become facet sets, groups of cell dimension
become cell sets, and groups of other dimensions, such as points on a 2D mesh, are dropped.

`ext/FiniteElementMethodKAExt.jl` loads with KernelAbstractions, Adapt, GPUArrays and
GPUArraysCore. It prepares generated kernels for a device (`device_kernel`) and assembles the
linear operators on a KernelAbstractions backend. `ext/FiniteElementMethodKAExt/assembly.jl`
scatters cell contributions with Ferrite's KernelAbstractions assembler when Ferrite provides
one, and with a local CSC scatter for `GenericSparseMatrixCSC`.
`ext/FiniteElementMethodCUDAExt.jl` names `CuSparseMatrixCSC` for `CUDABackend()`.
`ext/FiniteElementMethodGenericSparseArraysExt.jl` names `GenericSparseMatrixCSC` for a
`KernelAbstractions.GPU` backend without a vendor sparse matrix.

## Other directories

  - `test/`: see [Tests and conventions](@ref).
  - `docs/`: this manual. `docs/make.jl` also runs the README's code blocks
    (`examples/showcase.jl`, `examples/ns_showcase.jl`) to check that they still run, and renders
    the benchmark page from `benchmarks/results`.
  - `examples/`: scripts behind the README figures and the larger examples.
  - `benchmarks/`: comparison scripts in their own environment; see `benchmarks/README.md`.
