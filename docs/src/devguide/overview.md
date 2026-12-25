# Design overview

```@meta
CurrentModule = FiniteElementMethod
```

This developer guide describes the design of FiniteElementMethod.jl as it is on the `master`
branch, for a contributor who wants to change it. It names files and functions, not line
numbers, and it leaves user-facing behaviour to the manual: [Discretization](@ref),
[Boundary conditions and limitations](@ref) and [Extension contract](@ref), with the internal
building blocks on the [API](@ref) page. The guide has five pages:

  - this page: the layers, the data flow and the two code paths;
  - [Source map](@ref): what each file in `src/` and `ext/` is responsible for;
  - [Extension points](@ref): where to add an element, a weak-form term, a boundary condition,
    a mesh source or a problem type;
  - [Tests and conventions](@ref): the test groups and the conventions the code follows;
  - [Limitations and open questions](@ref).

## Layers

| Layer | Files | Built on |
|:----- |:----- |:-------- |
| Front end: checks, analysis of the strong form, pairing of equations with fields | `frontend.jl`, `discretization.jl` | ModelingToolkit, PDEBase (`MeshDomain`, `parse_bcs`, `StrongForm.analyse`) |
| Weak form and kernels (symbolic) | `weakform.jl`, `kernels.jl` | Symbolics, RuntimeGeneratedFunctions |
| Mesh and discrete space | `mesh.jl`, `periodic.jl`, `space.jl` | Ferrite (`Grid`, `DofHandler`, `ConstraintHandler`, `CellValues`) |
| Assembly and operators (numeric) | `assembly.jl`, `operators.jl` | Ferrite |
| Problem construction | `numeric_dae.jl`, `frontend.jl` | SciMLBase, ModelingToolkit (`System`: symbolic indexing and the operator parameters) |
| Solution | `solution.jl` | SciMLBase (`PDETimeSeriesSolution`, `PDENoTimeSolution`) |

PDEBase owns the analysis of the strong form: it classifies the conditions, splits every
equation into a mass part, a flux (the part under a divergence) and a remainder, and turns
Neumann and Robin conditions into natural boundary data. This package owns everything from the
weak form down.

## Data flow

`SciMLBase.discretize(pdesys, disc::FEMDiscretization)` in `src/frontend.jl` calls `_lower`,
which runs these stages in order:

 1. Checks and analysis. `_check_domains`, then PDEBase's `make_pdesys_compatible`,
    `VariableMap` and `interface_errors` (whose method for `FEMDiscretization` is in
    `frontend.jl`). After those, `_split_periodic` removes the periodic pairs
    `u(t, Γa) ~ u(t, Γb)`, before PDEBase parses the remaining conditions (`_boundary_map`) and
    `StrongForm.analyse` analyses the strong form. `_paired` then reorders the equations so
    that equation `f` is the one tested with field `f`.
 2. Weak form. [`weak_form`](@ref) projects every equation onto its test space
    ([`Galerkin`](@ref) or [`SUPG`](@ref)); `_check_terms` rejects time-dependent mass and
    stiffness coefficients.
 3. Space. `_space` builds a [`FEMSpace`](@ref): a Ferrite `DofHandler` renumbered field by field
    (field `k` is one contiguous block of the dof vector, in declaration order), one
    `CellValues` and `FacetValues` per field sharing one quadrature rule, the
    `ConstraintHandler` of the Dirichlet conditions, and the periodic ties.
 4. Operators. `_operators` compiles the kernels with [`emit_kernels`](@ref), assembles `M`,
    `K` and `F` with [`assemble_linear!`](@ref), wraps the `:nonlinear` kernels in a
    [`NonlinearOperator`](@ref) inside a [`FEMNonlinear`](@ref), and builds
    [`FEMOperators`](@ref), which folds the periodic ties into their masters (`apply_ties!`) and
    replaces each Dirichlet row by the algebraic equation ``u_d = g_d(t)``.
 5. Initial state and metadata. `_initial_values` evaluates the initial conditions at the dof
    coordinates; with `dirichlet = :eliminate`, [`eliminate_dirichlet`](@ref) restricts the
    operators to the free dofs. `_lower` returns the operators, `u0`, the time span, the
    [`FEMMetadata`](@ref) and the array unknowns.

`discretize` then calls [`numeric_dae_problem`](@ref) (time-dependent) or `_steady_problem`
(steady). [`operators`](@ref) is the other direct caller of `_lower`: it returns the assembled
matrices as plain data. After the solve, SciMLBase's `wrap_sol` passes the solver's solution and
the `FEMMetadata` to the `PDETimeSeriesSolution` and `PDENoTimeSolution` constructors in
`src/solution.jl`.

## Core types

| Type | File | Role |
|:---- |:---- |:---- |
| [`FEMDiscretization`](@ref) | `discretization.jl` | The options of a discretization; subtype of `PDEBase.AbstractMeshDiscretization` |
| strong-form analysis | PDEBase | Read by field: `slots`, `dim`, `mass`, `flux`, `remainder`, `strong`, `natural`, `essential` |
| [`WeakForm`](@ref), [`VolumeTerm`](@ref), [`FacetTerm`](@ref), [`TestSlots`](@ref) | `weakform.jl` | The classified integrands of each equation |
| [`KernelSpec`](@ref) | `weakform.jl` | One compiled kernel per equation, kind and boundary piece |
| [`CellCoeffs`](@ref), [`StructuralZero`](@ref) | `kernels.jl` | The coefficient form of a linear kernel |
| [`FEMSpace`](@ref) | `space.jl` | Ferrite dof handler, values, constraints and periodic ties |
| [`AssemblyContext`](@ref), `LinearOp`, `NonlinearOp`, [`LinearBlock`](@ref) | `assembly.jl` | What the cell loop needs, and what it writes into |
| [`NonlinearOperator`](@ref), [`LinearCache`](@ref) | `operators.jl` | Preallocated nonlinear residual and Jacobian; cached linear operators |
| [`FEMOperators`](@ref), [`FEMOp`](@ref), [`FEMLoad`](@ref), [`FEMNonlinear`](@ref) | `numeric_dae.jl` | The semi-discrete system and the opaque wrappers stored as `System` parameters |
| [`FEMMetadata`](@ref), [`FieldInfo`](@ref), [`FEMInterpolant`](@ref) | `solution.jl` | What the solution wrapper needs to read the solver's dof vectors |

## Kernels

An integrand is written in the quadrature-point slots `(U, G, Ud, V, W, X, T, N, P)`: the
field values `U` (one scalar per field), their gradients `G` (field-major, `G[(f - 1) * dim + d]`),
their time derivatives `Ud`, the test function `V` and its gradient `W`, the point `X`, the time
`T`, the outward normal `N` (zero in volume kernels, see `_normal` in `assembly.jl`) and the
parameter values `P`. A `:nonlinear` kernel is compiled to a function `f` of all of these. By
default a linear kernel has `f === nothing` and carries `coeffs(X, T, N, P)` instead, which also
takes the element size when it is a [`CellCoeffs`](@ref). The [`KernelSpec`](@ref) docstring
states the calling convention.

The kind of a term decides where it goes. [`classify`](@ref) splits an integrand into
`:source` terms (no state slot), `:bilinear` terms (every derivative with respect to a state
slot is free of the state) and `:nonlinear` terms; [`weak_form`](@ref) adds the mass term of
each equation as kind `:mass`. `:mass` assembles into `M`, `:bilinear` into `K`, `:source` into
`F = −∫ source`, and `:nonlinear` into the residual and Jacobian of `N`. Linear kinds are
compiled to a coefficient form ([`compile_coeffs`](@ref)) that the assembly driver contracts
with the shape functions once per quadrature point; `:nonlinear` kernels keep the scalar
integrand `f` and its symbolic `tangent`, the derivatives with respect to `[U; G]`, from which
the Jacobian is assembled.

`_operators` also splits the `:source` kernels by time dependence. A fused source kernel is
reassembled at each load evaluation (with [`assemble_sources!`](@ref)) when any term in its
equation and piece depends on time; kernels containing only static terms are assembled once.

Which rows of the system are differential is read off the assembled `M`: a row with a nonzero
entry is differential (`differential_vars` of [`FEMOperators`](@ref)). The detection of index-2
systems (`_index2` in `frontend.jl`) is described under
[Multi-field systems, unequal orders and regions](@ref), and the algebraic form of periodic and
Dirichlet conditions on the [Boundary conditions and limitations](@ref) and
[Discretization](@ref) pages.

## The symbolic path and the numeric path

The symbolic path runs once per `discretize`. PDEBase analyses the strong form,
[`weak_form`](@ref) derives the integrands with Symbolics, and [`emit_kernels`](@ref) and
[`emit_dirichlet`](@ref) compile them with `Symbolics.build_function` into
RuntimeGeneratedFunctions owned by the module (`RuntimeGeneratedFunctions.init` in
`src/FiniteElementMethod.jl`), so they can be generated during precompilation. The initial
conditions (`_initial_values`) and the observed expressions of the solution
(`_compile_observed` in `solution.jl`) are compiled with `build_function` too.

The numeric path is everything after that: Ferrite assembles the kernels into sparse matrices,
and [`numeric_dae_problem`](@ref) builds the residual and Jacobian as hand-written closures.
Nothing calls `mtkcompile`, and no residual code is generated from a symbolic system.

The two paths meet in the compiled kernels, which the assembly driver calls at every quadrature
point, and in the `System` that [`fem_system`](@ref) builds: one array unknown and one block
equation per field that has unknowns (with `dirichlet = :eliminate`, a fully prescribed field
has none, and its `FieldInfo.unknown` is `nothing`), whose equations call the registered array functions `fem_apply`, `fem_load`
and `fem_nonlinear` on the operators. Those equations serve symbolic indexing and are never
evaluated, but the `System`'s parameter container is used numerically. The operators are its
non-tunable parameters `Mop`, `Kop`, `Fop` and `Nop`, wrapped in [`FEMOp`](@ref),
[`FEMLoad`](@ref) and [`FEMNonlinear`](@ref), and the residual and Jacobian closures read them
from `p` with `getp`. Two kinds of parameter therefore behave differently:

  - Replacing an operator parameter is supported, as `test/DAE/numeric_dae.jl` does: it builds
    `ops2` with [`FEMOperators`](@ref) from the new stiffness, which writes the Dirichlet and
    periodic rows, and calls `remake(prob; p = [sys.Kop => FiniteElementMethod.FEMOp(ops2.K)], ...)`.
    The replacement is used as it is when the `PDESystem` parameters are unchanged, and it needs
    the sparsity pattern of the original. A new `PDESystem` parameter value reassembles the
    operators and overwrites those slots. A `FEMLoad` that does not record the values it was
    assembled with is left in place, and the old `ArgumentError` is raised instead.
  - The parameters of the `PDESystem` are substituted into the operators at assembly.
    `discretize` passes a recipe to [`numeric_dae_problem`](@ref), and the residual rebuilds
    the operators that depend on a new floating-point value. Without that recipe the residual
    still throws (`assembled_parameter_check` in `numeric_dae.jl`).

The steady path has no `System`: `_steady_problem` gives its `NonlinearFunction` a small
`SteadyParameters` symbolic container instead, so that `remake(prob; p = [k => 3.0])` reaches
the same reassembly as a numeric parameter vector. An array parameter is addressed by
`remake(prob; p = [q => [1.0, 2.0]])`.

To read the generated code of a kernel, pass `expression = Val(true)` to
[`emit_kernels`](@ref) or [`emit_dirichlet`](@ref); they then return the `Expr` in place of
each function.
