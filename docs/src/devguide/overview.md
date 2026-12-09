# Design overview

```@meta
CurrentModule = FiniteElementMethod
```

This developer guide describes the design of FiniteElementMethod.jl as it is on the `master`
branch, for a contributor who wants to change it. It names files and functions, not line
numbers, and it does not repeat docstrings: the internal building blocks are documented on the
[API](@ref) page, and the user-facing behaviour on the [Discretization](@ref) and
[Boundary conditions and limitations](@ref) pages. The guide has five pages:

  - this page: what the package does, its layers, the data flow and the two code paths;
  - [Source map](@ref): what each file in `src/` and `ext/` is responsible for;
  - [Extension points](@ref): where to add an element, a weak-form term, a boundary condition,
    a mesh source or a problem type, each with an example from the code;
  - [Tests and conventions](@ref): the test layout and the conventions the code follows;
  - [Limitations and open questions](@ref).

## What the package does

`discretize(pdesys, FEMDiscretization(Ω, t))` takes a ModelingToolkit `PDESystem` written in
strong form on a mesh domain `Ω = MeshDomain(grid)` of a `Ferrite.Grid` and returns a
`DAEProblem`

```math
M \dot u + K u + N(u, t) - F(t) = 0
```

with an analytic sparse Jacobian ``K + \gamma M + \partial N / \partial u``. Without a time
variable, `FEMDiscretization(Ω)`, it returns a `NonlinearProblem` for ``K u + N(u) - F = 0``.
`M` and `K` are assembled once, and so is `F` unless a source depends on time; `N` holds the
terms whose coefficients depend on the state and is reassembled, at the current time, at every
residual call. The problem's `problem_type` is a
[`FEMMetadata`](@ref), so `solve` returns a solution indexed in the variables of the
`PDESystem`.

## Layers

| Layer | Files | Built on |
|:----- |:----- |:-------- |
| Front end: checks, analysis of the strong form, pairing of equations with fields | `frontend.jl`, `discretization.jl` | ModelingToolkit, PDEBase (`MeshDomain`, `parse_bcs`, `StrongForm.analyse`) |
| Weak form and kernels (symbolic) | `weakform.jl`, `kernels.jl` | Symbolics, RuntimeGeneratedFunctions |
| Mesh and discrete space | `mesh.jl`, `periodic.jl`, `space.jl` | Ferrite (`Grid`, `DofHandler`, `ConstraintHandler`, `CellValues`) |
| Assembly and operators (numeric) | `assembly.jl`, `operators.jl` | Ferrite |
| Problem construction | `numeric_dae.jl`, `frontend.jl` | SciMLBase, ModelingToolkit (`System` for symbolic indexing only) |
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
    `frontend.jl`). `_split_periodic` takes the periodic pairs `u(t, Γa) ~ u(t, Γb)` out of the
    boundary conditions before PDEBase parses the rest; `StrongForm.analyse` analyses the strong
    form, and `_paired` reorders the equations so that equation `f` is the one tested with field
    `f`.
 2. Weak form. [`weak_form`](@ref) projects every equation onto its test space
    ([`Galerkin`](@ref) or [`SUPG`](@ref)) and [`classify`](@ref) splits each integrand into
    terms of kind `:mass`, `:bilinear`, `:source` or `:nonlinear`. `_check_terms` rejects
    time-dependent mass and stiffness coefficients.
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
(steady). After the solve, SciMLBase's `wrap_sol` passes the solver's solution and the
`FEMMetadata` to the `PDETimeSeriesSolution` and `PDENoTimeSolution` constructors in
`src/solution.jl`. [`operators`](@ref) is a third consumer of `_lower`: it returns the assembled
matrices as plain data instead of a problem.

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

Each kernel is a function of the quadrature-point slots `f(U, G, Ud, V, W, X, T, N, P)`: the
field values `U` (one scalar per field), their gradients `G` (field-major, `G[(f - 1) * dim + d]`),
their time derivatives `Ud`, the test function `V` and its gradient `W`, the point `X`, the time
`T`, the outward normal `N` (zero in volume kernels, see `_normal` in `assembly.jl`) and the
parameter values `P`. The [`KernelSpec`](@ref) docstring states the calling convention.

The kind of a term decides where it goes. [`classify`](@ref) calls a term `:source` when it has
no state slot, `:bilinear` when every derivative with respect to a state slot is free of the
state, and `:nonlinear` otherwise; the mass part of each equation is `:mass`. `:mass` assembles
into `M`, `:bilinear` into `K`, `:source` into `F = −∫ source`, and `:nonlinear` into the
residual and Jacobian of `N`. Linear kinds are compiled to a coefficient form
([`compile_coeffs`](@ref)) that the assembly driver contracts with the shape functions once per
quadrature point; `:nonlinear` kernels keep the scalar integrand `f` and its symbolic `tangent`,
the derivatives with respect to `[U; G]`, from which the Jacobian is assembled.

## Design decisions

  - Parameters are substituted by their values when the operators are assembled. The values are
    still parameters of the problem, and the residual checks them: a `remake` with other values
    throws (`assembled_parameter_check` in `numeric_dae.jl`) instead of solving silently with the
    old operators.
  - Dirichlet conditions stay in the system by default (`dirichlet = :algebraic`): every dof is
    an unknown, and each prescribed row is the algebraic equation ``u_d = g_d(t)``, which
    allows time-dependent data. `dirichlet = :eliminate` removes the prescribed dofs, and needs
    data that are constant in time.
  - Periodic conditions are ties, not a reduced basis. The dofs of the two pieces are matched by
    coordinate (`periodic_ties` in `periodic.jl`); each tied row is added to its master's row and
    replaced by ``u_\text{mirror} - u_\text{master}``. Assembly is unchanged, and every dof stays
    an unknown.
  - Which rows are differential is read off the assembled `M`: a row with a nonzero entry is
    differential (`differential_vars` of [`FEMOperators`](@ref)).
  - A time-dependent source is reassembled at every load evaluation, and only those kernels:
    `_operators` splits the `:source` kernels into a static and a dynamic tuple, and the load
    closure calls [`assemble_sources!`](@ref) on the dynamic ones.
  - A system of index 2, such as the pressure of incompressible flow, is detected by `_index2`
    in `frontend.jl`, and its algebraic rows get a large `abstol` (`algebraic_abstol = :auto`)
    so that `DFBDF` can step it.

## The symbolic path and the numeric path

The symbolic path runs once per `discretize`. PDEBase analyses the strong form,
[`weak_form`](@ref) derives the integrands with Symbolics, and [`emit_kernels`](@ref) and
[`emit_dirichlet`](@ref) compile them with `Symbolics.build_function` into
RuntimeGeneratedFunctions owned by the module (`RuntimeGeneratedFunctions.init` in
`src/FiniteElementMethod.jl`), so they can be generated during precompilation. The initial
conditions (`_initial_values`) and the observed expressions of the solution
(`_compile_observed` in `solution.jl`) are compiled with `build_function` too.

The numeric path is everything after that: Ferrite assembles the kernels into sparse matrices,
and [`numeric_dae_problem`](@ref) builds the residual and Jacobian as hand-written closures over
those matrices and the [`FEMNonlinear`](@ref) wrapper. Nothing calls `mtkcompile`, and no
residual code is generated from a symbolic system.

The two paths meet in two places:

  - the compiled kernels, which the numeric assembly driver calls at every quadrature point;
  - [`fem_system`](@ref), which builds a completed ModelingToolkit `System` with one array
    unknown per field and one block equation per field. Its equations call the registered array
    functions `fem_apply`, `fem_load` and `fem_nonlinear` on the operators, which are
    non-tunable parameters wrapped in [`FEMOp`](@ref), [`FEMLoad`](@ref) and
    [`FEMNonlinear`](@ref). The `System` is attached to the `DAEFunction` for symbolic
    indexing, and
    [`symbolic_discretize`](@ref SciMLBase.symbolic_discretize(::ModelingToolkit.PDESystem, ::FEMDiscretization))
    returns it as the first element of `(sys, tspan)`; the solver never evaluates it.

The steady path has no `System`: `_steady_problem` gives its `NonlinearFunction` a small
`SteadyParameters` symbolic container instead, so that `remake(prob; p = [k => 3.0])` reaches
the same parameter check. `FEMDiscretization(...; codegen = :mtk)` is reserved and raises.

To read the generated code of a kernel, pass `expression = Val(true)` to
[`emit_kernels`](@ref) or [`emit_dirichlet`](@ref); they then return the `Expr` in place of
each function.
