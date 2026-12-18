# Tests and conventions

```@meta
CurrentModule = FiniteElementMethod
```

## Test layout

`test/runtests.jl` is two lines: it loads SciMLTesting and calls `run_tests()`, which picks the
group from the `GROUP` environment variable and runs every `*.jl` file of the group's folder in
its own `@safetestset`. `test/test_groups.toml` declares the groups and the Julia versions the CI
matrix runs each one on; `test/README.md` describes the mechanism and how to add a group.

| Group | Folder | What it tests |
|:----- |:------ |:------------- |
| `Core` | top-level `test/*.jl` | that the package loads (`test/load.jl`) |
| `QA` | `test/qa/` | Aqua and JET through SciMLTesting's `run_qa`, in its own environment |
| `Space` | `test/Space/` | [`FEMSpace`](@ref) |
| `WeakForm`, `Kernels` | `test/WeakForm/`, `test/Kernels/` | [`weak_form`](@ref), [`emit_kernels`](@ref), [`emit_dirichlet`](@ref) |
| `Assembly` | `test/Assembly/` | the assembly driver, its element routines, `Float32` storage and SUPG |
| `DAE` | `test/DAE/` | `numeric_dae.jl` on hand-assembled operators |
| `Solution` | `test/Solution/` | the solution wrapper on hand-assembled problems |
| `Integration` | `test/Integration/` | the chain from strong form to operators against hand-written Ferrite references |
| `Frontend` | `test/Frontend/` | `discretize`, `operators`, the error messages and the documented examples |
| `Interface` | `test/Interface/` | end-to-end cases written as a user writes them, through the public API only |
| `Convergence` | `test/Convergence/` | convergence rates against manufactured solutions |
| `NavierStokes` | `test/NavierStokes/` | the Navier–Stokes examples |
| `Perf` | `test/Perf/` | time and allocation gates against hand-written Ferrite loops |
| `MOLComparison`, `Library` | `test/MOLComparison/`, `test/Library/` | comparisons with MethodOfLines.jl and PDESystemLibrary.jl, in their own environments; not part of the default run (`in_all = false`) |

Code that several groups share lives in `test/shared/`, which is not a group. It holds the
helpers (`frontend.jl`, `interface_helpers.jl`, `convergence.jl`, the meshes in `annulus.jl`
and `lshape.jl`), the hand-written Ferrite references of the Integration group
(`references.jl`), and `strongform_seam.jl`, a test-only stand-in for PDEBase's strong-form
analysis that the WeakForm, Kernels and Assembly groups call directly. The test files of
the Convergence, Library and MOLComparison groups, and all but `readme.jl` of the Frontend
group, are wrappers that `include` their bodies from `test/shared/*_tests/`. `test/Interface/README.md` sets the conventions of the
Interface cases: one narrated testset per case, an exact or manufactured solution, unsupported
inputs in `rejections.jl` with the error text.

Run one group from the package directory as `test/README.md` shows, with the group's name in
`GROUP`:

```sh
GROUP=Core julia --project=. -e 'using Pkg; Pkg.test()'
GROUP=QA julia --project=. -e 'using Pkg; Pkg.test()'
```

An unset `GROUP` runs `Core` and every declared group except `QA` and the `in_all = false`
groups.

## Conventions

### Naming and errors

Types are `CamelCase` and functions `snake_case`; a function that writes into an argument ends
in `!`, and internal helpers start with `_`. The operators are `M`, `K`, `F`, `N` and `J`, the
dofs with Dirichlet data are `prescribed` and the others `free`, and a periodic tie is a pair
`mirror => master`. Gradient and Hessian slots are field-major: `G[(f - 1) * dim + d]`.

Input that the discretization cannot handle raises an `ArgumentError` that names what is wrong
and, where there is one, what to write instead, in most cases before the operators are
assembled; the
[Extension contract](@ref) page lists the checks. Tests assert the message text, so a changed
message is a changed test.

Internal functions have docstrings too, and the [API](@ref) page collects them. Comments state
constraints the code cannot show; several cite sections of a design specification
(`spec §6.5`) that is not part of the repository.

### Allocation discipline

The assembly driver does not allocate per cell. The loops over kernels, fields and values in
`src/assembly.jl` recurse over tuples and `Val`s instead of taking closures, because a closure
that captures arrays is heap-allocated whenever the compiler declines to inline it; the
equation of a kernel is a compile-time `Val`, so the values of that field have a concrete type;
and a [`StructuralZero`](@ref) entry of a coefficient tuple is dropped at compile time. The
element routines `_linear_element!` and `_nonlinear_element!` write only the element buffers
they are passed, so that a device kernel could call them as the host driver does.

Two test files enforce this. `test/Assembly/element.jl` calls the element routines on views
into 3D buffers and checks both `AllocCheck.check_allocs` and `@allocated` against zero.
`test/Perf/perf.jl` checks the cell loop with `check_allocs` (its "gate 2: no per-cell
allocation") and compares assembly and residual times with hand-written Ferrite loops; its time
gates are skipped under coverage instrumentation.

### Element types and automatic differentiation

Assembly is generic in the element type: `test/Assembly/float32.jl` assembles into `Float32`
storage and compares with `Float64`. Jacobians are not computed by automatic differentiation:
the nonlinear kernels carry a symbolic tangent, and the Jacobian is assembled from it.
ForwardDiff enters in two places. The default initialisation solves with a ForwardDiff Newton
method, so [`FEMNonlinear`](@ref) accepts first-order `ForwardDiff.Dual` states and pushes their
partials through the analytic tangent, and `load!` has a `Dual` method. [`dirichlet_rates`](@ref)
differentiates time-dependent Dirichlet data with ForwardDiff for the default `du0`. Any other
state type, such as nested `Dual`s, raises an `ArgumentError` (`check_state` in
`src/numeric_dae.jl`).

### Comments on upstream behaviour

Where the code works around the behaviour of a dependency, a comment next to it says so. The
main ones:

| Where | Dependency | What the comment records |
|:----- |:---------- |:------------------------ |
| header of `src/frontend.jl` | PDEBase | the front end calls PDEBase's stages itself instead of its generic `symbolic_discretize`, until the numeric path builds its system through `generate_system` |
| header of `src/weakform.jl` | PDEBase | the strong-form analysis is read by field name |
| `PDEBase.supported_conditions` in `src/discretization.jl` | PDEBase | the hook comes from PDEBase pull request 147 |
| `_values_copy` in `src/operators.jl` | Ferrite | releases before 1.7.0 have `copy` and no `task_local_copy` |
| `_check_rules` in `src/assembly.jl` | Ferrite | the quadrature rules are read from fields with no public accessor |
| `_contains_point` in `src/mesh.jl`, `_locate` in `src/solution.jl` | Ferrite | the point search visits only the cells around the nearest nodes, so missed points are searched again |
| `build` and `inline_literals` in `src/kernels.jl` | Symbolics | common-subexpression elimination turns `u^2` into `NaNMath.pow`, so literals are put back |
| `assert_differentiated` in `src/kernels.jl` | Symbolics | an unevaluated derivative would compile to zero |
| `fem_system` and `eliminate_dirichlet` in `src/numeric_dae.jl` | ModelingToolkit | `MTKParameters` needs a concrete parameter type, and an empty array unknown is rejected |

`test/qa/qa.jl` lists the non-public names of Ferrite and ForwardDiff the package uses, each
with the reason.

### Formatting and spelling

Julia files are formatted with Runic (`.github/workflows/FormatCheck.yml`), and the spell check
runs `typos` with the word list in `.typos.toml`.
