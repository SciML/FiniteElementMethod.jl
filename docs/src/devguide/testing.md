# Tests and conventions

```@meta
CurrentModule = FiniteElementMethod
```

## Test groups

[`test/README.md`](https://github.com/SciML/FiniteElementMethod.jl/blob/master/test/README.md)
describes how the groups are discovered, run and added; `test/test_groups.toml` declares them.
What each one covers:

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

Shared code in `test/shared/` includes the helpers (`frontend.jl`, `interface_helpers.jl`,
`convergence.jl`, the meshes in `annulus.jl` and `lshape.jl`), the hand-written Ferrite
references of the Integration group (`references.jl`), and `strongform_seam.jl`, the test-only
stand-in for PDEBase's strong-form analysis. The test files of the Convergence, Library and
MOLComparison groups, and all but `readme.jl` of the Frontend group, are wrappers that
`include` their bodies from `test/shared/*_tests/`. `test/Interface/README.md` sets the
conventions of the Interface cases.

## Conventions

### Naming and errors

Types are `CamelCase` and functions `snake_case`; a function that writes into an argument ends
in `!`, and internal helpers generally start with `_`, though not all do (`classify`,
`check_state`). The operators are `M`, `K`, `F`, `N` and `J`, the dofs with Dirichlet data are
`prescribed` and the others `free`, and a periodic tie is a pair `mirror => master`. Gradient
and Hessian slots are field-major: `G[(f - 1) * dim + d]`.

Input that the discretization cannot handle generally raises an `ArgumentError` that names what
is wrong and, where there is one, what to write instead; some paths, such as those inside
PDEBase's strong-form analysis, raise `ErrorException`. The [Extension contract](@ref) page
lists the checks. Tests assert the error type and message text, so a changed message is a
changed test.

Many internal functions have docstrings, but not all; the [API](@ref) page lists selected ones.
Comments state constraints the code cannot show; several cite sections of a design
specification (`spec §6.5`) that is not part of the repository.

### Allocation discipline

The assembly driver is written not to allocate per cell. The loops over kernels, fields and values in
`src/assembly.jl` recurse over tuples and `Val`s instead of taking closures, because a closure
that captures arrays is heap-allocated whenever the compiler declines to inline it; the
equation of a kernel is a compile-time `Val`, so the values of that field have a concrete type;
and a [`StructuralZero`](@ref) entry of a coefficient tuple is dropped at compile time. The
element routines `_linear_element!` and `_nonlinear_element!` write only the element buffers
they are passed, so that a device kernel could call them as the host driver does. The threaded
path (`threads = true`) allocates its per-worker values, element buffers and assemblers once per
subdomain, not per cell; the allocation gate covers the serial loop.

Two test files check this. `test/Assembly/element.jl` calls the element routines on views into
3D buffers and checks both `AllocCheck.check_allocs` and `@allocated` against zero. The "gate 2:
no per-cell allocation" testset of `test/Perf/perf.jl` checks that the allocations of a whole
pass stay within a fixed overhead as the cell count grows, and runs `check_allocs` on selected
stages of the cell loop (`_kernels!`, `_facet_groups!`, `_start_cell!`), leaving out Ferrite's
scatter. `perf.jl` also gates timings: its ratio gates are skipped under coverage
instrumentation, but its loose bound on the first call is not.

### Element types and automatic differentiation

Assembly is generic in the element type: `test/Assembly/float32.jl` assembles into `Float32`
storage and compares with `Float64`. The assembled and DAE Jacobians are not computed by
automatic differentiation: the nonlinear kernels carry a symbolic tangent, and the Jacobian is
assembled from it. ForwardDiff enters in two places. The default initialisation solves with a
ForwardDiff Newton
method, so [`FEMNonlinear`](@ref) accepts first-order `ForwardDiff.Dual` states and pushes their
partials through the analytic tangent, and `load!` has a `Dual` method. [`dirichlet_rates`](@ref)
differentiates time-dependent Dirichlet data with ForwardDiff for the default `du0`. With
nonlinear terms, any other state type, such as nested `Dual`s, raises an `ArgumentError`
(`check_state` in `src/numeric_dae.jl`).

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
