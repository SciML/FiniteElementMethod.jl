# Limitations and open questions

```@meta
CurrentModule = FiniteElementMethod
```

The user-facing restrictions are listed on the [Boundary conditions and limitations](@ref),
[Discretization](@ref) and [Extension contract](@ref) pages. This page adds the ones that come
from design choices a contributor is likely to meet, and the questions the code leaves open.

## Limitations of the current design

  - **Fields are scalar.** The kernel slots hold one value per field, so a vector-valued
    interpolation (an edge element, say) does not fit the kernels. A frequency-domain Maxwell
    solver on Nédélec elements is proposed in pull request
    [#74](https://github.com/SciML/FiniteElementMethod.jl/pull/74) as a separate entry point
    assembled directly with Ferrite, outside the `PDESystem` front end.
  - **The strong-form vocabulary is PDEBase's.** An operator PDEBase's analysis does not accept is
    rejected; pull request [#94](https://github.com/SciML/FiniteElementMethod.jl/pull/94)
    proposes accepting the Symbolics vector-calculus operators.
  - **Device assembly copies the operators back to the host.** `backend` assembles `M`, `K`
    and `F` on a KernelAbstractions backend; the DAE or nonlinear solve stays on the host.
    Facet terms, nonlinear terms, time-dependent sources, `SUPG` and `dirichlet = :eliminate`
    are refused with a backend. CUDA, AMDGPU, oneAPI and Metal are untested in this repository.
  - **Gmsh meshes go through `FerriteGmsh.togrid`**, which the user calls. Issue
    [#50](https://github.com/SciML/FiniteElementMethod.jl/issues/50) asks for Gmsh import
    without that step, and pull request
    [#98](https://github.com/SciML/FiniteElementMethod.jl/pull/98) proposes a `gmsh_domain`
    function in the FerriteGmsh extension.

## Open design questions

  - **Moving the front end onto PDEBase's `symbolic_discretize`.** The header of
    `src/frontend.jl` records the intent to drive the stages through PDEBase's hooks once the
    numeric path builds its system through `generate_system`. Until then `_lower` calls the
    PDEBase stages itself.
  - **The role of the `System`.** Its equations serve symbolic indexing and its parameters hold
    the operators (see [Design overview](@ref)); the residual is a hand-written closure, and
    `codegen = :mtk` is reserved but raises. Whether a residual generated from the equations
    should replace the closure is open.
  - **Reassembly on parameter change.** A changed `PDESystem` parameter is rejected, so a
    parameter sweep calls `discretize` for every value. [`LinearCache`](@ref) and
    [`update!`](@ref) are a building block for reassembling only the operators that depend on
    the parameter.
  - **The nonlinear Jacobian pattern.** The Jacobian of `N` has the full sparsity pattern of `K`,
    so it cannot show which blocks are zero. `_index2` in `src/frontend.jl` therefore asks the
    weak form which equations have a nonlinear term in their own field.
  - **Unused building blocks.** [`emit_strong`](@ref) (the strong residual for collocation) and
    [`LinearCache`](@ref) are tested and documented, but nothing on the `discretize` path calls
    them.
