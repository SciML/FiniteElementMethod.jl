# Limitations and open questions

```@meta
CurrentModule = FiniteElementMethod
```

The user-facing restrictions are listed on the [Boundary conditions and limitations](@ref) page
and in `PDEBase.supported_conditions`. This page lists the ones that come from design choices a
contributor is likely to meet, and the questions the code leaves open.

## Limitations of the current design

  - **Parameters are fixed at assembly.** The operators are assembled at the parameter values of
    the `PDESystem`, and a `remake` with other values raises instead of reassembling. A new
    value needs a new `discretize`. [`LinearCache`](@ref) and [`update!`](@ref) implement
    selective reassembly of the linear operators, but the `discretize` path does not use them.
  - **Coefficients of `M` and `K` cannot depend on time.** `_check_terms` rejects a `:mass` or
    `:bilinear` term that contains the time, in the volume or on a boundary piece (a Robin
    coefficient such as `(1 + t)`). Time may appear in `:source` terms (volume sources and
    Neumann or Robin data), which are reassembled at every load evaluation, in `:nonlinear` terms
    (such as `(1 + t) u³`), whose kernels are evaluated at the current time with every residual
    and Jacobian, and in Dirichlet data.
  - **Fields are scalar.** The kernel slots hold one value per field, so a vector-valued
    interpolation (an edge element, say) does not fit the kernels. A frequency-domain Maxwell
    solver on Nédélec elements is proposed in pull request
    [#74](https://github.com/SciML/FiniteElementMethod.jl/pull/74) as a separate entry point
    assembled directly with Ferrite, outside the `PDESystem` front end.
  - **One cell type per mesh**, checked in the `PDEBase.interface_errors` method.
  - **SUPG stabilises linear terms only**, and its `τ` and `b` cannot name parameters, because
    they are compiled as functions of the coordinates, time and element size.
  - **`dirichlet = :eliminate` needs Dirichlet data constant in time** and does not support
    periodic conditions.
  - **`operators` covers the linear, time-independent case only**: it raises for nonlinear
    terms, time-dependent sources and time-dependent Dirichlet data.
  - **The steady path has no symbolic system**, so `symbolic_discretize` raises for a steady
    `FEMDiscretization`.
  - **No interface conditions.** Fields can live on regions (cell sets), but there is no syntax
    for a condition on an interface between regions.
  - **The strong-form vocabulary is PDEBase's.** An operator PDEBase's analysis does not accept is
    rejected; pull request [#94](https://github.com/SciML/FiniteElementMethod.jl/pull/94)
    proposes accepting the Symbolics vector-calculus operators.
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
  - **The role of the `System`.** The `System` of [`fem_system`](@ref) is used for symbolic
    indexing only; the residual is a hand-written closure, and `codegen = :mtk` is reserved but
    raises. Whether a residual generated from it should replace the closure is open.
  - **Reassembly on parameter change.** A changed parameter is rejected rather than solved with
    stale operators, so a parameter sweep calls `discretize` for every value; `LinearCache` is a
    building block for reassembling only the operators that depend on the parameter.
  - **The nonlinear Jacobian pattern.** The Jacobian of `N` has the full sparsity pattern of `K`,
    so it cannot show which blocks are zero. `_index2` in `src/frontend.jl` therefore asks the
    weak form which equations have a nonlinear term in their own field.
  - **Unused building blocks.** [`emit_strong`](@ref) (the strong residual for collocation) and
    [`LinearCache`](@ref) are tested and documented, but nothing on the `discretize` path calls
    them.
