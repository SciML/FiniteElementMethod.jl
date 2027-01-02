"""
    FiniteElementMethod

A SciML discretizer that takes a ModelingToolkit `PDESystem` in strong form on a mesh,
derives the Galerkin weak form, assembles it with Ferrite and lowers it to a `DAEProblem`.

The entry point is `FEMDiscretization`; `discretize(pdesys, disc)` lowers a `PDESystem`.
"""
module FiniteElementMethod

using ADTypes: AutoForwardDiff
using DiffEqBase: BrownFullBasicInit
using DomainSets: DomainSets
using Ferrite: Ferrite, Lagrange, RefLine, RefTriangle, RefQuadrilateral, RefTetrahedron, RefHexahedron
using ForwardDiff: ForwardDiff
using LinearAlgebra: I, dot, mul!, norm
using ModelingToolkit: ModelingToolkit, @parameters, @variables, Differential, MTKParameters,
    ProblemTypeCtx, System, complete, getmetadata
import NonlinearSolveFirstOrder
using NonlinearSolveFirstOrder: NewtonRaphson
using PDEBase: PDEBase
using PrecompileTools: PrecompileTools
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions
using SciMLBase: SciMLBase, DAEFunction, DAEProblem
using SciMLBase.SymbolicIndexingInterface: SymbolicIndexingInterface, getp, parameter_index, setp, variable_index
using SparseArrays: SparseMatrixCSC, findnz, nonzeros, nzrange, rowvals, sparse
using SymbolicUtils: SymbolicUtils
using Symbolics: Symbolics, Equation, Num, @register_array_symbolic, substitute, unwrap

# Generated kernels are RuntimeGeneratedFunctions owned by this module, so they can be built in a precompile workload.
RuntimeGeneratedFunctions.init(@__MODULE__)

include("numeric_dae.jl")

include("mesh.jl")
include("periodic.jl")
include("space.jl")
include("solution.jl")
include("weakform.jl")
include("kernels.jl")
include("assembly.jl")
include("operators.jl")
export FieldInfo, FEMMetadata, piece_nodes, normal_flux, write_vtk, facet_dofs, dof_coordinates, cell_dofs
# Re-exported so that the user API of a FEM model needs no `using PDEBase, Ferrite`.
export Lagrange, RefLine, RefTriangle, RefQuadrilateral, RefTetrahedron, RefHexahedron

using PDEBase: StrongForm, MeshDomain, Region, boundarypiece, boundarypieces, NormalDerivative
using PDEBase.StrongForm: Weighted
include("discretization.jl")
include("vector_ops.jl")
include("frontend.jl")
_is_normal_derivative(op) = op isa NormalDerivative

"""
    facet_normal(Γ)

The outward unit normal of the boundary piece `Γ`, as a vector of symbolic components, one
per mesh coordinate of the `(x, y) ∈ Ω` pairing.

Use it to write a natural condition whose flux mixes derivative directions, such as an
anisotropic flux `K ∇u` or an elasticity traction `σ n`:

```
n = facet_normal(Γ)
n[1] * (2 * Dx(u(t, Γ)) + Dy(u(t, Γ))) + n[2] * (Dx(u(t, Γ)) + 2 * Dy(u(t, Γ))) ~ h
```

A Cartesian derivative of a trace on a mesh piece is accepted only in a condition that also
contains `facet_normal` of that piece. `NormalDerivative` remains the geometric
normal derivative `n · ∇u`. The name is `facet_normal` rather than `normal` so that a model
can also `using DomainSets`, which exports its own `normal`.
"""
facet_normal(Γ) = PDEBase.normal(Γ)

export FEMDiscretization, Galerkin, SUPG, add_boundary_pieces!, ferrite_grid
export MeshDomain, Region, boundarypiece, boundarypieces, NormalDerivative, facet_normal
# The integration-by-parts policy `ibp = Dict(eq => Weighted(w))` of `FEMDiscretization`.
export Weighted

include("precompile.jl")

end # module
