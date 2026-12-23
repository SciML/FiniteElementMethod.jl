# A `solve_sweep` solver that goes through LinearSolve.jl, on the host or with the arrays moved to a device.

"""
    LinearSolveSolver(alg = nothing; matrix = identity, rhs = identity)

A [`solve_sweep`](@ref) solver that solves with [LinearSolve.jl](https://docs.sciml.ai/LinearSolve/stable/) and
the algorithm `alg` (`nothing` for the LinearSolve default). `matrix` converts the assembled `SparseMatrixCSC`
and `rhs` the dense port excitations to the arrays `alg` works on; the solution is returned to the host.

The first frequency initialises a LinearSolve cache and every later one assigns the new `A` and `b` to it, so a
sparse LU algorithm reuses its symbolic analysis while the pattern stays the same. A solve whose return code is
not successful is an error.

To factorise on an NVIDIA GPU with cuDSS:

```julia
using CUDA, CUDSS, LinearSolve
using CUDA.cuSPARSE: CuSparseMatrixCSR
solver = LinearSolveSolver(LUFactorization(); matrix = CuSparseMatrixCSR, rhs = CuArray)
```
"""
struct LinearSolveSolver{A, M, R}
    alg::A
    matrix::M
    rhs::R
end

function LinearSolveSolver(alg = nothing; matrix = identity, rhs = identity)
    return LinearSolveSolver(alg, matrix, rhs)
end

function (s::LinearSolveSolver)(A, B, cache)
    M, R = s.matrix(A), s.rhs(B)
    if cache === nothing
        cache = SciMLBase.init(SciMLBase.LinearProblem(M, R), s.alg)
    else
        cache.A = M
        cache.b = R
    end
    sol = SciMLBase.solve!(cache)
    SciMLBase.successful_retcode(sol) ||
        error("LinearSolveSolver: the linear solve failed with return code $(sol.retcode)")
    return Array(sol.u), cache
end
