# `LinearSolveSolver` on the host against the default UMFPACK sweep. The GPU solve is in test/MaxwellGPU.
using FiniteElementMethod, Ferrite, SparseArrays, LinearAlgebra, Test
using LinearSolve: LUFactorization, UMFPACKFactorization, KLUFactorization

include(joinpath(@__DIR__, "..", "shared", "wr90.jl"))

model = wr90(3.0, 30.0)
ωs = 2π .* [9.0e9, 10.0e9, 11.0e9, 9.0e9]  # back to the first frequency after refactorising for others
reference = solve_sweep(model, ωs; fields = true)

function agrees(sweep)
    @test sweep.S ≈ reference.S rtol = 1.0e-8
    for k in eachindex(ωs), port in axes(reference.fields[k], 2)
        @test sweep.fields[k][:, port] ≈ reference.fields[k][:, port] rtol = 1.0e-8
    end
    return
end

@testset "LinearSolveSolver sweep equals UMFPACK: $alg" for alg in (
        nothing, UMFPACKFactorization(), KLUFactorization(), LUFactorization(),
        LUFactorization(residualsafety = true),
    )
    agrees(solve_sweep(model, ωs; fields = true, solver = LinearSolveSolver(alg)))
end

# As on a device, `matrix` returns a new array at every frequency with the same pattern.
@testset "one cache and one symbolic analysis per sweep" begin
    converted = Ref(0)
    solver = LinearSolveSolver(UMFPACKFactorization(); matrix = A -> (converted[] += 1; copy(A)), rhs = copy)
    caches, analyses = Any[], Any[]
    function recording(A, B, cache)
        X, cache = solver(A, B, cache)
        push!(caches, cache)
        push!(analyses, cache.cacheval.symbolic)
        return X, cache
    end
    agrees(solve_sweep(model, ωs; fields = true, solver = recording))
    @test converted[] == length(ωs)
    @test all(c -> c === first(caches), caches)
    @test all(s -> s === first(analyses), analyses)
end

@testset "a failed solve is an error" begin
    singular = sparse([1, 2], [1, 1], ComplexF64[1, 1], 2, 2)
    @test_throws "return code" LinearSolveSolver(UMFPACKFactorization())(singular, ones(ComplexF64, 2, 1), nothing)
end
