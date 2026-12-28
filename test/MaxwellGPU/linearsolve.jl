# `LinearSolveSolver` on an NVIDIA GPU (cuDSS) against UMFPACK on the WR-90 sweep. Without a functional CUDA device
# only the loading of LinearSolve's GPU extensions is checked.
using FiniteElementMethod, Ferrite, SparseArrays, LinearAlgebra, Test
using CUDA, CUDSS, LinearSolve
using CUDA.cuSPARSE: CuSparseMatrixCSR

include(joinpath(@__DIR__, "..", "shared", "wr90.jl"))

@testset "LinearSolve's GPU extensions load" begin
    @test Base.get_extension(LinearSolve, :LinearSolveCUDAExt) !== nothing
    @test Base.get_extension(LinearSolve, :LinearSolveCUDSSExt) !== nothing
end

# GitHub Actions (self-hosted runners included) sets GITHUB_ACTIONS; there a dead CUDA must fail, not skip.
if get(ENV, "GITHUB_ACTIONS", "") == "true"
    @testset "CUDA is functional on the CI GPU runner" begin
        @test CUDA.functional()
    end
end

if CUDA.functional()
    @testset "cuDSS sweep equals UMFPACK" begin
        model = wr90(3.0, 30.0)
        ωs = 2π .* [9.0e9, 10.0e9, 11.0e9, 9.0e9]  # back to the first frequency after refactorising for others
        cpu = solve_sweep(model, ωs; fields = true)
        cudss_solver = LinearSolveSolver(LUFactorization(); matrix = CuSparseMatrixCSR, rhs = CuArray)
        caches, factors = Any[], Any[]
        function recording(A, B, cache)
            X, cache = cudss_solver(A, B, cache)
            push!(caches, cache)
            push!(factors, cache.cacheval)
            return X, cache
        end
        gpu = solve_sweep(model, ωs; fields = true, solver = recording)
        @test all(c -> c === first(caches), caches)
        @test all(f -> f === first(factors), factors)  # refactorised, not analysed again
        for k in eachindex(ωs)
            @test gpu.S[:, :, k] ≈ cpu.S[:, :, k] rtol = 1.0e-8
            for port in axes(cpu.fields[k], 2)
                @test gpu.fields[k][:, port] ≈ cpu.fields[k][:, port] rtol = 1.0e-8
            end
        end
    end
else
    @info "CUDA is not functional here; the cuDSS solve against UMFPACK is skipped"
    @test_skip "cuDSS sweep equals UMFPACK"
end
