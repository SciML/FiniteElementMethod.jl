# The package extension that precompiles a first solve loads with OrdinaryDiffEqBDF, and its workload solves.
using FiniteElementMethod
using OrdinaryDiffEqBDF
using SciMLBase: successful_retcode
using Test

@testset "OrdinaryDiffEqBDF extension precompile workload" begin
    ext = Base.get_extension(FiniteElementMethod, :FiniteElementMethodOrdinaryDiffEqBDFExt)
    @test ext !== nothing
    @testset "nonlinear = $nonlinear" for nonlinear in (false, true)
        @test successful_retcode(ext.workload_solve(; nonlinear))
    end
end
