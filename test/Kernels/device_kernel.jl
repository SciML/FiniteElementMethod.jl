# Without the KernelAbstractions extension, `device_kernel` says what to load. The device pass itself is tested in
# test/GPU/devicepass.jl, where the extension is loaded.
using FiniteElementMethod, Test

@testset "device_kernel without the KernelAbstractions extension raises what to load" begin
    @test Base.get_extension(FiniteElementMethod, :FiniteElementMethodKAExt) === nothing
    @test_throws "device kernels need the KernelAbstractions extension of FiniteElementMethod; load KernelAbstractions, Adapt, GPUArrays and GPUArraysCore" FiniteElementMethod.device_kernel(:(x + 1), Float64)
end
