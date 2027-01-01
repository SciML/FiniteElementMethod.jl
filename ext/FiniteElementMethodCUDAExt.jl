module FiniteElementMethodCUDAExt

# The CUDA specifics of device assembly; the assembly itself is backend-neutral, in FiniteElementMethodKAExt.
using FiniteElementMethod: FiniteElementMethod as FEM
using CUDA: CUDABackend
using CUDA.CUSPARSE: CuSparseMatrixCSC
using SparseArrays: SparseMatrixCSC

FEM.device_matrix_type(::CUDABackend, Tv, Ti) = CuSparseMatrixCSC{Tv, Ti}
FEM.supports_float64(::CUDABackend) = true

function FEM.device_matrix(::Type{<:CuSparseMatrixCSC}, backend, A)
    return CuSparseMatrixCSC(SparseMatrixCSC(A))
end

end # module
