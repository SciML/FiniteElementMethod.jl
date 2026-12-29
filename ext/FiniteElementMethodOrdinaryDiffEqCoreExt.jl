module FiniteElementMethodOrdinaryDiffEqCoreExt

using FiniteElementMethod: FiniteElementMethod
using OrdinaryDiffEqCore: OrdinaryDiffEqCore

function FiniteElementMethod._interpolation_buffer(interp::OrdinaryDiffEqCore.InterpolationData, ::Type{T}) where {T}
    interp.dense && return nothing
    interp.ts isa AbstractVector{T} && interp.timeseries isa Vector{Vector{T}} || return nothing
    return similar(first(interp.timeseries))
end

end
