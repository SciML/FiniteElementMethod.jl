module FiniteElementMethodOrdinaryDiffEqCoreExt

using OrdinaryDiffEqCore: OrdinaryDiffEqCore

interpolation_buffer(interp, ::Type) = nothing

function interpolation_buffer(interp::OrdinaryDiffEqCore.InterpolationData, ::Type{T}) where {T}
    interp.dense && return nothing
    interp.ts isa AbstractVector{T} && interp.timeseries isa Vector{Vector{T}} || return nothing
    return similar(first(interp.timeseries))
end

end
