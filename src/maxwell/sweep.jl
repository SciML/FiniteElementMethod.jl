# Frequency sweep of the port scattering matrix of a MaxwellModel: one operator matrix recombined per
# frequency, one factorisation per frequency for all port excitations.

"""
    umfpack_solver(A, B, cache) -> (X, cache)

The default linear solver of [`solve_sweep`](@ref): an UMFPACK LU factorisation of `A`, reusing the symbolic
analysis of the previous frequency (`cache`, `nothing` on the first call) since the pattern never changes,
applied to all columns of `B`. A replacement solver has the same signature.
"""
function umfpack_solver(A, B, cache)
    F = cache === nothing ? lu(A) : lu!(cache, A)
    return F \ B, F
end

"""
    MaxwellSweep

The result of [`solve_sweep`](@ref): `omegas`, the scattering matrices `S[:, :, k]` at `omegas[k]`
(`S[i, j, k]` is the wave leaving port `i` for a unit wave incident on port `j`: a power wave for a lumped port
and a propagating wave port, a generalized traveling-wave coefficient for a wave port below cutoff) and `fields`, either
`nothing` or, per frequency, the matrix whose column `j` is the edge-dof vector with port `j` driven (wrap it
with `MaxwellSolution(model, omegas[k], fields[k][:, j])`).

With `fields`, `operator` records the [`MaxwellTerm`](@ref)s of the model that [`solve_sweep`](@ref) solved, so that
[`s_parameter_sensitivities`](@ref) can refuse the fields of another model or of an operator changed since; a sweep
without fields, or constructed from `omegas`, `S` and `fields` alone, has `nothing` there and cannot be reused.
"""
struct MaxwellSweep
    omegas::Vector{Float64}
    S::Array{ComplexF64, 3}
    fields::Union{Nothing, Vector{Matrix{ComplexF64}}}
    operator::Union{Nothing, Vector{MaxwellTerm}}
end
MaxwellSweep(omegas, S, fields) = MaxwellSweep(omegas, S, fields, nothing)

"""
    solve_sweep(model::MaxwellModel, omegas; fields = false, solver = umfpack_solver)

The scattering matrix of the [`WavePort`](@ref)s and [`LumpedPort`](@ref)s of `model` at each angular frequency in `omegas` (rad/s),
as a [`MaxwellSweep`](@ref). Each frequency recombines the nonzero values of one operator matrix with
[`maxwell_operator!`](@ref), applies the PEC constraints, and solves for all port excitations at once with
`solver(A, B, cache)` (see [`FiniteElementMethod.umfpack_solver`](@ref)), which may keep its factorisation
between frequencies in `cache`. `fields = true` keeps the solutions (`ndofs × nports` complex values per
frequency). An empty `omegas` gives an empty sweep. Frequencies must be real and are rounded to `Float64`
before solving. Every frequency must be finite and positive, for either kind of port: a zero (no static formulation
of the ports), negative or nonfinite one is an `ArgumentError`, thrown before any solve.
"""
function solve_sweep(model::MaxwellModel, omegas; fields::Bool = false, solver = umfpack_solver)
    isempty(model.ports) && throw(ArgumentError("the model has no ports"))
    # Solve at the Float64 values the sweep records, which its cutoff check and sensitivities then see too.
    omegas = Float64[_real_frequency(_frequency(ω)) for ω in vec(collect(omegas))]
    bad = findfirst(ω -> !(isfinite(ω) && ω > 0), omegas)
    if bad !== nothing
        ω = omegas[bad]
        throw(
            ArgumentError(
                iszero(ω) ? "a port sweep has no static (ω = 0) scattering formulation; use a positive frequency" :
                    lazy"ports need finite positive frequencies, got ω = $ω"
            )
        )
    end
    np = length(model.ports)
    S = zeros(ComplexF64, np, np, length(omegas))
    kept = fields ? Matrix{ComplexF64}[] : nothing
    # Each model has its own blocks, so the terms identify the model as well as its operator.
    operator = fields ? copy(model.terms) : nothing
    isempty(omegas) && return MaxwellSweep(omegas, S, kept, operator)
    A = maxwell_operator(model, first(omegas))
    prescribed = model.ch.prescribed_dofs
    cache = nothing
    for (k, ω) in pairs(omegas)
        maxwell_operator!(A, model, ω)
        _apply_pec!(A, ComplexF64[], model)
        B = port_excitations(model, ω)
        B[prescribed, :] .= 0  # the PEC constraints are homogeneous
        U, cache = solver(A, B, cache)
        S[:, :, k] .= s_parameters(model, ω, U)
        fields && push!(kept, copy(U))
    end
    return MaxwellSweep(omegas, S, kept, operator)
end
