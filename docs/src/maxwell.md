# Frequency-domain Maxwell

`MaxwellModel` is a separate entry point from the `PDESystem` front end: it assembles the time-harmonic
electric-field equation directly with Ferrite, using lowest-order Nédélec edge elements
(`Nedelec{RefTetrahedron, 1}`) on a tetrahedral mesh. With fields varying as `exp(+iωt)`, it solves

```math
\nabla \times \left(\mu_r^{-1} \nabla \times \mathbf{E}\right) + i\omega\mu_0\sigma\mathbf{E}
- \omega^2\mu_0\varepsilon_0\varepsilon_r\mathbf{E} = -i\omega\mu_0\mathbf{J},
```

with `n × E = 0` on the perfectly conducting (PEC) facet sets. Materials are assigned per cell set, as
`FerriteGmsh.togrid` produces them from Gmsh physical groups; unnamed cells are vacuum. A passive lossy
dielectric has `εr = ε' - iε''` with `ε'' ≥ 0`.

```julia
using FiniteElementMethod, Ferrite
grid = generate_grid(Tetrahedron, (8, 8, 8), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0))
addcellset!(grid, "substrate", x -> x[3] <= 0.25)
model = MaxwellModel(
    grid; materials = Dict("substrate" => MaxwellMaterial(; eps_r = 4.4 - 0.08im)),
    pec = ["left", "right", "bottom", "top", "front", "back"], length_scale = 1.0e-2,  # mesh in cm
)
sol = solve_driven(model, 2π * 5.0e9, x -> [0.0, 0.0, exp(-sum(abs2, x .- 0.5) / 0.01)])
field_values(sol, [Vec(0.5, 0.5, 0.5)]).E
```

The system matrix is a sum of real sparse blocks on one sparsity pattern, each with a complex coefficient
that is a function of `ω`, so a frequency sweep only recombines nonzero values with
[`maxwell_operator!`](@ref), and further terms (boundary conditions, ports) are added as blocks with
`FiniteElementMethod.add_term!`.

## Wave ports, absorbing boundaries and frequency sweeps

Rectangular-waveguide ports and first-order absorbing boundaries are model keywords. A [`WavePort`](@ref)
on a planar boundary facet set launches and absorbs the TE10 mode of the rectangle it spans; `a_direction`
names the broad wall. Wave port and absorbing facet sets must lie on the exterior boundary. Facet sets in `absorbing` get the first-order Silver-Müller condition
`n × (μr⁻¹ ∇ × E) = -i k0 sqrt(εc/μr) n × (n × E)` (`εc = εr - iσ/(ωε0)` of the adjacent material), exact for a plane wave at normal incidence (a TE10 wave
reflects `Γ = (β - k0)/(β + k0)` from it). [`solve_sweep`](@ref) returns the scattering matrix at each
angular frequency; it keeps one operator matrix and one factorisation pattern, and solves every port's
excitation from a single factorisation per frequency. The linear solver is the `solver` keyword (see
[`FiniteElementMethod.umfpack_solver`](@ref)).

```julia
using FiniteElementMethod, Ferrite
# A 50 mm section of WR-90 (22.86 mm × 10.16 mm), mesh in millimetres.
grid = generate_grid(Tetrahedron, (16, 7, 34), Vec(0.0, 0.0, 0.0), Vec(22.86, 10.16, 50.0))
ports = [WavePort("bottom"; a_direction = (1, 0, 0)), WavePort("top"; a_direction = (1, 0, 0))]
model = MaxwellModel(grid; pec = ["left", "right", "front", "back"], ports, length_scale = 1.0e-3)
sweep = solve_sweep(model, 2π .* (8.0e9:0.5e9:12.0e9))
sweep.S[2, 1, 5]  # S21 at 10 GHz: |S21| ≈ 1, angle ≈ -93.3°
```

`Sᵢⱼ` is referred to the port faces, or to planes `deembed` mesh units inside them. Ports on different guides
are normalised through the TE10 wave impedance `ωμ0μr/β`. For a propagating port these are power waves. Below cutoff
the propagation constant is `β = -iα`, the evanescent branch, which carries no real axial power: the coefficients
are then generalized traveling-wave coefficients with the same normalisation, still supported, but without an
individual incident or outgoing power, and `S` is not power conserving.

A wave port is a single-mode TE10 termination: its admittance acts on the TE10 amplitude of the trace only (a rank-one
term that couples all the dofs of the port face), and the evanescent higher modes see the natural (magnetic-wall)
boundary at the port plane, so they are reflected, not absorbed, and a lossless single-mode structure with no
`absorbing` boundary conserves power. Keep about one decay length `1 / sqrt(kc² - k²)` of the first evanescent mode
(`kc = 2π/a` for TE20, `π/b` for TE01) of uniform lead between a discontinuity and the port, otherwise `S` depends on the
lead length. Wave ports need positive frequencies; a zero or negative `ω` is rejected, since a real system has
`S(-ω) = conj(S(ω))`.

A wave port must lie in an ordinary passive material: a complex `eps_r`, a nonzero conductivity, a non-positive `eps_r`
or a non-positive `mu_r` at a port is rejected, because the power-wave normalisation above holds for a real wave
impedance and the outward power of the TE10 mode is `Re(β/μr) > 0` only for positive `μr` and `εr`. Put loss behind the port, not in its face, and a
facet cannot belong to two ports, to both a port and an `absorbing` set, or to both `pec` and an `absorbing` set.

## Lumped ports

A [`LumpedPort`](@ref) is a rectangular facet sheet bridging a gap between two conductors, of length `l`
along `direction` and width `w` across it, on the boundary or inside the mesh. It carries a uniform sheet
current `I/w` along `direction`; its voltage is the sheet average of the line integral of `E` across the gap,
`V = (1/w) ∮ E⋅l̂ dS`. Every port is loaded by its reference impedance `Z0`, which adds
`iωμ0 L/(w² Z0) g gᵀ` (`gᵢ = ∮ l̂⋅Nᵢ dS`) to the operator, and the driven port adds a 1 A current source in
parallel, so `Sᵢⱼ = 2Vᵢ/sqrt(Z0ᵢZ0ⱼ) - δᵢⱼ`. Because the load, the source and the voltage use the same `g`,
these circuit identities hold exactly for the discrete system. PEC conductors may meet the sheet along its
edges, but no facet of the sheet may be in `pec`, which would short the gap.
A lossless structure with no `absorbing` boundary
gives a unitary `S` when every port is a lumped port or a propagating wave port.
`Z0` must be finite and positive. Sweeps, [`FiniteElementMethod.port_excitations`](@ref) and
[`FiniteElementMethod.s_parameters`](@ref) need finite positive frequencies for every port: `εr = ε' - iε''` with
`ε'' ≥ 0` describes a passive material for `ω > 0` only, and a real system has `S(-ω) = conj(S(ω))`.
Wave and lumped ports can share one model and one sweep; lumped ports and propagating wave ports are
normalised to power waves.

The [parallel-plate tutorial](maxwell_parallel_plates.md) works through a two-port line.

The port couples all its edge dofs to each other, which widens the sparsity pattern, so keep the sheet a
few elements across.

## Far field, radiated power and directivity

[`far_field`](@ref) transforms the solution on a closed facet set inside the mesh, the Huygens surface, into
the far field: Love's equivalent currents `J = n × H` and `M = -n × E` on its outward normal radiate into
vacuum, and with `exp(+iωt)` the result is the pair `E_θ, E_φ` of `r e^{ikr} E` as `r → ∞`. The surface must
enclose every source, port and conductor, lie in vacuum, touch no PEC facet and be a single closed surface
star-shaped about its `center` (default: its centroid), which decides the outward side; a sphere or box
between the antenna and an absorbing boundary is the usual choice, and Gmsh physical groups name it. `H = (i/ωμ0) ∇ × E` is averaged
over the cells on both sides of each facet. [`radiated_power`](@ref) integrates the Poynting flux through the
surface (`method = :flux`) or the radiation intensity over the sphere (`method = :far_field`), and
[`directivity`](@ref) is `4πU/P` with the far-field power, so it does not depend on the overall amplitude.
For electrically large apertures or narrow lobes, increase `ntheta` and `nphi` until the integrated radiation
power converges.

The far field contains only the outgoing wave, while the flux and the port impedance also feel the wave the
first-order absorbing sphere reflects back, about `1/(kR)²` in amplitude for a dipole field at radius `R`
(5 % at `R = 0.75λ`): directivity and pattern are accurate on coarse meshes, the impedance needs the boundary
a wavelength or more away.

```julia
using FiniteElementMethod, Ferrite
# `grid` from Gmsh (FerriteGmsh.togrid) with facet sets "outer", "huygens", "strip" and "gap" (in metres).
model = MaxwellModel(grid; pec = ["strip"], absorbing = ["outer"], ports = [LumpedPort("gap"; direction = (0, 0, 1))])
sweep = solve_sweep(model, [2π * 3.0e8]; fields = true)
Zin = only(FiniteElementMethod.z_parameters(model, sweep.S[:, :, 1]))
sol = MaxwellSolution(model, 2π * 3.0e8, sweep.fields[1][:, 1])
θs = range(0, π; length = 91)
ff = far_field(sol, "huygens", [Vec(sin(θ), 0.0, cos(θ)) for θ in θs])  # E-plane cut
D = directivity(sol, "huygens", [Vec(1.0, 0.0, 0.0)])
```

`examples/dipole` builds this model for a strip dipole (Gmsh OCC: an absorbing sphere, a Huygens sphere and a
zero-thickness strip with a centre gap, graded towards the strip) and finds its resonance, impedance,
directivity and beamwidth; `test/Maxwell/dipole.jl` runs a coarse version, and the full-size one with
`FEM_MAXWELL_DIPOLE=1`. On the full mesh (1.4e5 edge dofs, a strip of equivalent radius 0.005λ, the absorbing
sphere at 1λ) the dipole resonates at a length of 0.456λ with `R = 69.6 Ω`; at resonance `D = 1.636`
(2.14 dBi, against 1.641 for the thin half-wave dipole), the half-power beamwidth is 78.5° (78.1°) and the
E-plane pattern is within 0.06 dB of `cos(π/2 cos θ)/sin θ` over 30°–150°. The resonant length is still
rising with refinement near the strip (0.437λ, 0.451λ, 0.456λ as the element size there halves).

## Resonant modes

[`maxwell_eigenmodes`](@ref) finds the modes nearest a target frequency by shift-invert Arnoldi, with the
PEC dofs eliminated and the `ω = 0` gradient null space of the edge elements projected out, so any target
works, including one below the lowest mode. It needs `using KrylovKit`. Models with wave ports or absorbing
boundaries are rejected. A lossy material gives complex
`ω`; the quality factor is `Q = Re(ω) / (2 Im(ω))`. Only ordinary passive materials are supported: `real(εr)` and `μr` must be positive (the gradient projection needs a definite mass form), otherwise an `ArgumentError` names the cell set. An air-filled 100 × 50 × 75 mm box has its TE101 mode
at 2.498 GHz:

```julia
using FiniteElementMethod, Ferrite, KrylovKit
grid = generate_grid(Tetrahedron, (12, 6, 9), Vec(0.0, 0.0, 0.0), Vec(100.0, 50.0, 75.0))
model = MaxwellModel(grid; pec = ["left", "right", "bottom", "top", "front", "back"], length_scale = 1.0e-3)
modes = maxwell_eigenmodes(model; nev = 4, target_frequency = 2.0e9)
modes.frequency, modes.Q                          # Hz; Q is Inf without loss
field_values(modes.modes[1], [Vec(50.0, 25.0, 37.5)]).E
```

```@docs
MaxwellModel
MaxwellMaterial
MaxwellTerm
maxwell_operator
maxwell_operator!
driven_problem
solve_driven
MaxwellSolution
field_values
maxwell_eigenmodes
FiniteElementMethod.maxwell_rhs
FiniteElementMethod.add_term!
WavePort
FiniteElementMethod.WavePortData
LumpedPort
FiniteElementMethod.LumpedPortData
FiniteElementMethod.port_voltage
FiniteElementMethod.port_current
FiniteElementMethod.z_parameters
solve_sweep
MaxwellSweep
FiniteElementMethod.umfpack_solver
FiniteElementMethod.tangential_mass
FiniteElementMethod.port_excitations
far_field
radiated_power
directivity
FiniteElementMethod.s_parameters
FiniteElementMethod.propagation_constant
FiniteElementMethod.cutoff_frequency
FiniteElementMethod.EPS0
FiniteElementMethod.MU0
FiniteElementMethod.C0
```

## Material sensitivities

[`s_parameter_sensitivities`](@ref) returns the derivatives of the S-parameters of a model with wave ports
only (a lumped port is an `ArgumentError`) with respect to
material parameters of named cell sets: `:eps_r` (the real part of `εr`), `:eps_r_imag` (its imaginary
part), `:mu_r` and `:sigma`, each shifting that parameter on every cell of the set. They are the exact
derivatives of the discrete S-parameters, by the discrete adjoint: the system matrix is complex symmetric,
so the adjoint field of port `i` is the forward field with port `i` driven, and the sensitivities cost no
linear solve beyond the sweep, only one sparse product per parameter and frequency. A parameter set may
touch an absorbing boundary (its `sqrt(εc/μr)` is differentiated) but not a wave port, whose mode is taken
in fixed material. A sweep passed back to `s_parameter_sensitivities` must come from the same model with an
unchanged operator, including any data its coefficient functions capture. The absorbing boundary's `sqrt(εc/μr)`
has no derivative at `εc = 0`, which is an `ArgumentError` for `:eps_r`, `:eps_r_imag` and `:sigma`; on its branch
cut (`εc/μr < 0`, lossless) the derivative is that of the lossy side.

```julia
grid = generate_grid(Tetrahedron, (12, 6, 15), Vec(0.0, 0.0, 0.0), Vec(22.86, 10.16, 30.0))
addcellset!(grid, "slab", x -> 10.0 - 1.0e-9 <= x[3] <= 20.0 + 1.0e-9; all = true)
ports = [WavePort(face; a_direction = (1, 0, 0), deembed = 10.0) for face in ("bottom", "top")]
model = MaxwellModel(grid; materials = Dict("slab" => MaxwellMaterial(; eps_r = 2.2)),
    pec = ["left", "right", "front", "back"], ports, length_scale = 1.0e-3)
sens = s_parameter_sensitivities(model, [2π * 10.0e9], [(:eps_r, "slab"), (:sigma, "slab")])
sens.dS[1, 1, 1, 1]  # dS11/dεr at 10 GHz
```

For a real objective such as `|S11|²`, the gradient is `2 Re(conj(S11) dS11/dp)`. Other real functionals
`J(u)` of the field take one adjoint solve with [`adjoint_gradient`](@ref), which also serves lumped and mixed
models: a parameter set may touch a lumped port, but not a wave port.

```@docs
s_parameter_sensitivities
MaxwellSensitivities
adjoint_gradient
```
