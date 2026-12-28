# Lumped ports on a parallel-plate line

This tutorial computes the scattering and impedance matrices of a 20 mm length of parallel-plate line with a
[`LumpedPort`](@ref) across each end. The plates are the PEC faces, and the open sides carry the natural
(magnetic-wall) condition, so the line carries an exact TEM wave. Each port is a sheet whose `direction` runs
from one plate to the other. The [lumped-port reference](maxwell.md#Lumped-ports) gives the formulas and limits.

```julia
using FiniteElementMethod, Ferrite
# A parallel-plate line (PEC plates at y = 0 and y = 5 mm, open sides) with a 50 Ω port at each end.
grid = generate_grid(Tetrahedron, (2, 2, 20), Vec(0.0, 0.0, 0.0), Vec(10.0, 5.0, 20.0))
ports = [LumpedPort("bottom"; direction = (0, 1, 0)), LumpedPort("top"; direction = (0, 1, 0))]
model = MaxwellModel(grid; pec = ["front", "back"], ports, length_scale = 1.0e-3)
S = solve_sweep(model, [2π * 3.0e9]).S[:, :, 1]  # S11 ≈ 0.846 + 0.136i, S21 ≈ 0.082 - 0.508i
Z = FiniteElementMethod.z_parameters(model, S)
```
