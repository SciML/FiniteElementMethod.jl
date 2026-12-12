# MaxwellGPU

Tests of `CuDSSSolver`, the cuDSS GPU solver of `solve_sweep` (the `FiniteElementMethodCUDSSExt` extension). The
group has its own environment (CUDA, CUDSS, JET) and is not part of `All`. In CI it runs on the self-hosted `gpu`
runner declared for it in `test/test_groups.toml`.

To run it by hand on a machine with an NVIDIA GPU and a working CUDA driver, from the repository root:

```sh
GROUP=MaxwellGPU julia --project=. -e 'using Pkg; Pkg.test()'
```

Without a functional CUDA device (`CUDA.functional() == false`) the group only checks that the extension loads
and infers (JET), and the WR-90 sweep against UMFPACK is reported as skipped (one `Broken` test). On a CUDA
machine that comparison sweeps 9, 10, 11 and again 9 GHz, so that the first frequency is solved once more after
refactorisations for others, and checks `S` and each port's field at every frequency.
