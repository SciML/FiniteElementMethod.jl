# A surface mesh embedded in 3D: triangles with 3D node coordinates, paired as `(x, y, z) ∈ Ω`.
# The reference is a patch of the unit sphere, on which the coordinate function z is an eigenfunction of
# the Laplace-Beltrami operator: Δ_Γ z = -2z. The nodes lie on the sphere, so the error is the one of the
# piecewise-linear geometry and the P1 space, O(h²).
using Test
using FiniteElementMethod: FiniteElementMethod, rectangle_grid, check_facetsets
using Ferrite: Ferrite, Triangle, RefTriangle
using NonlinearSolveFirstOrder: NewtonRaphson

include(joinpath(@__DIR__, "..", "frontend.jl"))

@variables x y z u(..)
const Dx, Dy, Dz = Differential(x), Differential(y), Differential(z)

# The square [-1/2, 1/2]² lifted to the sphere along the direction (a, b, 1); its sides keep the facet set names.
function sphere_patch(n)
    flat = rectangle_grid(Triangle, (n, n); lo = (-0.5, -0.5), hi = (0.5, 0.5))
    nodes = map(flat.nodes) do node
        p = Ferrite.Vec{3}((node.x[1], node.x[2], 1.0))
        Ferrite.Node(p / sqrt(sum(abs2, p)))
    end
    return Ferrite.Grid(flat.cells, nodes; facetsets = flat.facetsets)
end

function sphere_problem(n, right_condition = Γ -> u(Γ) ~ z)
    Ω = MeshDomain(sphere_patch(n))
    left, right, bottom, top = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    eq = Dx(Dx(u(x, y, z))) + Dy(Dy(u(x, y, z))) + Dz(Dz(u(x, y, z))) ~ -2z
    bcs = [u(left) ~ z, right_condition(right), u(bottom) ~ z, u(top) ~ z]
    @named pdesys = PDESystem([eq], bcs, [(x, y, z) ∈ Ω], [x, y, z], [u(x, y, z)], [])
    return pdesys, FEMDiscretization(Ω; boundary_check = :error), right
end

function sphere_error(n)
    pdesys, disc, _ = sphere_problem(n)
    sol = solve(discretize(pdesys, disc), NewtonRaphson(); abstol = 1.0e-12)
    @test SciMLBase.successful_retcode(sol)
    return maximum(abs, sol[u(x, y, z)] .- sol[z])
end

@testset verbose = true "surface mesh embedded in 3D" begin
    @testset "Laplace-Beltrami on a spherical patch converges at rate 2" begin
        e1, e2 = sphere_error.((8, 16))
        @test e2 < 5.0e-3
        @test log2(e1 / e2) > 1.8
    end

    @testset "a facet set with interior facets is an ArgumentError" begin
        grid = sphere_patch(2)
        # Every facet, interior ones included.
        Ferrite.addfacetset!(grid, "inner", fi -> true; all = false)
        @test_throws ArgumentError check_facetsets(grid, [:inner])
    end

    @testset "boundary facet integrals are unsupported" begin
        err = ArgumentError("Neumann or Robin conditions requiring facet integration are not supported on surface meshes embedded in 3D")
        pdesys, disc, _ = sphere_problem(2, Γ -> NormalDerivative(Γ)(u(Γ)) ~ 1)
        @test_throws err discretize(pdesys, disc)
        pdesys, disc, _ = sphere_problem(2, Γ -> NormalDerivative(Γ)(u(Γ)) + u(Γ) ~ 1)
        @test_throws err FiniteElementMethod.operators(pdesys, disc)

        pdesys, disc, _ = sphere_problem(2, Γ -> NormalDerivative(Γ)(u(Γ)) ~ 0)
        sol = solve(discretize(pdesys, disc), NewtonRaphson(); abstol = 1.0e-12)
        @test SciMLBase.successful_retcode(sol)
    end

    @testset "normal_flux is unsupported" begin
        pdesys, disc, right = sphere_problem(2)
        sol = solve(discretize(pdesys, disc), NewtonRaphson(); abstol = 1.0e-12)
        @test_throws ArgumentError("normal_flux is not supported on surface meshes embedded in 3D") normal_flux(sol, u(x, y, z), right)
    end
end
