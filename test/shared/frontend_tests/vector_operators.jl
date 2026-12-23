# The vector-calculus operators of Symbolics (`Grad`, `Divergence`, `Curl`, `Laplacian`, written `grad = Grad(vars)`,
# `grad ⋅ u`, `grad × u`) in the strong form. Each case builds the equation both ways, with the operators and with the
# hand-expanded `Differential`s, and compares the assembled Galerkin operators, so the operators are accepted and give
# the same discrete system rather than merely a similar one.
using FiniteElementMethod, ModelingToolkit, DomainSets, NonlinearSolveFirstOrder, Test
using FiniteElementMethod: operators, lower_vector_ops
using Ferrite: generate_grid, Triangle, Tetrahedron, Vec
using LinearAlgebra: ⋅, ×, norm
using ModelingToolkit: t_nounits as t
using Symbolics: Symbolics, Grad, Divergence, Curl, Laplacian

@variables x y z u(..) v(..) w(..) p(..) E1(..) E2(..) E3(..)
Dt, Dx, Dy, Dz = Differential(t), Differential(x), Differential(y), Differential(z)

X = [x, y]
grad = Grad(X)
k(x_, y_) = 1 + x_ + y_^2

square(n = 3) = MeshDomain(generate_grid(Triangle, (n, n), Vec(0.0, 0.0), Vec(1.0, 1.0)))
sides(Ω) = boundarypiece.(Ω, (:left, :right, :bottom, :top))
field(dv) = Symbolics.operation(Symbolics.unwrap(dv))

# The steady system `eqs` with Dirichlet data `g` on every side, on P2 triangles.
function steady_system(eqs, dvs, g; n = 3, options...)
    Ω = square(n)
    bcs = [field(dv)(Γ) ~ g for dv in dvs for Γ in sides(Ω)]
    @named pdesys = PDESystem(eqs, bcs, [(x, y) ∈ Ω], [x, y], dvs, [])
    disc = FEMDiscretization(Ω; spaces = Dict(field(dv) => Lagrange{RefTriangle, 2}() for dv in dvs), options...)
    return pdesys, disc
end

steady_operators(args...; options...) = operators(steady_system(args...; options...)...)

function transient_operators(eq, ic)
    Ω = square()
    bcs = [[u(t, Γ) ~ 0 for Γ in sides(Ω)]; u(0, x, y) ~ ic]
    @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)], [])
    return operators(pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 2}())))
end

same_operators(a, b) = a.M ≈ b.M && a.K ≈ b.K && a.F ≈ b.F && a.u0 ≈ b.u0

@testset verbose = true "vector-calculus operators in the strong form" begin
    ut = u(t, x, y)
    f = sin(pi * x) * y

    @testset "$name heat equation matches the hand-expanded form" for (name, rhs) in (
            ("lazy ∇⋅(k ∇u)", grad ⋅ (k(x, y) * grad(ut)) + f),
            ("eager ∇⋅(k ∇u)", Grad{true}(X) ⋅ (k(x, y) * Grad{true}(X)(ut)) + f),
            ("lazy Laplacian{false}", Laplacian{false}(X)(ut) + f),
            ("eager Laplacian{true}", Laplacian{true}(X)(ut) + f),
            ("lazy ∇⋅∇", (grad ⋅ grad)(ut) + f),
        )
        divergence_form = occursin("k", name)
        hand = divergence_form ? Dt(ut) ~ Dx(k(x, y) * Dx(ut)) + Dy(k(x, y) * Dy(ut)) + f : Dt(ut) ~ Dx(Dx(ut)) + Dy(Dy(ut)) + f
        @test same_operators(transient_operators(Dt(ut) ~ rhs, x * y), transient_operators(hand, x * y))
    end

    @testset "lowering produces the Differential form and leaves other systems alone" begin
        lowered = only(lower_vector_ops([Dt(ut) ~ grad ⋅ (k(x, y) * grad(ut))]))
        @test isequal(lowered.rhs, Dx(k(x, y) * Dx(ut)) + Dy(k(x, y) * Dy(ut)))
        @test isequal(only(lower_vector_ops([0 ~ Laplacian(X)(ut)])).rhs, Dx(Dx(ut)) + Dy(Dy(ut)))
        Ω = square()
        plain = Dt(ut) ~ Dx(Dx(ut)) + Dy(Dy(ut))
        @named pdesys = PDESystem([plain], [u(0, x, y) ~ 0], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [ut], [])
        @test lower_vector_ops(pdesys) === pdesys
        # A rewritten system keeps what describes it.
        @named described = PDESystem(
            [Dt(ut) ~ Laplacian(X)(ut)], [u(0, x, y) ~ 0], [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [ut], [];
            description = "sentinel", metadata = Dict(:source => "sentinel")
        )
        rewritten = lower_vector_ops(described)
        @test isequal(only(rewritten.eqs).rhs, plain.rhs)
        @test rewritten.description == "sentinel"
        @test rewritten.metadata == described.metadata
    end

    @testset "Stokes system with ∇⋅[u, v] and ∇p matches the hand-expanded form" begin
        ν = 0.1
        U, V, P = u(x, y), v(x, y), p(x, y)
        lap(s) = Dx(Dx(s)) + Dy(Dy(s))
        hand = [0 ~ ν * lap(U) - Dx(P), 0 ~ ν * lap(V) - Dy(P), 0 ~ Dx(U) + Dy(V)]
        lazy = [0 ~ ν * Laplacian(X)(U) - grad(P)[1], 0 ~ ν * Laplacian(X)(V) - grad(P)[2], 0 ~ grad ⋅ [U, V]]
        eager = [0 ~ ν * Laplacian{true}(X)(U) - Grad{true}(X)(P)[1], 0 ~ ν * Laplacian{true}(X)(V) - Grad{true}(X)(P)[2], 0 ~ Divergence{true}(X)([U, V])]
        a = steady_operators(hand, [U, V, P], 0.0)
        for eqs in (lazy, eager)
            @test same_operators(steady_operators(eqs, [U, V, P], 0.0), a)
        end
        # The transport term (u⋅∇)u written with the operator.
        advect = [0 ~ ν * Laplacian(X)(U) - ([U, V] ⋅ grad)(U) - Dx(P), 0 ~ ν * Laplacian(X)(V) - ([U, V] ⋅ grad)(V) - Dy(P), 0 ~ Dx(U) + Dy(V)]
        hand_advect = [0 ~ ν * lap(U) - U * Dx(U) - V * Dy(U) - Dx(P), 0 ~ ν * lap(V) - U * Dx(V) - V * Dy(V) - Dy(P), 0 ~ Dx(U) + Dy(V)]
        steady_prob(eqs) = discretize(steady_system(eqs, [U, V, P], 0.0)...)
        pa, pb = steady_prob(advect), steady_prob(hand_advect)
        @test pa.u0 == pb.u0
        res_a, res_b = similar(pa.u0), similar(pb.u0)
        pa.f(res_a, pa.u0 .+ 0.1 .* (1:length(pa.u0)) ./ length(pa.u0), pa.p)
        pb.f(res_b, pb.u0 .+ 0.1 .* (1:length(pb.u0)) ./ length(pb.u0), pb.p)
        @test res_a ≈ res_b
    end

    @testset "scalar curl in two dimensions" begin
        U, V, W = u(x, y), v(x, y), w(x, y)
        hand = [0 ~ Dx(Dx(U)) + Dy(Dy(U)) + Dx(V), 0 ~ Dx(Dx(V)) + Dy(Dy(V)) - Dy(U), 0 ~ Dx(V) - Dy(U) - W]
        lazy = [hand[1], hand[2], 0 ~ Curl(X)([U, V]) - W]
        eager = [hand[1], hand[2], 0 ~ Curl{true}(X)([U, V]) - W]
        a = steady_operators(hand, [U, V, W], 0.0)
        @test same_operators(steady_operators(lazy, [U, V, W], 0.0), a)
        @test same_operators(steady_operators(eager, [U, V, W], 0.0), a)
    end

    @testset "curl curl in three dimensions, as vector equations and with ∇ ×" begin
        X3 = [x, y, z]
        grad3 = Grad(X3)
        Ω = MeshDomain(generate_grid(Tetrahedron, (2, 1, 1), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0)))
        faces = boundarypiece.(Ω, (:left, :right, :bottom, :top, :front, :back))
        E = [E1(x, y, z), E2(x, y, z), E3(x, y, z)]
        rhs = [x * y, y * z, z + x]
        scalar_curl(F) = [Dy(F[3]) - Dz(F[2]), Dz(F[1]) - Dx(F[3]), Dx(F[2]) - Dy(F[1])]
        hand = [c + E[i] ~ rhs[i] for (i, c) in enumerate(scalar_curl(scalar_curl(E)))]
        function system(eqs)
            bcs = [field(dv)(Γ) ~ 0 for dv in E for Γ in faces]
            @named pdesys = PDESystem(eqs, bcs, [(x, y, z) ∈ Ω], [x, y, z], E, [])
            return operators(pdesys, FEMDiscretization(Ω; spaces = Dict(field(e) => Lagrange{RefTetrahedron, 2}() for e in E)))
        end
        ref = system(hand)
        @testset "$name" for (name, eqs) in (
                ("Curl(Curl(E)) as a vector equation", Curl(X3)(Curl(X3)(E)) + E ~ rhs),
                ("∇ × (∇ × E) with cross", grad3 × (grad3 × E) + E ~ rhs),
                ("eager Curl{true}", Curl{true}(X3)(Curl{true}(X3)(E)) + E .~ rhs),
            )
            @test same_operators(system(eqs), ref)
        end
    end

    @testset "unknown given as an array variable" begin
        @variables A(x, y)[1:2]
        function array_system(eqs; options...)
            @named pdesys = PDESystem(eqs, Equation[], [(x, y) ∈ square()], [x, y], [A], []; options...)
            return pdesys
        end
        system(pdesys) = operators(pdesys, FEMDiscretization(pdesys.domain[1].domain; boundary_check = :off))
        hand = [0 ~ Dx(A[1]) + Dy(A[2]) + A[1], 0 ~ Dx(Dx(A[1])) + Dy(Dy(A[2])) + A[2]]
        lazy = [0 ~ grad ⋅ A + A[1], hand[2]]
        ref = system(array_system(hand))
        @test same_operators(system(array_system(lazy)), ref)
        # A vector analytic solution is kept on the original system and does not enter the assembly.
        annotated = array_system(lazy; analytic = [A ~ [x, y]], analytic_func = [A => (ps, x, y) -> [x, y]])
        result = system(annotated)
        @test same_operators(result, ref)
        @test result.metadata.pdesys === annotated
    end

    @testset "the two-dimensional cross product grad × [u, v], where Symbolics has it" begin
        U, V, W = u(x, y), v(x, y), w(x, y)
        if pkgversion(Symbolics) < v"7.50"   # `×` takes three variables only; `Curl(X)([u, v])` is the 2D curl
            @test_throws DimensionMismatch grad × [U, V]
        else
            eqs(c) = [0 ~ Dx(Dx(U)) + Dy(Dy(U)) + Dx(V), 0 ~ Dx(Dx(V)) + Dy(Dy(V)) - Dy(U), 0 ~ c - W]
            @test same_operators(steady_operators(eqs(grad × [U, V]), [U, V, W], 0.0), steady_operators(eqs(Dx(V) - Dy(U)), [U, V, W], 0.0))
        end
    end

    @testset "a lazy equation and its expansion as two option keys must agree" begin
        U, V = u(x, y), v(x, y)
        lazy = 0 ~ Laplacian(X)(U)
        hand = 0 ~ Dx(Dx(U)) + Dy(Dy(U))
        other = 0 ~ Laplacian(X)(V) + U
        function system(options)
            Ω = square()
            bcs = [field(dv)(Γ) ~ 0 for dv in (U, V) for Γ in sides(Ω)]
            @named pdesys = PDESystem([lazy, other], bcs, [(x, y) ∈ Ω], [x, y], [U, V], [])
            return operators(pdesys, FEMDiscretization(Ω; options...))
        end
        agreeing = system((; ibp = Dict(lazy => Weighted(1 + x), hand => Weighted(1 + x)), pairing = Dict(lazy => u, hand => u)))
        @test same_operators(agreeing, system((; ibp = Dict(hand => Weighted(1 + x)), pairing = Dict(hand => u))))
        message(options) = try
            system(options)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("ibp keys", message((; ibp = Dict(lazy => Weighted(1 + x), hand => Weighted(1 + y)))))
        @test occursin("pairing keys", message((; pairing = Dict(lazy => u, hand => v))))
    end

    @testset "vector equations: component counts must match, integer ibp keys follow the split, eager ~ splits" begin
        U, V, W = u(x, y), v(x, y), w(x, y)
        Δ = Laplacian{true}(X)
        err = try
            lower_vector_ops([[Dx(U), Dy(U)] ~ [x]])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError   # Symbolics or the splitter, either way no component is dropped silently
        g = Grad(X)
        err = try
            lower_vector_ops([[g(U)[1], g(U)[2]] ~ [x]])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError

        # [ΔU, ΔV] ~ [x, y] is two equations, so integer key 2 is the third equation's index in the input but the
        # second input equation, W's; key 1 names both components.
        lazy = [[Laplacian(X)(U), Laplacian(X)(V)] ~ [x, y], Laplacian(X)(W) ~ 1]
        hand = [Dx(Dx(U)) + Dy(Dy(U)) ~ x, Dx(Dx(V)) + Dy(Dy(V)) ~ y, Dx(Dx(W)) + Dy(Dy(W)) ~ 1]
        function system(eqs, ibp)
            Ω = square()
            bcs = [field(dv)(Γ) ~ 0 for dv in (U, V, W) for Γ in sides(Ω)]
            @named pdesys = PDESystem(eqs, bcs, [(x, y) ∈ Ω], [x, y], [U, V, W], [])
            return operators(pdesys, FEMDiscretization(Ω; ibp))
        end
        @test same_operators(system(lazy, Dict(2 => Weighted(1 + x))), system(hand, Dict(3 => Weighted(1 + x))))
        @test same_operators(system(lazy, Dict(1 => Weighted(1 + x))), system(hand, Dict(1 => Weighted(1 + x), 2 => Weighted(1 + x))))

        err = try
            lower_vector_ops([[Dx(U) Dy(U)] ~ [x, y]])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError   # a 1×2 matrix and a 2-vector have two elements each but are not the same shape
        # `true` equals 1 as a dictionary key, so it names the first equation as 1 does.
        @test same_operators(system(lazy, Dict(true => Weighted(1 + x))), system(lazy, Dict(1 => Weighted(1 + x))))

        # There are two input equations, so 3 (the third lowered equation), 0 and `false` name none.
        for key in (3, 0, -1, false)
            err = try
                system(lazy, Dict(key => Weighted(1 + x)))
                nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("integer key $key", err.msg)
        end

        E = [E1(x, y, z), E2(x, y, z), E3(x, y, z)]
        X3 = [x, y, z]
        Ω3 = MeshDomain(generate_grid(Tetrahedron, (1, 1, 1), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0)))
        faces3 = boundarypiece.(Ω3, (:left, :right, :bottom, :top, :front, :back))
        function system3(eq)
            bcs = [field(dv)(Γ) ~ 0 for dv in E for Γ in faces3]
            @named pdesys = PDESystem(eq, bcs, [(x, y, z) ∈ Ω3], [x, y, z], E, [])
            return operators(pdesys, FEMDiscretization(Ω3))
        end
        rhs = [x, y, z]
        @test same_operators(system3(Curl{true}(X3)(Curl{true}(X3)(E)) + E ~ rhs), system3(Curl{true}(X3)(Curl{true}(X3)(E)) + E .~ rhs))
    end

    @testset "the ibp key true is the key 1 on a system in the Differential form" begin
        U = u(x, y)
        poisson(; options...) = steady_operators([0 ~ Dx(Dx(U)) + Dy(Dy(U)) + 1], [U], 0.0; options...)
        weighted = poisson(; ibp = Dict(1 => Weighted(1 + x)))
        @test same_operators(poisson(; ibp = Dict(true => Weighted(1 + x))), weighted)
        @test norm(weighted.K - poisson().K) > 1
    end

    @testset "reductions over a lowered gradient become scalar arithmetic; matrix equations flatten" begin
        U, V = u(x, y), v(x, y)
        g = Grad(X)
        lowered(ex) = only(lower_vector_ops([ex ~ x])).lhs
        @test isequal(lowered(Dx(Dx(U)) + sum(g(U))), Dx(Dx(U)) + Dx(U) + Dy(U))
        @test isequal(lowered(g(U) ⋅ g(U)), Dx(U)^2 + Dy(U)^2)
        @test isequal(lowered(sqrt(g(U) ⋅ g(U)) * U), sqrt(Dx(U)^2 + Dy(U)^2) * U)
        # |∇u|² in a nonlinear diffusion coefficient reaches the discretization as the hand-written equation.
        nonlinear(c) = discretize(steady_system([0 ~ grad ⋅ ((1 + c) * grad(U)) - 1], [U], 0.0)...)
        @test nonlinear(U^2 + g(U) ⋅ g(U)) isa SciMLBase.NonlinearProblem
        @test isequal(lowered(Dx(sum(g(U)))), Dx(Dx(U) + Dy(U)))
        @test isequal(lowered(Dx(Dy(sum(g(U)) * U))), Dx(Dy((Dx(U) + Dy(U)) * U)))
        poisson_plus(extra) = discretize(steady_system([0 ~ Dx(Dx(U)) + Dy(Dy(U)) + extra - 1], [U], 0.0)...)
        @test poisson_plus(Dx(sum(g(U)))) isa SciMLBase.NonlinearProblem
        matrix = [Dx(U) Dy(U); Dx(V) Dy(V)] ~ fill(x, 2, 2)
        eqs = lower_vector_ops([matrix])
        @test length(eqs) == 4
        @test isequal(eqs[2].lhs, Dx(V)) && isequal(eqs[3].lhs, Dy(U))   # column-major
        @test length.(FiniteElementMethod._lowered_groups([matrix, 0 ~ Dx(U)])) == [4, 1]
    end

    @testset "a matrix of scalar equations in a PDESystem is flattened" begin
        U, V, W, Z = u(x, y), v(x, y), w(x, y), p(x, y)
        Ω = square()
        bcs = [field(dv)(Γ) ~ 0 for dv in (U, V, W, Z) for Γ in sides(Ω)]
        matrix = [Dx(Dx(U)) + Dy(Dy(U)) Dx(Dx(V)) + Dy(Dy(V)); Dx(Dx(W)) + Dy(Dy(W)) Dx(Dx(Z)) + Dy(Dy(Z))] .~ fill(x, 2, 2)
        @named pdesys = PDESystem(matrix, bcs, [(x, y) ∈ Ω], [x, y], [U, V, W, Z], [])
        @test lower_vector_ops(pdesys) !== pdesys
        @test length(lower_vector_ops(pdesys).eqs) == 4
        @test operators(pdesys, FEMDiscretization(Ω)).K isa AbstractMatrix
    end

    @testset "components of a split equation are scalarized like scalar equations" begin
        U, V = u(x, y), v(x, y)
        g = Grad(X)
        hand_extra = Dx(Dx(U) + Dy(U))
        lowered = lower_vector_ops([[Dx(Dx(U)) + Dy(Dy(U)) + Dx(sum(g(U))), Dx(Dx(V)) + Dy(Dy(V))] ~ [x, y]])
        @test isequal(lowered[1].lhs, Dx(Dx(U)) + Dy(Dy(U)) + hand_extra)
        vector = [Dx(Dx(U)) + Dy(Dy(U)) + Dx(sum(g(U))), Dx(Dx(V)) + Dy(Dy(V))] ~ [x, y]
        scalar = [Dx(Dx(U)) + Dy(Dy(U)) + hand_extra ~ x, Dx(Dx(V)) + Dy(Dy(V)) ~ y]
        @test same_operators(steady_operators([vector], [U, V], 0.0), steady_operators(scalar, [U, V], 0.0))
    end

    @testset "fields over offset axes work with the lazy divergence" begin
        @variables B(x, y)[0:1]
        function system(eqs)
            @named pdesys = PDESystem(eqs, Equation[], [(x, y) ∈ square()], [x, y], [B[0], B[1]], [])
            return operators(pdesys, FEMDiscretization(pdesys.domain[1].domain; boundary_check = :off))
        end
        second = 0 ~ Dx(Dx(B[0])) + Dy(Dy(B[1])) + B[1]
        for (lazy, hand) in (
                Divergence(X)(B) => Dx(B[0]) + Dy(B[1]),
                Divergence(X)(2B) => Dx(2B[0]) + Dy(2B[1]),
                Divergence(X)(B + [x, y]) => Dx(B[0] + x) + Dy(B[1] + y),
                sum(B) + Grad(X)(B[1])[1] => B[0] + B[1] + Dx(B[1]),
                (2B)[1] + Grad(X)(B[1])[1] => 2B[1] + Dx(B[1]),
            )
            @test same_operators(system([0 ~ lazy + B[0], second]), system([0 ~ hand + B[0], second]))
        end
    end

    @testset "indexing a computed gradient and offset fields in one expression" begin
        U = u(x, y)
        g = Grad(X)
        M = [x y; y x]
        lowered(ex) = only(lower_vector_ops([ex ~ 1])).lhs
        @test isequal(lowered((M * g(U))[1]), x * Dx(U) + y * Dy(U))
        @test isequal(lowered((M * g(U))[2]), y * Dx(U) + x * Dy(U))
        @test isequal(lowered(Dx((M * g(U))[1])), Dx(x * Dx(U) + y * Dy(U)))
        @test isequal(lowered(Dx(Dx(U)) + Dy(Dy(U)) + (M * g(U))[1]), Dx(Dx(U)) + Dy(Dy(U)) + x * Dx(U) + y * Dy(U))
        @variables B(x, y)[0:1]
        @test isequal(lowered(sum(g(U)) + B[0]), Dx(U) + Dy(U) + B[0])
        @test isequal(lowered(Dx(sum(g(U)) * B[0])), Dx((Dx(U) + Dy(U)) * B[0]))
        steady = 0 ~ Laplacian(X)(U) + (M * g(U))[1]
        hand = 0 ~ Dx(Dx(U)) + Dy(Dy(U)) + x * Dx(U) + y * Dy(U)
        @test same_operators(steady_operators([steady], [U], 0.0), steady_operators([hand], [U], 0.0))
    end

    @testset "reads of offset-indexed arrays keep their index through reductions and operators" begin
        U = u(x, y)
        g = Grad(X)
        @variables A(x, y)[0:1] q[0:1]
        lowered(ex) = only(lower_vector_ops([ex ~ 1])).lhs
        equal(a, b) = isequal(Symbolics.expand(Symbolics.wrap(a)), Symbolics.expand(b))
        function system(eq)
            @named pdesys = PDESystem(
                [eq, 0 ~ Dx(Dx(A[0])) + Dy(Dy(A[0])) + A[0], 0 ~ Dx(Dx(A[1])) + Dy(Dy(A[1])) + A[1]],
                Equation[], [(x, y) ∈ square()], [x, y], [U, A[0], A[1]], []
            )
            return operators(pdesys, FEMDiscretization(pdesys.domain[1].domain; boundary_check = :off))
        end
        lap = Dx(Dx(U)) + Dy(Dy(U))
        for i in 0:1
            reduction = Dx(U) + Dy(U) + 2A[i]
            divergence = Dx(Dx(U) + A[i]) + Dy(Dy(U) + A[i])
            @test equal(lowered(sum(g(U) .+ A[i])), reduction)
            @test equal(lowered(grad ⋅ (g(U) .+ A[i])), divergence)
            @test equal(lowered(sum(g(U) .+ q[i])), Dx(U) + Dy(U) + 2q[i])
            @test equal(lowered(Laplacian(X)(U) + q[i]), lap + q[i])
            # The read sits inside a constant matrix, which `scalarize` only reaches through the matrix product.
            @test equal(lowered((fill(A[i], 2, 2) * g(U))[1]), A[i] * Dx(U) + A[i] * Dy(U))
            @test equal(lowered(grad ⋅ [A[i], A[i]]), Dx(A[i]) + Dy(A[i]))
            @test same_operators(system(0 ~ lap + sum(g(U) .+ A[i])), system(0 ~ lap + reduction))
            @test same_operators(system(0 ~ grad ⋅ (g(U) .+ A[i])), system(0 ~ divergence))
        end
        @test !same_operators(system(0 ~ lap + sum(g(U) .+ A[0])), system(0 ~ lap + sum(g(U) .+ A[1])))
    end

    @testset "a variable named like an offset-indexed read stays a variable of its own" begin
        U = u(x, y)
        @variables A(x, y)[0:1] q[0:1]
        for read in (q[0], A[0])
            name = Symbol(read)
            others = (Symbolics.variable(name), first(@variables $name(..))(x, y))
            for other in others
                lowered = only(lower_vector_ops([0 ~ Laplacian(X)(U) + read - other])).rhs
                @test isequal(lowered, Dx(Dx(U)) + Dy(Dy(U)) + read - other)
            end
        end
    end

    @testset "arrays without declared axes: an element is a scalar, an operand that must be split is an error" begin
        U = u(x, y)
        @parameters q::Vector{Float64}
        @test isequal(only(lower_vector_ops([0 ~ Laplacian(X)(U) + q[1]])).rhs, Dx(Dx(U)) + Dy(Dy(U)) + q[1])
        # Such an element also stays a scalar where the array term around it is split.
        @test isequal(only(lower_vector_ops([0 ~ grad ⋅ (q[1] * grad(U))])).rhs, Dx(q[1] * Dx(U)) + Dy(q[1] * Dy(U)))
        @test isequal(only(lower_vector_ops([0 ~ sum(grad(U) .+ q[1])])).rhs, Dx(U) + Dy(U) + 2q[1])
        for flux in (U * q, q[1:2])
            err = try
                lower_vector_ops([0 ~ grad ⋅ flux])
            catch e
                e
            end
            @test err isa ArgumentError && occursin("no declared axes", err.msg)
        end
    end

    @testset "a component of a differentiated gradient is the differentiated component" begin
        U = u(x, y)
        @test isequal(only(lower_vector_ops([0 ~ Dx(grad(U))[2] + Dx(grad(U)[1])])).rhs, Dx(Dy(U)) + Dx(Dx(U)))
    end

    @testset "a value that is not an equation is an error, also inside a container" begin
        for value in (false, 1, "u ~ 0", ut, u(0, x, y) => 0)
            for conditions in ([value], [[value]], (value,))
                err = try
                    lower_vector_ops(conditions)
                catch e
                    e
                end
                @test err isa ArgumentError && occursin("is not an equation", err.msg)
            end
            @named pdesys = PDESystem([Dt(ut) ~ Laplacian(X)(ut)], [value], [(x, y) ∈ square(), t ∈ Interval(0.0, 1.0)], [t, x, y], [ut], [])
            @test_throws ArgumentError lower_vector_ops(pdesys)
        end
    end

    @testset "conditions given by a generator or a one-shot iterator" begin
        U, Ω = u(x, y), square()
        pieces = sides(Ω)
        function system(rhs, bcs)
            @named pdesys = PDESystem([0 ~ rhs + 1], bcs, [(x, y) ∈ Ω], [x, y], [U], [])
            return operators(pdesys, FEMDiscretization(Ω; boundary_check = :error))
        end
        for rhs in (Dx(Dx(U)) + Dy(Dy(U)), Laplacian(X)(U))
            ref = system(rhs, [u(Γ) ~ x for Γ in pieces])
            for bcs in ((u(Γ) ~ x for Γ in pieces), Iterators.Stateful([u(Γ) ~ x for Γ in pieces]), [(u(Γ) ~ x for Γ in pieces)])
                result = system(rhs, bcs)
                @test same_operators(result, ref) && result.prescribed == ref.prescribed
            end
        end
    end

    @testset "operators inside the components of a literal vector are lowered" begin
        U = u(x, y)
        g = Grad(X)
        eq = [g(U)[1], g(U)[2]] ~ [x, y]
        hand = [Dx(U) ~ x, Dy(U) ~ y]
        @test isequal(lower_vector_ops([eq]), hand)
        @named pdesys = PDESystem([eq], Equation[], [(x, y) ∈ square()], [x, y], [U], [])
        @test isequal(lower_vector_ops(pdesys).eqs, hand)
    end

    @testset "nested reductions reach a fixpoint; an empty shaped bcs container is harmless" begin
        U = u(x, y)
        g = Grad(X)
        lowered = only(lower_vector_ops([0 ~ Laplacian(X)(U) + sum(g(U) .+ Dx(sum(g(U)))) - 1])).rhs
        @test isequal(lowered, Dx(Dx(U)) + Dy(Dy(U)) + Dx(U) + Dy(U) + 2 * Dx(Dx(U) + Dy(U)) - 1) ||
            isequal(Symbolics.expand(Symbolics.wrap(lowered - (Dx(Dx(U)) + Dy(Dy(U)) + Dx(U) + Dy(U) + 2 * Dx(Dx(U) + Dy(U)) - 1))), 0)
        Ω = square()
        @named pdesys = PDESystem([Laplacian(X)(U) ~ 1], Matrix{Equation}(undef, 0, 2), [(x, y) ∈ Ω], [x, y], [U], [])
        @test operators(pdesys, FEMDiscretization(Ω; boundary_check = :off)).K isa AbstractMatrix
    end

    @testset "a periodic box with the operator form in the PDE matches the Differential form" begin
        Ω = square()
        left, right, bottom, top = sides(Ω)
        bcs = [u(t, left) ~ u(t, right), u(t, bottom) ~ u(t, top), u(0, x, y) ~ sin(2pi * (x + y))]
        function periodic_system(eq)
            @named pdesys = PDESystem([eq], bcs, [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.05)], [t, x, y], [u(t, x, y)], [])
            return pdesys, FEMDiscretization(Ω, t; spaces = Dict(u => Lagrange{RefTriangle, 2}()))
        end
        lazy_pdesys, disc = periodic_system(Dt(ut) ~ grad ⋅ (k(x, y) * grad(ut)))
        hand_pdesys, _ = periodic_system(Dt(ut) ~ Dx(k(x, y) * Dx(ut)) + Dy(k(x, y) * Dy(ut)))
        @test lower_vector_ops(lazy_pdesys).bcs == lazy_pdesys.bcs
        lazy, hand = discretize(lazy_pdesys, disc), discretize(hand_pdesys, disc)
        @test lazy.u0 == hand.u0
        state = sin.(1:length(lazy.u0))
        residual(prob) = (r = zero(state); prob.f(r, cos.(1:length(state)), state, prob.p, 0.01); r)
        @test residual(lazy) ≈ residual(hand)
        @test norm(residual(lazy)) > 0
    end

    @testset "Navier–Stokes in the operator form lowers to exactly the hand-written equations" begin
        @parameters ν
        U, V, P = u(t, x, y), v(t, x, y), p(t, x, y)
        lazy = [
            Dt(U) ~ grad ⋅ (ν * grad(U)) - ([U, V] ⋅ grad)(U) - grad(P)[1],
            Dt(V) ~ grad ⋅ (ν * grad(V)) - ([U, V] ⋅ grad)(V) - grad(P)[2],
            0 ~ grad ⋅ [U, V],
        ]
        hand = [
            Dt(U) ~ Dx(ν * Dx(U)) + Dy(ν * Dy(U)) - U * Dx(U) - V * Dy(U) - Dx(P),
            Dt(V) ~ Dx(ν * Dx(V)) + Dy(ν * Dy(V)) - U * Dx(V) - V * Dy(V) - Dy(P),
            0 ~ Dx(U) + Dy(V),
        ]
        @test all(isequal.(lower_vector_ops(lazy), hand))
    end

    @testset "operators nested in Differentials, in operators and in functions lower without looping" begin
        U = u(x, y)
        Dxx_Dyy = Dx(Dx(U)) + Dy(Dy(U))
        @test !FiniteElementMethod._has_vector_op(only(lower_vector_ops([0 ~ Dx(grad(U)[1])])).rhs)
        @test isequal(only(lower_vector_ops([0 ~ Dy(grad ⋅ grad(U))])).rhs, Dy(Dxx_Dyy))
        @test isequal(only(lower_vector_ops([0 ~ grad ⋅ [Dx(U), Dy(U)]])).rhs, Dxx_Dyy)
        @test isequal(only(lower_vector_ops([0 ~ grad ⋅ (Grad(X)(Laplacian(X)(U)))])).rhs, Dx(Dx(Dxx_Dyy)) + Dy(Dy(Dxx_Dyy)))
        @test isequal(only(lower_vector_ops([0 ~ sin(Laplacian(X)(U))])).rhs, sin(Dxx_Dyy))
        poisson(eq) = steady_operators([eq], [U], 0.0)
        @test same_operators(poisson(0 ~ Dx(grad(U)[1]) + Dy(grad(U)[2])), poisson(0 ~ Dxx_Dyy))
    end

    @testset "equation-keyed ibp and pairing options accept the operator form of the equation" begin
        U, V = u(x, y), v(x, y)
        w = 1 + x
        lazy = 0 ~ Laplacian(X)(U)
        hand = 0 ~ Dx(Dx(U)) + Dy(Dy(U))
        other = 0 ~ Laplacian(X)(V) + U
        operators_with(eq, key) = begin
            Ω = square()
            bcs = [field(dv)(Γ) ~ 0 for dv in (U, V) for Γ in sides(Ω)]
            @named pdesys = PDESystem([eq, other], bcs, [(x, y) ∈ Ω], [x, y], [U, V], [])
            disc = FEMDiscretization(Ω; ibp = Dict(key => Weighted(w)), pairing = Dict(key => u))
            operators(pdesys, disc)
        end
        @test same_operators(operators_with(lazy, lazy), operators_with(hand, hand))
    end

    @testset "an operator in a variable that is not an independent variable of the system is an error" begin
        Ω = square()
        U = u(x, y)
        for rhs in (Laplacian([x, z])(U), (Grad([x, z]) ⋅ Grad([x, z]))(U), Divergence([x, z])(grad(U)), Dx(Laplacian([x, z])(U)))
            @named pdesys = PDESystem([0 ~ rhs], Equation[], [(x, y) ∈ Ω], [x, y], [U], [])
            for f in (lower_vector_ops, sys -> discretize(sys, FEMDiscretization(Ω; boundary_check = :off)))
                err = try
                    f(pdesys)
                catch e
                    e
                end
                @test err isa ArgumentError && occursin("z is not an independent variable of the PDESystem", err.msg)
            end
        end
    end

    @testset "a steady Poisson problem written with the Laplacian converges like the hand-written one" begin
        ustar(x_, y_) = sin(pi * x_) * exp(y_)
        function solve_poisson(eq, n)
            Ω = MeshDomain(generate_grid(Triangle, (n, n), Vec(0.0, 0.0), Vec(1.0, 1.0)))
            @named pdesys = PDESystem([eq], [u(Γ) ~ ustar(x, y) for Γ in sides(Ω)], [(x, y) ∈ Ω], [x, y], [u(x, y)], [])
            prob = discretize(pdesys, FEMDiscretization(Ω; spaces = Dict(u => Lagrange{RefTriangle, 2}())))
            return solve(prob, NewtonRaphson(); abstol = 1.0e-12)
        end
        forcing = (1 - pi^2) * ustar(x, y)
        a = solve_poisson(Laplacian(X)(u(x, y)) ~ forcing, 8)
        b = solve_poisson(Dx(Dx(u(x, y))) + Dy(Dy(u(x, y))) ~ forcing, 8)
        @test a[u(x, y)] ≈ b[u(x, y)] rtol = 1.0e-12
        pts = range(0.0123, 0.9877; length = 21)
        @test maximum(abs(a(px, py; dv = u(x, y)) - ustar(px, py)) for px in pts, py in pts) < 5.0e-3
    end
end
