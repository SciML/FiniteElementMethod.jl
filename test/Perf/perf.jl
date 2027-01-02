# Performance and allocation gates of spec §6.6 items 1, 3 and 4 and §10.6: the generated pipeline (seam,
# weak_form, emit_kernels, in-place assembly) against hand-written Ferrite loops on 100×100 P1 triangles.
# Timings are the minimum of several runs after warm-up, and the gates are ratios, so a busy box slows both sides.
include(joinpath(@__DIR__, "..", "shared", "references.jl"))
using AllocCheck: check_allocs
using OrdinaryDiffEqBDF: OrdinaryDiffEqBDF      # loads the extension whose first-solve latency is gated below
using FiniteElementMethod: FiniteElementMethod, NonlinearOperator, residual!, assemble_linear!, assemble_nonlinear!, LinearOp, NonlinearOp, _split, _kernels!,
    _facet_groups!, _start_cell!, _flat_equations, lower_vector_ops,
    FEMDiscretization, MeshDomain, boundarypieces, rectangle_grid, operators as pde_operators
using ModelingToolkit: PDESystem, @named
using Symbolics: Grad

const TIME_GATE = 3.0     # spec §6.6 item 1: within 3× of the hand-written loop
const NRUNS = 10
# Coverage instrumentation (Pkg.test(; coverage=true) in CI) slows the generated kernels about 15× and the hand-written
# loop about 6×, so the ratio inflates (1.4 → 3.7 on the same box); the time gates (1, 3 and 4) only mean something uninstrumented.
const INSTRUMENTED = Base.JLOptions().code_coverage != 0

best_time(f) = (f(); minimum(@elapsed(f()) for _ in 1:NRUNS))

@variables t x y k α β h
@variables u(..)
Dx, Dy, Dt = Differential(x), Differential(y), Differential(t)
U = u(t, x, y)

# Case (i): ∂ₜu = ∇·(k∇u) + xy + 1, optionally ∂ₙu = h on `right` and k∂ₙu + αu = β on `top`.
const PV = [2.0, 3.0, 0.5, 1.5]
function heat_kernels(; facets)
    bcs = facets ? [BC("right", Dx(U) ~ h, RIGHT), BC("top", k * Dy(U) + α * U ~ β, [0.0, 1.0])] : BC[]
    eq = Dt(U) ~ Dx(k * Dx(U)) + Dy(k * Dy(U)) + x * y + 1
    return chain([eq], bcs; depvars = [U], t, sivs = [x, y], params = [k, α, β, h]).kernels
end

# Hand-written case (i) into preallocated K, M, F (scratch/dauntless/test_misc.jl `handwritten`, plus the
# Neumann and Robin facet loops of test_linear.jl `reference`).
function heat_hand!(K, M, F, setup, p; facets)
    (; dh, cv, fv, grid) = setup
    kk, a, b, hh = p
    n = getnbasefunctions(cv)
    Ke, Me, Fe = zeros(n, n), zeros(n, n), zeros(n)
    aK, aM = start_assemble(K, F), start_assemble(M)
    for cell in CellIterator(dh)
        Ferrite.reinit!(cv, cell)
        fill!(Ke, 0); fill!(Me, 0); fill!(Fe, 0)
        xs = getcoordinates(cell)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            X = spatial_coordinate(cv, q, xs)
            for i in 1:n
                v, ∇v = shape_value(cv, q, i), shape_gradient(cv, q, i)
                Fe[i] += (X[1] * X[2] + 1) * v * dΩ
                for j in 1:n
                    Ke[i, j] += kk * (∇v ⋅ shape_gradient(cv, q, j)) * dΩ
                    Me[i, j] += v * shape_value(cv, q, j) * dΩ
                end
            end
        end
        assemble!(aK, celldofs(cell), Ke, Fe)
        assemble!(aM, celldofs(cell), Me)
    end
    facets || return nothing
    aR = start_assemble(K, F; fillzero = false)
    for (set, robin, g) in (("right", 0.0, kk * hh), ("top", a, b))
        for fc in FacetIterator(dh, getfacetset(grid, set))
            Ferrite.reinit!(fv, fc)
            fill!(Ke, 0); fill!(Fe, 0)
            for q in 1:getnquadpoints(fv), i in 1:n
                dΓ = getdetJdV(fv, q)
                v = shape_value(fv, q, i)
                Fe[i] += g * v * dΓ
                for j in 1:n
                    Ke[i, j] += robin * v * shape_value(fv, q, j) * dΓ
                end
            end
            assemble!(aR, celldofs(fc), Ke, Fe)
        end
    end
    return nothing
end

operators(setup) = (K = allocate_matrix(setup.dh); (copy(K), K, zeros(ndofs(setup.dh))))

# Case (iii): 0 = ∇·((1 + u²)∇u) + xy + 1 with ∂ₙu = y + 1 on `right`. Per Newton step the generated path
# assembles the nonlinear kernels and adds the constant K and F; the hand-written loop assembles everything.
nl_source(X) = X[1] * X[2] + 1
nl_flux(X) = X[2] + 1
function nonlinear_kernels()
    eq = 0 ~ Dx((1 + U^2) * Dx(U)) + Dy((1 + U^2) * Dy(U)) + x * y + 1
    return chain([eq], [BC("right", Dx(U) ~ y + 1, RIGHT)]; depvars = [U], t, sivs = [x, y]).kernels
end

function nonlinear_generated!(r, J, setup, kernels, u, K, F)
    assemble_nonlinear!(r, J, setup.ctx, kernels, u, P0)
    mul!(r, K, u, true, true)
    r .-= F
    J.nzval .+= K.nzval     # one shared pattern (allocate_matrix(dh)), checked below
    return nothing
end

function nonlinear_hand!(r, J, setup, u)
    (; dh, cv, fv, grid) = setup
    n = getnbasefunctions(cv)
    Je, re, u_elem = zeros(n, n), zeros(n), zeros(n)
    aJ = start_assemble(J, r)
    for cell in CellIterator(dh)
        Ferrite.reinit!(cv, cell)
        fill!(Je, 0); fill!(re, 0)
        for (a, d) in enumerate(celldofs(cell))
            u_elem[a] = u[d]
        end
        xs = getcoordinates(cell)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            X = spatial_coordinate(cv, q, xs)
            uq, gq = function_value(cv, q, u_elem), function_gradient(cv, q, u_elem)
            κ, dκ = 1 + uq^2, 2uq
            for i in 1:n
                v, ∇v = shape_value(cv, q, i), shape_gradient(cv, q, i)
                re[i] += (κ * (gq ⋅ ∇v) - nl_source(X) * v) * dΩ
                for j in 1:n
                    w, ∇w = shape_value(cv, q, j), shape_gradient(cv, q, j)
                    Je[i, j] += (dκ * w * (gq ⋅ ∇v) + κ * (∇w ⋅ ∇v)) * dΩ
                end
            end
        end
        assemble!(aJ, celldofs(cell), Je, re)
    end
    for fc in FacetIterator(dh, getfacetset(grid, "right"))
        Ferrite.reinit!(fv, fc)
        fill!(Je, 0); fill!(re, 0)
        for (a, d) in enumerate(celldofs(fc))
            u_elem[a] = u[d]
        end
        xs = getcoordinates(fc)
        for q in 1:getnquadpoints(fv)
            dΓ = getdetJdV(fv, q)
            g = nl_flux(spatial_coordinate(fv, q, xs))
            uq = function_value(fv, q, u_elem)
            for i in 1:n
                v = shape_value(fv, q, i)
                re[i] -= (1 + uq^2) * g * v * dΓ
                for j in 1:n
                    Je[i, j] -= 2uq * shape_value(fv, q, j) * g * v * dΓ
                end
            end
        end
        assemble!(aJ, celldofs(fc), Je, re)
    end
    return nothing
end

const SETUP = mesh_setup(Triangle, 1, 100)
const SMALL = mesh_setup(Triangle, 1, 20)

@testset "gate 1: case (i) assembly within $(TIME_GATE)× of hand-written" begin
    for facets in (false, true)
        kernels = heat_kernels(; facets)
        Mh, Kh, Fh = operators(SETUP)
        Mg, Kg, Fg = operators(SETUP)
        hand() = heat_hand!(Kh, Mh, Fh, SETUP, PV; facets)
        generated() = assemble_linear!(Mg, Kg, Fg, SETUP.ctx, kernels, PV)
        th, tg = best_time(hand), best_time(generated)
        @info "case (i) on 100×100 P1" facets hand_ms = 1.0e3th generated_ms = 1.0e3tg ratio = tg / th
        check_operators((; K = Kg, M = Mg, F = Fg), Kh, Mh, Fh)
        @test tg / th ≤ TIME_GATE skip = INSTRUMENTED
    end
end

@testset "gate 3: case (iii) residual and Jacobian within $(TIME_GATE)× of hand-written" begin
    kernels = nonlinear_kernels()
    L = assemble_linear(SETUP.ctx, kernels, P0)
    u = randn(Xoshiro(1), ndofs(SETUP.dh))
    rh, Jh = zeros(ndofs(SETUP.dh)), allocate_matrix(SETUP.dh)
    rg, Jg = zeros(ndofs(SETUP.dh)), allocate_matrix(SETUP.dh)
    hand() = nonlinear_hand!(rh, Jh, SETUP, u)
    generated() = nonlinear_generated!(rg, Jg, SETUP, kernels, u, L.K, L.F)
    @test Jg.rowval == L.K.rowval && Jg.colptr == L.K.colptr
    th, tg = best_time(hand), best_time(generated)
    @info "case (iii) r and J on 100×100 P1" hand_ms = 1.0e3th generated_ms = 1.0e3tg ratio = tg / th
    @test relerr(rg, rh) ≤ 1.0e-13
    @test relerr(Jg, Jh) ≤ 1.0e-13
    @test tg / th ≤ TIME_GATE skip = INSTRUMENTED
end

@testset "gate 2: no per-cell allocation" begin
    linear, nonlinear = heat_kernels(; facets = true), nonlinear_kernels()
    function pass_allocations(setup)
        M, K, F = operators(setup)
        r, J, u = zeros(ndofs(setup.dh)), allocate_matrix(setup.dh), rand(ndofs(setup.dh))
        assemble_linear!(M, K, F, setup.ctx, linear, PV)
        assemble_nonlinear!(r, J, setup.ctx, nonlinear, u, P0)
        return (
            @allocated(assemble_linear!(M, K, F, setup.ctx, linear, PV)),
            @allocated(assemble_nonlinear!(r, J, setup.ctx, nonlinear, u, P0)),
        )
    end
    small, large = pass_allocations(SMALL), pass_allocations(SETUP)
    @info "allocations per pass (bytes)" linear_20 = small[1] linear_100 = large[1] nonlinear_20 = small[2] nonlinear_100 = large[2]
    # 25× the cells, the same per-pass setup cost: kernel splitting, scratch, assemblers, the cell cache
    @test all(large .≤ small .+ 1024)
    @test all(large .≤ 32 * 1024)

    # The per-cell work, statically: element kernels, facet groups and the element gather. The scatter
    # (Ferrite.assemble!) is left to the scaling test above: its sort buffers may `resize!`, which AllocCheck
    # reports although they only grow on the first cell.
    ctx = SETUP.ctx
    M, K, F = operators(SETUP)
    ne = getnbasefunctions(ctx.cellvalues.u)
    xs = getcoordinates(first(CellIterator(SETUP.dh)))
    ranges = (dof_range(SETUP.dh, :u),)
    lop = LinearOp(start_assemble(M), start_assemble(K), F, zeros(ne, ne), zeros(ne, ne), zeros(ne))
    n = ndofs(SETUP.dh)
    nop = NonlinearOp(start_assemble(allocate_matrix(SETUP.dh)), zeros(n), zeros(ne, ne), zeros(ne), rand(n), zeros(ne))
    rop = NonlinearOp(nothing, zeros(n), zeros(ne, ne), zeros(ne), rand(n), zeros(ne))   # residual only
    cases = ((lop, linear, (:mass, :bilinear, :source)), (nop, nonlinear, (:nonlinear,)), (rop, nonlinear, (:nonlinear,)))
    for (op, kernels, kinds) in cases
        volume, groups = _split(ctx, kernels, kinds)
        counts = zeros(Int, length(groups))
        fi = FacetIndex(1, 1)
        cvs, fvs = values(ctx.cellvalues), values(ctx.facetvalues)
        @test isempty(check_allocs(_kernels!, map(typeof, (op, volume, cvs, xs, ranges, PV, 0.0))))
        @test isempty(check_allocs(_facet_groups!, map(typeof, (op, groups, counts, 1, fi, fvs, fvs, xs, ranges, PV, 0.0))))
        @test isempty(check_allocs(_start_cell!, map(typeof, (op, celldofs(first(CellIterator(SETUP.dh)))))))
    end
end

# The front end flattens and lowers every equation list, so scalar equations must cost in proportion to their number:
# copying the accumulated prefix at each equation allocates about 4× as much for twice the input.
@testset "flattening and lowering scalar equations allocates linearly" begin
    allocations(f, eqs) = (f(eqs); @allocated f(eqs))
    small, large = fill(Dx(U) ~ 0, 1024), fill(Dx(U) ~ 0, 2048)
    for f in (_flat_equations, lower_vector_ops)
        a, b = allocations(f, small), allocations(f, large)
        @info "bytes for 1024 and 2048 scalar equations" f small = a large = b
        @test b < 3a
    end
end

# A symbolic expression stores a repeated subexpression once, and the lowering must cost in proportion to what is stored:
# each layer of `c = sin(c) + cos(c)` adds three terms but doubles the written-out tree.
@testset "lowering shared and nested vector operators allocates in proportion to the stored graph" begin
    V, ∇ = u(x, y), Grad([x, y])
    repeated(f, c, n) = foldl((c, _) -> f(c), 1:n; init = c)
    allocations(f, arg) = (f(arg); @allocated f(arg))
    layer(c) = sin(c) + cos(c)

    # The seed cancels once the gradient is written out, so the source is a number in the hand-written system.
    Ω = MeshDomain(rectangle_grid(Triangle, (2, 2)))
    function model(source)
        @named pdesys = PDESystem(
            [0 ~ Dx(Dx(V)) + Dy(Dy(V)) + source], [u(Γ) ~ 0 for Γ in boundarypieces(Ω)], [(x, y) ∈ Ω], [x, y], [V], []
        )
        return pdesys
    end
    assembled(pdesys) = pde_operators(pdesys, FEMDiscretization(Ω))
    seed = sum(∇(V)) - Dx(V) - Dy(V)
    shared = map((8, 12, 16)) do n
        lazy, hand = assembled(model(repeated(layer, seed, n))), assembled(model(repeated(layer, 0.0, n)))
        @test lazy.K ≈ hand.K && lazy.F ≈ hand.F
        allocations(assembled, model(repeated(layer, seed, n)))
    end
    # A source that does not cancel, through the lowering alone.
    kept = map(n -> allocations(lower_vector_ops, model(repeated(layer, ∇(V)[1], n))), (8, 12, 16))
    # An element of an array over other axes than `1:n` is replaced during the lowering and restored after it.
    @variables A(x, y)[0:1]
    offset = map(n -> allocations(lower_vector_ops, model(repeated(layer, ∇(V)[1] + A[0], n))), (8, 12, 16))
    nested(n) = repeated(c -> ∇(c)[1], V, n)
    @test isequal(only(lower_vector_ops([0 ~ nested(40)])).rhs, repeated(Dx, V, 40))
    gradients = map(n -> allocations(lower_vector_ops, [0 ~ nested(n)]), (40, 80, 160))
    @info "bytes for shared and nested vector operators" shared kept offset gradients
    for bytes in (shared, kept, offset, gradients), i in 1:2
        @test bytes[i + 1] < 3bytes[i]
    end
end

# Spec §6.6 item 2: the coefficient contraction (`coeffs`) must not be slower than the per-shape-function `f` path
# where it is meant to pay, P2 elements, a variable coefficient and several fields. It is fragile in one way: if
# the contraction's static-index helpers stop inlining, it becomes over 10× slower (seen at two fields).
const CONTRACTION_GATE = 1.0
@testset "gate 4: coefficient contraction no slower than the f path at P2" begin
    @variables Du Dw χ a b
    @variables w(..)
    Wf = w(t, x, y)
    axy = 1 + x^2 + y
    iib = weak_form(
        analyse(
            [Dt(U) ~ axy * (Dx(Dx(U)) + Dy(Dy(U))) - 0.7 * Dx(U) - 0.3 * Dy(U) - 2.5 * U + x * y + 1],
            [BC("right", Dx(U) ~ h, RIGHT), BC("top", axy * Dy(U) + α * U ~ β, [0.0, 1.0])];
            depvars = [U], t, sivs = [x, y], params = [k, α, β, h]
        )
    )
    eqs = [
        Dt(U) ~ Dx(Du * Dx(U) + χ * Dx(Wf)) + Dy(Du * Dy(U) + χ * Dy(Wf)) + a - U,
        Dt(Wf) ~ Dx(Dw * Dx(Wf)) + Dy(Dw * Dy(Wf)) + b - U,
    ]
    two = weak_form(analyse(eqs, [BC("right", Dx(Wf) ~ 0.2, RIGHT)]; depvars = [U, Wf], t, sivs = [x, y], params = [Du, Dw, χ, a, b]))
    for (name, wf, fields, p) in (("(ii-b)", iib, [:u], PV), ("two-field", two, [:u, :w], [1.0, 20.0, 0.3, 0.1, 0.9]))
        setup = mesh_setup(Triangle, 2, 30; fields)
        fused, plain = emit_kernels(wf), emit_kernels(wf; coeffs = false)
        Mf, Kf, Ff = operators(setup)
        Mp, Kp, Fp = operators(setup)
        tf = best_time(() -> assemble_linear!(Mf, Kf, Ff, setup.ctx, fused, p))
        tp = best_time(() -> assemble_linear!(Mp, Kp, Fp, setup.ctx, plain, p))
        @info "$name P2 on 30×30" coeffs_ms = 1.0e3tf f_ms = 1.0e3tp ratio = tf / tp
        @test tf / tp ≤ CONTRACTION_GATE skip = INSTRUMENTED
    end
end

# Kernels no other testset generates, so their first calls compile the driver for new kernel types.
function first_call_kernels()
    linear = chain(
        [Dt(U) ~ Dx(k * Dx(U)) + Dy(k * Dy(U)) + x^2 + 2], BC[]; depvars = [U], t, sivs = [x, y], params = [k, α, β, h]
    ).kernels
    nonlinear = chain(
        [0 ~ Dx((2 + U^2) * Dx(U)) + Dy((2 + U^2) * Dy(U)) + 1], BC[]; depvars = [U], t, sivs = [x, y]
    ).kernels
    return linear, nonlinear
end

@testset "first call against warm time, assemble_linear! and residual!" begin
    linear, nonlinear = first_call_kernels()
    M, K, F = operators(SETUP)
    op = NonlinearOperator(SETUP.ctx, nonlinear)
    u, r = rand(Xoshiro(2), ndofs(SETUP.dh)), zeros(ndofs(SETUP.dh))
    assemble() = assemble_linear!(M, K, F, SETUP.ctx, linear, PV)
    residual() = residual!(r, op, u, P0, 0.0)
    first_linear, first_residual = @elapsed(assemble()), @elapsed(residual())
    warm_linear, warm_residual = best_time(assemble), best_time(residual)
    @info "first call against warm on 100×100 P1 (s)" first_linear warm_linear first_residual warm_residual
    @test first_linear ≤ 60.0 && first_residual ≤ 60.0      # loose: catches a codegen blow-up, not drift
end

# Runs `script` in a fresh process and returns the number it prints. Both modes of `workload` set `package`'s
# PrecompileTools `precompile_workload` preference explicitly in a temporary environment placed FIRST on the load path:
# preferences from earlier environments take precedence, so a value in the active project's LocalPreferences.toml cannot
# override either mode. The two values precompile separate caches, which the first run of each builds while loading.
function time_in_fresh_process(script; workload::Bool, package = Base.PkgId(FiniteElementMethod), flags = ``)
    return mktempdir() do dir
        write(joinpath(dir, "Project.toml"), "[extras]\n$(package.name) = \"$(package.uuid)\"\n")
        write(joinpath(dir, "LocalPreferences.toml"), "[$(package.name)]\nprecompile_workload = $workload\n")
        cmd = `$(Base.julia_cmd()) $flags --startup-file=no --project=$(Base.active_project()) -e $script`
        return parse(Float64, readchomp(addenv(cmd, "JULIA_LOAD_PATH" => "$dir:@:@stdlib")))
    end
end

# Time to first assembly in a fresh process, after `using FiniteElementMethod`, for kernels the precompile
# workload did not generate (`workload_chain` with another `k` on another grid).
function time_to_first_assembly(; workload::Bool)
    script = """
    using FiniteElementMethod
    print(@elapsed FiniteElementMethod.workload_chain(3.7; nel = 4))
    """
    return time_in_fresh_process(script; workload)
end

@testset "cold latency: time to first assembly with and without the precompile workload" begin
    with, without = time_to_first_assembly(; workload = true), time_to_first_assembly(; workload = false)
    @info "time to first assembly in a fresh process (s)" with without ratio = with / without
    # Coverage instrumentation (the child inherits it) invalidates the cached specializations: 33 s against 35 s on 1.12
    # and 18 s against 23 s on 1.10, but 0.6 s against 6 to 13 s uninstrumented on both.
    @test with ≤ 0.5 * without skip = INSTRUMENTED        # measured 0.51 s against 14.4 s (0.04); slack for a busy box
    @test with ≤ 10.0 skip = INSTRUMENTED
end

# Total time of a session's first linear and first nonlinear `DFBDF` solve, for heat problems the OrdinaryDiffEqBDF
# extension's workload does not build (another grid and source). `discretize` is not timed. The preference is the
# extension's own, so the package's workloads stay on in both modes. The child turns coverage off, which it would
# otherwise inherit, so that this gate also holds in CI's coverage run. It turns package images on as well: on Julia
# 1.10 coverage turns them off in the parent and `Base.julia_cmd()` passes `--pkgimages=no` on, which discards the
# native code the workload caches, and compiled modules, without which the workload is never cached.
function time_to_first_solves(; workload::Bool)
    script = """
    using FiniteElementMethod, ModelingToolkit, DomainSets, OrdinaryDiffEqBDF
    using ModelingToolkit: t_nounits as t
    using Ferrite: generate_grid, Triangle
    using SciMLBase: successful_retcode
    using Test
    @variables x y u(..)
    Ω = MeshDomain(generate_grid(Triangle, (4, 4)))
    sides = boundarypiece.(Ω, (:left, :right, :bottom, :top))
    U = u(t, x, y)
    lap = Differential(x)(Differential(x)(U)) + Differential(y)(Differential(y)(U))
    bcs = [[u(t, Γ) ~ 0 for Γ in sides]; u(0, x, y) ~ 0]
    domains = [(x, y) ∈ Ω, t ∈ Interval(0.0, 0.1)]
    seconds = map((2, 2 - U^3)) do source
        @named sys = PDESystem([Differential(t)(U) ~ lap + source], bcs, domains, [t, x, y], [U], [])
        prob = discretize(sys, FEMDiscretization(Ω, t))
        elapsed = @elapsed sol = solve(prob, DFBDF())
        @test successful_retcode(sol)
        elapsed
    end
    print(sum(seconds))
    """
    extension = Base.get_extension(FiniteElementMethod, :FiniteElementMethodOrdinaryDiffEqBDFExt)
    return time_in_fresh_process(script; workload, package = Base.PkgId(extension), flags = `--code-coverage=none --pkgimages=yes --compiled-modules=yes`)
end

@testset "cold latency: first DFBDF solves with and without the extension's precompile workload" begin
    with, without = time_to_first_solves(; workload = true), time_to_first_solves(; workload = false)
    @info "first linear and nonlinear DFBDF solve in a fresh process (s)" with without ratio = with / without
    # Dropping either of the workload's two problems leaves about 3 s here, so the ratio gate fails for that as well as
    # for no workload at all.
    # A global `[PrecompileTools] precompile_workloads = false` turns the workload off in both modes: nothing to compare.
    PT = Base.get_extension(FiniteElementMethod, :FiniteElementMethodOrdinaryDiffEqBDFExt).PrecompileTools
    disabled = !PT.load_preference(PT, "precompile_workloads", true)
    @test with ≤ 0.2 * without skip = disabled
    @test with ≤ 2.0 skip = disabled
end

# Time of the first projected-gradient read of a DFBDF solution in a fresh process, for the heat solution
# u = x + 2y + 3t, which P1 holds exactly. The saved field is read first, so the time is that of the projection path
# alone; the script throws, and so does the testset, if a read disagrees with u.
const FIRST_GRADIENT_SCRIPT = """
using FiniteElementMethod, ModelingToolkit, DomainSets, Test
using Ferrite: Triangle, Vec, generate_grid
using ModelingToolkit: PDESystem, @named, t_nounits as t
using OrdinaryDiffEqBDF: DFBDF
using SciMLBase: discretize, solve

@variables x y u(..)
Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
Ω = MeshDomain(generate_grid(Triangle, (4, 4), Vec(0.0, 0.0), Vec(1.0, 1.0)))
sides = boundarypiece.(Ω, (:left, :right, :bottom, :top))
exact(t, x, y) = x + 2y + 3t
U = u(t, x, y)
@named heat = PDESystem(
    [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U)) + 3], [[u(t, Γ) ~ exact(t, x, y) for Γ in sides]; u(0, x, y) ~ exact(0, x, y)],
    [(x, y) ∈ Ω, t ∈ Interval(0.0, 1.0)], [t, x, y], [U], []
)
sol = solve(discretize(heat, FEMDiscretization(Ω, t)), DFBDF(); abstol = 1.0e-10, reltol = 1.0e-10)

@test maximum(abs, sol[U] .- exact.(sol.t, sol[x]', sol[y]')) ≤ 1.0e-6
∂ₓU = Dx(U)
seconds = @elapsed ∂ₓu = sol[∂ₓU]
@test maximum(abs, ∂ₓu .- 1) ≤ 1.0e-6
s = (sol.t[end - 1] + sol.t[end]) / 2
@test sol(s, 0.3, 0.6; dv = U) ≈ exact(s, 0.3, 0.6) atol = 1.0e-6
ss, xs, ys = [0.25, 0.8], [0.1, 0.55, 0.9], [0.2, 0.7]
@test sol(ss, xs, ys; dv = U) ≈ [exact(a, b, c) for a in ss, b in xs, c in ys] atol = 1.0e-6
print(seconds)
"""

@testset "cold latency: first projected gradient of a DFBDF solution" begin
    nprocs = INSTRUMENTED ? 1 : 3     # instrumented, only the reads are checked
    first_read(workload) = minimum(time_in_fresh_process(FIRST_GRADIENT_SCRIPT; workload) for _ in 1:nprocs)
    with, without = first_read(true), first_read(false)
    @info "first projected gradient of a DFBDF solution in a fresh process (s)" with without ratio = with / without
    # Measured 0.048 to 0.090 s against 0.89 to 1.11 s (ratio about 0.05); without `workload_solution()` in the
    # precompile workload, 0.83 to 0.99 s (ratio about 1).
    @test with ≤ 0.35 * without skip = INSTRUMENTED
end
