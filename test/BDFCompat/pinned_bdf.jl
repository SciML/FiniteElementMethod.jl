# The checks run in a fresh process: under GROUP=Everything this one has already loaded a newer OrdinaryDiffEqBDF.
# The environment sits in `pinned/` so that SciMLTesting does not switch this process to it for the later groups.
checks = joinpath(@__DIR__, "pinned", "checks.jl")
@test success(pipeline(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $checks`; stdout, stderr))
