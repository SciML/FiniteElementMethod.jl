module FiniteElementMethodKrylovKitExt

using FiniteElementMethod: FiniteElementMethod, KrylovKitEigensolver
using KrylovKit: eigsolve

function FiniteElementMethod._eigsolve(::KrylovKitEigensolver, op, x0, nev; krylovdim, tol, maxiter)
    # Silent: an invariant subspace smaller than nev is expected for repeated eigenvalues, and the caller restarts.
    vals, vecs, info = eigsolve(op, x0, nev, :LM; ishermitian = false, krylovdim, tol, maxiter, verbosity = 0)
    info.converged < min(nev, length(vals)) && @warn "KrylovKit.eigsolve converged $(info.converged) of $nev eigenpairs"
    return vals, vecs
end

end # module
