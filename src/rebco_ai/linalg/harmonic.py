"""One solve in the frequency domain for the compressed models: (R + i w L) x = rhs.

R is sparse (resistances, and whatever else is sparse and real), L is applied as an operator and has a sparse near
part L_near. GMRES is the package's (``linalg.gmres``: preconditioned from the right, stopping on the true residual,
a basis by memory, further passes from the iterate where memory is short). Until 0.122.8 the sheets and the volume
conductor each had this solve, with different preconditioners; ``pre`` names them.
"""

import numpy as np

from .factor import factorize, splu
from .gmres import basis_size, fgmres_continued

__all__ = ["harmonic_solve"]


def harmonic_solve(R, L_near, apply_L, w, rhs, tol=1e-8, passes=4, pre="real", real_factor=None):
    """x with (R + i w L) x = rhs. apply_L(v) -> L v for a complex vector v. Returns (x, iterations, converged,
    relative residual).

    pre = "real":    the REAL matrix R + w L_near, factorised once and applied to the real and the imaginary part.
                     For a volume conductor it is symmetric positive definite (``real_factor`` is then the
                     caller's factorisation for such a matrix).
    pre = "complex": R + i w L_near, the system's own near part, factorised in complex arithmetic.

    Which is better is measured, per model, in ``docs/dev/ALGORITHMS.md`` section 10 (0.122.8)."""
    if pre == "real":
        P = (R + w * L_near).tocsc()
        lu = real_factor(P) if real_factor is not None else factorize(P, lambda: splu(P, permc_spec="COLAMD"))
        M = lambda v: lu.solve(np.ascontiguousarray(v.real)) + 1j * lu.solve(np.ascontiguousarray(v.imag))
    elif pre == "complex":
        P = (R + 1j * w * L_near).tocsc()
        M = factorize(P, lambda: splu(P, permc_spec="COLAMD")).solve  # dense LAPACK where the near field is dense enough
    else:
        raise ValueError(f"harmonic_solve: pre must be 'real' or 'complex', not {pre!r}")
    A = lambda v: R @ v + 1j * w * apply_L(v)
    x, its, ok, res, _ = fgmres_continued(A, M, rhs, eta=tol, m=basis_size(len(rhs), itemsize=16), atol=0.0, passes=passes)
    return x, its, ok, res
