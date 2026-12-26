"""Flexible GMRES for Newton corrections, written for a preconditioner that is good but not exact: a stale
inverse, held and applied in single precision.

Why flexible, right-preconditioned. Two properties are needed, and this is the variant that has both.

1. The quantity the iteration minimises, and stops on, is the TRUE residual |b - A y| of the system it was
   given. A left-preconditioned iteration stops on |P (b - A y)| instead, which equals the error of y only
   while P is close to the inverse of A. With a stale P and a Newton matrix whose condition number had jumped
   to 1e9-1e13, that estimate reported six digits on updates that were wrong by their own size, and Newton
   stalled on them (measured on the PSI stack at 500 A per tape, docs/dev/PROFILE_2D.md). With the true
   residual a poor preconditioner costs iterations and is seen; it cannot fake convergence.
2. The preconditioner need not be a fixed linear operator. The vectors z_k = P v_k are stored as computed and
   the solution is assembled from them, so A Z_k = V_{k+1} H_k holds to double-precision rounding whatever P
   did: a single-precision product (rounding error 6e-8, which is not linear in its argument) is allowed.
   Plain right-preconditioned GMRES would form the solution as P (V c) and need P linear to 1e-16.

Why no restart. A restarted iteration throws away exactly the directions that converge slowly: on a compressed 2D
winding the research code's restart at 60 cost 36 % more iterations at 6080 unknowns and failed outright at 9120,
and the correction that had not converged went back to Newton unnoticed (the parent repository's notes). So the
basis is as long as the caller's memory allows (``m``), and where that is not enough the caller goes on from the
iterate with ``x0=``: a continuation that it asks for and counts, not a restart that happens inside.

One GMRES for the package (docs/dev/REORGANISATION.md, package 1): complex systems (the frequency domain) and a
start value are served here since 0.122.1, in place of scipy's restarted ``gmres``.
"""

import numpy as np
from scipy.linalg import solve_triangular


def fgmres(op, pre, b, eta=1e-6, m=40, atol=0.0, xp=np, x0=None):
    """Solve A y = b by flexible GMRES, without restart, from zero or from ``x0``.

    op(v): A v, in double precision.  pre(v): an approximation of inv(A) v; any precision, need not be linear.
    Stops when the residual |b - A y|_2 <= max(eta |b|_2, atol), or after m iterations. Give ``atol`` wherever
    b can be a residual that is already converged: a purely relative target is then an absolute one below the
    rounding floor of op, which no iteration count reaches.
    Returns (y, iterations, converged, relative residual). ``converged`` False is a real failure: the caller
    must act on it (a discarded flag is how an inexact correction goes unnoticed).
    Arnoldi with two Gram-Schmidt passes, so the recursive residual is the true one to rounding.
    Memory: 2 (m + 1) vectors.
    b real or complex: the Krylov vectors take b's type (and x0's), op and pre must return it. A real system is
    solved in the same arithmetic as before complex ones were allowed.
    x0: a start value. The iteration then solves for the correction from r0 = b - A x0 (one more product) and
    returns x0 + correction; the target stays max(eta |b|, atol), measured on b, and the relative residual that
    is returned is |b - A y| / |b|. This is how a caller goes on after m iterations were not enough.
    xp: the array library of b, the Krylov vectors, op and pre (numpy; cupy to keep them on a GPU, where pre is the
    caller's wrapper of a host solve). The small Hessenberg problem stays on the host either way; y is in xp.
    """
    n = len(b)
    if x0 is not None:
        return _from_start(op, pre, b, eta, m, atol, xp, x0)
    cplx = bool(xp.iscomplexobj(b))
    dt = complex if cplx else float
    beta = float(xp.linalg.norm(b))
    if beta == 0.0:
        return xp.zeros(n, dt), 0, True, 0.0
    if not np.isfinite(beta):
        return xp.full(n, np.nan, dt), 0, False, np.nan
    target = max(eta * beta, atol)
    if beta <= atol:
        return xp.zeros(n, dt), 0, True, 1.0
    host = np.asarray if xp is np else xp.asnumpy
    V = xp.empty((m + 1, n), dt)
    Z = xp.empty((m, n), dt)
    H = np.zeros((m + 1, m), dt)
    cs = np.empty(m, dt)  # complex for a complex system: c = H[k, k] / r; the sine stays real, hn is a norm
    sn = np.empty(m)
    g = np.zeros(m + 1, dt)
    g[0] = beta
    V[0] = b / beta
    ok = False
    kk = 0
    for k in range(m):
        Z[k] = pre(V[k])
        w = op(Z[k])
        Vk = V[: k + 1]
        Vh = Vk.conj() if cplx else Vk
        h = Vh @ w
        w = w - h @ Vk
        h2 = Vh @ w
        w -= h2 @ Vk
        h += h2
        hn = float(xp.linalg.norm(w))
        if not np.isfinite(hn):
            return xp.full(n, np.nan, dt), k + 1, False, np.nan
        H[: k + 1, k] = host(h)
        for i in range(k):  # the previous Givens rotations, then a new one
            a = np.conj(cs[i]) * H[i, k] + sn[i] * H[i + 1, k]
            H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
            H[i, k] = a
        rr = float(np.hypot(abs(H[k, k]), hn))
        if rr == 0.0:  # A z_k lies in the span already and adds nothing: singular operator or preconditioner
            break
        kk = k + 1
        cs[k], sn[k] = H[k, k] / rr, hn / rr
        H[k, k] = rr
        g[k + 1] = -sn[k] * g[k]
        g[k] = np.conj(cs[k]) * g[k]
        if abs(g[k + 1]) <= target:
            ok = True
            break
        if hn == 0.0:  # the Krylov space is exhausted without reaching the target
            break
        V[k + 1] = w / hn
    if kk == 0:
        return xp.zeros(n, dt), 0, False, 1.0
    c = solve_triangular(H[:kk, :kk], g[:kk], check_finite=False)
    return (c if xp is np else xp.asarray(c)) @ Z[:kk], kk, ok, abs(g[kk]) / beta


def _from_start(op, pre, b, eta, m, atol, xp, x0):
    """``fgmres`` from a start value: the correction from r0 = b - A x0, with the target measured on b."""
    nb = float(xp.linalg.norm(b))
    r0 = b - op(x0)
    nr = float(xp.linalg.norm(r0))
    if not (np.isfinite(nb) and np.isfinite(nr)):
        return xp.full(len(b), np.nan, r0.dtype), 0, False, np.nan
    target = max(eta * nb, atol)
    if nr <= target:
        return x0 + 0 * r0, 0, True, nr / nb if nb > 0.0 else 0.0
    d, its, ok, rel = fgmres(op, pre, r0, eta=target / nr, m=m, atol=0.0, xp=xp)
    return x0 + d, its, ok, rel * nr / nb if nb > 0.0 else rel


def basis_size(n, itemsize=8, basis_bytes=4e8, m_min=60, m_max=400):
    """How long a Krylov basis of vectors of n numbers may be: ``fgmres`` holds 2 (m + 1) of them. The rule of the
    compressed 2D model since 0.38: by a memory budget, never below ``m_min``, never above ``m_max``, in place of a
    fixed restart length (the iteration count of a preconditioned compressed system grows like sqrt(n), and a basis
    that is shorter than it loses the slow directions). itemsize: 8 for real vectors, 16 for complex ones."""
    return int(np.clip(basis_bytes / (2.0 * itemsize * max(n, 1)), m_min, m_max))


def fgmres_continued(op, pre, b, eta=1e-6, m=40, atol=0.0, passes=1, xp=np, x0=None):
    """``fgmres`` with up to ``passes`` bases of m vectors, each going on from the iterate of the one before (``x0``).

    For the solves that may need more iterations than memory holds vectors. One pass is plain ``fgmres``. A further
    pass is a restart in all but name and costs what a restart costs, so it is the exception that is counted, not
    the scheme: the third value returned is True only if the target max(eta |b|, atol) was reached, and the last
    one says how many passes it took. x0: a start value for the first pass.
    Returns (y, iterations in all, converged, relative residual, passes used)."""
    y, its, ok, rel = fgmres(op, pre, b, eta=eta, m=m, atol=atol, xp=xp, x0=x0)
    used = 1
    while not ok and used < passes and np.isfinite(rel):
        y, k, ok, rel = fgmres(op, pre, b, eta=eta, m=m, atol=atol, xp=xp, x0=y)
        its, used = its + k, used + 1
        if k == 0:
            break
    return y, its, ok, rel, used
