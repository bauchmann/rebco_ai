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
"""

import numpy as np
from scipy.linalg import solve_triangular


def fgmres(op, pre, b, eta=1e-6, m=40, atol=0.0, xp=np):
    """Solve A y = b by flexible GMRES from a zero start, without restart.

    op(v): A v, in double precision.  pre(v): an approximation of inv(A) v; any precision, need not be linear.
    Stops when the residual |b - A y|_2 <= max(eta |b|_2, atol), or after m iterations. Give ``atol`` wherever
    b can be a residual that is already converged: a purely relative target is then an absolute one below the
    rounding floor of op, which no iteration count reaches.
    Returns (y, iterations, converged, relative residual). ``converged`` False is a real failure: the caller
    must act on it (a discarded flag is how an inexact correction goes unnoticed).
    Arnoldi with two Gram-Schmidt passes, so the recursive residual is the true one to rounding.
    Memory: 2 (m + 1) vectors.
    xp: the array library of b, the Krylov vectors, op and pre (numpy; cupy to keep them on a GPU, where pre is the
    caller's wrapper of a host solve). The small Hessenberg problem stays on the host either way; y is in xp.
    """
    n = len(b)
    beta = float(xp.linalg.norm(b))
    if beta == 0.0:
        return xp.zeros(n), 0, True, 0.0
    if not np.isfinite(beta):
        return xp.full(n, np.nan), 0, False, np.nan
    target = max(eta * beta, atol)
    if beta <= atol:
        return xp.zeros(n), 0, True, 1.0
    host = np.asarray if xp is np else xp.asnumpy
    V = xp.empty((m + 1, n))
    Z = xp.empty((m, n))
    H = np.zeros((m + 1, m))
    cs = np.empty(m)
    sn = np.empty(m)
    g = np.zeros(m + 1)
    g[0] = beta
    V[0] = b / beta
    ok = False
    kk = 0
    for k in range(m):
        Z[k] = pre(V[k])
        w = op(Z[k])
        Vk = V[: k + 1]
        h = Vk @ w
        w = w - h @ Vk
        h2 = Vk @ w
        w -= h2 @ Vk
        h += h2
        hn = float(xp.linalg.norm(w))
        if not np.isfinite(hn):
            return xp.full(n, np.nan), k + 1, False, np.nan
        H[: k + 1, k] = host(h)
        for i in range(k):  # the previous Givens rotations, then a new one
            a = cs[i] * H[i, k] + sn[i] * H[i + 1, k]
            H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
            H[i, k] = a
        rr = float(np.hypot(H[k, k], hn))
        if rr == 0.0:  # A z_k lies in the span already and adds nothing: singular operator or preconditioner
            break
        kk = k + 1
        cs[k], sn[k] = H[k, k] / rr, hn / rr
        H[k, k] = rr
        g[k + 1] = -sn[k] * g[k]
        g[k] = cs[k] * g[k]
        if abs(g[k + 1]) <= target:
            ok = True
            break
        if hn == 0.0:  # the Krylov space is exhausted without reaching the target
            break
        V[k + 1] = w / hn
    if kk == 0:
        return xp.zeros(n), 0, False, 1.0
    c = solve_triangular(H[:kk, :kk], g[:kk], check_finite=False)
    return (c if xp is np else xp.asarray(c)) @ Z[:kk], kk, ok, abs(g[kk]) / beta
