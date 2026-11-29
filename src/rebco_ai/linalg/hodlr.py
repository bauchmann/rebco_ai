"""A hierarchical factorisation of a symmetric kernel matrix plus a sparse matrix: the preconditioner that takes
the WHOLE inductance operator, far field included.

    A = scale K + S          K: a dense symmetric matrix known through its entries (``block(I, J)``)
                             S: sparse and symmetric (a resistive term, contacts), or absent

The format is the hierarchically off-diagonal low-rank one (HODLR: an H-matrix with the weak admissibility
condition). The unknowns are bisected geometrically, along the longest side of their bounding box, down to
leaves of at most ``leaf``. The block between the two halves of a cluster is held as U V^T, to the relative
tolerance ``tol`` (the one accuracy knob); the diagonal blocks of the leaves are dense.

    K = [[K11, V U^T], [U V^T, K22]]     at every node of the tree, K11 and K22 the same again

The inverse is the Woodbury recursion written as a sum. With D = diag(A11, A22), Y1 = inv(A11) V and
Y2 = inv(A22) U,

    inv(A) = inv(D) - [[0, Y1], [Y2, 0]] inv([[1, V^T Y1], [U^T Y2, 1]]) [[Y1^T, 0], [0, Y2^T]]

and inv(D) is the same thing one level down, so that

    inv(A) = (the inverses of the leaves' blocks) - sum over the nodes of (a low-rank term on that node's range)

Every term acts on the ORIGINAL right-hand side: no recursion in the application, no order between the terms.
Only Y1, Y2 and a small matrix per node are kept, which is as much as U and V themselves take.

Why this format here, and not blocks that are low rank only when far apart (strong admissibility, the textbook
H-LU). Measured on the scaled inductance matrices (``docs/dev/PERFORMANCE.md``): the rank of the block between
two halves is about the number of unknowns next to the cut, at 1e-2, and 1.6 times that at 1e-3. A cross-section
of tapes (2D) has few such unknowns: 85 at 4560 unknowns and 137 at 9120 at 1e-3, growing like sqrt(N). A
winding or a cable in 3D is long and thin, and a cut across it meets a cross-section's worth of unknowns however
long it is. With ranks like these the arithmetic is a few large matrix products (BLAS 3), where the strongly
admissible format needs millions of small truncated additions. The price: a conductor that fills a volume
compactly (a block of stacked tapes as wide as it is long, a solid) has N^(2/3) unknowns at its cuts, and time
and memory then grow like N^2 and N^(5/3). ``megabytes`` and ``ranks`` say where a case stands.

What depends on what. K's compression is done once (``Hodlr``): it does not know the time step. A factorisation
(``Hodlr.factor``) is for one ``scale`` (1 / dt) and one S; it is redone when either changes by more than the
preconditioned iteration count tolerates, which is the caller's rule.

Two things the accuracy depends on, both found the hard way. (1) Scaling: K is compressed with a unit
diagonal, and the matrix that is factorised is scaled to one again; a tolerance relative to a block otherwise
resolves only the largest kind of unknown in it. (2) A saddle point: unknowns that only make an invertible block
TOGETHER (a current potential and the voltage at the same node) must not be separated by a cut (``groups``).

The blocks are compressed by cross approximation on the entries. A cut passes between neighbours, so the block is
NOT smooth near it, and the usual stopping test (the last cross is small) can be met while rows next to the cut
are still unresolved. Two guards: the test must hold for two crosses in a row, and a fixed random sample of rows,
whose residual is followed from the start, must confirm it; the worst of them is the next pivot if it does not.
"""

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from numba.extending import get_cython_function_address

__all__ = ["BLAS3", "Hodlr", "HodlrInverse", "cross_approximation"]

# How many multiply-adds of a dense matrix product (which is what a factorisation is made of) cost as much time as
# one of an indexed product (an H-matrix or sparse product): the factorisation's work is divided by this where a
# caller weighs it against iterations (``HodlrInverse.factor_cost``). A counted measure, so that a run does not
# depend on the load of the machine. The ratio itself is measured: on the 2D block coil at 15 200 unknowns a
# factorisation with its 76 Schur-complement solves takes 0.04 s and an iteration 0.03 s, on four threads
# (``docs/dev/PERFORMANCE.md``); counted, they are 1.4e9 and 1.2e8 multiply-adds.
BLAS3 = 10.0


def cross_approximation(row, col, m, n, tol, seed=0, patience=2, nref=16):
    """(U (m, k), V (n, k)) with K ~ U V^T to the relative tolerance ``tol`` (Frobenius), for a block given by
    row(i) -> (n,) and col(j) -> (m,). Partial pivoting. ``nref`` rows chosen at random are followed as the
    approximation grows (their residual is kept up to date); it stops when the last ``patience`` crosses were
    below the tolerance AND those rows agree (see the module text), and a reference row that disagrees is the
    next pivot. It also stops when half as many crosses again have added nothing to the rank that a truncation
    at ``tol / 0.3`` keeps (the caller compresses to that and asks for 0.3 of it here). A block that vanishes returns k = 0. The rank is not limited: a block that is not of low rank
    comes back in full."""
    kmax = min(m, n)
    cap = min(kmax, 32)
    U, V = np.empty((m, cap)), np.empty((n, cap))
    used_r, used_c = np.zeros(m, np.bool_), np.zeros(n, np.bool_)
    rng = np.random.default_rng(seed)
    order = rng.permutation(m)  # the reference rows are taken from here, in turn
    nxt = min(m, nref)
    ref = list(order[:nxt])
    R = np.array([np.asarray(row(int(i)), float) for i in ref]).reshape(len(ref), n)  # their residuals
    k = calm = 0
    norm2 = 0.0
    check, kept = 48, -1
    q = int(np.argmax(np.einsum("ij,ij->i", R, R)))  # start on the largest reference row
    i, from_ref = int(ref[q]), q
    while k < kmax:
        r = R[from_ref].copy() if from_ref >= 0 else np.asarray(row(i), float) - U[i, :k] @ V[:, :k].T
        used_r[i] = True
        a = np.abs(r)
        a[used_c] = -1.0
        j = int(np.argmax(a))
        if a[j] > 1e-14 * np.sqrt(abs(norm2) / (m * n)) and a[j] > 1e-300:
            c = np.asarray(col(j), float) - U[:, :k] @ V[j, :k]
            used_c[j] = True
            if k == cap:
                cap = min(kmax, 2 * cap)
                U, V = np.concatenate([U, np.empty((m, cap - k))], axis=1), np.concatenate([V, np.empty((n, cap - k))], axis=1)
            v = r / r[j]
            nu2, nv2 = float(c @ c), float(v @ v)
            norm2 += nu2 * nv2 + (2.0 * float((U[:, :k].T @ c) @ (V[:, :k].T @ v)) if k else 0.0)
            U[:, k], V[:, k] = c, v
            k += 1
            if k == check:  # what the crosses are worth after truncation: stop when more of them add nothing to it
                kt = _truncate(U[:, :k], V[:, :k], tol / 0.3)[0].shape[1]
                if kept >= 0 and kt <= kept + max(2, kept // 32):
                    break
                kept, check = kt, max(k + 16, (3 * k) // 2)
            R -= np.outer(c[ref], v)
            calm = calm + 1 if np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2)) else 0
        else:
            calm = patience  # a dead row: let the reference rows decide
        # a reference row that has been a pivot is spent (its residual is zero): the next unused row replaces it
        for q in range(len(ref)):
            while used_r[ref[q]] and nxt < m:
                cand = int(order[nxt])
                nxt += 1
                if not used_r[cand]:
                    ref[q] = cand
                    R[q] = np.asarray(row(cand), float) - U[cand, :k] @ V[:, :k].T
            if used_r[ref[q]]:
                R[q] = 0.0
        rn = np.einsum("ij,ij->i", R, R)
        if calm >= patience:
            if np.sqrt(rn.sum() * m / len(ref)) <= tol * np.sqrt(abs(norm2)) or rn.max() == 0.0:
                # The random rows agree. They can all lie away from a cut that only a few rows touch (a winding
                # bisected by turn number: one turn in forty), so the rows that carry most of what has been found are
                # asked as well, each against its own size; the first that is not resolved is the next pivot.
                lev = np.einsum("ij,ij->i", U[:, :k], U[:, :k])
                lev[used_r] = -1.0
                bad = -1
                for ii in np.argsort(lev)[::-1][: min(nref, int(np.count_nonzero(lev >= 0.0)))] if k else ():
                    full = np.asarray(row(int(ii)), float)
                    rr = full - U[ii, :k] @ V[:, :k].T
                    if float(rr @ rr) > tol * tol * float(full @ full) and float(rr @ rr) * m > tol * tol * abs(norm2):
                        bad, audit = int(ii), rr
                        break
                if bad < 0:
                    break
                ref.append(bad)
                R = np.vstack([R, audit])
                i, from_ref, calm = bad, len(ref) - 1, 0
                continue
            q = int(np.argmax(rn))
            i, from_ref, calm = int(ref[q]), q, 0
            continue
        a = np.abs(U[:, k - 1])
        a[used_r] = -1.0
        i, from_ref = int(np.argmax(a)), -1
        if a[i] < 0.0:
            break  # every row has been a pivot: the block is reproduced exactly
        if i in ref:
            from_ref = ref.index(i)
    return U[:, :k], V[:, :k]


def _qr(A):
    """Q with orthonormal columns and R with A = Q R, through the PIVOTED factorisation (LAPACK's dgeqp3), the
    columns of R put back in A's order: R is square or wide, not triangular, which nothing here needs.

    Not ``numpy.linalg.qr`` and not ``scipy.linalg.qr`` without pivoting, on purpose. Both call dgeqrf, and Apple's
    Accelerate (macOS 26.5, M5: what numpy and scipy are built on there) writes outside its buffers in dgeqrf for
    about one shape in four between 600 and 1500 rows (599 x 348 is one), whatever workspace it is given above
    the unblocked minimum: measured in C with nothing but Accelerate, ``docs/user/KNOWN_ISSUES.md``. The process
    then goes on with a damaged heap: a crash at the next collection, a hang at exit, or blocks of other ranks. dgeqp3
    and dorgqr did not, on 104 shapes under the guarded allocator."""
    Q, R, P = sla.qr(A, mode="economic", pivoting=True, check_finite=False)
    Rp = np.empty_like(R)
    Rp[:, P] = R
    return Q, Rp


_LAPACK = ctypes.CFUNCTYPE(None, *([ctypes.c_void_p] * 9))  # dgeqp3 and dorgqr both take nine pointers
_geqp3 = _LAPACK(get_cython_function_address("scipy.linalg.cython_lapack", "dgeqp3"))
_orgqr = _LAPACK(get_cython_function_address("scipy.linalg.cython_lapack", "dorgqr"))


@nb.njit(nogil=True)
def _qr_compiled(A):
    """``_qr`` for compiled code: the same two LAPACK routines, called through scipy's pointers. (numba's own
    ``numpy.linalg.qr`` is dgeqrf: see ``_qr``.) A (m, n) -> Q (m, r), R (r, n), r = min(m, n)."""
    m, n = A.shape
    r = min(m, n)
    F = np.asfortranarray(A.copy())
    jp, tau, wq = np.zeros(n, np.int32), np.empty(r), np.empty(1)
    mm, nn, rr, lw, info = np.array([m], np.int32), np.array([n], np.int32), np.array([r], np.int32), np.array([-1], np.int32), np.zeros(1, np.int32)
    _geqp3(mm.ctypes, nn.ctypes, F.ctypes, mm.ctypes, jp.ctypes, tau.ctypes, wq.ctypes, lw.ctypes, info.ctypes)
    lw[0] = max(int(wq[0]), 3 * n + 1)
    work = np.empty(lw[0])
    _geqp3(mm.ctypes, nn.ctypes, F.ctypes, mm.ctypes, jp.ctypes, tau.ctypes, work.ctypes, lw.ctypes, info.ctypes)
    R = np.zeros((r, n))
    for j in range(n):
        for i in range(min(j + 1, r)):
            R[i, jp[j] - 1] = F[i, j]
    lw[0] = -1
    _orgqr(mm.ctypes, rr.ctypes, rr.ctypes, F.ctypes, mm.ctypes, tau.ctypes, wq.ctypes, lw.ctypes, info.ctypes)
    lw[0] = max(int(wq[0]), r)
    work = np.empty(lw[0])
    _orgqr(mm.ctypes, rr.ctypes, rr.ctypes, F.ctypes, mm.ctypes, tau.ctypes, work.ctypes, lw.ctypes, info.ctypes)
    return np.ascontiguousarray(F[:, :r]), R


@nb.njit(nogil=True)
def _recompress(Ut, Vt, k, tol_keep, tol_count):
    """The crosses Ut[:k]^T Vt[:k] again in fewer rows, in place: the singular triplets above ``tol_keep``
    (relative, Frobenius tail). Returns (the new k, how many of them are above ``tol_count``, the sum of the squared
    singular values)."""
    Qu, Ru = _qr_compiled(np.ascontiguousarray(Ut[:k].T))
    Qv, Rv = _qr_compiled(np.ascontiguousarray(Vt[:k].T))
    W, s, Zt = np.linalg.svd(Ru @ np.ascontiguousarray(Rv.T))
    tot2 = np.sum(s * s)
    keep = count = len(s)
    tail = 0.0
    for q in range(len(s) - 1, -1, -1):
        tail += s[q] * s[q]
        if tail <= tol_keep * tol_keep * tot2:
            keep = q
        if tail <= tol_count * tol_count * tot2:
            count = q
    Ut[:keep] = (Qu @ (W[:, :keep] * s[:keep])).T
    Vt[:keep] = (Qv @ np.ascontiguousarray(Zt[:keep].T)).T
    return keep, count, tot2


_CROSS = {}


def _cross_compiled(prep, rowf, colf):
    """``cross_approximation`` compiled, for a block whose entries come from compiled functions:

        ctx = prep(data, rows, cols)                      once per block (index maps, work arrays)
        rowf(data, ctx, rows, cols, i, out)               out (n,) = K[rows[i], cols]
        colf(data, ctx, rows, cols, j, out)               out (m,) = K[rows, cols[j]]

    Returns the compiled function cross(data, rows, cols, wr, wc, tol, order, patience, nref) -> (U (m, k), V (n, k))
    for these three, made once and kept. The entries are scaled by wr[i] wc[j]. The same algorithm as the Python one,
    guards included; the crosses are held one per row of Ut and Vt so that every update runs along memory.
    ``order``: a permutation of the rows, from which the reference rows are taken.

    The three functions are compiled INTO it (they are constants of this closure). It releases the interpreter and
    keeps no state between calls: the blocks of a tree are compressed side by side (``Hodlr(threads=)``)."""
    key = (prep, rowf, colf)
    if key in _CROSS:
        return _CROSS[key]

    @nb.njit(nogil=True)
    def cross(data, rows, cols, wr, wc, tol, order, patience, nref):
        m, n = len(rows), len(cols)
        ctx = prep(data, rows, cols)
        kmax = min(m, n)
        cap = min(kmax, 32)
        Ut, Vt = np.empty((cap, m)), np.empty((cap, n))
        used_r, used_c = np.zeros(m, np.bool_), np.zeros(n, np.bool_)
        nxt = min(m, nref)
        nr = nxt
        ref = np.empty(nr + 64, np.int64)
        ref[:nr] = order[:nr]
        R = np.empty((nr + 64, n))
        lev = np.zeros(m)  # what the crosses so far put on each row: the rows that are audited before stopping
        r, c, full = np.empty(n), np.empty(m), np.empty(n)
        for q in range(nr):
            rowf(data, ctx, rows, cols, ref[q], R[q])
            R[q] *= wr[ref[q]] * wc
        k = 0
        calm = 0
        norm2 = 0.0
        check, kept = 48, -1
        best = -1.0
        from_ref = 0
        for q in range(nr):
            s = np.dot(R[q], R[q])
            if s > best:
                best, from_ref = s, q
        i = ref[from_ref]
        while k < kmax:
            if from_ref >= 0:
                r[:] = R[from_ref]
            else:
                rowf(data, ctx, rows, cols, i, r)
                r *= wr[i] * wc
                if k:
                    r -= np.dot(np.ascontiguousarray(Ut[:k, i]), Vt[:k])
            used_r[i] = True
            j = -1
            am = -1.0
            for jj in range(n):
                if not used_c[jj] and abs(r[jj]) > am:
                    am, j = abs(r[jj]), jj
            if j >= 0 and am > 1e-14 * np.sqrt(abs(norm2) / (m * n)) and am > 1e-300:
                colf(data, ctx, rows, cols, j, c)
                c *= wr * wc[j]
                if k:
                    c -= np.dot(np.ascontiguousarray(Vt[:k, j]), Ut[:k])
                used_c[j] = True
                if k == cap:
                    cap = min(kmax, 2 * cap)
                    Un, Vn = np.empty((cap, m)), np.empty((cap, n))
                    Un[:k], Vn[:k] = Ut[:k], Vt[:k]
                    Ut, Vt = Un, Vn
                r /= r[j]
                nu2, nv2 = np.dot(c, c), np.dot(r, r)
                cr = np.dot(np.dot(Ut[:k], c), np.dot(Vt[:k], r)) if k else 0.0
                norm2 += nu2 * nv2 + 2.0 * cr
                Ut[k], Vt[k] = c, r
                lev += c * c
                k += 1
                if k == check:
                    # What are the crosses worth after truncation? If the last half as many again added (almost) nothing
                    # to that, the tests below are being held up by rows that no longer matter: stop. (Without this the
                    # 20-turn coil's first blocks took 1706 and 2301 crosses for 369 and 456 kept, at a cost that goes as k^2.)
                    # They are also replaced by their own truncation, a tenth below what is asked for: partial pivoting
                    # takes three crosses per column kept on a block that is not smooth, and every update costs k.
                    k, kt, norm2 = _recompress(Ut, Vt, k, 0.1 * tol, tol / 0.3)
                    lev[:] = 0.0
                    for q in range(k):
                        lev += Ut[q] * Ut[q]
                    if kept >= 0 and kt <= kept + max(2, kept // 32):
                        break
                    kept, check = kt, k + max(32, k // 2)
                for q in range(nr):
                    R[q] -= c[ref[q]] * r
                calm = calm + 1 if np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2)) else 0
            else:
                calm = patience
            rsum = 0.0
            rmax = -1.0
            qmax = 0
            for q in range(nr):
                while used_r[ref[q]] and nxt < m:
                    cand = order[nxt]
                    nxt += 1
                    if not used_r[cand]:
                        ref[q] = cand
                        rowf(data, ctx, rows, cols, cand, R[q])
                        R[q] *= wr[cand] * wc
                        if k:
                            R[q] -= np.dot(np.ascontiguousarray(Ut[:k, cand]), Vt[:k])
                if used_r[ref[q]]:
                    R[q] = 0.0
                s = np.dot(R[q], R[q])
                rsum += s
                if s > rmax:
                    rmax, qmax = s, q
            if calm >= patience:
                if np.sqrt(rsum * m / nr) <= tol * np.sqrt(abs(norm2)) or rmax == 0.0:
                    bad = -1
                    if k:
                        cand_lev = np.where(used_r, -1.0, lev)
                        for ii in np.argsort(cand_lev)[::-1][:nref]:
                            if cand_lev[ii] < 0.0:
                                break
                            rowf(data, ctx, rows, cols, ii, full)
                            full *= wr[ii] * wc
                            f2 = np.dot(full, full)
                            full -= np.dot(np.ascontiguousarray(Ut[:k, ii]), Vt[:k])
                            r2 = np.dot(full, full)
                            if r2 > tol * tol * f2 and r2 * m > tol * tol * abs(norm2):
                                bad = ii
                                break
                    if bad < 0:
                        break
                    if nr == len(ref):
                        refn, Rn = np.empty(2 * nr, np.int64), np.empty((2 * nr, n))
                        refn[:nr], Rn[:nr] = ref, R
                        ref, R = refn, Rn
                    ref[nr], R[nr] = bad, full
                    i, from_ref, calm = bad, nr, 0
                    nr += 1
                    continue
                i, from_ref, calm = ref[qmax], qmax, 0
                continue
            i = -1
            am = -1.0
            for ii in range(m):
                if not used_r[ii] and abs(Ut[k - 1, ii]) > am:
                    am, i = abs(Ut[k - 1, ii]), ii
            if i < 0:
                break
            from_ref = -1
            for q in range(nr):
                if ref[q] == i:
                    from_ref = q
        return np.ascontiguousarray(Ut[:k].T), np.ascontiguousarray(Vt[:k].T)

    _CROSS[key] = cross
    return cross


def _truncate(U, V, tol):
    """U V^T again, with the fewest columns that keep it to ``tol`` (relative, Frobenius): QR of both, SVD of
    the small product. The singular values go to U."""
    k = U.shape[1]
    if k == 0:
        return U, V
    Qu, Ru = _qr(U)
    Qv, Rv = _qr(V)
    W, s, Zt = np.linalg.svd(Ru @ Rv.T)
    tail = np.sqrt(np.cumsum(s[::-1] ** 2))[::-1]  # tail[q] = |s[q:]|
    keep = int(np.count_nonzero(tail > tol * tail[0])) if tail[0] > 0.0 else 0
    return np.ascontiguousarray(Qu @ (W[:, :keep] * s[:keep])), np.ascontiguousarray(Qv @ Zt[:keep].T)


class Hodlr:
    """K in the hierarchical off-diagonal low-rank format.

    X        (N, d) positions of the unknowns, for the bisection
    block    callable(I, J) -> K[I][:, J] as a dense array, I and J index arrays in the ORIGINAL numbering.
             It is asked for single rows, single columns and the leaves' diagonal blocks.
    leaf     largest leaf
    tol      relative tolerance of every off-diagonal block (Frobenius)
    kernel   (prep, rowf, colf, data), optional: compiled functions for the rows and columns of a block, with the
             signatures of ``_cross_compiled``. The off-diagonal blocks are then compressed by compiled code, in
             ``threads`` threads (it releases the interpreter); ``block`` is still asked for the leaves' diagonal
             blocks. This is where the set-up time is: one cross at a time through Python took 342 s on a coil
             of 31 214 unknowns (``docs/dev/PERFORMANCE.md``).
    groups   (N,) integers, optional: unknowns with the same number are never separated by a cut (give them the
             same position). For unknowns of different kinds at one mesh node, where the matrix that will be
             factorised is a saddle point between them (a current potential and the voltage it works against):
             a diagonal block that holds one without the other is nearly singular beside its coupling to the
             rest, and the Woodbury recursion then loses digits (measured: 1e-2 left of 1e-9, ``PERFORMANCE.md``).
    """

    def __init__(self, X, block, leaf=128, tol=1e-3, verbose=False, groups=None, kernel=None, threads=1):
        t0 = time.time()
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        N = len(X)
        self.N, self.tol, self.leaf = N, float(tol), int(leaf)
        perm = np.arange(N)
        gid = np.arange(N) if groups is None else np.asarray(groups, np.int64)
        leaves, nodes = [], []  # (a, b); (a, m, b, the children's node and leaf ranges, level)

        def build(a, b, level):
            n0, l0 = len(nodes), len(leaves)
            if b - a <= leaf:
                leaves.append((a, b))
                return
            P = X[perm[a:b]]
            ax = int(np.argmax(P.max(axis=0) - P.min(axis=0)))
            perm[a:b] = perm[a:b][np.lexsort((gid[perm[a:b]], P[:, ax]))]
            m = (a + b) // 2
            if groups is not None:  # the cut nearest the middle that separates no group
                g = gid[perm[a:b]]
                cuts = np.nonzero(g[1:] != g[:-1])[0] + 1
                if len(cuts) == 0:
                    leaves.append((a, b))
                    return
                m = a + int(cuts[np.argmin(np.abs(cuts - (b - a) // 2))])
            build(a, m, level + 1)
            nm, lm = len(nodes), len(leaves)
            build(m, b, level + 1)
            # the first half is made of the nodes n0:nm and the leaves l0:lm, the second of nm:(this one) and lm:l1
            nodes.append((a, m, b, n0, nm, l0, lm, len(leaves), level))

        build(0, N, 0)
        self.perm, self.leaves, self.nodes = perm, leaves, nodes
        # K is compressed as w K w with w = 1 / sqrt(diag K): unit diagonal. A block's tolerance is relative to the
        # block, and without the scaling a block that mixes unknowns of different kinds (stream function and
        # potential, a fine and a coarse sheet) resolves the large ones only.
        Ds, w = [], np.ones(N)
        for a, b in leaves:
            I = perm[a:b]
            Dl = np.asarray(block(I, I), float)
            d = np.diag(Dl)
            w[a:b] = np.where(d > 0.0, 1.0 / np.sqrt(np.where(d > 0.0, d, 1.0)), 1.0)
            Ds.append(0.5 * (Dl + Dl.T))
        big = w[np.isfinite(w) & (w != 1.0)]
        w[w == 1.0] = np.median(big) if len(big) else 1.0  # an unknown outside K: any scale will do, a typical one
        self.w = w  # in the bisection's order
        self.D = [w[a:b, None] * Dl * w[None, a:b] for (a, b), Dl in zip(leaves, Ds, strict=True)]

        def compress(q):
            a, m, b = nodes[q][:3]
            rows, cols, wr, wc = perm[m:b], perm[a:m], w[m:b], w[a:m]
            if kernel is None:
                U, V = cross_approximation(lambda i: np.asarray(block(rows[i : i + 1], cols), float).ravel() * (wr[i] * wc),
                                           lambda j: np.asarray(block(rows, cols[j : j + 1]), float).ravel() * (wr * wc[j]), b - m, m - a, 0.3 * self.tol, seed=q)  # fmt: skip
            else:
                U, V = _cross_compiled(kernel[0], kernel[1], kernel[2])(kernel[3], np.ascontiguousarray(rows, np.int64), np.ascontiguousarray(cols, np.int64),
                                       np.ascontiguousarray(wr), np.ascontiguousarray(wc), 0.3 * self.tol, np.random.default_rng(q).permutation(b - m), 2, 16)  # fmt: skip
            return _truncate(U, V, self.tol)

        order = sorted(range(len(nodes)), key=lambda q: nodes[q][2] - nodes[q][0])  # smallest first: it compiles on that one
        UV = [None] * len(nodes)
        if kernel is not None and threads > 1 and len(nodes) > 1:
            UV[order[0]] = compress(order[0])
            with ThreadPoolExecutor(threads) as ex:
                for q, r in zip(order[:0:-1], ex.map(compress, order[:0:-1]), strict=True):  # then the largest first
                    UV[q] = r
        else:
            for q in order:
                UV[q] = compress(q)
        self.U, self.V = [u for u, _ in UV], [v for _, v in UV]
        self.ranks = np.array([U.shape[1] for U in self.U], np.int64)
        self.levels = np.array([nd[-1] for nd in nodes], np.int64)
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  Hodlr: N = {N}, {len(leaves)} leaves, {len(nodes)} blocks, largest rank {self.ranks.max() if len(nodes) else 0}, "
                  f"{self.megabytes():.0f} MB, set up in {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def megabytes(self):
        return (sum(D.size for D in self.D) + sum(U.size + V.size for U, V in zip(self.U, self.V, strict=True))) * 8 / 1e6

    def rank_by_level(self):
        """Largest rank at each level of the tree, from the root's block down."""
        if not len(self.nodes):
            return []
        return [int(self.ranks[self.levels == lv].max()) for lv in range(int(self.levels.max()) + 1)]

    def info(self):
        return dict(unknowns=self.N, leaves=len(self.leaves), leaf=self.leaf, tol=self.tol, ranks_by_level=self.rank_by_level(),
                    megabytes=round(self.megabytes(), 1), setup_s=round(self.t_setup, 2))  # fmt: skip

    def apply(self, B):
        """K B in this format (the approximation itself), B (N,) or (N, k) in the original numbering. For tests."""
        one = B.ndim == 1
        Bp = np.asarray(B[:, None] if one else B, float)[self.perm] / self.w[:, None]
        Y = np.empty_like(Bp)
        for (a, b), D in zip(self.leaves, self.D, strict=True):
            Y[a:b] = D @ Bp[a:b]
        for (a, m, b, *_rest), U, V in zip(self.nodes, self.U, self.V, strict=True):
            Y[m:b] += U @ (V.T @ Bp[a:m])
            Y[a:m] += V @ (U.T @ Bp[m:b])
        out = np.empty_like(Y)
        out[self.perm] = Y / self.w[:, None]
        return out[:, 0] if one else out

    def factor(self, scale=1.0, S=None):
        """The inverse of scale K + S as a ``HodlrInverse``. S: sparse symmetric (N, N) in the original
        numbering, or a 1D array (a diagonal), or None. Raises numpy.linalg.LinAlgError if a block that must be
        inverted is singular."""
        return HodlrInverse(self, scale, S)


class HodlrInverse:
    """inv(scale K + S) for a ``Hodlr`` K, applied by ``solve``. See the module text for the form."""

    def __init__(self, h, scale=1.0, S=None):
        t0 = time.time()
        self.h, self.scale = h, float(scale)
        self.work = 0.0  # multiply-adds, counted (not timed, so that a caller's rule does not depend on the machine's load)
        perm = h.perm
        diag = None
        if S is not None and not sp.issparse(S):
            diag, S = np.asarray(S, float)[perm], None
        Sp = None if S is None else sp.csr_matrix(S)[perm][:, perm].tocsr()
        # Everything below is in scaled unknowns, f A f with |diagonal| one: f = 1 / sqrt|diag(scale K + S)|. K came
        # scaled by h.w already (w K w has a unit diagonal), so its blocks take g = f / w.
        dA = scale / h.w**2 + (diag if diag is not None else Sp.diagonal() if Sp is not None else 0.0)
        f = 1.0 / np.sqrt(np.where(dA != 0.0, np.abs(dA), 1.0))
        g = f / h.w
        self.f = f
        if diag is not None:
            diag = diag * f * f
        if Sp is not None:
            Sp = (sp.diags(f) @ Sp @ sp.diags(f)).tocsr()
        self.Dinv = []
        for (a, b), D in zip(h.leaves, h.D, strict=True):
            A = scale * (g[a:b, None] * D * g[None, a:b])
            if diag is not None:
                A[np.diag_indices(b - a)] += diag[a:b]
            if Sp is not None:
                A += Sp[a:b][:, a:b].toarray()
            self.Dinv.append(sla.inv(A, check_finite=False, overwrite_a=True))
        self.Y1, self.Y2, self.G1, self.G2, self.Sci = [], [], [], [], []
        self.ranks = np.zeros(len(h.nodes), np.int64)
        for q, (a, m, b, n0, nm, l0, lm, l1, _lev) in enumerate(h.nodes):
            U, V = scale * (g[m:b, None] * h.U[q]), g[a:m, None] * h.V[q]
            if Sp is not None:
                S21 = Sp[m:b][:, a:m]
                if S21.nnz:  # exactly, as (columns of the block) x (unit vectors), or the same by rows
                    S21c = S21.tocsc()
                    jc, ir = np.nonzero(np.diff(S21c.indptr))[0], np.nonzero(np.diff(S21.indptr))[0]
                    if len(jc) <= len(ir):
                        E = np.zeros((m - a, len(jc)))
                        E[jc, np.arange(len(jc))] = 1.0
                        U, V = np.concatenate([U, S21c[:, jc].toarray()], axis=1), np.concatenate([V, E], axis=1)
                    else:
                        E = np.zeros((b - m, len(ir)))
                        E[ir, np.arange(len(ir))] = 1.0
                        U, V = np.concatenate([U, E], axis=1), np.concatenate([V, S21[ir].toarray().T], axis=1)
            r = U.shape[1]
            self.ranks[q] = r
            Y1 = self._apply(a, n0, nm, l0, lm, V)
            Y2 = self._apply(m, nm, q, lm, l1, U)
            G1, G2 = V.T @ Y1, U.T @ Y2
            self.Y1.append(Y1)
            self.Y2.append(Y2)
            self.G1.append(G1)
            self.G2.append(G2)
            self.Sci.append(sla.inv(np.eye(r) - G2 @ G1, check_finite=False) if r else np.zeros((0, 0)))
        self.t_factor = time.time() - t0
        self.factor_work = self.work + sum(4.0 * r**3 + (Y1.size + Y2.size) * r for r, Y1, Y2 in zip(self.ranks, self.Y1, self.Y2, strict=True))
        self.solve_work = 2.0 * self.megabytes() * 1e6 / 8.0  # per right-hand side
        self.factor_cost = self.factor_work / BLAS3  # in the currency of an iteration: see ``BLAS3``

    def _apply(self, a, n0, n1, l0, l1, B):
        """inv of the diagonal block that starts at ``a`` and is made of the nodes n0:n1 and the leaves l0:l1,
        times B (rows of that block)."""
        h = self.h
        X = np.empty_like(B)
        for lf in range(l0, l1):
            la, lb = h.leaves[lf]
            X[la - a : lb - a] = self.Dinv[lf] @ B[la - a : lb - a]
            self.work += self.Dinv[lf].size * B.shape[1]
        for q in range(n0, n1):
            qa, qm, qb = h.nodes[q][:3]
            if not self.ranks[q]:
                continue
            Y1, Y2 = self.Y1[q], self.Y2[q]
            t1, t2 = Y1.T @ B[qa - a : qm - a], Y2.T @ B[qm - a : qb - a]
            s2 = self.Sci[q] @ (t2 - self.G2[q] @ t1)
            s1 = t1 - self.G1[q] @ s2
            X[qa - a : qm - a] -= Y1 @ s2
            X[qm - a : qb - a] -= Y2 @ s1
            self.work += 2.0 * (Y1.size + Y2.size) * B.shape[1]
        return X

    def solve(self, B):
        """inv(scale K + S) B, B (N,) or (N, k) in the original numbering."""
        h = self.h
        one = B.ndim == 1
        Bp = np.ascontiguousarray(np.asarray(B[:, None] if one else B, float)[h.perm] * self.f[:, None])
        X = self._apply(0, 0, len(h.nodes), 0, len(h.leaves), Bp)
        out = np.empty_like(X)
        out[h.perm] = X * self.f[:, None]
        return out[:, 0] if one else out

    def megabytes(self):
        return (sum(D.size for D in self.Dinv) + sum(a.size + b.size + c.size + d.size + e.size for a, b, c, d, e in zip(self.Y1, self.Y2, self.G1, self.G2, self.Sci, strict=True))) * 8 / 1e6

    def info(self):
        return dict(megabytes=round(self.megabytes(), 1), largest_rank=int(self.ranks.max()) if len(self.ranks) else 0, factor_s=round(self.t_factor, 2))
