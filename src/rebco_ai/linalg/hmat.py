"""H-matrix compression of a kernel matrix by adaptive cross approximation (ACA), with the near field stored.

    cluster tree     recursive coordinate bisection of the points, leaves of at most ``leaf`` points
    admissibility    a pair of clusters is "far" if min(diam_s, diam_t) <= eta * dist(bbox_s, bbox_t)
    far blocks       K[s, t] ~ U V^T by ACA with partial pivoting, to the relative tolerance ``tol``
    near blocks      stored densely, evaluated by a second kernel callable if the near field wants a better
                     quadrature than the far field

The kernel is a callable (I, J) -> block of K for index arrays I, J in the caller's ORIGINAL numbering. ACA only
ever asks for whole rows and columns of a block, so one vectorised numpy call per sample.

The near field as a sparse matrix (``near_csr``) is not a by-product: it is what a preconditioner is made of.
The diagonal is an ordinary entry. ``sym=True`` stores one of each (s, t) / (t, s) pair and applies the
transpose in the matvec.

Things that are expensive to rediscover (from the research code's notes):
  * A kernel whose far entries carry a noise floor cannot be compressed below that floor: ACA asked for 1e-7
    chased a 3e-8 floor to the rank limit on a block of true rank 4, and the symptom was an out-of-memory kill,
    not a wrong number. The ring kernel's floor is removed (``kernels.ring``); check any new kernel.
  * ACA running out of candidate rows (a dead row: the residual has no mass there) is NOT a failure. Treating
    it as one sends a large admissible block to the dense branch.
  * An admissible block that does not reach the tolerance within ``kmax`` is stored exactly if it is small
    and refused otherwise; the research code kept its factors, an error of unknown size. A block on which the
    kernel vanishes is not stored at all.
  * The matvec is serial unless asked otherwise. The research code's ran in ``prange`` over as many chunks as
    numba had threads, each with its own output slab: on a 2-core cloud container that made the product 3 to
    6 times SLOWER (2.1 ms on one thread, 77 ms on two) and invalidated every timing taken there.
    ``threads`` > 1 is opt-in here, and worth it only for large matrices on a machine of one's own.

Ported from ``striation/hmat.py`` of the research code (its ``KernelHMatrix``; the point-kernel ``HMatrix`` of
the 3D solvers comes with them).
"""

import sys
import time

import numba as nb
import numpy as np
import scipy.sparse as sp


def cluster_tree(X, leaf=64):
    """Recursive coordinate bisection. Returns (perm, starts, ends, lo, hi, kids): node i holds the points
    perm[starts[i]:ends[i]], with bounding box lo[i]..hi[i] and children kids[i] ((-1, -1) for a leaf)."""
    X = np.asarray(X, float)
    N = len(X)
    perm = np.arange(N)
    starts, ends, lo, hi, kids = [], [], [], [], []

    def build(a, b):
        idx = len(starts)
        P = X[perm[a:b]]
        starts.append(a)
        ends.append(b)
        lo.append(P.min(0))
        hi.append(P.max(0))
        kids.append((-1, -1))
        if b - a > leaf:
            ax = np.argmax(P.max(0) - P.min(0))
            perm[a:b] = perm[a:b][np.argsort(P[:, ax], kind="stable")]
            h = (a + b) // 2
            kids[idx] = (build(a, h), build(h, b))
        return idx

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 10000))
    try:
        build(0, N)
    finally:
        sys.setrecursionlimit(limit)
    return perm, np.array(starts), np.array(ends), np.array(lo), np.array(hi), kids


def block_partition(lo, hi, kids, eta=1.5, lo2=None, hi2=None, kids2=None):
    """(admissible, inadmissible) pairs of node indices. With a second tree (lo2, hi2, kids2) the partition is
    between two point sets, which an image term needs: its sources sit at mirrored coordinates, and the image
    of a near pair can be far, the image of a far pair near."""
    two = lo2 is not None
    lo_t, hi_t, kids_t = (lo2, hi2, kids2) if two else (lo, hi, kids)
    diam_s = np.linalg.norm(hi - lo, axis=1)
    diam_t = np.linalg.norm(hi_t - lo_t, axis=1)
    lr, dn = [], []
    stack = [(0, 0)]
    while stack:
        s, t = stack.pop()
        dist = np.linalg.norm(np.maximum(0.0, np.maximum(lo[s] - hi_t[t], lo_t[t] - hi[s])))
        if dist > 0 and min(diam_s[s], diam_t[t]) <= eta * dist:
            lr.append((s, t))
            continue
        ls, rs_ = kids[s]
        lt, rt = kids_t[t]
        if ls < 0 and lt < 0:
            dn.append((s, t))
        elif ls < 0:
            stack += [(s, lt), (s, rt)]
        elif lt < 0:
            stack += [(ls, t), (rs_, t)]
        else:
            stack += [(ls, lt), (ls, rt), (rs_, lt), (rs_, rt)]
    return lr, dn


def aca(kernel, rows, cols, tol, kmax):
    """(U (m, k), V (n, k), converged) with K[rows, cols] ~ U V^T, by ACA with partial pivoting.
    ``converged`` False only if ``kmax`` was exhausted before ``tol`` was met.

    A dead row (the residual is exactly zero on it) is not a failure, and not a proof that the block is
    finished either. The next pivot row is then looked for on a few whole columns of the residual, spread over
    the block; only if those are zero on every unused row is the residual taken as zero. (The research code
    tried the next five rows and then declared the block done: a block whose first six rows vanish, e.g. the
    field component of collinear elements sorted ahead of a neighbouring sheet's, was stored as zero.)"""
    m, n = len(rows), len(cols)
    U = np.zeros((m, kmax))
    V = np.zeros((n, kmax))
    used = np.zeros(m, np.bool_)
    i = k = nprobe = 0
    norm2 = 0.0
    while k < kmax:
        used[i] = True
        row = np.asarray(kernel(rows[i : i + 1], cols), float).ravel()
        if k:
            row = row - U[i, :k] @ V[:, :k].T
        jm = int(np.argmax(np.abs(row)))
        if abs(row[jm]) < 1e-300:  # a dead row: find a live one on probe columns of the residual
            free = np.nonzero(~used)[0]
            if len(free) == 0:
                return U[:, :k], V[:, :k], True
            pc = np.unique((np.linspace(0.0, n - 1.0, min(n, 8)) + nprobe).astype(np.int64) % n)
            nprobe += 1
            res = np.asarray(kernel(rows[free], cols[pc]), float).reshape(len(free), len(pc))
            if k:
                res = res - U[free, :k] @ V[pc, :k].T
            a = np.abs(res).max(axis=1)
            if a.max() < 1e-300:
                return U[:, :k], V[:, :k], True
            i = int(free[np.argmax(a)])
            continue
        V[:, k] = row / row[jm]
        col = np.asarray(kernel(rows, cols[jm : jm + 1]), float).ravel()
        if k:
            col = col - U[:, :k] @ V[jm, :k]
        U[:, k] = col
        nu2, nv2 = float(col @ col), float(V[:, k] @ V[:, k])
        cr = float((U[:, :k].T @ col) @ (V[:, :k].T @ V[:, k])) if k else 0.0
        norm2 += nu2 * nv2 + 2.0 * cr
        k += 1
        if np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2)):
            return U[:, :k], V[:, :k], True
        a = np.abs(U[:, k - 1]).copy()
        a[used] = -1.0
        nxt = int(np.argmax(a))
        if a[nxt] < 0.0:
            return U[:, :k], V[:, :k], True
        i = nxt
    return U[:, :k], V[:, :k], False


@nb.njit(cache=True, fastmath=True)
def _blocks(Y, Xin, nd, b0, b1, step, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax):
    tmp = np.empty(max(kmax, 1) * nd)
    for b in range(b0, b1, step):
        rs, re, cs, ce, k, uo, vo = lr_rs[b], lr_re[b], lr_cs[b], lr_ce[b], lr_k[b], lr_uo[b], lr_vo[b]
        m = re - rs
        nn = ce - cs
        for q in range(k * nd):
            tmp[q] = 0.0
        for j in range(nn):
            for q in range(k):
                v = Vf[vo + j * k + q]
                for d in range(nd):
                    tmp[q * nd + d] += v * Xin[cs + j, d]
        for i in range(m):
            for q in range(k):
                u = Uf[uo + i * k + q]
                for d in range(nd):
                    Y[rs + i, d] += u * tmp[q * nd + d]
        if lr_tr[b]:
            for q in range(k * nd):
                tmp[q] = 0.0
            for i in range(m):
                for q in range(k):
                    u = Uf[uo + i * k + q]
                    for d in range(nd):
                        tmp[q * nd + d] += u * Xin[rs + i, d]
            for j in range(nn):
                for q in range(k):
                    v = Vf[vo + j * k + q]
                    for d in range(nd):
                        Y[cs + j, d] += v * tmp[q * nd + d]


@nb.njit(cache=True, fastmath=True)
def _dense(Y, Xin, nd, b0, b1, step, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df):
    for b in range(b0, b1, step):
        rs, re, cs, ce, do = dn_rs[b], dn_re[b], dn_cs[b], dn_ce[b], dn_do[b]
        m = re - rs
        nn = ce - cs
        for i in range(m):
            for j in range(nn):
                kv = Df[do + i * nn + j]
                for d in range(nd):
                    Y[rs + i, d] += kv * Xin[cs + j, d]
        if dn_tr[b]:
            for i in range(m):
                for j in range(nn):
                    kv = Df[do + i * nn + j]
                    for d in range(nd):
                        Y[cs + j, d] += kv * Xin[rs + i, d]


@nb.njit(cache=True, fastmath=True)
def _matvec_serial(N, Xin, nd, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax,
                   dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df):  # fmt: skip
    Y = np.zeros((N, nd))
    _blocks(Y, Xin, nd, 0, len(lr_rs), 1, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax)
    _dense(Y, Xin, nd, 0, len(dn_rs), 1, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df)
    return Y


@nb.njit(parallel=True, cache=True, fastmath=True)
def _matvec_threads(N, Xin, nd, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax,
                    dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df, nchunk):  # fmt: skip
    Yp = np.zeros((nchunk, N, nd))
    for c in nb.prange(nchunk):
        _blocks(Yp[c], Xin, nd, c, len(lr_rs), nchunk, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax)
        _dense(Yp[c], Xin, nd, c, len(dn_rs), nchunk, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df)
    out = np.zeros((N, nd))
    for c in range(nchunk):
        out += Yp[c]
    return out


class KernelHMatrix:
    """H-matrix of a kernel given as a callable, with the inadmissible blocks stored.

    X            (N, d) cluster points of the rows (element centres for a Galerkin operator)
    kernel       callable(I, J) -> (len(I), len(J)) block of K, I and J index arrays in the ORIGINAL order.
                 Used for the ACA samples.
    kernel_near  the same for the stored near blocks (default: ``kernel``)
    Y            cluster points of the columns if they differ from X (an image term); then no symmetry
    sym          store half and apply the transpose; only for a symmetric kernel, and the partition's symmetry
                 is asserted
    dense_max    largest admissible block (entries) that may be stored densely when ACA does not pay
    threads      1: serial matvec (default); n > 1: n chunks in parallel (see the module text)
    """

    def __init__(self, X, kernel, kernel_near=None, Y=None, leaf=64, eta=1.5, tol=1e-7, kmax=96, sym=False, dense_max=None,
                 threads=1, verbose=False):  # fmt: skip
        t0 = time.time()
        dense_max = 16 * leaf * leaf if dense_max is None else int(dense_max)
        kernel_near = kernel if kernel_near is None else kernel_near
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        N = len(X)
        perm, st, en, lo, hi, kids = cluster_tree(X, leaf)
        self.perm, self.iperm, self.N = perm, np.argsort(perm), N
        if Y is None:
            self.permc, self.ipermc, self.Nc = perm, self.iperm, N
            stc, enc = st, en
            lr, dn = block_partition(lo, hi, kids, eta)
        else:
            Y = np.asarray(Y, float)
            Y = Y[:, None] if Y.ndim == 1 else Y
            permc, stc, enc, lo2, hi2, kids2 = cluster_tree(Y, leaf)
            self.permc, self.ipermc, self.Nc = permc, np.argsort(permc), len(Y)
            lr, dn = block_partition(lo, hi, kids, eta, lo2, hi2, kids2)
            sym = False
        if sym:
            if set(lr) != {(t, s) for s, t in lr} or set(dn) != {(t, s) for s, t in dn}:
                raise AssertionError("the block partition is not symmetric; cannot halve the storage")
            lr = [(s, t) for s, t in lr if s < t]  # (s, s) is never admissible: its box gap is zero
            dn = [(s, t) for s, t in dn if s <= t]
        self.sym = bool(sym)
        g = lambda nd: perm[st[nd] : en[nd]]
        gc = lambda nd: self.permc[stc[nd] : enc[nd]]
        Ul, Vl, meta, extra = [], [], [], []
        uo = vo = 0
        self.n_unconverged = self.n_zero = 0  # blocks that hit kmax (stored exactly instead); blocks that vanish
        for s, t in lr:
            rows, cols = g(s), gc(t)
            m, n = len(rows), len(cols)
            km = min(kmax, m, n)
            U, V, conv = aca(kernel, rows, cols, tol, km) if km > 0 else (None, None, True)
            k = 0 if U is None else U.shape[1]
            if conv and k == 0:  # the kernel vanishes on this block: nothing to store
                self.n_zero += 1
                continue
            if not conv or k * (m + n) >= m * n:  # tolerance not met within kmax, or not profitable as low rank
                # A block that stopped at kmax has NOT met the tolerance: keeping its factors would be an error of
                # unknown size in the operator. It is stored exactly if it fits, and refused otherwise.
                if m * n > dense_max:
                    raise RuntimeError(
                        f"admissible block {m} x {n} did not compress (rank {k}, tol {tol:g}, {'kmax reached' if not conv else 'rank too high'}) "
                        f"and is too large to store densely ({m * n * 8 / 1e6:.0f} MB > dense_max {dense_max * 8 / 1e6:.0f} MB). Check the "
                        "kernel's far-field accuracy (a noise floor above tol cannot be compressed) and the admissibility (eta), or raise "
                        "kmax, tol or dense_max."
                    )
                self.n_unconverged += not conv
                extra.append((s, t))
                continue
            Ul.append(np.ascontiguousarray(U).ravel())
            Vl.append(np.ascontiguousarray(V).ravel())
            meta.append((st[s], en[s], stc[t], enc[t], k, uo, vo, sym and s != t))
            uo += m * k
            vo += n * k
        meta = np.array(meta, dtype=np.int64).reshape(-1, 8)
        self.lr = [np.ascontiguousarray(meta[:, i]) for i in range(7)]
        self.lr_tr = np.ascontiguousarray(meta[:, 7].astype(np.bool_))
        self.Uf = np.concatenate(Ul) if Ul else np.zeros(0)
        self.Vf = np.concatenate(Vl) if Vl else np.zeros(0)
        Dl, dmeta = [], []
        do = 0
        for s, t in dn + extra:
            D = np.asarray(kernel_near(g(s), gc(t)), float)
            Dl.append(np.ascontiguousarray(D).ravel())
            dmeta.append((st[s], en[s], stc[t], enc[t], do, sym and s != t))
            do += D.size
        dmeta = np.array(dmeta, dtype=np.int64).reshape(-1, 6)
        self.dn = [np.ascontiguousarray(dmeta[:, i]) for i in range(5)]
        self.dn_tr = np.ascontiguousarray(dmeta[:, 5].astype(np.bool_))
        self.Df = np.concatenate(Dl) if Dl else np.zeros(0)
        self.threads = int(threads)
        self.nlr, self.ndn = len(meta), len(dmeta)
        self.ranks = meta[:, 4] if len(meta) else np.zeros(0, np.int64)
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage = len(self.Uf) + len(self.Vf)  # entries of the low-rank factors
        self.dense_entries = len(self.Df)
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  KernelHMatrix: N = {N}, {self.nlr} low-rank blocks (mean rank {self.ranks.mean() if self.nlr else 0:.1f}, max {self.kmax}), "
                  f"{self.ndn} near; {(self.storage + self.dense_entries) * 8 / 1e6:.1f} MB against {N * self.Nc * 8 / 1e6:.0f} MB dense; "
                  f"sym = {self.sym}; {self.n_unconverged} blocks at kmax; setup {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def apply(self, Q):
        """K Q for Q of shape (Nc,) or (Nc, nd) in the columns' original order; result in the rows' original order."""
        one = Q.ndim == 1
        Qp = np.ascontiguousarray((Q[:, None] if one else Q)[self.permc], dtype=np.float64)
        nmax = max(self.N, self.Nc)
        args = (nmax, Qp, Qp.shape[1], *self.lr, self.lr_tr, self.Uf, self.Vf, self.kmax, *self.dn, self.dn_tr, self.Df)
        # threads only where there is enough to do: dispatching them costs about a millisecond, more than the whole
        # product of a small matrix (the far image terms of a model are a few blocks each)
        big = self.storage + self.dense_entries > 2_000_000
        Yv = _matvec_threads(*args, self.threads) if self.threads > 1 and big else _matvec_serial(*args)
        Yv = Yv[: self.N][self.iperm]
        return Yv[:, 0] if one else Yv

    def near_csr(self):
        """The stored (inadmissible) part as a CSR matrix in the original ordering: the raw material of a
        preconditioner."""
        rs_, re_, cs_, ce_, do_ = self.dn
        I, J, Vv = [], [], []
        for b in range(self.ndn):
            m, n = re_[b] - rs_[b], ce_[b] - cs_[b]
            D = self.Df[do_[b] : do_[b] + m * n]
            ri, ci = self.perm[rs_[b] : re_[b]], self.permc[cs_[b] : ce_[b]]
            I.append(np.repeat(ri, n))
            J.append(np.tile(ci, m))
            Vv.append(D)
            if self.dn_tr[b]:
                I.append(np.tile(ci, m))
                J.append(np.repeat(ri, n))
                Vv.append(D)
        if not I:
            return sp.csr_matrix((self.N, self.Nc))
        return sp.csr_matrix((np.concatenate(Vv), (np.concatenate(I), np.concatenate(J))), shape=(self.N, self.Nc))

    def to_dense(self):
        """K as a dense (N, Nc) array in the original ordering. For tests."""
        return self.apply(np.eye(self.Nc))
