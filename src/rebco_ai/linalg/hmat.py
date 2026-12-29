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
  * Threads only above a size. The research code's matvec ran in ``prange`` over as many chunks as numba had
    threads, each with its own output slab, at any size: on a 2-core cloud container that made the product 3 to
    6 times SLOWER (2.1 ms on one thread, 77 ms on two) and invalidated every timing taken there. The product is
    serial below ``PAR_MIN_ENTRIES`` stored entries times columns; above it, ``threads`` (default
    ``linalg.threads.default_threads()``: numba's count capped by the physical performance cores).
  * The product kernel is written for memory throughput (2026-11-30, after a runtime audit found it at 3-12 % of
    the bandwidth): local sums instead of accumulating into Y inside the reduction, the column loop outside the
    reduction, contiguous block ranges balanced by entries per thread, and a row-parallel reduction of the slabs.
  * The low-rank factors may be stored in float32 (``far_dtype``; D40), summed in float64.

Ported from ``striation/hmat.py`` of the research code (its ``KernelHMatrix``; the point-kernel ``HMatrix`` of
the 3D solvers comes with them).
"""

import itertools
import os
import sys
import time

import numba as nb
import numpy as np
import scipy.sparse as sp

from .threads import resolve as _resolve_threads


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


SPLIT_BOTH, SPLIT_LARGER = 0, 1


def split_for(own):
    """The split order an operator with two different trees uses: its own, unless ``REBCO_AI_PARTITION_SPLIT`` (both
    or larger) names one, for the measurement that decides between them. An operator of one tree against itself
    does not ask: SPLIT_LARGER would give it a partition that is not mirrored, and its symmetric storage is lost."""
    name = os.environ.get("REBCO_AI_PARTITION_SPLIT", "").strip().lower()
    if not name:
        return own
    if name not in ("both", "larger"):
        raise ValueError(f"REBCO_AI_PARTITION_SPLIT is both or larger, not {name!r}")
    return SPLIT_BOTH if name == "both" else SPLIT_LARGER


def block_partition(lo, hi, kids, eta=1.5, lo2=None, hi2=None, kids2=None):
    """(admissible, inadmissible) pairs of node indices, as lists of tuples. With a second tree (lo2, hi2, kids2)
    the partition is between two point sets, which an image term needs: its sources sit at mirrored coordinates,
    and the image of a near pair can be far, the image of a far pair near. (``partition`` with one image, the
    identity, and both nodes of a pair split together.)"""
    two = lo2 is not None
    lo_t, hi_t, kids_t = (lo2, hi2, kids2) if two else (lo, hi, kids)
    lo, hi, lo_t, hi_t = (np.ascontiguousarray(a, float) for a in (lo, hi, lo_t, hi_t))
    lr, dn = partition(lo, hi, _kid_array(kids), lo_t[:, None, :], hi_t[:, None, :], _kid_array(kids_t), np.linalg.norm(hi - lo, axis=1),
                       np.linalg.norm(hi_t - lo_t, axis=1), float(eta), SPLIT_BOTH)  # fmt: skip
    return [tuple(q) for q in lr.tolist()], [tuple(q) for q in dn.tolist()]


def _kid_array(kids):
    return np.ascontiguousarray(np.array(kids, np.int64).reshape(-1, 2))


@nb.njit(cache=True)
def partition(rlo, rhi, rkids, ilo, ihi, ckids, dr, dc, eta, split):
    """The one block partition (REORGANISATION package 4): the dual traversal of a row tree against a column tree
    and its images. rlo, rhi (nr, d): the row nodes' boxes; ilo, ihi (nc, nimg, d): the boxes of every image of
    every column node (one image, the identity, where there is no symmetry); rkids, ckids (n, 2): the children,
    -1 for a leaf; dr, dc: the boxes' diameters. Returns (admissible (L, 2), inadmissible (D, 2)) pairs (row node,
    column node). A pair is admissible if the row box is apart from EVERY image of the column box and
    min(diameters) <= eta x the smallest such distance. In 2D and 3D (d is the boxes' own).

    ``split``, the one thing the partitions it replaces differed in, and a result (which blocks exist):
    ``SPLIT_BOTH``: a pair of two inner nodes becomes the four pairs of their children (the sheet operators, whose
    row and column trees are the same tree); ``SPLIT_LARGER``: the column node is split where it is the larger,
    the row node otherwise (the boundary elements', whose trees differ: triangles against nodes).
    The pairs come in the order of a stack, children pushed in the order (ls, lt), (ls, rt), (rs, lt), (rs, rt)."""
    nimg, d = ilo.shape[1], rlo.shape[1]
    stack = np.empty((64, 2), np.int64)
    stack = push_pair(stack, 0, 0, 0)
    ns = 1
    lr = np.empty((1024, 2), np.int64)
    dn = np.empty((1024, 2), np.int64)
    nl = nd = 0
    while ns > 0:
        ns -= 1
        s, t = stack[ns, 0], stack[ns, 1]
        dist = np.inf
        for m in range(nimg):
            g2 = 0.0
            for c in range(d):
                g = max(0.0, max(rlo[s, c] - ihi[t, m, c], ilo[t, m, c] - rhi[s, c]))
                g2 += g * g
            dist = min(dist, np.sqrt(g2))
        if dist > 0 and min(dr[s], dc[t]) <= eta * dist:
            lr = push_pair(lr, nl, s, t)
            nl += 1
            continue
        ls, rs_, lt, rt = rkids[s, 0], rkids[s, 1], ckids[t, 0], ckids[t, 1]
        if ls < 0 and lt < 0:
            dn = push_pair(dn, nd, s, t)
            nd += 1
        elif ls < 0 or (split == SPLIT_LARGER and lt >= 0 and dc[t] > dr[s]):
            stack = push_pair(stack, ns, s, lt)
            stack = push_pair(stack, ns + 1, s, rt)
            ns += 2
        elif lt < 0 or split == SPLIT_LARGER:
            stack = push_pair(stack, ns, ls, t)
            stack = push_pair(stack, ns + 1, rs_, t)
            ns += 2
        else:
            stack = push_pair(stack, ns, ls, lt)
            stack = push_pair(stack, ns + 1, ls, rt)
            stack = push_pair(stack, ns + 2, rs_, lt)
            stack = push_pair(stack, ns + 3, rs_, rt)
            ns += 4
    return lr[:nl].copy(), dn[:nd].copy()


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


# Size below which a product runs serially whatever the thread count: stored entries (factors + near blocks)
# times columns. Dispatching a prange costs microseconds on a machine of one's own and 20-35 ms on a 2-vCPU
# cloud container (the module text); 2e6 entries are a few milliseconds of serial product.
PAR_MIN_ENTRIES = 2_000_000


@nb.njit(cache=True, fastmath=True)
def _lowrank(Y, Xt, nd, b0, b1, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, tmp):
    """Y += U (V^T X) for the low-rank blocks b0..b1-1, and V (U^T X) for those stored once (``lr_tr``). Xt is the
    input transposed, (nd, N), so that a column is contiguous. The rank loop is innermost and contiguous in both
    operands; Y is written once per row and column from a local sum; for a block stored once, the pass over U
    serves both products (U is read once, not twice). One and three columns (GMRES, the volume operator's
    components) have their own loops, with one, resp. three, sums per row; other counts a general one. The
    factors may be float32: the sums are float64 either way."""
    for b in range(b0, b1):
        rs, cs, k, uo, vo = lr_rs[b], lr_cs[b], lr_k[b], lr_uo[b], lr_vo[b]
        m = lr_re[b] - rs
        nn = lr_ce[b] - cs
        tr = lr_tr[b]
        kd = k * nd
        for q in range(2 * kd):
            tmp[q] = 0.0
        if nd == 1:
            x0 = Xt[0]
            for j in range(nn):  # tv = V^T x[cs]
                vr, x = vo + j * k, x0[cs + j]
                for q in range(k):
                    tmp[q] += Vf[vr + q] * x
            for i in range(m):  # y[rs] += U tv;  tu = U^T x[rs]
                ur, s = uo + i * k, 0.0
                if tr:
                    x = x0[rs + i]
                    for q in range(k):
                        u = Uf[ur + q]
                        s += u * tmp[q]
                        tmp[k + q] += u * x
                else:
                    for q in range(k):
                        s += Uf[ur + q] * tmp[q]
                Y[rs + i, 0] += s
            if tr:
                for j in range(nn):  # y[cs] += V tu
                    vr, s = vo + j * k, 0.0
                    for q in range(k):
                        s += Vf[vr + q] * tmp[k + q]
                    Y[cs + j, 0] += s
        elif nd == 3:
            x0, x1, x2 = Xt[0], Xt[1], Xt[2]
            k2, k3, k4, k5 = 2 * k, 3 * k, 4 * k, 5 * k
            for j in range(nn):
                vr, a0, a1, a2 = vo + j * k, x0[cs + j], x1[cs + j], x2[cs + j]
                for q in range(k):
                    v = Vf[vr + q]
                    tmp[q] += v * a0
                    tmp[k + q] += v * a1
                    tmp[k2 + q] += v * a2
            for i in range(m):
                ur = uo + i * k
                s0 = s1 = s2 = 0.0
                if tr:
                    a0, a1, a2 = x0[rs + i], x1[rs + i], x2[rs + i]
                    for q in range(k):
                        u = Uf[ur + q]
                        s0 += u * tmp[q]
                        s1 += u * tmp[k + q]
                        s2 += u * tmp[k2 + q]
                        tmp[k3 + q] += u * a0
                        tmp[k4 + q] += u * a1
                        tmp[k5 + q] += u * a2
                else:
                    for q in range(k):
                        u = Uf[ur + q]
                        s0 += u * tmp[q]
                        s1 += u * tmp[k + q]
                        s2 += u * tmp[k2 + q]
                Y[rs + i, 0] += s0
                Y[rs + i, 1] += s1
                Y[rs + i, 2] += s2
            if tr:
                for j in range(nn):
                    vr = vo + j * k
                    s0 = s1 = s2 = 0.0
                    for q in range(k):
                        v = Vf[vr + q]
                        s0 += v * tmp[k3 + q]
                        s1 += v * tmp[k4 + q]
                        s2 += v * tmp[k5 + q]
                    Y[cs + j, 0] += s0
                    Y[cs + j, 1] += s1
                    Y[cs + j, 2] += s2
        else:
            for j in range(nn):
                vr = vo + j * k
                for d in range(nd):
                    x, o = Xt[d, cs + j], d * k
                    for q in range(k):
                        tmp[o + q] += Vf[vr + q] * x
            for i in range(m):
                ur = uo + i * k
                for d in range(nd):
                    o, s = d * k, 0.0
                    if tr:
                        x = Xt[d, rs + i]
                        for q in range(k):
                            u = Uf[ur + q]
                            s += u * tmp[o + q]
                            tmp[kd + o + q] += u * x
                    else:
                        for q in range(k):
                            s += Uf[ur + q] * tmp[o + q]
                    Y[rs + i, d] += s
            if tr:
                for j in range(nn):
                    vr = vo + j * k
                    for d in range(nd):
                        o, s = kd + d * k, 0.0
                        for q in range(k):
                            s += Vf[vr + q] * tmp[o + q]
                        Y[cs + j, d] += s


@nb.njit(cache=True, fastmath=True)
def _near(Y, Xt, nd, b0, b1, dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df, acc):
    """Y += D X for the stored blocks b0..b1-1, and D^T X for those stored once (``dn_tr``), both from ONE pass
    over each row of D. The column loop is innermost and contiguous in D and Xt; Y is written from local sums.
    One and three columns have their own loops, as in ``_lowrank``."""
    for b in range(b0, b1):
        rs, cs, do = dn_rs[b], dn_cs[b], dn_do[b]
        m = dn_re[b] - rs
        nn = dn_ce[b] - cs
        tr = dn_tr[b]
        if tr:
            for q in range(nn * nd):
                acc[q] = 0.0
        if nd == 1:
            x0 = Xt[0]
            for i in range(m):
                dr, s = do + i * nn, 0.0
                if tr:
                    a = x0[rs + i]
                    for j in range(nn):
                        dv = Df[dr + j]
                        s += dv * x0[cs + j]
                        acc[j] += dv * a
                else:
                    for j in range(nn):
                        s += Df[dr + j] * x0[cs + j]
                Y[rs + i, 0] += s
        elif nd == 3:
            x0, x1, x2 = Xt[0], Xt[1], Xt[2]
            n2 = 2 * nn
            for i in range(m):
                dr = do + i * nn
                s0 = s1 = s2 = 0.0
                if tr:
                    a0, a1, a2 = x0[rs + i], x1[rs + i], x2[rs + i]
                    for j in range(nn):
                        dv = Df[dr + j]
                        s0 += dv * x0[cs + j]
                        s1 += dv * x1[cs + j]
                        s2 += dv * x2[cs + j]
                        acc[j] += dv * a0
                        acc[nn + j] += dv * a1
                        acc[n2 + j] += dv * a2
                else:
                    for j in range(nn):
                        dv = Df[dr + j]
                        s0 += dv * x0[cs + j]
                        s1 += dv * x1[cs + j]
                        s2 += dv * x2[cs + j]
                Y[rs + i, 0] += s0
                Y[rs + i, 1] += s1
                Y[rs + i, 2] += s2
        else:
            for i in range(m):
                dr = do + i * nn
                for d in range(nd):
                    s, o = 0.0, d * nn
                    if tr:
                        a = Xt[d, rs + i]
                        for j in range(nn):
                            dv = Df[dr + j]
                            s += dv * Xt[d, cs + j]
                            acc[o + j] += dv * a
                    else:
                        for j in range(nn):
                            s += Df[dr + j] * Xt[d, cs + j]
                    Y[rs + i, d] += s
        if tr:
            for j in range(nn):
                for d in range(nd):
                    Y[cs + j, d] += acc[d * nn + j]


@nb.njit(cache=True)
def _split(cost, nchunk):
    """Bounds (nchunk + 1,) of contiguous ranges of blocks with about equal sums of ``cost``."""
    n = len(cost)
    cum = np.empty(n + 1)
    cum[0] = 0.0
    for b in range(n):
        cum[b + 1] = cum[b] + cost[b]
    out = np.empty(nchunk + 1, np.int64)
    out[0] = 0
    out[nchunk] = n
    b = 0
    for c in range(1, nchunk):
        target = cum[n] * c / nchunk
        while b < n and cum[b + 1] <= target:
            b += 1
        out[c] = b
    return out


@nb.njit(cache=True)
def _scratch(nd, lr_k, dn_cs, dn_ce):
    kmax = 1
    for b in range(len(lr_k)):
        kmax = max(kmax, lr_k[b])
    nmax = 1
    for b in range(len(dn_cs)):
        nmax = max(nmax, dn_ce[b] - dn_cs[b])
    return 2 * kmax * nd, nmax * nd


@nb.njit(cache=True, fastmath=True)
def _matvec_serial(N, Xin, nd, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax,
                   dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df):  # fmt: skip
    Xt = np.ascontiguousarray(Xin.T)
    nt, na = _scratch(nd, lr_k, dn_cs, dn_ce)
    tmp, acc = np.empty(nt), np.empty(na)
    Y = np.zeros((N, nd))
    _lowrank(Y, Xt, nd, 0, len(lr_rs), lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, tmp)
    _near(Y, Xt, nd, 0, len(dn_rs), dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df, acc)
    return Y


@nb.njit(parallel=True, cache=True, fastmath=True)
def _matvec_threads(N, Xin, nd, lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, kmax,
                    dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df, nchunk):  # fmt: skip
    """The product in ``nchunk`` threads. Each takes one contiguous range of low-rank blocks and one of stored
    blocks, balanced by the entries it reads (a block of the partition's order touches neighbouring rows, so a
    range keeps its writes local), sums into its own slab, and the slabs are added row-parallel."""
    nl, ndn = len(lr_rs), len(dn_rs)
    cl = np.empty(nl)
    for b in range(nl):
        cl[b] = lr_k[b] * (lr_re[b] - lr_rs[b] + lr_ce[b] - lr_cs[b]) * (2.0 if lr_tr[b] else 1.0)
    cd = np.empty(ndn)
    for b in range(ndn):
        cd[b] = (dn_re[b] - dn_rs[b]) * (dn_ce[b] - dn_cs[b]) * (2.0 if dn_tr[b] else 1.0)
    bl, bd = _split(cl, nchunk), _split(cd, nchunk)
    Xt = np.ascontiguousarray(Xin.T)
    nt, na = _scratch(nd, lr_k, dn_cs, dn_ce)
    Yp = np.empty((nchunk, N, nd))
    for c in nb.prange(nchunk):
        Yc = Yp[c]
        Yc[:] = 0.0
        tmp, acc = np.empty(nt), np.empty(na)
        _lowrank(Yc, Xt, nd, bl[c], bl[c + 1], lr_rs, lr_re, lr_cs, lr_ce, lr_k, lr_uo, lr_vo, lr_tr, Uf, Vf, tmp)
        _near(Yc, Xt, nd, bd[c], bd[c + 1], dn_rs, dn_re, dn_cs, dn_ce, dn_do, dn_tr, Df, acc)
    out = np.empty((N, nd))
    for c in nb.prange(nchunk):
        for r in range(c * N // nchunk, (c + 1) * N // nchunk):
            for d in range(nd):
                s = 0.0
                for p in range(nchunk):
                    s += Yp[p, r, d]
                out[r, d] = s
    return out


def product(args, entries, threads):
    """The compiled product for ``args`` = (N, X, nd, *lr, lr_tr, Uf, Vf, kmax, *dn, dn_tr, Df): in ``threads``
    threads if the operator is large enough (``entries`` stored entries times nd columns above
    ``PAR_MIN_ENTRIES``), serially otherwise."""
    if threads > 1 and entries * args[2] > PAR_MIN_ENTRIES:
        return _matvec_threads(*args, int(threads))
    return _matvec_serial(*args)


def far_factors(Ul, Vl, far_dtype):
    """The low-rank factors concatenated and stored in ``far_dtype`` ("float64" or "float32"; see D40)."""
    dt = np.dtype(far_dtype)
    if dt not in (np.float64, np.float32):
        raise ValueError(f"far_dtype is 'float64' or 'float32', not {far_dtype!r}")
    Uf = np.concatenate(Ul).astype(dt, copy=False) if Ul else np.zeros(0, dt)
    Vf = np.concatenate(Vl).astype(dt, copy=False) if Vl else np.zeros(0, dt)
    return Uf, Vf


# ------------------------------------------------------------------ compiled set-up: all blocks in one prange
# Worst-case workspace of one batch of blocks, (m + n) x min(kmax, m, n) float64 each. The ranks are not known
# before ACA has run, so a batch is compressed into bounded slots and then compacted into its share of the factors.
SETUP_WORKSPACE_BYTES = 1024 * 2**20


class numba_threads:
    """``with numba_threads(n):`` runs the prange loops inside on n threads (at most numba's count), then restores."""

    def __init__(self, n):
        self.n = max(1, min(int(n), nb.config.NUMBA_NUM_THREADS))

    def __enter__(self):
        self.old = nb.get_num_threads()
        nb.set_num_threads(self.n)

    def __exit__(self, *exc):
        nb.set_num_threads(self.old)


@nb.njit(cache=True)
def push_pair(buf, n, s, t):
    """Append (s, t) to the growing (cap, 2) buffer holding n pairs; returns the buffer (doubled if full)."""
    if n == buf.shape[0]:
        nb_ = np.empty((2 * buf.shape[0], 2), np.int64)
        nb_[:n] = buf[:n]
        buf = nb_
    buf[n, 0] = s
    buf[n, 1] = t
    return buf


@nb.njit(parallel=True, cache=True)
def _compact(b0, kk, keep, m, n, km, wu, wv, Uw, Vw, ou, ov, Uo, Vo):
    """Copy the first k columns of each kept block's slots (rows of length km) into rows of length k."""
    for b in nb.prange(len(wu)):
        g = b0 + b
        if not keep[g]:
            continue
        k, mb, nb_, kb = kk[g], m[g], n[g], km[g]
        for i in range(mb):
            for q in range(k):
                Uo[ou[b] + i * k + q] = Uw[wu[b] + i * kb + q]
        for j in range(nb_):
            for q in range(k):
                Vo[ov[b] + j * k + q] = Vw[wv[b] + j * kb + q]


def compress_blocks(m, n, km, run, threads, far_dtype, keep_fn=None, budget=SETUP_WORKSPACE_BYTES):
    """ACA of every admissible block, compiled, in batches of one ``prange`` each, into concatenated factors.

    m, n, km (nb,): the blocks' sizes and rank limits, in storage order. run(b0, b1, lane_ptr, lane_idx, wu, wv, Uw,
    Vw, kout): compresses blocks b0:b1 in ``prange`` over the lanes (lane p takes lane_idx[lane_ptr[p]:lane_ptr[p+1]],
    indices local to the batch), block b into the slots Uw[wu[b]:] (m, km) and Vw[wv[b]:] (n, km), its rank into
    kout[b]. keep_fn(k, m, n) -> bool array: which blocks keep their factors (default: converged, k >= 1, and
    cheaper than the block). Returns (k (nb,), keep (nb,), Uf, Vf, uo, vo), the factors in ``far_dtype`` with block b
    at uo[b], vo[b] (rows of length k), in the order of the blocks.

    Lanes: the batch's blocks largest first, dealt round-robin to as many lanes as threads (numba's prange gives
    each thread one contiguous range). Workspace: at most ``budget`` bytes per batch (at least one block)."""
    dt = np.dtype(far_dtype)
    if dt not in (np.float64, np.float32):
        raise ValueError(f"far_dtype is 'float64' or 'float32', not {far_dtype!r}")
    m, n, km = (np.ascontiguousarray(a, np.int64) for a in (m, n, km))
    nbk = len(m)
    kk = np.zeros(nbk, np.int64)
    if nbk == 0:
        return kk, np.zeros(0, np.bool_), np.zeros(0, dt), np.zeros(0, dt), kk.copy(), kk.copy()
    T = max(1, min(int(threads), nb.config.NUMBA_NUM_THREADS))
    wsz = (m + n) * km
    cap = max(int(budget) // 8, int(wsz.max()))
    cum = np.concatenate([[0], np.cumsum(wsz)])
    bounds = [0]
    while bounds[-1] < nbk:  # consecutive blocks whose slots fit the budget
        b0 = bounds[-1]
        bounds.append(max(b0 + 1, int(np.searchsorted(cum, cum[b0] + cap, side="right")) - 1))
    W = np.empty(min(cap, int(cum[-1])))
    keep = np.zeros(nbk, np.bool_)
    Ul, Vl = [], []
    with numba_threads(T):
        for b0, b1 in itertools.pairwise(bounds):
            wu = np.ascontiguousarray(cum[b0:b1] - cum[b0])
            wv = wu + m[b0:b1] * km[b0:b1]
            order = np.argsort(-(m[b0:b1] * n[b0:b1]), kind="stable")
            lane = np.arange(len(order)) % T
            lane_idx = np.ascontiguousarray(order[np.argsort(lane, kind="stable")])
            lane_ptr = np.concatenate([[0], np.cumsum(np.bincount(lane, minlength=T))]).astype(np.int64)
            kout = kk[b0:b1]
            run(b0, b1, lane_ptr, lane_idx, wu, wv, W, W, kout)
            kb, mb, nb_ = kout, m[b0:b1], n[b0:b1]
            keep[b0:b1] = (kb >= 1) & (kb * (mb + nb_) < mb * nb_) if keep_fn is None else keep_fn(kb, mb, nb_)
            su, sv = np.where(keep[b0:b1], mb * kb, 0), np.where(keep[b0:b1], nb_ * kb, 0)
            ou, ov = np.concatenate([[0], np.cumsum(su)[:-1]]), np.concatenate([[0], np.cumsum(sv)[:-1]])
            Uo, Vo = np.empty(int(su.sum()), dt), np.empty(int(sv.sum()), dt)
            _compact(b0, kk, keep, m, n, km, wu, wv, W, W, ou, ov, Uo, Vo)
            Ul.append(Uo)
            Vl.append(Vo)
    del W
    Uf = Ul[0] if len(Ul) == 1 else np.concatenate(Ul)
    Vf = Vl[0] if len(Vl) == 1 else np.concatenate(Vl)
    su, sv = np.where(keep, m * kk, 0), np.where(keep, n * kk, 0)
    uo, vo = np.concatenate([[0], np.cumsum(su)[:-1]]), np.concatenate([[0], np.cumsum(sv)[:-1]])
    return kk, keep, Uf, Vf, uo.astype(np.int64), vo.astype(np.int64)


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
    threads      threads of the product of a large matrix (default ``linalg.threads.default_threads()``; below
                 ``PAR_MIN_ENTRIES`` the product is serial whatever this says; see the module text)
    far_dtype    "float64" (default) or "float32": storage of the low-rank factors, summed in float64. float32
                 rounds each factor entry to 6e-8: worth it only where ``tol`` is well above that (D40)
    near_dtype   the same for the stored (inadmissible) blocks (0.114.1): they are most of the memory where the
                 clusters are thin sheets, and a product is as fast as its memory is read
    """

    def __init__(self, X, kernel, kernel_near=None, Y=None, leaf=64, eta=1.5, tol=1e-7, kmax=96, sym=False, dense_max=None,
                 threads=None, far_dtype="float64", verbose=False, near_dtype="float64"):  # fmt: skip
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
        self.Uf, self.Vf = far_factors(Ul, Vl, far_dtype)
        self.far_dtype = str(self.Uf.dtype)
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
        if np.dtype(near_dtype) not in (np.float64, np.float32):
            raise ValueError(f"near_dtype is 'float64' or 'float32', not {near_dtype!r}")
        self.Df = (np.concatenate(Dl) if Dl else np.zeros(0)).astype(near_dtype, copy=False)
        self.threads = _resolve_threads(threads)
        self.nlr, self.ndn = len(meta), len(dmeta)
        self.ranks = meta[:, 4] if len(meta) else np.zeros(0, np.int64)
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage = len(self.Uf) + len(self.Vf)  # entries of the low-rank factors
        self.dense_entries = len(self.Df)
        self.nbytes = self.Uf.nbytes + self.Vf.nbytes + self.Df.nbytes  # memory held by the operator
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  KernelHMatrix: N = {N}, {self.nlr} low-rank blocks (mean rank {self.ranks.mean() if self.nlr else 0:.1f}, max {self.kmax}), "
                  f"{self.ndn} near; {self.nbytes / 1e6:.1f} MB against {N * self.Nc * 8 / 1e6:.0f} MB dense; "
                  f"sym = {self.sym}; {self.n_unconverged} blocks at kmax; setup {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def apply(self, Q):
        """K Q for Q of shape (Nc,) or (Nc, nd) in the columns' original order; result in the rows' original order."""
        one = Q.ndim == 1
        Qp = np.ascontiguousarray((Q[:, None] if one else Q)[self.permc], dtype=np.float64)
        nmax = max(self.N, self.Nc)
        args = (nmax, Qp, Qp.shape[1], *self.lr, self.lr_tr, self.Uf, self.Vf, self.kmax, *self.dn, self.dn_tr, self.Df)
        Yv = product(args, self.storage + self.dense_entries, self.threads)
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
