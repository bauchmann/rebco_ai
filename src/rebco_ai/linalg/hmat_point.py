"""H-matrix of the 3D point kernel summed over images: the far field of the surface-current solvers.

    K_ij = sum_m  w_m / |x_i - (R_m x_j + t_m)|            (the identity image leaves out i = j)

One cluster tree for rows and columns; a block is admissible if it is far from EVERY image of the other one;
admissible blocks by ACA with partial pivoting, the others stored. The storage and the product are those of
``hmat.KernelHMatrix``; what differs is that the kernel is compiled, which is what makes the set-up fast (a
row of an ACA step is a loop here, not a Python call), and that one matrix holds all images.

Against the research code (``striation/hmat.py`` ``HMatrix`` and ``hmat_img.py`` ``ImgHMatrix``, which this
replaces together):
  * blocks are compressed in parallel (threads; the compiled ACA releases the interpreter lock);
  * a symmetric image set (closed under inversion, as periodic and mirror sets are) is stored once: half the
    memory and half the set-up;
  * the near blocks are always stored (the research code re-evaluated them in every product where there were
    no images);
  * a block whose ACA meets rows that vanish (points on a mirror plane with an odd weight) is stored exactly
    instead of being declared zero after six of them.
"""

import time

import numba as nb
import numpy as np

from .hmat import cluster_tree, compress_blocks, numba_threads, product, push_pair
from .threads import resolve as resolve_threads

# The smallest ACA tolerance at which the low-rank factors are stored in float32 by default (D40). float32 rounds a
# factor entry to 6e-8 relative; a product then moves by 2-3e-8 relative (measured at 1e4 and 1e5 points: PERFORMANCE.md
# "H-matrix product kernel"), 300-500 times inside 1e-5, the sheets' far-field tolerance (D37). Below it: float64.
FP32_MIN_TOL = 1e-5

__all__ = ["PointHMatrix", "combine_images", "mirror_images", "periodic_images", "sector_images"]


def periodic_images(period, n, axis=2):
    """Translations by k x period along ``axis`` for k = -n .. n: [(R, t, weight)]."""
    out = []
    for k in range(-n, n + 1):
        t = np.zeros(3)
        t[axis] = k * period
        out.append((np.eye(3), t, 1.0))
    return out


def mirror_images(planes, signs=None):
    """Mirror planes through the origin, ``planes`` a subset of "xyz" (the plane NORMAL to that axis), with the
    weight ``signs[k]`` (+1 even, -1 odd) for a reflection in the k-th: all 2^k combinations, [(R, t, weight)]."""
    import itertools

    axes = ["xyz".index(c) for c in planes]
    out = []
    for combo in itertools.product([0, 1], repeat=len(axes)):
        R, s = np.eye(3), 1.0
        for k, (a, on) in enumerate(zip(axes, combo, strict=True)):
            if on:
                R[a, a] = -1.0
                if signs is not None:
                    s *= signs[k]
        out.append((R, np.zeros(3), s))
    return out


def sector_images(n, antiperiodic=True, axis=2):
    """The rotations by k x 2 pi / n about ``axis`` through the origin, k = 0 .. n - 1, with the weight (-1)^k
    (antiperiodic: the current changes sign from one sector to the next, n even; a 2m-pole magnet has n = 2m) or
    1 (periodic): [(R, t, weight)]. The model is then one sector of 2 pi / n."""
    n = int(n)
    if n < 1 or (antiperiodic and n % 2):
        raise ValueError("sector_images: n >= 1, and even for an antiperiodic sector")
    a, b = [(1, 2), (2, 0), (0, 1)][axis]
    out = []
    for k in range(n):
        phi = 2.0 * np.pi * k / n
        R = np.eye(3)
        R[a, a] = R[b, b] = np.cos(phi)
        R[a, b], R[b, a] = -np.sin(phi), np.sin(phi)
        R[np.abs(R) < 1e-15] = 0.0
        out.append((R, np.zeros(3), -1.0 if (antiperiodic and k % 2) else 1.0))
    return out


def combine_images(first, second):
    """All products of two sets of images, x -> R1 (R2 x + t2) + t1 with the weight w1 w2: a sector with a mirror
    plane or with a period along its axis. The two sets must commute (as those do), or the result is not a group."""
    out = []
    for R1, t1, w1 in first:
        for R2, t2, w2 in second:
            out.append((np.asarray(R1, float) @ np.asarray(R2, float), np.asarray(R1, float) @ np.asarray(t2, float) + np.asarray(t1, float), float(w1) * float(w2)))
    return out


@nb.njit(cache=True, fastmath=True, nogil=True)
def _k(X, sp, i, j, R, t, w, idm):
    """sum over the images m and the sub-points a of i and b of j of  w_m W_a W_b / |x_a - g_m x_b|.  X (M, 4): the
    sub-points and their weights; sp (N + 1,): where each point's sub-points start. A plain point is one sub-point
    of weight 1, and the sum is the point kernel it always was."""
    s = 0.0
    for m in range(w.shape[0]):
        if m == idm and i == j:
            continue
        for b in range(sp[j], sp[j + 1]):
            yx = R[m, 0, 0] * X[b, 0] + R[m, 0, 1] * X[b, 1] + R[m, 0, 2] * X[b, 2] + t[m, 0]
            yy = R[m, 1, 0] * X[b, 0] + R[m, 1, 1] * X[b, 1] + R[m, 1, 2] * X[b, 2] + t[m, 1]
            yz = R[m, 2, 0] * X[b, 0] + R[m, 2, 1] * X[b, 1] + R[m, 2, 2] * X[b, 2] + t[m, 2]
            for a in range(sp[i], sp[i + 1]):
                dx = X[a, 0] - yx
                dy = X[a, 1] - yy
                dz = X[a, 2] - yz
                s += w[m] * X[a, 3] * X[b, 3] / np.sqrt(dx * dx + dy * dy + dz * dz)
    return s


@nb.njit(cache=True, nogil=True)
def _aca(X, sp, rs, re, cs, ce, tol, kmax, R, t, w, idm):
    """ACA with partial pivoting of the block rows rs:re, columns cs:ce. Returns (U, V, k); k = -1: not
    converged within kmax, or a vanishing row was met (the block is then stored exactly by the caller)."""
    U = np.zeros((re - rs, kmax))
    V = np.zeros((ce - cs, kmax))
    k = _aca_into(X, sp, rs, re, cs, ce, tol, kmax, R, t, w, idm, U, V)
    return U, V, k


@nb.njit(cache=True, nogil=True)
def _aca_into(X, sp, rs, re, cs, ce, tol, kmax, R, t, w, idm, U, V):
    """``_aca`` into the slots U (m, >= kmax) and V (n, >= kmax); only the first k columns are written. Returns k."""
    m = re - rs
    n = ce - cs
    used = np.zeros(m, np.bool_)
    row = np.empty(n)
    k = 0
    norm2 = 0.0
    i = 0
    while k < kmax:
        used[i] = True
        for j in range(n):
            s = _k(X, sp, rs + i, cs + j, R, t, w, idm)
            for q in range(k):
                s -= U[i, q] * V[j, q]
            row[j] = s
        jm = 0
        am = 0.0
        for j in range(n):
            if abs(row[j]) > am:
                am = abs(row[j])
                jm = j
        if am < 1e-300:
            return -1
        piv = row[jm]
        for j in range(n):
            V[j, k] = row[j] / piv
        for ii in range(m):
            s = _k(X, sp, rs + ii, cs + jm, R, t, w, idm)
            for q in range(k):
                s -= U[ii, q] * V[jm, q]
            U[ii, k] = s
        nu2 = 0.0
        nv2 = 0.0
        for ii in range(m):
            nu2 += U[ii, k] * U[ii, k]
        for j in range(n):
            nv2 += V[j, k] * V[j, k]
        cr = 0.0
        for q in range(k):
            a = 0.0
            b = 0.0
            for ii in range(m):
                a += U[ii, k] * U[ii, q]
            for j in range(n):
                b += V[j, k] * V[j, q]
            cr += a * b
        norm2 += nu2 * nv2 + 2.0 * cr
        k += 1
        if np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2)):
            return k
        am = -1.0
        nxt = -1
        for ii in range(m):
            if not used[ii] and abs(U[ii, k - 1]) > am:
                am = abs(U[ii, k - 1])
                nxt = ii
        if nxt < 0:
            return k
        i = nxt
    return -1


@nb.njit(cache=True, nogil=True)
def _aca_lane(X, sp, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, R, t, w, idm, p):
    for a in range(lane_ptr[p], lane_ptr[p + 1]):
        b = lane_idx[a]
        m, n, km = re_a[b] - rs_a[b], ce_a[b] - cs_a[b], km_a[b]
        U = Uw[wu[b] : wu[b] + m * km].reshape((m, km))
        V = Vw[wv[b] : wv[b] + n * km].reshape((n, km))
        kout[b] = _aca_into(X, sp, rs_a[b], re_a[b], cs_a[b], ce_a[b], tol, km, R, t, w, idm, U, V)


@nb.njit(parallel=True, cache=True)
def _aca_par(X, sp, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, R, t, w, idm):
    for p in nb.prange(len(lane_ptr) - 1):
        _aca_lane(X, sp, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, R, t, w, idm, p)


@nb.njit(cache=True)
def _partition(lo, hi, kids, ilo, ihi, diam, eta):
    """The dual-tree traversal of one cluster tree against itself and its images: (admissible (L, 2), inadmissible
    (D, 2)) pairs of nodes, in the order of the Python loop it replaces (a stack, children pushed in the order
    (ls, lt), (ls, rt), (rs, lt), (rs, rt)). A pair is admissible if it is apart from EVERY image of the column
    node and min(diam) <= eta x the smallest such distance."""
    nimg = ilo.shape[1]
    stack = np.empty((64, 2), np.int64)
    ns = 0
    stack = push_pair(stack, ns, 0, 0)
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
            for c in range(3):
                g = max(0.0, max(lo[s, c] - ihi[t, m, c], ilo[t, m, c] - hi[s, c]))
                g2 += g * g
            dist = min(dist, np.sqrt(g2))
        if dist > 0 and min(diam[s], diam[t]) <= eta * dist:
            lr = push_pair(lr, nl, s, t)
            nl += 1
            continue
        ls, rs_, lt, rt = kids[s, 0], kids[s, 1], kids[t, 0], kids[t, 1]
        if ls < 0 and lt < 0:
            dn = push_pair(dn, nd, s, t)
            nd += 1
        elif ls < 0:
            stack = push_pair(stack, ns, s, lt)
            stack = push_pair(stack, ns + 1, s, rt)
            ns += 2
        elif lt < 0:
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


def _mirrored(pairs, nc):
    """True if the set of pairs (s, t) equals the set of (t, s)."""
    a = np.sort(pairs[:, 0] * nc + pairs[:, 1])
    b = np.sort(pairs[:, 1] * nc + pairs[:, 0])
    return bool(np.array_equal(a, b))


@nb.njit(parallel=True, cache=True)
def _fill(X, sp, rs_a, re_a, cs_a, ce_a, off, D, R, t, w, idm):
    for b in nb.prange(len(rs_a)):
        rs = rs_a[b]
        cs = cs_a[b]
        nn = ce_a[b] - cs
        o = off[b]
        for i in range(rs, re_a[b]):
            for j in range(cs, ce_a[b]):
                D[o + (i - rs) * nn + (j - cs)] = _k(X, sp, i, j, R, t, w, idm)


def _box_images(lo, hi, R, t):
    """Bounding boxes of the images of the boxes lo..hi (nc, 3) under x -> R x + t: (nc, 3) each."""
    corners = np.stack([np.where(np.array(c)[None, :] == 0, lo, hi) for c in ((a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1))], axis=1)
    Y = corners @ R.T + t
    return Y.min(axis=1), Y.max(axis=1)


class PointHMatrix:
    """X (N, 3). images: [(R (3, 3), t (3,), weight)], default the identity alone; the identity must be among
    them. tol: ACA tolerance (relative, Frobenius, per block). sym: None stores half if the image set allows
    it. threads: for the set-up and, on large matrices, the product (default ``linalg.threads.default_threads()``:
    numba's count capped by the physical performance cores; the product is serial below ``hmat.PAR_MIN_ENTRIES``).
    far_dtype: storage of the low-rank factors, summed in float64 either way. None (default): "float32" where
    tol >= ``FP32_MIN_TOL`` (1e-5, the sheets' far field: D37, D40), "float64" below, where float32's rounding
    would no longer sit well inside the tolerance."""

    def __init__(self, X, images=None, leaf=64, eta=1.5, tol=1e-7, kmax=128, sym=None, threads=None, verbose=False, sub=None, far_dtype=None):
        t0 = time.time()
        self._dev = self.device = self.device_name = self._fused = None  # see ``to_device``
        X = np.ascontiguousarray(X, float)
        N = len(X)
        images = [(np.eye(3), np.zeros(3), 1.0)] if images is None else images
        Rm = np.ascontiguousarray([np.asarray(r, float) for r, _, _ in images]).reshape(-1, 3, 3)
        tm = np.ascontiguousarray([np.asarray(t, float) for _, t, _ in images]).reshape(-1, 3)
        wm = np.ascontiguousarray([float(w) for _, _, w in images])
        ident = [m for m in range(len(wm)) if np.allclose(Rm[m], np.eye(3)) and np.allclose(tm[m], 0.0)]
        if len(ident) != 1:
            raise ValueError("the images must contain the identity exactly once")
        idm = ident[0]
        self.R, self.t, self.w, self.idm = Rm, tm, wm, idm
        self.threads = resolve_threads(threads)
        far_dtype = ("float32" if tol >= FP32_MIN_TOL else "float64") if far_dtype is None else far_dtype
        closed = self._closed_under_inversion()
        if sym and not closed:
            raise ValueError("sym=True needs an image set that contains the inverse of each image with the same weight")
        sym = closed if sym is None else bool(sym)
        perm, st, en, lo, hi, kids = cluster_tree(X, leaf)
        self.perm, self.iperm, self.N = perm, np.argsort(perm), N
        # sub = (ptr (N + 1,), Y (M, 3), W (M,)): point i stands for an element that is not small against the
        # distances the far field begins at (a needle), and its part of the kernel is the sum over its sub-points
        # Y[ptr[i] : ptr[i + 1]] with the weights W (which sum to 1). The clusters' boxes are then those of the
        # sub-points, so that the admissibility test sees the elements' extent. Without it: the points themselves.
        if sub is None:
            sp = np.arange(N + 1, dtype=np.int64)
            Xs = np.ascontiguousarray(np.column_stack([X[perm], np.ones(N)]))
        else:
            ptr, Ys, Ws = np.asarray(sub[0], np.int64), np.asarray(sub[1], float), np.asarray(sub[2], float)
            cnt = np.diff(ptr)[perm]
            sp = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
            take = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in perm]) if N else np.zeros(0, np.int64)
            Xs = np.ascontiguousarray(np.column_stack([Ys[take], Ws[take]]))
            for c in range(len(st)):  # the boxes of the sub-points of every cluster
                seg = Xs[sp[st[c]] : sp[en[c]], :3]
                lo[c], hi[c] = seg.min(axis=0), seg.max(axis=0)
        self.n_sub = len(Xs)
        diam = np.linalg.norm(hi - lo, axis=1)
        ib = [_box_images(lo, hi, Rm[m], tm[m]) for m in range(len(wm))]
        ilo, ihi = np.ascontiguousarray(np.stack([b[0] for b in ib], axis=1)), np.ascontiguousarray(np.stack([b[1] for b in ib], axis=1))  # (nc, nimg, 3)
        nc = len(st)
        kid = np.ascontiguousarray(np.array(kids, np.int64).reshape(-1, 2))
        lr, dn = _partition(np.ascontiguousarray(lo, float), np.ascontiguousarray(hi, float), kid, ilo, ihi, diam, float(eta))
        if sym and not (_mirrored(lr, nc) and _mirrored(dn, nc)):
            sym = False  # boxes of images need not mirror exactly: store everything
        if sym:
            lr = lr[lr[:, 0] < lr[:, 1]]
            dn = dn[dn[:, 0] <= dn[:, 1]]
        self.sym = bool(sym)
        st, en = np.asarray(st, np.int64), np.asarray(en, np.int64)
        # the admissible blocks, compressed in one prange per batch into bounded slots and compacted (hmat.compress_blocks)
        rs_a, re_a, cs_a, ce_a = (np.ascontiguousarray(a) for a in (st[lr[:, 0]], en[lr[:, 0]], st[lr[:, 1]], en[lr[:, 1]]))
        km_a = np.minimum(np.minimum(re_a - rs_a, ce_a - cs_a), int(kmax)).astype(np.int64)

        def run(b0, b1, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout):
            _aca_par(Xs, sp, rs_a[b0:b1], re_a[b0:b1], cs_a[b0:b1], ce_a[b0:b1], km_a[b0:b1], lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, Rm, tm, wm, idm)

        kk, keep, self.Uf, self.Vf, uo, vo = compress_blocks(re_a - rs_a, ce_a - cs_a, km_a, run, self.threads, far_dtype)
        self.far_dtype = str(self.Uf.dtype)
        self.n_exact_far = int((~keep).sum())  # admissible blocks stored exactly (not compressible, or a vanishing row)
        trl = (lr[:, 0] != lr[:, 1]) & sym
        self.lr = [np.ascontiguousarray(a[keep]) for a in (rs_a, re_a, cs_a, ce_a, kk, uo, vo)]
        self.lr_tr = np.ascontiguousarray(trl[keep])
        dn = np.concatenate([dn, lr[~keep]]) if self.n_exact_far else dn
        dm = np.column_stack([st[dn[:, 0]], en[dn[:, 0]], st[dn[:, 1]], en[dn[:, 1]]]).astype(np.int64).reshape(-1, 4)
        sizes = (dm[:, 1] - dm[:, 0]) * (dm[:, 3] - dm[:, 2])
        off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(dm) else np.zeros(0, np.int64)
        self.Df = np.empty(int(sizes.sum()))
        if len(dm):
            with numba_threads(self.threads):
                _fill(Xs, sp, dm[:, 0].copy(), dm[:, 1].copy(), dm[:, 2].copy(), dm[:, 3].copy(), off, self.Df, Rm, tm, wm, idm)
        self.dn = [np.ascontiguousarray(dm[:, i]) for i in range(4)] + [off]
        self.dn_tr = np.ascontiguousarray((dn[:, 0] != dn[:, 1]) & sym)
        self.nlr, self.ndn = len(self.lr[0]), len(dm)
        self.ranks = self.lr[4]
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage, self.dense_entries = len(self.Uf) + len(self.Vf), len(self.Df)
        self.nbytes = self.Uf.nbytes + self.Vf.nbytes + self.Df.nbytes
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  PointHMatrix: N = {N}, {len(wm)} images, {self.nlr} low-rank blocks (mean rank {self.ranks.mean() if self.nlr else 0:.1f}), "
                  f"{self.ndn} stored; {self.nbytes / 1e6:.0f} MB ({self.far_dtype} factors); sym = {self.sym}; setup {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def _closed_under_inversion(self):
        for m in range(len(self.w)):
            Ri, ti = self.R[m].T, -self.R[m].T @ self.t[m]
            if not any(np.allclose(self.R[k], Ri) and np.allclose(self.t[k], ti, atol=1e-12 * (1.0 + np.abs(ti).max())) and self.w[k] == self.w[m]
                       for k in range(len(self.w))):  # fmt: skip
                return False
        return True

    def apply(self, Q):
        """K Q for Q (N,) or (N, nd), in the original order of the points."""
        if self._dev is not None:
            xp, bt, add, host = self._dev
            Qh = np.ascontiguousarray(Q, dtype=np.float64)
            if self.device == "gpu":  # counted, so that a run can say what crossed the bus (linalg.device)
                from .device import transfers

                transfers["to_device_calls"] += 1
                transfers["to_device_bytes"] += Qh.nbytes
                transfers["to_host_calls"] += 1
                transfers["to_host_bytes"] += Qh.nbytes
            if self._fused is not None:
                return host(self._fused(xp.asarray(Qh)))
            return host(self.apply_batched(xp.asarray(Qh), bt, xp=xp, scatter_add=add))
        one = Q.ndim == 1
        Qp = np.ascontiguousarray((Q[:, None] if one else Q)[self.perm], dtype=np.float64)
        args = (self.N, Qp, Qp.shape[1], *self.lr, self.lr_tr, self.Uf, self.Vf, self.kmax, *self.dn, self.dn_tr, self.Df)
        Y = product(args, self.storage + self.dense_entries, self.threads)
        Y = Y[self.iperm]
        return Y[:, 0] if one else Y

    def apply_resident(self, Q):
        """K Q for Q already in the device's array library (cupy for "gpu", numpy for "batched"), the result left
        there: no transfer. Needs ``to_device("gpu" | "batched")`` first."""
        if self._dev is None:
            raise RuntimeError("apply_resident: the H-matrix is on no device (to_device first)")
        xp, bt, add, _host = self._dev
        if self._fused is not None:
            return self._fused(Q)
        return self.apply_batched(xp.ascontiguousarray(Q, dtype=xp.float64), bt, xp=xp, scatter_add=add)

    # ------------------------------------------------------------------ a product for an array library (GPU)
    def to_device(self, device, kernel="fused"):
        """Where ``apply`` runs from now on. Returns self.

        "gpu"      the product on the GPU. kernel="fused" (default since 0.93.0): two CUDA kernels over all blocks
                   as stored, float32 factors kept (``linalg.hmat_gpu``); kernel="batched": the batched product
                   with cupy, blocks grouped by shape and padded to float64 (until 0.93.0; a few launches per
                   group of blocks of equal shape, so 25 ms or more per product whatever the size). The blocks are
                   copied there once; ``apply`` sends a vector there and back at every product, ``apply_resident``
                   none. Needs cupy and a device (a cluster job: ``submit(gpus=1)``); raises
                   RuntimeError where there is none, so that a run asked for on a GPU does not quietly take hours
                   on a CPU.
        "batched"  the same product with numpy on the CPU. Slower than the compiled product: it exists so that
                   the GPU path, which a machine without a GPU cannot test, differs from a tested one by the
                   array library only.
        None       the compiled product on the CPU (the default).
        """
        if kernel not in ("fused", "batched"):
            raise ValueError(f"kernel is 'fused' or 'batched', not {kernel!r}")
        self._fused = None
        if device is None:
            self._dev = None
        elif device == "batched":
            self._dev = (np, self.batches(np), None, np.asarray)
        elif device == "gpu":
            try:
                import cupy
                import cupyx

                dev = cupy.cuda.Device()
                name = cupy.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
            except Exception as e:  # no cupy, no driver, no device: all end here, with the reason
                raise RuntimeError(f"device=\"gpu\": no GPU can be used here ({type(e).__name__}: {e}). It needs cupy (cupy-cuda12x) and a CUDA device; "
                                   "a cluster job gets both with submit(gpus=1).") from e  # fmt: skip
            if kernel == "fused":
                from .hmat_gpu import FusedProduct

                self._fused = FusedProduct(self, cupy)
                self._dev = (cupy, None, cupyx.scatter_add, cupy.asnumpy)
            else:
                self._dev = (cupy, self.batches(cupy), cupyx.scatter_add, cupy.asnumpy)
            self.device_name = f"{name} (cupy {cupy.__version__}, {kernel} kernel)"
        else:
            raise ValueError(f"device is None, \"gpu\" or \"batched\", not {device!r}")
        self.device = device
        return self

    def batches(self, xp=np):
        """The blocks grouped by shape, for a product made of batched matrix products: per group of low-rank
        blocks of m x n points (rs, cs (nb,), U (nb, m, k), V (nb, n, k), transposed too (nb,)), the ranks
        padded with zeros to the group's largest; per group of stored blocks (rs, cs, D (nb, m, n), transposed
        too). xp: the array library that holds them (numpy, or cupy on a GPU: the same calls).
        This is the form a GPU wants: a few large products instead of ``nlr`` small ones. On the CPU the compiled
        ``apply`` is the faster one; ``apply_batched`` with numpy is there to be tested against it, so that the
        GPU path, which this machine cannot run, differs from a tested one by the array library only."""
        rs, re, cs, ce, kk, uo, vo = self.lr
        low = {}
        for b in range(self.nlr):
            low.setdefault((int(re[b] - rs[b]), int(ce[b] - cs[b])), []).append(b)
        out_low = []
        for (m, n), bl in low.items():
            kb = int(max(kk[b] for b in bl))
            U, V = np.zeros((len(bl), m, kb)), np.zeros((len(bl), n, kb))
            for q, b in enumerate(bl):
                k = int(kk[b])
                U[q, :, :k] = self.Uf[uo[b] : uo[b] + m * k].reshape(m, k)
                V[q, :, :k] = self.Vf[vo[b] : vo[b] + n * k].reshape(n, k)
            out_low.append((xp.asarray(rs[bl]), xp.asarray(cs[bl]), xp.asarray(U), xp.asarray(V), xp.asarray(self.lr_tr[bl])))
        ds, de, dcs, dce, off = self.dn
        dense = {}
        for b in range(self.ndn):
            dense.setdefault((int(de[b] - ds[b]), int(dce[b] - dcs[b])), []).append(b)
        out_dense = []
        for (m, n), bl in dense.items():
            D = np.stack([self.Df[off[b] : off[b] + m * n].reshape(m, n) for b in bl])
            out_dense.append((xp.asarray(ds[bl]), xp.asarray(dcs[bl]), xp.asarray(D), xp.asarray(self.dn_tr[bl])))
        return dict(low=out_low, dense=out_dense, perm=xp.asarray(self.perm), iperm=xp.asarray(self.iperm))

    def apply_batched(self, Q, batches=None, xp=np, scatter_add=None):
        """K Q as ``apply``, from ``batches`` (made once, with the same xp): gathers, batched products and
        scattered sums only. scatter_add(Y, index, values): the library's unbuffered ``Y[index] += values``
        (default ``xp.add.at``; with cupy pass ``cupyx.scatter_add``). Q and the result live in xp."""
        bt = self.batches(xp) if batches is None else batches
        add = (lambda Y, idx, v: xp.add.at(Y, idx, v)) if scatter_add is None else scatter_add
        one = Q.ndim == 1
        Qp = (Q[:, None] if one else Q)[bt["perm"]]
        Y = xp.zeros(Qp.shape, dtype=Qp.dtype)

        def block(rs, cs, m, n, left, right, tr):
            ri, ci = rs[:, None] + xp.arange(m)[None, :], cs[:, None] + xp.arange(n)[None, :]
            add(Y, ri, left(Qp[ci]))  # (nb, m, nd) onto the rows of each block
            if bool(tr.any()):  # the blocks stored once for a symmetric kernel: their transpose as well
                add(Y, ci[tr], right(Qp[ri[tr]], tr))

        for rs, cs, U, V, tr in bt["low"]:
            Ut, Vt = xp.swapaxes(U, 1, 2), xp.swapaxes(V, 1, 2)
            block(rs, cs, U.shape[1], V.shape[1], lambda q, U=U, Vt=Vt: xp.matmul(U, xp.matmul(Vt, q)), lambda q, tr, V=V, Ut=Ut: xp.matmul(V[tr], xp.matmul(Ut[tr], q)), tr)
        for rs, cs, D, tr in bt["dense"]:
            block(rs, cs, D.shape[1], D.shape[2], lambda q, D=D: xp.matmul(D, q), lambda q, tr, D=D: xp.matmul(xp.swapaxes(D, 1, 2)[tr], q), tr)
        Y = Y[bt["iperm"]]
        return Y[:, 0] if one else Y

    def info(self):
        out = dict(points=self.N, images=len(self.w), low_rank_blocks=self.nlr, stored_blocks=self.ndn, mean_rank=float(self.ranks.mean()) if self.nlr else 0.0,
                   max_rank=self.kmax, megabytes=self.nbytes / 1e6, far_dtype=self.far_dtype, symmetric_storage=self.sym,
                   far_blocks_stored_exactly=self.n_exact_far, setup_s=round(self.t_setup, 3))  # fmt: skip
        if self.device is not None:
            out["device"] = self.device if self.device_name is None else f"{self.device}: {self.device_name}"
        return out
