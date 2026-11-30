"""PointHMatrix set-up before and after compiling its bookkeeping (runtime audit R7), in one process.
PERFORMANCE.md "H-matrix set-up".

    python bench_hmat_setup.py [N=10000,100000,300000] [threads=1,8] [reps=2] [tol=1e-5] [iron=10,5]

Geometry as ``bench_hmat_kernel.py`` (N points on 20 tapes 0.3 mm apart, 4 mm wide). For each N and thread
count: the set-up as it was (``OldPointHMatrix``, the constructor of ``linalg/hmat_point.py`` at e517d90 verbatim:
a Python dual-tree loop, one ThreadPoolExecutor future per admissible block, per-block copies concatenated) and
as it is (``PointHMatrix``: a compiled traversal, all blocks in one prange per batch into bounded slots,
compacted). Wall time: the best of ``reps`` after a warm-up that compiles. Then the two operators compared: the
same blocks (metadata equal), the same ranks, the largest factor difference, and the products with 3 random
columns (max-abs relative to the largest entry).

The same for the iron BEM's single and double layer (``em3d.iron_bem.BEMHMatrix``, tol 1e-6, ``OldBEMHMatrix``
the constructor at e517d90) on the yoke of ``time_iron_bem.py`` meshed at ``iron`` mm.

Writes ``bench_hmat_setup.json`` into $REBCO_OUT (or the working directory).
"""

import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

from rebco_ai.em3d.iron_bem import DOUBLE, SINGLE, BEMHMatrix
from rebco_ai.em3d.iron_bem import _aca as _aca_bem
from rebco_ai.em3d.iron_bem import _box_images as _box_images_bem
from rebco_ai.em3d.iron_bem import _fill as _fill_bem
from rebco_ai.em3d.volume import box_tets
from rebco_ai.kernels.tri3d import DUNAVANT7
from rebco_ai.linalg.hmat import cluster_tree, far_factors
from rebco_ai.linalg.hmat_point import FP32_MIN_TOL, PointHMatrix, _aca, _box_images, _fill
from rebco_ai.linalg.threads import physical_cores
from rebco_ai.linalg.threads import resolve as resolve_threads


class OldPointHMatrix(PointHMatrix):
    """The set-up at e517d90 (copied verbatim); the product and everything else inherited."""

    def __init__(self, X, images=None, leaf=64, eta=1.5, tol=1e-7, kmax=128, sym=None, threads=None, verbose=False, sub=None, far_dtype=None):
        t0 = time.time()
        self._dev = self.device = self.device_name = None  # see ``to_device``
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
        ilo, ihi = np.stack([b[0] for b in ib], axis=1), np.stack([b[1] for b in ib], axis=1)  # (nc, nimg, 3)
        lr, dn, stack = [], [], [(0, 0)]
        while stack:
            s, t = stack.pop()
            gap = np.maximum(0.0, np.maximum(lo[s][None, :] - ihi[t], ilo[t] - hi[s][None, :]))
            dist = float(np.min(np.linalg.norm(gap, axis=1)))
            if dist > 0 and min(diam[s], diam[t]) <= eta * dist:
                lr.append((s, t))
                continue
            (ls, rs_), (lt, rt) = kids[s], kids[t]
            if ls < 0 and lt < 0:
                dn.append((s, t))
            elif ls < 0:
                stack += [(s, lt), (s, rt)]
            elif lt < 0:
                stack += [(ls, t), (rs_, t)]
            else:
                stack += [(ls, lt), (ls, rt), (rs_, lt), (rs_, rt)]
        if sym and (set(lr) != {(t, s) for s, t in lr} or set(dn) != {(t, s) for s, t in dn}):
            sym = False  # boxes of images need not mirror exactly: store everything
        if sym:
            lr = [(s, t) for s, t in lr if s < t]
            dn = [(s, t) for s, t in dn if s <= t]
        self.sym = bool(sym)

        def compress(st_):
            s, t = st_
            km = int(min(kmax, en[s] - st[s], en[t] - st[t]))
            U, V, k = _aca(Xs, sp, st[s], en[s], st[t], en[t], tol, km, Rm, tm, wm, idm)
            m, n = en[s] - st[s], en[t] - st[t]
            if k < 0 or k * (m + n) >= m * n:
                return None
            return np.ascontiguousarray(U[:, :k]), np.ascontiguousarray(V[:, :k])

        order = sorted(range(len(lr)), key=lambda b: -(en[lr[b][0]] - st[lr[b][0]]) * (en[lr[b][1]] - st[lr[b][1]]))
        res = [None] * len(lr)
        if self.threads > 1 and len(lr) > 8:
            _aca(Xs, sp, 0, min(N, 2), 0, min(N, 2), tol, 1, Rm, tm, wm, idm)  # compile before the threads start
            with ThreadPoolExecutor(self.threads) as ex:
                for b, r in zip(order, ex.map(lambda b: compress(lr[b]), order), strict=True):
                    res[b] = r
        else:
            for b in order:
                res[b] = compress(lr[b])
        Ul, Vl, meta, extra = [], [], [], []
        uo = vo = 0
        for (s, t), r in zip(lr, res, strict=True):
            if r is None:
                extra.append((s, t))
                continue
            U, V = r
            k = U.shape[1]
            Ul.append(U.ravel())
            Vl.append(V.ravel())
            meta.append((st[s], en[s], st[t], en[t], k, uo, vo, sym and s != t))
            uo += U.size
            vo += V.size
        self.n_exact_far = len(extra)  # admissible blocks stored exactly (not compressible, or a vanishing row)
        meta = np.array(meta, dtype=np.int64).reshape(-1, 8)
        self.lr = [np.ascontiguousarray(meta[:, i]) for i in range(7)]
        self.lr_tr = np.ascontiguousarray(meta[:, 7].astype(np.bool_))
        self.Uf, self.Vf = far_factors(Ul, Vl, far_dtype)
        self.far_dtype = str(self.Uf.dtype)
        dn = dn + extra
        dm = np.array([(st[s], en[s], st[t], en[t]) for s, t in dn], dtype=np.int64).reshape(-1, 4)
        sizes = (dm[:, 1] - dm[:, 0]) * (dm[:, 3] - dm[:, 2])
        off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(dm) else np.zeros(0, np.int64)
        self.Df = np.empty(int(sizes.sum()))
        if len(dm):
            _fill(Xs, sp, dm[:, 0].copy(), dm[:, 1].copy(), dm[:, 2].copy(), dm[:, 3].copy(), off, self.Df, Rm, tm, wm, idm)
        self.dn = [np.ascontiguousarray(dm[:, i]) for i in range(4)] + [off]
        self.dn_tr = np.ascontiguousarray(np.array([sym and s != t for s, t in dn], np.bool_))
        self.nlr, self.ndn = len(meta), len(dm)
        self.ranks = meta[:, 4] if len(meta) else np.zeros(0, np.int64)
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage, self.dense_entries = len(self.Uf) + len(self.Vf), len(self.Df)
        self.nbytes = self.Uf.nbytes + self.Vf.nbytes + self.Df.nbytes
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  PointHMatrix: N = {N}, {len(wm)} images, {self.nlr} low-rank blocks (mean rank {self.ranks.mean() if self.nlr else 0:.1f}), "
                  f"{self.ndn} stored; {self.nbytes / 1e6:.0f} MB ({self.far_dtype} factors); sym = {self.sym}; setup {self.t_setup:.1f} s", flush=True)  # fmt: skip


class OldBEMHMatrix(BEMHMatrix):
    """The iron BEM's set-up at e517d90 (copied verbatim, its module functions renamed); the rest inherited."""

    def __init__(self, kind, geo, images, tol=1e-6, leaf=64, eta=1.5, kmax=128, near=10.0, threads=None, unsigned=False, rowsum=False, verbose=False):
        t0 = time.time()
        self.kind = int(kind)
        cen, V = np.ascontiguousarray(geo["cen"], float), np.ascontiguousarray(geo["V"], float)
        nrm, area = np.ascontiguousarray(geo["nrm"], float), np.ascontiguousarray(geo["area"], float)
        tnode, nb_ = np.asarray(geo["tnode"], np.int64), int(geo["nb"])
        nt = len(cen)
        hsz = np.ascontiguousarray(np.max(np.linalg.norm(V - np.roll(V, 1, axis=1), axis=2), axis=1))
        # the nodes' patches: (triangle, corner) pairs sorted by node
        flat = tnode.ravel()
        order = np.argsort(flat, kind="stable")
        ptri = np.ascontiguousarray((order // 3).astype(np.int64))
        pcor = np.ascontiguousarray((order % 3).astype(np.int64))
        pptr = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=nb_))]).astype(np.int64)
        R = np.ascontiguousarray([np.asarray(r, float) for r, _, _ in images]).reshape(-1, 3, 3)
        tt = np.ascontiguousarray([np.asarray(x, float) for _, x, _ in images]).reshape(-1, 3)
        w = np.ascontiguousarray([abs(float(s)) if unsigned else float(s) for _, _, s in images])
        Q = np.ascontiguousarray(DUNAVANT7)
        self.data = (cen, V, nrm, area, hsz, pptr, ptri, pcor, R, tt, w, Q, float(near))
        self.threads = resolve_threads(threads)
        # trees: rows on the centroids; columns on the triangles' centroids or the nodes, with the boxes of their extent
        rperm, rst, ren, rlo, rhi, rkids = cluster_tree(cen, leaf)
        if self.kind == SINGLE:
            cpts, elo, ehi = cen, V.min(axis=1), V.max(axis=1)
        else:
            pts = np.zeros((nb_, 3))
            np.add.at(pts, flat, np.repeat(cen, 3, axis=0))
            cnt = np.bincount(flat, minlength=nb_)[:, None]
            Vt = V[ptri]
            elo, ehi = np.full((nb_, 3), np.inf), np.full((nb_, 3), -np.inf)
            np.minimum.at(elo, flat[order], Vt.min(axis=1))
            np.maximum.at(ehi, flat[order], Vt.max(axis=1))
            cpts = pts / np.maximum(cnt, 1)
            # a node's own position is in its patch; the centre of the patch only orders the tree
        cperm, cst, cen_, clo, chi, ckids = cluster_tree(cpts, leaf)
        for c in range(len(cst)):
            seg = cperm[cst[c] : cen_[c]]
            clo[c], chi[c] = elo[seg].min(axis=0), ehi[seg].max(axis=0)
        self.rperm, self.cperm = np.ascontiguousarray(rperm, np.int64), np.ascontiguousarray(cperm, np.int64)
        self.irperm = np.argsort(rperm)
        self.shape = (nt, nt if self.kind == SINGLE else nb_)
        dr, dc = np.linalg.norm(rhi - rlo, axis=1), np.linalg.norm(chi - clo, axis=1)
        ib = [_box_images_bem(clo, chi, R[m], tt[m]) for m in range(len(w)) if w[m] != 0.0]
        ilo, ihi = np.stack([b[0] for b in ib], axis=1), np.stack([b[1] for b in ib], axis=1)
        lr, dn, stack = [], [], [(0, 0)]
        while stack:
            s, c = stack.pop()
            gap = np.maximum(0.0, np.maximum(rlo[s][None, :] - ihi[c], ilo[c] - rhi[s][None, :]))
            dist = float(np.min(np.linalg.norm(gap, axis=1)))
            if dist > 0 and min(dr[s], dc[c]) <= eta * dist:
                lr.append((s, c))
                continue
            (ls, rs_), (lc, rc) = rkids[s], ckids[c]
            if ls < 0 and lc < 0:
                dn.append((s, c))
            elif ls < 0 or (lc >= 0 and dc[c] > dr[s]):
                stack += [(s, lc), (s, rc)]
            elif lc < 0:
                stack += [(ls, c), (rs_, c)]
            else:
                stack += [(ls, c), (rs_, c)]
        rp, cp, kind_, args = self.rperm, self.cperm, self.kind, self.data

        def compress(sc):
            s, c = sc
            km = int(min(kmax, ren[s] - rst[s], cen_[c] - cst[c]))
            U, Vv, k = _aca_bem(kind_, rp, cp, rst[s], ren[s], cst[c], cen_[c], tol, km, *args)
            m, n = ren[s] - rst[s], cen_[c] - cst[c]
            if k == 0:
                return "zero"  # the kernel vanishes on the block (coplanar triangles in the double layer)
            if k < 0 or k * (m + n) >= m * n:
                return None
            return np.ascontiguousarray(U[:, :k]), np.ascontiguousarray(Vv[:, :k])

        order_b = sorted(range(len(lr)), key=lambda b: -(ren[lr[b][0]] - rst[lr[b][0]]) * (cen_[lr[b][1]] - cst[lr[b][1]]))
        res = [None] * len(lr)
        if self.threads > 1 and len(lr) > 8:
            _aca_bem(kind_, rp, cp, 0, 1, 0, 1, tol, 1, *args)  # compile before the threads start
            with ThreadPoolExecutor(self.threads) as ex:
                for b, r in zip(order_b, ex.map(lambda b: compress(lr[b]), order_b), strict=True):
                    res[b] = r
        else:
            for b in order_b:
                res[b] = compress(lr[b])
        extra = [lr[b] for b in range(len(lr)) if res[b] is None]
        self.n_exact_far, self.n_zero = len(extra), sum(isinstance(r, str) for r in res)
        dn = dn + extra
        dm = np.array([(rst[s], ren[s], cst[c], cen_[c]) for s, c in dn], dtype=np.int64).reshape(-1, 4)
        sizes = (dm[:, 1] - dm[:, 0]) * (dm[:, 3] - dm[:, 2])
        off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(dm) else np.zeros(0, np.int64)
        Df = np.empty(int(sizes.sum()))
        if len(dm):
            _fill_bem(kind_, rp, cp, dm[:, 0].copy(), dm[:, 1].copy(), dm[:, 2].copy(), dm[:, 3].copy(), off, Df, *args)
        good = [(lr[b], res[b]) for b in range(len(lr)) if res[b] is not None and not isinstance(res[b], str)]
        if rowsum:  # the product with ones, block by block; nothing kept
            y = np.zeros(nt)
            for (s, c), (U, Vv) in good:
                y[rp[rst[s] : ren[s]]] += U @ Vv.sum(axis=0)
            for b, (rs, re, cs, ce) in enumerate(dm):
                y[rp[rs:re]] += Df[off[b] : off[b] + sizes[b]].reshape(re - rs, ce - cs).sum(axis=1)
            self.rowsum = y
            self.nlr, self.ndn, self.storage, self.dense_entries = len(good), len(dm), 0, 0
            self.ranks = np.array([U.shape[1] for _, (U, _) in good], np.int64)
            self.t_setup = time.time() - t0
            return
        Ul, Vl, meta = [], [], []
        uo = vo = 0
        for (s, c), (U, Vv) in good:
            k = U.shape[1]
            Ul.append(U.ravel())
            Vl.append(Vv.ravel())
            meta.append((rst[s], ren[s], cst[c], cen_[c], k, uo, vo, False))
            uo += U.size
            vo += Vv.size
        meta = np.array(meta, dtype=np.int64).reshape(-1, 8)
        self.lr = [np.ascontiguousarray(meta[:, i]) for i in range(7)]
        self.lr_tr = np.zeros(len(meta), np.bool_)
        self.Uf = np.concatenate(Ul) if Ul else np.zeros(0)
        self.Vf = np.concatenate(Vl) if Vl else np.zeros(0)
        self.Df = Df
        self.dn = [np.ascontiguousarray(dm[:, i]) for i in range(4)] + [off]
        self.dn_tr = np.zeros(len(dm), np.bool_)
        self.nlr, self.ndn = len(meta), len(dm)
        self.ranks = meta[:, 4] if len(meta) else np.zeros(0, np.int64)
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage, self.dense_entries = len(self.Uf) + len(self.Vf), len(self.Df)
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  BEMHMatrix({'single' if self.kind == SINGLE else 'double'}): {self.shape}, {len(w)} images, {self.nlr} low-rank blocks "
                  f"(mean rank {self.ranks.mean() if self.nlr else 0:.1f}), {self.ndn} stored; {self.megabytes():.0f} MB; {self.t_setup:.1f} s", flush=True)  # fmt: skip


def points(N, rng):
    nt = 20
    per = N // nt
    L = per / 40 * 0.1e-3 * 4
    return np.column_stack([rng.uniform(0, 4e-3, N), np.repeat(np.arange(nt) * 0.3e-3, per)[:N], rng.uniform(0, L, N)])


def yoke(h):
    """The boundary of the yoke of ``time_iron_bem.py`` (300 x 230 x 240 mm, a through hole 96 x 170 mm) meshed at
    h: the geometry dict of ``BEMHMatrix``, the faces as ``em3d.iron.Iron3D`` finds and orients them."""
    edges = lambda a, b: np.linspace(a, b, max(2, round((b - a) / h)) + 1)
    xe = np.unique(np.concatenate([edges(-0.15, -0.048), edges(-0.048, 0.048), edges(0.048, 0.15)]))
    ye = np.unique(np.concatenate([edges(-0.115, -0.085), edges(-0.085, 0.085), edges(0.085, 0.115)]))
    p, tet = box_tets(xe, ye, edges(-0.12, 0.12), keep=lambda c: ~((np.abs(c[:, 0]) < 0.048) & (np.abs(c[:, 1]) < 0.085)))
    tet = np.array(tet, np.int64)
    f = np.concatenate([tet[:, [1, 2, 3]], tet[:, [0, 3, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 1]]])
    opp = np.concatenate([tet[:, 0], tet[:, 1], tet[:, 2], tet[:, 3]])
    _, idx, cnt = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    tri, opp = f[idx[cnt == 1]], opp[idx[cnt == 1]]
    a, b, c = (p[tri[:, k]] for k in range(3))
    flip = np.einsum("ij,ij->i", (a + b + c) / 3.0 - p[opp], np.cross(b - a, c - a)) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    a, b, c = (p[tri[:, k]] for k in range(3))
    nv = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(nv, axis=1)
    bn = np.unique(tri)
    bidx = -np.ones(len(p), np.int64)
    bidx[bn] = np.arange(len(bn))
    return dict(cen=(a + b + c) / 3.0, V=np.ascontiguousarray(p[tri]), nrm=nv / (2.0 * area[:, None]), area=area, tnode=np.ascontiguousarray(bidx[tri]), nb=len(bn))


def compare(Ho, Hn, x):
    """Same blocks, same ranks, factor and product differences of two operators with the hmat.py storage."""
    yo, yn = Ho.apply(x), Hn.apply(x)
    meta_o = list(Ho.lr) + [Ho.lr_tr] + list(Ho.dn) + [Ho.dn_tr]
    meta_n = list(Hn.lr) + [Hn.lr_tr] + list(Hn.dn) + [Hn.dn_tr]
    same = all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(meta_o, meta_n, strict=True))
    d = lambda A, B: float(np.abs(np.asarray(A, float) - np.asarray(B, float)).max()) if same and len(A) else None
    return dict(same_blocks=same, same_ranks=bool(np.array_equal(Ho.lr[4], Hn.lr[4])), max_dU=d(Ho.Uf, Hn.Uf), max_dV=d(Ho.Vf, Hn.Vf),
                max_dD=d(Ho.Df, Hn.Df), err_product=float(np.abs(yn - yo).max() / np.abs(yo).max()))  # fmt: skip


def best(f, reps):
    ts, out = [], None
    for _ in range(reps):
        out = None
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return min(ts), out


def main():
    opt = dict(a.split("=", 1) for a in sys.argv[1:])
    Ns = [int(float(x)) for x in opt.get("N", "10000,100000,300000").split(",")]
    ths = [int(x) for x in opt.get("threads", "1,8").split(",")]
    reps = int(opt.get("reps", 2))
    tol = float(opt.get("tol", 1e-5))
    out = dict(machine=platform.machine(), processor=platform.processor(), python=platform.python_version(), numba=nb.__version__,
               numba_threads=nb.get_num_threads(), physical_cores=physical_cores(), tol=tol, rows=[])  # fmt: skip
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    rng = np.random.default_rng(0)
    Xw = points(2000, rng)
    for th in ths:  # compile both paths
        OldPointHMatrix(Xw, tol=tol, threads=th)
        PointHMatrix(Xw, tol=tol, threads=th)
    for N in Ns:
        X = points(N, rng)
        Q = rng.standard_normal((N, 3))
        t0 = time.perf_counter()
        cluster_tree(X, 64)
        t_tree = time.perf_counter() - t0
        for th in ths:
            nb.set_num_threads(min(th, nb.config.NUMBA_NUM_THREADS))  # the old set-up filled its near blocks on all of numba's threads
            t_old, Ho = best(lambda th=th, X=X: OldPointHMatrix(X, tol=tol, threads=th), reps)
            yo = Ho.apply(Q)
            meta_o = [a.copy() for a in Ho.lr] + [Ho.lr_tr.copy()] + [a.copy() for a in Ho.dn] + [Ho.dn_tr.copy()]
            Uo, Vo, Do = Ho.Uf, Ho.Vf, Ho.Df
            info_o = Ho.info()
            del Ho
            t_new, Hn = best(lambda th=th, X=X: PointHMatrix(X, tol=tol, threads=th), reps)
            yn = Hn.apply(Q)
            meta_n = list(Hn.lr) + [Hn.lr_tr] + list(Hn.dn) + [Hn.dn_tr]
            same_blocks = all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(meta_o, meta_n, strict=True))
            same_ranks = bool(np.array_equal(meta_o[4], Hn.lr[4]))
            dU = float(np.abs(Uo.astype(float) - Hn.Uf.astype(float)).max()) if same_blocks and len(Uo) else None
            dV = float(np.abs(Vo.astype(float) - Hn.Vf.astype(float)).max()) if same_blocks and len(Vo) else None
            r = dict(N=N, threads=th, tree_s=round(t_tree, 3), old_s=round(t_old, 3), new_s=round(t_new, 3), speedup=round(t_old / t_new, 2),
                     same_blocks=same_blocks, same_ranks=same_ranks, max_dU=dU, max_dV=dV,
                     max_dD=float(np.abs(Do - Hn.Df).max()) if same_blocks else None,
                     err_product=float(np.abs(yn - yo).max() / np.abs(yo).max()), info_old=info_o, info_new=Hn.info())  # fmt: skip
            out["rows"].append(r)
            print(json.dumps(r), flush=True)
            del Hn, Uo, Vo, Do
        nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)
    for hmm in [float(x) for x in opt.get("iron", "10,5").split(",") if x]:
        geo = yoke(hmm * 1e-3)
        Xg = np.random.default_rng(1).standard_normal(len(geo["cen"]))
        for kind in (SINGLE, DOUBLE):
            x = Xg if kind == SINGLE else np.random.default_rng(2).standard_normal(geo["nb"])
            for th in ths:
                nb.set_num_threads(min(th, nb.config.NUMBA_NUM_THREADS))
                t_old, Ho = best(lambda th=th, kind=kind, geo=geo: OldBEMHMatrix(kind, geo, [(np.eye(3), np.zeros(3), 1.0)], threads=th), reps)
                t_new, Hn = best(lambda th=th, kind=kind, geo=geo: BEMHMatrix(kind, geo, [(np.eye(3), np.zeros(3), 1.0)], threads=th), reps)
                r = dict(iron_h_mm=hmm, kind="single" if kind == SINGLE else "double", threads=th, triangles=len(geo["cen"]), old_s=round(t_old, 3),
                         new_s=round(t_new, 3), speedup=round(t_old / t_new, 2), **compare(Ho, Hn, x), info_new=Hn.info())  # fmt: skip
                out["rows"].append(r)
                print(json.dumps(r), flush=True)
                del Ho, Hn
        nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)
    dest = os.path.join(os.environ.get("REBCO_OUT", "."), "bench_hmat_setup.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", dest)


if __name__ == "__main__":
    main()
