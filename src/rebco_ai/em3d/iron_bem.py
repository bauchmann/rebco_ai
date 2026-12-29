"""The 3D iron's boundary elements compressed: the single and the double layer as H-matrices, and the HODLR of the
single layer that preconditions the iron's iterative solve (``docs/dev/IRON_BEM_COMPRESSED.md``, D32).

    S[i, j]   = sum_m s_m int_{g_m T_j} G(c_i, y) dS_y               rows: centroids, columns: triangles
    D[i, k]   = sum_m s_m sum_{T_j ∋ k} int_{g_m T_j} dG/dn_y N_k dS_y   rows: centroids, columns: boundary nodes

with G = 1 / (4 pi r), the images g_m x = R_m x + t_m and their signs s_m (the identity first). The entries are
those of ``em3d.iron``'s dense ``_single`` and ``_double``: the double layer by the same 7-point rule, the single
layer by the exact formula, except that beyond ``near`` triangle sizes the 7-point rule replaces it. The exact
formula's cancellation gives it a floor that grows with distance (3e-11 at 300 sizes, 2e-9 at 3000, against a
7-point rule right to 1e-13 there), and a floor is what ACA cannot compress below (the ``seg_seg_axi`` trap of
the research code); the switch changes an entry by at most a few 1e-12 of itself.

Rows and columns have their own cluster trees. A column cluster's box is that of its elements' extent (the
triangles' vertices, the nodes' patches), so that admissibility sees the elements and not their centres; a block
is admissible if it is far from EVERY image of the column cluster. Admissible blocks by ACA with partial pivoting
(compiled, threads), the others stored. The product is ``linalg.hmat``'s.

``rowsum=True`` builds the operator only to apply it to ones: the double layer's row sum over the closed surface
(the images without their signs), from which the free term follows. Nothing is stored then.
"""

import time

import numba as nb
import numpy as np

from ..kernels.tri3d import DUNAVANT7, _tri_pot
from ..linalg.aca import CHECK, aca_par, guard_for
from ..linalg.hmat import (
    SPLIT_LARGER,
    cluster_tree,
    compress_blocks,
    numba_threads,
    partition,
    product,
    split_for,
)
from ..linalg.hmat_point import _box_images
from ..linalg.threads import resolve as resolve_threads

__all__ = ["BEMHMatrix", "bem_block"]

SINGLE, DOUBLE = 0, 1


@nb.njit(cache=True, nogil=True)
def _entry(kind, i, j, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near):
    """One entry of the single (kind 0: row centroid i, column triangle j) or the double layer (kind 1: row
    centroid i, column node j, over the triangles of its patch), summed over the images with the weights w."""
    x0, x1, x2 = cen[i, 0], cen[i, 1], cen[i, 2]
    s = 0.0
    vm = np.empty((3, 3))
    for m in range(w.shape[0]):
        if w[m] == 0.0:
            continue
        if kind == 0:
            for a in range(3):
                for c in range(3):
                    vm[a, c] = R[m, c, 0] * V[j, a, 0] + R[m, c, 1] * V[j, a, 1] + R[m, c, 2] * V[j, a, 2] + t[m, c]
            cx = (vm[0, 0] + vm[1, 0] + vm[2, 0]) / 3.0 - x0
            cy = (vm[0, 1] + vm[1, 1] + vm[2, 1]) / 3.0 - x1
            cz = (vm[0, 2] + vm[1, 2] + vm[2, 2]) / 3.0 - x2
            if cx * cx + cy * cy + cz * cz < (near * hsz[j]) ** 2:
                val = _tri_pot(x0, x1, x2, vm)
            else:
                val = 0.0
                for q in range(Q.shape[0]):
                    yx = Q[q, 0] * vm[0, 0] + Q[q, 1] * vm[1, 0] + Q[q, 2] * vm[2, 0] - x0
                    yy = Q[q, 0] * vm[0, 1] + Q[q, 1] * vm[1, 1] + Q[q, 2] * vm[2, 1] - x1
                    yz = Q[q, 0] * vm[0, 2] + Q[q, 1] * vm[1, 2] + Q[q, 2] * vm[2, 2] - x2
                    val += Q[q, 3] / np.sqrt(yx * yx + yy * yy + yz * yz)
                val *= area[j]
            s += w[m] * val / (4.0 * np.pi)
        else:
            for p in range(pptr[j], pptr[j + 1]):
                tr, c = ptri[p], pcor[p]
                n0 = R[m, 0, 0] * nrm[tr, 0] + R[m, 0, 1] * nrm[tr, 1] + R[m, 0, 2] * nrm[tr, 2]
                n1 = R[m, 1, 0] * nrm[tr, 0] + R[m, 1, 1] * nrm[tr, 1] + R[m, 1, 2] * nrm[tr, 2]
                n2 = R[m, 2, 0] * nrm[tr, 0] + R[m, 2, 1] * nrm[tr, 1] + R[m, 2, 2] * nrm[tr, 2]
                for q in range(Q.shape[0]):
                    ux = Q[q, 0] * V[tr, 0, 0] + Q[q, 1] * V[tr, 1, 0] + Q[q, 2] * V[tr, 2, 0]
                    uy = Q[q, 0] * V[tr, 0, 1] + Q[q, 1] * V[tr, 1, 1] + Q[q, 2] * V[tr, 2, 1]
                    uz = Q[q, 0] * V[tr, 0, 2] + Q[q, 1] * V[tr, 1, 2] + Q[q, 2] * V[tr, 2, 2]
                    rx = x0 - (R[m, 0, 0] * ux + R[m, 0, 1] * uy + R[m, 0, 2] * uz + t[m, 0])
                    ry = x1 - (R[m, 1, 0] * ux + R[m, 1, 1] * uy + R[m, 1, 2] * uz + t[m, 1])
                    rz = x2 - (R[m, 2, 0] * ux + R[m, 2, 1] * uy + R[m, 2, 2] * uz + t[m, 2])
                    R2 = rx * rx + ry * ry + rz * rz
                    if R2 < 1e-28:
                        continue
                    s += w[m] * (rx * n0 + ry * n1 + rz * n2) / (4.0 * np.pi * R2 * np.sqrt(R2)) * Q[q, 3] * area[tr] * Q[q, c]
    return s


@nb.njit(parallel=True, cache=True)
def _block(kind, I, J, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near):
    out = np.empty((len(I), len(J)))
    for a in nb.prange(len(I)):
        for b in range(len(J)):
            out[a, b] = _entry(kind, I[a], J[b], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)
    return out


@nb.njit(cache=True, nogil=True)
def _bem_entry(args, i, j):
    """``_entry`` at the positions i, j of the row and column permutations, as ``linalg.aca`` calls a kernel."""
    kind, rp, cp, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near = args
    return _entry(kind, rp[i], cp[j], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)


@nb.njit(parallel=True, cache=True)
def _fill(kind, rp, cp, rs_a, re_a, cs_a, ce_a, off, D, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near):
    for b in nb.prange(len(rs_a)):
        rs, cs = rs_a[b], cs_a[b]
        nn = ce_a[b] - cs
        o = off[b]
        for i in range(rs, re_a[b]):
            for j in range(cs, ce_a[b]):
                D[o + (i - rs) * nn + (j - cs)] = _entry(kind, rp[i], cp[j], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)


def bem_block(kind, iron_data, I, J):
    """Entries [I][:, J] of the single (kind 0) or double layer (kind 1), I and J index arrays."""
    return _block(kind, np.asarray(I, np.int64), np.asarray(J, np.int64), *iron_data)


class BEMHMatrix:
    """The single (kind 0, (nt, nt)) or the double layer (kind 1, (nt, nb)) of an iron's boundary as an H-matrix.

    geo      dict with cen (nt, 3), V (nt, 3, 3), nrm (nt, 3), area (nt,), tnode (nt, 3), nb
    images   [(R, t, s)], the identity first; with ``unsigned`` the weights are |s| (the closed surface)
    tol      ACA tolerance, relative per block (Frobenius); leaf, eta: the cluster trees and the admissibility
    rowsum   compute the product with ones block by block and store nothing (``self.rowsum``)
    """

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
        ib = [_box_images(clo, chi, R[m], tt[m]) for m in range(len(w)) if w[m] != 0.0]
        ilo, ihi = np.ascontiguousarray(np.stack([b[0] for b in ib], axis=1)), np.ascontiguousarray(np.stack([b[1] for b in ib], axis=1))
        rk = np.ascontiguousarray(np.array(rkids, np.int64).reshape(-1, 2))
        ck = np.ascontiguousarray(np.array(ckids, np.int64).reshape(-1, 2))
        # the trees differ (triangles against nodes or triangles): the larger column node is split first, the row node otherwise
        lr, dn = partition(np.ascontiguousarray(rlo, float), np.ascontiguousarray(rhi, float), rk, ilo, ihi, ck, dr, dc, float(eta), split_for(SPLIT_LARGER))
        rst, ren, cst, cen_ = (np.asarray(a, np.int64) for a in (rst, ren, cst, cen_))
        rp, cp, kind_, args = self.rperm, self.cperm, self.kind, self.data
        # the admissible blocks, compressed in one prange per batch into bounded slots and compacted (hmat.compress_blocks)
        rs_a, re_a, cs_a, ce_a = (np.ascontiguousarray(a) for a in (rst[lr[:, 0]], ren[lr[:, 0]], cst[lr[:, 1]], cen_[lr[:, 1]]))
        km_a = np.minimum(np.minimum(re_a - rs_a, ce_a - cs_a), int(kmax)).astype(np.int64)

        # the strongest guard (``linalg.aca.CHECK``): on the double layer of a body with flat faces the kernel vanishes
        # on whole sub-blocks, and the stopping test alone left rows unresolved (8e-3 of the operator on a yoke)
        kargs, guard = (kind_, rp, cp, *args), guard_for(CHECK)

        def run(b0, b1, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout):
            aca_par(_bem_entry, kargs, rs_a[b0:b1], re_a[b0:b1], cs_a[b0:b1], ce_a[b0:b1], km_a[b0:b1], lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, guard)

        kk, keep, self.Uf, self.Vf, uo, vo = compress_blocks(re_a - rs_a, ce_a - cs_a, km_a, run, self.threads, "float64")
        zero = kk == 0  # the kernel vanishes on the block (coplanar triangles in the double layer): not stored at all
        exact = ~keep & ~zero
        self.n_exact_far, self.n_zero = int(exact.sum()), int(zero.sum())
        dn = np.concatenate([dn, lr[exact]]) if self.n_exact_far else dn
        dm = np.column_stack([rst[dn[:, 0]], ren[dn[:, 0]], cst[dn[:, 1]], cen_[dn[:, 1]]]).astype(np.int64).reshape(-1, 4)
        sizes = (dm[:, 1] - dm[:, 0]) * (dm[:, 3] - dm[:, 2])
        off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(dm) else np.zeros(0, np.int64)
        Df = np.empty(int(sizes.sum()))
        if len(dm):
            with numba_threads(self.threads):
                _fill(kind_, rp, cp, dm[:, 0].copy(), dm[:, 1].copy(), dm[:, 2].copy(), dm[:, 3].copy(), off, Df, *args)
        self.lr = [np.ascontiguousarray(a[keep]) for a in (rs_a, re_a, cs_a, ce_a, kk, uo, vo)]
        self.lr_tr = np.zeros(len(self.lr[0]), np.bool_)
        self.Df = Df
        self.dn = [np.ascontiguousarray(dm[:, i]) for i in range(4)] + [off]
        self.dn_tr = np.zeros(len(dm), np.bool_)
        self.nlr, self.ndn = len(self.lr[0]), len(dm)
        self.ranks = self.lr[4]
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage, self.dense_entries = len(self.Uf) + len(self.Vf), len(self.Df)
        if rowsum:  # the product with ones; nothing kept
            self.rowsum = self.apply(np.ones(self.shape[1]))
            self.Uf = self.Vf = self.Df = None
            self.storage, self.dense_entries = 0, 0
            self.t_setup = time.time() - t0
            return
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  BEMHMatrix({'single' if self.kind == SINGLE else 'double'}): {self.shape}, {len(w)} images, {self.nlr} low-rank blocks "
                  f"(mean rank {self.ranks.mean() if self.nlr else 0:.1f}), {self.ndn} stored; {self.megabytes():.0f} MB; {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def megabytes(self):
        return (self.storage + self.dense_entries) * 8 / 1e6

    def block(self, I, J):
        """Entries [I][:, J] of the operator (exact, from the kernel), for a preconditioner."""
        return _block(self.kind, np.asarray(I, np.int64), np.asarray(J, np.int64), *self.data)

    def apply(self, x):
        """K x for x (ncols,) or (ncols, k), in the original numbering."""
        one = x.ndim == 1
        Xp = np.ascontiguousarray((x[:, None] if one else x)[self.cperm], dtype=np.float64)
        args = (self.shape[0], Xp, Xp.shape[1], *self.lr, self.lr_tr, self.Uf, self.Vf, self.kmax, *self.dn, self.dn_tr, self.Df)
        Y = product(args, self.storage + self.dense_entries, self.threads)
        Y = Y[self.irperm]
        return Y[:, 0] if one else Y

    def __matmul__(self, x):
        return self.apply(np.asarray(x, float))

    def info(self):
        return dict(shape=self.shape, low_rank_blocks=self.nlr, stored_blocks=self.ndn, mean_rank=round(float(self.ranks.mean()), 1) if self.nlr else 0.0,
                    largest_rank=int(self.ranks.max()) if self.nlr else 0, exact_far=self.n_exact_far, megabytes=round(self.megabytes(), 1),
                    setup_s=round(self.t_setup, 2))  # fmt: skip
