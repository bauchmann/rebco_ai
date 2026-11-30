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
from ..linalg.hmat import cluster_tree, compress_blocks, numba_threads, product, push_pair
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
def _aca(kind, rp, cp, rs, re, cs, ce, tol, kmax, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near):
    """ACA with partial pivoting of the block rows rs:re, columns cs:ce (positions in the permutations rp, cp).
    (U, V, k); k = -1: not converged within kmax, or a vanishing row was met (the caller stores it exactly)."""
    U = np.zeros((re - rs, kmax))
    Vv = np.zeros((ce - cs, kmax))
    k = _aca_into(kind, rp, cp, rs, re, cs, ce, tol, kmax, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near, U, Vv)
    return U, Vv, k


@nb.njit(cache=True, nogil=True)
def _aca_into(kind, rp, cp, rs, re, cs, ce, tol, kmax, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near, U, Vv):
    """``_aca`` into the slots U (m, >= kmax) and Vv (n, >= kmax); only the first k columns are written. Returns k."""
    m = re - rs
    n = ce - cs
    used = np.zeros(m, np.bool_)
    row = np.empty(n)
    k = 0
    norm2 = 0.0
    i = 0
    nprobe = 0
    while k < kmax:
        used[i] = True
        for j in range(n):
            s = _entry(kind, rp[rs + i], cp[cs + j], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)
            for q in range(k):
                s -= U[i, q] * Vv[j, q]
            row[j] = s
        jm = 0
        am = 0.0
        for j in range(n):
            if abs(row[j]) > am:
                am = abs(row[j])
                jm = j
        if am < 1e-300:
            # A dead row (a flat face: r . n = 0 between coplanar triangles) is neither a failure nor the end of
            # the block: every unused row's residual is looked at, and the worst is the next pivot; only if all
            # vanish is the block finished.
            best, ib = _worst_row(kind, rp, cp, rs, cs, m, n, used, U, Vv, k, m, 0, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)
            if ib < 0 or best < 1e-300:
                return k
            i = ib
            continue
        piv = row[jm]
        for j in range(n):
            Vv[j, k] = row[j] / piv
        for ii in range(m):
            s = _entry(kind, rp[rs + ii], cp[cs + jm], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)
            for q in range(k):
                s -= U[ii, q] * Vv[jm, q]
            U[ii, k] = s
        nu2 = 0.0
        nv2 = 0.0
        for ii in range(m):
            nu2 += U[ii, k] * U[ii, k]
        for j in range(n):
            nv2 += Vv[j, k] * Vv[j, k]
        cr = 0.0
        for q in range(k):
            a = 0.0
            b = 0.0
            for ii in range(m):
                a += U[ii, k] * U[ii, q]
            for j in range(n):
                b += Vv[j, k] * Vv[j, q]
            cr += a * b
        norm2 += nu2 * nv2 + 2.0 * cr
        k += 1
        am = -1.0
        nxt = -1
        for ii in range(m):
            if not used[ii] and abs(U[ii, k - 1]) > am:
                am = abs(U[ii, k - 1])
                nxt = ii
        if nxt < 0 or np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2)):
            # The stopping test sees only the crosses taken. On the double layer of a body with flat faces the
            # kernel vanishes on whole sub-blocks (coplanar triangles), and partial pivoting can meet the test with
            # rows it never visited still unresolved: 8e-3 of the operator on a yoke, at any tolerance (found
            # 2026-11-29). So a sample of the unused rows is checked in full first; a row whose residual exceeds
            # four times its share of the tolerance is the next pivot (``linalg.hodlr`` guards the same way).
            if nxt < 0:
                return k
            best, ib = _worst_row(kind, rp, cp, rs, cs, m, n, used, U, Vv, k, 16, nprobe, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)
            nprobe += 1
            if ib < 0 or best <= 16.0 * tol * tol * abs(norm2) / m:
                return k
            nxt = ib
        i = nxt
    return -1


@nb.njit(cache=True, nogil=True)
def _aca_lane(kind, rp, cp, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w,
              Q, near, p):  # fmt: skip
    for a in range(lane_ptr[p], lane_ptr[p + 1]):
        b = lane_idx[a]
        m, n, km = re_a[b] - rs_a[b], ce_a[b] - cs_a[b], km_a[b]
        U = Uw[wu[b] : wu[b] + m * km].reshape((m, km))
        Vv = Vw[wv[b] : wv[b] + n * km].reshape((n, km))
        kout[b] = _aca_into(kind, rp, cp, rs_a[b], re_a[b], cs_a[b], ce_a[b], tol, km, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near, U, Vv)


@nb.njit(parallel=True, cache=True)
def _aca_par(kind, rp, cp, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w,
             Q, near):  # fmt: skip
    """The lanes of one batch of blocks (``linalg.hmat.compress_blocks``) in a prange."""
    for p in nb.prange(len(lane_ptr) - 1):
        _aca_lane(kind, rp, cp, rs_a, re_a, cs_a, ce_a, km_a, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t,
                  w, Q, near, p)  # fmt: skip


@nb.njit(cache=True)
def _partition(rlo, rhi, rkids, ilo, ihi, ckids, dr, dc, eta):
    """The dual-tree traversal of the row tree against the column tree and its images: (admissible (L, 2),
    inadmissible (D, 2)) pairs (row node, column node), in the order of the Python loop it replaces. The larger
    column node is split first, the row node otherwise."""
    nimg = ilo.shape[1]
    stack = np.empty((64, 2), np.int64)
    stack = push_pair(stack, 0, 0, 0)
    ns = 1
    lr = np.empty((1024, 2), np.int64)
    dn = np.empty((1024, 2), np.int64)
    nl = nd = 0
    while ns > 0:
        ns -= 1
        s, c = stack[ns, 0], stack[ns, 1]
        dist = np.inf
        for m in range(nimg):
            g2 = 0.0
            for x in range(3):
                g = max(0.0, max(rlo[s, x] - ihi[c, m, x], ilo[c, m, x] - rhi[s, x]))
                g2 += g * g
            dist = min(dist, np.sqrt(g2))
        if dist > 0 and min(dr[s], dc[c]) <= eta * dist:
            lr = push_pair(lr, nl, s, c)
            nl += 1
            continue
        ls, rs_, lc, rc = rkids[s, 0], rkids[s, 1], ckids[c, 0], ckids[c, 1]
        if ls < 0 and lc < 0:
            dn = push_pair(dn, nd, s, c)
            nd += 1
        elif ls < 0 or (lc >= 0 and dc[c] > dr[s]):
            stack = push_pair(stack, ns, s, lc)
            stack = push_pair(stack, ns + 1, s, rc)
            ns += 2
        else:
            stack = push_pair(stack, ns, ls, c)
            stack = push_pair(stack, ns + 1, rs_, c)
            ns += 2
    return lr[:nl].copy(), dn[:nd].copy()


@nb.njit(cache=True, nogil=True)
def _worst_row(kind, rp, cp, rs, cs, m, n, used, U, Vv, k, nsample, shift, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near):
    """The squared norm of the residual row and its index, worst over ``nsample`` unused rows spread evenly over
    the block (all of them if nsample >= the unused count); (0, -1) if none is unused."""
    free = np.nonzero(~used)[0]
    nf = len(free)
    if nf == 0:
        return 0.0, -1
    ns = min(nf, nsample)
    best, ib = -1.0, -1
    for a in range(ns):
        ii = free[(a * nf // ns + shift) % nf]
        r2 = 0.0
        for j in range(n):
            s = _entry(kind, rp[rs + ii], cp[cs + j], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)
            for q in range(k):
                s -= U[ii, q] * Vv[j, q]
            r2 += s * s
        if r2 > best:
            best, ib = r2, ii
    return best, ib


@nb.njit(parallel=True, cache=True)
def _fill(kind, rp, cp, rs_a, re_a, cs_a, ce_a, off, D, cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near):
    for b in nb.prange(len(rs_a)):
        rs, cs = rs_a[b], cs_a[b]
        nn = ce_a[b] - cs
        o = off[b]
        for i in range(rs, re_a[b]):
            for j in range(cs, ce_a[b]):
                D[o + (i - rs) * nn + (j - cs)] = _entry(kind, rp[i], cp[j], cen, V, nrm, area, hsz, pptr, ptri, pcor, R, t, w, Q, near)


def _box_images(lo, hi, R, t):
    corners = np.stack([np.where(np.array(c)[None, :] == 0, lo, hi) for c in ((a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1))], axis=1)
    Y = corners @ R.T + t
    return Y.min(axis=1), Y.max(axis=1)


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
        lr, dn = _partition(np.ascontiguousarray(rlo, float), np.ascontiguousarray(rhi, float), rk, ilo, ihi, ck, dr, dc, float(eta))
        rst, ren, cst, cen_ = (np.asarray(a, np.int64) for a in (rst, ren, cst, cen_))
        rp, cp, kind_, args = self.rperm, self.cperm, self.kind, self.data
        # the admissible blocks, compressed in one prange per batch into bounded slots and compacted (hmat.compress_blocks)
        rs_a, re_a, cs_a, ce_a = (np.ascontiguousarray(a) for a in (rst[lr[:, 0]], ren[lr[:, 0]], cst[lr[:, 1]], cen_[lr[:, 1]]))
        km_a = np.minimum(np.minimum(re_a - rs_a, ce_a - cs_a), int(kmax)).astype(np.int64)

        def run(b0, b1, lane_ptr, lane_idx, wu, wv, Uw, Vw, kout):
            _aca_par(kind_, rp, cp, rs_a[b0:b1], re_a[b0:b1], cs_a[b0:b1], ce_a[b0:b1], km_a[b0:b1], lane_ptr, lane_idx, wu, wv, Uw, Vw, kout, tol, *args)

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
