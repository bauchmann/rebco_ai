"""Magnetic field of the sheet currents on a triangulated surface, with images: what Kc(B) needs at every
triangle, and what a field map or a harmonic analysis needs at points off the sheets.

    B(x) = mu0 / (4 pi) sum_images sum_triangles int_T K x (x - y) / |x - y|^3 dS,     K constant per triangle

``SheetField(mesh, images).at_centroids(K)``: the field at the centroid of every triangle. Far triangles are
point sources at their centroids, summed by a tree (monopole and first moment of the current per cell); for
every pair closer than ``near_factor`` sizes of the source triangle the point value is replaced by the exact
field of the triangle (``kernels.tri3d.potential_gradient``), with the principal value on the triangle itself:
the mean of its two faces, which is what a critical-current law of a thin film means by "the field".

The near part is not a refinement. A point source in place of a triangle is 70 to 93 % wrong at 0.3 of the
triangle's long edge, 29 to 45 % at one edge and 6 to 8 % at three (research code, measured on a stacked cable
cell where it put Kc off by factors 0.44 to 2.3); ``near_factor`` = 4 is that finding.

``at_points(K, X)``: the field at arbitrary points, by 7-point quadrature of every triangle (direct sum; exact
near part where a point is within ``near_factor`` sizes of a triangle). For a few thousand points.

Ported from ``striation/bsfield.py`` (tree) and ``striation/bsnear.py`` (near part) of the research code, in SI.
"""

import math
import time

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from ..kernels import needles, tri3d
from .operators import Images

MU0 = 4e-7 * np.pi


def _build_tree(Y, leaf):
    """Binary tree by median splits along the longest extent. Returns perm, start, end, children per node
    (children have larger indices than their parent)."""
    perm = np.arange(len(Y))
    st, en, kids = [], [], []
    todo = [(0, len(Y), -1, 0)]
    while todo:
        a, b, parent, side = todo.pop()
        idx = len(st)
        st.append(a)
        en.append(b)
        kids.append([-1, -1])
        if parent >= 0:
            kids[parent][side] = idx
        if b - a > leaf:
            P = Y[perm[a:b]]
            ax = int(np.argmax(P.max(0) - P.min(0)))
            perm[a:b] = perm[a:b][np.argsort(P[:, ax], kind="stable")]
            h = (a + b) // 2
            todo.append((h, b, idx, 1))
            todo.append((a, h, idx, 0))
    return perm, np.array(st), np.array(en), np.array(kids)


@nb.njit(cache=True)
def _geometry(Yp, st, en, cen, rad):
    for k in range(len(st)):
        lo = np.full(3, 1e300)
        hi = np.full(3, -1e300)
        for j in range(st[k], en[k]):
            for c in range(3):
                lo[c] = min(lo[c], Yp[j, c])
                hi[c] = max(hi[c], Yp[j, c])
        for c in range(3):
            cen[k, c] = 0.5 * (lo[c] + hi[c])
        rad[k] = 0.5 * np.sqrt(np.sum((hi - lo) ** 2))


@nb.njit(parallel=True, cache=True)
def _moments(Yp, Cp, st, en, cen, J0, J1):
    for k in nb.prange(len(st)):
        for c in range(3):
            J0[k, c] = 0.0
            for d in range(3):
                J1[k, c, d] = 0.0
        for j in range(st[k], en[k]):
            for c in range(3):
                J0[k, c] += Cp[j, c]
                for d in range(3):
                    J1[k, c, d] += Cp[j, c] * (Yp[j, d] - cen[k, d])


@nb.njit(parallel=True, cache=True, fastmath=True)
def _tree_eval(X, tsrc, Yp, Cp, pself, st, en, kids, cen, rad, J0, J1, theta):
    """sum_j C_j x (x - y_j) / |x - y_j|^3 at the points X; the source with pself[j] == tsrc[i] is left out."""
    n = X.shape[0]
    out = np.zeros((n, 3))
    th2 = theta * theta
    for i in nb.prange(n):
        stack = np.empty(128, np.int64)
        stack[0] = 0
        sp_ = 1
        bx = 0.0
        by = 0.0
        bz = 0.0
        while sp_ > 0:
            sp_ -= 1
            k = stack[sp_]
            rx = X[i, 0] - cen[k, 0]
            ry = X[i, 1] - cen[k, 1]
            rz = X[i, 2] - cen[k, 2]
            r2 = rx * rx + ry * ry + rz * rz
            if rad[k] * rad[k] < th2 * r2:
                ir3 = 1.0 / (r2 * np.sqrt(r2))
                ir5 = ir3 / r2
                bx += (J0[k, 1] * rz - J0[k, 2] * ry) * ir3
                by += (J0[k, 2] * rx - J0[k, 0] * rz) * ir3
                bz += (J0[k, 0] * ry - J0[k, 1] * rx) * ir3
                # first moment: - sum_j C_j x (delta_j . grad) (r / r^3),  d(r_c / r^3)/dr_d = d_cd / r^3 - 3 r_c r_d / r^5
                rr = (rx, ry, rz)
                for b in range(3):
                    for d in range(3):
                        jbd = J1[k, b, d]
                        if jbd == 0.0:
                            continue
                        for c in range(3):
                            if b == c:
                                continue
                            dK = (ir3 if c == d else 0.0) - 3.0 * rr[c] * rr[d] * ir5
                            a = 3 - b - c  # the component of e_b x e_c, with its sign
                            sgn = 1.0 if (c - b) % 3 == 1 else -1.0
                            v = -sgn * jbd * dK
                            if a == 0:
                                bx += v
                            elif a == 1:
                                by += v
                            else:
                                bz += v
            elif kids[k, 0] < 0:
                for j in range(st[k], en[k]):
                    if pself[j] == tsrc[i]:
                        continue
                    qx = X[i, 0] - Yp[j, 0]
                    qy = X[i, 1] - Yp[j, 1]
                    qz = X[i, 2] - Yp[j, 2]
                    q2 = qx * qx + qy * qy + qz * qz
                    if q2 < 1e-300:
                        continue
                    iq3 = 1.0 / (q2 * np.sqrt(q2))
                    bx += (Cp[j, 1] * qz - Cp[j, 2] * qy) * iq3
                    by += (Cp[j, 2] * qx - Cp[j, 0] * qz) * iq3
                    bz += (Cp[j, 0] * qy - Cp[j, 1] * qx) * iq3
            else:
                stack[sp_] = kids[k, 0]
                stack[sp_ + 1] = kids[k, 1]
                sp_ += 2
        out[i, 0] = bx
        out[i, 1] = by
        out[i, 2] = bz
    return out


@nb.njit(parallel=True, cache=True, fastmath=True)
def _direct(X, Y, C):
    n = X.shape[0]
    out = np.zeros((n, 3))
    for i in nb.prange(n):
        bx = 0.0
        by = 0.0
        bz = 0.0
        for j in range(Y.shape[0]):
            rx = X[i, 0] - Y[j, 0]
            ry = X[i, 1] - Y[j, 1]
            rz = X[i, 2] - Y[j, 2]
            r2 = rx * rx + ry * ry + rz * rz
            if r2 < 1e-300:
                continue
            ir3 = 1.0 / (r2 * np.sqrt(r2))
            bx += (C[j, 1] * rz - C[j, 2] * ry) * ir3
            by += (C[j, 2] * rx - C[j, 0] * rz) * ir3
            bz += (C[j, 0] * ry - C[j, 1] * rx) * ir3
        out[i, 0] = bx
        out[i, 1] = by
        out[i, 2] = bz
    return out


@nb.njit(parallel=True, cache=True)
def _near_apply(ptr, col, img, g, T, K, B):
    """B[i] -= sum over the pairs of row i of (T[m] K[j]) x g: exact minus point, B = -(1 / 4 pi) K x grad. T[m] K
    is the image m of the current K (diagonal for mirrors and translations)."""
    for i in nb.prange(len(ptr) - 1):
        bx = 0.0
        by = 0.0
        bz = 0.0
        for q in range(ptr[i], ptr[i + 1]):
            j = col[q]
            m = img[q]
            kx = T[m, 0, 0] * K[j, 0] + T[m, 0, 1] * K[j, 1] + T[m, 0, 2] * K[j, 2]
            ky = T[m, 1, 0] * K[j, 0] + T[m, 1, 1] * K[j, 1] + T[m, 1, 2] * K[j, 2]
            kz = T[m, 2, 0] * K[j, 0] + T[m, 2, 1] * K[j, 1] + T[m, 2, 2] * K[j, 2]
            bx += ky * g[q, 2] - kz * g[q, 1]
            by += kz * g[q, 0] - kx * g[q, 2]
            bz += kx * g[q, 1] - ky * g[q, 0]
        B[i, 0] -= bx
        B[i, 1] -= by
        B[i, 2] -= bz


def _near_grid(C, reach):
    """Cell lists for the near search: the image sources C (n, Ne, 3) in classes of their reach (a factor of two
    each), every class in cells no smaller than its largest reach, so that a target finds all the sources of a
    class that reach it in the 27 cells around its own. Sorted by cell key per class; no dense grid."""
    n = C.shape[0]
    pos = reach[reach > 0]
    rmin = float(pos.min()) if len(pos) else 1.0
    cls = np.clip(np.floor(np.log2(np.maximum(reach, rmin) / rmin)), 0, 30).astype(np.int64)
    org = C.reshape(-1, 3).min(axis=0)
    ext = float((C.reshape(-1, 3).max(axis=0) - org).max())
    hs, dims, ptr, keys, ms, js = [], [], [0], [], [], []
    for c in np.unique(cls):
        mem = np.nonzero(cls == c)[0]
        h = max(float(reach[mem].max()), ext / 2.0**20)
        h = h if h > 0 else 1.0
        idx = np.floor((C[:, mem] - org) / h).astype(np.int64)  # (n, len(mem), 3)
        dim = idx.reshape(-1, 3).max(axis=0) + 1
        key = ((idx[..., 0] * dim[1] + idx[..., 1]) * dim[2] + idx[..., 2]).ravel()
        o = np.argsort(key, kind="stable")
        keys.append(key[o])
        ms.append(np.repeat(np.arange(n), len(mem))[o])
        js.append(np.tile(mem, n)[o])
        hs.append(h)
        dims.append(dim)
        ptr.append(ptr[-1] + len(key))
    return (org, np.array(hs), np.array(dims, np.int64).reshape(-1, 3), np.array(ptr, np.int64), np.concatenate(keys), np.concatenate(ms).astype(np.int64),
            np.concatenate(js).astype(np.int64))  # fmt: skip


@nb.njit(cache=True)
def _near_row(x, org, hs, dims, cptr, skey, sm, sj, C, reach2, needle, B0, B1, thr, Ne, out):
    """The image sources (m, j) near the target x, as keys m Ne + j into ``out`` if it is long enough; returns their
    number. Near: |x - C[m, j]| <= reach[j], and with ``needle`` also closer than thr[j] to the segment B0-B1."""
    cnt = 0
    for c in range(len(hs)):
        h = hs[c]
        i0 = int(np.floor((x[0] - org[0]) / h))
        i1 = int(np.floor((x[1] - org[1]) / h))
        i2 = int(np.floor((x[2] - org[2]) / h))
        for a0 in range(max(i0 - 1, 0), min(i0 + 2, dims[c, 0])):
            for a1 in range(max(i1 - 1, 0), min(i1 + 2, dims[c, 1])):
                for a2 in range(max(i2 - 1, 0), min(i2 + 2, dims[c, 2])):
                    key = (a0 * dims[c, 1] + a1) * dims[c, 2] + a2
                    lo, hi = cptr[c], cptr[c + 1]
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if skey[mid] < key:
                            lo = mid + 1
                        else:
                            hi = mid
                    while lo < cptr[c + 1] and skey[lo] == key:
                        m, j = sm[lo], sj[lo]
                        lo += 1
                        d0, d1, d2 = x[0] - C[m, j, 0], x[1] - C[m, j, 1], x[2] - C[m, j, 2]
                        if d0 * d0 + d1 * d1 + d2 * d2 > reach2[j]:
                            continue
                        if needle:  # the distance of the point x to the segment, as needles._segment_distance has it
                            v0, v1, v2 = B1[m, j, 0] - B0[m, j, 0], B1[m, j, 1] - B0[m, j, 1], B1[m, j, 2] - B0[m, j, 2]
                            w0, w1, w2 = x[0] - B0[m, j, 0], x[1] - B0[m, j, 1], x[2] - B0[m, j, 2]
                            cc = v0 * v0 + v1 * v1 + v2 * v2
                            t = 0.0 if cc <= 0.0 else min(1.0, max(0.0, (v0 * w0 + v1 * w1 + v2 * w2) / cc))
                            r0, r1, r2 = w0 - t * v0, w1 - t * v1, w2 - t * v2
                            if math.sqrt(r0 * r0 + r1 * r1 + r2 * r2) > thr[j]:
                                continue
                        if cnt < len(out):
                            out[cnt] = m * Ne + j
                        cnt += 1
    return cnt


@nb.njit(parallel=True, cache=True)
def _near_count(X, org, hs, dims, cptr, skey, sm, sj, C, reach2, needle, B0, B1, thr):
    Ne = len(X)
    cnt = np.zeros(Ne, np.int64)
    for i in nb.prange(Ne):
        cnt[i] = _near_row(X[i], org, hs, dims, cptr, skey, sm, sj, C, reach2, needle, B0, B1, thr, Ne, np.empty(0, np.int64))
    return cnt


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _near_fill(X, org, hs, dims, cptr, skey, sm, sj, C, reach2, needle, B0, B1, thr, ptr, V, area, idm, sptr, Ys, Ws, col, pimg, g):
    """Exact minus point for every near pair, written straight into the rows of the sparse correction (float32):
    one pass, parallel over the targets, each row in the order (image, source). V (n, 3, Ne, 3): the corners of
    the image triangles. The point part is what the tree holds: the source's points Ys[m, sptr[j]:sptr[j + 1]]
    with weights Ws (one, at the centroid, for an ordinary triangle, which is left out for the triangle itself)."""
    Ne = len(X)
    for i in nb.prange(Ne):
        n = ptr[i + 1] - ptr[i]
        if n == 0:
            continue
        keys = np.empty(n, np.int64)
        _near_row(X[i], org, hs, dims, cptr, skey, sm, sj, C, reach2, needle, B0, B1, thr, Ne, keys)
        keys.sort()
        x0, x1, x2 = X[i, 0], X[i, 1], X[i, 2]
        for k in range(n):
            q = ptr[i] + k
            m, j = keys[k] // Ne, keys[k] % Ne
            pv = m == idm and i == j
            gx, gy, gz = tri3d.gradient_one(x0, x1, x2, V[m, 0, j], V[m, 1, j], V[m, 2, j], pv)
            if not (pv and sptr[j + 1] - sptr[j] == 1):  # an ordinary triangle's own point is not in the tree
                for s in range(sptr[j], sptr[j + 1]):
                    r0, r1, r2 = x0 - Ys[m, s, 0], x1 - Ys[m, s, 1], x2 - Ys[m, s, 2]
                    d = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
                    f = Ws[s] * area[j] / (d * d * d)
                    gx += f * r0
                    gy += f * r1
                    gz += f * r2
            col[q] = j
            pimg[q] = m
            g[q, 0], g[q, 1], g[q, 2] = gx, gy, gz


class SheetField:
    """The field of sheet currents on ``mesh`` with ``images`` (see the module text).

    near_factor: pairs closer than this many sizes (longest edge) of the source triangle are exact.
    leaf, theta: the tree's leaf size and opening angle (cell radius / distance); 0.4 with first moments is
    1e-3 of the field of the far part or better (tests/unit/test_em3d_field.py).
    needle_far = q > 0: long, thin triangles (aspect above ``kernels.needles.NEEDLE_ASPECT``) are q point sources
    along their median in the far field, not one at the centroid (``needles.sub_points``, the far field of the
    inductance: docs/dev/NEEDLE_FAR_FIELD.md). A needle is then exact only for the centroids within
    2 near_factor of its WIDTH of its axis, or closer to its axis than ``needle_reach`` of its length; with one
    point per needle everything within near_factor LENGTHS has to be exact, which on a stack of long tapes is
    half of all pairs. Ordinary triangles are treated as before, to the bit.
    far_points = 3 or 6: an ordinary triangle is that many quadrature points in the far field (rules of degree 2
    and 4 without a point at the centroid), not one at its centroid (0.66.0). The far field is then accurate much
    closer to a triangle, so that ``near_factor`` can be lowered and with it the number of near pairs, which is
    what the memory goes into (20 bytes each). Measured errors per rule and near_factor: KNOWN_ISSUES 0.66.0. The
    tree holds that many times the sources: an evaluation costs more.
    near_build: "compiled" (two compiled passes, parallel over the targets; since 0.64.0) or "numpy" (as before,
    kept as the reference; chunk_pairs is its chunk size). The same pairs in the same order; values equal to the
    rounding of the float32 they are stored in. ``t_near``: seconds the near part took to build.
    """

    def __init__(self, mesh, images=None, near_factor=4.0, leaf=24, theta=0.1, needle_far=0, needle_reach=0.375, chunk_pairs=2_000_000, near_build="compiled", far_points=1):
        img = images if isinstance(images, Images) else Images(images)
        self.mesh, self.img, self.near_factor, self.theta = mesh, img, float(near_factor), float(theta)
        Ne, cent, area = mesh.Ne, mesh.cent, mesh.area
        self.needle_far = int(needle_far)
        if self.needle_far:
            sptr, Ys, Ws, A0, A1 = needles.sub_points(mesh.p, mesh.t, self.needle_far)
            nd = np.diff(sptr) > 1
            length = np.where(nd, np.linalg.norm(A1 - A0, axis=1), 0.0)
            # near: within thr of the source's axis (twice near_factor widths: the points on the median ignore the
            # needle's width; or a part of its length); candidates by the centroids, at most 2/3 of a length from the axis
            thr = np.maximum(np.where(nd, 2.0 * self.near_factor * 2.0 * area / mesh.diam, self.near_factor * mesh.diam), float(needle_reach) * length)
            reach = thr + (2.0 / 3.0) * length
            self.n_needles = int(nd.sum())
        else:
            sptr, Ys, Ws = np.arange(Ne + 1), cent, np.ones(Ne)
            reach = self.near_factor * mesh.diam
            self.n_needles = 0
        self.far_points = int(far_points)
        if self.far_points != 1:  # ordinary triangles as several quadrature points in the far field (needles keep theirs)
            if self.far_points not in tri3d.FAR_RULES:
                raise ValueError(f"far_points is 1 or one of {sorted(tri3d.FAR_RULES)}, not {far_points!r}")
            if near_build != "compiled":
                raise ValueError("far_points needs near_build='compiled'")
            rule = tri3d.FAR_RULES[self.far_points]
            old_cnt = np.diff(sptr)
            plain = np.nonzero(old_cnt == 1)[0]
            many = np.nonzero(old_cnt > 1)[0]
            nptr = np.concatenate([[0], np.cumsum(np.where(old_cnt == 1, self.far_points, old_cnt))]).astype(np.int64)
            Yn, Wn = np.empty((nptr[-1], 3)), np.empty(nptr[-1])
            V = mesh.p[mesh.t[plain]]  # (k, 3 corners, 3)
            idx = nptr[plain][:, None] + np.arange(self.far_points)[None, :]
            Yn[idx] = np.einsum("qc,kcx->kqx", rule[:, :3], V)
            Wn[idx] = rule[None, :, 3]
            if len(many):
                k = np.arange(self.needle_far)[None, :]
                Yn[nptr[many][:, None] + k], Wn[nptr[many][:, None] + k] = Ys[sptr[many][:, None] + k], Ws[sptr[many][:, None] + k]
            sptr, Ys, Ws = nptr, Yn, Wn
        self.sub_tri, self.sub_w = np.repeat(np.arange(Ne), np.diff(sptr)), Ws
        # ---- tree over the point sources of every image
        Y = np.vstack([Ys @ img.R[m].T + img.t[m] for m in range(img.n)])
        src = np.tile(self.sub_tri, img.n)
        # A triangle's own point is left out of the tree (it sits on the target). A needle's own points do not: they
        # stay in, wherever the tree takes them (singly, or inside a far cell), and the near part subtracts them.
        own = np.repeat(np.arange(img.n) == img.idm, len(Ys)) & np.tile(np.diff(sptr)[self.sub_tri] == 1, img.n)
        perm, st, en, kids = _build_tree(Y, leaf)
        self.perm, self.st, self.en, self.kids = perm, st, en, kids
        self.Yp = np.ascontiguousarray(Y[perm])
        self.pself = np.where(own, src, -1)[perm]  # the triangle a source is, for the exclusion of the self term
        nn = len(st)
        self.cen, self.rad = np.zeros((nn, 3)), np.zeros(nn)
        _geometry(self.Yp, st, en, self.cen, self.rad)
        self.J0, self.J1 = np.zeros((nn, 3)), np.zeros((nn, 3, 3))
        # ---- exact minus point for the near pairs, as sparse matrices acting on the components of K
        t0 = time.perf_counter()
        if not self.needle_far:
            A0 = A1 = None
            thr = reach
        if near_build == "numpy":
            self._near_numpy(reach, thr, sptr, Ys, Ws, A0, A1, chunk_pairs)
        elif near_build == "compiled":
            self._near_compiled(reach, thr, sptr, Ys, Ws, A0, A1)
        else:
            raise ValueError(f"near_build is 'compiled' or 'numpy', not {near_build!r}")
        self.t_near = time.perf_counter() - t0

    def _near_compiled(self, reach, thr, sptr, Ys, Ws, A0, A1):
        """The near pairs in two compiled passes, parallel over the targets (0.64.0): count per target, then the
        kernel written into its place. The pairs are found by cell lists (``_near_grid``). No list of pairs is
        ever held but the result: 20 bytes per pair."""
        mesh, img = self.mesh, self.img
        cent, n = np.ascontiguousarray(mesh.cent), img.n
        tr = lambda P: np.ascontiguousarray(np.stack([P @ img.R[m].T + img.t[m] for m in range(n)]))
        C = tr(cent)
        if self.needle_far:
            B0, B1 = tr(A0), tr(A1)
        else:
            B0 = B1 = np.zeros((1, 1, 3))
        grid = _near_grid(C, reach)
        args = (cent, *grid, C, reach * reach, bool(self.needle_far), B0, B1, thr * (1.0 + 1e-12))
        cnt = _near_count(*args)
        self.ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        self.n_near = int(self.ptr[-1])
        self.col, self.pimg = np.empty(self.n_near, np.int32), np.empty(self.n_near, np.int32)
        self.g = np.empty((self.n_near, 3), np.float32)
        V = np.ascontiguousarray(np.stack([np.stack([mesh.p[mesh.t[:, k]] @ img.R[m].T + img.t[m] for k in range(3)]) for m in range(n)]))
        _near_fill(*args, self.ptr, V, np.ascontiguousarray(mesh.area, float), img.idm, np.ascontiguousarray(sptr, np.int64), tr(Ys),
                   np.ascontiguousarray(Ws, float), self.col, self.pimg, self.g)  # fmt: skip

    def _near_numpy(self, reach, thr, sptr, Ys, Ws, A0, A1, chunk_pairs):
        """The near pairs as they were built until 0.63.0 (a k-d tree's lists, numpy on whole arrays of pairs, one
        sort of all of them): the reference ``_near_compiled`` is tested against. One core; 17 minutes where the
        compiled passes take seconds (PERFORMANCE.md)."""
        mesh, img = self.mesh, self.img
        Ne, cent, area = mesh.Ne, mesh.cent, mesh.area
        nd = np.diff(sptr) > 1
        tree = cKDTree(cent)
        rows, cols, imgs, gs = [], [], [], []
        v = [mesh.p[mesh.t[:, k]] for k in range(3)]
        for m in range(img.n):
            R, t = img.R[m], img.t[m]
            Ci = cent @ R.T + t
            if self.needle_far:
                B0, B1 = np.ascontiguousarray(A0 @ R.T + t), np.ascontiguousarray(A1 @ R.T + t)
                Yi = Ys @ R.T + t
            a, step = 0, max(64, min(Ne, 4096))
            while a < Ne:  # the sources in ranges: on needles the candidates are many times the near pairs
                b = min(Ne, a + step)
                lists = tree.query_ball_point(Ci[a:b], r=reach[a:b])  # targets near each image source
                cnt = np.array([len(q) for q in lists])
                J = np.repeat(np.arange(a, b), cnt)
                I = np.concatenate([np.asarray(q, np.int64) for q in lists]) if cnt.sum() else np.zeros(0, np.int64)
                step = int(np.clip(step * chunk_pairs / max(len(I), 1), 64, Ne))
                a = b
                if self.needle_far and len(I):
                    k = needles.segment_distance(cent, cent, B0, B1, I, J) <= thr[J] * (1.0 + 1e-12)
                    I, J = I[k], J[k]
                if not len(I):
                    continue
                pv = (I == J) if m == img.idm else np.zeros(len(I), bool)
                g = tri3d.potential_gradient_numpy(cent[I], *(vk[J] @ R.T + t for vk in v), on_triangle=pv)
                if self.needle_far:  # what the tree holds for the pair: the source's points along its median
                    gpt = np.zeros((len(I), 3))
                    for q in range(self.needle_far if self.n_needles else 1):
                        on = np.nonzero(sptr[J + 1] - sptr[J] > q)[0]
                        r = cent[I[on]] - Yi[sptr[J[on]] + q]
                        gpt[on] -= (Ws[sptr[J[on]] + q] * area[J[on]] / np.linalg.norm(r, axis=1) ** 3)[:, None] * r
                    gpt[pv & ~nd[J]] = 0.0  # an ordinary triangle's own point is not in the tree
                else:
                    r = cent[I] - Ci[J]
                    d = np.linalg.norm(r, axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        gpt = -(area[J] / d**3)[:, None] * r  # the point source: A grad (1 / R)
                    gpt[pv] = 0.0  # the tree leaves the triangle itself out
                rows.append(I)
                cols.append(J.astype(np.int32))
                imgs.append(np.full(len(I), m, np.int32))
                gs.append((g - gpt).astype(np.float32))  # 18 bytes per pair in all; 7 digits of a correction
        rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        o = np.argsort(rows, kind="stable")
        self.n_near = len(rows)
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=Ne))]).astype(np.int64)
        self.col = (np.concatenate(cols) if cols else np.zeros(0, np.int32))[o]
        self.pimg = (np.concatenate(imgs) if imgs else np.zeros(0, np.int32))[o]
        self.g = np.ascontiguousarray((np.vstack(gs) if gs else np.zeros((0, 3), np.float32))[o])

    def _sources(self, K):
        """Point sources (A K of every image) in tree order."""
        m, img = self.mesh, self.img
        AK = (m.area[:, None] * K)[self.sub_tri] * self.sub_w[:, None]
        C = np.vstack([AK @ img.T[k].T for k in range(img.n)])
        return np.ascontiguousarray(C[self.perm])

    def at_centroids(self, K):
        """B (Ne, 3) in tesla at the centroids for the sheet current densities K (Ne, 3) in A/m."""
        K = np.asarray(K, float)
        Cp = self._sources(K)
        _moments(self.Yp, Cp, self.st, self.en, self.cen, self.J0, self.J1)
        B = _tree_eval(self.mesh.cent, np.arange(self.mesh.Ne), self.Yp, Cp, self.pself, self.st, self.en, self.kids,
                       self.cen, self.rad, self.J0, self.J1, self.theta)  # fmt: skip
        _near_apply(self.ptr, self.col, self.pimg, self.g, np.ascontiguousarray(self.img.T), np.ascontiguousarray(K), B)
        return MU0 / (4.0 * np.pi) * B

    def at_points(self, K, X):
        """B (n, 3) in tesla at the points X (n, 3), none of them on a sheet."""
        m, img = self.mesh, self.img
        K, X = np.asarray(K, float), np.ascontiguousarray(X, float)
        v = [m.p[m.t[:, k]] for k in range(3)]
        Y, C = [], []
        for im in range(img.n):
            for l1, l2, l3, w in tri3d.DUNAVANT7:
                Y.append((l1 * v[0] + l2 * v[1] + l3 * v[2]) @ img.R[im].T + img.t[im])
                C.append((w * m.area)[:, None] * (K @ img.T[im].T))
        B = _direct(X, np.ascontiguousarray(np.vstack(Y)), np.ascontiguousarray(np.vstack(C)))
        # exact in place of the quadrature for points close to a triangle
        tree = cKDTree(X)
        for im in range(img.n):
            R, t = img.R[im], img.t[im]
            Ci = m.cent @ R.T + t
            lists = tree.query_ball_point(Ci, r=self.near_factor * m.diam)
            J = np.repeat(np.arange(m.Ne), [len(q) for q in lists])
            if not len(J):
                continue
            I = np.concatenate([np.asarray(q, np.int64) for q in lists])
            vi = [vk[J] @ R.T + t for vk in v]
            g = tri3d.potential_gradient(X[I], *vi)
            Kim = K[J] @ img.T[im].T
            quad = np.zeros((len(I), 3))
            for l1, l2, l3, w in tri3d.DUNAVANT7:
                r = X[I] - (l1 * vi[0] + l2 * vi[1] + l3 * vi[2])
                quad += np.cross(Kim, r) * (w * m.area[J] / np.linalg.norm(r, axis=1) ** 3)[:, None]
            np.add.at(B, I, -np.cross(Kim, g) - quad)
        return MU0 / (4.0 * np.pi) * B

    def megabytes(self):
        return (self.g.nbytes + self.col.nbytes + self.pimg.nbytes + self.ptr.nbytes + self.Yp.nbytes * 2 + self.J1.nbytes * 2) / 1e6

    def info(self):
        return dict(near_factor=self.near_factor, theta=self.theta, near_pairs=int(self.n_near), tree_nodes=len(self.st), far_points=self.far_points, needle_far=self.needle_far, needles=self.n_needles,
                    megabytes=round(self.megabytes(), 1))  # fmt: skip
