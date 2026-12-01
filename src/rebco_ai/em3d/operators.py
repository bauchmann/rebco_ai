"""Operators of the 3D stream-function solver: the Galerkin inductance matrix, dense.

    P_ef = sum_m w_m int_e int_(g_m f) dS dS' / |r - r'|          the scalar Laplace matrix on triangles
    M    = mu0 / (4 pi) sum_c Wc^T P^c Wc     (c = x, y, z)       inductance matrix on the nodes (H)

Images g_m x = R_m x + t_m with T(g_m x) = s_m T(x), R_m orthogonal (mirrors and translations: diagonal; a
rotation: a sector symmetry). The image of a sheet current K is T_m K with T_m = s_m det(R_m) R_m, so component c
of the current carries the weight w_m^c = T_m[c, c], and with mirrors P differs between the components. A rotation
couples the components as well: the pair (c, d) has the kernel P^cd with the weights T_m[c, d], and

    M = mu0 / (4 pi) sum_cd Wc^T P^cd Wd,      P^dc = (P^cd)^T  (the images are a group).

P is exact where it matters and cheap where it does not: pairs (and pairs with images) closer than
``near_factor`` triangle sizes by the near-field integrals of ``kernels.tri3d`` (7-point outer rule, the outer
triangle subdivided for pairs closer than ``sub_factor`` of their size), all others by the product of the areas
over the distance of the centroids.

Ported from ``striation/surfT.py`` (``laplace_P``, ``build``) and the near-field part of
``striation/surfT_img.py`` (``ImgFastM``). The compressed operator shares ``near_field``.
"""

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from ..kernels import needles, tri3d

MU0 = 4e-7 * np.pi
IDENTITY = [(np.eye(3), np.zeros(3), 1.0)]


class Images:
    """A list of (R (3, 3) orthogonal, t (3,), s): see the module text. The identity must be among them, and with
    every map its inverse (with the same s).

    T (n, 3, 3): the image m of a current K is T[m] K. W (3, n): its diagonal, the weight of component c.
    cross: the pairs (c, d), c != d, that some image couples (none for mirrors and translations)."""

    def __init__(self, images=None):
        images = IDENTITY if images is None else list(images)
        self.R = np.array([np.asarray(r, float) for r, _, _ in images]).reshape(-1, 3, 3)
        self.t = np.array([np.asarray(t, float) for _, t, _ in images]).reshape(-1, 3)
        self.s = np.array([float(s) for _, _, s in images])
        if np.abs(np.einsum("mij,mkj->mik", self.R, self.R) - np.eye(3)).max() > 1e-10:
            raise ValueError("image maps must be orthogonal (mirrors, rotations) with translations")
        ident = [m for m in range(len(self.s)) if np.allclose(self.R[m], np.eye(3)) and np.allclose(self.t[m], 0.0)]
        if len(ident) != 1 or self.s[ident[0]] != 1.0:
            raise ValueError("the images must contain the identity exactly once, with s = 1")
        self.idm, self.n = ident[0], len(self.s)
        self.diagonal = not np.any(np.abs(self.R - np.einsum("mii->mi", self.R)[:, :, None] * np.eye(3)) > 0.0)
        T = (self.s * np.linalg.det(self.R))[:, None, None] * self.R
        T[np.abs(T) < 1e-14] = 0.0  # cos(pi / 2) is 6e-17
        self.T = T
        self.W = np.array([T[:, c, c] for c in range(3)])  # (3, n): weight per component and image
        self.cross = [(c, d) for c in range(3) for d in range(3) if c != d and np.any(T[:, c, d] != 0.0)]
        if not self.diagonal:  # P^dc = (P^cd)^T and the symmetry of M rest on it
            scale = 1.0 + np.abs(self.t).max()
            for m in range(self.n):
                Ri, ti = self.R[m].T, -self.R[m].T @ self.t[m]
                if not any(np.allclose(self.R[k], Ri, atol=1e-12) and np.allclose(self.t[k], ti, atol=1e-12 * scale) and self.s[k] == self.s[m] for k in range(self.n)):
                    raise ValueError("images with rotations must contain the inverse of every map, with the same sign")

    def weighted(self, c, d=None):
        """[(R, t, weight)]: the kernel of component c, or of the pair (c, d), for ``linalg.hmat_point``."""
        d = c if d is None else d
        return [(self.R[m], self.t[m], self.T[m, c, d]) for m in range(self.n)]

    def field_mismatch(self, B):
        """How far a uniform field B (3,) is from having the symmetry of the images: max over the images of
        |s R B - B| / |B| (0: it has it). The image m of the model sees the field s R^T B, so only a field with
        s R B = B for every image is one field for the whole arrangement: along the axis for a periodic sector,
        across it for the antiperiodic one of a dipole (n = 2), none at all for a quadrupole."""
        B = np.asarray(B, float)
        nb = float(np.linalg.norm(B))
        return 0.0 if nb == 0.0 else float(max(np.linalg.norm(self.s[m] * self.R[m] @ B - B) for m in range(self.n)) / nb)

    def require_diagonal(self, what):
        if not self.diagonal:
            raise NotImplementedError(f"{what} with rotated images (a sector symmetry) is not implemented: mirrors and translations only")

    def info(self):
        return [dict(R=(np.diag(self.R[m]) if self.diagonal else self.R[m]).tolist(), t=self.t[m].tolist(), s=float(self.s[m])) for m in range(self.n)]


def active_components(mesh):
    """Components of the current that the mesh has at all (a flat sheet in z = 0 has no z)."""
    top = max(abs(W).max() for W in mesh.Wc)
    return [c for c in range(3) if abs(mesh.Wc[c]).max() > 1e-14 * top]


class NearField:
    """The near pairs of a mesh and its images, a range of triangles at a time: a triangle i and the image m of a
    triangle j are near if their centroids are closer than near_factor x the larger of their sizes. In a wound
    stack that is hundreds to thousands of pairs per triangle; found and integrated for all triangles at once
    they took 250 bytes each (7 GB at 19 200 triangles), row range by row range they take what the caller keeps."""

    def __init__(self, mesh, images=None, near_factor=4.0, sub_factor=0.5, sub_ns=4, extruded=False, needle_far=0, far_points=1):
        self.mesh = mesh
        # far_points = 3 or 6: an ordinary triangle is that many quadrature points in the far field (``tri3d.FAR_RULES``),
        # not one at its centroid, so that near_factor can be lowered (0.73.0). The "point value" of a near pair is
        # then the sum over the two triangles' points, as for needles.
        self.far_points = int(far_points)
        # needle_far = q > 0 (with extruded): the far field takes a needle as q points along its length
        # (``needles.sub_points``, docs/dev/NEEDLE_FAR_FIELD.md), so a pair is near only if the two triangles are
        # within 2 near_factor of their WIDTH, or if their axes are closer than 3/8 of the longer needle: not
        # everything within some lengths of a needle. The "point value" of a near pair is then that far kernel.
        self.needle_far = int(needle_far) if extruded else 0
        self.sub = None
        # extruded=True: pairs that share a vertex, and pairs with a needle (aspect above ``needles.NEEDLE_ASPECT``),
        # are integrated by the extruded rule of ``kernels.needles`` where the two triangles have parallel edges:
        # exact along the common direction, graded Gauss across. The general rules (the outer 7-point rule, or the
        # outer triangle cut 4 x 4) are 1 % off for a common short edge at aspect 3 and 6 % at 100.
        self.extruded = bool(extruded)
        self.aspect = needles.aspect(mesh.p, mesh.t) if self.extruded else None
        self.n_extruded = 0
        self.img = img = images if isinstance(images, Images) else Images(images)
        self.sub_factor, self.sub_ns = sub_factor, sub_ns
        self.rad = near_factor * mesh.diam
        self.rmax = float(self.rad.max())
        if self.needle_far or self.far_points != 1:
            if self.needle_far:
                ptr, Ys, Ws, A0, A1 = needles.sub_points(mesh.p, mesh.t, self.needle_far)
            else:
                ptr, Ys, Ws, A0, A1 = np.arange(mesh.Ne + 1), mesh.cent, np.ones(mesh.Ne), mesh.cent, mesh.cent
            nd = np.diff(ptr) > 1  # the needles (before the ordinary triangles get their points)
            if self.far_points != 1:
                ptr, Ys, Ws = tri3d.far_rule_points(mesh.p, mesh.t, self.far_points, ptr, Ys, Ws)
            self.sub = (ptr, Ys, Ws)
            self.axis = (A0, A1)
            self._axis_img = [(np.ascontiguousarray(A0 @ img.R[m].T + img.t[m]), np.ascontiguousarray(A1 @ img.R[m].T + img.t[m])) for m in range(img.n)]
            self.length = np.where(nd, np.linalg.norm(A1 - A0, axis=1), 0.0)
            # an ordinary triangle's longest edge; for a needle TWICE its width: beyond near_factor = 4 widths the points on
            # the median leave 7e-5 in the operator (the width they ignore), beyond 8 widths 6e-7, the point far field's own level
            self.size = np.where(nd, 4.0 * mesh.area / mesh.diam, mesh.diam)
            self.rad = near_factor * self.size
            # candidates by the centroids: the axes are at most 2/3 of a length from them
            self.rmax = float(near_factor * self.size.max() + (0.375 + 4.0 / 3.0) * self.length.max())
        # the mesh itself, then its images: triangle i is always taken from the first block, the image of j from block m + 1
        self.P_aug = np.vstack([mesh.p] + [mesh.p @ img.R[m].T + img.t[m] for m in range(img.n)])
        self.T_aug = np.vstack([mesh.t] + [mesh.t + (m + 1) * mesh.N for m in range(img.n)])
        self.A_aug = np.tile(mesh.area, img.n + 1)
        self.Y = [mesh.cent @ img.R[m].T + img.t[m] for m in range(img.n)]
        self.trees = [cKDTree(Y) for Y in self.Y]

    def _near_needles(self, I, J, m, dist):
        """With ``needle_far``: which of the pairs (I, the image m of J), their centroids dist apart, are near."""
        A0, A1 = self.axis
        thr = np.maximum(np.maximum(self.rad[I], self.rad[J]), 0.375 * np.maximum(self.length[I], self.length[J]))
        near = dist <= thr + (2.0 / 3.0) * (self.length[I] + self.length[J])  # the axes are at most 2/3 of a length from the centroids
        k = np.nonzero(near)[0]
        B0, B1 = self._axis_img[m]
        near[k] = needles.segment_distance(A0, A1, B0, B1, I[k], J[k]) <= thr[k] * (1.0 + 1e-12)
        return near

    def beyond(self, a, b, factor):
        """With ``needle_far``, for the triangles i in [a, b): the pairs that are NOT near although their centroids
        are closer than factor x the larger of their longest edges; per image m (I, J, value, distance), the value
        the far field's (the sum over the two triangles' sub-points).
        What a preconditioner needs beside the near pairs. Near by width, a needle's near pairs are those of
        its own few neighbours across the tape; the needles of the other tapes of the same row, metres long and
        a millimetre away, are far, and they are what a row's current distribution is decided by (the
        cross-section's problem). A preconditioner of the near pairs alone took 14 times the GMRES iterations
        on 24 tapes of 14 m."""
        mesh, img = self.mesh, self.img
        diam, A = mesh.diam, mesh.area
        ptr, Ys, Ws = self.sub
        out = []
        for m in range(img.n):

            def pick(I, J, d, m=m):
                keep = d < factor * np.maximum(diam[I], diam[J])
                k = np.nonzero(keep)[0]
                keep[k] = ~self._near_needles(I[k], J[k], m, d[k])
                return keep

            I, J, d = self._candidates(a, b, m, factor * float(diam.max()), pick)
            out.append((I, J, A[I] * A[J] * needles.sub_kernel(ptr, Ys, Ws, I, J, Ys @ img.R[m].T + img.t[m]), d))
        return out

    def _candidates(self, a, b, m, radius, pick):
        """The pairs (i in [a, b), the image m of j) with centroids within radius that pick(I, J, distance) keeps,
        without i = j for the identity: I, J, distance. Found a block of rows at a time, about a million
        candidates each (the test on the needles' axes takes 250 bytes per candidate): within a needle's length of a needle lies most of a long stack, and the candidates of a
        whole range of rows were the memory peak of the set-up (4 GB where the operator is 0.2 GB)."""
        c, idm = self.mesh.cent, self.img.idm
        parts, a0, rows = [], a, 64
        while a0 < b:
            b0 = min(b, a0 + rows)
            sd = cKDTree(c[a0:b0]).sparse_distance_matrix(self.trees[m], radius * (1.0 + 1e-9), output_type="coo_matrix")
            I, J, d = a0 + sd.row.astype(np.int64), sd.col.astype(np.int64), sd.data
            rows = int(np.clip(1_000_000 * (b0 - a0) / max(len(I), 1), 16, 4000))
            keep = pick(I, J, d)
            if m == idm:
                keep &= I != J
            parts.append((I[keep], J[keep], d[keep]))
            a0 = b0
        return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))

    def rows(self, a, b):
        """For the triangles i in [a, b): per image m (I, J, exact, point, distance), sorted by I, then J; the
        identity image without i = j. (A pair AT the radius counts: on a uniform mesh there are many.)"""
        mesh, img = self.mesh, self.img
        Ne, c, diam, A, rad = mesh.Ne, mesh.cent, mesh.diam, mesh.area, self.rad
        out = []
        for m in range(img.n):
            if self.sub is not None:
                I, J, _ = self._candidates(a, b, m, self.rmax, lambda I, J, d, m=m: self._near_needles(I, J, m, d))
            else:
                I, J, _ = self._candidates(a, b, m, self.rmax, lambda I, J, d: d <= np.maximum(rad[I], rad[J]) * (1.0 + 1e-12))
            order = np.argsort(I * Ne + J, kind="stable")
            I, J = I[order], J[order]
            d = np.linalg.norm(c[I] - self.Y[m][J], axis=1)
            Jg = J + (m + 1) * Ne
            ex = np.empty(len(I))
            todo = np.ones(len(I), bool)  # the pairs that take the general rule
            if self.extruded and len(I):
                # The extruded rule for the pairs that share a vertex and for those with a needle; it returns nan
                # where the two triangles have no parallel edges, and those take the general rule. (The general
                # rule used to be evaluated for every pair first and overwritten: on a stack of long tapes, where
                # nine pairs in ten take the extruded rule, that was a sixth of the set-up.)
                need = (self.aspect[I] > needles.NEEDLE_ASPECT) | (self.aspect[J] > needles.NEEDLE_ASPECT)
                cand = np.nonzero(d < 0.7 * (diam[I] + diam[J]))[0]  # centroids of touching triangles are closer than 2/3 of the two sizes
                touch = np.zeros(len(I), bool)
                touch[cand] = needles.touching_pairs(self.P_aug, self.T_aug, I[cand], Jg[cand])
                sel = np.nonzero(need | touch)[0]
                val = needles.needle_pairs(self.P_aug, self.T_aug, I[sel], Jg[sel])
                ok = np.isfinite(val)
                ex[sel[ok]] = val[ok]
                todo[sel[ok]] = False
                self.n_extruded += int(ok.sum())
            g = np.nonzero(todo)[0]
            if len(g):
                ex[g] = tri3d.pair_integrals(self.P_aug, self.T_aug, I[g], Jg[g], self.A_aug)
                if self.sub_factor > 0.0:
                    close = g[d[g] < self.sub_factor * np.minimum(diam[I[g]], diam[J[g]])]
                    if len(close):
                        ex[close] = tri3d.pair_integrals_subdivided(self.P_aug, self.T_aug, I[close], Jg[close], self.sub_ns, self.A_aug)
            if self.sub is not None:  # what the far field holds for the pair: the sum over the two triangles' sub-points
                ptr, Ys, Ws = self.sub
                pt = A[I] * A[J] * needles.sub_kernel(ptr, Ys, Ws, I, J, Ys @ img.R[m].T + img.t[m])
            else:
                with np.errstate(divide="ignore"):
                    pt = A[I] * A[J] / d
            out.append((I, J, ex, pt, d))
        return out


@nb.njit(parallel=True, cache=True)
def _dense_points(ptr, Y, W, Yj, skip_diagonal):
    """sum_a sum_b W_a W_b / |Y_a - Yj_b| for EVERY pair of triangles (the far field of ``far_points``, dense)."""
    n = len(ptr) - 1
    P = np.zeros((n, n))
    for i in nb.prange(n):
        for j in range(n):
            if skip_diagonal and i == j:
                continue
            acc = 0.0
            for a in range(ptr[i], ptr[i + 1]):
                for b in range(ptr[j], ptr[j + 1]):
                    dx, dy, dz = Y[a, 0] - Yj[b, 0], Y[a, 1] - Yj[b, 1], Y[a, 2] - Yj[b, 2]
                    acc += W[a] * W[b] / np.sqrt(dx * dx + dy * dy + dz * dz)
            P[i, j] = acc
    return P


def near_field(mesh, images=None, near_factor=4.0, sub_factor=0.5, sub_ns=4, chunk=4000, extruded=False, far_points=1, with_object=False):
    """The pairs of a triangle i and the image m of a triangle j that are closer than near_factor x the larger
    of their sizes (centroid distance), with their exact integral and their point value. Returns per image m:
    (I, J, exact, point, distance); the identity image without i = j. All triangles at once (``NearField.rows``
    for a range of them)."""
    nf = NearField(mesh, images, near_factor, sub_factor, sub_ns, extruded=extruded, far_points=far_points)
    parts = [nf.rows(a, min(mesh.Ne, a + chunk)) for a in range(0, mesh.Ne, chunk)]
    out = [tuple(np.concatenate([p[m][k] for p in parts]) for k in range(5)) for m in range(nf.img.n)]
    return (out, nf) if with_object else out


def self_terms(mesh, self_term="exact"):
    """self_term: "exact" (closed form) or an integer ns (outer triangle cut ns x ns: the research code used 4,
    which is 3.8e-4 high)."""
    return tri3d.self_integral_exact(mesh.p, mesh.t) if self_term == "exact" else tri3d.self_integrals(mesh.p, mesh.t, int(self_term), mesh.area)


def laplace_dense(mesh, images=None, near_factor=4.0, self_term="exact", sub_factor=0.5, sub_ns=4, chunk=2000, extruded=False, far_points=1):
    """{c: P^c (Ne, Ne)} for the active components, symmetrised; components with equal weights share one array.
    With rotated images also {(c, d): P^cd} for the pairs they couple (not symmetric: P^dc is its transpose).
    far_points = 3 or 6: beyond near_factor sizes a triangle is that many quadrature points (``tri3d.FAR_RULES``)
    instead of one at its centroid; at 6 points and near_factor 2 the operator is 6e-7 from the one with every
    pair integrated, where one point at near_factor 4 is 2.4e-4 to 3.5e-4 (DECISIONS D42)."""
    img = images if isinstance(images, Images) else Images(images)
    Ne, c, A = mesh.Ne, mesh.cent, mesh.area
    nf, nfo = near_field(mesh, img, near_factor, sub_factor, sub_ns, extruded=extruded, far_points=far_points, with_object=True)
    sv = self_terms(mesh, self_term)
    out, cache = {}, {}
    comps = active_components(mesh)

    def kernel(w):
        P = np.zeros((Ne, Ne))
        for m in range(img.n):
            if w[m] == 0.0:
                continue
            if nfo.sub is not None:  # several points per triangle
                ptr, Ys, Ws = nfo.sub
                Pm = _dense_points(np.asarray(ptr, np.int64), np.ascontiguousarray(Ys), np.ascontiguousarray(Ws), np.ascontiguousarray(Ys @ img.R[m].T + img.t[m]), m == img.idm)
                Pm *= w[m] * A[:, None]
                Pm *= A[None, :]
                P += Pm
            else:
                Y = c @ img.R[m].T + img.t[m]
                for i0 in range(0, Ne, chunk):
                    i1 = min(Ne, i0 + chunk)
                    d = np.linalg.norm(c[i0:i1, None, :] - Y[None, :, :], axis=2)
                    if m == img.idm:
                        d[np.arange(i0, i1) - i0, np.arange(i0, i1)] = np.inf
                    P[i0:i1] += w[m] * A[i0:i1, None] * A[None, :] / d
            I, J, ex, pt, _ = nf[m]
            np.add.at(P, (I, J), w[m] * (ex - pt))
        e = np.arange(Ne)
        P[e, e] += w[img.idm] * sv
        return P

    for comp in comps:
        key = tuple(np.round(img.W[comp], 12))
        if key not in cache:
            P = kernel(img.W[comp])
            cache[key] = 0.5 * (P + P.T)
        out[comp] = cache[key]
    for cc, dd in img.cross:
        if cc < dd and cc in comps and dd in comps:
            # the two halves of one coupling, P^cd and (P^dc)^T, are the same matrix: the mean of the two rules
            out[(cc, dd)] = 0.5 * (kernel(img.T[:, cc, dd]) + kernel(img.T[:, dd, cc]).T)
    return out


def inductance_dense(mesh, P, S=None):
    """M (N, N) in henry on ALL nodes: 1/2 T^T M T is the magnetic energy of the stream function T (A) in the
    fundamental domain. P: from ``laplace_dense``. With S = [sparse (Ne, n) per component], the maps from n
    unknowns to the components of the sheet current: M (n, n) on those unknowns."""
    n = mesh.N if S is None else S[0].shape[1]
    M = np.zeros((n, n))
    Wof = lambda comp: mesh.Wc[comp] if S is None else S[comp]
    for comp, Pc in P.items():
        if isinstance(comp, tuple):  # a pair of components coupled by rotated images: Wc^T P^cd Wd and its transpose
            X = Wof(comp[0]).T.tocsr() @ (Wof(comp[1]).T.tocsr() @ Pc.T).T
            M += X + X.T
        else:
            WT = Wof(comp).T.tocsr()
            M += WT @ (WT @ Pc).T
    return MU0 / (4.0 * np.pi) * M
