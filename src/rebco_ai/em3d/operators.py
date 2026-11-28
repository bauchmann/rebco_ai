"""Operators of the 3D stream-function solver: the Galerkin inductance matrix, dense.

    P_ef = sum_m w_m int_e int_(g_m f) dS dS' / |r - r'|          the scalar Laplace matrix on triangles
    M    = mu0 / (4 pi) sum_c Wc^T P^c Wc     (c = x, y, z)       inductance matrix on the nodes (H)

Images g_m x = R_m x + t_m with T(g_m x) = s_m T(x) (R_m diagonal: mirrors; translations: a period). The image
of a basis current w is s det(R) R w, so component c of the current carries the weight
w_m^c = s_m det(R_m) R_m[c, c], and with mirrors P differs between the components.

P is exact where it matters and cheap where it does not: pairs (and pairs with images) closer than
``near_factor`` triangle sizes by the near-field integrals of ``kernels.tri3d`` (7-point outer rule, the outer
triangle subdivided for pairs closer than ``sub_factor`` of their size), all others by the product of the areas
over the distance of the centroids.

Ported from ``striation/surfT.py`` (``laplace_P``, ``build``) and the near-field part of
``striation/surfT_img.py`` (``ImgFastM``). The compressed operator shares ``near_field``.
"""

import numpy as np
from scipy.spatial import cKDTree

from ..kernels import needles, tri3d

MU0 = 4e-7 * np.pi
IDENTITY = [(np.eye(3), np.zeros(3), 1.0)]


class Images:
    """A list of (R (3, 3) diagonal, t (3,), s): see the module text. The identity must be among them."""

    def __init__(self, images=None):
        images = IDENTITY if images is None else list(images)
        self.R = np.array([np.asarray(r, float) for r, _, _ in images]).reshape(-1, 3, 3)
        self.t = np.array([np.asarray(t, float) for _, t, _ in images]).reshape(-1, 3)
        self.s = np.array([float(s) for _, _, s in images])
        if np.any(np.abs(self.R - np.einsum("mii->mi", self.R)[:, :, None] * np.eye(3)) > 0.0):
            raise ValueError("image maps must be diagonal (mirrors and translations)")
        ident = [m for m in range(len(self.s)) if np.allclose(self.R[m], np.eye(3)) and np.allclose(self.t[m], 0.0)]
        if len(ident) != 1 or self.s[ident[0]] != 1.0:
            raise ValueError("the images must contain the identity exactly once, with s = 1")
        self.idm, self.n = ident[0], len(self.s)
        det = np.linalg.det(self.R)
        self.W = np.array([self.s * det * self.R[:, c, c] for c in range(3)])  # (3, n): weight per component and image

    def weighted(self, c):
        """[(R, t, weight of component c)]: the kernel of component c, for ``linalg.hmat_point``."""
        return [(self.R[m], self.t[m], self.W[c, m]) for m in range(self.n)]

    def info(self):
        return [dict(R=np.diag(self.R[m]).tolist(), t=self.t[m].tolist(), s=float(self.s[m])) for m in range(self.n)]


def active_components(mesh):
    """Components of the current that the mesh has at all (a flat sheet in z = 0 has no z)."""
    top = max(abs(W).max() for W in mesh.Wc)
    return [c for c in range(3) if abs(mesh.Wc[c]).max() > 1e-14 * top]


class NearField:
    """The near pairs of a mesh and its images, a range of triangles at a time: a triangle i and the image m of a
    triangle j are near if their centroids are closer than near_factor x the larger of their sizes. In a wound
    stack that is hundreds to thousands of pairs per triangle; found and integrated for all triangles at once
    they took 250 bytes each (7 GB at 19 200 triangles), row range by row range they take what the caller keeps."""

    def __init__(self, mesh, images=None, near_factor=4.0, sub_factor=0.5, sub_ns=4, extruded=False):
        self.mesh = mesh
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
        # the mesh itself, then its images: triangle i is always taken from the first block, the image of j from block m + 1
        self.P_aug = np.vstack([mesh.p] + [mesh.p @ img.R[m].T + img.t[m] for m in range(img.n)])
        self.T_aug = np.vstack([mesh.t] + [mesh.t + (m + 1) * mesh.N for m in range(img.n)])
        self.A_aug = np.tile(mesh.area, img.n + 1)
        self.Y = [mesh.cent @ img.R[m].T + img.t[m] for m in range(img.n)]
        self.trees = [cKDTree(Y) for Y in self.Y]

    def rows(self, a, b):
        """For the triangles i in [a, b): per image m (I, J, exact, point, distance), sorted by I, then J; the
        identity image without i = j. (A pair AT the radius counts: on a uniform mesh there are many.)"""
        mesh, img = self.mesh, self.img
        Ne, c, diam, A, rad = mesh.Ne, mesh.cent, mesh.diam, mesh.area, self.rad
        out = []
        local = cKDTree(c[a:b])
        for m in range(img.n):
            sd = local.sparse_distance_matrix(self.trees[m], self.rmax * (1.0 + 1e-9), output_type="coo_matrix")
            I, J = a + sd.row.astype(np.int64), sd.col.astype(np.int64)
            keep = sd.data <= np.maximum(rad[I], rad[J]) * (1.0 + 1e-12)
            if m == img.idm:
                keep &= I != J
            I, J = I[keep], J[keep]
            order = np.argsort(I * Ne + J, kind="stable")
            I, J = I[order], J[order]
            d = np.linalg.norm(c[I] - self.Y[m][J], axis=1)
            ex = tri3d.pair_integrals(self.P_aug, self.T_aug, I, J + (m + 1) * Ne, self.A_aug)
            if self.sub_factor > 0.0:
                close = d < self.sub_factor * np.minimum(diam[I], diam[J])
                if np.any(close):
                    ex[close] = tri3d.pair_integrals_subdivided(self.P_aug, self.T_aug, I[close], J[close] + (m + 1) * Ne, self.sub_ns, self.A_aug)
            if self.extruded and len(I):
                # The extruded rule for the pairs that share a vertex and for those with a needle; it returns nan
                # where the two triangles have no parallel edges, and those keep the general rule's value.
                Jg = J + (m + 1) * Ne
                need = (self.aspect[I] > needles.NEEDLE_ASPECT) | (self.aspect[J] > needles.NEEDLE_ASPECT)
                cand = np.nonzero(d < 0.7 * (diam[I] + diam[J]))[0]  # centroids of touching triangles are closer than 2/3 of the two sizes
                touch = np.zeros(len(I), bool)
                touch[cand] = needles.touching_pairs(self.P_aug, self.T_aug, I[cand], Jg[cand])
                sel = np.nonzero(need | touch)[0]
                val = needles.needle_pairs(self.P_aug, self.T_aug, I[sel], Jg[sel])
                ok = np.isfinite(val)
                ex[sel[ok]] = val[ok]
                self.n_extruded += int(ok.sum())
            with np.errstate(divide="ignore"):
                pt = A[I] * A[J] / d
            out.append((I, J, ex, pt, d))
        return out


def near_field(mesh, images=None, near_factor=4.0, sub_factor=0.5, sub_ns=4, chunk=4000, extruded=False):
    """The pairs of a triangle i and the image m of a triangle j that are closer than near_factor x the larger
    of their sizes (centroid distance), with their exact integral and their point value. Returns per image m:
    (I, J, exact, point, distance); the identity image without i = j. All triangles at once (``NearField.rows``
    for a range of them)."""
    nf = NearField(mesh, images, near_factor, sub_factor, sub_ns, extruded=extruded)
    parts = [nf.rows(a, min(mesh.Ne, a + chunk)) for a in range(0, mesh.Ne, chunk)]
    return [tuple(np.concatenate([p[m][k] for p in parts]) for k in range(5)) for m in range(nf.img.n)]


def self_terms(mesh, self_term="exact"):
    """self_term: "exact" (closed form) or an integer ns (outer triangle cut ns x ns: the research code used 4,
    which is 3.8e-4 high)."""
    return tri3d.self_integral_exact(mesh.p, mesh.t) if self_term == "exact" else tri3d.self_integrals(mesh.p, mesh.t, int(self_term), mesh.area)


def laplace_dense(mesh, images=None, near_factor=4.0, self_term="exact", sub_factor=0.5, sub_ns=4, chunk=2000, extruded=False):
    """{c: P^c (Ne, Ne)} for the active components, symmetrised; components with equal weights share one array."""
    img = images if isinstance(images, Images) else Images(images)
    Ne, c, A = mesh.Ne, mesh.cent, mesh.area
    nf = near_field(mesh, img, near_factor, sub_factor, sub_ns, extruded=extruded)
    sv = self_terms(mesh, self_term)
    out, cache = {}, {}
    for comp in active_components(mesh):
        key = tuple(np.round(img.W[comp], 12))
        if key not in cache:
            P = np.zeros((Ne, Ne))
            for m in range(img.n):
                w = img.W[comp, m]
                Y = c @ img.R[m].T + img.t[m]
                for i0 in range(0, Ne, chunk):
                    i1 = min(Ne, i0 + chunk)
                    d = np.linalg.norm(c[i0:i1, None, :] - Y[None, :, :], axis=2)
                    if m == img.idm:
                        d[np.arange(i0, i1) - i0, np.arange(i0, i1)] = np.inf
                    P[i0:i1] += w * A[i0:i1, None] * A[None, :] / d
                I, J, ex, pt, _ = nf[m]
                np.add.at(P, (I, J), w * (ex - pt))
            e = np.arange(Ne)
            P[e, e] += img.W[comp, img.idm] * sv
            cache[key] = 0.5 * (P + P.T)
        out[comp] = cache[key]
    return out


def inductance_dense(mesh, P, S=None):
    """M (N, N) in henry on ALL nodes: 1/2 T^T M T is the magnetic energy of the stream function T (A) in the
    fundamental domain. P: from ``laplace_dense``. With S = [sparse (Ne, n) per component], the maps from n
    unknowns to the components of the sheet current: M (n, n) on those unknowns."""
    n = mesh.N if S is None else S[0].shape[1]
    M = np.zeros((n, n))
    for comp, Pc in P.items():
        WT = (mesh.Wc[comp] if S is None else S[comp]).T.tocsr()
        M += WT @ (WT @ Pc).T
    return MU0 / (4.0 * np.pi) * M
