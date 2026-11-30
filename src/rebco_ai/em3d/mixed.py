"""One inductance operator for sheets (triangles) and volume conductors (tetrahedra), with images.

Every element carries a uniform current density, a sheet current K (A/m) on a triangle or a volume current J
(A/m^2) on a tetrahedron. With |e| the element's area or volume and c = x, y, z:

    L = mu0 / (4 pi) sum_c D_c^T P^c D_c,     P^c_ef = sum_m w_cm int_e int_{image m of f} 1 / |r - r'|

where D_c maps the unknowns to component c of the density of every element (the caller's: sheet unknowns to
triangles, volume unknowns to tetrahedra), and w_cm are the image weights of ``em3d.operators.Images``, the same
for both kinds of element. Elements are numbered triangles first, then tetrahedra.

Far field: point charges |e| x density at the centroids. Near field, exact in the inner integral:
    triangle - triangle   as in ``operators.near_field`` (7-point outer rule, subdivided where nearly coincident)
    triangle - tet        the 7-point rule on the triangle, the tetrahedron's potential in closed form
    tet - tet             a degree-5 rule on one, the other's potential in closed form
Mixed pairs are integrated with the triangle outside in both orders (the kernel is symmetric and the maps are
isometries, so P_{tri, image of tet} = P_{tet, inverse image of tri}; with mirror and periodic image sets, which
are closed under inversion, the symmetrised matrix is the same).

``MixedDense``: the matrices P^c, for small models and tests. ``MixedCompressed``: an H-matrix on the centroids
plus the sparse near correction, with the interface of ``compressed.CompressedInductance`` (``apply_currents``,
``near_matrix``), so that ``Model3D`` uses either.

Ported from ``striation/ec3d_op.py`` of the research code (MixedOp).
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from ..kernels import tet3d, tri3d
from . import operators
from .compressed import _csr_matmat, far_operator

MU0 = 4e-7 * np.pi

__all__ = ["MixedCompressed", "MixedDense", "near_pairs_mixed"]


def _elements(sheet, vol):
    ns, nv = (0 if sheet is None else sheet.Ne), (0 if vol is None else vol.Nt)
    cent = np.vstack([a for a in ([sheet.cent] if ns else []) + ([vol.cent] if nv else [])])
    meas = np.concatenate([a for a in ([sheet.area] if ns else []) + ([vol.vol] if nv else [])])
    diam = np.concatenate([a for a in ([sheet.diam] if ns else []) + ([vol.diam] if nv else [])])
    return ns, nv, cent, meas, diam


def near_pairs_mixed(sheet, vol, images, nf_tri=4.0, nf_tet=1.5, nf_mix=2.0, sub_factor=0.5, nq_tet=3, chunk=1500):
    """Per image m: (I, J, exact, distance) over the combined numbering for the pairs with a tetrahedron in
    them (tet - tet and triangle - tet in both orders), closer than nf_tet or nf_mix times the larger size."""
    img = images if isinstance(images, operators.Images) else operators.Images(images)
    ns, nv, cent, _, diam = _elements(sheet, vol)
    Ne = ns + nv
    kind = np.concatenate([np.zeros(ns, np.int8), np.ones(nv, np.int8)])
    rad = np.where(kind == 0, nf_mix, max(nf_tet, nf_mix)) * diam
    tree = cKDTree(cent)
    Bt, wt = tet3d.tet_rule(nq_tet)
    Rm, tm = np.ascontiguousarray(img.R), np.ascontiguousarray(img.t)
    out = []
    for m in range(img.n):
        Y = cent @ Rm[m].T + tm[m]
        Is, Js = [], []
        for a in range(0, Ne, chunk):
            b = min(Ne, a + chunk)
            l1 = tree.query_ball_point(Y[a:b], r=rad[a:b])
            J1 = np.repeat(np.arange(a, b), [len(q) for q in l1])
            I1 = np.concatenate([np.asarray(q, np.int64) for q in l1]) if b > a else np.zeros(0, np.int64)
            l2 = cKDTree(Y[a:b]).query_ball_point(cent, r=rad)
            I2 = np.repeat(np.arange(Ne), [len(q) for q in l2])
            J2 = a + np.concatenate([np.asarray(q, np.int64) for q in l2])
            key = np.unique(np.concatenate([I1 * Ne + J1, I2 * Ne + J2]))
            Is.append(key // Ne)
            Js.append(key % Ne)
        I, J = np.concatenate(Is), np.concatenate(Js)
        ki, kj = kind[I], kind[J]
        keep = (ki + kj) > 0  # the pairs of two triangles are the sheet operator's
        if m == img.idm:
            keep &= I != J
        I, J, ki, kj = I[keep], J[keep], ki[keep], kj[keep]
        d = np.linalg.norm(cent[I] - (cent[J] @ Rm[m].T + tm[m]), axis=1)
        nf = np.where((ki == 1) & (kj == 1), nf_tet, nf_mix)
        keep = d < nf * np.maximum(diam[I], diam[J])
        I, J, ki, kj, d = I[keep], J[keep], ki[keep], kj[keep], d[keep]
        ex = np.empty(len(I))
        M = np.full(len(I), m, np.int64)
        vv = (ki == 1) & (kj == 1)
        if vv.any():
            ex[vv] = tet3d.pair_integrals_image(vol.p, vol.t, vol.vol, I[vv] - ns, J[vv] - ns, M[vv], Rm, tm, Bt, wt)
        tv = (ki == 0) & (kj == 1)  # triangle i, image m of tet j
        if tv.any():
            NS = np.where(d[tv] < sub_factor * np.minimum(diam[I[tv]], diam[J[tv]]), 4, 1).astype(np.int64)
            ex[tv] = tet3d.triangle_tet_integrals(sheet.p, sheet.t, sheet.area, vol.p, vol.t, I[tv], J[tv] - ns, M[tv], Rm, tm, NS, tri3d.DUNAVANT7)
        vt = (ki == 1) & (kj == 0)  # tet i, image m of triangle j: the triangle outside, the tet moved by the inverse map
        if vt.any():
            Ri = np.ascontiguousarray(np.array([np.linalg.inv(Rm[m])]))
            ti = np.ascontiguousarray(np.array([-np.linalg.inv(Rm[m]) @ tm[m]]))
            NS = np.where(d[vt] < sub_factor * np.minimum(diam[I[vt]], diam[J[vt]]), 4, 1).astype(np.int64)
            ex[vt] = tet3d.triangle_tet_integrals(sheet.p, sheet.t, sheet.area, vol.p, vol.t, J[vt], I[vt] - ns, np.zeros(int(vt.sum()), np.int64), Ri, ti, NS, tri3d.DUNAVANT7)
        out.append((I, J, ex, d))
    return out


def _tet_self(vol, nq_tet=3):
    Bt, wt = tet3d.tet_rule(nq_tet)
    ii = np.arange(vol.Nt)
    return tet3d.pair_integrals(vol.p, vol.t, vol.vol, ii, ii, Bt, wt)


class MixedDense:
    """P^c (Ne, Ne) per active component for the triangles of ``sheet`` and the tetrahedra of ``vol``, all pairs
    of two triangles from ``operators.laplace_dense`` (its near and self settings), the others exact within the
    near radii and point values beyond."""

    def __init__(self, sheet, vol, images=None, near_factor=4.0, self_term="exact", sub_factor=0.5, nf_tet=1.5, nf_mix=2.0, nq_tet=3):
        img = images if isinstance(images, operators.Images) else operators.Images(images)
        ns, nv, cent, meas, _ = _elements(sheet, vol)
        Ne = ns + nv
        img.require_diagonal("sheets together with a volume conductor")
        self.ns, self.nv, self.Ne, self.images = ns, nv, Ne, img
        Pss = operators.laplace_dense(sheet, img, near_factor, self_term, sub_factor) if ns else {}
        near = near_pairs_mixed(sheet, vol, img, near_factor, nf_tet, nf_mix, sub_factor, nq_tet) if nv else []
        selfv = _tet_self(vol, nq_tet) if nv else np.zeros(0)
        self.comps = [0, 1, 2] if nv else sorted(Pss)
        self.P = {}
        cache = {}
        for c in self.comps:
            key = tuple(np.round(img.W[c], 12))
            if key not in cache:
                P = np.zeros((Ne, Ne))
                for m in range(img.n):
                    Y = cent @ img.R[m].T + img.t[m]
                    D = np.linalg.norm(cent[:, None, :] - Y[None, :, :], axis=2)
                    if m == img.idm:
                        np.fill_diagonal(D, np.inf)
                    Pm = meas[:, None] * meas[None, :] / D
                    Pm[:ns, :ns] = 0.0
                    if nv:
                        I, J, ex, _ = near[m]
                        Pm[I, J] = ex
                    P += img.W[c, m] * Pm
                P[ns:, ns:] += np.diag(img.W[c, img.idm] * selfv)
                P = 0.5 * (P + P.T)
                if ns and c in Pss:
                    P[:ns, :ns] = Pss[c]
                cache[key] = P
            self.P[c] = cache[key]

    def inductance(self, D):
        """L on the unknowns for the density maps D = [sparse (Ne, n) per component]."""
        n = D[0].shape[1]
        L = np.zeros((n, n))
        for c in self.comps:
            DT = D[c].T.tocsr()
            L += DT @ (DT @ self.P[c]).T
        return MU0 / (4.0 * np.pi) * 0.5 * (L + L.T)


class MixedCompressed:
    """The same operator without the dense matrices: per distinct set of image weights an H-matrix on all
    centroids and a sparse near correction (exact - point). Interface of ``CompressedInductance``."""

    def __init__(self, sheet, vol, images=None, near_factor=4.0, self_term="exact", sub_factor=0.5, nf_tet=1.5, nf_mix=2.0, nq_tet=3,
                 tol=1e-5, pc_store=2.0, threads=None, leaf=64, eta=1.5, verbose=False, device=None, far="hmat", far_options=None, far_dtype=None):  # fmt: skip
        t0 = time.time()
        self.device = device
        img = images if isinstance(images, operators.Images) else operators.Images(images)
        ns, nv, cent, meas, diam = _elements(sheet, vol)
        Ne = ns + nv
        img.require_diagonal("sheets together with a volume conductor")
        self.ns, self.nv, self.Ne, self.images, self.meas, self.diam = ns, nv, Ne, img, meas, diam
        # near pairs of all kinds over the combined numbering: (I, J, exact, distance) per image
        near = [[np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0)] for _ in range(img.n)]
        if ns:
            for m, (I, J, ex, _pt, d) in enumerate(operators.near_field(sheet, img, near_factor, sub_factor)):
                near[m] = [I, J, ex, d]
        if nv:
            for m, (I, J, ex, d) in enumerate(near_pairs_mixed(sheet, vol, img, near_factor, nf_tet, nf_mix, sub_factor, nq_tet)):
                near[m] = [np.concatenate([near[m][0], I]), np.concatenate([near[m][1], J]), np.concatenate([near[m][2], ex]), np.concatenate([near[m][3], d])]
        selfv = np.concatenate([operators.self_terms(sheet, self_term) if ns else np.zeros(0), _tet_self(vol, nq_tet) if nv else np.zeros(0)])
        self.selfv = selfv
        self.comps = [0, 1, 2] if nv else operators.active_components(sheet)
        self.group = {}
        rows, cols = np.concatenate([x[0] for x in near]), np.concatenate([x[1] for x in near])
        for c in self.comps:
            key = tuple(np.round(img.W[c], 12))
            if key not in self.group:
                with np.errstate(divide="ignore"):
                    vals = np.concatenate([img.W[c, m] * (x[2] - meas[x[0]] * meas[x[1]] / x[3]) for m, x in enumerate(near)])
                C = (sp.coo_matrix((vals, (rows, cols)), shape=(Ne, Ne)).tocsr() + sp.diags(img.W[c, img.idm] * selfv)).tocsr()
                self.group[key] = (0.5 * (C + C.T)).tocsr(), far_operator(far, cent, img.weighted(c), tol=tol, leaf=leaf, eta=eta, threads=threads, device=device, far_options=far_options, far_dtype=far_dtype), [c]
            else:
                self.group[key][2].append(c)
        keep = [x[3] < pc_store * np.maximum(diam[x[0]], diam[x[1]]) for x in near]
        self.pc_store = pc_store
        self.pairs = [(x[0][k].astype(np.int32), x[1][k].astype(np.int32), x[2][k], x[3][k]) for x, k in zip(near, keep, strict=True)]
        self.n_near = int(sum(len(x[0]) for x in near))
        self.n_matvec = 0
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  MixedCompressed: {ns} triangles + {nv} tetrahedra, {img.n} images, {self.n_near / Ne:.0f} near pairs per element, "
                  f"{self.megabytes():.0f} MB, set up in {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def megabytes(self):
        return sum(h.info()["megabytes"] + (C.data.nbytes + C.indices.nbytes) / 1e6 for C, h, _ in self.group.values())

    def apply_currents(self, K):
        """P K per component for the densities K (Ne, 3) of all elements."""
        A = self.meas
        out = np.zeros((self.Ne, 3))
        for C, H, cs in self.group.values():
            Qd = np.ascontiguousarray(K[:, cs])
            out[:, cs] = A[:, None] * H.apply(A[:, None] * Qd) + (_csr_matmat(C.indptr, C.indices, C.data, Qd) if C.nnz > 200_000 else C @ Qd)
        self.n_matvec += 1
        return out

    def near_matrix(self, pc_factor=2.0, shift=True, S=None):
        """Sparse near-field part of L on the unknowns of the density maps S = {c: sparse (Ne, n)}, with the
        shifted kernel 1/r - 1/r_c within pc_factor sizes: for a preconditioner."""
        if pc_factor > self.pc_store + 1e-12:
            raise ValueError(f"near_matrix({pc_factor}): pairs were kept up to pc_store = {self.pc_store} only")
        img, Ne, A, diam = self.images, self.Ne, self.meas, self.diam
        n = S[self.comps[0]].shape[1]
        out = sp.csr_matrix((n, n))
        for _C, _H, cs in self.group.values():
            c0 = cs[0]
            Pn = sp.csr_matrix((Ne, Ne))
            for m, (I, J, ex, d) in enumerate(self.pairs):
                rc = pc_factor * np.maximum(diam[I], diam[J])
                k = d < rc
                vals = ex[k] - (A[I[k]] * A[J[k]] / rc[k] if shift else 0.0)
                Pn = Pn + sp.coo_matrix((img.W[c0, m] * vals, (I[k], J[k])), shape=(Ne, Ne)).tocsr()
            sv = self.selfv - (A * A / (pc_factor * diam) if shift else 0.0)
            Pn = Pn + sp.diags(img.W[c0, img.idm] * sv)
            Pn = 0.5 * (Pn + Pn.T)
            for c in cs:
                out = out + S[c].T.tocsr() @ Pn @ S[c]
        return (MU0 / (4.0 * np.pi) * out).tocsr()

    def info(self):
        return dict(triangles=self.ns, tetrahedra=self.nv, images=self.images.n, near_pairs_per_element=round(self.n_near / self.Ne, 1),
                    megabytes=round(self.megabytes(), 1), kernels=[dict(components=cs, **h.info()) for _, h, cs in self.group.values()],
                    matvecs=self.n_matvec, setup_s=round(self.t_setup, 3))  # fmt: skip
