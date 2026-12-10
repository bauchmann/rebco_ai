"""The normal flux density at the triangle centroids as a compressed operator on the nodal stream function.

    Bn = sum over the images m of H_m T  +  n . (near correction of the sheet field) K,      T = Q x

``SheetField.at_centroids`` walks a tree for every target: on a cable of stacked helical layers, thin against its
length, an opening of 0.1 leaves nearly every pair to the direct sum (0.93 s for 17280 triangles, the same as at
0.03), and a model that needs the normal field alone, once per residual and once per Krylov product, spends its
time there. Here the same point sources (the sheet field's own: one, three or six per triangle, a needle's along
its median) are summed once and for all into H-matrices by cross approximation, rows the centroids, columns the
mesh nodes: the entry is the normal field at a centroid of the unit stream function of a node,

    H_m[e, j] = mu0 / (4 pi) sum over the sources s of the triangles around j of (T_m c_s) . (q x n_e) / |q|^3,
    q = x_e - (R_m y_s + t_m),      c_s = w_s A_f (the current density of T_j = 1 on f)

One H-matrix per image, each clustered on the image's own node positions: admissibility judged on the identity
image alone would call a block far whose periodic image is adjacent. The far images compress to almost nothing.
The near pairs' exact-minus-point correction is the sheet field's, unchanged, so the operator is the tree's sum
to the cross approximation's tolerance and no longer to the tree's opening.

Measured (nine helical layers of a cable, 17280 triangles, 7 periodic images, six far points per triangle;
against the tree at an opening of 0.03): the tree at 0.1 is 1.0e-4 off in 0.93 s, at 0.4 9.9e-3 in 0.033 s; this
operator at tol 1e-4 is 8.8e-6 off in 0.008 s (293 MB), at 1e-5 1.9e-6 in 0.009 s (406 MB), at 1e-6 the same
(float32 factors). Setup 59 to 102 s: the cross approximation calls a numpy kernel per row and column.
"""

import time

import numpy as np

from ..linalg.hmat import KernelHMatrix
from .field import _near_apply
from .operators import MU0


def applicable(model):
    """Whether the model's sheet currents are those of a nodal stream function alone (no second potential, no
    volume conductor): what this operator's columns are."""
    return model.vol is None and model.Ppsi.nnz == 0


class NormalField:
    """Bn (Ne,) at the centroids of the state x (Nd,) of ``model``: ``op(x)``.

    tol: the cross approximation's relative tolerance per block. leaf, eta: the cluster trees' leaf size and the
    admissibility. kmax: the rank at which a block is given up (a far image's block is large: 256).
    """

    def __init__(self, model, tol=1e-5, leaf=32, eta=1.5, kmax=256, threads=None):
        if not applicable(model):
            raise ValueError("NormalField needs sheet currents of a nodal stream function alone (no psi, no volume)")
        f, m = model.field, model.mesh
        img = f.img
        self.model, self.tol = model, float(tol)
        nsub = len(f.sub_tri)
        Y, pself = np.empty_like(f.Yp), np.empty_like(f.pself)
        Y[f.perm], pself[f.perm] = f.Yp, f.pself
        a = img.idm * nsub
        Ys, own = (Y[a : a + nsub] - img.t[img.idm]) @ img.R[img.idm], pself[a : a + nsub]
        sptr = np.searchsorted(f.sub_tri, np.arange(m.Ne + 1))
        # per node: its triangles and the current density there per unit of T
        W = [m.Wc[c].tocsc() for c in range(3)]
        pat = (abs(W[0]) + abs(W[1]) + abs(W[2])).tocsc()
        pat.sort_indices()
        tri, node = pat.indices, np.repeat(np.arange(m.N), np.diff(pat.indptr))
        kv = np.column_stack([np.asarray(W[c].tocsr()[tri, node]).ravel() for c in range(3)])
        cnt = np.diff(sptr)[tri]
        rep = np.repeat(np.arange(len(tri)), cnt)
        s_idx = sptr[tri][rep] + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        P0, F0 = Ys[s_idx], own[s_idx]
        C0 = (f.sub_w[s_idx] * m.area[tri][rep])[:, None] * kv[rep]
        nptr = np.zeros(m.N + 1, np.int64)
        np.add.at(nptr, node + 1, cnt)
        self._nptr = np.cumsum(nptr)
        t0 = time.perf_counter()
        self.H = []
        for k in range(img.n):
            F = F0 if k == img.idm else np.full(len(F0), -1)
            kernel = self._kernel(P0 @ img.R[k].T + img.t[k], C0 @ img.T[k].T, F)
            self.H.append(KernelHMatrix(m.cent, kernel, Y=m.p @ img.R[k].T + img.t[k], leaf=leaf, eta=eta, tol=tol, kmax=kmax, far_dtype="float32", threads=threads))
        self.t_setup = time.perf_counter() - t0
        self._Q = model.Q.tocsr()
        self._T = np.ascontiguousarray(img.T)

    def _kernel(self, P, C, F):
        nptr, cent, nrm = self._nptr, self.model.mesh.cent, self.model.mesh.n
        s = MU0 / (4.0 * np.pi)

        def block(I, J):
            I, J = np.asarray(I), np.asarray(J)
            cnt = nptr[J + 1] - nptr[J]
            off = np.cumsum(cnt) - cnt
            idx = np.repeat(nptr[J] - off, cnt) + np.arange(int(cnt.sum()))
            q = cent[I][:, None, :] - P[idx][None, :, :]
            r2 = np.einsum("ijk,ijk->ij", q, q)
            with np.errstate(divide="ignore", invalid="ignore"):
                val = np.einsum("jk,ijk->ij", C[idx], np.cross(q, nrm[I][:, None, :])) / (r2 * np.sqrt(r2))
            val[(F[idx][None, :] == I[:, None]) | (r2 < 1e-300)] = 0.0  # a triangle's own point, as the tree leaves it out
            out = np.zeros((len(I), len(J)))
            has = cnt > 0
            if has.any():
                out[:, has] = np.add.reduceat(val, off[has], axis=1)
            return s * out

        return block

    def megabytes(self):
        return sum(h.nbytes for h in self.H) / 1e6

    def __call__(self, x):
        model, f = self.model, self.model.field
        T = self._Q @ x
        out = np.zeros(model.mesh.Ne)
        for h in self.H:
            out += h.apply(T)
        B = np.zeros((model.mesh.Ne, 3))
        _near_apply(f.ptr, f.col, f.pimg, f.g, self._T, np.ascontiguousarray(model.K(x)), B)
        return out + MU0 / (4.0 * np.pi) * np.sum(B * model.mesh.n, axis=1)
