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
(float32 factors). Setup 59 to 102 s with a numpy kernel per row and column; compiled since 0.114.1 (11 to 18 s).
"""

import time

import numba as nb
import numpy as np

from ..linalg.hmat import KernelHMatrix
from .field import _near_apply
from .operators import MU0


@nb.njit(cache=True, fastmath=True)
def _block(I, J, nptr, cent, nrm, P, C, F):
    """The entries [I][:, J] of one image's matrix: the cross approximation asks for a row or a column at a time
    (compiled since 0.114.1: with numpy on whole arrays a call took 170 microseconds, three million of them on
    a 21-layer cable)."""
    out = np.empty((len(I), len(J)))
    for a in range(len(I)):
        e = I[a]
        x0, x1, x2 = cent[e, 0], cent[e, 1], cent[e, 2]
        n0, n1, n2 = nrm[e, 0], nrm[e, 1], nrm[e, 2]
        for b in range(len(J)):
            acc = 0.0
            for s in range(nptr[J[b]], nptr[J[b] + 1]):
                if F[s] == e:  # a triangle's own point, as the tree leaves it out
                    continue
                q0, q1, q2 = x0 - P[s, 0], x1 - P[s, 1], x2 - P[s, 2]
                r2 = q0 * q0 + q1 * q1 + q2 * q2
                if r2 < 1e-300:
                    continue
                acc += (C[s, 0] * (q1 * n2 - q2 * n1) + C[s, 1] * (q2 * n0 - q0 * n2) + C[s, 2] * (q0 * n1 - q1 * n0)) / (r2 * np.sqrt(r2))
            out[a, b] = 1e-7 * acc  # mu0 / (4 pi)
    return out


def applicable(model):
    """Whether the model's sheet currents are those of a nodal stream function alone (no second potential, no
    volume conductor): what this operator's columns are."""
    return model.vol is None and model.Ppsi.nnz == 0


class NormalField:
    """Bn (Ne,) at the centroids of the state x (Nd,) of ``model``: ``op(x)``.

    tol: the cross approximation's relative tolerance per block. leaf, eta: the cluster trees' leaf size and the
    admissibility. kmax: the rank at which a block is given up (a far image's block is large: 256).
    near_dtype: storage of the inadmissible blocks, "float32" or "float64"; None: float32 where tol >= 1e-6 (the
    low-rank factors are float32 throughout; everything is summed in float64).
    """

    def __init__(self, model, tol=1e-5, leaf=32, eta=1.5, kmax=256, threads=None, near_dtype=None):
        if not applicable(model):
            raise ValueError("NormalField needs sheet currents of a nodal stream function alone (no psi, no volume)")
        f, m = model.field, model.mesh
        if near_dtype is None:  # single precision rounds an entry to 6e-8: where the tolerance is above that
            near_dtype = "float32" if tol >= 1e-6 else "float64"
        self.near_dtype = near_dtype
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
            self.H.append(KernelHMatrix(m.cent, kernel, Y=m.p @ img.R[k].T + img.t[k], leaf=leaf, eta=eta, tol=tol, kmax=kmax, far_dtype="float32", near_dtype=near_dtype, threads=threads))
        self.t_setup = time.perf_counter() - t0
        self._Q = model.Q.tocsr()
        self._T = np.ascontiguousarray(img.T)

    def _kernel(self, P, C, F):
        nptr, cent, nrm = self._nptr, np.ascontiguousarray(self.model.mesh.cent), np.ascontiguousarray(self.model.mesh.n)
        P, C, F = np.ascontiguousarray(P), np.ascontiguousarray(C), np.ascontiguousarray(F, np.int64)
        return lambda I, J: _block(np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64), nptr, cent, nrm, P, C, F)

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
