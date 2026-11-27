"""The inductance operator of the 3D stream-function model without its dense matrix.

    M v = mu0 / (4 pi) sum_c Wc^T P^c (Wc v),      P^c q = A H_c (A q) + C_c q

    H_c   H-matrix of the image-summed point kernel on the centroids (``linalg.hmat_point``): the far field
    C_c   sparse: for the pairs closer than ``near_factor`` sizes, the exact Galerkin integral minus the point
          value that H_c holds for them, and the exact self terms

which is the dense operator of ``operators.laplace_dense`` to the ACA tolerance. Components of the current that
share their image weights share H and C.

For the preconditioner of the Newton systems, ``near_matrix`` gives a sparse matrix of the near field alone:
the pairs closer than ``pc_factor`` sizes. Cut off plainly it is not positive definite (the research code's
24-tape stacks stalled on it); with the kernel shifted, 1/r - 1/r_c on the kept pairs, it is, because
(1/r - 1/r_c)_+ has a non-negative Fourier transform and vanishes at the cut.

Ported from ``striation/surfT_fast.py`` (``FastM``) and ``striation/surfT_img.py`` (``ImgFastM``).
"""

import time

import numba as nb
import numpy as np
import scipy.sparse as sp

from ..linalg.hmat_point import PointHMatrix
from . import operators
from .operators import MU0


@nb.njit(parallel=True, cache=True)
def _csr_matmat(indptr, indices, data, X):
    """C X for a CSR matrix and a dense (n, k) array, rows in parallel (scipy's product is serial, and with 200
    to 300 near pairs per triangle it was half of the operator's time)."""
    n, k = len(indptr) - 1, X.shape[1]
    Y = np.zeros((n, k))
    for i in nb.prange(n):
        for q in range(indptr[i], indptr[i + 1]):
            j = indices[q]
            a = data[q]
            for c in range(k):
                Y[i, c] += a * X[j, c]
    return Y


class CompressedInductance:
    """mesh, images (``operators.Images``), and the settings of ``operators.near_field``. tol: ACA tolerance.
    pc_store: pairs up to this many sizes are kept for ``near_matrix``. threads: for the H-matrices."""

    def __init__(self, mesh, images, near_factor=4.0, self_term="exact", sub_factor=0.5, tol=1e-7, pc_store=2.0, threads=None, leaf=64, eta=1.5,
                 verbose=False):  # fmt: skip
        t0 = time.time()
        self.mesh, self.images = mesh, images
        Ne, diam = mesh.Ne, mesh.diam
        nf = operators.near_field(mesh, images, near_factor, sub_factor)
        sv = operators.self_terms(mesh, self_term)
        self.comps = operators.active_components(mesh)
        self.C, self.H, self.group = {}, {}, {}
        rows = np.concatenate([x[0] for x in nf])
        cols = np.concatenate([x[1] for x in nf])
        for c in self.comps:
            key = tuple(np.round(images.W[c], 12))
            if key not in self.group:
                vals = np.concatenate([images.W[c, m] * (x[2] - x[3]) for m, x in enumerate(nf)])
                C = (sp.coo_matrix((vals, (rows, cols)), shape=(Ne, Ne)).tocsr() + sp.diags(images.W[c, images.idm] * sv)).tocsr()
                self.group[key] = (0.5 * (C + C.T)).tocsr(), PointHMatrix(mesh.cent, images.weighted(c), leaf=leaf, eta=eta, tol=tol, threads=threads), [c]
            else:
                self.group[key][2].append(c)
            self.C[c], self.H[c] = self.group[key][0], self.group[key][1]
        # what the preconditioner needs: the pairs within pc_store sizes, with their exact values
        keep = [x[4] < pc_store * np.maximum(diam[x[0]], diam[x[1]]) for x in nf]
        self.pc_store = pc_store
        self.pairs = [(x[0][k].astype(np.int32), x[1][k].astype(np.int32), x[2][k], x[4][k]) for x, k in zip(nf, keep, strict=True)]
        self.selfv = sv
        self.Wc = {c: mesh.Wc[c] for c in self.comps}
        self.WcT = {c: mesh.Wc[c].T.tocsr() for c in self.comps}
        self.n_near = int(sum(len(x[0]) for x in nf))
        self.n_matvec = 0
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  CompressedInductance: {Ne} triangles, {images.n} images, {self.n_near / Ne:.0f} near pairs per triangle, {len(self.group)} kernels, "
                  f"{self.megabytes():.0f} MB, set up in {self.t_setup:.1f} s", flush=True)  # fmt: skip

    def megabytes(self):
        return sum(h.info()["megabytes"] + (C.data.nbytes + C.indices.nbytes) / 1e6 for C, h, _ in self.group.values())

    def apply_currents(self, K):
        """P K per component for sheet current densities K (Ne, 3) per triangle: the integral over the triangle
        of 4 pi / mu0 times the vector potential, (Ne, 3). Components the mesh does not have stay zero."""
        A = self.mesh.area
        out = np.zeros((self.mesh.Ne, 3))
        for C, H, cs in self.group.values():
            Qd = np.ascontiguousarray(K[:, cs])
            out[:, cs] = A[:, None] * H.apply(A[:, None] * Qd) + (_csr_matmat(C.indptr, C.indices, C.data, Qd) if self.mesh.Ne > 4000 else C @ Qd)
        self.n_matvec += 1
        return out

    def apply(self, v):
        """M v on the geometric nodes, v (N,) (H)."""
        K = np.zeros((self.mesh.Ne, 3))
        for c in self.comps:
            K[:, c] = self.Wc[c] @ v
        PK = self.apply_currents(K)
        return MU0 / (4.0 * np.pi) * sum(self.WcT[c] @ PK[:, c] for c in self.comps)

    def near_matrix(self, pc_factor=2.0, shift=True, S=None):
        """Sparse near-field part of M (H), for a preconditioner: on the geometric nodes, or with S = {c: sparse
        (Ne, n)}, the maps from n unknowns to the components of the sheet current, on those unknowns."""
        if pc_factor > self.pc_store + 1e-12:
            raise ValueError(f"near_matrix({pc_factor}): pairs were kept up to pc_store = {self.pc_store} only")
        mesh, img = self.mesh, self.images
        Ne, A, diam = mesh.Ne, mesh.area, mesh.diam
        Wc = self.Wc if S is None else S
        WcT = self.WcT if S is None else {c: S[c].T.tocsr() for c in self.comps}
        n = mesh.N if S is None else S[self.comps[0]].shape[1]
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
                out = out + WcT[c] @ Pn @ Wc[c]
        return (MU0 / (4.0 * np.pi) * out).tocsr()

    def info(self):
        return dict(triangles=self.mesh.Ne, images=self.images.n, near_pairs_per_triangle=round(self.n_near / self.mesh.Ne, 1), megabytes=round(self.megabytes(), 1),
                    kernels=[dict(components=cs, **h.info()) for _, h, cs in self.group.values()], matvecs=self.n_matvec, setup_s=round(self.t_setup, 3))  # fmt: skip
