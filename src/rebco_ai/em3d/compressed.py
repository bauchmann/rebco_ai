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
    pc_store: pairs up to this many sizes are kept for ``near_matrix``. threads: for the H-matrices.
    chunk: the most triangles whose near pairs are found and integrated at a time (fewer where a triangle has
    many: about 300 000 pairs at a time)."""

    def __init__(self, mesh, images, near_factor=4.0, self_term="exact", sub_factor=0.5, tol=1e-7, pc_store=2.0, threads=None, leaf=64, eta=1.5,
                 verbose=False, chunk=4000, extruded=False, pc_size="edge"):  # fmt: skip
        t0 = time.time()
        self.mesh, self.images = mesh, images
        Ne, diam = mesh.Ne, mesh.diam
        # The yardstick of the preconditioner's pattern: a pair is in it if the centroids are closer than pc_factor x the
        # larger of the two triangles' sizes. "edge": the longest edge (as the near field itself). "width": the height
        # over the longest edge, 2 A / l_max. For needles the longest edge makes every turn within some element
        # lengths part of the pattern (the htsbem notes: more than 64 GB on a 14 m coil, against 24 pairs per row by
        # the width); for triangles of ordinary shape the two differ by a factor of about 2.
        if pc_size not in ("edge", "width"):
            raise ValueError("pc_size is \"edge\" or \"width\"")
        self.pc_size = pc_size
        self.pc_len = diam if pc_size == "edge" else 2.0 * mesh.area / diam
        pcl = self.pc_len
        sv = operators.self_terms(mesh, self_term)
        self.comps = operators.active_components(mesh)
        self.C, self.H, self.group = {}, {}, {}
        keys = {}
        for c in self.comps:
            keys.setdefault(tuple(np.round(images.W[c], 12)), []).append(c)
        # The near part, a range of rows at a time, straight into compressed rows (12 bytes per pair and kernel).
        # All at once it took 250 bytes per pair: the whole of the memory of a wound stack.
        nfr = operators.NearField(mesh, images, near_factor, sub_factor, extruded=extruded)
        parts = {key: ([], [], []) for key in keys}  # per kernel: row counts, column indices, values
        pc = [([], [], [], []) for _ in range(images.n)]  # what the preconditioner needs: the pairs within pc_store sizes
        self.pc_store = pc_store
        self.n_near = 0
        a, rows_now = 0, min(int(chunk), 256)
        while a < Ne:
            b = min(Ne, a + rows_now)
            nf = nfr.rows(a, b)
            got = int(sum(len(x[0]) for x in nf))
            self.n_near += got
            # the next range: about 300 000 pairs (60 MB while they are integrated), at most ``chunk`` triangles
            rows_next = int(np.clip(300_000 * (b - a) / max(got, 1), 32, chunk))
            rows = np.concatenate([x[0] - a for x in nf] + [np.arange(b - a)])
            cols = np.concatenate([x[1] for x in nf] + [np.arange(a, b)])
            for key, cs in keys.items():
                c0 = cs[0]
                vals = np.concatenate([images.W[c0, m] * (x[2] - x[3]) for m, x in enumerate(nf)] + [images.W[c0, images.idm] * sv[a:b]])
                Cc = sp.coo_matrix((vals, (rows, cols)), shape=(b - a, Ne)).tocsr()
                Cc.sort_indices()
                parts[key][0].append(np.diff(Cc.indptr))
                parts[key][1].append(Cc.indices.astype(np.int32))
                parts[key][2].append(Cc.data)
            for m, x in enumerate(nf):
                k = x[4] < pc_store * np.maximum(pcl[x[0]], pcl[x[1]])
                for lst, v in zip(pc[m], (x[0][k].astype(np.int32), x[1][k].astype(np.int32), x[2][k], x[4][k]), strict=True):
                    lst.append(v)
            del nf, rows, cols
            a, rows_now = b, rows_next
        for key, cs in keys.items():
            counts, idx, dat = (np.concatenate(v) for v in parts[key])
            parts[key] = None
            indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64 if len(idx) > 2**31 - 2 else np.int32)
            C = sp.csr_matrix((dat, idx, indptr), shape=(Ne, Ne))
            # symmetric part: the pattern is symmetric (the pair rule is, and the images come with their inverses),
            # so the transpose's values are a permutation of the same array
            ri = np.repeat(np.arange(Ne, dtype=np.int32), counts)
            perm = np.lexsort((ri, C.indices))
            if np.array_equal(C.indices[perm], ri):
                C.data = 0.5 * (C.data + C.data[perm])
            else:
                C = (0.5 * (C + C.T)).tocsr()
            del ri, perm
            H = PointHMatrix(mesh.cent, images.weighted(cs[0]), leaf=leaf, eta=eta, tol=tol, threads=threads)
            self.group[key] = C, H, list(cs)
            for c in cs:
                self.C[c], self.H[c] = C, H
        self.n_extruded = nfr.n_extruded
        self.pairs = [tuple(np.concatenate(v) if v else np.zeros(0, t_) for v, t_ in zip(pm, (np.int32, np.int32, float, float), strict=True)) for pm in pc]
        self.selfv = sv
        self.Wc = {c: mesh.Wc[c] for c in self.comps}
        self.WcT = {c: mesh.Wc[c].T.tocsr() for c in self.comps}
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
            out[:, cs] = A[:, None] * H.apply(A[:, None] * Qd) + (_csr_matmat(C.indptr, C.indices, C.data, Qd) if C.nnz > 200_000 else C @ Qd)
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
        Ne, A, diam = mesh.Ne, mesh.area, self.pc_len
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
