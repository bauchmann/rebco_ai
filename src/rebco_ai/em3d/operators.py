"""Dense operators of the 3D stream-function solver.

    P_ef = int_e int_f dS dS' / |r - r'|                          the scalar Laplace matrix on triangles
    M    = mu0 / (4 pi) sum_c Wc^T P Wc     (c = x, y, z)         inductance matrix on the nodes (H)

P is exact where it matters and cheap where it does not: pairs closer than ``near_factor`` triangle sizes by
the near-field integrals of ``kernels.tri3d`` (7-point outer rule, the outer triangle subdivided for pairs
closer than ``sub_factor`` sizes), all others by the product of the areas over the distance of the centroids.

Ported from ``striation/surfT.py`` (``laplace_P``, ``build``). Dense: for meshes up to a few thousand triangles;
the compressed operators follow.
"""

import numpy as np

from ..kernels import tri3d

MU0 = 4e-7 * np.pi


def near_pairs(mesh, near_factor=4.0, chunk=2000):
    """(I, J, D): pairs of triangles with centroids closer than near_factor x the larger of their sizes."""
    c, I, J, D = mesh.cent, [], [], []
    for i0 in range(0, mesh.Ne, chunk):
        i1 = min(mesh.Ne, i0 + chunk)
        d = np.linalg.norm(c[i0:i1, None, :] - c[None, :, :], axis=2)
        ii, jj = np.nonzero(d < near_factor * np.maximum(mesh.diam[i0:i1, None], mesh.diam[None, :]))
        I.append(ii + i0)
        J.append(jj)
        D.append(d[ii, jj])
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def laplace_dense(mesh, near_factor=4.0, self_term="exact", sub_factor=0.0, sub_ns=4, chunk=2000):
    """P (Ne, Ne), symmetrised.
    self_term: "exact" (closed form) or an integer ns (outer triangle cut ns x ns: the research code used 4,
    which is 3.8e-4 high).
    sub_factor: pairs with centroids closer than sub_factor x their size get the subdivided outer rule (0: none,
    as in the research code's dense solver; stacked sheets at a gap below the element size need about 1)."""
    Ne, c, A = mesh.Ne, mesh.cent, mesh.area
    P = np.empty((Ne, Ne))
    for i0 in range(0, Ne, chunk):
        i1 = min(Ne, i0 + chunk)
        d = np.linalg.norm(c[i0:i1, None, :] - c[None, :, :], axis=2)
        with np.errstate(divide="ignore"):
            P[i0:i1] = A[i0:i1, None] * A[None, :] / d
    I, J, D = near_pairs(mesh, near_factor, chunk)
    off = I != J
    I, J, D = I[off], J[off], D[off]
    vals = tri3d.pair_integrals(mesh.p, mesh.t, I, J, A)
    if sub_factor > 0.0:
        close = D < sub_factor * np.maximum(mesh.diam[I], mesh.diam[J])
        if np.any(close):
            vals[close] = tri3d.pair_integrals_subdivided(mesh.p, mesh.t, I[close], J[close], sub_ns, A)
    P[I, J] = vals
    e = np.arange(Ne)
    P[e, e] = tri3d.self_integral_exact(mesh.p, mesh.t) if self_term == "exact" else tri3d.self_integrals(mesh.p, mesh.t, int(self_term), A)
    return 0.5 * (P + P.T)


def inductance_dense(mesh, P):
    """M (N, N) in henry on ALL nodes: 1/2 T^T M T is the magnetic energy of the stream function T (A)."""
    M = np.zeros((mesh.N, mesh.N))
    for Wc in mesh.Wc:
        if abs(Wc).max() < 1e-14 * abs(mesh.Wc[0]).max() + 1e-300:  # e.g. the z-component on a flat sheet in z = 0
            continue
        WT = Wc.T.tocsr()
        X = WT @ P
        M += WT @ X.T
    return MU0 / (4.0 * np.pi) * M
