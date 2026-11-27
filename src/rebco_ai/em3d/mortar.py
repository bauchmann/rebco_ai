"""Exact mortar matrices for a resistive contact between two sheets that face each other, on triangulations
that need not match.

For P1 potentials V_k, V_l on the two sheets, the contact dissipates

    D_c = 1/2 int_overlap (V_k - V_l)^2 / rho_c dS            rho_c: contact resistance times area (ohm m^2)

whose Galerkin form is  L_c = (1 / rho_c) [[M_kk, -M_kl], [-M_lk, M_ll]]  with the overlap mass matrices

    M_kk[i, m] = int_ov phi_i^k phi_m^k,   M_kl[i, j] = int_ov phi_i^k phi_j^l,   M_ll[j, n] = int_ov phi_j^l phi_n^l.

All integrals are over the overlap of the two sheets in a common 2D chart (for parallel planar sheets: the
projection along their normal). Every pair of triangles is intersected exactly (Sutherland-Hodgman clipping of
convex polygons) and the products of linear functions are integrated exactly on the intersection (fan of
triangles, edge-midpoint rule, exact for quadratics). L_c is then symmetric positive semidefinite and transfers
nothing for V_k = V_l on the overlap, on matching and non-matching meshes alike. A lumped alternative (a graph
Laplacian from the cross mass) adds a spurious lateral conduction of about h^2 / (6 rho_c) to both sheets
(research code, where it was the first implementation); it is not offered.

The intersection polygons also give quadrature points for the transferred current density
j(x) = (V_k(x) - V_l(x)) / rho_c.

Ported from ``striation/mortar.py`` of the research code (same arithmetic; here the two sheets are sets of
triangles of one node array, and the projection is along any direction).
"""

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

__all__ = ["overlap_matrices", "planar_chart", "transfer_density"]


@nb.njit(cache=True)
def _clip(sub, n, a, b):
    """Clip the polygon sub[:n] by the half-plane to the left of the edge a -> b."""
    out = np.empty((12, 2))
    m = 0
    ex = b[0] - a[0]
    ey = b[1] - a[1]
    for i in range(n):
        p = sub[i]
        q = sub[(i + 1) % n]
        s_p = ex * (p[1] - a[1]) - ey * (p[0] - a[0])
        s_q = ex * (q[1] - a[1]) - ey * (q[0] - a[0])
        pin = s_p >= -1e-14
        qin = s_q >= -1e-14
        if pin:
            out[m] = p
            m += 1
            if not qin:
                t = s_p / (s_p - s_q)
                out[m, 0] = p[0] + t * (q[0] - p[0])
                out[m, 1] = p[1] + t * (q[1] - p[1])
                m += 1
        elif qin:
            t = s_p / (s_p - s_q)
            out[m, 0] = p[0] + t * (q[0] - p[0])
            out[m, 1] = p[1] + t * (q[1] - p[1])
            m += 1
    return out, m


@nb.njit(cache=True)
def _bary(x, y, T):
    x0 = T[0, 0]
    y0 = T[0, 1]
    d = (T[1, 0] - x0) * (T[2, 1] - y0) - (T[2, 0] - x0) * (T[1, 1] - y0)
    l1 = ((x - x0) * (T[2, 1] - y0) - (T[2, 0] - x0) * (y - y0)) / d
    l2 = ((T[1, 0] - x0) * (y - y0) - (x - x0) * (T[1, 1] - y0)) / d
    return 1.0 - l1 - l2, l1, l2


@nb.njit(cache=True)
def _pairs_kernel(Xk, Xl, I, J, tol_area):
    """Per pair (I[p], J[p]) of triangles with chart coordinates Xk (nk, 3, 2), Xl (nl, 3, 2): the three 3 x 3
    overlap mass blocks, and the quadrature points (pair, barycentric coordinates in both, weight, position)."""
    npair = len(I)
    Mkk = np.zeros((npair, 3, 3))
    Mkl = np.zeros((npair, 3, 3))
    Mll = np.zeros((npair, 3, 3))
    nq_max = npair * 21 + 1
    qpair = np.empty(nq_max, np.int64)
    qlk = np.empty((nq_max, 3))
    qll = np.empty((nq_max, 3))
    qw = np.empty(nq_max)
    qx = np.empty((nq_max, 2))
    nq = 0
    Bc = np.empty((3, 2))
    for p in range(npair):
        A = Xk[I[p]]
        B = Xl[J[p]]
        # the clipping polygon counter-clockwise; the barycentric coordinates of l keep its own vertex order
        ccw = (B[1, 0] - B[0, 0]) * (B[2, 1] - B[0, 1]) - (B[2, 0] - B[0, 0]) * (B[1, 1] - B[0, 1]) > 0
        Bc[0] = B[0]
        Bc[1] = B[1] if ccw else B[2]
        Bc[2] = B[2] if ccw else B[1]
        poly = np.empty((12, 2))
        poly[:3] = A
        n = 3
        for e in range(3):
            poly, n = _clip(poly, n, Bc[e], Bc[(e + 1) % 3])
            if n < 3:
                break
        if n < 3:
            continue
        for s in range(1, n - 1):
            x0 = poly[0, 0]
            y0 = poly[0, 1]
            x1 = poly[s, 0]
            y1 = poly[s, 1]
            x2 = poly[s + 1, 0]
            y2 = poly[s + 1, 1]
            ar = 0.5 * abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
            if ar < tol_area:
                continue
            w = ar / 3.0
            for mid in range(3):
                if mid == 0:
                    mx = 0.5 * (x0 + x1)
                    my = 0.5 * (y0 + y1)
                elif mid == 1:
                    mx = 0.5 * (x1 + x2)
                    my = 0.5 * (y1 + y2)
                else:
                    mx = 0.5 * (x2 + x0)
                    my = 0.5 * (y2 + y0)
                la = _bary(mx, my, A)
                lb = _bary(mx, my, B)
                for i in range(3):
                    for j in range(3):
                        Mkk[p, i, j] += w * la[i] * la[j]
                        Mkl[p, i, j] += w * la[i] * lb[j]
                        Mll[p, i, j] += w * lb[i] * lb[j]
                qpair[nq] = p
                qw[nq] = w
                qx[nq, 0] = mx
                qx[nq, 1] = my
                for i in range(3):
                    qlk[nq, i] = la[i]
                    qll[nq, i] = lb[i]
                nq += 1
    return Mkk, Mkl, Mll, qpair[:nq], qlk[:nq], qll[:nq], qw[:nq], qx[:nq]


def planar_chart(p, normal):
    """2D coordinates (n, 2) of the points p in a plane with the given normal, and the height along it (n,)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    e1 = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.column_stack([p @ e1, p @ e2]), p @ n


def overlap_matrices(n_nodes, tk, tl, chart_k, chart_l=None, height=None, max_gap=None):
    """Overlap mass matrices of the triangles tk (nk, 3) and tl (nl, 3), node indices into one node array of
    length n_nodes.

    chart_k: (n_nodes, 2) chart coordinates of the nodes (``planar_chart`` for parallel planar sheets), or
    (nk, 3, 2) per triangle corner where a chart has a seam; chart_l likewise (default: the same node chart).
    height, max_gap: with both, a pair of triangles counts only if the heights of their centroids (height:
    (n_nodes,), the coordinate along the normal) differ by at most max_gap, so that only faces across one gap
    are in contact where more than two sheets overlap in the chart.

    Returns Mkk, Mkl, Mll (sparse, n_nodes x n_nodes) and quad: dict(Ek, El (nq x n_nodes interpolation to
    the quadrature points), w (nq,), x (nq, 2) chart positions, tk, tl (the triangle of each point in tk and
    tl)). sum(w) is the overlap area."""
    tk, tl = np.ascontiguousarray(tk, np.int64), np.ascontiguousarray(tl, np.int64)
    chart_l = chart_k if chart_l is None else chart_l
    Xk = np.ascontiguousarray(chart_k[tk] if np.ndim(chart_k) == 2 else chart_k, float)
    Xl = np.ascontiguousarray(chart_l[tl] if np.ndim(chart_l) == 2 else chart_l, float)
    ck, cl = Xk.mean(axis=1), Xl.mean(axis=1)
    rk = np.max(np.linalg.norm(Xk - ck[:, None, :], axis=2), axis=1)
    rl = np.max(np.linalg.norm(Xl - cl[:, None, :], axis=2), axis=1)
    lists = cKDTree(cl).query_ball_point(ck, rk + rl.max() + 1e-12) if len(tl) else [[] for _ in tk]
    I = np.repeat(np.arange(len(tk)), [len(q) for q in lists]).astype(np.int64)
    J = np.concatenate([np.asarray(q, np.int64) for q in lists]) if len(I) else np.zeros(0, np.int64)
    keep = np.linalg.norm(ck[I] - cl[J], axis=1) <= rk[I] + rl[J] + 1e-12
    if max_gap is not None and height is not None:
        keep &= np.abs(height[tk].mean(axis=1)[I] - height[tl].mean(axis=1)[J]) <= max_gap
    I, J = I[keep], J[keep]
    scale = float(np.max(rk, initial=0.0)) ** 2
    Mkk, Mkl, Mll, qp, qlk, qll, qw, qx = _pairs_kernel(Xk, Xl, I, J, 1e-14 * scale)
    rr = lambda T, idx: np.repeat(T[idx], 3, axis=1).ravel()
    cc = lambda T, idx: np.tile(T[idx], (1, 3)).ravel()
    shape = (n_nodes, n_nodes)
    Kkk = sp.coo_matrix((Mkk.ravel(), (rr(tk, I), cc(tk, I))), shape=shape).tocsr()
    Kkl = sp.coo_matrix((Mkl.ravel(), (rr(tk, I), cc(tl, J))), shape=shape).tocsr()
    Kll = sp.coo_matrix((Mll.ravel(), (rr(tl, J), cc(tl, J))), shape=shape).tocsr()
    nq = len(qw)
    row = np.repeat(np.arange(nq), 3)
    Ek = sp.coo_matrix((qlk.ravel(), (row, tk[I[qp]].ravel())), shape=(nq, n_nodes)).tocsr()
    El = sp.coo_matrix((qll.ravel(), (row, tl[J[qp]].ravel())), shape=(nq, n_nodes)).tocsr()
    return Kkk, Kkl, Kll, dict(Ek=Ek, El=El, w=qw, x=qx, tk=I[qp], tl=J[qp])


def transfer_density(quad, V, rho_c):
    """Current density (A/m^2) from sheet k to sheet l at the quadrature points, for nodal potentials V."""
    return (quad["Ek"] @ V - quad["El"] @ V) / rho_c
