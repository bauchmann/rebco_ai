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
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["face_overlap_matrices", "face_pairs", "overlap_matrices", "planar_chart", "smooth_patches", "transfer_density", "vertex_normals"]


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


# ------------------------------------------------------------------------------------------- curved faces
@nb.njit(cache=True)
def _cross3(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@nb.njit(cache=True)
def _faces_kernel(P, TA, TB, I, J, gap, cosmin, gap_min, side, NV):
    """Per pair (I[p], J[p]) of triangles of two surfaces that face each other: the overlap mass blocks, and the
    quadrature points. Both triangles are moved to the mid-surface along their vertex normals and projected on
    the pair's mean tangent plane, where they are clipped. A pair is skipped if the triangles are not parallel
    within cosmin, further apart along the mean normal than gap, closer than gap_min, or (side = 1) if B is not
    on the side of A's normal."""
    npair = len(I)
    Maa = np.zeros((npair, 3, 3))
    Mab = np.zeros((npair, 3, 3))
    Mbb = np.zeros((npair, 3, 3))
    nq_max = npair * 21 + 1
    qpair = np.empty(nq_max, np.int64)
    qla = np.empty((nq_max, 3))
    qlb = np.empty((nq_max, 3))
    qw = np.empty(nq_max)
    nq = 0
    A3 = np.empty((3, 3))
    B3 = np.empty((3, 3))
    A = np.empty((3, 2))
    B = np.empty((3, 2))
    Bc = np.empty((3, 2))
    for p in range(npair):
        for v in range(3):
            A3[v] = P[TA[I[p], v]]
            B3[v] = P[TB[J[p], v]]
        na = _cross3(A3[1] - A3[0], A3[2] - A3[0])
        na /= np.sqrt(na @ na)
        nb_ = _cross3(B3[1] - B3[0], B3[2] - B3[0])
        nb_ /= np.sqrt(nb_ @ nb_)
        c = na @ nb_
        if abs(c) < cosmin:
            continue
        m = na + (1.0 if c > 0 else -1.0) * nb_
        m /= np.sqrt(m @ m)
        ca = (A3[0] + A3[1] + A3[2]) / 3.0
        cb = (B3[0] + B3[1] + B3[2]) / 3.0
        dn = (cb - ca) @ m
        if abs(dn) > gap or abs(dn) < gap_min:
            continue
        if side == 1 and dn <= 0.0:
            continue
        for v in range(3):
            na_v = NV[TA[I[p], v]]
            nb_v = NV[TB[J[p], v]]
            sa = 1.0 if na_v @ m > 0 else -1.0
            sb = 1.0 if nb_v @ m > 0 else -1.0
            A3[v] = A3[v] + 0.5 * dn * sa * na_v / max(abs(na_v @ m), 0.5)
            B3[v] = B3[v] - 0.5 * dn * sb * nb_v / max(abs(nb_v @ m), 0.5)
        ca = (A3[0] + A3[1] + A3[2]) / 3.0
        e1 = (A3[1] - A3[0]) - ((A3[1] - A3[0]) @ m) * m
        e1 /= np.sqrt(e1 @ e1)
        e2 = _cross3(m, e1)
        for v in range(3):
            A[v, 0] = (A3[v] - ca) @ e1
            A[v, 1] = (A3[v] - ca) @ e2
            B[v, 0] = (B3[v] - ca) @ e1
            B[v, 1] = (B3[v] - ca) @ e2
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
            if ar < 1e-24:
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
                        Maa[p, i, j] += w * la[i] * la[j]
                        Mab[p, i, j] += w * la[i] * lb[j]
                        Mbb[p, i, j] += w * lb[i] * lb[j]
                qpair[nq] = p
                qw[nq] = w
                for i in range(3):
                    qla[nq, i] = la[i]
                    qlb[nq, i] = lb[i]
                nq += 1
    return Maa, Mab, Mbb, qpair[:nq], qla[:nq], qlb[:nq], qw[:nq]


def vertex_normals(p, t):
    """Area-weighted unit normals at the nodes of a triangulation (zero at nodes it does not use). The triangles
    must be oriented consistently."""
    cr = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    nv = np.zeros((len(p), 3))
    for c in range(3):
        np.add.at(nv, t[:, c], cr)
    nrm = np.linalg.norm(nv, axis=1)
    nv[nrm > 0] /= nrm[nrm > 0, None]
    return np.ascontiguousarray(nv)


def smooth_patches(p, t, cosmin=0.7):
    """Label per triangle: the pieces of a triangulated surface between its creases, the edges where the normals
    of the two adjacent triangles differ by more than acos(cosmin). On a block every face is a patch; on a rod
    the lateral surface and the two ends. The triangles must be oriented consistently."""
    t = np.asarray(t)
    nrm = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    tri = np.tile(np.arange(len(t)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, tri = e[order], tri[order]
    pair = np.nonzero((e[1:] == e[:-1]).all(axis=1))[0]
    a, b = tri[pair], tri[pair + 1]
    ok = np.einsum("ij,ij->i", nrm[a], nrm[b]) >= cosmin
    g = sp.coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(t), len(t)))
    return connected_components(g, directed=False)[1]


def _face_pass(p, tA, tB, gap, cosmin, gap_min, oneside):
    """The candidate pairs of two surfaces and their overlap blocks: p, tA, tB (as arrays), n, and the ten lists
    I, J, Maa, Mab, Mbb, and per quadrature point I, J, weights in A, in B, weight (None without a pair)."""
    p = np.ascontiguousarray(p, float)
    same = tA is tB
    tA, tB = np.ascontiguousarray(tA, np.int64), np.ascontiguousarray(tB, np.int64)
    n = len(p)
    rad = lambda t: (p[t].mean(axis=1), np.max(np.linalg.norm(p[t] - p[t].mean(axis=1)[:, None, :], axis=2), axis=1))
    (ca, ra), (cb, rb) = rad(tA), rad(tB)
    # vertex normals per surface (the two may be oriented against each other; a node belongs to one of them)
    NV = vertex_normals(p, tA)
    if not same:
        NB = vertex_normals(p, tB)
        own_b = np.zeros(n, bool)
        own_b[np.unique(tB)] = True
        NV[own_b] = NB[own_b]
    na = np.cross(p[tA[:, 1]] - p[tA[:, 0]], p[tA[:, 2]] - p[tA[:, 0]])
    na /= np.linalg.norm(na, axis=1)[:, None]
    tree, rmax = cKDTree(cb), float(rb.max()) if len(tB) else 0.0
    acc = [[] for _ in range(10)]  # I, J, Maa, Mab, Mbb, and per quadrature point: I, J, weights in A, in B, weight
    for i0 in range(0, len(tA), 4000):
        sl = slice(i0, min(i0 + 4000, len(tA)))
        lists = tree.query_ball_point(ca[sl], ra[sl] + rmax + gap + 1e-12)
        I = np.repeat(np.arange(sl.start, sl.stop), [len(q) for q in lists]).astype(np.int64)
        if not len(I):
            continue
        J = np.concatenate([np.asarray(q, np.int64) for q in lists])
        d = cb[J] - ca[I]
        dn = np.einsum("ij,ij->i", d, na[I])
        keep = (np.linalg.norm(d, axis=1) <= ra[I] + rb[J] + gap + 1e-12) & (np.abs(dn) <= 1.5 * gap + 1e-12) & (np.abs(dn) >= 0.5 * gap_min)
        if oneside:
            keep &= dn > 0
        I, J = I[keep], J[keep]
        Maa, Mab, Mbb, qp, qla, qlb, qw = _faces_kernel(p, tA, tB, I, J, gap, cosmin, gap_min, 1 if oneside else 0, NV)
        for k, v in enumerate((I, J, Maa, Mab, Mbb, I[qp], J[qp], qla, qlb, qw)):
            acc[k].append(v)
    if not acc[0]:
        return p, tA, tB, n, None
    return p, tA, tB, n, [np.concatenate(a) for a in acc]


def face_pairs(p, tA, tB, gap, cosmin=0.7, gap_min=0.0, oneside=False):
    """The pairs of ``face_overlap_matrices`` one by one, as the thermal interfaces take them
    (``thermal.Interface``): na, nb (np, 3) node indices, Maa, Mab, Mbb (np, 3, 3), length (np,): the overlap
    area of each pair, measure: their sum. Pairs without an overlap are left out."""
    _, tA, tB, _, acc = _face_pass(p, tA, tB, gap, cosmin, gap_min, oneside)
    if acc is None:
        z = np.zeros((0, 3, 3))
        return dict(na=np.zeros((0, 3), np.int64), nb=np.zeros((0, 3), np.int64), Maa=z, Mab=z, Mbb=z, length=np.zeros(0), measure=0.0)
    I, J, Maa, Mab, Mbb = acc[:5]
    area = Maa.sum(axis=(1, 2))
    k = area > 0.0
    return dict(na=tA[I[k]], nb=tB[J[k]], Maa=Maa[k], Mab=Mab[k], Mbb=Mbb[k], length=area[k], measure=float(area[k].sum()))


def face_overlap_matrices(p, tA, tB, gap, cosmin=0.7, gap_min=0.0, oneside=False):
    """Overlap mass matrices of two triangulated surfaces that face each other across a thin layer, curved or
    not, on meshes that need not match: the triangles tA and tB (node indices into p) closer than ``gap`` along
    their common normal and parallel within ``cosmin``.

    Each candidate pair is moved to the mid-surface between the two along the vertex normals, projected on its
    mean tangent plane and intersected there exactly; on the intersection the products of linear functions are
    integrated exactly. On a curved layer the overlap is thereby measured on the mid-surface (the conductance
    of a cylindrical layer is right to second order in thickness over radius) and facets of the two sides that
    do not match neither miss nor count twice.

    A surface in contact with itself (a spiral winding against its next wrap): tA = tB (the same array),
    gap_min about half the pitch so that a wrap does not pair with itself, and oneside=True so that every pair
    counts once (B on the side of A's normal: the triangles must be oriented consistently).

    Returns Mkk, Mkl, Mll (sparse on all nodes) and quad as ``overlap_matrices`` does (without positions)."""
    p, tA, tB, n, acc = _face_pass(p, tA, tB, gap, cosmin, gap_min, oneside)
    if acc is None:
        z = sp.csr_matrix((n, n))
        return z, z, z, dict(Ek=sp.csr_matrix((0, n)), El=sp.csr_matrix((0, n)), w=np.zeros(0), tk=np.zeros(0, int), tl=np.zeros(0, int))
    I, J, Maa, Mab, Mbb, qi, qj, qla, qlb, qw = acc
    rr = lambda T, idx: np.repeat(T[idx], 3, axis=1).ravel()
    cc = lambda T, idx: np.tile(T[idx], (1, 3)).ravel()
    Kkk = sp.coo_matrix((Maa.ravel(), (rr(tA, I), cc(tA, I))), shape=(n, n)).tocsr()
    Kkl = sp.coo_matrix((Mab.ravel(), (rr(tA, I), cc(tB, J))), shape=(n, n)).tocsr()
    Kll = sp.coo_matrix((Mbb.ravel(), (rr(tB, J), cc(tB, J))), shape=(n, n)).tocsr()
    nq = len(qw)
    row = np.repeat(np.arange(nq), 3)
    Ek = sp.coo_matrix((qla.ravel(), (row, tA[qi].ravel())), shape=(nq, n)).tocsr()
    El = sp.coo_matrix((qlb.ravel(), (row, tB[qj].ravel())), shape=(nq, n)).tocsr()
    return Kkk, Kkl, Kll, dict(Ek=Ek, El=El, w=qw, tk=qi, tl=qj)
