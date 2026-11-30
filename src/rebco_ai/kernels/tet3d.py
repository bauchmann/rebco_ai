"""Integrals of the 1/r kernel over tetrahedra, for the volume eddy-current solver.

    tet_potential_gradient(r, v)   phi = int_tet dV' / |r - r'| and its gradient, in closed form
    pair_integrals(p, t, vol, I, J, B, w)   int_i dV int_j dV' / |r - r'|: outer rule on i, inner closed form
    field(p, t, J, X)              B at points from currents that are constant per tetrahedron (exact)
    tet_rule(n)                    Stroud's conical-product rule on the tetrahedron
    tet_rule_14()                  the symmetric 14-point rule of degree 5
    pair_integrals_graded(...)     as pair_integrals, one evaluation per unordered pair, the rule chosen per pair
    pair_geometry(p, t, cent, I, J)   shared vertices and sphere gap of pairs: what the rule is chosen by

The potential of a uniform tetrahedron is a sum over its four faces of the potential of a uniform triangle
(the same edge formula as in ``kernels.tri3d``):

    int_V dV' / R = 1/2 sum_f ((v_f - r) . n_f) int_f dS' / R,        grad = - sum_f n_f int_f dS' / R

Ported from ``striation/volT.py`` of the research code (same arithmetic).
"""

import numba as nb
import numpy as np

__all__ = ["field", "pair_geometry", "pair_integrals", "pair_integrals_graded", "pair_integrals_image", "tet_potential_gradient", "tet_rule", "tet_rule_14", "triangle_tet_integrals"]


def tet_rule(n=3):
    """n points per direction, exact to degree 2n - 1. Returns barycentric coordinates (n^3, 4) and weights
    that sum to 1."""
    from scipy.special import roots_jacobi, roots_legendre

    x1, w1 = roots_jacobi(n, 2, 0)
    x2, w2 = roots_jacobi(n, 1, 0)
    x3, w3 = roots_legendre(n)
    x1, x2, x3 = (x1 + 1) / 2, (x2 + 1) / 2, (x3 + 1) / 2
    B, W = [], []
    for a in range(n):
        for b in range(n):
            for c in range(n):
                u, v, w = x1[a], x2[b], x3[c]
                l1, l2, l3 = u, v * (1 - u), w * (1 - u) * (1 - v)
                B.append([1 - l1 - l2 - l3, l1, l2, l3])
                W.append(w1[a] * w2[b] * w3[c])
    W = np.array(W)
    return np.array(B), W / W.sum()


def tet_rule_14():
    """The symmetric 14-point rule of degree 5 with positive weights (Walkington; Keast), weights summing to 1:
    barycentric coordinates (14, 4), weights (14,). Half the points of ``tet_rule(3)`` for the same degree."""
    a, b, c = 0.0927352503108912, 0.3108859192633006, 0.0455037041256496
    B, W = [], []
    for x, wt in ((a, 0.0734930431163619), (b, 0.1126879257180159)):
        for k in range(4):
            lam = [x] * 4
            lam[k] = 1.0 - 3.0 * x
            B.append(lam)
            W.append(wt)
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        lam = [0.5 - c] * 4
        lam[i] = lam[j] = c
        B.append(lam)
        W.append(0.0425460207770815)
    W = np.array(W)
    return np.array(B), W / W.sum()


@nb.njit(cache=True, fastmath=False)
def _tri_pot(rx, ry, rz, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z):
    """int_T dS' / |r - r'| over the triangle (v0, v1, v2), the signed distance d of r from its plane along
    n = (v1 - v0) x (v2 - v0) normalised, and n."""
    e1x = v1x - v0x
    e1y = v1y - v0y
    e1z = v1z - v0z
    e2x = v2x - v0x
    e2y = v2y - v0y
    e2z = v2z - v0z
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= nn
    ny /= nn
    nz /= nn
    d = (rx - v0x) * nx + (ry - v0y) * ny + (rz - v0z) * nz
    px = rx - d * nx
    py = ry - d * ny
    pz = rz - d * nz
    ad = abs(d)
    I = 0.0
    for k in range(3):
        if k == 0:
            ax_, ay_, az_, bx_, by_, bz_ = v0x, v0y, v0z, v1x, v1y, v1z
        elif k == 1:
            ax_, ay_, az_, bx_, by_, bz_ = v1x, v1y, v1z, v2x, v2y, v2z
        else:
            ax_, ay_, az_, bx_, by_, bz_ = v2x, v2y, v2z, v0x, v0y, v0z
        lx = bx_ - ax_
        ly = by_ - ay_
        lz = bz_ - az_
        L = np.sqrt(lx * lx + ly * ly + lz * lz)
        lx /= L
        ly /= L
        lz /= L
        ux = ly * nz - lz * ny
        uy = lz * nx - lx * nz
        uz = lx * ny - ly * nx
        tt = (ax_ - px) * ux + (ay_ - py) * uy + (az_ - pz) * uz
        lp = (bx_ - px) * lx + (by_ - py) * ly + (bz_ - pz) * lz
        lm = (ax_ - px) * lx + (ay_ - py) * ly + (az_ - pz) * lz
        R0 = tt * tt + d * d
        Rp = np.sqrt(R0 + lp * lp)
        Rm = np.sqrt(R0 + lm * lm)
        if abs(tt) > 1e-15 * L:
            if lp + lm > 0:
                lg = np.log((Rp + lp) / (Rm + lm))
            else:
                lg = np.log((Rm - lm) / (Rp - lp))
            I += tt * lg
        I -= ad * (np.arctan2(tt * lp, R0 + ad * Rp) - np.arctan2(tt * lm, R0 + ad * Rm))
    return I, d, nx, ny, nz


@nb.njit(cache=True)
def tet_potential_gradient(rx, ry, rz, v):
    """phi = int_tet dV' / |r - r'| and grad phi at r = (rx, ry, rz); v (4, 3): the vertices, any orientation."""
    cx = 0.25 * (v[0, 0] + v[1, 0] + v[2, 0] + v[3, 0])
    cy = 0.25 * (v[0, 1] + v[1, 1] + v[2, 1] + v[3, 1])
    cz = 0.25 * (v[0, 2] + v[1, 2] + v[2, 2] + v[3, 2])
    phi = 0.0
    gx = 0.0
    gy = 0.0
    gz = 0.0
    for k in range(4):
        a = (k + 1) % 4
        b = (k + 2) % 4
        c = (k + 3) % 4
        I, d, nx, ny, nz = _tri_pot(rx, ry, rz, v[a, 0], v[a, 1], v[a, 2], v[b, 0], v[b, 1], v[b, 2], v[c, 0], v[c, 1], v[c, 2])
        if (cx - v[a, 0]) * nx + (cy - v[a, 1]) * ny + (cz - v[a, 2]) * nz > 0:  # outward: the centroid on the negative side
            nx = -nx
            ny = -ny
            nz = -nz
            d = -d
        phi += -0.5 * d * I
        gx -= nx * I
        gy -= ny * I
        gz -= nz * I
    return phi, gx, gy, gz


@nb.njit(parallel=True, cache=True)
def pair_integrals(p, t, vol, I, J, B, w):
    """P_ij = int_i dV int_j dV' / |r - r'| for the pairs (I, J): the rule (B barycentric, w) on i, exact on j."""
    n = len(I)
    out = np.full(n, np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    nq = len(w)
    for q in nb.prange(n):
        i = I[q]
        j = J[q]
        vj = np.empty((4, 3))
        vi = np.empty((4, 3))
        for a in range(4):
            for c in range(3):
                vj[a, c] = p[t[j, a], c]
                vi[a, c] = p[t[i, a], c]
        s = 0.0
        for k in range(nq):
            rx = B[k, 0] * vi[0, 0] + B[k, 1] * vi[1, 0] + B[k, 2] * vi[2, 0] + B[k, 3] * vi[3, 0]
            ry = B[k, 0] * vi[0, 1] + B[k, 1] * vi[1, 1] + B[k, 2] * vi[2, 1] + B[k, 3] * vi[3, 1]
            rz = B[k, 0] * vi[0, 2] + B[k, 1] * vi[1, 2] + B[k, 2] * vi[2, 2] + B[k, 3] * vi[3, 2]
            s += w[k] * tet_potential_gradient(rx, ry, rz, vj)[0]
        out[q] = s * vol[i]
    return out


@nb.njit(parallel=True, cache=True)
def field(p, t, Jt, X):
    """B (tesla) at the points X (n, 3) from current densities Jt (Nt, 3) in A/m^2 that are constant per
    tetrahedron: B = mu0 / (4 pi) sum_t grad phi_t x J_t, exact for any position of X, inside the conductor too."""
    n = len(X)
    out = np.zeros((n, 3))
    Nt = len(t)
    for q in nb.prange(n):
        v = np.empty((4, 3))
        bx = 0.0
        by = 0.0
        bz = 0.0
        for e in range(Nt):
            for a in range(4):
                for c in range(3):
                    v[a, c] = p[t[e, a], c]
            _, gx, gy, gz = tet_potential_gradient(X[q, 0], X[q, 1], X[q, 2], v)
            bx += gy * Jt[e, 2] - gz * Jt[e, 1]
            by += gz * Jt[e, 0] - gx * Jt[e, 2]
            bz += gx * Jt[e, 1] - gy * Jt[e, 0]
        out[q, 0] = bx
        out[q, 1] = by
        out[q, 2] = bz
    return out * 1e-7


@nb.njit(parallel=True, cache=True)
def pair_integrals_image(p, t, vol, I, J, M, Rm, tm, B, w):
    """As ``pair_integrals`` with tetrahedron J[q] moved by the map M[q]: x -> Rm[m] x + tm[m] (an image)."""
    n = len(I)
    out = np.full(n, np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    nq = len(w)
    for q in nb.prange(n):
        i = I[q]
        j = J[q]
        m = M[q]
        vj = np.empty((4, 3))
        vi = np.empty((4, 3))
        for a in range(4):
            for c in range(3):
                vi[a, c] = p[t[i, a], c]
                vj[a, c] = Rm[m, c, 0] * p[t[j, a], 0] + Rm[m, c, 1] * p[t[j, a], 1] + Rm[m, c, 2] * p[t[j, a], 2] + tm[m, c]
        s = 0.0
        for k in range(nq):
            rx = B[k, 0] * vi[0, 0] + B[k, 1] * vi[1, 0] + B[k, 2] * vi[2, 0] + B[k, 3] * vi[3, 0]
            ry = B[k, 0] * vi[0, 1] + B[k, 1] * vi[1, 1] + B[k, 2] * vi[2, 1] + B[k, 3] * vi[3, 1]
            rz = B[k, 0] * vi[0, 2] + B[k, 1] * vi[1, 2] + B[k, 2] * vi[2, 2] + B[k, 3] * vi[3, 2]
            s += w[k] * tet_potential_gradient(rx, ry, rz, vj)[0]
        out[q] = s * vol[i]
    return out


@nb.njit(parallel=True, cache=True)
def triangle_tet_integrals(Pt, Tt, area, Pv, Tv, I, J, M, Rm, tm, NS, Q):
    """int over triangle I[q] (dS) of the potential of the image M[q] of tetrahedron J[q] (uniform density 1):
    the 7-point rule Q (barycentric coordinates and weights) on the triangle, cut NS[q] x NS[q] where the two
    are close, and the tetrahedron's potential in closed form."""
    n = len(I)
    out = np.full(n, np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    for p_ in nb.prange(n):
        i = I[p_]
        j = J[p_]
        m = M[p_]
        ns = NS[p_]
        vi = np.empty((3, 3))
        vj = np.empty((4, 3))
        for a in range(3):
            for c in range(3):
                vi[a, c] = Pt[Tt[i, a], c]
        for a in range(4):
            for c in range(3):
                vj[a, c] = Rm[m, c, 0] * Pv[Tv[j, a], 0] + Rm[m, c, 1] * Pv[Tv[j, a], 1] + Rm[m, c, 2] * Pv[Tv[j, a], 2] + tm[m, c]
        acc = 0.0
        for ia in range(ns):
            for ja in range(ns - ia):
                for up in range(2):
                    if up == 1 and ja == ns - ia - 1:
                        continue
                    if up == 0:
                        c0a, c0b, c1a, c1b, c2a, c2b = ia, ja, ia + 1, ja, ia, ja + 1
                    else:
                        c0a, c0b, c1a, c1b, c2a, c2b = ia + 1, ja + 1, ia, ja + 1, ia + 1, ja
                    for q in range(Q.shape[0]):
                        s = (Q[q, 0] * c0a + Q[q, 1] * c1a + Q[q, 2] * c2a) / ns
                        u = (Q[q, 0] * c0b + Q[q, 1] * c1b + Q[q, 2] * c2b) / ns
                        rx = vi[0, 0] + s * (vi[1, 0] - vi[0, 0]) + u * (vi[2, 0] - vi[0, 0])
                        ry = vi[0, 1] + s * (vi[1, 1] - vi[0, 1]) + u * (vi[2, 1] - vi[0, 1])
                        rz = vi[0, 2] + s * (vi[1, 2] - vi[0, 2]) + u * (vi[2, 2] - vi[0, 2])
                        acc += Q[q, 3] * tet_potential_gradient(rx, ry, rz, vj)[0] / (ns * ns)
        out[p_] = acc * area[i]
    return out


@nb.njit(cache=True)
def _tet_geometry(v, F, E):
    """The per-tetrahedron part of ``tet_potential_gradient``, once per tetrahedron instead of once per point.
    F (4, 13), row k for the face opposite vertex k (vertices a, b, c = k + 1, k + 2, k + 3 mod 4, as in
    ``tet_potential_gradient``): its unit normal n (0:3), the sign that turns n outward (3), and for the edges
    m = 0, 1, 2 of the face (a->b, b->c, c->a) the in-plane unit normal u = l x n at 4 + 3 m, l the edge's
    direction in that order. E (6, 4): the six edges lo -> hi (local vertex numbers, ``_edge``), unit direction
    and length."""
    for e in range(6):
        lo, hi = _LO[e], _HI[e]
        lx = v[hi, 0] - v[lo, 0]
        ly = v[hi, 1] - v[lo, 1]
        lz = v[hi, 2] - v[lo, 2]
        L = np.sqrt(lx * lx + ly * ly + lz * lz)
        E[e, 0] = lx / L
        E[e, 1] = ly / L
        E[e, 2] = lz / L
        E[e, 3] = L
    cx = 0.25 * (v[0, 0] + v[1, 0] + v[2, 0] + v[3, 0])
    cy = 0.25 * (v[0, 1] + v[1, 1] + v[2, 1] + v[3, 1])
    cz = 0.25 * (v[0, 2] + v[1, 2] + v[2, 2] + v[3, 2])
    for k in range(4):
        a = (k + 1) % 4
        b = (k + 2) % 4
        c = (k + 3) % 4
        e1x = v[b, 0] - v[a, 0]
        e1y = v[b, 1] - v[a, 1]
        e1z = v[b, 2] - v[a, 2]
        e2x = v[c, 0] - v[a, 0]
        e2y = v[c, 1] - v[a, 1]
        e2z = v[c, 2] - v[a, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nn = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx /= nn
        ny /= nn
        nz /= nn
        F[k, 0] = nx
        F[k, 1] = ny
        F[k, 2] = nz
        F[k, 3] = -1.0 if (cx - v[a, 0]) * nx + (cy - v[a, 1]) * ny + (cz - v[a, 2]) * nz > 0 else 1.0
        for m in range(3):
            p0 = (k + 1 + m) % 4
            p1 = (k + 2 + m) % 4 if m < 2 else a
            e = _edge(p0, p1)
            sg = 1.0 if p0 < p1 else -1.0
            lx = sg * E[e, 0]
            ly = sg * E[e, 1]
            lz = sg * E[e, 2]
            F[k, 4 + 3 * m] = ly * nz - lz * ny
            F[k, 5 + 3 * m] = lz * nx - lx * nz
            F[k, 6 + 3 * m] = lx * ny - ly * nx


_LO = np.array([0, 0, 0, 1, 1, 2])
_HI = np.array([1, 2, 3, 2, 3, 3])


@nb.njit(cache=True, inline="always")
def _edge(p0, p1):
    lo = min(p0, p1)
    return lo * (5 - lo) // 2 + max(p0, p1) - 1


@nb.njit(cache=True)
def _tet_potential_pre(rx, ry, rz, v, F, E, Rv, lme, lge):
    """phi = int_tet dV' / |r - r'| as ``tet_potential_gradient`` (same formula), with the geometry F, E of
    ``_tet_geometry``, and three identities that halve the transcendental functions per point:
    * (a - p) . l = (a - r) . l and (a - p) . u = (a - r) . u, p the projection of r on the face plane, since l
      and u lie in the plane; the distance from p to a vertex, with d, is the distance from r: four square roots.
    * the logarithm of an edge, int dl / R along it, is the same in both faces that hold it: six, not twelve.
    * atan(y1 / x1) - atan(y2 / x2) = atan2(y1 x2 - y2 x1, x1 x2 + y1 y2) for x1, x2 >= 0: one atan2 per edge
      of a face, not two.
    Rv (4), lme, lge (6): work space."""
    for k in range(4):
        dx = v[k, 0] - rx
        dy = v[k, 1] - ry
        dz = v[k, 2] - rz
        Rv[k] = np.sqrt(dx * dx + dy * dy + dz * dz)
    for e in range(6):
        lo, hi = _LO[e], _HI[e]
        lm = (v[lo, 0] - rx) * E[e, 0] + (v[lo, 1] - ry) * E[e, 1] + (v[lo, 2] - rz) * E[e, 2]
        lp = lm + E[e, 3]
        lme[e] = lm
        if lp + lm > 0:
            den = Rv[lo] + lm
            lge[e] = np.log((Rv[hi] + lp) / den) if den > 0 else 0.0
        else:
            den = Rv[hi] - lp
            lge[e] = np.log((Rv[lo] - lm) / den) if den > 0 else 0.0
    phi = 0.0
    for k in range(4):
        a = (k + 1) % 4
        d = (rx - v[a, 0]) * F[k, 0] + (ry - v[a, 1]) * F[k, 1] + (rz - v[a, 2]) * F[k, 2]
        ad = abs(d)
        I = 0.0
        for m in range(3):
            p0 = (k + 1 + m) % 4
            p1 = (k + 2 + m) % 4 if m < 2 else a
            e = _edge(p0, p1)
            if p0 < p1:
                lm = lme[e]
                lp = lm + E[e, 3]
            else:
                lp = -lme[e]
                lm = lp - E[e, 3]
            tt = (v[p0, 0] - rx) * F[k, 4 + 3 * m] + (v[p0, 1] - ry) * F[k, 5 + 3 * m] + (v[p0, 2] - rz) * F[k, 6 + 3 * m]
            if abs(tt) > 1e-15 * E[e, 3]:
                I += tt * lge[e]
            R0 = tt * tt + d * d
            x1 = R0 + ad * Rv[p1]
            x2 = R0 + ad * Rv[p0]
            y1 = tt * lp
            y2 = tt * lm
            I -= ad * np.arctan2(y1 * x2 - y2 * x1, x1 * x2 + y1 * y2)
        phi += -0.5 * F[k, 3] * d * I
    return phi


@nb.njit(parallel=True, cache=True)
def pair_geometry(p, t, cent, I, J):
    """For the pairs (I, J): the number of vertices they share (0 to 4), and the gap between the spheres about
    their centroids that hold them, |c_i - c_j| - r_i - r_j (negative where the spheres overlap), over the larger
    diameter of the two spheres. The gap is a lower bound on the distance between the two tetrahedra.
    Computed in the order (min, max) of the pair, so that (i, j) and (j, i) are classed alike to the bit (on a
    structured mesh q falls on a class boundary, and rounding put the two orders in different classes)."""
    n = len(I)
    shared = np.zeros(n, np.int8)
    q = np.empty(n)
    for k in nb.prange(n):
        i = min(I[k], J[k])
        j = max(I[k], J[k])
        s = 0
        ri = 0.0
        rj = 0.0
        for a in range(4):
            dx = p[t[i, a], 0] - cent[i, 0]
            dy = p[t[i, a], 1] - cent[i, 1]
            dz = p[t[i, a], 2] - cent[i, 2]
            ri = max(ri, dx * dx + dy * dy + dz * dz)
            dx = p[t[j, a], 0] - cent[j, 0]
            dy = p[t[j, a], 1] - cent[j, 1]
            dz = p[t[j, a], 2] - cent[j, 2]
            rj = max(rj, dx * dx + dy * dy + dz * dz)
            for b in range(4):
                if t[i, a] == t[j, b]:
                    s += 1
        ri = np.sqrt(ri)
        rj = np.sqrt(rj)
        dx = cent[i, 0] - cent[j, 0]
        dy = cent[i, 1] - cent[j, 1]
        dz = cent[i, 2] - cent[j, 2]
        shared[k] = s
        q[k] = (np.sqrt(dx * dx + dy * dy + dz * dz) - ri - rj) / (2.0 * max(ri, rj))
    return shared, q


@nb.njit(parallel=True, cache=True)
def pair_integrals_graded(p, t, vol, I, J, R, B, w, ptr):
    """P_ij = int_i dV int_j dV' / |r - r'| for the pairs (I, J) with a rule per pair that is symmetric in i and j
    by construction, so that one evaluation serves both P_ij and P_ji. The rules are stacked: rule m is
    B[ptr[m]:ptr[m + 1]] (barycentric) with the weights w[ptr[m]:ptr[m + 1]] (summing to 1).

        R[q] = m >= 0      rule m on both tetrahedra, 1 / |r - r'| between the points (Gauss-Gauss)
        R[q] = -1 - m      rule m on i with the exact potential of j, plus the same with i and j exchanged, over 2
                           (on i = j once)"""
    n = len(I)
    out = np.full(n, np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    for q in nb.prange(n):
        i = I[q]
        j = J[q]
        vi = np.empty((4, 3))
        vj = np.empty((4, 3))
        for a in range(4):
            for c in range(3):
                vi[a, c] = p[t[i, a], c]
                vj[a, c] = p[t[j, a], c]
        r = R[q]
        m = r if r >= 0 else -1 - r
        k0 = ptr[m]
        k1 = ptr[m + 1]
        nk = k1 - k0
        if r >= 0:
            X = np.empty((nk, 3))
            Y = np.empty((nk, 3))
            for k in range(nk):
                for c in range(3):
                    X[k, c] = B[k0 + k, 0] * vi[0, c] + B[k0 + k, 1] * vi[1, c] + B[k0 + k, 2] * vi[2, c] + B[k0 + k, 3] * vi[3, c]
                    Y[k, c] = B[k0 + k, 0] * vj[0, c] + B[k0 + k, 1] * vj[1, c] + B[k0 + k, 2] * vj[2, c] + B[k0 + k, 3] * vj[3, c]
            s = 0.0
            for k in range(nk):
                sk = 0.0
                for l in range(nk):
                    dx = X[k, 0] - Y[l, 0]
                    dy = X[k, 1] - Y[l, 1]
                    dz = X[k, 2] - Y[l, 2]
                    sk += w[k0 + l] / np.sqrt(dx * dx + dy * dy + dz * dz)
                s += w[k0 + k] * sk
            out[q] = s * vol[i] * vol[j]
        else:
            F = np.empty((4, 13))
            E = np.empty((6, 4))
            Rv = np.empty(4)
            lme = np.empty(6)
            lge = np.empty(6)
            _tet_geometry(vj, F, E)
            s = 0.0
            for k in range(k0, k1):
                rx = B[k, 0] * vi[0, 0] + B[k, 1] * vi[1, 0] + B[k, 2] * vi[2, 0] + B[k, 3] * vi[3, 0]
                ry = B[k, 0] * vi[0, 1] + B[k, 1] * vi[1, 1] + B[k, 2] * vi[2, 1] + B[k, 3] * vi[3, 1]
                rz = B[k, 0] * vi[0, 2] + B[k, 1] * vi[1, 2] + B[k, 2] * vi[2, 2] + B[k, 3] * vi[3, 2]
                s += w[k] * _tet_potential_pre(rx, ry, rz, vj, F, E, Rv, lme, lge)
            if i == j:
                out[q] = s * vol[i]
            else:
                _tet_geometry(vi, F, E)
                s2 = 0.0
                for k in range(k0, k1):
                    rx = B[k, 0] * vj[0, 0] + B[k, 1] * vj[1, 0] + B[k, 2] * vj[2, 0] + B[k, 3] * vj[3, 0]
                    ry = B[k, 0] * vj[0, 1] + B[k, 1] * vj[1, 1] + B[k, 2] * vj[2, 1] + B[k, 3] * vj[3, 1]
                    rz = B[k, 0] * vj[0, 2] + B[k, 1] * vj[1, 2] + B[k, 2] * vj[2, 2] + B[k, 3] * vj[3, 2]
                    s2 += w[k] * _tet_potential_pre(rx, ry, rz, vi, F, E, Rv, lme, lge)
                out[q] = 0.5 * (s * vol[i] + s2 * vol[j])
    return out
