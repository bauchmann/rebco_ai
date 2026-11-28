"""Integrals of the 1/r kernel over tetrahedra, for the volume eddy-current solver.

    tet_potential_gradient(r, v)   phi = int_tet dV' / |r - r'| and its gradient, in closed form
    pair_integrals(p, t, vol, I, J, B, w)   int_i dV int_j dV' / |r - r'|: outer rule on i, inner closed form
    field(p, t, J, X)              B at points from currents that are constant per tetrahedron (exact)
    tet_rule(n)                    Stroud's conical-product rule on the tetrahedron

The potential of a uniform tetrahedron is a sum over its four faces of the potential of a uniform triangle
(the same edge formula as in ``kernels.tri3d``):

    int_V dV' / R = 1/2 sum_f ((v_f - r) . n_f) int_f dS' / R,        grad = - sum_f n_f int_f dS' / R

Ported from ``striation/volT.py`` of the research code (same arithmetic).
"""

import numba as nb
import numpy as np

__all__ = ["field", "pair_integrals", "pair_integrals_image", "tet_potential_gradient", "tet_rule", "triangle_tet_integrals"]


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
