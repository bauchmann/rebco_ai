"""Local expansions about a point x0 of the 1/r potentials of a straight segment, a flat triangle and a
tetrahedron with constant density: the potential and ALL its derivatives at x0 to a chosen order, for a point
at any distance from the element that is not on it.

    w(x) = int_segment dl / |x - y|,     u(x) = int_triangle dS / |x - y|,     U(x) = int_tet dV / |x - y|

as coefficients of regular solid harmonics (``kernels.solid``: degree n of the expansion is the n-th
derivative tensor at x0).

How. A point source's coefficients are the irregular solid harmonics, by an exact recurrence. An element is not a
point source: at 0.3 of its size a point at the centroid is 70 to 93 % wrong for the field already, and the n-th
derivative grows like n! / r^(n+1), so the distance at which a fixed quadrature of the element is good grows with
the order. So the dimension is taken down exactly until only line integrals are left (Gauss and Stokes):

    grad U = - sum_faces n_f u_f                        n_f: outward normal of the face
    grad u = - sum_edges nu_e w_e - n Omega             nu_e: outward normal of the edge in the plane, n: the normal
    grad Omega = sum_edges t_e x grad w_e               Omega = int (x - y) . n / |x - y|^3 dS, the solid angle;
                                                        t_e: along the edge, counter-clockwise about n

with u, Omega and U themselves at x0 in closed form. What is left to integrate numerically is a point kernel
along straight edges, which is analytic: Gauss-Legendre converges geometrically, at the rate rho^(-2 N) for N
points, rho = r + sqrt(r^2 + 1) with r the distance of x0 from the piece of the edge in units of half its
length (the Bernstein ellipse through the kernel's singularity, which is at least that far in the complex
plane). ``gauss_plan`` turns a tolerance into the rho each number of points needs; an edge is halved towards
the point until every piece meets it. That is the whole error control, the same at 0.01 of an element as at
100, and it is checked against the order (``tests/unit/test_kernels_local3d.py``).

Far from the element the three (or six) edges cancel to the order of size / distance (the edges of a closed
polygon sum to zero), so the tolerance of the edge integrals is tightened by that factor (``cancel``), and
round-off is amplified by it: a triangle at 1e4 of its size is good to 1e-12, a tetrahedron (two levels) to
1e-8. Beyond a few tens of sizes a point rule on the element is as good and has no such loss
(``em3d.derivatives`` switches).
"""

from math import comb

import numba as nb
import numpy as np

from .solid import _grad1, _irregular, _primitive1
from .tet3d import tet_potential_gradient
from .tri3d import DUNAVANT7, _tri_pot

__all__ = ["band_local", "band_plan", "gauss_plan", "segment_local", "tet_local", "triangle_local"]

GAUSS_POINTS = (1, 2, 3, 4, 6, 8, 12, 16)
MAX_DEPTH = 48
ON_SOURCE = 1e-9  # a point closer to an element than this fraction of its size is on it


def gauss_plan(P, tol, cancel=0):
    """The Gauss-Legendre rules and, for each, the rho from which it integrates a kernel of degree up to P
    along a piece of an edge to ``tol`` relative: C(2 N + P, P) rho^(-2 N) <= tol (rho / 2)^(-cancel); the
    binomial is the growth of the error with the order of the kernel's pole. Returns (nodes on [-1, 1],
    weights, offsets, rho_required)."""
    xs, ws, off, rho = [], [], [0], []
    for N in GAUSS_POINTS:
        x, w = np.polynomial.legendre.leggauss(N)
        xs.append(x)
        ws.append(w)
        off.append(off[-1] + N)
        e = 2 * N - cancel
        rho.append(np.inf if e <= 0 else (comb(2 * N + P, P) * 2.0**cancel / tol) ** (1.0 / e))
    return np.concatenate(xs), np.concatenate(ws), np.array(off, np.int64), np.array(rho)


@nb.njit(cache=True, inline="always")
def _seg_dist2(px, py, pz, ax, ay, az, bx, by, bz):
    """Squared distance of p from the segment a-b."""
    ex, ey, ez = bx - ax, by - ay, bz - az
    dx, dy, dz = px - ax, py - ay, pz - az
    L2 = ex * ex + ey * ey + ez * ez
    s = (dx * ex + dy * ey + dz * ez) / L2 if L2 > 0.0 else 0.0
    s = min(1.0, max(0.0, s))
    dx -= s * ex
    dy -= s * ey
    dz -= s * ez
    return dx * dx + dy * dy + dz * dz


@nb.njit(cache=True)
def _segment(x0, a, b, P, gx, gw, goff, rho, W, tmp):
    """W[: ncx(P)] += int_a^b T_n^m(y - x0) dl: the local expansion about x0 of the segment's potential.
    Returns the number of kernel evaluations."""
    nc = (P + 1) * (P + 2) // 2
    ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L = np.sqrt(ex * ex + ey * ey + ez * ez)
    if L == 0.0:
        return 0
    nrule = len(rho)
    s0 = np.empty(MAX_DEPTH + 2)
    s1 = np.empty(MAX_DEPTH + 2)
    dep = np.empty(MAX_DEPTH + 2, np.int64)
    s0[0], s1[0], dep[0] = 0.0, 1.0, 0
    sp = 1
    count = 0
    while sp > 0:
        sp -= 1
        u0, u1, d = s0[sp], s1[sp], dep[sp]
        p0x, p0y, p0z = a[0] + u0 * ex, a[1] + u0 * ey, a[2] + u0 * ez
        p1x, p1y, p1z = a[0] + u1 * ex, a[1] + u1 * ey, a[2] + u1 * ez
        half = 0.5 * (u1 - u0) * L
        r = np.sqrt(_seg_dist2(x0[0], x0[1], x0[2], p0x, p0y, p0z, p1x, p1y, p1z)) / half
        rh = r + np.sqrt(r * r + 1.0)
        k = -1
        for q in range(nrule):
            if rh >= rho[q]:
                k = q
                break
        if k < 0:
            if d < MAX_DEPTH:
                um = 0.5 * (u0 + u1)
                s0[sp], s1[sp], dep[sp] = u0, um, d + 1
                s0[sp + 1], s1[sp + 1], dep[sp + 1] = um, u1, d + 1
                sp += 2
                continue
            k = nrule - 1
        cx, cy, cz = 0.5 * (p0x + p1x) - x0[0], 0.5 * (p0y + p1y) - x0[1], 0.5 * (p0z + p1z) - x0[2]
        hx, hy, hz = 0.5 * (p1x - p0x), 0.5 * (p1y - p0y), 0.5 * (p1z - p0z)
        for g in range(goff[k], goff[k + 1]):
            _irregular(cx + gx[g] * hx, cy + gx[g] * hy, cz + gx[g] * hz, P, tmp)
            wq = gw[g] * half
            for i in range(nc):
                W[i] += wq * tmp[i]
        count += goff[k + 1] - goff[k]
    return count


@nb.njit(cache=True, inline="always")
def _solid_angle(x0, v):
    """int_T (x0 - y) . n / |x0 - y|^3 dS: positive on the side the normal (v1 - v0) x (v2 - v0) points to."""
    ax, ay, az = v[0, 0] - x0[0], v[0, 1] - x0[1], v[0, 2] - x0[2]
    bx, by, bz = v[1, 0] - x0[0], v[1, 1] - x0[1], v[1, 2] - x0[2]
    cx, cy, cz = v[2, 0] - x0[0], v[2, 1] - x0[1], v[2, 2] - x0[2]
    la = np.sqrt(ax * ax + ay * ay + az * az)
    lb = np.sqrt(bx * bx + by * by + bz * bz)
    lc = np.sqrt(cx * cx + cy * cy + cz * cz)
    num = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
    den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (ax * cx + ay * cy + az * cz) * lb + (bx * cx + by * cy + bz * cz) * la
    return -2.0 * np.arctan2(num, den)


@nb.njit(cache=True)
def _triangle(x0, v, P, gx, gw, goff, rho, U, wk):
    """U[: ncx(P)] = the local expansion about x0 of u = int_T dS / |x - y| (set, not added). wk: complex
    workspace (17, ncx(P)). Returns the number of kernel evaluations."""
    nc = (P + 1) * (P + 2) // 2
    Q = P - 1
    nq = (Q + 1) * (Q + 2) // 2 if Q >= 0 else 0
    U[0] = _tri_pot(x0[0], x0[1], x0[2], v)
    if P == 0:
        return 0
    e1x, e1y, e1z = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
    e2x, e2y, e2z = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
    n = np.empty(3)
    n[0], n[1], n[2] = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x
    n /= np.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
    W, tmp = wk[0], wk[1]
    Wnu, Wt = wk[2:5], wk[5:8]  # sum_e nu_e w_e and sum_e t_e w_e, to degree Q
    Wnu[:, :nq] = 0.0
    Wt[:, :nq] = 0.0
    count = 0
    t = np.empty(3)
    for k in range(3):
        a, b = v[k], v[(k + 1) % 3]
        t[0], t[1], t[2] = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        t /= np.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
        W[:nq] = 0.0
        count += _segment(x0, a, b, Q, gx, gw, goff, rho, W, tmp)
        nu0, nu1, nu2 = t[1] * n[2] - t[2] * n[1], t[2] * n[0] - t[0] * n[2], t[0] * n[1] - t[1] * n[0]
        for i in range(nq):
            Wnu[0, i] += nu0 * W[i]
            Wnu[1, i] += nu1 * W[i]
            Wnu[2, i] += nu2 * W[i]
            Wt[0, i] += t[0] * W[i]
            Wt[1, i] += t[1] * W[i]
            Wt[2, i] += t[2] * W[i]
    Om = wk[8]
    Om[0] = _solid_angle(x0, v)
    if Q >= 1:
        # grad Omega = sum_e t_e x grad w_e = -curl (sum_e t_e w_e)
        g = wk[9:18]  # g[3 c + d] = d_d Wt_c
        for c in range(3):
            _grad1(Wt[c], Q, g[3 * c], g[3 * c + 1], g[3 * c + 2])
        nq1 = Q * (Q + 1) // 2
        for i in range(nq1):
            cx_ = g[7, i] - g[5, i]  # d_y Wt_z - d_z Wt_y
            cy_ = g[2, i] - g[6, i]
            cz_ = g[3, i] - g[1, i]
            g[0, i], g[1, i], g[2, i] = -cx_, -cy_, -cz_
        _primitive1(g[0], g[1], g[2], Q - 1, Om)
    # grad u = -sum_e nu_e w_e - n Omega
    for i in range(nq):
        Wnu[0, i] = -Wnu[0, i] - n[0] * Om[i]
        Wnu[1, i] = -Wnu[1, i] - n[1] * Om[i]
        Wnu[2, i] = -Wnu[2, i] - n[2] * Om[i]
    _primitive1(Wnu[0], Wnu[1], Wnu[2], Q, U)
    return count + 0 * nc


_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # outward for a positively oriented tetrahedron


@nb.njit(cache=True)
def _tet(x0, v, P, gx, gw, goff, rho, U, wk):
    """U[: ncx(P)] = the local expansion about x0 (outside the tetrahedron) of U = int dV / |x - y|.
    v (4, 3) positively oriented. wk: complex workspace (22, ncx(P))."""
    Q = P - 1
    U[0] = tet_potential_gradient(x0[0], x0[1], x0[2], v)[0]
    if P == 0:
        return 0
    nq = (Q + 1) * (Q + 2) // 2
    G = wk[18:21]
    G[:, :nq] = 0.0
    uf = wk[21]
    f = np.empty((3, 3))
    count = 0
    for k in range(4):
        for a in range(3):
            for c in range(3):
                f[a, c] = v[_FACES[k, a], c]
        nx = (f[1, 1] - f[0, 1]) * (f[2, 2] - f[0, 2]) - (f[1, 2] - f[0, 2]) * (f[2, 1] - f[0, 1])
        ny = (f[1, 2] - f[0, 2]) * (f[2, 0] - f[0, 0]) - (f[1, 0] - f[0, 0]) * (f[2, 2] - f[0, 2])
        nz = (f[1, 0] - f[0, 0]) * (f[2, 1] - f[0, 1]) - (f[1, 1] - f[0, 1]) * (f[2, 0] - f[0, 0])
        nn = np.sqrt(nx * nx + ny * ny + nz * nz)
        count += _triangle(x0, f, Q, gx, gw, goff, rho, uf, wk)
        for i in range(nq):
            G[0, i] -= nx / nn * uf[i]
            G[1, i] -= ny / nn * uf[i]
            G[2, i] -= nz / nn * uf[i]
    _primitive1(G[0], G[1], G[2], Q, U)
    return count


@nb.njit(cache=True)
def _tri_dist2(px, py, pz, v):
    """Squared distance of a point from a triangle v (3, 3) (C. Ericson, Real-Time Collision Detection, 5.1.5)."""
    abx, aby, abz = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
    acx, acy, acz = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
    apx, apy, apz = px - v[0, 0], py - v[0, 1], pz - v[0, 2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz
    bpx, bpy, bpz = px - v[1, 0], py - v[1, 1], pz - v[1, 2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        w = d1 / (d1 - d3)
        qx, qy, qz = apx - w * abx, apy - w * aby, apz - w * abz
        return qx * qx + qy * qy + qz * qz
    cpx, cpy, cpz = px - v[2, 0], py - v[2, 1], pz - v[2, 2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        qx, qy, qz = apx - w * acx, apy - w * acy, apz - w * acz
        return qx * qx + qy * qy + qz * qz
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        qx, qy, qz = bpx - w * (v[2, 0] - v[1, 0]), bpy - w * (v[2, 1] - v[1, 1]), bpz - w * (v[2, 2] - v[1, 2])
        return qx * qx + qy * qy + qz * qz
    nx, ny, nz = aby * acz - abz * acy, abz * acx - abx * acz, abx * acy - aby * acx
    h = apx * nx + apy * ny + apz * nz
    return h * h / (nx * nx + ny * ny + nz * nz)


@nb.njit(cache=True)
def _tet_dist2(px, py, pz, v):
    """Squared distance of a point from a positively oriented tetrahedron v (4, 3); 0 inside."""
    f = np.empty((3, 3))
    inside = True
    best = np.inf
    for k in range(4):
        for a in range(3):
            for c in range(3):
                f[a, c] = v[_FACES[k, a], c]
        nx = (f[1, 1] - f[0, 1]) * (f[2, 2] - f[0, 2]) - (f[1, 2] - f[0, 2]) * (f[2, 1] - f[0, 1])
        ny = (f[1, 2] - f[0, 2]) * (f[2, 0] - f[0, 0]) - (f[1, 0] - f[0, 0]) * (f[2, 2] - f[0, 2])
        nz = (f[1, 0] - f[0, 0]) * (f[2, 1] - f[0, 1]) - (f[1, 1] - f[0, 1]) * (f[2, 0] - f[0, 0])
        if (px - f[0, 0]) * nx + (py - f[0, 1]) * ny + (pz - f[0, 2]) * nz > 0.0:
            inside = False
        best = min(best, _tri_dist2(px, py, pz, f))
    return 0.0 if inside else best


# ------------------------------------------------- one element at one point: the exact expansion, or a point rule
@nb.njit(cache=True)
def _element_triangle(x0, v, cen, h, P, eta, gx, gw, goff, rho, U, wk, tmp):
    """U = the expansion of the triangle about x0: by the 7-point rule from eta sizes (h) of its centroid, by its
    edges nearer. Returns the kernel evaluations, or -1 for a point on the triangle (U is then not set)."""
    nc = (P + 1) * (P + 2) // 2
    dc = np.sqrt((x0[0] - cen[0]) ** 2 + (x0[1] - cen[1]) ** 2 + (x0[2] - cen[2]) ** 2)
    if dc >= eta * h:
        ax, ay, az = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
        bx, by, bz = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
        area = 0.5 * np.sqrt((ay * bz - az * by) ** 2 + (az * bx - ax * bz) ** 2 + (ax * by - ay * bx) ** 2)
        U[:nc] = 0.0
        for q in range(7):
            _irregular(DUNAVANT7[q, 0] * v[0, 0] + DUNAVANT7[q, 1] * v[1, 0] + DUNAVANT7[q, 2] * v[2, 0] - x0[0],
                       DUNAVANT7[q, 0] * v[0, 1] + DUNAVANT7[q, 1] * v[1, 1] + DUNAVANT7[q, 2] * v[2, 1] - x0[1],
                       DUNAVANT7[q, 0] * v[0, 2] + DUNAVANT7[q, 1] * v[1, 2] + DUNAVANT7[q, 2] * v[2, 2] - x0[2], P, tmp)  # fmt: skip
            wq = DUNAVANT7[q, 3] * area
            for k in range(nc):
                U[k] += wq * tmp[k]
        return 7
    if dc < 1.5 * h and _tri_dist2(x0[0], x0[1], x0[2], v) <= (ON_SOURCE * h) ** 2:
        return -1
    return _triangle(x0, v, P, gx, gw, goff, rho, U, wk)


@nb.njit(cache=True)
def _element_tet(x0, v, cen, h, P, eta64, eta27, B64, W64, B27, W27, gx, gw, goff, rho, U, wk, tmp):
    """U = the expansion of the tetrahedron about x0: by the 27-point rule from eta27 sizes, the 64-point rule
    from eta64, by its edges nearer. -1 for a point in or on it."""
    nc = (P + 1) * (P + 2) // 2
    dc = np.sqrt((x0[0] - cen[0]) ** 2 + (x0[1] - cen[1]) ** 2 + (x0[2] - cen[2]) ** 2)
    if dc >= eta64 * h:
        vol = (
            (v[1, 0] - v[0, 0]) * ((v[2, 1] - v[0, 1]) * (v[3, 2] - v[0, 2]) - (v[2, 2] - v[0, 2]) * (v[3, 1] - v[0, 1]))
            + (v[1, 1] - v[0, 1]) * ((v[2, 2] - v[0, 2]) * (v[3, 0] - v[0, 0]) - (v[2, 0] - v[0, 0]) * (v[3, 2] - v[0, 2]))
            + (v[1, 2] - v[0, 2]) * ((v[2, 0] - v[0, 0]) * (v[3, 1] - v[0, 1]) - (v[2, 1] - v[0, 1]) * (v[3, 0] - v[0, 0]))
        ) / 6.0
        Bq, Wq = (B27, W27) if dc >= eta27 * h else (B64, W64)
        U[:nc] = 0.0
        for q in range(len(Wq)):
            _irregular(Bq[q, 0] * v[0, 0] + Bq[q, 1] * v[1, 0] + Bq[q, 2] * v[2, 0] + Bq[q, 3] * v[3, 0] - x0[0],
                       Bq[q, 0] * v[0, 1] + Bq[q, 1] * v[1, 1] + Bq[q, 2] * v[2, 1] + Bq[q, 3] * v[3, 1] - x0[1],
                       Bq[q, 0] * v[0, 2] + Bq[q, 1] * v[1, 2] + Bq[q, 2] * v[2, 2] + Bq[q, 3] * v[3, 2] - x0[2], P, tmp)  # fmt: skip
            wq = Wq[q] * vol
            for k in range(nc):
                U[k] += wq * tmp[k]
        return len(Wq)
    if dc < 1.5 * h and _tet_dist2(x0[0], x0[1], x0[2], v) <= (ON_SOURCE * h) ** 2:
        return -1
    return _tet(x0, v, P, gx, gw, goff, rho, U, wk)


@nb.njit(cache=True)
def _element_segment(x0, a, b, P, gx, gw, goff, rho, U, tmp):
    """U = the expansion of the segment about x0. -1 for a point on it."""
    nc = (P + 1) * (P + 2) // 2
    L2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2
    if _seg_dist2(x0[0], x0[1], x0[2], a[0], a[1], a[2], b[0], b[1], b[2]) <= ON_SOURCE**2 * L2:
        return -1
    U[:nc] = 0.0
    return _segment(x0, a, b, P, gx, gw, goff, rho, U, tmp)


@nb.njit(cache=True, inline="always")
def _add_abs(U, P, w, sabs):
    """sabs[j] += w times the largest coefficient of degree j of U (as |re| + |im|): the size of an element's
    contribution to each degree, for the sum in absolute value that a tolerance is relative to."""
    for j in range(P + 1):
        b = j * (j + 1) // 2
        mx = 0.0
        for m in range(j + 1):
            mx = max(mx, abs(U[b + m].real) + abs(U[b + m].imag))
        sabs[j] += w * mx


@nb.njit(cache=True)
def _segment_lin(x0, a, b, P, gx, gw, goff, rho, W0, W1, tmp):
    """W0 += int_a^b T(y - x0) dl and W1 += int_a^b u T(y - x0) dl, u from 0 at a to 1 at b: what a density that
    is linear along the segment needs. As ``_segment``."""
    nc = (P + 1) * (P + 2) // 2
    ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L = np.sqrt(ex * ex + ey * ey + ez * ez)
    if L == 0.0:
        return 0
    nrule = len(rho)
    s0 = np.empty(MAX_DEPTH + 2)
    s1 = np.empty(MAX_DEPTH + 2)
    dep = np.empty(MAX_DEPTH + 2, np.int64)
    s0[0], s1[0], dep[0] = 0.0, 1.0, 0
    sp = 1
    count = 0
    while sp > 0:
        sp -= 1
        u0, u1, d = s0[sp], s1[sp], dep[sp]
        p0x, p0y, p0z = a[0] + u0 * ex, a[1] + u0 * ey, a[2] + u0 * ez
        p1x, p1y, p1z = a[0] + u1 * ex, a[1] + u1 * ey, a[2] + u1 * ez
        half = 0.5 * (u1 - u0) * L
        r = np.sqrt(_seg_dist2(x0[0], x0[1], x0[2], p0x, p0y, p0z, p1x, p1y, p1z)) / half
        rh = r + np.sqrt(r * r + 1.0)
        k = -1
        for q in range(nrule):
            if rh >= rho[q]:
                k = q
                break
        if k < 0:
            if d < MAX_DEPTH:
                um = 0.5 * (u0 + u1)
                s0[sp], s1[sp], dep[sp] = u0, um, d + 1
                s0[sp + 1], s1[sp + 1], dep[sp + 1] = um, u1, d + 1
                sp += 2
                continue
            k = nrule - 1
        uc, uh = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
        for g in range(goff[k], goff[k + 1]):
            u = uc + gx[g] * uh
            _irregular(a[0] + u * ex - x0[0], a[1] + u * ey - x0[1], a[2] + u * ez - x0[2], P, tmp)
            wq = gw[g] * half
            for i in range(nc):
                W0[i] += wq * tmp[i]
                W1[i] += wq * u * tmp[i]
        count += goff[k + 1] - goff[k]
    return count


TRAPEZOID_MAX = 160  # more points than this round a band: Gauss panels refined towards the point instead


@nb.njit(cache=True)
def _band(x0, org, e1, e2, e3, z1, r1, z2, r2, P, gx, gw, goff, rho, dmax, mt0, clog, rings, Wc, Wq, Wn, wk, sab):
    """The band that the segment (z1, r1) -> (z2, r2) of a meridian plane sweeps about the axis through ``org``
    along e3 (e1, e2, e3 orthonormal), as a source of 1/r potentials about x0 (all set, not added):

        Wc[c, :] = int int r phi^_c T(y - x0) dphi ds       an azimuthal sheet current K (A/m): a = K Wc
        Wq[:]    = int int T(y - x0) dphi ds                a charge that is uniform per dphi ds
        Wn[k, :] = int T(y_k(phi) - x0) dphi                the circle through end k (if ``rings``)

    Along the generator (a straight segment for every phi) by ``_segment_lin``. Round the axis by the trapezoid
rule, which converges like exp(-M beta) for an integrand that is analytic in the strip |Im phi| < beta, with
    cosh(beta) = 1 + d^2 / (2 r rho) (d: distance of the point from the nearest circle of the band, r its radius,
    rho the point's); M from the tolerance and the degree (measured: at M beta = 33 degree 0 is at round-off and
    degree 9 at 4e-3, the factor in the code). Where that is more than TRAPEZOID_MAX (the point close to the
    band) by Gauss panels halved towards the point's azimuth, a panel of half-width D taking the rule whose
    Bernstein ellipse reaches sqrt(psi_c^2 + beta^2) / D and whose order follows the harmonics (D <= dmax).
    wk: complex workspace (4, ncx(P)). Returns the kernel evaluations.

    sab[j] (set): the size of the degree-j terms, per unit density. With the Gauss panels (the point close to the
    band) it is the sum of their sizes over the azimuth and NOT the size of Wq: just above the band's surface the terms of a high degree are of the size d^-j and their sum of the
    size L^-j (it comes from the band's rims: the potential of a smooth sheet is smooth above it), so they cancel
    by (L / d)^j, 4e13 for degree 9 at 0.02 of the band's length, and no surface quadrature in double precision
    gives that sum. The flat triangle escapes this by its edges (``_triangle``); a cone has no such reduction
    here. What is asked of this function is good from about one band length away; closer, the caller sees the
    cancellation in ``sab`` and reports the order as not reached."""
    nc = (P + 1) * (P + 2) // 2
    Wc[:, :nc] = 0.0
    Wq[:nc] = 0.0
    Wn[:, :nc] = 0.0
    sab[: P + 1] = 0.0
    vx, vy, vz = x0[0] - org[0], x0[1] - org[1], x0[2] - org[2]
    zt = vx * e3[0] + vy * e3[1] + vz * e3[2]
    xt = vx * e1[0] + vy * e1[1] + vz * e1[2]
    yt = vx * e2[0] + vy * e2[1] + vz * e2[2]
    rt = np.sqrt(xt * xt + yt * yt)
    pt = np.arctan2(yt, xt) if rt > 0.0 else 0.0
    # the point of the generator nearest to (zt, rt) in the meridian plane
    dz, dr = z2 - z1, r2 - r1
    L2 = dz * dz + dr * dr
    u = ((zt - z1) * dz + (rt - r1) * dr) / L2 if L2 > 0.0 else 0.0
    u = min(1.0, max(0.0, u))
    zn, rn = z1 + u * dz, r1 + u * dr
    d2 = (zt - zn) ** 2 + (rt - rn) ** 2
    beta = np.arccosh(1.0 + d2 / (2.0 * rn * rt)) if rn * rt > 0.0 else 1e30
    W0, W1, tmp, tm2 = wk[0], wk[1], wk[2], wk[3]
    a = np.empty(3)
    b = np.empty(3)
    count = 0
    # e^(-x) (e x / (P + 1/2))^(P + 1/2) e^(P beta) <= tol for x = M beta: the kernel of degree P has a singularity
    # of order P + 1/2 on the edge of the strip and grows like e^(P |Im phi|) inside it
    xb = clog + P * beta
    for _ in range(4):
        xb = clog + P * beta + (P + 0.5) * np.log(np.e * max(xb, P + 0.5) / (P + 0.5))
    mt = mt0 + xb / beta
    trap = mt <= TRAPEZOID_MAX
    M = int(np.ceil(mt)) if trap else 0
    nrule = len(rho)
    # panels in psi = phi - pt over [-pi, pi]
    q0 = np.empty(MAX_DEPTH + 6)
    q1 = np.empty(MAX_DEPTH + 6)
    dep = np.empty(MAX_DEPTH + 6, np.int64)
    sp = 0
    if not trap:
        for k in range(4):
            q0[sp], q1[sp], dep[sp] = -np.pi + 0.5 * np.pi * k, -np.pi + 0.5 * np.pi * (k + 1), 0
            sp += 1
    done = False
    it = 0
    while not done:
        # the next set of angles and weights: all of the trapezoid rule at once, or one Gauss panel
        if trap:
            n_ang, k_rule, pc, ph = M, 0, 0.0, 0.0
            done = True
        else:
            sp -= 1
            p0, p1, d = q0[sp], q1[sp], dep[sp]
            ph = 0.5 * (p1 - p0)
            pc = 0.5 * (p0 + p1)
            near = 0.0 if p0 <= 0.0 <= p1 else min(abs(p0), abs(p1))
            rb = np.sqrt(near * near + beta * beta) / ph
            rh = rb + np.sqrt(rb * rb + 1.0)
            k_rule = -1
            for q in range(nrule):
                if rh >= rho[q] and ph <= dmax[q]:
                    k_rule = q
                    break
            if k_rule < 0:
                if d < MAX_DEPTH:
                    q0[sp], q1[sp], dep[sp] = p0, pc, d + 1
                    q0[sp + 1], q1[sp + 1], dep[sp + 1] = pc, p1, d + 1
                    sp += 2
                    continue
                k_rule = nrule - 1
            n_ang = goff[k_rule + 1] - goff[k_rule]
            done = sp == 0
        for g in range(n_ang):
            if trap:
                psi = 2.0 * np.pi * g / M
                wq = 2.0 * np.pi / M
            else:
                psi = pc + gx[goff[k_rule] + g] * ph
                wq = gw[goff[k_rule] + g] * ph
            cp, sn = np.cos(pt + psi), np.sin(pt + psi)
            for c in range(3):
                er = cp * e1[c] + sn * e2[c]
                a[c] = org[c] + z1 * e3[c] + r1 * er
                b[c] = org[c] + z2 * e3[c] + r2 * er
            W0[:nc] = 0.0
            W1[:nc] = 0.0
            count += _segment_lin(x0, a, b, P, gx, gw, goff, rho, W0, W1, tmp)
            if not trap:
                _add_abs(W0, P, wq, sab)
            f0, f1, f2 = -sn * e1[0] + cp * e2[0], -sn * e1[1] + cp * e2[1], -sn * e1[2] + cp * e2[2]
            for i in range(nc):
                wr = wq * (r1 * W0[i] + (r2 - r1) * W1[i])
                Wc[0, i] += f0 * wr
                Wc[1, i] += f1 * wr
                Wc[2, i] += f2 * wr
                Wq[i] += wq * W0[i]
            if rings:
                _irregular(a[0] - x0[0], a[1] - x0[1], a[2] - x0[2], P, tmp)
                _irregular(b[0] - x0[0], b[1] - x0[1], b[2] - x0[2], P, tm2)
                for i in range(nc):
                    Wn[0, i] += wq * tmp[i]
                    Wn[1, i] += wq * tm2[i]
                count += 2
        it += 1
    if trap:  # the trapezoid rule integrates the harmonics round the axis exactly: what cancels there is not at risk
        sab[: P + 1] = -1.0  # the caller takes the sizes of Wc and Wq themselves
    return count


def band_plan(P, tol):
    """What ``_band`` needs beyond the Gauss plan: per rule the largest half-width of a panel in the azimuth
    for which it follows harmonics up to P + 2, ((P + 2) D e / (4 N))^(2 N) <= tol; the trapezoid rule's least
    number of points, P + 4; and ln(1 / tol)."""
    dmax = np.array([4.0 * N / ((P + 2) * np.e) * tol ** (1.0 / (2 * N)) for N in GAUSS_POINTS])
    return dmax, float(P + 4), float(np.log(30.0 / tol))  # 30: measured 3 tol without it, at one band length


def _plan(P, tol, cancel):
    return gauss_plan(max(P, 0), tol, cancel)


def segment_local(x0, a, b, P, tol=1e-12):
    """Coefficients (ncx(P),) about x0 of w = int_a^b dl / |x - y|."""
    nc = (P + 1) * (P + 2) // 2
    W, tmp = np.zeros(nc, np.complex128), np.zeros(nc, np.complex128)
    _segment(np.asarray(x0, float), np.asarray(a, float), np.asarray(b, float), P, *_plan(P, tol, 0), W, tmp)
    return W


def triangle_local(x0, v, P, tol=1e-12):
    """Coefficients (ncx(P),) about x0 of u = int_T dS / |x - y| for the triangle v (3, 3); x0 not on it."""
    nc = (P + 1) * (P + 2) // 2
    U, wk = np.zeros(nc, np.complex128), np.zeros((18, nc), np.complex128)
    _triangle(np.asarray(x0, float), np.ascontiguousarray(v, float), P, *_plan(P - 1, tol, 1), U, wk)
    return U


def tet_local(x0, v, P, tol=1e-12):
    """Coefficients (ncx(P),) about x0 of U = int dV / |x - y| for the tetrahedron v (4, 3); x0 outside it."""
    v = np.array(v, float)
    if np.linalg.det(v[1:] - v[0]) < 0:
        v[[2, 3]] = v[[3, 2]]
    nc = (P + 1) * (P + 2) // 2
    U, wk = np.zeros(nc, np.complex128), np.zeros((22, nc), np.complex128)
    _tet(np.asarray(x0, float), v, P, *_plan(P - 2, tol, 2), U, wk)
    return U


def band_local(x0, z1, r1, z2, r2, P, tol=1e-12, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)):
    """The band swept by the segment (z1, r1) -> (z2, r2) about ``axis`` through ``origin``, about the point x0:
    (Wc (3, ncx(P)), Wq (ncx(P),), Wn (2, ncx(P))) of ``_band``."""
    e1, e2, e3 = axis_frame(axis)
    nc = (P + 1) * (P + 2) // 2
    Wc, Wq, Wn, wk = np.zeros((3, nc), np.complex128), np.zeros(nc, np.complex128), np.zeros((2, nc), np.complex128), np.zeros((4, nc), np.complex128)
    gx, gw, goff, rho = gauss_plan(P, tol, 0)
    _band(np.asarray(x0, float), np.asarray(origin, float), e1, e2, e3, float(z1), float(r1), float(z2), float(r2), P, gx, gw, goff, rho, *band_plan(P, tol), True, Wc, Wq, Wn, wk,
          np.zeros(P + 1))  # fmt: skip
    return Wc, Wq, Wn


def axis_frame(axis):
    """Orthonormal (e1, e2, e3) with e3 along ``axis``; for the z axis it is (x, y, z)."""
    e3 = np.asarray(axis, float) / np.linalg.norm(axis)
    seed = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = seed - (seed @ e3) * e3
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(e3, e1), e3
