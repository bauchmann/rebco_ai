"""Exact near-field integrals of the 1/r kernel on flat triangles in 3D, for the surface-current solvers.

    tri_potential(r, v)              int_T dS' / |r - r'|                      closed form
    pair_integrals(P, T, I, J)       int_Ti dS int_Tj dS' / |r - r'|           outer 7-point rule, inner closed form
    self_integrals(P, T)             the same for i = j                        outer triangle subdivided
    pair_integrals_subdivided(...)   pairs closer than their own size           outer triangle subdivided
    potential_gradient(x, a, b, c)   grad_x int_T dS' / |x - r'|               closed form (the field of a triangle)

The inner integral is the classical edge formula (a logarithm and an arctangent per edge; Wilton et al., IEEE
Trans. Antennas Propag. 32 (1984) 276), exact for any position of r, on the triangle included. The OUTER
integral is a quadrature of a function that has a kink where r crosses the plane of the other triangle and a
logarithmic edge singularity on it, so its accuracy depends on how close the two triangles are:
measured errors are in ``tests/unit/test_kernels_tri3d.py`` and in ``docs/user/KNOWN_ISSUES.md``. For the self
term the exact value is known in closed form (``self_integral_exact``), which is what the solvers should
converge to as ``ns`` grows.

Ported from ``striation/nearfield_nb.py`` of the research code. Same arithmetic, with the quadrature constants
at full precision: results equal to 4e-10, which is the research code's own error (its weights had ten digits).
"""

import math

import numba as nb
import numpy as np

# The 7-point rule of degree 5 (Radon; Dunavant's table): barycentric coordinates and weights, from their closed
# forms. The research code had them to ten digits, with weights that sum to 1 - 4e-10: every outer integral
# there is low by that fraction.
_S15 = np.sqrt(15.0)
_A1, _B1, _W1 = (6.0 + _S15) / 21.0, (9.0 - 2.0 * _S15) / 21.0, (155.0 + _S15) / 1200.0
_A2, _B2, _W2 = (6.0 - _S15) / 21.0, (9.0 + 2.0 * _S15) / 21.0, (155.0 - _S15) / 1200.0
DUNAVANT7 = np.array([[1 / 3, 1 / 3, 1 / 3, 9.0 / 40.0],
                      [_B1, _A1, _A1, _W1], [_A1, _B1, _A1, _W1], [_A1, _A1, _B1, _W1],
                      [_B2, _A2, _A2, _W2], [_A2, _B2, _A2, _W2], [_A2, _A2, _B2, _W2]])  # fmt: skip

# Rules WITHOUT a point at the centroid (Dunavant's 3-point rule of degree 2 and 6-point rule of degree 4), for a far
# field of point sources seen from the centroids: barycentric coordinates and weights.
_A6, _W6a, _B6, _W6b = 0.445948490915965, 0.223381589678011, 0.091576213509771, 0.109951743655322
FAR_RULES = {
    3: np.array([[2 / 3, 1 / 6, 1 / 6, 1 / 3], [1 / 6, 2 / 3, 1 / 6, 1 / 3], [1 / 6, 1 / 6, 2 / 3, 1 / 3]]),
    6: np.array([[1 - 2 * _A6, _A6, _A6, _W6a], [_A6, 1 - 2 * _A6, _A6, _W6a], [_A6, _A6, 1 - 2 * _A6, _W6a],
                 [1 - 2 * _B6, _B6, _B6, _W6b], [_B6, 1 - 2 * _B6, _B6, _W6b], [_B6, _B6, 1 - 2 * _B6, _W6b]]),
}  # fmt: skip


@nb.njit(cache=True, fastmath=False)
def _tri_pot(rx, ry, rz, v):
    """int_T 1/|r - r'| dS' for the triangle with vertices v (3, 3)."""
    e1x = v[1, 0] - v[0, 0]
    e1y = v[1, 1] - v[0, 1]
    e1z = v[1, 2] - v[0, 2]
    e2x = v[2, 0] - v[0, 0]
    e2y = v[2, 1] - v[0, 1]
    e2z = v[2, 2] - v[0, 2]
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= nn
    ny /= nn
    nz /= nn
    d = (rx - v[0, 0]) * nx + (ry - v[0, 1]) * ny + (rz - v[0, 2]) * nz
    px = rx - d * nx
    py = ry - d * ny
    pz = rz - d * nz
    ad = abs(d)
    acc = 0.0
    eps = 1e-14
    for k in range(3):
        a = k
        b = (k + 1) % 3
        lx = v[b, 0] - v[a, 0]
        ly = v[b, 1] - v[a, 1]
        lz = v[b, 2] - v[a, 2]
        L = np.sqrt(lx * lx + ly * ly + lz * lz)
        lx /= L
        ly /= L
        lz /= L
        ux = ly * nz - lz * ny
        uy = lz * nx - lx * nz
        uz = lx * ny - ly * nx
        t = (v[a, 0] - px) * ux + (v[a, 1] - py) * uy + (v[a, 2] - pz) * uz
        lp = (v[b, 0] - px) * lx + (v[b, 1] - py) * ly + (v[b, 2] - pz) * lz
        lm = (v[a, 0] - px) * lx + (v[a, 1] - py) * ly + (v[a, 2] - pz) * lz
        R0 = t * t + d * d
        Rp = np.sqrt(R0 + lp * lp)
        Rm = np.sqrt(R0 + lm * lm)
        if abs(t) > eps:
            if lp + lm > 0:
                lg = np.log((Rp + lp + eps) / (Rm + lm + eps))
            else:
                lg = np.log((Rm - lm + eps) / (Rp - lp + eps))
            acc += t * lg
        acc -= ad * (np.arctan2(t * lp, R0 + ad * Rp) - np.arctan2(t * lm, R0 + ad * Rm))
    return acc


@nb.njit(parallel=True, cache=True)
def _points(R, v):
    out = np.full(len(R), np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    for i in nb.prange(len(R)):
        out[i] = _tri_pot(R[i, 0], R[i, 1], R[i, 2], v)
    return out


def tri_potential(r, v):
    """int_T dS' / |r - r'| at the points r (n, 3) (or one point (3,)) for the triangle v (3, 3)."""
    r = np.asarray(r, float)
    v = np.ascontiguousarray(v, float)
    if r.ndim == 1:
        return float(_tri_pot(r[0], r[1], r[2], v))
    return _points(np.ascontiguousarray(r), v)


@nb.njit(cache=True)
def _outer(vi, vj, ns, Q):
    """Mean over triangle vi of the potential of vj: vi cut into ns x ns similar triangles, Q on each."""
    acc = 0.0
    for ia in range(ns):
        for ja in range(ns - ia):
            for up in range(2):
                if up == 1 and ja == ns - ia - 1:
                    continue
                if up == 0:
                    c0 = (ia, ja)
                    c1 = (ia + 1, ja)
                    c2 = (ia, ja + 1)
                else:
                    c0 = (ia + 1, ja + 1)
                    c1 = (ia, ja + 1)
                    c2 = (ia + 1, ja)
                for q in range(Q.shape[0]):
                    s = (Q[q, 0] * c0[0] + Q[q, 1] * c1[0] + Q[q, 2] * c2[0]) / ns
                    t = (Q[q, 0] * c0[1] + Q[q, 1] * c1[1] + Q[q, 2] * c2[1]) / ns
                    rx = vi[0, 0] + s * (vi[1, 0] - vi[0, 0]) + t * (vi[2, 0] - vi[0, 0])
                    ry = vi[0, 1] + s * (vi[1, 1] - vi[0, 1]) + t * (vi[2, 1] - vi[0, 1])
                    rz = vi[0, 2] + s * (vi[1, 2] - vi[0, 2]) + t * (vi[2, 2] - vi[0, 2])
                    acc += Q[q, 3] * _tri_pot(rx, ry, rz, vj) / (ns * ns)
    return acc


@nb.njit(parallel=True, cache=True)
def _pairs(P, T, area, I, J, ns, Q):
    n = len(I)
    out = np.full(n, np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    for p in nb.prange(n):
        i = I[p]
        j = J[p]
        vi = np.empty((3, 3))
        vj = np.empty((3, 3))
        for a in range(3):
            for c in range(3):
                vi[a, c] = P[T[i, a], c]
                vj[a, c] = P[T[j, a], c]
        if ns == 1:
            acc = 0.0
            for q in range(Q.shape[0]):
                rx = Q[q, 0] * vi[0, 0] + Q[q, 1] * vi[1, 0] + Q[q, 2] * vi[2, 0]
                ry = Q[q, 0] * vi[0, 1] + Q[q, 1] * vi[1, 1] + Q[q, 2] * vi[2, 1]
                rz = Q[q, 0] * vi[0, 2] + Q[q, 1] * vi[1, 2] + Q[q, 2] * vi[2, 2]
                acc += Q[q, 3] * _tri_pot(rx, ry, rz, vj)
        else:
            acc = _outer(vi, vj, ns, Q)
        out[p] = acc * area[i]
    return out


def triangle_areas(P, T):
    P, T = np.asarray(P, float), np.asarray(T)
    return 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)


def _args(P, T, area):
    P = np.ascontiguousarray(P, float)
    T = np.ascontiguousarray(T, np.int64)
    return P, T, (triangle_areas(P, T) if area is None else np.ascontiguousarray(area, float))


def pair_integrals(P, T, I, J, area=None):
    """int_Ti int_Tj dS dS' / |r - r'| for the triangle pairs (I[k], J[k]) of the mesh (P nodes (N, 3), T
    triangles (M, 3)). Outer integral: 7 points on triangle i. Not symmetric in (i, j) beyond the accuracy of
    that rule; not for i = j, and poor for pairs closer than their size (``pair_integrals_subdivided``)."""
    P, T, area = _args(P, T, area)
    return _pairs(P, T, area, np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64), 1, DUNAVANT7)


def pair_integrals_subdivided(P, T, I, J, ns=4, area=None):
    """As ``pair_integrals`` with triangle i cut into ns x ns triangles for the outer integral: for nearly
    coincident pairs (stacked tapes at a gap much smaller than the element size)."""
    P, T, area = _args(P, T, area)
    return _pairs(P, T, area, np.ascontiguousarray(I, np.int64), np.ascontiguousarray(J, np.int64), int(ns), DUNAVANT7)


def self_integrals(P, T, ns=4, area=None):
    """int_T int_T dS dS' / |r - r'| for every triangle, the outer one cut into ns x ns. The integrand of the
    outer integral has a logarithmic singularity in its gradient at the edges: the error falls slowly with ns
    (``self_integral_exact`` is the limit)."""
    P, T, area = _args(P, T, area)
    e = np.arange(len(T), dtype=np.int64)
    return _pairs(P, T, area, e, e, int(ns), DUNAVANT7)


def self_integral_exact(P, T):
    """The closed form of int_T int_T dS dS' / |r - r'|:  -(4 A^2 / 3) sum_i ln(1 - l_i / s) / l_i, with the edge
    lengths l_i and the semi-perimeter s (Eibert and Hansen, IEEE Trans. Antennas Propag. 43 (1995) 1499)."""
    P, T = np.asarray(P, float), np.asarray(T)
    v = P[T]
    L = np.stack([np.linalg.norm(v[:, (k + 1) % 3] - v[:, k], axis=1) for k in range(3)], axis=1)
    s = 0.5 * L.sum(axis=1)
    A = triangle_areas(P, T)
    return -(4.0 * A * A / 3.0) * np.sum(np.log(1.0 - L / s[:, None]) / L, axis=1)


def far_rule_points(P, T, q, ptr=None, Y=None, W=None):
    """Points that stand for the triangles in a far field: the q points of ``FAR_RULES[q]`` for every triangle that
    has ONE point so far (ptr, Y, W as ``kernels.needles.sub_points`` returns them; default: all triangles, at
    their centroids); the others (needles, with points along their median) keep theirs. Returns ptr, Y, W."""
    P, T = np.asarray(P, float), np.asarray(T, np.int64)
    M = len(T)
    if ptr is None:
        ptr, Y, W = np.arange(M + 1), P[T].mean(axis=1), np.ones(M)
    if q not in FAR_RULES:
        raise ValueError(f"far_points is 1 or one of {sorted(FAR_RULES)}, not {q!r}")
    rule = FAR_RULES[q]
    cnt = np.diff(ptr)
    plain, many = np.nonzero(cnt == 1)[0], np.nonzero(cnt > 1)[0]
    nptr = np.concatenate([[0], np.cumsum(np.where(cnt == 1, q, cnt))]).astype(np.int64)
    Yn, Wn = np.empty((nptr[-1], 3)), np.empty(nptr[-1])
    idx = nptr[plain][:, None] + np.arange(q)[None, :]
    Yn[idx] = np.einsum("qc,kcx->kqx", rule[:, :3], P[T[plain]])
    Wn[idx] = rule[None, :, 3]
    for k in many:  # few kinds of count: needles all have the same
        Yn[nptr[k] : nptr[k + 1]], Wn[nptr[k] : nptr[k + 1]] = Y[ptr[k] : ptr[k + 1]], W[ptr[k] : ptr[k + 1]]
    return nptr, Yn, Wn


_FMAX = np.finfo(float).max


@nb.njit(cache=True, error_model="numpy", inline="always")
def _log_edge(R1, s1, R2, s2):
    """int_edge dl / R from the end points' distances and their projections on the edge; a point on the edge's line
    gives what ``numpy.nan_to_num`` makes of the logarithm (0 for nan, the largest float for an infinity)."""
    if s1 > 0:
        v = math.log((R2 + s2) / (R1 + s1))
    else:
        v = math.log((R1 - s1) / max(R2 - s2, 1e-300))
    if math.isnan(v):
        return 0.0
    if v > _FMAX:
        return _FMAX
    if v < -_FMAX:
        return -_FMAX
    return v


@nb.njit(cache=True, error_model="numpy")
def gradient_one(x0, x1, x2, a, b, c, pv):
    """``potential_gradient`` for one point (x0, x1, x2) and one triangle with corners a, b, c (3,); pv: the point
    is on the triangle (the principal value). Compiled, for loops over pairs (``em3d.field``)."""
    nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
    ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2])
    nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    nn = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nn, ny / nn, nz / nn
    gx = gy = gz = 0.0
    for k in range(3):
        if k == 0:
            p1, p2, p3 = a, b, c
        elif k == 1:
            p1, p2, p3 = b, c, a
        else:
            p1, p2, p3 = c, a, b
        ex, ey, ez = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
        el = math.sqrt(ex * ex + ey * ey + ez * ez)
        ex, ey, ez = ex / el, ey / el, ez / el
        mx, my, mz = ey * nz - ez * ny, ez * nx - ex * nz, ex * ny - ey * nx
        if (p3[0] - p1[0]) * mx + (p3[1] - p1[1]) * my + (p3[2] - p1[2]) * mz > 0:
            mx, my, mz = -mx, -my, -mz
        ax, ay, az = p1[0] - x0, p1[1] - x1, p1[2] - x2
        bx, by, bz = p2[0] - x0, p2[1] - x1, p2[2] - x2
        R1, R2 = math.sqrt(ax * ax + ay * ay + az * az), math.sqrt(bx * bx + by * by + bz * bz)
        I = _log_edge(R1, ax * ex + ay * ey + az * ez, R2, bx * ex + by * ey + bz * ez)
        gx -= mx * I
        gy -= my * I
        gz -= mz * I
    if pv:
        return gx, gy, gz
    ax, ay, az = a[0] - x0, a[1] - x1, a[2] - x2
    bx, by, bz = b[0] - x0, b[1] - x1, b[2] - x2
    cx, cy, cz = c[0] - x0, c[1] - x1, c[2] - x2
    la, lb, lc = math.sqrt(ax * ax + ay * ay + az * az), math.sqrt(bx * bx + by * by + bz * bz), math.sqrt(cx * cx + cy * cy + cz * cz)
    num = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
    den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (ax * cx + ay * cy + az * cz) * lb + (bx * cx + by * cy + bz * cz) * la
    om = 2.0 * math.atan2(num, den)
    return gx + nx * om, gy + ny * om, gz + nz * om


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _gradient_pairs(x, a, b, c, pv):
    g = np.empty((len(x), 3))
    for k in nb.prange(len(x)):
        g[k, 0], g[k, 1], g[k, 2] = gradient_one(x[k, 0], x[k, 1], x[k, 2], a[k], b[k], c[k], pv[k])
    return g


def potential_gradient(x, a, b, c, on_triangle=None):
    """grad_x int_T dS' / |x - r'| for triangles with corners a, b, c (k, 3) at the points x (k, 3), paired.

        grad = - sum_edges m_e I_e(x) - n sign(h) Omega(x),

    I_e = int_e dl / R, m_e the outward normal of the edge in the triangle's plane, n the triangle's normal,
    Omega the solid angle the triangle subtends at x (signed with the side x is on). ``on_triangle`` (k,) bool:
    the principal value for points on the triangle itself, where the normal part jumps by 4 pi between the two
    faces and its mean, zero, is taken. The magnetic field of a uniform sheet current K on the triangle is
    B = -(mu0 / 4 pi) K x grad. Ported from ``striation/bsnear.py`` of the research code (there checked
    against brute-force quadrature to 1e-8). Compiled and parallel over the pairs since 0.64.0 (one closed form
    per pair, ``gradient_one``); until then numpy on whole arrays, 3 to 50 times slower and with temporaries of
    many times the result."""
    x, a, b, c = (np.ascontiguousarray(v, float) for v in (x, a, b, c))
    pv = np.zeros(len(x), np.bool_) if on_triangle is None else np.ascontiguousarray(on_triangle, np.bool_)
    return _gradient_pairs(x, a, b, c, pv)


def potential_gradient_numpy(x, a, b, c, on_triangle=None):
    """``potential_gradient`` as it was until 0.63.0, on whole arrays: the reference the compiled one is tested
    against."""
    x, a, b, c = (np.asarray(v, float) for v in (x, a, b, c))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    g = np.zeros_like(a)
    for p1, p2, p3 in ((a, b, c), (b, c, a), (c, a, b)):
        e = p2 - p1
        eh = e / np.linalg.norm(e, axis=1)[:, None]
        m = np.cross(eh, n)
        m[np.einsum("ij,ij->i", p3 - p1, m) > 0] *= -1.0
        r1, r2 = p1 - x, p2 - x
        R1, R2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
        s1, s2 = np.einsum("ij,ij->i", r1, eh), np.einsum("ij,ij->i", r2, eh)
        with np.errstate(divide="ignore", invalid="ignore"):
            I = np.where(s1 > 0, np.log((R2 + s2) / (R1 + s1)), np.log((R1 - s1) / np.maximum(R2 - s2, 1e-300)))
        g -= m * np.nan_to_num(I)[:, None]
    ra, rb, rc = a - x, b - x, c - x
    la, lb, lc = (np.linalg.norm(r, axis=1) for r in (ra, rb, rc))
    num = np.einsum("ij,ij->i", ra, np.cross(rb, rc))
    den = la * lb * lc + np.einsum("ij,ij->i", ra, rb) * lc + np.einsum("ij,ij->i", ra, rc) * lb + np.einsum("ij,ij->i", rb, rc) * la
    Om = 2.0 * np.arctan2(num, den)
    if on_triangle is not None:
        Om = np.where(on_triangle, 0.0, Om)
    return g + n * Om[:, None]
