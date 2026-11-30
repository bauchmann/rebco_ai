"""The 2D model's kernels as compiled entry functions, and an H-matrix that compresses them with a compiled ACA and
holds ALL image terms in one matrix: what ``em2d.compressed`` builds ``M``, ``Bxo`` and ``Byo`` from.

    P[e, f]   = sum_m sg_m int_e int_{g_m f} G              G: the log kernel (Cartesian) or the ring kernel (axi)
    B_c[i, f] = sum_m sg_m (component c of the field of g_m f at the centre of element i)

Why. The Python ACA of ``linalg.hmat.KernelHMatrix`` asks a numpy kernel for one row or one column at a time: on
the 14 T block coil at 15 200 unknowns that was 234 572 calls of ``log2d.field_matrix`` for the field operators
alone, and a set-up longer than the run (runtime audit R10, 2026-11-30). Here an entry is a compiled function of
one pair, the ACA is a compiled loop over them, and the blocks are compressed in threads (it releases the
interpreter lock), as ``linalg.hmat_point`` does in 3D.

One matrix for all images. Before, there was one H-matrix per image term (4 for a quarter model, for each of M,
Bxo and Byo: 12 products per Jacobian product), each with its own tree of the mirrored sources. Here a block (s, t)
is admissible if s is far from the image of t under EVERY map (``block_partition_images``): the image of a near
pair can be far and the image of a far pair near, and both cases are now one test. The admissible blocks are
compressed as the sum over the images, which is as smooth as each term on a block far from every image. A sum
over a set of images closed under inversion with equal weights (mirrors, sectors) is symmetric: M is then stored
halved, image terms included.

The near part of M (``near_csr``) changes with it: it holds, on every pair of clusters near under ANY image, the
whole sum over the images. That is the exact M on those entries; before, it was the identity term's near field
plus each image term's own (a pair near only in an image lost its direct term). The diagonal is exact now.

The entries are the dense path's own formulas, compiled term by term: ``log2d.seg_seg_pair`` (closed form) and
the scalar twins of ``log2d.seg_field``, ``log2d.seg_potential``, ``ring.m_ring``, ``ring.ring_b``,
``ring.seg_seg_axi``, ``ring.seg_field_axi`` with the graded Gauss orders of ``ring.potential_matrix_axi`` and
``ring.field_matrix_axi``. Equal to them to 1e-13 of the largest entry (``tests/unit/test_em2d_hmat2d.py``), with
one deliberate difference: the log kernel's DISTANT pairs (beyond 2 lengths) are integrated by graded Gauss, not by
the closed form, whose antiderivatives are (d/L)^2 larger than the entry and leave a noise floor of (d/L)^2 eps
(2e-12 at 100 lengths, 3e-10 at 1000). One matrix per image term never saw it; the sum over odd images, smaller
than its terms, lifted it to the ACA tolerance (a 64 x 64 block at rank 37 instead of 9 at tol 1e-10). This is the
trap of the ring kernel's singular split again, in the Cartesian kernel. Kept from ``kernels.ring``, because each
was found the hard way (its module text):
  * k'^2 from the differences, never 1 - k^2; the power series of ``m_ring`` and ``ring_b`` below k^2 = 0.2;
  * the singular split of the ring kernel (and the line-current split of its field) switched OFF away from the
    pair: left on, it puts a noise floor under the distant entries that no ACA can get below (an out-of-memory
    kill in the research code);
  * the SECOND subtraction of the ring field on the diagonal (the frozen a_bar log), without which Gauss converges
    at first order there.
The complete elliptic integrals are computed by the arithmetic-geometric mean (from k'^2, so that touching rings
keep their digits), where ``ring`` calls scipy's: the entries differ by rounding, 1e-15 to 1e-14 relative.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

from ..kernels import log2d, ring
from ..linalg.hmat import KernelHMatrix, cluster_tree, far_factors
from ..linalg.threads import resolve as resolve_threads

TWO_PI = 2.0 * np.pi
P_CART, B_CART, P_AXI, B_AXI = 0, 1, 2, 3

# Gauss-Legendre rules on [0, 1], n = 1 .. 25: GX[n, :n], GW[n, :n] (the nodes and weights of ``ring._gauss``)
_NG = 26
GX = np.zeros((_NG, _NG))
GW = np.zeros((_NG, _NG))
for _n in range(1, _NG):
    _x, _w = np.polynomial.legendre.leggauss(_n)
    GX[_n, :_n], GW[_n, :_n] = 0.5 * (_x + 1.0), 0.5 * _w
_C_SERIES = np.array(ring._C_SERIES)
_G_SERIES = np.array(ring._G_SERIES)
_ORD_HI = np.array([h for h, _ in ring._ORDER_BY_DISTANCE])
_ORD_N = np.array([n for _, n in ring._ORDER_BY_DISTANCE], np.int64)


# ------------------------------------------------------------------------------------------------- Cartesian, one pair
@nb.njit(cache=True, nogil=True)
def seg_field_pair(px, py, x1, y1, x2, y2):
    """``log2d.seg_field`` for one point and one segment: (Bx, By) per unit current density, mu0 = 1."""
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    if abs(v) <= 1e-12 * L:
        v = 0.0
    r1 = u * u + v * v
    r2 = (u - L) * (u - L) + v * v
    lg = np.log(r1 / r2) if (r1 > 0.0 and r2 > 0.0) else 0.0
    th = (np.arctan(u / v) - np.arctan((u - L) / v)) if v != 0.0 else 0.0
    dPu = -lg / (4.0 * np.pi)
    dPv = -th / TWO_PI
    gx = dPu * tx + dPv * nx
    gy = dPu * ty + dPv * ny
    return gy, -gx


@nb.njit(cache=True, nogil=True)
def _Fw(w, v):
    r2 = w * w + v * v
    lg = np.log(r2) if r2 > 0.0 else 0.0
    at = np.arctan(w / v) if v != 0.0 else 0.0
    return w * lg - 2.0 * w + 2.0 * v * at


@nb.njit(cache=True, nogil=True)
def seg_potential_pair(px, py, x1, y1, x2, y2):
    """``log2d.seg_potential`` for one point and one segment."""
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    return -(_Fw(u, v) - _Fw(u - L, v)) / (4.0 * np.pi)


@nb.njit(cache=True, nogil=True)
def _gauss_log_pair(e0, e1, e2, e3, f0, f1, f2, f3, n):
    acc = 0.0
    for a in range(n):
        ui, wi = GX[n, a], GW[n, a]
        pz = e0 + ui * (e2 - e0)
        pr = e1 + ui * (e3 - e1)
        for b in range(n):
            vj, wj = GX[n, b], GW[n, b]
            acc += (wi * wj) * np.log(np.hypot(pz - (f0 + vj * (f2 - f0)), pr - (f1 + vj * (f3 - f1))))
    return -acc / TWO_PI * np.hypot(e2 - e0, e3 - e1) * np.hypot(f2 - f0, f3 - f1)


# ------------------------------------------------------------------------------------------------- ring kernel, one pair
@nb.njit(cache=True, nogil=True)
def ellip_ke(p):
    """(K, E) of the parameter m = 1 - p, from p = k'^2 (``scipy.special.ellipkm1(p)``, ``ellipe(1 - p)``), by the
    arithmetic-geometric mean. Taking p and not m keeps the digits of touching rings (p -> 0, K -> inf)."""
    a = 1.0
    b = np.sqrt(p)
    m = 1.0 - p
    s = 0.5 * m  # sum 2^(n-1) c_n^2, c_0^2 = m
    pw = 0.5
    for _ in range(40):
        c = 0.5 * (a - b)
        if abs(c) <= 1e-17 * a:
            break
        an = 0.5 * (a + b)
        b = np.sqrt(a * b)
        a = an
        pw *= 2.0
        s += pw * c * c
    K = np.pi / (2.0 * a)
    return K, K * (1.0 - s)


@nb.njit(cache=True, nogil=True)
def _horner(coef, x):
    f = coef[-1]
    for q in range(len(coef) - 2, -1, -1):
        f = f * x + coef[q]
    return f


@nb.njit(cache=True, nogil=True)
def m_ring_pair(a1, a2, dz):
    """``ring.m_ring`` for one pair of filaments."""
    if not (a1 > 0.0 and a2 > 0.0):
        return 0.0
    den = (a1 + a2) ** 2 + dz * dz
    k2 = 4.0 * a1 * a2 / den
    if k2 >= ring._K2_SERIES:
        k = np.sqrt(k2)
        kp2 = ((a1 - a2) ** 2 + dz * dz) / den
        K, E = ellip_ke(kp2)
        return np.sqrt(a1 * a2) * ((2.0 / k - k) * K - (2.0 / k) * E)
    return np.sqrt(a1 * a2) * (np.pi / 16.0) * k2 * np.sqrt(k2) * _horner(_C_SERIES, k2)


@nb.njit(cache=True, nogil=True)
def ring_b_pair(a, za, pr, pz):
    """``ring.ring_b`` at one point: (Bz, Br) / mu0 of a unit-current ring of radius a at z = za."""
    dz = pz - za
    den = (a + pr) ** 2 + dz * dz
    if pr <= 0.0:
        if den > 0.0:
            return a * a / (2.0 * (a * a + dz * dz) ** 1.5), 0.0
        return 0.0, 0.0
    k2 = 4.0 * a * pr / den
    if k2 >= ring._K2_SERIES:
        d2 = (a - pr) ** 2 + dz * dz
        K, E = ellip_ke(d2 / den)
        sden = np.sqrt(den)
        return (K + (a * a - pr * pr - dz * dz) / d2 * E) / (TWO_PI * sden), dz / (pr * TWO_PI * sden) * (-K + (a * a + pr * pr + dz * dz) / d2 * E)
    k3 = k2 * np.sqrt(k2)
    F, G = _horner(_C_SERIES, k2), _horner(_G_SERIES, k2)
    Br = (3.0 / 32.0) * np.sqrt(a / pr) * (dz / den) * k3 * G
    Bz = np.sqrt(a * pr) * k3 / (32.0 * pr) * (F / (2.0 * pr) + 1.5 * G * (1.0 / pr - 2.0 * (a + pr) / den))
    return Bz, Br


@nb.njit(cache=True, nogil=True)
def _seg_point_dist(pz, pr, f0, f1, f2, f3):
    dz = f2 - f0
    dr = f3 - f1
    L2 = dz * dz + dr * dr
    s = ((pz - f0) * dz + (pr - f1) * dr) / L2 if L2 > 0.0 else 0.0
    s = min(max(s, 0.0), 1.0)
    return np.hypot(pz - (f0 + s * dz), pr - (f1 + s * dr))


@nb.njit(cache=True, nogil=True)
def _dmin_seg(e0, e1, e2, e3, f0, f1, f2, f3):
    return min(min(_seg_point_dist(e0, e1, f0, f1, f2, f3), _seg_point_dist(e2, e3, f0, f1, f2, f3)),
               min(_seg_point_dist(f0, f1, e0, e1, e2, e3), _seg_point_dist(f2, f3, e0, e1, e2, e3)))  # fmt: skip


@nb.njit(cache=True, nogil=True)
def seg_seg_axi_pair(e0, e1, e2, e3, f0, f1, f2, f3, order, near_fac):
    """``ring.seg_seg_axi`` for one pair: singular split near (order nodes on e, order + 1 on f), plain Gauss far."""
    Le = np.hypot(e2 - e0, e3 - e1)
    Lf = np.hypot(f2 - f0, f3 - f1)
    near = _dmin_seg(e0, e1, e2, e3, f0, f1, f2, f3) <= near_fac * max(Le, Lf)
    abar = np.sqrt(0.5 * (e1 + e3) * 0.5 * (f1 + f3)) if near else 0.0
    sing = TWO_PI * abar * log2d.seg_seg_pair(e0, e1, e2, e3, f0, f1, f2, f3) if near else 0.0
    rem = 0.0
    for a in range(order):
        ui, wi = GX[order, a], GW[order, a]
        pz = e0 + ui * (e2 - e0)
        pr = e1 + ui * (e3 - e1)
        for b in range(order + 1):
            vj, wj = GX[order + 1, b], GW[order + 1, b]
            qz = f0 + vj * (f2 - f0)
            qr = f1 + vj * (f3 - f1)
            t = m_ring_pair(pr, qr, pz - qz)
            if near:
                d = np.hypot(pz - qz, pr - qr)
                g = -np.log(d) / TWO_PI if d > 0.0 else 0.0
                t -= TWO_PI * abar * g
            rem += wi * wj * t
    return sing + rem * Le * Lf


@nb.njit(cache=True, nogil=True)
def _gauss_pair(e0, e1, e2, e3, f0, f1, f2, f3, n):
    acc = 0.0
    for a in range(n):
        ui, wi = GX[n, a], GW[n, a]
        pz = e0 + ui * (e2 - e0)
        pr = e1 + ui * (e3 - e1)
        for b in range(n):
            vj, wj = GX[n, b], GW[n, b]
            acc += (wi * wj) * m_ring_pair(pr, f1 + vj * (f3 - f1), pz - (f0 + vj * (f2 - f0)))
    return acc * np.hypot(e2 - e0, e3 - e1) * np.hypot(f2 - f0, f3 - f1)


@nb.njit(cache=True, nogil=True)
def _graded_n(q, order):
    for c in range(len(_ORD_HI)):
        if q <= _ORD_HI[c]:
            return min(order, _ORD_N[c])
    return min(order, _ORD_N[-1])


@nb.njit(cache=True, nogil=True)
def p_cart_pair(e0, e1, e2, e3, f0, f1, f2, f3, graded, near_fac):
    """An entry of ``log2d.potential_matrix``: the closed form (``log2d.seg_seg_pair``) for pairs within ``near_fac``
    lengths of each other; graded Gauss beyond (``graded``). The closed form is a difference of antiderivatives of
    size d^2 ln d for an entry of size L^2 ln d: it loses (d/L)^2 eps, 2e-12 at 100 lengths and 3e-10 at 1000
    (against a 30-point rule), a noise floor that the sum over odd images (smaller than its terms) lifts to the ACA
    tolerance. Gauss at the orders of ``ring._ORDER_BY_DISTANCE`` is within 1e-15 of the 30-point rule from 2.5
    lengths out (PERFORMANCE.md, "Compiled 2D ACA")."""
    if graded:
        Lm = max(np.hypot(e2 - e0, e3 - e1), np.hypot(f2 - f0, f3 - f1))
        q = _dmin_seg(e0, e1, e2, e3, f0, f1, f2, f3) / Lm
        if q > near_fac:
            return _gauss_log_pair(e0, e1, e2, e3, f0, f1, f2, f3, _graded_n(q, 8))
    return log2d.seg_seg_pair(e0, e1, e2, e3, f0, f1, f2, f3)


@nb.njit(cache=True, nogil=True)
def p_axi_pair(e0, e1, e2, e3, f0, f1, f2, f3, order, graded, near_fac):
    """An entry of ``ring.potential_matrix_axi``."""
    if not graded:
        return seg_seg_axi_pair(e0, e1, e2, e3, f0, f1, f2, f3, order, near_fac)
    Le = np.hypot(e2 - e0, e3 - e1)
    Lf = np.hypot(f2 - f0, f3 - f1)
    q = min(_dmin_seg(e0, e1, e2, e3, f0, f1, f2, f3), min(e1, e3) + min(f1, f3)) / max(Le, Lf)
    if q <= near_fac:
        return seg_seg_axi_pair(e0, e1, e2, e3, f0, f1, f2, f3, order, near_fac)
    return _gauss_pair(e0, e1, e2, e3, f0, f1, f2, f3, _graded_n(q, order))


@nb.njit(cache=True, nogil=True)
def seg_field_axi_pair(pz, pr, f0, f1, f2, f3, order, near_fac):
    """``ring.seg_field_axi`` at one point: (Bz, Br) of the band f, with both subtractions near it."""
    bz, br = seg_field_pair(pz, pr, f0, f1, f2, f3)
    Lf = np.hypot(f2 - f0, f3 - f1)
    prs = pr if pr > 0.0 else 1.0
    a0 = np.sqrt(prs * 0.5 * (f1 + f3))
    split = _seg_point_dist(pz, pr, f0, f1, f2, f3) <= near_fac * Lf
    nearp = split and pr > 0.0
    s = 1.0 if split else 0.0
    c = a0 / (2.0 * TWO_PI * prs * prs) if nearp else 0.0
    l8 = np.log(8.0 * a0) - 1.0 if nearp else 0.0
    rz = 0.0
    rr = 0.0
    for b in range(order):
        vj, wj = GX[order, b], GW[order, b]
        qz = f0 + vj * (f2 - f0)
        qr = f1 + vj * (f3 - f1)
        Bz, Br = ring_b_pair(qr, qz, pr, pz)
        if split:
            dz = pz - qz
            dr = pr - qr
            d2 = dz * dz + dr * dr
            inv = 1.0 / d2 / TWO_PI if d2 > 0.0 else 0.0
            Bz -= -dr * inv
            Br -= dz * inv
        if nearp:
            d = np.hypot(pz - qz, pr - qr)
            lg = np.log(d) if d > 0.0 else 0.0
            Bz -= c * (l8 - lg)
        rz += wj * Bz
        rr += wj * Br
    add = c * (l8 * Lf + TWO_PI * seg_potential_pair(pz, pr, f0, f1, f2, f3)) if nearp else 0.0
    return s * bz + rz * Lf + add, (s * br + rr * Lf) if pr > 0.0 else 0.0


@nb.njit(cache=True, nogil=True)
def b_axi_pair(pz, pr, f0, f1, f2, f3, order, graded, near_fac):
    """An entry of ``ring.field_matrix_axi`` (both components)."""
    Lf = np.hypot(f2 - f0, f3 - f1)
    if graded:
        q = min(_seg_point_dist(pz, pr, f0, f1, f2, f3), pr + min(f1, f3)) / Lf
        if q > near_fac:
            n = _graded_n(q, order)
            az = 0.0
            ar = 0.0
            for b in range(n):
                vj, wj = GX[n, b], GW[n, b]
                Bz, Br = ring_b_pair(f1 + vj * (f3 - f1), f0 + vj * (f2 - f0), pr, pz)
                az += wj * Bz
                ar += wj * Br
            return az * Lf, ar * Lf
    return seg_field_axi_pair(pz, pr, f0, f1, f2, f3, order, near_fac)


# ------------------------------------------------------------------------------------------------- an entry, all images
@nb.njit(cache=True, nogil=True)
def entry(kind, R, F, sg, i, j, prm):
    """K[i, j] = sum_m sg[m] k(R[i], F[m, j]). R (N, 4): the row elements (P) or the row points in R[:, :2] (B).
    F (nimg, Nc, 4): the column elements under each image. prm = (component, order, graded, near_fac)."""
    comp, order, graded, near_fac = prm
    r = R[i]
    s = 0.0
    for m in range(len(sg)):
        f = F[m, j]
        if kind == P_CART:
            v = p_cart_pair(r[0], r[1], r[2], r[3], f[0], f[1], f[2], f[3], graded, near_fac)
        elif kind == B_CART:
            bx, by = seg_field_pair(r[0], r[1], f[0], f[1], f[2], f[3])
            v = bx if comp == 0 else by
        elif kind == P_AXI:
            v = p_axi_pair(r[0], r[1], r[2], r[3], f[0], f[1], f[2], f[3], order, graded, near_fac)
        else:
            bz, br = b_axi_pair(r[0], r[1], f[0], f[1], f[2], f[3], order, graded, near_fac)
            v = bz if comp == 0 else br
        s += sg[m] * v
    return s


@nb.njit(cache=True, nogil=True)
def block(kind, R, F, sg, rows, cols, prm):
    """K[rows][:, cols] as a dense array (original indices)."""
    out = np.empty((len(rows), len(cols)))
    for a in range(len(rows)):
        for b in range(len(cols)):
            out[a, b] = entry(kind, R, F, sg, rows[a], cols[b], prm)
    return out


@nb.njit(cache=True, nogil=True)
def aca(kind, R, F, sg, prm, rows, cols, tol, kmax):
    """``linalg.hmat.aca`` compiled, on the entries of ``entry``: (U (m, k), V (n, k), converged). The same pivots,
    the same stopping test, and the same treatment of a dead row (probe columns of the residual, not a stop)."""
    m, n = len(rows), len(cols)
    U = np.zeros((m, kmax))
    V = np.zeros((n, kmax))
    used = np.zeros(m, np.bool_)
    row = np.empty(n)
    col = np.empty(m)
    i = 0
    k = 0
    nprobe = 0
    norm2 = 0.0
    while k < kmax:
        used[i] = True
        for j in range(n):
            s = entry(kind, R, F, sg, rows[i], cols[j], prm)
            for q in range(k):
                s -= U[i, q] * V[j, q]
            row[j] = s
        jm = 0
        am = -1.0
        for j in range(n):
            if abs(row[j]) > am:
                am = abs(row[j])
                jm = j
        if am < 1e-300:  # a dead row: find a live one on probe columns of the residual
            nfree = 0
            for ii in range(m):
                if not used[ii]:
                    nfree += 1
            if nfree == 0:
                return U[:, :k], V[:, :k], True
            npc = min(n, 8)
            pcs = np.empty(npc, np.int64)
            for c in range(npc):
                pcs[c] = (np.int64(np.linspace(0.0, n - 1.0, npc)[c]) + nprobe) % n
            nprobe += 1
            best = -1.0
            bi = -1
            for ii in range(m):
                if used[ii]:
                    continue
                a = 0.0
                for c in range(npc):
                    s = entry(kind, R, F, sg, rows[ii], cols[pcs[c]], prm)
                    for q in range(k):
                        s -= U[ii, q] * V[pcs[c], q]
                    a = max(a, abs(s))
                if a > best:
                    best = a
                    bi = ii
            if best < 1e-300:
                return U[:, :k], V[:, :k], True
            i = bi
            continue
        piv = row[jm]
        for j in range(n):
            V[j, k] = row[j] / piv
        for ii in range(m):
            s = entry(kind, R, F, sg, rows[ii], cols[jm], prm)
            for q in range(k):
                s -= U[ii, q] * V[jm, q]
            col[ii] = s
            U[ii, k] = s
        nu2 = 0.0
        nv2 = 0.0
        for ii in range(m):
            nu2 += col[ii] * col[ii]
        for j in range(n):
            nv2 += V[j, k] * V[j, k]
        cr = 0.0
        for q in range(k):
            a = 0.0
            b = 0.0
            for ii in range(m):
                a += U[ii, q] * col[ii]
            for j in range(n):
                b += V[j, q] * V[j, k]
            cr += a * b
        norm2 += nu2 * nv2 + 2.0 * cr
        k += 1
        if np.sqrt(nu2 * nv2) <= tol * np.sqrt(abs(norm2)):
            return U[:, :k], V[:, :k], True
        am = -1.0
        nxt = -1
        for ii in range(m):
            if not used[ii] and abs(U[ii, k - 1]) > am:
                am = abs(U[ii, k - 1])
                nxt = ii
        if nxt < 0:
            return U[:, :k], V[:, :k], True
        i = nxt
    return U[:, :k], V[:, :k], False


@nb.njit(parallel=True, cache=True)
def _fill(kind, R, F, sg, prm, perm, permc, rs_a, re_a, cs_a, ce_a, off, D):
    for b in nb.prange(len(rs_a)):
        rs, cs = rs_a[b], cs_a[b]
        nn = ce_a[b] - cs
        o = off[b]
        for i in range(rs, re_a[b]):
            for j in range(cs, ce_a[b]):
                D[o + (i - rs) * nn + (j - cs)] = entry(kind, R, F, sg, perm[i], permc[j], prm)


@nb.njit(cache=True)
def _fill_serial(kind, R, F, sg, prm, perm, permc, rs_a, re_a, cs_a, ce_a, off, D):
    for b in range(len(rs_a)):
        rs, cs = rs_a[b], cs_a[b]
        nn = ce_a[b] - cs
        o = off[b]
        for i in range(rs, re_a[b]):
            for j in range(cs, ce_a[b]):
                D[o + (i - rs) * nn + (j - cs)] = entry(kind, R, F, sg, perm[i], permc[j], prm)


# ------------------------------------------------------------------------------------------------- the partition
def _box_images(lo, hi, A):
    """Bounding boxes of the images of the boxes lo..hi (nc, 2) under x -> A x: (nc, 2) each."""
    corners = np.stack([np.column_stack([lo[:, 0], lo[:, 1]]), np.column_stack([lo[:, 0], hi[:, 1]]),
                        np.column_stack([hi[:, 0], lo[:, 1]]), np.column_stack([hi[:, 0], hi[:, 1]])], axis=1)  # fmt: skip
    Y = corners @ np.asarray(A, float).T
    return Y.min(axis=1), Y.max(axis=1)


def block_partition_images(lo, hi, kids, maps, eta=1.5):
    """(admissible, inadmissible) pairs of nodes of one tree, (s, t) admissible if min(diam_s, diam_t) <= eta x the
    distance from the box of s to the box of the image of t, for EVERY map A (2 x 2) in ``maps``."""
    diam = np.linalg.norm(hi - lo, axis=1)
    ib = [_box_images(lo, hi, A) for A in maps]
    ilo, ihi = np.stack([b[0] for b in ib], axis=1), np.stack([b[1] for b in ib], axis=1)  # (nc, nimg, 2)
    lr, dn, stack = [], [], [(0, 0)]
    while stack:
        s, t = stack.pop()
        gap = np.maximum(0.0, np.maximum(lo[s][None, :] - ihi[t], ilo[t] - hi[s][None, :]))
        dist = float(np.min(np.linalg.norm(gap, axis=1)))
        if dist > 0 and min(diam[s], diam[t]) <= eta * dist:
            lr.append((s, t))
            continue
        (ls, rs_), (lt, rt) = kids[s], kids[t]
        if ls < 0 and lt < 0:
            dn.append((s, t))
        elif ls < 0:
            stack += [(s, lt), (s, rt)]
        elif lt < 0:
            stack += [(ls, t), (rs_, t)]
        else:
            stack += [(ls, lt), (ls, rt), (rs_, lt), (rs_, rt)]
    return lr, dn


def closed_under_inversion(maps, signs):
    """Whether every map's inverse is among the maps with the same sign: then the sum over the images of a
    symmetric kernel is symmetric."""
    for A, s in zip(maps, signs, strict=True):
        Ai = np.linalg.inv(A)
        if not any(np.allclose(B, Ai, atol=1e-12) and t == s for B, t in zip(maps, signs, strict=True)):
            return False
    return True


class HMatrix2D(KernelHMatrix):
    """An H-matrix of one of the 2D model's kernels, all image terms in one matrix, compressed by compiled code.

    kind     P_CART, B_CART, P_AXI or B_AXI
    X        (N, 2) cluster points of the rows and of the columns (the element centres: one tree for both)
    R        (N, 4) the row elements (P), or the row points in R[:, :2] (B)
    F        (nimg, N, 4) the column elements under each image
    sg       (nimg,) the image signs
    maps     (nimg, 2, 2) the images as linear maps of the plane, for the admissibility (centres, not sub-points)
    comp     the field component (B kinds: 0 = x or z, 1 = y or r)
    order, graded, near_fac   the ring kernel's quadrature (axi kinds; ``em2d.model.Axisymmetric``)
    sym      store half and apply the transpose: only for a P kind with an image set closed under inversion with
             equal signs; refused silently (stored whole) if the partition is not symmetric

    The storage and the product are ``KernelHMatrix``'s, and so are ``near_csr``, ``apply`` and ``to_dense``. The
    rules on unconverged, unprofitable and vanishing blocks are its rules too."""

    def __init__(self, kind, X, R, F, sg, maps, comp=0, order=12, graded=True, near_fac=2.0, leaf=64, eta=1.5, tol=1e-7, kmax=96,
                 sym=False, dense_max=None, threads=None, far_dtype="float64", verbose=False):  # fmt: skip
        t0 = time.time()
        dense_max = 16 * leaf * leaf if dense_max is None else int(dense_max)
        X = np.asarray(X, float)
        N = len(X)
        R = np.ascontiguousarray(R, float)
        F = np.ascontiguousarray(F, float)
        sg = np.ascontiguousarray(sg, float)
        prm = (int(comp), int(order), bool(graded), float(near_fac))
        self.kind, self.n_images = int(kind), len(sg)
        perm, st, en, lo, hi, kids = cluster_tree(X, leaf)
        self.perm, self.iperm, self.N = perm, np.argsort(perm), N
        self.permc, self.ipermc, self.Nc = perm, self.iperm, N
        lr, dn = block_partition_images(lo, hi, kids, np.asarray(maps, float), eta)
        if sym and (set(lr) != {(t, s) for s, t in lr} or set(dn) != {(t, s) for s, t in dn}):
            sym = False  # the boxes of rotated images need not mirror exactly: store everything
        if sym:
            lr = [(s, t) for s, t in lr if s < t]
            dn = [(s, t) for s, t in dn if s <= t]
        self.sym = bool(sym)
        self.threads = resolve_threads(threads)
        args = (self.kind, R, F, sg, prm)

        def compress(b):
            s, t = lr[b]
            rows, cols = perm[st[s] : en[s]], perm[st[t] : en[t]]
            km = min(kmax, len(rows), len(cols))
            if km <= 0:
                return None, None, True
            U, V, conv = aca(*args, rows, cols, tol, km)
            # copies: U[:, :k] is a view of the (m, kmax) work array, and every block's would be held until all are
            # done (1.1 GB more at the peak on the block coil at 15 200 unknowns, kmax 96 against ranks of ~10)
            return np.ascontiguousarray(U), np.ascontiguousarray(V), conv

        res = [None] * len(lr)
        order_ = sorted(range(len(lr)), key=lambda b: -(en[lr[b][0]] - st[lr[b][0]]) * (en[lr[b][1]] - st[lr[b][1]]))
        if self.threads > 1 and len(lr) > 8:
            aca(*args, perm[:1], perm[:1], tol, 1)  # compile before the threads start
            with ThreadPoolExecutor(self.threads) as ex:
                for b, r in zip(order_, ex.map(compress, order_), strict=True):
                    res[b] = r
        else:
            for b in order_:
                res[b] = compress(b)
        Ul, Vl, meta, extra = [], [], [], []
        uo = vo = 0
        self.n_unconverged = self.n_zero = 0
        for (s, t), (U, V, conv) in zip(lr, res, strict=True):
            m, n = en[s] - st[s], en[t] - st[t]
            k = 0 if U is None else U.shape[1]
            if conv and k == 0:  # the kernel vanishes on this block
                self.n_zero += 1
                continue
            if not conv or k * (m + n) >= m * n:
                if m * n > dense_max:
                    raise RuntimeError(
                        f"admissible block {m} x {n} did not compress (rank {k}, tol {tol:g}, {'kmax reached' if not conv else 'rank too high'}) "
                        f"and is too large to store densely ({m * n * 8 / 1e6:.0f} MB > dense_max {dense_max * 8 / 1e6:.0f} MB). Check the "
                        "kernel's far-field accuracy (a noise floor above tol cannot be compressed) and the admissibility (eta), or raise "
                        "kmax, tol or dense_max."
                    )
                self.n_unconverged += not conv
                extra.append((s, t))
                continue
            Ul.append(np.ascontiguousarray(U).ravel())
            Vl.append(np.ascontiguousarray(V).ravel())
            meta.append((st[s], en[s], st[t], en[t], k, uo, vo, sym and s != t))
            uo += m * k
            vo += n * k
        meta = np.array(meta, dtype=np.int64).reshape(-1, 8)
        self.lr = [np.ascontiguousarray(meta[:, i]) for i in range(7)]
        self.lr_tr = np.ascontiguousarray(meta[:, 7].astype(np.bool_))
        self.Uf, self.Vf = far_factors(Ul, Vl, far_dtype)
        self.far_dtype = str(self.Uf.dtype)
        dn = dn + extra
        dm = np.array([(st[s], en[s], st[t], en[t]) for s, t in dn], dtype=np.int64).reshape(-1, 4)
        sizes = (dm[:, 1] - dm[:, 0]) * (dm[:, 3] - dm[:, 2])
        off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(dm) else np.zeros(0, np.int64)
        self.Df = np.empty(int(sizes.sum()))
        if len(dm):
            fill = _fill if self.threads > 1 else _fill_serial
            fill(*args, perm, perm, dm[:, 0].copy(), dm[:, 1].copy(), dm[:, 2].copy(), dm[:, 3].copy(), off, self.Df)
        self.dn = [np.ascontiguousarray(dm[:, i]) for i in range(4)] + [off]
        self.dn_tr = np.ascontiguousarray(np.array([sym and s != t for s, t in dn], np.bool_))
        self.nlr, self.ndn = len(meta), len(dm)
        self.ranks = meta[:, 4] if len(meta) else np.zeros(0, np.int64)
        self.kmax = int(self.ranks.max()) if len(self.ranks) else 0
        self.storage = len(self.Uf) + len(self.Vf)
        self.dense_entries = len(self.Df)
        self.nbytes = self.Uf.nbytes + self.Vf.nbytes + self.Df.nbytes
        self.t_setup = time.time() - t0
        if verbose:
            print(f"  HMatrix2D (kind {self.kind}, {self.n_images} images): N = {N}, {self.nlr} low-rank blocks (mean rank "
                  f"{self.ranks.mean() if self.nlr else 0:.1f}, max {self.kmax}), {self.ndn} near; {self.nbytes / 1e6:.1f} MB against "
                  f"{N * N * 8 / 1e6:.0f} MB dense; sym = {self.sym}; {self.n_unconverged} blocks at kmax; setup {self.t_setup:.1f} s", flush=True)  # fmt: skip
