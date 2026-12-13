"""The field and potential of 2D sheet currents (and of the Cartesian iron's boundary layers) at points, as a
compiled parallel direct sum: no matrix of size points x elements is formed.

These are the matrix-free twins of ``log2d.field_matrix`` / ``log2d.potential_points`` (Cartesian) and of
``ring.field_matrix_axi`` / ``ring.psi_points_axi`` (axisymmetric), with the same closed forms, the same Gauss
rules, the same graded orders and the same near-field splits, written per pair and summed over the elements
inside a ``prange`` over the points. They agree with the matrix product to rounding (``tests/unit/
test_pointsum2d.py``). The matrices are still what an operator that is applied many times wants; these are for
evaluating a state at many points once: field maps, fields at points.

Several states at once: K is (elements, columns) and each pair's kernel is evaluated once for all columns.

The axisymmetric kernels need the complete elliptic integrals inside compiled code, where scipy is not
available: K and E come from the arithmetic-geometric mean (``ellip_ke``), good to a few ulps against scipy's
``ellipkm1`` / ``ellipe`` over the range the ring field uses them in (k^2 >= 0.2; the series branch below it is
the one of ``ring``). The two subtractions of the ring field near a band, and the switching OFF of both away
from it, are carried over exactly (``ring`` module text and the parent CLAUDE.md: a split left on in the far
field puts a noise floor under the result; the second subtraction is what makes Gauss converge on the band).

Every function is compiled with ``error_model="numpy"``: a division by zero gives inf or NaN, as in numpy. With
numba's default (Python) model it raises, and an exception raised inside a ``prange`` was lost: the row of that
point came back as zeros, silently (a point exactly on a Gauss node of a band, found by the unit tests).

Threads: numba's (``NUMBA_NUM_THREADS``, or ``numba.set_num_threads``). One parallel loop per call, so the
dispatch cost that makes small H-matrix products slower on more threads does not arise here.
"""

import numba as nb
import numpy as np

from . import log2d, ring

TWO_PI = 2.0 * np.pi
_NEAR_CHUNK = 100_000  # near pairs of the axisymmetric iron's double layer evaluated at a time
FOUR_PI = 4.0 * np.pi
__all__ = ["axi_field", "cart_field", "ellip_ke", "iron_axi_field", "iron_axi_psi", "iron_cart_field"]

_CS = np.array(ring._C_SERIES)
_GS = np.array(ring._G_SERIES)
_K2S = ring._K2_SERIES
_ORD_HI = np.array([h for h, _ in ring._ORDER_BY_DISTANCE])
_ORD_N = np.array([n for _, n in ring._ORDER_BY_DISTANCE], np.int64)


def _gauss_tables(nmax):
    """GX[n, :n], GW[n, :n]: the n-point Gauss rule on [0, 1], n = 1 ... nmax (``ring._gauss``)."""
    GX, GW = np.zeros((nmax + 1, nmax)), np.zeros((nmax + 1, nmax))
    for n in range(1, nmax + 1):
        x, w = ring._gauss(n)
        GX[n, :n], GW[n, :n] = x, w
    return GX, GW


# ------------------------------------------------------------------------------------------- Cartesian, one pair
@nb.njit(cache=True, inline="always", error_model="numpy")
def _subtended(u, v, L):
    """atan(u / v) - atan((u - L) / v), the angle the segment subtends, as one atan2: equal to the difference
    of the two arctangents, without its cancellation far from the segment."""
    return np.arctan2(L * v, v * v + u * (u - L)) if v != 0.0 else 0.0


@nb.njit(cache=True, error_model="numpy")
def _seg_bA(px, py, x1, y1, x2, y2, want_b, want_a):
    """(Bx, By, A) per unit density and mu0 of a segment at p: ``log2d.seg_field`` and ``log2d.seg_potential``
    (the side average on the segment's own line as there). The two arctangents of each are one ``_subtended``;
    in the potential, _F(u, v) - _F(u - L, v) is written out."""
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    bx = by = a = 0.0
    th = 0.0
    vf = 0.0 if abs(v) <= 1e-12 * L else v
    if want_b:
        r1 = u * u + vf * vf
        r2 = (u - L) * (u - L) + vf * vf
        lg = np.log(r1 / r2) if (r1 > 0.0 and r2 > 0.0) else 0.0
        th = _subtended(u, vf, L)
        dPu = -lg / FOUR_PI
        dPv = -th / TWO_PI
        bx = dPu * ty + dPv * ny
        by = -(dPu * tx + dPv * nx)
    if want_a:
        r1 = u * u + v * v
        r2 = (u - L) * (u - L) + v * v
        l1 = np.log(r1) if r1 > 0.0 else 0.0
        l2 = np.log(r2) if r2 > 0.0 else 0.0
        tha = th if (want_b and vf == v) else _subtended(u, v, L)
        a = -(u * l1 - (u - L) * l2 - 2.0 * L + 2.0 * v * tha) / FOUR_PI
    return bx, by, a


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _cart_sum(px, py, S, sg, K, want_b, want_a, Bx, By, A):
    nim, ne, nf = S.shape[0], S.shape[1], K.shape[1]
    for i in nb.prange(len(px)):
        bx = np.zeros(nf)
        by = np.zeros(nf)
        aa = np.zeros(nf)
        for m in range(nim):
            s = sg[m]
            for e in range(ne):
                gx, gy, ga = _seg_bA(px[i], py[i], S[m, e, 0], S[m, e, 1], S[m, e, 2], S[m, e, 3], want_b, want_a)
                for k in range(nf):
                    c = s * K[e, k]
                    bx[k] += c * gx
                    by[k] += c * gy
                    aa[k] += c * ga
        for k in range(nf):
            Bx[i, k] = bx[k]
            By[i, k] = by[k]
            A[i, k] = aa[k]


def _columns(K, ne):
    K = np.asarray(K, float)
    one = K.ndim == 1
    return np.ascontiguousarray(K.reshape(ne, -1)), one


def cart_field(px, py, F, K, images=None, field=True, potential=False):
    """(Bx, By, A) per unit mu0 at the points of the segments F (N, 4) carrying the densities K ((N,) or
    (N, columns)), with the images: ``log2d.field_matrix(px, py, F, images) @ K`` and
    ``log2d.potential_points(...) @ K`` without the matrices. What is not asked for is returned as zeros."""
    images = log2d.NO_IMAGES if images is None else images
    F = np.asarray(F, float).reshape(-1, 4)
    px, py = np.ascontiguousarray(px, float).ravel(), np.ascontiguousarray(py, float).ravel()
    K, one = _columns(K, len(F))
    terms = list(images.images_of(F))
    S = np.ascontiguousarray(np.stack([np.column_stack(t[:4]) for t in terms]).reshape(len(terms), len(F), 4))
    sg = np.array([t[4] for t in terms], float)
    n, nf = len(px), K.shape[1]
    Bx, By, A = np.zeros((n, nf)), np.zeros((n, nf)), np.zeros((n, nf))
    if n and len(F):
        _cart_sum(px, py, S, sg, K, bool(field), bool(potential), Bx, By, A)
    return (Bx[:, 0], By[:, 0], A[:, 0]) if one else (Bx, By, A)


# ------------------------------------------------------------------------------------ the Cartesian iron's layers
@nb.njit(cache=True, error_model="numpy")
def _dl_scalar(px, py, x1, y1, x2, y2, nx, ny):
    """``log2d.dl_linear`` at one point: D1, D2 and their gradients (D1x, D1y, D2x, D2y), term by term."""
    L = np.hypot(x2 - x1, y2 - y1)
    tx, ty = (x2 - x1) / L, (y2 - y1) / L
    u = (px - x1) * tx + (py - y1) * ty
    v = (px - x1) * nx + (py - y1) * ny
    if abs(v) <= 1e-12 * L:
        v = 0.0
    r1 = u * u + v * v
    r2 = (L - u) ** 2 + v * v
    th = _subtended(u, v, L)
    lam = 0.5 * np.log((r2 if r2 > 0.0 else 1.0) / (r1 if r1 > 0.0 else 1.0))
    r1s = r1 if r1 > 0.0 else np.inf
    r2s = r2 if r2 > 0.0 else np.inf
    c = 1.0 / TWO_PI
    I0 = c * th
    I1 = c * (u * th + v * lam) / L
    th_u = -v / r2s + v / r1s
    th_v = -(L - u) / r2s - u / r1s
    lam_u = -(L - u) / r2s - u / r1s
    lam_v = v / r2s - v / r1s
    I0u, I0v = c * th_u, c * th_v
    I1u = c * (th + u * th_u + v * lam_u) / L
    I1v = c * (u * th_v + lam + v * lam_v) / L
    D1u, D1v = I0u - I1u, I0v - I1v
    return I0 - I1, I1, D1u * tx + D1v * nx, D1u * ty + D1v * ny, I1u * tx + I1v * nx, I1u * ty + I1v * ny


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _iron_cart_sum(px, py, S, N, sg, Q, A1, A2, want_b, want_a, Bx, By, A):
    nim, nb_, nf = S.shape[0], S.shape[1], Q.shape[1]
    for i in nb.prange(len(px)):
        bx = np.zeros(nf)
        by = np.zeros(nf)
        aa = np.zeros(nf)
        for m in range(nim):
            s = sg[m]
            for e in range(nb_):
                x1, y1, x2, y2 = S[m, e, 0], S[m, e, 1], S[m, e, 2], S[m, e, 3]
                sx, sy, sa = _seg_bA(px[i], py[i], x1, y1, x2, y2, want_b, want_a)
                D1, D2, D1x, D1y, D2x, D2y = _dl_scalar(px[i], py[i], x1, y1, x2, y2, N[m, e, 0], N[m, e, 1])
                for k in range(nf):
                    q, a1, a2 = s * Q[e, k], s * A1[e, k], s * A2[e, k]
                    # A_r = q S - A_k D_k, and the field of D_k is (dD/dy, -dD/dx)
                    bx[k] += q * sx - a1 * D1y - a2 * D2y
                    by[k] += q * sy + a1 * D1x + a2 * D2x
                    aa[k] += q * sa - a1 * D1 - a2 * D2
        for k in range(nf):
            Bx[i, k] = bx[k]
            By[i, k] = by[k]
            A[i, k] = aa[k]


def iron_cart_field(fe, states, px, py, field=True, potential=False):
    """The Cartesian iron's reaction (Bx, By, A_z) at points in the air, each (n, len(states)), for the iron
    states ``states``: what ``fe._rep_matrices_grad`` and ``fe._rep_values`` give applied to each state, without
    the matrices."""
    m = fe.mesh
    e1, e2 = m.iface[:, 0], m.iface[:, 1]
    S = np.ascontiguousarray(np.stack([np.column_stack([m.p[e1] @ Mi.T, m.p[e2] @ Mi.T]) for Mi, _ in fe._maps]))
    N = np.ascontiguousarray(np.stack([m.n @ Mi.T for Mi, _ in fe._maps]))
    sg = np.array([s for _, s in fe._maps], float)
    Q = np.ascontiguousarray(np.column_stack([np.asarray(st["q"], float) for st in states]))
    Ag = [np.asarray(st["A"], float)[fe.gnodes] for st in states]
    A1 = np.ascontiguousarray(np.column_stack([a[fe.gidx[e1]] for a in Ag]))
    A2 = np.ascontiguousarray(np.column_stack([a[fe.gidx[e2]] for a in Ag]))
    px, py = np.ascontiguousarray(px, float).ravel(), np.ascontiguousarray(py, float).ravel()
    n, nf = len(px), len(states)
    Bx, By, A = np.zeros((n, nf)), np.zeros((n, nf)), np.zeros((n, nf))
    if n:
        _iron_cart_sum(px, py, S, N, sg, Q, A1, A2, bool(field), bool(potential), Bx, By, A)
    return Bx, By, A


# ------------------------------------------------------------------------------------- axisymmetric, one pair
@nb.njit(cache=True, error_model="numpy")
def ellip_ke(kp2):
    """(K, E) for the complementary parameter kp2 = 1 - m, as scipy's ellipkm1(kp2) and ellipe(1 - kp2), by the
    arithmetic-geometric mean: K = pi / (2 AGM(1, sqrt(kp2))), E = K (1 - sum_n 2^(n-1) c_n^2)."""
    a = 1.0
    b = np.sqrt(kp2)
    s = 0.5 * (1.0 - kp2)
    p = 0.5
    for _ in range(60):
        c = 0.5 * (a - b)
        an = 0.5 * (a + b)
        b = np.sqrt(a * b)
        a = an
        p *= 2.0
        s += p * c * c
        if abs(c) <= 1e-9 * a:  # the next c is c^2 / 4a < 3e-19 a: a is the mean to rounding, the sum complete
            break
    K = np.pi / (2.0 * a)
    return K, K * (1.0 - s)


@nb.njit(cache=True, inline="always", error_model="numpy")
def _series(x, CS, GS):
    """F = 2F1(3/2, 3/2; 3; x) and G = 2F1(3/2, 5/2; 3; x) by their Taylor series (``ring._C_SERIES``,
    ``_G_SERIES``), x = k^2 < 0.2. The coefficients are O(1), so the terms past x^N < 1e-18 are dropped (at most
    26, as in ``ring``), and the even and odd parts are summed as four independent chains in x^2, which is what
    lets a scalar loop keep up with numpy's vectorised Horner."""
    N = len(CS)
    if x < 0.19:
        N = min(N, int(-41.5 / np.log(x)) + 2) if x > 0.0 else 1
    y = x * x
    ie = N - 1 if (N - 1) % 2 == 0 else N - 2
    fe, ge = CS[ie], GS[ie]
    for j in range(ie - 2, -1, -2):
        fe = fe * y + CS[j]
        ge = ge * y + GS[j]
    io = N - 1 if (N - 1) % 2 == 1 else N - 2
    fo = go = 0.0
    if io >= 1:
        fo, go = CS[io], GS[io]
        for j in range(io - 2, 0, -2):
            fo = fo * y + CS[j]
            go = go * y + GS[j]
    return fe + x * fo, ge + x * go


@nb.njit(cache=True, error_model="numpy")
def _ring_b(a, za, pr, pz, CS, GS):
    """``ring.ring_b`` at one point: (Bz, Br) per unit mu0 of a unit ring of radius a at z = za."""
    dz = pz - za
    den = (a + pr) ** 2 + dz * dz
    if pr <= 0.0:
        q = a * a + dz * dz if den > 0.0 else 1.0
        return a * a / (2.0 * q**1.5), 0.0
    dens = den if den > 0.0 else 1.0
    k2 = 4.0 * a * pr / dens
    if k2 >= _K2S:
        d2 = (a - pr) ** 2 + dz * dz
        K, E = ellip_ke(d2 / den)
        sden = np.sqrt(den)
        return (K + (a * a - pr * pr - dz * dz) / d2 * E) / (TWO_PI * sden), dz / (pr * TWO_PI * sden) * (-K + (a * a + pr * pr + dz * dz) / d2 * E)
    k3 = k2 * np.sqrt(k2)
    F, G = _series(k2, CS, GS)
    br = (3.0 / 32.0) * np.sqrt(a / pr) * (dz / den) * k3 * G
    bz = np.sqrt(a * pr) * k3 / (32.0 * pr) * (F / (2.0 * pr) + 1.5 * G * (1.0 / pr - 2.0 * (a + pr) / den))
    return bz, br


@nb.njit(cache=True, error_model="numpy")
def _m_ring(a1, a2, dz, CS):
    """``ring.m_ring`` for one pair."""
    if not (a1 > 0.0 and a2 > 0.0):
        return 0.0
    den = (a1 + a2) ** 2 + dz * dz
    k2 = 4.0 * a1 * a2 / den
    if k2 >= _K2S:
        k = np.sqrt(k2)
        K, E = ellip_ke(((a1 - a2) ** 2 + dz * dz) / den)
        return np.sqrt(a1 * a2) * ((2.0 / k - k) * K - (2.0 / k) * E)
    return np.sqrt(a1 * a2) * (np.pi / 16.0) * k2 * np.sqrt(k2) * _series(k2, CS, CS)[0]


@nb.njit(cache=True, inline="always", error_model="numpy")
def _seg_dist(pz, pr, z1, r1, z2, r2):
    dz, dr = z2 - z1, r2 - r1
    L2 = dz * dz + dr * dr
    s = ((pz - z1) * dz + (pr - r1) * dr) / L2 if L2 > 0.0 else 0.0
    s = min(1.0, max(0.0, s))
    return np.hypot(pz - (z1 + s * dz), pr - (r1 + s * dr))


@nb.njit(cache=True, error_model="numpy")
def _band_field(pz, pr, z1, r1, z2, r2, Lf, dist, order, near_fac, GX, GW, CS, GS):
    """``ring.seg_field_axi`` at one point: the line-current split within near_fac band lengths of the band
    (only there), and the second subtraction there off the axis."""
    split = dist <= near_fac * Lf
    near = split and pr > 0.0
    prs = pr if pr > 0.0 else 1.0
    a0 = np.sqrt(prs * 0.5 * (r1 + r2))
    c = a0 / (2.0 * TWO_PI * prs * prs) if near else 0.0
    l8 = np.log(8.0 * a0) - 1.0 if near else 0.0
    rz = rr = 0.0
    for j in range(order):
        vj, wj = GX[order, j], GW[order, j]
        qz = z1 + vj * (z2 - z1)
        qr = r1 + vj * (r2 - r1)
        bz, br = _ring_b(qr, qz, pr, pz, CS, GS)
        if split:
            dz, dr = pz - qz, pr - qr
            d2 = dz * dz + dr * dr
            inv = (1.0 / d2 if d2 > 0.0 else 0.0) / TWO_PI
            bz += dr * inv
            br -= dz * inv
            if near:
                d = np.hypot(dz, dr)
                lg = np.log(d) if d > 0.0 else 0.0
                bz -= c * (l8 - lg)
        rz += wj * bz
        rr += wj * br
    oz, orr = rz * Lf, rr * Lf
    if split:
        sx, sy, sa = _seg_bA(pz, pr, z1, r1, z2, r2, True, near)
        oz += sx
        orr += sy
        if near:
            oz += c * (l8 * Lf + TWO_PI * sa)
    if pr <= 0.0:
        orr = 0.0
    return oz, orr


@nb.njit(cache=True, error_model="numpy")
def _band_psi(pz, pr, z1, r1, z2, r2, Lf, dist, order, near_fac, GX, GW, CS):
    """``ring.seg_psi_axi`` at one point."""
    near = dist <= near_fac * Lf and pr > 0.0
    a0 = np.sqrt(pr * 0.5 * (r1 + r2)) if near else 0.0
    rem = 0.0
    for j in range(order):
        vj, wj = GX[order, j], GW[order, j]
        qz = z1 + vj * (z2 - z1)
        qr = r1 + vj * (r2 - r1)
        t = _m_ring(qr, pr, pz - qz, CS) / TWO_PI
        if near:
            d = np.hypot(pz - qz, pr - qr)
            g = -np.log(d) / TWO_PI if d > 0.0 else 0.0
            t -= a0 * g
        rem += wj * t
    out = rem * Lf
    if near:
        out += a0 * _seg_bA(pz, pr, z1, r1, z2, r2, False, True)[2]
    return out


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _axi_sum(pz, pr, S, sg, K, order, graded, near_fac, want_b, psi_order, GX, GW, CS, GS, OHI, ON, Bz, Br, Psi):
    nim, ne, nf = S.shape[0], S.shape[1], K.shape[1]
    for i in nb.prange(len(pz)):
        bz = np.zeros(nf)
        br = np.zeros(nf)
        ps = np.zeros(nf)
        z, r = pz[i], pr[i]
        for m in range(nim):
            s = sg[m]
            for e in range(ne):
                z1, r1, z2, r2 = S[m, e, 0], S[m, e, 1], S[m, e, 2], S[m, e, 3]
                Lf = np.hypot(z2 - z1, r2 - r1)
                dist = _seg_dist(z, r, z1, r1, z2, r2)
                fz = fr = fp = 0.0
                q = min(dist, r + min(r1, r2)) / Lf  # distance to the band or to its image in the axis, in band lengths
                far = graded and q > near_fac
                n = 0
                if far:
                    n = ON[len(ON) - 1]
                    for t in range(len(OHI)):
                        if q <= OHI[t]:
                            n = ON[t]
                            break
                if want_b:
                    if not far:
                        fz, fr = _band_field(z, r, z1, r1, z2, r2, Lf, dist, order, near_fac, GX, GW, CS, GS)
                    else:
                        nn = min(order, n)
                        for j in range(nn):
                            vj, wj = GX[nn, j], GW[nn, j]
                            gz, gr = _ring_b(r1 + vj * (r2 - r1), z1 + vj * (z2 - z1), r, z, CS, GS)
                            fz += wj * gz
                            fr += wj * gr
                        fz *= Lf
                        fr *= Lf
                if psi_order > 0:
                    if not far:
                        fp = _band_psi(z, r, z1, r1, z2, r2, Lf, dist, psi_order, near_fac, GX, GW, CS)
                    else:
                        nn = min(psi_order, n)
                        for j in range(nn):
                            vj, wj = GX[nn, j], GW[nn, j]
                            fp += wj * _m_ring(r1 + vj * (r2 - r1), r, z - (z1 + vj * (z2 - z1)), CS)
                        fp *= Lf / TWO_PI
                for k in range(nf):
                    c = s * K[e, k]
                    bz[k] += c * fz
                    br[k] += c * fr
                    ps[k] += c * fp
        for k in range(nf):
            Bz[i, k] = bz[k]
            Br[i, k] = br[k]
            Psi[i, k] = ps[k]


def axi_field(pz, pr, F, K, images=None, order=8, graded=True, near_fac=2.0, field=True, psi=False, psi_order=8):
    """(Bz, Br, psi) per unit mu0 at the points (pz, pr) of the bands F (N, 4) carrying K ((N,) or (N, columns)),
    with the mirror about z = 0 if the images have one: ``ring.field_matrix_axi(..., order, graded=graded,
    near_fac=near_fac) @ K`` and ``ring.psi_points_axi(..., order=psi_order) @ K`` without the matrices. What is
    not asked for is returned as zeros.

    graded applies to psi as well, with the same table (``ring._ORDER_BY_DISTANCE``): m is one derivative
    smoother than the field the table was measured on. ``psi_points_axi`` integrates every pair at its order;
    the two agree to 1e-14 relative to the largest value (``tests/unit/test_pointsum2d.py``)."""
    F = np.asarray(F, float).reshape(-1, 4)
    pz, pr = np.ascontiguousarray(pz, float).ravel(), np.ascontiguousarray(pr, float).ravel()
    K, one = _columns(K, len(F))
    terms = ring.axi_terms(images)
    S = np.ascontiguousarray(np.stack([ring._mirror_z(F, sz) for sz, _ in terms]).reshape(len(terms), len(F), 4))
    sg = np.array([g for _, g in terms], float)
    GX, GW = _gauss_tables(max(int(order), int(psi_order), int(_ORD_N.max())))
    n, nf = len(pz), K.shape[1]
    Bz, Br, P = np.zeros((n, nf)), np.zeros((n, nf)), np.zeros((n, nf))
    if n and len(F):
        _axi_sum(pz, pr, S, sg, K, int(order), bool(graded), float(near_fac), bool(field), int(psi_order) if psi else 0,
                 GX, GW, _CS, _GS, _ORD_HI, _ORD_N, Bz, Br, P)  # fmt: skip
    return (Bz[:, 0], Br[:, 0], P[:, 0]) if one else (Bz, Br, P)


# ------------------------------------------------------------------- the iron's reaction, axisymmetric (0.98.0)
@nb.njit(parallel=True, cache=True, error_model="numpy")
def _iron_axi_far(pz, pr, S, N, sg, A1, A2, near_fac, order, GX, GW, CS, GS, Bz, Br, nnear):
    """The double layer's field at the points from every edge that is FAR (further than near_fac edge lengths,
    the point off the axis by more than 1e-6 of that distance): Gauss along the edge of the two shape functions
    times (1 / r_y) d/dn_y of the ring's field, the normal derivative taken as a four-point central difference
    of rings a step apart (the kernel is smooth there). The representation carries -A_k D_k. nnear[i]: how many
    edge images were left out for point i."""
    n, nm, ne = len(pz), S.shape[0], S.shape[1]
    for i in nb.prange(n):
        bz = 0.0
        br = 0.0
        cnt = 0
        for m in range(nm):
            for j in range(ne):
                z1, r1, z2, r2 = S[m, j, 0], S[m, j, 1], S[m, j, 2], S[m, j, 3]
                L = np.hypot(z2 - z1, r2 - r1)
                d = _seg_dist(pz[i], pr[i], z1, r1, z2, r2)
                if d <= near_fac * L or pr[i] <= 1e-6 * max(d, 1e-3 * L):
                    cnt += 1
                    continue
                nz, nr = N[m, j, 0], N[m, j, 1]
                # the normal derivative by the four-point central difference, step 2e-3 of the smaller of the
                # distance and the edge: truncation (h / d)^4 = 2e-11, rounding 1e-13 (with two points and 1e-4 the
                # field was 1e-9 off, more than the map and the point evaluation are asked to agree to)
                h = 2e-3 * min(d, L)
                s1z = s1r = s2z = s2r = 0.0
                for g in range(order):
                    t = GX[order, g]
                    zy, ry = z1 + t * (z2 - z1), r1 + t * (r2 - r1)
                    pzb, prb = _ring_b(ry + h * nr, zy + h * nz, pr[i], pz[i], CS, GS)
                    mzb, mrb = _ring_b(ry - h * nr, zy - h * nz, pr[i], pz[i], CS, GS)
                    pz2, pr2 = _ring_b(ry + 2.0 * h * nr, zy + 2.0 * h * nz, pr[i], pz[i], CS, GS)
                    mz2, mr2 = _ring_b(ry - 2.0 * h * nr, zy - 2.0 * h * nz, pr[i], pz[i], CS, GS)
                    w = GW[order, g] * L / (ry * 12.0 * h)
                    dz_, dr_ = w * (8.0 * (pzb - mzb) - (pz2 - mz2)), w * (8.0 * (prb - mrb) - (pr2 - mr2))
                    s1z += (1.0 - t) * dz_
                    s1r += (1.0 - t) * dr_
                    s2z += t * dz_
                    s2r += t * dr_
                bz -= sg[m] * (A1[j] * s1z + A2[j] * s2z)
                br -= sg[m] * (A1[j] * s1r + A2[j] * s2r)
        Bz[i] += bz
        Br[i] += br
        nnear[i] = cnt


@nb.njit(cache=True, error_model="numpy")
def _iron_axi_near_pairs(pz, pr, S, near_fac, nnear):
    """(point, image, edge) of the pairs ``_iron_axi_far`` left out, in its order."""
    tot = 0
    for i in range(len(pz)):
        tot += nnear[i]
    I, M, J = np.empty(tot, np.int64), np.empty(tot, np.int64), np.empty(tot, np.int64)
    q = 0
    for i in range(len(pz)):
        if nnear[i] == 0:
            continue
        for m in range(S.shape[0]):
            for j in range(S.shape[1]):
                z1, r1, z2, r2 = S[m, j, 0], S[m, j, 1], S[m, j, 2], S[m, j, 3]
                L = np.hypot(z2 - z1, r2 - r1)
                d = _seg_dist(pz[i], pr[i], z1, r1, z2, r2)
                if d <= near_fac * L or pr[i] <= 1e-6 * max(d, 1e-3 * L):
                    I[q], M[q], J[q] = i, m, j
                    q += 1
    return I, M, J


def iron_axi_field(fe, st, pz, pr, near_fac=2.5, order=8):
    """The axisymmetric iron's reaction field (Bz, Br) in tesla at points in the air, for its state ``st``: what
    ``Iron.B_points`` gives, without the points x edges matrices and compiled.

    The single layer (the flux density q of the boundary elements) goes through ``axi_field``, as the sheets
    do. The double layer (the potential at the edges' nodes) is summed here: compiled and in threads for every
    point and edge further apart than ``near_fac`` edge lengths, where its kernel is smooth and a Gauss rule of
    ``order`` with a differenced normal derivative is enough; by ``ring.dl_linear_axi`` (the singular
    subtractions, the graded rule) for the pairs that are closer, which are few on a field map.
    Accuracy against ``Iron.B_points``: tests/unit/test_pointsum2d.py."""
    m = fe.mesh
    p, e1, e2 = m.p, m.iface[:, 0], m.iface[:, 1]
    pz, pr = np.ascontiguousarray(pz, float).ravel(), np.ascontiguousarray(pr, float).ravel()
    Ag = np.asarray(st["A"], float)[fe.gnodes]
    A1, A2 = np.ascontiguousarray(Ag[fe.gidx[e1]]), np.ascontiguousarray(Ag[fe.gidx[e2]])
    q = np.ascontiguousarray(st["q"], float)
    S = np.ascontiguousarray(np.stack([np.hstack([p[e1] @ Mi.T, p[e2] @ Mi.T]) for Mi, _ in fe._maps]))
    N = np.ascontiguousarray(np.stack([m.n @ Mi.T for Mi, _ in fe._maps]))
    sg = np.array([g for _, g in fe._maps], float)
    Bz, Br = np.zeros(len(pz)), np.zeros(len(pz))
    if not len(pz):
        return Bz, Br
    for k in range(len(sg)):  # the single layer: bands with the density q
        bz, br, _ = axi_field(pz, pr, S[k], q, order=8, graded=False, near_fac=2.0)
        Bz += sg[k] * bz
        Br += sg[k] * br
    GX, GW = _gauss_tables(int(order))
    nnear = np.zeros(len(pz), np.int64)
    _iron_axi_far(pz, pr, S, N, sg, A1, A2, float(near_fac), int(order), GX, GW, _CS, _GS, Bz, Br, nnear)
    I, M, J = _iron_axi_near_pairs(pz, pr, S, float(near_fac), nnear)
    for c in range(0, len(I), _NEAR_CHUNK):  # in pieces: a fine map has a million near pairs, and the routine's work arrays are per pair
        i, k, j = I[c : c + _NEAR_CHUNK], M[c : c + _NEAR_CHUNK], J[c : c + _NEAR_CHUNK]
        (B1z, B1r), (B2z, B2r) = ring.dl_linear_axi(pz[i], pr[i], S[k, j], N[k, j, 0], N[k, j, 1], order=fe.metric.order)[1]
        Bz -= np.bincount(i, weights=sg[k] * (A1[j] * B1z + A2[j] * B2z), minlength=len(pz))
        Br -= np.bincount(i, weights=sg[k] * (A1[j] * B1r + A2[j] * B2r), minlength=len(pz))
    return Bz, Br



# ------------------------------------------------------------------- the iron's reaction potential, axisymmetric (0.115.1)
@nb.njit(parallel=True, cache=True, error_model="numpy")
def _iron_axi_far_psi(pz, pr, S, N, sg, A1, A2, near_fac, order, GX, GW, CS, GS, Psi, nnear):
    """The double layer's potential psi at the points from every edge that is FAR (``_iron_axi_far``'s rule):
    Gauss along the edge of the two shape functions times (1 / r_y) d/dn_y of G = m_ring / 2 pi. G is symmetric
    in its two rings, so its gradient with respect to the SOURCE ring is the field at the source of a ring at
    the field point: (1 / r_y) dG/dr_y = B_z, (1 / r_y) dG/dz_y = -B_r, hence the kernel n_r B_z - n_z B_r with
    one evaluation of the ring's field per Gauss point (0.115.1 differenced m_ring at four points instead).
    The representation carries -A_k D_k."""
    n, nm, ne = len(pz), S.shape[0], S.shape[1]
    for i in nb.prange(n):
        ps = 0.0
        cnt = 0
        for m in range(nm):
            for j in range(ne):
                z1, r1, z2, r2 = S[m, j, 0], S[m, j, 1], S[m, j, 2], S[m, j, 3]
                L = np.hypot(z2 - z1, r2 - r1)
                d = _seg_dist(pz[i], pr[i], z1, r1, z2, r2)
                if d <= near_fac * L or pr[i] <= 1e-6 * max(d, 1e-3 * L):
                    cnt += 1
                    continue
                nz, nr = N[m, j, 0], N[m, j, 1]
                s1 = s2 = 0.0
                for g in range(order):
                    t = GX[order, g]
                    zy, ry = z1 + t * (z2 - z1), r1 + t * (r2 - r1)
                    bz, br = _ring_b(pr[i], pz[i], ry, zy, CS, GS)  # the ring AT THE POINT, seen from the edge
                    w = GW[order, g] * L * (nr * bz - nz * br)
                    s1 += (1.0 - t) * w
                    s2 += t * w
                ps -= sg[m] * (A1[j] * s1 + A2[j] * s2)
        Psi[i] += ps
        nnear[i] = cnt


def iron_axi_psi(fe, st, pz, pr, near_fac=2.5, order=8):
    """The axisymmetric iron's reaction potential psi = r A_theta at points in the air, for its state ``st``:
    what ``Iron.A_points`` gives, without the points x edges matrices and compiled, as ``iron_axi_field`` is for
    the field (the single layer through ``axi_field``; the double layer compiled and in threads for the far
    pairs, by ``ring.dl_linear_axi`` for the near ones). Accuracy: tests/unit/test_pointsum2d.py."""
    m = fe.mesh
    p, e1, e2 = m.p, m.iface[:, 0], m.iface[:, 1]
    pz, pr = np.ascontiguousarray(pz, float).ravel(), np.ascontiguousarray(pr, float).ravel()
    Ag = np.asarray(st["A"], float)[fe.gnodes]
    A1, A2 = np.ascontiguousarray(Ag[fe.gidx[e1]]), np.ascontiguousarray(Ag[fe.gidx[e2]])
    q = np.ascontiguousarray(st["q"], float)
    S = np.ascontiguousarray(np.stack([np.hstack([p[e1] @ Mi.T, p[e2] @ Mi.T]) for Mi, _ in fe._maps]))
    N = np.ascontiguousarray(np.stack([m.n @ Mi.T for Mi, _ in fe._maps]))
    sg = np.array([g for _, g in fe._maps], float)
    Psi = np.zeros(len(pz))
    if not len(pz):
        return Psi
    for k in range(len(sg)):
        Psi += sg[k] * axi_field(pz, pr, S[k], q, order=8, graded=False, near_fac=2.0, field=False, psi=True, psi_order=8)[2]
    GX, GW = _gauss_tables(int(order))
    nnear = np.zeros(len(pz), np.int64)
    _iron_axi_far_psi(pz, pr, S, N, sg, A1, A2, float(near_fac), int(order), GX, GW, _CS, _GS, Psi, nnear)
    I, M, J = _iron_axi_near_pairs(pz, pr, S, float(near_fac), nnear)
    for c in range(0, len(I), _NEAR_CHUNK):
        i, k, j = I[c : c + _NEAR_CHUNK], M[c : c + _NEAR_CHUNK], J[c : c + _NEAR_CHUNK]
        D1, D2 = ring.dl_linear_axi(pz[i], pr[i], S[k, j], N[k, j, 0], N[k, j, 1], order=fe.metric.order, want_grad=False)[0]
        Psi -= np.bincount(i, weights=sg[k] * (A1[j] * D1 + A2[j] * D2), minlength=len(pz))
    return Psi
