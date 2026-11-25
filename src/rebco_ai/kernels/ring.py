"""Integrals of the circular-filament (ring) kernel over straight segments of the meridional half-plane: the
axisymmetric twin of ``log2d``.

Coordinates are (z, r) with r >= 0 and the current along +theta. A segment (z1, r1, z2, r2) is a ring band:
revolved about the axis it is a conical shell carrying an azimuthal sheet current density K (A/m across the
band).

Conventions (per unit mu0; multiply by mu0 for physical units), parallel to ``log2d``:
  m(a1, a2, dz)                          mutual inductance of two coaxial filaments                   [m]
  P_ef = int_e int_f m ds ds             Galerkin potential matrix                                    [m^3]
  psi  = r A_theta                       flux function; 2 pi psi is the flux through the circle       [m^2 per K]
  B_z = (1/r) dpsi/dr, B_r = -(1/r) dpsi/dz                                                           [1 per K]
The Cartesian P_ef = int int G has the same role in [m^2]; the ratio is the circumference 2 pi r.

Ported from ``sc2d/kernels_axi.py`` of the research code, without its double layer (the FEM-BEM kernel of the
iron, which is ported with the iron). It reproduces the research code to round-off wherever that was accurate
(``tests/unit/test_kernels_ring.py``, which also checks every function against something independent of it).
Three things differ, all in the far field, where the research code carried rounding noise far above eps
relative to the entry (never relative to the matrix, so its dense solves were unaffected):
  * ``m_ring`` and ``ring_b`` sum power series at small modulus instead of cancelling elliptic integrals;
  * ``seg_field_axi`` drops its line-current split away from the band, as ``seg_seg_axi`` already did;
  * ``potential_matrix_axi`` and ``field_matrix_axi`` grade the Gauss order by distance (``graded=False``
    restores the uniform order).

Things that decide whether this module is usable, each found the hard way in the research code:

* The complementary modulus is formed from the differences, k'^2 = ((a1 - a2)^2 + dz^2) / ((a1 + a2)^2 + dz^2),
  never as 1 - k^2: k^2 -> 1 as two rings approach and the subtraction cancels exactly what the near field
  needs (wrong in the fifth digit at a/rho = 1e6, inf at 1e9). K(k) then comes from ellipkm1.
* The log singularity of m is the Cartesian kernel, m -> 2 pi a_bar G(d) + a_bar (ln 8 a_bar - 2), so the
  divergence goes into ``log2d.seg_seg`` (closed form). The remainder still carries (sqrt(r r') - a_bar) ln d,
  but that coefficient is antisymmetric about the element midpoint and plain Gauss saturates at order 8.
  The two Gauss rules must have different node counts, or a node pair coincides on the diagonal (d = 0).
* The singular split is switched OFF for far pairs. Its two pieces are individually much larger than their
  difference (800x on a well-separated pair), so the entry would inherit their cancellation: a noise floor of
  1e-8 under the distant entries, harmless to a dense solve and fatal to any low-rank compression.
* The field and psi need a SECOND subtraction on the diagonal that the Galerkin potential does not (see the
  comment above ``seg_field_axi``). Without it Gauss converges at first order and looks converged at any one
  order. If you add a kernel, check the diagonal against the order, not only against a reference at one order.
* The absolute Galerkin entry has the logarithmic gauge freedom of 2D inductance: the flat limit holds on
  differences of two separations, not on values.
* A formula can be exact and still useless far away. (2/k - k) K - (2/k) E is O(k^3) built from terms of O(1/k):
  it loses 16 eps / k^4. Check RELATIVE accuracy of distant entries against extended precision, not only
  against a quadrature that uses the same kernel.
"""

import numpy as np
from scipy.special import ellipe, ellipkm1

from . import log2d

TWO_PI = 2.0 * np.pi


def _modulus(a1, a2, dz):
    """(k, k'^2, denominator), k'^2 from the differences."""
    den = (a1 + a2) ** 2 + dz**2
    dens = np.where(den > 0.0, den, 1.0)  # both rings on the axis at the same z: m = 0 anyway
    kp2 = ((a1 - a2) ** 2 + dz**2) / dens
    return np.sqrt(4.0 * a1 * a2 / dens), kp2, den


# (2/k - k) K - (2/k) E = (pi k^3 / 16) 2F1(3/2, 3/2; 3; k^2): the Taylor coefficients of the hypergeometric
# function, for the small-modulus branch of m_ring. 26 terms: the next one is 3e-19 at k^2 = 0.2.
_K2_SERIES = 0.2
_C_SERIES = [1.0]
_G_SERIES = [1.0]  # 2F1(3/2, 5/2; 3; k^2), which the derivatives of the bracket bring in (ring_b)
for _n in range(25):
    _C_SERIES.append(_C_SERIES[-1] * (1.5 + _n) ** 2 / ((3 + _n) * (_n + 1)))
    _G_SERIES.append(_G_SERIES[-1] * (1.5 + _n) * (2.5 + _n) / ((3 + _n) * (_n + 1)))


def _horner(coef, x):
    f = np.full(np.shape(x), coef[-1])
    for c in coef[-2::-1]:
        f = f * x + c
    return f


def m_ring(a1, a2, dz):
    """Mutual inductance of two coaxial circular filaments, per unit mu0 [m]:
    m = sqrt(a1 a2) [(2/k - k) K(k) - (2/k) E(k)], k^2 = 4 a1 a2 / ((a1 + a2)^2 + dz^2). Stable for touching
    rings; diverges logarithmically for a1 = a2, dz -> 0, as a filament's self-inductance must. A ring of zero
    radius links nothing: m = 0.

    For k^2 < 0.2 (rings further apart than about four times their radius, or one of them close to the axis)
    the bracket is summed as its power series, (pi k^3 / 16) 2F1(3/2, 3/2; 3; k^2). The elliptic-integral form
    is exact there too, but its two terms are O(1/k) and their difference O(k^3): it loses 16 eps / k^4 of
    relative accuracy, 9e-14 at k^2 = 0.2 (where it is still used), 4e-11 at k = 0.1 and everything at
    k = 1e-4. The research code used it throughout, which left a relative noise floor under the distant
    entries of a long solenoid's inductance matrix. Relative accuracy is now 1e-13 or better at any k."""
    a1, a2, dz = np.broadcast_arrays(np.asarray(a1, float), np.asarray(a2, float), np.asarray(dz, float))
    den = (a1 + a2) ** 2 + dz**2
    ok = (a1 > 0.0) & (a2 > 0.0)
    dens = np.where(ok, den, 1.0)
    k2 = np.where(ok, 4.0 * a1 * a2 / dens, 0.0)
    m = np.zeros(k2.shape)
    near = ok & (k2 >= _K2_SERIES)
    if np.any(near):
        b1, b2, bz = a1[near], a2[near], dz[near]
        k = np.sqrt(k2[near])
        kp2 = ((b1 - b2) ** 2 + bz**2) / dens[near]  # from the differences, never as 1 - k^2
        m[near] = np.sqrt(b1 * b2) * ((2.0 / k - k) * ellipkm1(kp2) - (2.0 / k) * ellipe(1.0 - kp2))
    far = ok & (k2 < _K2_SERIES)
    if np.any(far):
        x = k2[far]
        m[far] = np.sqrt(a1[far] * a2[far]) * (np.pi / 16.0) * x * np.sqrt(x) * _horner(_C_SERIES, x)
    return m[()] if m.ndim == 0 else m


def ring_a_theta(a, za, pr, pz):
    """A_theta / mu0 at (pz, pr) of a unit-current ring of radius a at z = za [dimensionless]."""
    pr = np.asarray(pr, float)
    return m_ring(a, pr, np.asarray(pz, float) - np.asarray(za, float)) / (TWO_PI * pr)


def ring_b(a, za, pr, pz):
    """(Bz, Br) / mu0 at (pz, pr) of a unit-current ring of radius a at z = za [1/m].
    On the axis Br = 0 identically and Bz = a^2 / (2 (a^2 + dz^2)^{3/2}).

    For k^2 < 0.2 (the point further from the ring than about four radii, or close to the axis) both components
    are summed as power series, the derivatives of the series of ``m_ring``:
        B_r = (3/32) sqrt(a/r) (dz/den) k^3 G,      B_z = sqrt(a r) k^3 / (32 r) [F / (2 r) + (3/2) G (1/r - 2 (a + r)/den)],
    F = 2F1(3/2, 3/2; 3; k^2), G = 2F1(3/2, 5/2; 3; k^2), den = (a + r)^2 + dz^2. The elliptic-integral forms
    cancel there: B_r loses 30 eps / k^4 of relative accuracy (1e-9 at k^2 = 1e-3, every digit below 1e-7) and
    B_z 4 eps / k^2. The research code used them throughout."""
    a, pr, dz = np.broadcast_arrays(np.asarray(a, float), np.asarray(pr, float), np.asarray(pz, float) - np.asarray(za, float))
    den = (a + pr) ** 2 + dz**2
    on_axis = pr <= 0.0
    dens = np.where(den > 0.0, den, 1.0)
    k2 = 4.0 * a * pr / dens
    Bz = np.where(on_axis, a * a / (2.0 * np.where(on_axis & (den > 0.0), a * a + dz * dz, 1.0) ** 1.5), 0.0)
    Br = np.zeros(k2.shape)
    near = ~on_axis & (k2 >= _K2_SERIES)
    if np.any(near):
        b, r, z, dn = a[near], pr[near], dz[near], den[near]
        d2 = (b - r) ** 2 + z**2  # formed from the differences, like k'^2
        kp2 = d2 / dn
        K = ellipkm1(kp2)
        E = ellipe(1.0 - kp2)
        sden = np.sqrt(dn)
        Bz[near] = (K + (b * b - r * r - z * z) / d2 * E) / (TWO_PI * sden)
        Br[near] = z / (r * TWO_PI * sden) * (-K + (b * b + r * r + z * z) / d2 * E)
    far = ~on_axis & (k2 < _K2_SERIES)
    if np.any(far):
        b, r, z, dn, x = a[far], pr[far], dz[far], den[far], k2[far]
        k3 = x * np.sqrt(x)
        F, G = _horner(_C_SERIES, x), _horner(_G_SERIES, x)
        Br[far] = (3.0 / 32.0) * np.sqrt(b / r) * (z / dn) * k3 * G
        Bz[far] = np.sqrt(b * r) * k3 / (32.0 * r) * (F / (2.0 * r) + 1.5 * G * (1.0 / r - 2.0 * (b + r) / dn))
    if Bz.ndim == 0:
        return Bz[()], Br[()]
    return Bz, Br


def _gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w  # mapped to [0, 1]


def _seg_point_dist(pz, pr, f):
    """Distance from (pz, pr) to the SEGMENT f: the foot parameter clipped to [0, 1]."""
    fz1, fr1, fz2, fr2 = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    dz = fz2 - fz1
    dr = fr2 - fr1
    L2 = dz * dz + dr * dr
    s = np.where(L2 > 0.0, ((pz - fz1) * dz + (pr - fr1) * dr) / np.where(L2 > 0.0, L2, 1.0), 0.0)
    s = np.clip(s, 0.0, 1.0)
    return np.hypot(pz - (fz1 + s * dz), pr - (fr1 + s * dr))


def _dmin_seg(e, f):
    """Distance between two segments: the closest pair of two disjoint segments involves an end point of one
    of them, so the minimum of the four end-point-to-segment distances is exact. Crossing segments give a
    small positive number rather than 0, which is still "near" for the test it serves."""
    return np.minimum(
        np.minimum(_seg_point_dist(e[..., 0], e[..., 1], f), _seg_point_dist(e[..., 2], e[..., 3], f)),
        np.minimum(_seg_point_dist(f[..., 0], f[..., 1], e), _seg_point_dist(f[..., 2], f[..., 3], e)),
    )


def seg_seg_axi(e, f, order=12, par_tol=1e-10, near_fac=2.0):
    """Galerkin P = int_e int_f m for two segments (z1, r1, z2, r2) of the (z, r) plane.

    Near pair (d_min <= near_fac max(L_e, L_f)): singular part exactly, remainder by tensor Gauss,
        P = 2 pi a_bar log2d.seg_seg(e, f) + int_e int_f [m - 2 pi a_bar G],
    a_bar the geometric mean of the two mid-radii. ``order`` nodes on e and ``order + 1`` on f.
    Far pair: plain tensor Gauss on m, no split (module docstring)."""
    e = np.asarray(e, float)
    f = np.asarray(f, float)
    ez1, er1, ez2, er2 = e[..., 0], e[..., 1], e[..., 2], e[..., 3]
    fz1, fr1, fz2, fr2 = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    Le = np.hypot(ez2 - ez1, er2 - er1)
    Lf = np.hypot(fz2 - fz1, fr2 - fr1)
    near = _dmin_seg(e, f) <= near_fac * np.maximum(Le, Lf)
    abar = np.where(near, np.sqrt(0.5 * (er1 + er2) * 0.5 * (fr1 + fr2)), 0.0)

    sing = TWO_PI * abar * log2d.seg_seg(ez1, er1, ez2, er2, fz1, fr1, fz2, fr2, par_tol=par_tol)

    u, wu = _gauss(order)
    v_, wv = _gauss(order + 1)
    rem = np.zeros(np.broadcast(ez1, fz1).shape)
    for ui, wi in zip(u, wu):
        pz = ez1 + ui * (ez2 - ez1)
        pr = er1 + ui * (er2 - er1)
        for vj, wj in zip(v_, wv):
            qz = fz1 + vj * (fz2 - fz1)
            qr = fr1 + vj * (fr2 - fr1)
            d = np.hypot(pz - qz, pr - qr)
            g = np.where(d > 0.0, -np.log(np.where(d > 0.0, d, 1.0)) / TWO_PI, 0.0)
            rem = rem + wi * wj * (m_ring(pr, qr, pz - qz) - TWO_PI * abar * g)
    return sing + rem * Le * Lf


def axi_terms(images=None):
    """(s_z, sign) pairs from a ``log2d.Images``, for a mirror about the plane z = 0.

    The axis carries NO image: it is the coordinate singularity, not a mirror plane, and the ring kernel
    already integrates the full 360 degrees. Every term must have s_y = +1; its s_x is read as s_z.
    ``Images.half_even_x()`` is the solenoid symmetry (the current keeps its sign; dpsi/dz = 0 on the midplane
    is natural, not a Dirichlet condition); ``half_odd_x()`` is a pair of coils driven in opposition."""
    if images is None:
        return [(1.0, 1.0)]
    out = []
    for sx, sy, sg in images:
        if sy != 1.0:
            raise ValueError(
                "the ring kernels admit no mirror in r: the axis is the coordinate singularity, not a mirror "
                "plane. Only images with s_y = +1 are allowed (a mirror about z = 0)."
            )
        out.append((float(sx), float(sg)))
    return out


def _mirror_z(F, sz):
    if sz == 1.0:
        return F
    G = F.copy()
    G[..., 0] *= sz
    G[..., 2] *= sz
    return G


# Gauss order n (n x n nodes) that integrates m over a pair of segments to the rounding level of m itself,
# against q = (distance to the nearest singularity of m) / (length of the longer segment). The singularities
# are the other segment and its image in the axis (m continues analytically to a ring of radius -a). Measured
# on 4000 random pairs per class, lengths 1e-5 to 1e-2 m, radii from half a length to 3000 lengths, against
# order 24: the largest relative error is 5e-14 or less in every class (docs/dev/PERFORMANCE.md).
_ORDER_BY_DISTANCE = ((3.0, 8), (4.0, 7), (6.0, 6), (20.0, 5), (200.0, 4), (np.inf, 3))


def _gauss_pairs(e, f, n):
    """int_e int_f m by an n x n Gauss rule, no split; e, f: (npairs, 4)."""
    u, w = _gauss(n)
    ez1, er1, ez2, er2 = e[:, 0], e[:, 1], e[:, 2], e[:, 3]
    fz1, fr1, fz2, fr2 = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
    acc = np.zeros(len(e))
    for ui, wi in zip(u, w):
        pz = ez1 + ui * (ez2 - ez1)
        pr = er1 + ui * (er2 - er1)
        for vj, wj in zip(u, w):
            acc += (wi * wj) * m_ring(pr, fr1 + vj * (fr2 - fr1), pz - (fz1 + vj * (fz2 - fz1)))
    return acc * np.hypot(ez2 - ez1, er2 - er1) * np.hypot(fz2 - fz1, fr2 - fr1)


def potential_matrix_axi(E, F=None, order=12, chunk=200000, images=None, graded=True, near_fac=2.0):
    """P[e, f] = sum_images sign int_e int_{img f} m; E, F: (N, 4) arrays of (z1, r1, z2, r2).
    Mirror about z = 0 only. A band lying in the mirror plane, or crossing it, would be counted twice; the
    model refuses such a mesh.

    graded (default): the Gauss order follows the distance of the pair. Pairs within ``near_fac`` lengths of
    each other or of the axis get ``seg_seg_axi`` at ``order`` (singular split where it applies); the others a
    plain n x n rule with n = min(order, _ORDER_BY_DISTANCE), 9 to 64 kernel evaluations instead of
    order (order + 1) = 156. Entries agree with the uniform rule to 1e-13 relative.
    graded=False: ``seg_seg_axi`` at ``order`` for every pair, as in the research code."""
    E = np.asarray(E, float)
    F = E if F is None else np.asarray(F, float)
    P = np.zeros((len(E), len(F)))
    rows = max(1, chunk // max(1, len(F)))
    Le = np.hypot(E[:, 2] - E[:, 0], E[:, 3] - E[:, 1])
    Lf = np.hypot(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1])
    re, rf = np.minimum(E[:, 1], E[:, 3]), np.minimum(F[:, 1], F[:, 3])
    for sz, sg in axi_terms(images):
        Fm = _mirror_z(F, sz)
        for i0 in range(0, len(E), rows):
            e = E[i0 : i0 + rows]
            if not graded:
                P[i0 : i0 + rows] += sg * seg_seg_axi(e[:, None, :], Fm[None, :, :], order=order, near_fac=near_fac)
                continue
            q = np.minimum(_dmin_seg(e[:, None, :], Fm[None, :, :]), re[i0 : i0 + rows, None] + rf[None, :])
            q = q / np.maximum(Le[i0 : i0 + rows, None], Lf[None, :])
            blk = np.empty(q.shape)
            ii, jj = np.nonzero(q <= near_fac)
            blk[ii, jj] = seg_seg_axi(e[ii], Fm[jj], order=order, near_fac=near_fac)
            lo = near_fac
            for hi, n in _ORDER_BY_DISTANCE:
                ii, jj = np.nonzero((q > lo) & (q <= hi))
                lo = hi
                for c0 in range(0, len(ii), chunk):
                    ic, jc = ii[c0 : c0 + chunk], jj[c0 : c0 + chunk]
                    blk[ic, jc] = _gauss_pairs(e[ic], Fm[jc], min(order, n))
            P[i0 : i0 + rows] += sg * blk
    return P


def flat_limit_error(a, dz=1e-3, ratio=4.0):
    """Self-test: the ring kernel must reproduce the Cartesian log kernel at large radius. Relative error of
    [m(a, a, dz) - m(a, a, ratio dz)] / (2 pi a) against -(1/2 pi) ln(1/ratio), formed on the difference
    without ever forming the large m."""
    kp1 = dz**2 / (4.0 * a * a + dz**2)
    kp2 = (ratio * dz) ** 2 / (4.0 * a * a + (ratio * dz) ** 2)
    lhs = a * (ellipkm1(kp1) - ellipkm1(kp2)) / (TWO_PI * a)
    rhs = -np.log(1.0 / ratio) / TWO_PI
    return abs(lhs / rhs - 1.0)


# --------------------------------------------------------------------------------------------- field and flux
#
# Near the wire the ring potential is psi -> (a_bar / 2 pi) [ln 8 a_bar - 2 - ln d]. Differentiating, B_r is the
# plain line-current field, but B_z picks up a second term from d a_bar / dr:
#
#     B_z -> -(r - a) / (2 pi d^2)   +   (a_bar / 4 pi r^2) [ln 8 a_bar - 1 - ln d]
#            \_____ line current ____/      \_____ a log that the line field does NOT carry ____/
#
# Subtracting only the line field leaves a ln d in the integrand and plain Gauss converges at FIRST order on
# the diagonal: on a 4 mm band at a = 1 m the value creeps 2.8806e-3 -> 2.9557e-3 from n = 4 to n = 128.
# Subtracting the second term as well, with a_bar frozen at a_0 = sqrt(r_p r_mid) so that its integral is the
# closed-form seg_potential, gives 2.95838803e-3 flat from n = 4 to n = 64.
#
# It must be switched off away from the band: it carries 1/r_p^2, so near the axis it adds and removes a large
# smooth quantity (nine digits lost on the axis at a = 1 m). Both paths reach machine precision for
# d_min >= L_f, so the branch is taken only inside d_min <= near_fac L_f. The same holds for psi.
#
# The line-current split itself is gated in the same way (it was not in the research code). Far from the band
# the ring field falls like a^2 / d^3 and the line field like 1/d, so the split adds and removes something
# (d/a)^2 times the answer: a relative noise floor of eps (d/a)^2 under the distant entries of the field
# operators, the same defect the Galerkin integral had. Away from the band the integrand is smooth and plain
# Gauss needs no help.


def _line_field(pz, pr, qz, qr):
    """(Bz, Br) per unit current of a straight line current along +theta through (qz, qr), per unit mu0: the
    d -> 0 limit of ring_b and, under (x, y) -> (z, r), the field that log2d.seg_field integrates."""
    dz = pz - qz
    dr = pr - qr
    d2 = dz * dz + dr * dr
    inv = np.where(d2 > 0.0, 1.0 / np.where(d2 > 0.0, d2, 1.0), 0.0) / TWO_PI
    return -dr * inv, dz * inv


def seg_field_axi(pz, pr, f, order=8, near_fac=2.0):
    """(Bz, Br) per unit mu0 and unit band current density K at (pz, pr), of the conical band f. Dimensionless,
    like log2d.seg_field, which it reduces to as the radius grows. On the band's own surface the tangential
    component is the average of both sides (the +- K/2 jump left out)."""
    f = np.asarray(f, float)
    pz = np.asarray(pz, float)
    pr = np.asarray(pr, float)
    fz1, fr1, fz2, fr2 = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    bz, br = log2d.seg_field(pz, pr, fz1, fr1, fz2, fr2)
    Lf = np.hypot(fz2 - fz1, fr2 - fr1)

    prs = np.where(pr > 0.0, pr, 1.0)
    a0 = np.sqrt(prs * 0.5 * (fr1 + fr2))
    split = _seg_point_dist(pz, pr, f) <= near_fac * Lf  # the line-current split: near the band only
    near = split & (pr > 0.0)  # the second subtraction: near the band and off the axis
    s = np.where(split, 1.0, 0.0)
    c = np.where(near, a0 / (2.0 * TWO_PI * prs * prs), 0.0)  # coefficient of [ln 8 a0 - 1 - ln d]

    v, wv = _gauss(order)
    sh = np.broadcast(pz, pr, fz1).shape
    rz = np.zeros(sh)
    rr = np.zeros(sh)
    for vj, wj in zip(v, wv):
        qz = fz1 + vj * (fz2 - fz1)
        qr = fr1 + vj * (fr2 - fr1)
        Bz, Br = ring_b(qr, qz, pr, pz)
        Lz, Lr = _line_field(pz, pr, qz, qr)
        d = np.hypot(pz - qz, pr - qr)
        lg = np.where(d > 0.0, np.log(np.where(d > 0.0, d, 1.0)), 0.0)
        rz = rz + wj * (Bz - s * Lz - c * (np.log(8.0 * a0) - 1.0 - lg))
        rr = rr + wj * (Br - s * Lr)
    add = c * ((np.log(8.0 * a0) - 1.0) * Lf + TWO_PI * log2d.seg_potential(pz, pr, fz1, fr1, fz2, fr2))
    # B_r vanishes on the axis for any axisymmetric source, but not term by term: ring_b returns 0 there while
    # the subtracted line field does not. Impose it instead of leaving it to the Gauss rule.
    return s * bz + rz * Lf + add, np.where(pr > 0.0, s * br + rr * Lf, 0.0)


def seg_psi_axi(pz, pr, f, order=8, near_fac=2.0):
    """psi = r A_theta per unit mu0 and unit band current density K at (pz, pr), of the band f [m^2].
    psi, not A_theta: its contours are the field lines and it vanishes on the axis instead of being 0/0."""
    f = np.asarray(f, float)
    pz = np.asarray(pz, float)
    pr = np.asarray(pr, float)
    fz1, fr1, fz2, fr2 = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    Lf = np.hypot(fz2 - fz1, fr2 - fr1)

    prs = np.where(pr > 0.0, pr, 1.0)
    a0 = np.sqrt(prs * 0.5 * (fr1 + fr2))
    near = (_seg_point_dist(pz, pr, f) <= near_fac * Lf) & (pr > 0.0)
    a0 = np.where(near, a0, 0.0)

    v, wv = _gauss(order)
    rem = np.zeros(np.broadcast(pz, pr, fz1).shape)
    for vj, wj in zip(v, wv):
        qz = fz1 + vj * (fz2 - fz1)
        qr = fr1 + vj * (fr2 - fr1)
        d = np.hypot(pz - qz, pr - qr)
        g = np.where(d > 0.0, -np.log(np.where(d > 0.0, d, 1.0)) / TWO_PI, 0.0)
        rem = rem + wj * (m_ring(qr, pr, pz - qz) / TWO_PI - a0 * g)
    return a0 * log2d.seg_potential(pz, pr, fz1, fr1, fz2, fr2) + rem * Lf


def _gauss_field(pz, pr, f, n):
    """(Bz, Br) of the bands f at the points by an n-point Gauss rule, no split; one point per band."""
    v, w = _gauss(n)
    fz1, fr1, fz2, fr2 = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
    az = np.zeros(len(f))
    ar = np.zeros(len(f))
    for vj, wj in zip(v, w):
        Bz, Br = ring_b(fr1 + vj * (fr2 - fr1), fz1 + vj * (fz2 - fz1), pr, pz)
        az += wj * Bz
        ar += wj * Br
    Lf = np.hypot(fz2 - fz1, fr2 - fr1)
    return az * Lf, ar * Lf


def field_matrix_axi(pz, pr, F, order=8, chunk=200000, images=None, graded=True, near_fac=2.0):
    """Bz, Br [i, f] at points (pz, pr)_i per unit current density in band f, per unit mu0. Mirror about z = 0
    only (``axi_terms``).

    graded (default): as in ``potential_matrix_axi``. Points within ``near_fac`` band lengths of the band or
    of the axis get ``seg_field_axi`` at ``order``; the others a plain Gauss rule of
    min(order, _ORDER_BY_DISTANCE) points. graded=False: ``seg_field_axi`` at ``order`` for every pair."""
    pz = np.asarray(pz, float)
    pr = np.asarray(pr, float)
    F = np.asarray(F, float)
    Bz = np.zeros((len(pz), len(F)))
    Br = np.zeros((len(pz), len(F)))
    rows = max(1, chunk // max(1, len(F)))
    Lf = np.hypot(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1])
    rf = np.minimum(F[:, 1], F[:, 3])
    for sz, sg in axi_terms(images):
        Fm = _mirror_z(F, sz)
        for i0 in range(0, len(pz), rows):
            z, r = pz[i0 : i0 + rows], pr[i0 : i0 + rows]
            if not graded:
                bz, br = seg_field_axi(z[:, None], r[:, None], Fm[None, :, :], order=order, near_fac=near_fac)
            else:
                q = np.minimum(_seg_point_dist(z[:, None], r[:, None], Fm[None, :, :]), r[:, None] + rf[None, :]) / Lf[None, :]
                bz = np.empty(q.shape)
                br = np.empty(q.shape)
                ii, jj = np.nonzero(q <= near_fac)
                bz[ii, jj], br[ii, jj] = seg_field_axi(z[ii], r[ii], Fm[jj], order=order, near_fac=near_fac)
                lo = near_fac
                for hi, n in _ORDER_BY_DISTANCE:
                    ii, jj = np.nonzero((q > lo) & (q <= hi))
                    lo = hi
                    for c0 in range(0, len(ii), chunk):
                        ic, jc = ii[c0 : c0 + chunk], jj[c0 : c0 + chunk]
                        bz[ic, jc], br[ic, jc] = _gauss_field(z[ic], r[ic], Fm[jc], min(order, n))
            Bz[i0 : i0 + rows] += sg * bz
            Br[i0 : i0 + rows] += sg * br
    return Bz, Br


def psi_points_axi(pz, pr, F, order=8, chunk=200000, images=None):
    """psi [i, f] at points per unit current density in band f, per unit mu0 [m^2]."""
    pz = np.asarray(pz, float)
    pr = np.asarray(pr, float)
    F = np.asarray(F, float)
    out = np.zeros((len(pz), len(F)))
    rows = max(1, chunk // max(1, len(F)))
    for sz, sg in axi_terms(images):
        Fm = _mirror_z(F, sz)
        for i0 in range(0, len(pz), rows):
            out[i0 : i0 + rows] += sg * seg_psi_axi(pz[i0 : i0 + rows, None], pr[i0 : i0 + rows, None], Fm[None, :, :], order=order)
    return out
