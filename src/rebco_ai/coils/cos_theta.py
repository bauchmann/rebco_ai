"""The end of a cos-theta coil as ROXIE builds it: its differential-geometry coil end.

This is ROXIE's routine ``coil_`` (file ``plancton.c``, called from ``DARBOUXENDS``), written again in Python
statement by statement, with its numerical methods, so that the corners of every cable agree with ROXIE's to
rounding (``tests/unit/test_coils_cos_theta.py`` compares with tables made by the routine itself). The
construction, in ROXIE's own variables:

  1. The base line is the edge of the first cable on the winding mandrel, a cylinder of radius ``rho`` about z.
     Developed into the plane (u the arc on the cylinder measured from the pole, z along the axis from the start
     of the end) it is the hyperellipse

         u(z) = a sqrt(1 - (z / b)^order),   a = (pi / 2 - phi) rho,   0 <= z <= b,

     from the azimuth ``phi`` at z = 0 to the pole (x = 0) at z = ``b``; on the cylinder the point is
     (rho sin(u / rho), rho cos(u / rho), z). ``order`` = 2 is an ellipse.
  2. Along it runs the Frenet frame (a1 the tangent, a3 the principal normal, a2 = a3 x a1), turned about a1 by
     the angle theta: ``alpha`` - phi at the start, so that the cable's wide side there points along the 2D
     inclination alpha, and (the frame's own angle at the pole) - ``beta`` at the pole, where the cable's normal
     is (0, -cos beta, -sin beta); in between a clamped cubic spline through six knots at equal shares of the
     station index, the four inner ones the smooth transition plus ``knots``.
  3. The cable's wide side lies in the developable surface whose normal is a3: its generators point along
     d = -(w1 a1 + w2 a2) / |.|, with w1 the frame's torsion and w2 its normal curvature. The cable reaches
     ``normd`` along d, the length that gives it its width where the surface's edge of regression is far, and
     ROXIE's corrections where it is not.
  4. The next cable lies against the first on the side -a3, turned by the keystone angle and moved along d until
     its edge is on the mandrel again, and so on through the block; between two cables an end spacer
     (``wedge``) may grow from nothing at the start to its size at the pole.

Stations along the end are ROXIE's: ``n`` intervals, graded towards the pole. Lengths here are metres and angles
radians; the routine works in millimetres, as ROXIE does (its tolerances are absolute numbers in that unit).

THE SECTION AT THE START. For a cable without keystone the construction's own first section is the 2D block
(``cross_section.cos_theta_block``) exactly. For a keystoned cable it is not: it drifts from the 2D block by about
10 um per turn for a cable of 15 mm width and 0.33 mm keystone (27 um over 5 turns, 274 um over 15). ROXIE
therefore replaces the first section by the corners of its 2D cross-section (the arguments XXX and YYY of
``coil_``), and so does ``section=`` here; ``cos_theta_block_end`` passes the 2D block's corners and takes phi
and alpha from the block as ROXIE's 2D code does (DPOSX2, DINKX2), so that the straight part of a coil is its 2D
cross-section, corner for corner.

NOT TAKEN OVER from ``coil_``: the end spacers' own surfaces and the files for their machining; the shift angle of
a connection side (ASHIFT), the shift in y (CCSHIFTYZ) and the mirrored coil (MIR).

Adapted from ROXIE, Copyright CERN (``THIRD_PARTY.md``)."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .paths import _Open

__all__ = ["CosThetaEnd", "CosThetaTurn", "cos_theta_block_end", "cos_theta_end"]

_TOL, _CEPS, _CRIT = 1e-6, 1.0e-6, 0.25  # ROXIE's: a length or number taken as zero (mm), the quadrature's accuracy, the alarm's share
_KNOTS = 5  # NSPW1: the twist's spline has this many intervals


def _polint(xa, ya, x):
    """Neville's extrapolation as ROXIE's ``polinomintegrate``: (value, last correction)."""
    n = len(xa)
    e, d = list(ya), list(ya)
    ns = min(range(n), key=lambda i: abs(x - xa[i]))
    y = ya[ns]
    ns -= 1
    dy = 0.0
    for m in range(1, n):
        for i in range(n - m):
            ho, hp = xa[i] - x, xa[i + m] - x
            den = (e[i + 1] - d[i]) / (ho - hp)
            d[i], e[i] = hp * den, ho * den
        if 2 * (ns + 1) < n - m:
            dy = e[ns + 1]
        else:
            dy = d[ns]
            ns -= 1
        y += dy
    return y, dy


def _romberg(f, a, b):
    """ROXIE's ``integrate``: Romberg's method on five successive trapezoid sums, to 1e-5 of the value. f takes an
    array."""
    s, h = [], [1.0]
    for j in range(1, 21):
        if j == 1:
            fa, fb = f(np.array([a, b]))
            s.append(0.5 * (b - a) * (fa + fb))
        else:
            it = 1 << (j - 2)
            dx = (b - a) / it
            s.append(0.5 * (s[-1] + (b - a) * float(np.sum(f(a + 0.5 * dx + dx * np.arange(it)))) / it))
        if j >= 5:
            ss, dss = _polint(h[j - 5 : j], s[j - 5 : j], 0.0)
            if abs(dss) <= 10.0 * _CEPS * abs(ss):
                return ss
        h.append(0.25 * h[-1])
    return 0.0  # as ROXIE, which prints a warning here


def _bisect(f, x1, x2):
    """ROXIE's ``bis``: forty halvings at most, to 1e-6 mm."""
    fa, fb = f(x1), f(x2)
    if fa * fb >= 0.0:
        raise ValueError("cos_theta_end: a station of the base line is not bracketed (ROXIE stops here too)")
    rtb, dx = (x1, x2 - x1) if fa < 0.0 else (x2, x1 - x2)
    for _ in range(40):
        dx *= 0.5
        xm = rtb + dx
        fm = f(xm)
        if fm <= 0.0:
            rtb = xm
        if abs(dx) < _TOL or fm == 0.0:
            return rtb
    return 0.0


def _unit(v):
    return v / math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cross(a, b):  # ROXIE's ``crossprod`` returns a unit vector
    return _unit(np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]))


def _cdistance(rd, ra, dv, a):
    s = -(-dv[1] * ra[0] + dv[0] * ra[1] + dv[1] * rd[0] - dv[0] * rd[1]) / (-a[1] * dv[0] + a[0] * dv[1])
    t = -(-a[1] * ra[0] + a[0] * ra[1] + a[1] * rd[0] - a[0] * rd[1]) / (a[1] * dv[0] - a[0] * dv[1])
    return s, t


def _root(x, scale):
    """The square root of the discriminant of a line's cut with the mandrel; ``scale`` is 4 q rho^2, the size of
    the two terms it is the difference of. A line that touches the mandrel has discriminant zero, which round-off
    makes -3.5e-13 mm^2 of 1.6e3 mm^2 (three 3.63 mm cables from 40 degrees on a 20 mm mandrel): taken as zero
    within 1e-12 of the scale. A line that misses the mandrel is refused as before."""
    if -1e-12 * scale < x < 0.0:
        return 0.0
    return math.sqrt(x)


def _to_cylinder(p, d, radius):
    """The length along d from p to the cylinder of that radius about z (the root ROXIE takes)."""
    q = d[0] * d[0] + d[1] * d[1]
    return (1.0 / (2.0 * q)) * (-2.0 * p[0] * d[0] - 2.0 * p[1] * d[1] + math.sqrt(-4.0 * (p[1] * d[0] - p[0] * d[1]) ** 2 + 4.0 * q * radius**2))


def _allure(par):
    return 0.5 * (1.0 + math.cos((par + 1.0) * math.pi))


class _Cable:
    def __init__(self, NS):
        z = lambda: np.zeros((NS, 3))
        self.a1, self.a2, self.a3, self.d, self.bl = z(), z(), z(), z(), z()
        self.w1, self.w2, self.w3 = np.zeros(NS), np.zeros(NS), np.zeros(NS)
        self.normd, self.primcut, self.wedposout = np.zeros(NS), np.zeros(NS), np.zeros(NS)
        self.cq = np.zeros((NS, 4, 3))  # c1, c2, c3, c4


@dataclass
class CosThetaEnd:
    """What ``cos_theta_end`` returns. Arrays over the block's cables (0 the first, at the pole) and the stations
    0 .. n along the end; lengths in m.

    corners: (cables, n + 1, 4, 3), a cable's corners c1 .. c4 at each station, z from the start of the end: c1
        and c2 the inner and the outer end of the side towards the pole, c4 and c3 those of the other side (c1
        and c4 on the mandrel).
    base: (n + 1,) the stations' z on the base line; step: the base line's length from each station to the one
        before (step[0] = 0).
    torsion, normal, geodesic: (cables, n + 1), in 1/m, the three rates of turning of the cable's frame per length
        of the base line (ROXIE's w1, w2, w3): twisting about its length, bending the easy way and bending the
        hard way.
    cut: (cables, n + 1) ROXIE's ``primcut``; nonzero where the cable's width does not reach its own, the generators
        meeting before; 999 marks a section ROXIE flags as too close to its neighbour.
    deviation, alarm: ROXIE's edge-of-regression figure and its hard limit (True: the end cannot be wound as it is
        drawn).
    natural_beta: rad, the angle beta at which the frame is not turned at the pole."""

    corners: np.ndarray
    base: np.ndarray
    step: np.ndarray
    torsion: np.ndarray
    normal: np.ndarray
    geodesic: np.ndarray
    cut: np.ndarray
    deviation: float
    alarm: bool
    natural_beta: float
    info: dict

    def roxie_points(self, straight=0.0):
        """(cables, n + 1, 4, 3): the points ROXIE hands on for an end that starts at z = ``straight`` (m): station
        0 is the section at z = 0, station 1 the same section at z = straight (it replaces the end's own second
        station when straight is 1 mm or more), the others the end's stations moved by ``straight``; and where
        ``cut`` is set, the first run of such stations of each cable lies on the straight line between its
        neighbours. Corners in this module's order c1 .. c4 (ROXIE lists c1, c4, c3, c2)."""
        P = self.corners.copy()
        P[:, 1:, :, 2] += straight
        if int(abs(straight * 1e3)) > _CEPS:  # ROXIE's integer abs()
            P[:, 1, :, :2] = self.corners[:, 0, :, :2]
            P[:, 1, :, 2] = self.corners[:, 0, :, 2] + straight
        NS = P.shape[1]
        for cn in range(P.shape[0]):
            pc = np.abs(self.cut[cn])
            for i in range(2, NS):
                if pc[i] > _TOL:
                    end = next((j - 1 for j in range(i + 1, NS) if pc[j] < _TOL), 0)
                    delta = float(end - i + 2)
                    for m in range(end - i + 1):
                        P[cn, i + m] = P[cn, i - 1] + (m + 1) * (P[cn, end + 1] - P[cn, i - 1]) / delta
                    break
        return P


def cos_theta_end(cables, radius, phi, alpha, beta, b, cable, order=2.0, n=20, knots=(0.0, 0.0, 0.0, 0.0), wedge=None, insulation=None, poles=1, outer_radius=None, section=None):
    """One block's coil end. cables: how many cables the block has; the first is the one nearest the pole, the
    last of the block in ROXIE's 2D numbering.

    radius: m, the winding mandrel's. phi, alpha: rad, the positioning angle on the mandrel and the inclination
    of the first cable in the cross-section (ROXIE's 2D angles of that conductor). beta: rad, the cable's
    inclination at the pole against the axis (pi / 2: its wide side across the axis). b: m, the base line's reach
    along z, the hyperellipse's semi-axis there (ROXIE: the ellipticity times the other semi-axis, or given).
    order: the hyperellipse's.
    cable: (width at the mandrel, width at the outer edge, height) in m, the keystoned cable as ROXIE's
        (inner width, outer width, height); with ``insulation`` these are the insulated cable's and the corners
        returned are the bare one's.
    insulation: None, or (on the narrow sides, on the wide sides) in m: ROXIE's radial and azimuthal thickness.
    wedge: None, or the end spacer between two cables at the pole, (inner width, outer width, height) in m.
    knots: four numbers (rad) added to the twist angle at the inner knots of its spline.
    n: intervals along the end (ROXIE: the number of cuts of the end, plus one).
    poles: 1 a dipole, 2 a quadrupole, ...: the end closes at the azimuth pi / (2 poles) instead of pi / 2 (ROXIE
        does this for 1 to 5).
    outer_radius: m, the cylinder that bounds the block outside; only the alarm uses it. Default: radius + height.
    section: None, or (cables, 4, 2) in m: x and y of the corners c1 .. c4 of every cable (the insulated one, with
        ``insulation``) in the cross-section, which then replace the construction's own at the first station, as
        ROXIE does with its 2D cross-section. Where the multipole's block is, as phi and alpha are (for
        ``poles`` > 1 the construction turns all three to the dipole's position itself).

    Returns a ``CosThetaEnd``."""
    nc, N = int(cables), int(n)
    NS = N + 1
    if nc < 1 or N < 3:
        raise ValueError("cos_theta_end: at least one cable and three intervals")
    ct1, ct2, ct3 = (1e3 * float(v) for v in cable)
    if ct1 < 0.0 or ct2 < 0.0 or ct1 + ct2 < _TOL or ct3 < _TOL:
        raise ValueError("cos_theta_end: cable is (inner width, outer width, height), the height and one width above zero")
    wt1, wt2, wt3 = (0.0, 0.0, 0.0) if wedge is None else (1e3 * float(v) for v in wedge)
    if wt1 < 0.0 or wt2 < 0.0 or wt3 < 0.0 or (wt3 < _TOL and wt1 + wt2 > _TOL) or (wt3 > _TOL and wt1 + wt2 < _TOL):
        raise ValueError("cos_theta_end: wedge is (inner width, outer width, height), all zero or a height with a width")
    if not 1 <= int(poles) <= 5:
        raise ValueError("cos_theta_end: poles from 1 (dipole) to 5, as ROXIE")
    dang = 0.5 * math.pi * (1.0 - 1.0 / int(poles))  # ROXIE's D_ANG: 0, 45, 60, 67.5, 72 degrees
    rho = 1e3 * float(radius)
    rhoout = rho + ct3 if outer_radius is None else 1e3 * float(outer_radius)
    phi_, alpha_, beta_, order = float(phi) + dang, float(alpha) + dang, float(beta), float(order)
    ae = (0.5 * math.pi - phi_) * rho
    be = 1e3 * float(b)
    if not (ae > 0.0 and be > 1e-3 and order > 1.0):
        raise ValueError("cos_theta_end: phi below the pole's azimuth, b > 0 and order > 1")
    ct = dict(bottom=ct1, top=ct2, side=ct3 / math.cos(math.atan((ct2 - ct1) / (2.0 * ct3))))
    wt = dict(bottom=wt1, top=wt2)

    # ------------------------------------------------------------------ the base line (``baseline``)
    def darc(x):
        return np.sqrt(1.0 + ((be**-order * ae * order * x ** (order - 1.0)) / (2.0 * np.sqrt(1.0 - be**-order * x**order))) ** 2)

    def darc1(x):
        return float(darc(np.array([x]))[0])

    length_to = lambda x: _romberg(darc, 0.0, x)
    arcl = length_to(be - 0.0001)
    base, dbase, bl = np.zeros(NS), np.zeros(NS), np.zeros((NS, 3))
    bl[0] = (rho * math.cos(phi_), rho * math.sin(phi_), 0.0)
    base[N] = be

    def target(x, k):
        left = arcl - k * arcl / N
        return arcl - left * (2.0 * (0.3 + 0.2 * left / arcl)) ** 2 - length_to(x)

    before = 0.0
    for k in range(1, N):
        base[k] = _bisect(lambda x, k=k: target(x, k), 0.0, be - 0.0001)
        here = length_to(base[k])
        dbase[k] = here - before
        before = here
        u = ae * math.sqrt(1.0 - base[k] ** order / be**order)
        bl[k] = (rho * math.sin(u / rho), rho * math.cos(u / rho), base[k])
    bl[N] = (0.0, rho, be)
    dbase[N] = arcl - before

    # ------------------------------------------------------------------ the frame's components (``a1x1`` .. ``a2x3``)
    def where(t):  # 0 the start, 1 the pole, 2 between
        if abs(t) < _TOL:
            return 0
        if abs(t - be) < _TOL or (t / be) ** order > 1.0 - _TOL:
            return 1
        return 2

    def a1x(t):
        k = where(t)
        if k == 0:
            return np.array([0.0, 0.0, 1.0])
        if k == 1:
            return np.array([-1.0, 0.0, 0.0])
        q = (t / be) ** order
        r, da = math.sqrt(1.0 - q), darc1(t)
        f = ae * order * q / (2.0 * t * r) / da
        return np.array([-f * math.cos(ae * r / rho), f * math.sin(ae * r / rho), 1.0 / da])

    def a3x(t):
        k = where(t)
        if k == 0:
            return np.array([-math.sin(phi_), math.cos(phi_), 0.0])
        if k == 1:
            return np.array([0.0, -1.0 / rho, -2.0 * be / (ae**2 * order)])
        o, bo, to, q = order, be**order, t**order, (t / be) ** order
        r, da = math.sqrt(1.0 - q), darc1(t)
        c, s = math.cos(ae * r / rho), math.sin(ae * r / rho)
        poly = 4.0 * be ** (2 * o) * t**2 + ae**2 * o**2 * t ** (2 * o) - 4.0 * bo * t ** (2 + o)
        pre = ae * o / rho * t**-2 * q / (bo - to) / poly * (1.0 - q) ** -1.5 * (4.0 + ae**2 * be**-o * o**2 * t ** (2 * (o - 1)) / (bo - to)) ** -0.5
        g = 2.0 - 2.0 * o + (o - 2.0) * q
        big = -(ae**2 * o**3 * t ** (3 * o)) - 4.0 * be ** (3 * o) * t**2 * g + 8.0 * be ** (2 * o) * t ** (2 + o) * g + bo * t ** (2 * o) * (8.0 * (o - 1.0) * t**2 + (ae**2 * o**3 - 4.0 * (o - 2.0) * t**2) * q)
        lin = ae * o * (bo - to) * poly * q * r
        x1 = -1.0 / da * (pre * (rho * c * big + lin * s)) / 2.0
        x2 = -1.0 / da * (pre * (c * lin + rho * (-big) * s)) / 2.0
        x3 = -1.0 / da * (ae**2 * be**-o * o**2 * (2.0 * (o - 1.0) * bo - (o - 2.0) * to) * t ** (2 * o - 3) * (bo - to) ** -2 * (1.0 + ae**2 * be**-o * o**2 * t ** (2 * o - 2) / (4.0 * bo - 4.0 * to)) ** -1.5) / 8.0
        return np.array([x1, x2, x3])

    def a2x(t):
        return _cross(a3x(t), a1x(t))

    def deriv(f, x):
        """ROXIE's ``deriv`` (Ridders), one-sided at the start and at the pole."""
        up, down = abs(x - be) < _TOL, abs(x) < _TOL
        one = 1.0 if (up or down) else 2.0
        diff = lambda hh: (f(x + (0.0 if up else hh)) - f(x - (0.0 if down else hh))) / (one * hh)
        hh = 1.0 / (2.0 * NS)
        a = [[None] * 10 for _ in range(10)]
        a[0][0] = diff(hh)
        err, ans = 1.0e30, 0.0
        for i in range(1, 10):
            hh /= 1.4
            a[0][i] = diff(hh)
            fac = 1.96
            for j in range(1, i + 1):
                a[j][i] = (a[j - 1][i] * fac - a[j - 1][i - 1]) / (fac - 1.0)
                fac *= 1.96
                errt = max(abs(a[j][i] - a[j - 1][i]), abs(a[j][i] - a[j - 1][i - 1]))
                if errt <= err:
                    err, ans = errt, a[j][i]
            if abs(a[i][i] - a[i - 1][i - 1]) >= 2.0 * err:
                break
        return ans

    def dvec(f, x):  # the three components are differentiated one by one, each with its own stopping
        return np.array([deriv(lambda t, k=k: float(f(t)[k]), x) for k in range(3)])

    # ------------------------------------------------------------------ ``frenet``
    a1 = np.array([_unit(a1x(t)) for t in base])
    a3 = np.array([_unit(a3x(t)) for t in base])
    a2 = np.array([_unit(a2x(t)) for t in base])
    natbeta = math.pi - math.acos(a2[N][2])
    w1, w2, w3 = np.zeros(NS), np.zeros(NS), np.zeros(NS)
    for k in range(N):
        da = darc1(base[k])
        da1 = dvec(a1x, base[k]) / da
        da3 = dvec(a3x, base[k]) / (da * float(np.linalg.norm(a3x(base[k]))))
        w1[k] = 0.0 if k == 0 else -float(a2[k] @ da3)
        w2[k] = float(a1[k] @ da3)
        w3[k] = float(a2[k] @ da1)
    da1 = (a1[N - 1] * (1.0, -1.0, -1.0) - a1[N - 1]) * (0.5 / dbase[N])
    da3 = (a3[N - 1] * (-1.0, 1.0, 1.0) - a3[N - 1]) * (0.5 / dbase[N])
    w2[0] = w3[0] = 0.0
    w1[N], w2[N], w3[N] = -float(a2[N] @ da3), float(a1[N] @ da3), float(a2[N] @ da1)

    # ------------------------------------------------------------------ the twist (``addw1``)
    ky = np.zeros(_KNOTS + 1)
    ky[0], ky[_KNOTS] = alpha_ - phi_, natbeta - beta_
    for k in range(1, _KNOTS):
        t = k / _KNOTS
        ky[k] = float(knots[k - 1]) + ky[0] + (ky[_KNOTS] - ky[0]) * (0.5 * (2.0 * t) ** 2 if t <= 0.5 else 0.5 + 0.5 * (1.0 - (1.0 - (2.0 * t - 1.0)) ** 2))
    kx = np.arange(_KNOTS + 1) / _KNOTS
    # ROXIE's ``spline`` with both end slopes zero
    y2, uu = np.zeros(_KNOTS + 1), np.zeros(_KNOTS + 1)
    y2[0] = -0.5
    uu[0] = (3.0 / (kx[1] - kx[0])) * ((ky[1] - ky[0]) / (kx[1] - kx[0]))
    for i in range(1, _KNOTS):
        sig = (kx[i] - kx[i - 1]) / (kx[i + 1] - kx[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        uu[i] = (ky[i + 1] - ky[i]) / (kx[i + 1] - kx[i]) - (ky[i] - ky[i - 1]) / (kx[i] - kx[i - 1])
        uu[i] = (6.0 * uu[i] / (kx[i + 1] - kx[i - 1]) - sig * uu[i - 1]) / p
    un = (3.0 / (kx[-1] - kx[-2])) * (0.0 - (ky[-1] - ky[-2]) / (kx[-1] - kx[-2]))
    y2[_KNOTS] = (un - 0.5 * uu[_KNOTS - 1]) / (0.5 * y2[_KNOTS - 1] + 1.0)
    for k in range(_KNOTS - 1, -1, -1):
        y2[k] = y2[k] * y2[k + 1] + uu[k]

    def thet(t):
        if abs(t - 1.0) < _TOL:
            return float(ky[_KNOTS])
        lo, hi = 0, _KNOTS + 1  # ROXIE searches one beyond the last knot; that index is never the lower one
        while hi - lo > 1:
            k = (hi + lo) >> 1
            if k > _KNOTS or kx[k] > t:
                hi = k
            else:
                lo = k
        if hi > _KNOTS:  # not reached for t < 1
            lo, hi = _KNOTS - 1, _KNOTS
        h = kx[hi] - kx[lo]
        A, B = (kx[hi] - t) / h, (t - kx[lo]) / h
        return float(A * ky[lo] + B * ky[hi] + ((A**3 - A) * y2[lo] + (B**3 - B) * y2[hi]) * (h * h) / 6.0)

    c = [_Cable(NS) for _ in range(nc)]
    c0 = c[0]
    for k in range(NS):
        c0.w1[k] = 0.0 if k in (0, N) else w1[k] + deriv(thet, k / N) / arcl
        th = thet(k / N)
        co, si = math.cos(th), math.sin(th)
        c0.w2[k] = w2[k] * co + w3[k] * si
        c0.w3[k] = -w2[k] * si + w3[k] * co
        c0.a1[k] = a1[k]
        c0.a2[k] = a2[k] * co + a3[k] * si
        c0.a3[k] = (0.0, -math.cos(beta_), -math.sin(beta_)) if k == N else -a2[k] * si + a3[k] * co
        c0.d[k] = c0.a2[0] if k == 0 else -_unit(c0.a1[k] * c0.w1[k] + c0.a2[k] * c0.w2[k])
        c0.bl[k] = bl[k]
    c0.w2[0] = c0.w3[0] = 0.0

    state = dict(dev=0.0, alarm=False)
    inner, outer = np.zeros(NS), np.zeros(NS)

    # ------------------------------------------------------------------ ``normd``: the surface developed into its plane
    def normd(cn):
        cc = c[cn]
        ta1, ta2, tbl, td = np.zeros((NS, 2)), np.zeros((NS, 2)), np.zeros((NS, 2)), np.zeros((NS, 2))
        dal, theta = np.zeros(NS), np.zeros(NS)
        ta1[0], ta2[0] = (0.0, 1.0), (1.0, 0.0)
        dal[0] = math.acos(min(1.0, max(-1.0, float(cc.a1[0] @ cc.d[0]))))
        td[0] = -(ta1[0] * math.cos(dal[0]) + ta2[0] * math.sin(dal[0]))
        for i in range(1, NS):
            s = dbase[i] if cn == 0 else float(np.linalg.norm(cc.bl[i] - cc.bl[i - 1]))
            wbar = -(cc.w3[i - 1] + cc.w3[i]) / 2.0
            dth = s * wbar
            theta[i] = theta[i - 1] + dth
            tb = theta[i - 1] + dth / 2.0
            ln = s if abs(wbar) < 1e-6 else abs(2.0 * math.sin(dth / 2.0) / wbar)
            ta1[i] = ta1[i - 1] * math.cos(dth) + ta2[i - 1] * math.sin(dth)
            ta2[i] = -ta1[i - 1] * math.sin(dth) + ta2[i - 1] * math.cos(dth)
            tbl[i] = tbl[i - 1] + (ln * math.sin(tb), ln * math.cos(tb))
            dal[i] = math.acos(min(1.0, max(-1.0, float(cc.a1[i] @ cc.d[i]))))
            td[i] = ta1[i] * math.cos(dal[i]) - ta2[i] * math.sin(dal[i])
        ell = ct["side"]

        def circle(rrd, dd, rra, aa, wbar):
            q = dd[0] ** 2 + dd[1] ** 2
            if wbar > 1e-6:
                mp = rra + (1.0 / wbar) * aa
                along, crossed = dd[0] * (mp[0] - rrd[0]) + dd[1] * (mp[1] - rrd[1]), dd[1] * (mp[0] - rrd[0]) + dd[0] * (-mp[1] + rrd[1])
                return (1.0 / (q * wbar**2)) * (along * wbar**2 + math.sqrt(wbar**2 * (q + 2.0 * q * ell * wbar - (crossed**2 - q * ell**2) * wbar**2)))
            wbar = abs(wbar)
            mp = rra - (1.0 / wbar + ell) * aa
            along, crossed = dd[0] * (mp[0] - rrd[0]) + dd[1] * (mp[1] - rrd[1]), dd[1] * (mp[0] - rrd[0]) + dd[0] * (-mp[1] + rrd[1])
            return (along * wbar**2 - math.sqrt(wbar**2 * (q - crossed**2 * wbar**2))) / (q * wbar**2)

        def tangent(i, j):
            wbar = -(cc.w3[j] + cc.w3[i]) / 2.0
            co = math.cos(1.5 * math.pi - dal[i])
            return co / wbar + math.sqrt((1.0 / wbar + ell) ** 2 + (1.0 / wbar) ** 2 * (-1.0 + co**2))

        for i in range(NS):
            rrd, dd = tbl[i], td[i]
            if i == 0 or i == N or abs(dal[i] - 0.5 * math.pi) < 1e-4:
                cc.normd[i] = ell
                continue
            back = dal[i] > 0.5 * math.pi
            dist, distold = (0.0, 0.0), (0.0, 0.0)
            j = i - 1 if back else i + 1
            while (j >= 0) if back else (j <= N):
                aa, rra = ta2[j], tbl[j]
                dist = _cdistance(rrd, rra, dd, aa)
                if dist[0] > 0.0:
                    if dist[0] > ell:
                        wbar = -(cc.w3[j] + cc.w3[j + 1 if back else j - 1]) / 2.0
                        if abs(wbar) > 1e-6:
                            cc.normd[i] = circle(rrd, dd, rra, aa, wbar)
                        else:
                            cc.normd[i] = distold[1] + (dist[1] - distold[1]) * (ell - distold[0]) / (dist[0] - distold[0])
                        cc.primcut[i] = 0.0
                        break
                    if back and j == 0:
                        cc.normd[i], cc.primcut[i] = dist[1], dist[0]
                        break
                    if not back and j == N:
                        cc.normd[i], cc.primcut[i] = dist[1], -dist[0]
                    distold = dist
                else:
                    cc.normd[i], cc.primcut[i] = tangent(i, j), 0.0
                    break
                j += -1 if back else 1
        cc.normd[N] = ell
        edge = tbl + td * cc.normd[:, None]
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))])
        cc.wedposout[:] = run / run[-1]
        if cn == 0:
            inner[:] = [_to_cylinder(cc.bl[i], cc.d[i], rhoout) for i in range(NS)]
        if cn == nc - 1:
            outer[:] = [_to_cylinder(cc.bl[i], cc.d[i], rhoout) for i in range(NS)]
        return tbl, td

    # ------------------------------------------------------------------ ``chckgen``: do generators cross inside the cable
    def chckgen(cn, tbl, td):
        cc = c[cn]
        w12 = np.sqrt(cc.w1**2 + cc.w2**2)
        wmax = max(0.0, float(np.max(np.abs(w12))))
        for i in range(1, NS):
            hit = False
            for j in range(NS):
                if j == i:
                    continue
                _, t = _cdistance(tbl[i], tbl[j], td[i], -td[j])
                for reach in [cc.normd[i]] + ([inner[i]] if cn == 0 else []) + ([outer[i]] if cn == nc - 1 else []):
                    hit = hit or (0.0 < t and (abs(t - reach) < _TOL or t < reach))
            if hit:
                state["dev"] += w12[i] * dbase[i]
                if w12[i] > wmax * _CRIT:
                    state["alarm"] = True
        for i in range(1, NS):
            for k in (i - 1, 0):
                s = float(np.linalg.norm(cc.bl[k] - cc.bl[i]))
                t = float(np.linalg.norm((cc.bl[k] + cc.d[k] * cc.normd[k]) - (cc.bl[i] + cc.d[i] * cc.normd[i])))
                if t < 0.2 * s:
                    cc.primcut[i] = 999.0

    def whole(pc):  # the cable has its width here, or the section is only flagged
        return abs(pc) < _TOL or abs(pc - 999.0) < _TOL

    # ------------------------------------------------------------------ ``surf2cab``: the four corners
    def surf2cab(cn):
        cc = c[cn]
        for i in range(NS):
            ang = math.asin((ct["top"] - ct["bottom"]) / (2.0 * cc.normd[i]))
            c1 = cc.bl[i].copy()
            pc = cc.primcut[i]
            if whole(pc):
                c2 = cc.bl[i] + cc.d[i] * cc.normd[i]
                c3 = c2 + cc.a3[i] * (-ct["top"] * math.cos(ang)) + cc.d[i] * (-math.sin(ang) * ct["top"])
            else:
                m = 0 if pc > 0.0 else N
                c2 = cc.bl[0] + cc.d[0] * pc
                wd = ct["bottom"] + (ct["top"] - ct["bottom"]) * (pc / cc.normd[m])
                c3 = c2 + cc.a3[m] * (-wd * math.cos(ang)) + cc.d[i] * (-math.sin(ang) * wd)
            c4 = c1 + cc.a3[i] * (-ct["bottom"] * math.cos(ang)) + cc.d[i] * (-math.sin(ang) * ct["bottom"])
            d_ang = math.atan2(c4[1] - c1[1], c4[0] - c1[0]) + 0.5 * math.pi
            if d_ang < math.atan2(c1[1], c1[0]):
                d = cc.d[i]
                qa, qb, qc = d[0] ** 2 + d[1] ** 2, 2.0 * (d[0] * c4[0] + d[1] * c4[1]), c4[0] ** 2 + c4[1] ** 2 - rho**2
                tt = (-qb + _root(qb * qb - 4.0 * qa * qc, 4.0 * qa * rho**2)) / (2.0 * qa)
                c1, c2, c3, c4 = c1 + d * tt, c2 + d * tt, c3 + d * tt, c4 + d * tt
                if d_ang > math.atan2(c4[1], c4[0]):
                    ex, ey = c1[0] - c4[0], c1[1] - c4[1]
                    qa, qb, qc = ex * ex + ey * ey, 2.0 * (ex * c4[0] + ey * c4[1]), c4[0] ** 2 + c4[1] ** 2 - rho**2
                    tt = (-qb + _root(qb * qb - 4.0 * qa * qc, 4.0 * qa * rho**2)) / (2.0 * qa)
                    dl = tt * math.sqrt(qa)
                    dd = (rho - math.sqrt(rho * rho - dl * dl / 4.0)) / math.cos(ang)
                    c1, c2, c3, c4 = c1 + d * dd, c2 + d * dd, c3 + d * dd, c4 + d * dd
            cc.cq[i] = (c1, c2, c3, c4)

    # ------------------------------------------------------------------ ``wedgeconfig`` and ``cableconfig``: the next cable
    def step_over(prev_bl, prev_d, prev_a3, ang, bot, d_for_p):
        d = prev_d * math.cos(2.0 * ang) + prev_a3 * (-math.sin(2.0 * ang))
        a3n = prev_a3 * math.cos(2.0 * ang) + prev_d * math.sin(2.0 * ang)
        px = prev_bl[0] + bot * (-math.cos(ang) * prev_a3[0] - math.sin(ang) * d_for_p[0])
        py = prev_bl[1] + bot * (-math.cos(ang) * prev_a3[1] - math.sin(ang) * d_for_p[1])
        q = d[0] ** 2 + d[1] ** 2
        delta = (d[0] * px + d[1] * py - math.sqrt(-((d[1] * px - d[0] * py) ** 2) + q * rho**2)) / q
        return d, a3n, prev_bl + prev_a3 * (-bot * math.cos(ang)) + prev_d * (-bot * math.sin(ang)) + d * (-delta)

    def next_cable(cn):
        p, cc = c[cn - 1], c[cn]
        for i in range(NS):
            if whole(p.primcut[i]):
                ang = math.asin((ct["top"] - ct["bottom"]) / (2.0 * p.normd[i]))
            else:
                ang = math.asin((((ct["top"] - ct["bottom"]) / 2.0) * p.primcut[i] / ct["side"]) / p.normd[i])
            # the far side of the cable before (ROXIE's "wedge" frame); its p uses the new cable's d, still zero there
            wd, wa3, wbl = step_over(p.bl[i], p.d[i], p.a3[i], ang, ct["bottom"], np.zeros(3))
            grow = wt["bottom"] * _allure(i / N)
            if whole(p.primcut[i]):
                ang = math.asin((wt["top"] * _allure(p.wedposout[i]) - grow) / (2.0 * p.normd[i]))
            else:
                ang = math.asin((-grow) / (2.0 * p.normd[i]))
            cc.d[i], cc.a3[i], cc.bl[i] = step_over(wbl, wd, wa3, ang, grow, wd)
        cc.a1[0] = (0.0, 0.0, 1.0)
        for k in range(1, N):
            cc.a1[k] = _unit((cc.bl[k + 1] - cc.bl[k]) + (cc.bl[k] - cc.bl[k - 1]))
        cc.a1[N] = (-1.0, 0.0, 0.0)
        for k in range(NS):
            cc.a2[k] = _cross(cc.a3[k], cc.a1[k])
        for k in range(N):
            d1, d3 = (cc.a1[k + 1] - cc.a1[k]) / dbase[k + 1], (cc.a3[k + 1] - cc.a3[k]) / dbase[k + 1]
            cc.w1[k] = 0.0 if k == 0 else -float(cc.a2[k] @ d3)
            cc.w2[k] = float(cc.a1[k] @ d3)
            cc.w3[k] = float(cc.a2[k] @ d1)
        d1 = (cc.a1[N - 1] * (1.0, -1.0, -1.0) - cc.a1[N]) / dbase[N]
        d3 = (cc.a3[N - 1] * (-1.0, 1.0, 1.0) - cc.a3[N]) / dbase[N]
        cc.w1[N], cc.w2[N], cc.w3[N] = -float(cc.a2[N] @ d3), float(cc.a1[N] @ d3), float(cc.a2[N] @ d1)
        cc.w1[0] = cc.w2[0] = cc.w3[0] = 0.0

    with np.errstate(divide="ignore", invalid="ignore"):  # parallel generators: ROXIE divides by zero there too, and compares
        for cn in range(nc):
            try:
                if cn:
                    next_cable(cn)
                chckgen(cn, *normd(cn))
                surf2cab(cn)
            except ValueError as err:  # a square root or an arc sine outside its range, where ROXIE goes on with NaN
                raise ValueError(f"cos_theta_end: cable {cn} of {nc} cannot be placed ({err}): the block does not fit between phi and the mid-plane, or the cable does not reach the mandrel") from err

    corners = np.array([cc.cq for cc in c])
    if section is not None:
        sec = 1e3 * np.asarray(section, float)
        if sec.shape != (nc, 4, 2):
            raise ValueError(f"cos_theta_end: section is (cables, 4, 2), the corners c1 .. c4 of each of the {nc} cables, not {sec.shape}")
        if dang:  # given where the multipole's block is; the construction is in the dipole's position
            sec = sec @ np.array([[math.cos(dang), math.sin(dang)], [-math.sin(dang), math.cos(dang)]])
        corners[:, 0, :, :2] = sec
    if insulation is not None:  # ``darbouxnudist``: from the insulated cable to the bare one
        ins2, ins1 = (1e3 * float(v) for v in insulation)  # ROXIE: ins1 on the wide sides, ins2 on the narrow ones
        ang = math.atan((ct["top"] - ct["bottom"]) / (2.0 * ct["side"]))
        f1, f2, f3 = ins2 * (1.0 - math.sin(ang)), ins2 * (1.0 + math.sin(ang)), ins1 / math.cos(ang)
        un = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        k1, k2, k3, k4 = (corners[:, :, k] for k in range(4))
        d1, d2, d3, d4 = un(k2 - k1), un(k3 - k2), un(k4 - k3), un(k1 - k4)
        corners = np.stack([k1 + d1 * f1 - d4 * f3, k2 - d1 * f1 + d2 * f3, k3 + d3 * f2 - d2 * f3, k4 - d3 * f2 + d4 * f3], axis=2)
    if dang:  # back from the dipole's position to the multipole's
        co, si = math.cos(-dang), math.sin(-dang)
        x, y = corners[..., 0].copy(), corners[..., 1].copy()
        corners[..., 0], corners[..., 1] = x * co - y * si, x * si + y * co
    info = dict(type="cos_theta_end", source="ROXIE coil_ (differential-geometry coil end)", cables=nc, radius=float(radius), phi_rad=float(phi), alpha_rad=float(alpha), beta_rad=float(beta), b=float(b), order=order,
                cable=[float(v) for v in cable], wedge=None if wedge is None else [float(v) for v in wedge], insulation=None if insulation is None else [float(v) for v in insulation],
                knots_rad=[float(v) for v in knots], n=N, poles=int(poles), outer_radius=1e-3 * rhoout, base_line_length=1e-3 * arcl)  # fmt: skip
    return CosThetaEnd(corners=1e-3 * corners, base=1e-3 * base, step=1e-3 * dbase, torsion=1e3 * np.array([cc.w1 for cc in c]), normal=1e3 * np.array([cc.w2 for cc in c]),
                       geodesic=1e3 * np.array([cc.w3 for cc in c]), cut=np.array([cc.primcut for cc in c]), deviation=float(state["dev"]), alarm=bool(state["alarm"]), natural_beta=natbeta, info=info)  # fmt: skip


def cos_theta_block_end(block, radius, beta, b, order=2.0, n=20, knots=(0.0, 0.0, 0.0, 0.0), wedge=None, poles=1, outer_radius=None):
    """The coil end of a block of the 2D cross-section. block: the turns of ``cross_section.cos_theta_block`` (the
    first at the mid-plane side), on the mandrel of ``radius`` (m). The end is built from the block's last turn, as
    in ROXIE: phi is where the line of that turn's insulated face towards the pole meets the mandrel and alpha
    that line's angle (ROXIE's DPOSX2 and DINKX2); the cable is the insulated one, and the first section is the
    block's own corners. Cable 0 of the result is the block's LAST turn. For ``poles`` > 1 the block is the one next
    to the pole at the azimuth pi / (2 poles). The other arguments as ``cos_theta_end``; the corners returned are
    the bare cable's.

    One thing is not ROXIE's: at the first station the bare corners are the 2D block's own. ROXIE takes the
    insulation off the 2D block's insulated corners there by its 3D rule, which for a keystoned cable is not its
    2D rule (1.6 um apart for a cable of 15.1 mm width, 0.33 mm keystone and 0.12 / 0.15 mm insulation; nothing for
    a cable without keystone); taking the 2D corners makes the straight part of a coil its 2D cross-section."""
    cab = block[0].cable
    ins = np.array([t.corners(True) for t in block])[::-1][:, [3, 2, 1, 0]]  # from the pole; c1 .. c4
    p, q = ins[0, 0], ins[0, 1]
    d = (q - p) / np.linalg.norm(q - p)
    pd = float(p @ d)
    disc = pd * pd - float(p @ p) + float(radius) ** 2
    if disc < 0.0:
        raise ValueError("cos_theta_block_end: the last turn's face does not meet the mandrel of this radius")
    m = p + (-pd + math.sqrt(disc)) * d
    dims = (2.0 * float(cab.half(-cab.ins_width, True)), 2.0 * float(cab.half(cab.width + cab.ins_width, True)), cab.width + 2.0 * cab.ins_width)
    end = cos_theta_end(len(block), radius, math.atan2(m[1], m[0]), math.atan2(d[1], d[0]), beta, b, dims, order=order, n=n, knots=knots, wedge=wedge,
                        insulation=(cab.ins_width, cab.ins_thick) if (cab.ins_width or cab.ins_thick) else None, poles=poles, outer_radius=outer_radius, section=ins)  # fmt: skip
    end.corners[:, 0, :, :2] = np.array([t.corners(False) for t in block])[::-1][:, [3, 2, 1, 0]]
    return end


class CosThetaTurn(_Open):
    """One turn of a cos-theta coil as a path of ``coils.Winding``: the cable's middle line through ROXIE's points,
    from the middle of the straight part on the side x > 0 along +z, over the end to the side x < 0, back along
    the straight part, over the other end and back to where it started. For an end with ``poles`` > 1 the two
    sides are the two sides of the pole at the azimuth pi / (2 poles): the turn's far side is the mirror image of
    its near side in the plane through the axis at that azimuth (x = 0 for a dipole, the plane at 45 degrees for
    a quadrupole). The two ends are mirror images of each other
    (ROXIE's connection side is not built), and the turn is a path with two ends that meet: its terminals are at
    the cut, and nothing here joins it to the next turn (``coils.Magnet``'s joints do).

    end: a ``CosThetaEnd``; cable: which of its cables (0 the one at the pole). straight: m, from the coil's middle
    (z = 0) to the start of the end.
    The line is the mean of the cable's four corners at each station and the vector across the tape points from the
    middle of the mandrel side to the middle of the outer side (made perpendicular to the line): a sheet of the
    cable's width on this path is the cable's mid-plane. ``sheet``'s n_along: elements along the whole turn, equally
    long, on a curve through ROXIE's stations that keeps straight what is straight (piecewise cubic, monotone
    between stations); ``stations()`` gives the stations themselves."""

    def __init__(self, end, cable=0, straight=0.0, terminal=None):
        self.end, self.cable, self.straight = end, int(cable), float(straight)
        P = end.roxie_points(self.straight)[self.cable]  # (stations, 4, 3)
        r, b = P.mean(axis=1), 0.5 * (P[:, 1] + P[:, 2] - P[:, 0] - P[:, 3])
        self.width = float(np.linalg.norm(b[0]))
        two = math.pi / int(end.info.get("poles", 1))  # twice the pole's azimuth: the mirror in the plane through the axis there
        mx = np.array([[math.cos(two), math.sin(two), 0.0], [math.sin(two), -math.cos(two), 0.0], [0.0, 0.0, 1.0]])
        if int(end.info.get("poles", 1)) == 1:
            mx = np.diag([-1.0, 1.0, 1.0])  # exactly, as before
        mz, back = np.array([1.0, 1.0, -1.0]), slice(-2, None, -1)
        R = np.concatenate([r, r[back] @ mx, (r[1:] @ mx) * mz, r[back] * mz])
        B = np.concatenate([b, b[back] @ mx, (b[1:] @ mx) * mz, b[back] * mz])
        keep = np.concatenate([[True], np.linalg.norm(np.diff(R, axis=0), axis=1) > 1e-12])
        self._R, self._B = R[keep], B[keep]
        self._L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self._R, axis=0), axis=1))])
        # the turn is closed: a few stations of the other end of the line on either side give the cut its slopes
        k, Lt = 3, self._L[-1]
        Lw = np.concatenate([self._L[-1 - k : -1] - Lt, self._L, self._L[1 : 1 + k] + Lt])
        wrap = lambda v: np.concatenate([v[-1 - k : -1], v, v[1 : 1 + k]])
        self._r, self._b = PchipInterpolator(Lw, wrap(self._R)), PchipInterpolator(Lw, wrap(self._B))
        self.length = float(sum(np.linalg.norm(np.diff(self.frame(np.linspace(a, e, 9))[0], axis=0), axis=1).sum() for a, e in zip(self._L[:-1], self._L[1:], strict=True)))
        self._terminal(terminal)

    def stations(self):
        """(r, b): the middle line's points (m) at ROXIE's stations round the turn and the vectors across the
        cable there, their length the cable's width."""
        return self._R.copy(), self._B.copy()

    def frame(self, L):
        """(r, t, b) at the lengths L (m) along the polygon through the stations: position, unit tangent, unit
        vector across the cable."""
        L = np.asarray(L, float).reshape(-1)
        r, t = self._r(L), self._r(L, 1)
        t = t / np.linalg.norm(t, axis=1, keepdims=True)
        b = self._b(L)
        b = b - np.sum(b * t, axis=1, keepdims=True) * t
        return r, t, b / np.linalg.norm(b, axis=1, keepdims=True)

    def _line(self, n_along):
        q = np.linspace(0.0, 1.0, int(n_along) + 1)
        return (q, *self.frame(q * self._L[-1]))

    def info(self):
        return dict(type="CosThetaTurn", end=self.end.info, cable=self.cable, straight=self.straight, length_m=self.length, width_m=self.width, terminal_m=self.terminal)
