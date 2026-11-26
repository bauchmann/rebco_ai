"""Ring-kernel integrals: against the old code (tests/unit/data/em2d_axi_reference.json, old-code commit
291f50c) and, independently of it, against closed forms, a Neumann double-line-integral quadrature, finite
differences of the flux function and the Cartesian kernel in the flat limit. Nothing in the independent part is
checked against a rearrangement of its own formula.

Tolerance against the old code: the same formulae in the same order, so rtol 1e-10 (five orders above the
differences between maths libraries; scipy's elliptic integrals are the same Cephes code on every platform).
atol covers entries that vanish (psi and B_r on the axis).

One documented difference. The old code formed the mutual inductance of two rings from elliptic integrals at
every modulus k, which loses 16 eps / k^4 of relative accuracy (two terms of size 1/k cancel to k^3). This code
sums a series for k^2 < 0.2 instead and is accurate to 1e-15 there (checked below against 60-digit arithmetic).
So where k is small the OLD value is the one that is off, by up to that bound: one entry of the reference set
(k^2 = 0.0048) differs by 1.1e-10, where the bound is 1.5e-10. Entries that go through m are therefore compared
to 1e-10 plus four times the old code's bound. The ring field has the same history (B_r lost 30 eps / k^4 in
the old code): one entry (a point 1 um from the axis, k^2 = 8e-4) differs by 4.8e-9, where the bound is 1e-8;
field entries are compared to 1e-10 plus four times that bound.
The Galerkin matrix is assembled with a Gauss order graded by distance (default) and with the old uniform order
(graded=False); both are compared with the old code, and with each other further down.
"""

import json
from decimal import Decimal, getcontext
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.kernels import log2d as kc
from rebco_ai.kernels import ring as ka

REF = json.loads((Path(__file__).parent / "data" / "em2d_axi_reference.json").read_text())
E, PTS = np.array(REF["E"]), np.array(REF["pts"])
close = lambda a, b, atol=0.0: np.testing.assert_allclose(a, b, rtol=1e-10, atol=atol)
EPS = np.finfo(float).eps


def old_noise(r1, r2, dz):
    """four times the old code's relative rounding error in m, 16 eps / k^4; at most everything"""
    k2 = 4 * r1 * r2 / ((r1 + r2) ** 2 + dz**2)
    return np.minimum(64 * EPS / np.maximum(k2, 1e-30) ** 2, 1.0)


def close_m(got, ref, r1, r2, dz, atol=0.0, noise=1.0):
    got, ref = np.asarray(got), np.asarray(ref)
    fin = np.isfinite(ref)
    assert np.array_equal(np.isfinite(got), fin)
    err = np.abs(got[fin] - ref[fin])
    bound = (atol + (1e-10 + np.minimum(noise * old_noise(r1, r2, dz), 1.0)) * np.abs(ref))[fin]
    assert np.all(err <= bound), f"worst {np.max(err / np.maximum(bound, 1e-300)):.2f} x the tolerance"


# ------------------------------------------------------------------------------------- against the old code
def test_matrices_match_the_old_code():
    zc, rc = 0.5 * (E[:, 0] + E[:, 2]), 0.5 * (E[:, 1] + E[:, 3])
    cen = (rc[:, None], rc[None, :], zc[:, None] - zc[None, :])
    sh = np.array([0.06, 0, 0.06, 0])
    cen_sh = (rc[:, None], rc[None, :], zc[:, None] - zc[None, :])  # the direct term dominates the image sum
    for graded in (True, False):
        close_m(ka.potential_matrix_axi(E, graded=graded), REF["P"], *cen)
        close_m(ka.potential_matrix_axi(E, order=8, graded=graded), REF["P_order8"], *cen)
        close_m(ka.potential_matrix_axi(E + sh, images=kc.Images.half_even_x(), graded=graded), REF["P_half_even"], *cen_sh)
        close_m(ka.potential_matrix_axi(E + sh, images=kc.Images.half_odd_x(), graded=graded), REF["P_half_odd"], *cen_sh)
    pe = (PTS[:, 1, None], rc[None, :], PTS[:, 0, None] - zc[None, :])
    for graded in (True, False):
        bz, br = ka.field_matrix_axi(PTS[:, 0], PTS[:, 1], E, graded=graded)
        close_m(bz, REF["Bz"], *pe, atol=1e-13, noise=2.0)  # 30 eps / k^4 against the 16 eps / k^4 of m
        close_m(br, REF["Br"], *pe, atol=1e-13, noise=2.0)
        bz, br = ka.field_matrix_axi(PTS[:, 0] + 0.06, PTS[:, 1], E + sh, images=kc.Images.half_even_x(), graded=graded)
        close_m(bz, REF["Bz_half_even"], *pe, atol=1e-13, noise=2.0)
        close_m(br, REF["Br_half_even"], *pe, atol=1e-13, noise=2.0)
    close_m(ka.psi_points_axi(PTS[:, 0], PTS[:, 1], E), REF["psi"], PTS[:, 1, None], rc[None, :], PTS[:, 0, None] - zc[None, :], atol=1e-18)
    a = (E[:, None, 1], E[None, :, 3], E[:, None, 0] - E[None, :, 2])
    close_m(ka.m_ring(*a), REF["m_ring"], *a)


# ------------------------------------------------------------------------------------- independent checks
def L_thin_ring(a, rho):
    """Thin ring of radius a carrying a surface current, wire cross-section of geometric mean distance rho."""
    return a * (np.log(8.0 * a / rho) - 2.0)


# ----------------------------------------------------------------- the filament kernel

@pytest.mark.parametrize("a,rho", [(1.0, 1e-3), (1.0, 1e-6), (1.0, 1e-9),
                                   (1e-2, 1e-6), (1e3, 1e-3), (1e5, 1e-3)])
def test_self_term_matches_thin_ring_inductance(a, rho):
    """m(a, a, rho) is the thin-ring self-inductance. Holds over ten decades of a/rho only because k'^2 is
    formed from the differences; computed as 1 - k^2 this returns inf beyond a/rho ~ 1e8.

    The tolerance carries (rho/a)^2 because the *reference* is asymptotic in rho/a, not because the kernel is
    approximate: the measured discrepancy is 0.2 (rho/a)^2 at every point tested."""
    assert m_rel(ka.m_ring(a, a, rho), L_thin_ring(a, rho)) < 1e-12 + (rho / a) ** 2


def m_rel(x, y):
    return abs(x / y - 1.0)


def test_ring_field_keeps_its_relative_accuracy_at_any_distance():
    """(Bz, Br) of a ring to 1e-12 RELATIVE from 1e-3 to 1e4 radii away and down to 1e-4 radii from the axis,
    against 60-digit arithmetic. The elliptic-integral forms alone lose 30 eps / k^4 in B_r (every digit for
    k^2 below 1e-7) and 4 eps / k^2 in B_z. Measured: 1e-15 on the series branch, 7e-14 on the elliptic one."""
    rng = np.random.default_rng(1)
    worst = {True: 0.0, False: 0.0}
    for _ in range(1500):
        a = 10 ** rng.uniform(-2, 0)
        pr = a * 10 ** rng.uniform(-4, 1)
        dz = a * 10 ** rng.uniform(-3, 4) * rng.choice([-1, 1])
        series = 4 * a * pr / ((a + pr) ** 2 + dz * dz) < 0.2
        (bz, br), (ez, er) = ka.ring_b(a, 0.0, pr, dz), b_60_digits(a, pr, dz)
        worst[series] = max(worst[series], m_rel(float(bz), ez), m_rel(float(br), er))
    assert worst[True] < 1e-14 and worst[False] < 1e-12
    # far from a band the field operator inherits that accuracy, graded or not (no split, plain Gauss)
    f, pz, pr = np.array([3.0, 0.05, 3.004, 0.05]), 0.002, 0.05
    v, w = np.polynomial.legendre.leggauss(16)
    ref = 0.004 * sum(0.5 * wj * np.array(b_60_digits(0.05, pr, pz - (3.0 + 0.5 * (vj + 1.0) * 0.004))) for vj, wj in zip(v, w, strict=True))
    for graded in (True, False):
        bz, br = ka.field_matrix_axi(np.array([pz]), np.array([pr]), f[None], graded=graded)
        assert m_rel(bz[0, 0], ref[0]) < 1e-12 and m_rel(br[0, 0], ref[1]) < 1e-12, graded


def neumann_mutual(a1, a2, dz, n=200000):
    """M / mu0 of two coaxial filaments by the Neumann double line integral, reduced to one dimension:
    M = (a1 a2 / 2) int_0^{2 pi} cos(psi) / sqrt(a1^2 + a2^2 - 2 a1 a2 cos psi + dz^2) dpsi.
    Independent of the elliptic-integral form entirely."""
    psi = (np.arange(n) + 0.5) * (2.0 * np.pi / n)
    f = np.cos(psi) / np.sqrt(a1 ** 2 + a2 ** 2 - 2.0 * a1 * a2 * np.cos(psi) + dz ** 2)
    return 0.5 * a1 * a2 * f.sum() * (2.0 * np.pi / n)


@pytest.mark.parametrize("a1,a2,dz", [(1.0, 1.0, 0.5), (1.0, 2.0, 0.0), (1.0, 0.3, 1.7),
                                      (0.5, 0.52, 0.01), (2.0, 1.0, -0.8)])
def test_mutual_against_neumann_quadrature(a1, a2, dz):
    assert m_rel(ka.m_ring(a1, a2, dz), neumann_mutual(a1, a2, dz)) < 1e-6


PI60 = Decimal("3.14159265358979323846264338327950288419716939937510582097494")


def _ring_60_digits(a1, a2, dz):
    """(a1, a2, dz, den, k, K, E) in 60-digit decimal arithmetic, K and E by the arithmetic-geometric mean:
    K = pi / (2 agm(1, k')), E = K (1 - sum 2^(n-1) c_n^2), c_0 = k. The formulae below are those of the
    elliptic branches of m_ring and ring_b; with 60 digits their cancellation at small k costs nothing."""
    getcontext().prec = 60
    a1, a2, dz = Decimal(float(a1)), Decimal(float(a2)), Decimal(float(dz))
    den = (a1 + a2) ** 2 + dz * dz
    k = (4 * a1 * a2 / den).sqrt()
    a, b, c = Decimal(1), (((a1 - a2) ** 2 + dz * dz) / den).sqrt(), k
    s, p = c * c / 2, Decimal(1)
    while abs(c) > Decimal(10) ** -55:
        a, b, c = (a + b) / 2, (a * b).sqrt(), (a - b) / 2
        s += p * c * c
        p *= 2
    K = PI60 / (2 * a)
    return a1, a2, dz, den, k, K, K * (1 - s)


def m_60_digits(a1, a2, dz):
    a1, a2, dz, _den, k, K, E = _ring_60_digits(a1, a2, dz)
    return float((a1 * a2).sqrt() * ((2 / k - k) * K - (2 / k) * E))


def b_60_digits(a, pr, dz):
    """(Bz, Br) at radius pr, dz above a ring of radius a"""
    a, pr, dz, den, _k, K, E = _ring_60_digits(a, pr, dz)
    d2 = (a - pr) ** 2 + dz * dz
    bz = (K + (a * a - pr * pr - dz * dz) / d2 * E) / (2 * PI60 * den.sqrt())
    br = dz / (pr * 2 * PI60 * den.sqrt()) * (-K + (a * a + pr * pr + dz * dz) / d2 * E)
    return float(bz), float(br)


def test_mutual_keeps_its_relative_accuracy_at_any_separation():
    """m to 1e-12 RELATIVE over thirteen decades of separation and seven of radius ratio, against 60-digit
    arithmetic. The elliptic-integral form alone loses 16 eps / k^4: everything, once the rings are 1e4 radii
    apart. Measured: 1e-15 on the series branch (k^2 < 0.2), 9e-14 on the elliptic branch (worst just above
    k^2 = 0.2, where the bound is 9e-14)."""
    rng = np.random.default_rng(0)
    assert m_rel(m_60_digits(1.0, 1.0, 0.5), 0.8853876172095555) < 1e-15  # the reference itself, at k ~ 1
    worst = {True: 0.0, False: 0.0}
    for _ in range(1500):
        a1 = 10 ** rng.uniform(-3, 0)
        a2 = a1 * 10 ** rng.uniform(-6, 1)
        dz = a1 * 10 ** rng.uniform(-9, 4) * rng.choice([-1, 1])
        series = 4 * a1 * a2 / ((a1 + a2) ** 2 + dz * dz) < 0.2
        worst[series] = max(worst[series], m_rel(float(ka.m_ring(a1, a2, dz)), m_60_digits(a1, a2, dz)))
    assert worst[True] < 1e-14 and worst[False] < 1e-12
    # continuity across the branch point, and the leading term far away: m -> pi a1^2 a2^2 / (2 d^3)
    lo, hi = ka.m_ring(1.0, 1.0, np.sqrt(4 / 0.2 - 4) * np.array([1 + 1e-9, 1 - 1e-9]))
    assert m_rel(lo, hi) < 1e-8
    assert m_rel(ka.m_ring(0.3, 0.2, 1e4), np.pi * 0.09 * 0.04 / (2 * 1e12)) < 1e-8


@pytest.mark.parametrize("a,dz", [(1.0, 0.0), (1.0, 0.7), (0.2, -0.3)])
def test_field_on_axis(a, dz):
    """Bz on the axis has the elementary closed form; Br must vanish there identically."""
    Bz, Br = ka.ring_b(a, 0.0, 0.0, dz)
    assert m_rel(Bz, a * a / (2.0 * (a * a + dz * dz) ** 1.5)) < 1e-12
    assert abs(Br) < 1e-300


@pytest.mark.parametrize("pr,pz", [(0.4, 0.2), (1.3, -0.6), (0.97, 0.03), (2.5, 1.1)])
def test_field_is_the_curl_of_the_potential(pr, pz):
    """B_r = -(1/r) dpsi/dz, B_z = (1/r) dpsi/dr with psi = r A_theta, by central differences.
    This ties ring_b and ring_a_theta together; an error in either one alone breaks it."""
    a, h = 1.0, 1e-5
    psi = lambda r, z: r * ka.ring_a_theta(a, 0.0, r, z)
    dpsi_dz = (psi(pr, pz + h) - psi(pr, pz - h)) / (2 * h)
    dpsi_dr = (psi(pr + h, pz) - psi(pr - h, pz)) / (2 * h)
    Bz, Br = ka.ring_b(a, 0.0, pr, pz)
    assert m_rel(Br, -dpsi_dz / pr) < 2e-6
    assert m_rel(Bz, dpsi_dr / pr) < 2e-6


def test_flat_limit_of_the_filament_kernel():
    """The flat-limit self-test, run on the difference so that it does not drown in cancellation."""
    errs = [ka.flat_limit_error(a) for a in (1e1, 1e2, 1e3, 1e4, 1e6)]
    assert errs[-1] < 1e-14
    assert all(b <= 10 * a for a, b in pairwise(errs))          # monotone to machine precision


# ----------------------------------------------------------------- the Galerkin element integral

def brute_pp(e, f, n=400):
    """int_e int_f m by plain tensor midpoint quadrature. Only valid for well-separated segments."""
    u = (np.arange(n) + 0.5) / n
    ez = e[0] + u * (e[2] - e[0]); er = e[1] + u * (e[3] - e[1])
    fz = f[0] + u * (f[2] - f[0]); fr = f[1] + u * (f[3] - f[1])
    Le = np.hypot(e[2] - e[0], e[3] - e[1]); Lf = np.hypot(f[2] - f[0], f[3] - f[1])
    M = ka.m_ring(er[:, None], fr[None, :], ez[:, None] - fz[None, :])
    return M.mean() * Le * Lf


@pytest.mark.parametrize("e,f", [
    ((0.0, 1.0, 0.0, 1.004), (0.01, 1.0, 0.01, 1.004)),
    ((0.0, 1.0, 0.0, 1.004), (0.0, 1.02, 0.0, 1.024)),
    ((-0.002, 0.5, 0.002, 0.5), (0.0, 0.53, 0.004, 0.54)),
])
def test_galerkin_against_brute_quadrature(e, f):
    assert m_rel(ka.seg_seg_axi(np.array(e), np.array(f)), brute_pp(e, f)) < 1e-6


@pytest.mark.parametrize("a,w", [(1.0, 4e-3), (0.25, 4e-3), (1.0, 1e-4)])
def test_self_integral_reproduces_the_strip_inductance(a, w):
    """The self term carries no geometric-mean-distance input, yet must reproduce the inductance of a ring of
    strip cross-section, whose GMD is w exp(-3/2). This is the check that the singular split works: the
    singularity is taken from the closed-form Cartesian self-integral, and the GMD comes out rather than in."""
    e = np.array([0.0, a - 0.5 * w, 0.0, a + 0.5 * w])
    L = ka.seg_seg_axi(e, e, order=16) / (w * w)
    assert m_rel(L, L_thin_ring(a, w * np.exp(-1.5))) < 1e-12 + 0.1 * (w / a) ** 2


@pytest.mark.parametrize("a,w", [(1.0, 4e-3), (0.25, 4e-3)])
def test_self_integral_is_converged_at_low_order(a, w):
    """Order 8 already saturates: the remainder's log singularity has an antisymmetric coefficient, so its
    leading contribution cancels on integration. If this ever starts drifting with order, the subtraction in
    seg_seg_axi has stopped matching the kernel's local behaviour."""
    e = np.array([0.0, a - 0.5 * w, 0.0, a + 0.5 * w])
    vals = [ka.seg_seg_axi(e, e, order=n) / (w * w) for n in (8, 16, 32)]
    assert max(abs(v / vals[0] - 1.0) for v in vals) < 1e-8


def _winding(nt, ne, grade=0.0, r0=0.02, pitch=0.15e-3, w=4e-3):
    """nt bands of width w along z at radii r0 + j pitch, ne elements each, refined towards the edges"""
    s = np.linspace(-1, 1, ne + 1)
    u = 0.5 * ((1 - grade) * s + grade * np.sin(0.5 * np.pi * s) + 1)
    z = 0.2e-3 + w * u
    return np.vstack([np.column_stack([z[:-1], np.full(ne, r0 + j * pitch), z[1:], np.full(ne, r0 + j * pitch)]) for j in range(nt)])


@pytest.mark.parametrize("name, mesh", [
    ("tight pancake", _winding(6, 20)), ("edge-refined pancake", _winding(6, 20, 0.78)),
    ("next to the axis", _winding(5, 16, 0.5, r0=1e-3)), ("long solenoid", _winding(1, 150, 0.0, r0=0.05, w=2.0)),
])  # fmt: skip
def test_graded_gauss_order_matches_the_uniform_rule(name, mesh):
    """The default assembly gives distant pairs the Gauss order they need (3 to 8 points per segment instead
    of 12 x 13), by their distance to the nearest singularity of the kernel: the other band, or its image in
    the axis. Every entry must agree with the uniform rule to 1e-12 relative (measured 2e-15 to 2e-14), with a
    mirror included; and a low ``order`` caps the graded orders too."""
    im = kc.Images.half_even_x()
    Pg, Pu = ka.potential_matrix_axi(mesh, images=im), ka.potential_matrix_axi(mesh, images=im, graded=False)
    assert np.max(np.abs(Pg / Pu - 1.0)) < 1e-12, name
    assert np.array_equal(ka.potential_matrix_axi(mesh[:30], mesh[30:60], order=3), ka.potential_matrix_axi(mesh[:30], mesh[30:60], order=3, graded=True))
    P3 = ka.potential_matrix_axi(mesh[:30], order=3)
    assert 1e-9 < np.max(np.abs(P3 / Pu[:30, :30] - 1.0)) or name == "long solenoid"  # order 3 is visibly coarser
    # the field operators at the element centres, graded against uniform: 1e-12 of |B| (measured 5e-14)
    zc, rc = 0.5 * (mesh[:, 0] + mesh[:, 2]), 0.5 * (mesh[:, 1] + mesh[:, 3])
    g, u = ka.field_matrix_axi(zc, rc, mesh, images=im), ka.field_matrix_axi(zc, rc, mesh, images=im, graded=False)
    scale = np.abs(u[0]) + np.abs(u[1])
    assert np.max(np.abs(g[0] - u[0]) / scale) < 1e-12 and np.max(np.abs(g[1] - u[1]) / scale) < 1e-12, name


@pytest.mark.parametrize("e,f", [
    ((0.0, 0.05, 4e-3, 0.05), (3.0, 0.05, 3.004, 0.05)),  # two turns of a long solenoid, 60 radii apart
    ((0.0, 0.3, 0.0, 0.304), (0.02, 0.002, 0.024, 0.003)),  # a small band near the axis inside a large one
    ((0.0, 0.03, 4e-3, 0.03), (0.03, 0.03, 0.034, 0.0305)),  # ordinary neighbours a few lengths apart
])  # fmt: skip
def test_distant_entries_are_accurate_to_rounding(e, f):
    """Far entries of the potential matrix to 1e-12 RELATIVE, against a 16 x 16 Gauss rule over the 60-digit
    kernel. Two things would put a noise floor under them, and a floor under the distant entries is what no
    low-rank compression can get below: the singular split left on in the far field (the research code had
    that, 3.5e-8, until 2026-11-06), and the cancellation in m at small k (up to 3e-9 for the first pair, which the
    research code still has). Measured here: 1e-15 to 2e-14."""
    e, f = np.array(e), np.array(f)
    u, w = np.polynomial.legendre.leggauss(16)
    u, w = 0.5 * (u + 1.0), 0.5 * w
    ref = sum(wi * wj * m_60_digits(e[1] + ui * (e[3] - e[1]), f[1] + vj * (f[3] - f[1]), e[0] + ui * (e[2] - e[0]) - f[0] - vj * (f[2] - f[0]))
              for ui, wi in zip(u, w, strict=True) for vj, wj in zip(u, w, strict=True))  # fmt: skip
    ref *= np.hypot(e[2] - e[0], e[3] - e[1]) * np.hypot(f[2] - f[0], f[3] - f[1])
    for graded in (True, False):
        assert m_rel(ka.potential_matrix_axi(e[None], f[None], graded=graded)[0, 0], ref) < 1e-12, graded
    assert m_rel(ka.seg_seg_axi(e, f), ref) < 1e-12


def test_flat_limit_of_the_galerkin_integral():
    """P_axi / (2 pi a_bar) -> P_cart as the radius grows: the generalisation reduces to the existing code.

    On DIFFERENCES of two separations, not on values. The absolute entry keeps the logarithmic gauge freedom
    of 2D inductance -- P_axi / (2 pi a_bar) - P_cart grows like (L_e L_f / 2 pi) ln 8 a_bar, reaching a
    relative error of 2.0 at a = 1e4 m. That constant multiplies (sum I)^2 and cancels in any difference.
    """
    w, dz1, dz2 = 4e-3, 0.01, 0.04
    errs = []
    for a in (1.0, 1e2, 1e4):
        e = np.array([0.0, a - 0.5 * w, 0.0, a + 0.5 * w])
        f1 = np.array([dz1, a - 0.5 * w, dz1, a + 0.5 * w])
        f2 = np.array([dz2, a - 0.5 * w, dz2, a + 0.5 * w])
        cart = (kc.seg_seg(e[0], e[1], e[2], e[3], f1[0], f1[1], f1[2], f1[3])
                - kc.seg_seg(e[0], e[1], e[2], e[3], f2[0], f2[1], f2[2], f2[3]))
        axi = (ka.seg_seg_axi(e, f1) - ka.seg_seg_axi(e, f2)) / (2.0 * np.pi * a)
        errs.append(m_rel(axi, cart))
    assert errs[0] < 1e-3 and errs[1] < 1e-6 and errs[2] < 1e-9
    assert errs[2] < errs[1] < errs[0]


# ------------------------------------------------- the field and the flux function of a band
#
# These two are implemented with DIFFERENT singular subtractions (seg_field_axi removes a line current plus a
# second log that the line current does not carry; seg_psi_axi removes a_0 G), so making them reproduce each
# other through B = curl psi / r, and making seg_psi_axi reproduce seg_seg_axi's self term, checks both.

def brute_field(pz, pr, f, n=2000001):
    u = (np.arange(n) + 0.5) / n
    qz = f[0] + u * (f[2] - f[0]); qr = f[1] + u * (f[3] - f[1])
    Bz, Br = ka.ring_b(qr, qz, pr, pz)
    Lf = np.hypot(f[2] - f[0], f[3] - f[1])
    return Bz.mean() * Lf, Br.mean() * Lf


def brute_psi(pz, pr, f, n=2000001):
    u = (np.arange(n) + 0.5) / n
    qz = f[0] + u * (f[2] - f[0]); qr = f[1] + u * (f[3] - f[1])
    Lf = np.hypot(f[2] - f[0], f[3] - f[1])
    return (ka.m_ring(qr, pr, pz - qz) / (2.0 * np.pi)).mean() * Lf


BAND = np.array([0.0, 1.0, 0.0, 1.004])                       # a 4 mm radial band at z = 0, radius 1 m


@pytest.mark.parametrize("pz,pr", [(0.01, 1.0), (0.05, 1.02), (0.3, 0.5), (2.0, 0.01), (0.0, 0.0)])
def test_band_field_against_brute_quadrature(pz, pr):
    """Off the band both the field and the flux function are smooth, so midpoint quadrature is a fair reference.
    (0, 0) is on the axis, where the log subtraction must be switched off -- left on it costs nine digits."""
    bz, br = ka.seg_field_axi(pz, pr, BAND)
    rz, rr = brute_field(pz, pr, BAND)
    assert m_rel(bz, rz) < 1e-9
    assert abs(br - rr) <= 1e-9 * abs(rr)
    psi, rpsi = ka.seg_psi_axi(pz, pr, BAND), brute_psi(pz, pr, BAND)
    assert abs(psi - rpsi) <= 1e-9 * abs(rpsi)              # psi == 0 identically on the axis: an absolute test


def test_band_field_on_axis_closed_form():
    """A radial band seen from the axis integrates elementarily:
    int a^2 / (2 (a^2 + c^2)^{3/2}) da = (1/2)[ln(a + sqrt(a^2 + c^2)) - a / sqrt(a^2 + c^2)].
    No elliptic integrals, no quadrature -- and Br must vanish on the axis identically."""
    r1, r2 = 0.3, 0.8
    f = np.array([0.0, r1, 0.0, r2])
    for c in (0.0, 0.2, 1.5):
        F = lambda a: 0.5 * (np.log(a + np.hypot(a, c)) - a / np.hypot(a, c))
        ref = F(r2) - F(r1)
        assert m_rel(ka.seg_field_axi(c, 0.0, f)[0], ref) < 1e-9        # one 0.5 m band seen from 0.3 m away:
        assert m_rel(ka.seg_field_axi(c, 0.0, f, order=12)[0], ref) < 1e-14   # order 8 is tuned for a mesh,
        assert ka.seg_field_axi(c, 0.0, f)[1] == 0.0                          # where L_f << d


@pytest.mark.parametrize("tilt", [0.0, 0.3, 1.0, 3.0])
def test_band_self_field_is_converged_at_low_order(tilt):
    """The diagonal entry, where the second subtraction earns its place. Subtracting only the line current leaves
    a ln d and the value creeps with order at FIRST order (2.8806e-3 -> 2.9557e-3 from n = 4 to n = 128 on the
    untilted band); with it, order 4 is already flat to ten digits. If this starts drifting with order, the
    second subtraction has stopped matching the ring's near field."""
    w, a = 4e-3, 1.0
    dz = tilt * w
    f = np.array([-0.5 * dz, a - 0.5 * w, 0.5 * dz, a + 0.5 * w])
    vals = [ka.seg_field_axi(0.0, a, f, order=n) for n in (4, 8, 16, 32)]
    assert max(m_rel(v[0], vals[0][0]) for v in vals) < 1e-8
    if tilt:
        assert max(m_rel(v[1], vals[0][1]) for v in vals) < 1e-6


def test_psi_vanishes_on_the_axis():
    """psi = r A_theta, so it is identically zero on r = 0 whatever the source. m_ring's own 2/k terms are inf
    there, which is why it carries a zero-radius guard."""
    assert ka.seg_psi_axi(0.0, 0.0, BAND) == 0.0
    assert ka.m_ring(1.0, 0.0, 0.5) == 0.0


@pytest.mark.parametrize("pz,pr", [(0.01, 1.05), (0.3, 0.5), (0.05, 1.2)])
def test_band_field_is_the_curl_of_the_band_flux(pz, pr):
    """Bz = (1/r) dpsi/dr, Br = -(1/r) dpsi/dz for the integrated band, by central differences. The two sides
    are built from different singular subtractions, so an error in either alone breaks this."""
    h = 1e-6
    dpr = (ka.seg_psi_axi(pz, pr + h, BAND) - ka.seg_psi_axi(pz, pr - h, BAND)) / (2 * h)
    dpz = (ka.seg_psi_axi(pz + h, pr, BAND) - ka.seg_psi_axi(pz - h, pr, BAND)) / (2 * h)
    bz, br = ka.seg_field_axi(pz, pr, BAND)
    assert m_rel(dpr / pr, bz) < 1e-8
    assert m_rel(-dpz / pr, br) < 1e-8


def test_potential_matrix_is_the_integral_of_the_point_flux():
    """P[e, f] = int_e 2 pi psi_f ds_e, which ties potential_matrix_axi to psi_points_axi.

    Off the diagonal a single Gauss rule on e suffices. ON the diagonal psi_f has an interior log kink along e,
    so the outer rule must be composite: it then converges to P[e, e] to 1e-12 (and it was this check, with the
    composite rule converging to a value 1.1 % away, that caught seg_psi_axi adding the a(ln 8a - 2) constant
    both inside the remainder and again outside it)."""
    E = np.array([[0.0, 1.0, 0.0, 1.004], [0.01, 1.0, 0.01, 1.004], [0.0, 1.02, 0.004, 1.024]])
    P = ka.potential_matrix_axi(E, order=16)
    u, w = np.polynomial.legendre.leggauss(16); u = 0.5 * (u + 1.0); w = 0.5 * w
    for i in range(len(E)):
        Le = np.hypot(E[i, 2] - E[i, 0], E[i, 3] - E[i, 1])
        for nseg in (1, 256):
            tot = 0.0
            for j in range(nseg):
                s = (j + u) / nseg
                qz = E[i, 0] + s * (E[i, 2] - E[i, 0]); qr = E[i, 1] + s * (E[i, 3] - E[i, 1])
                tot = tot + (w[:, None] * ka.psi_points_axi(qz, qr, E, order=16)).sum(axis=0) / nseg
            row = 2.0 * np.pi * tot * Le
            off = [j for j in range(len(E)) if j != i]
            assert np.max(np.abs(row[off] / P[i, off] - 1.0)) < 1e-9
            if nseg > 1:
                assert m_rel(row[i], P[i, i]) < 1e-10


def test_flat_limit_of_the_band_field():
    """seg_field_axi -> kernels.seg_field as the radius grows, at a point off the band. The error falls like the
    curvature parameter (distance / radius), one order per two decades of a.

    Not at a point ON the band: there the Cartesian side-averaged tangential field is exactly zero by symmetry
    while the ring's own field is not, so there is no relative limit to take -- the band's self field is a
    curvature effect, which is the whole reason the axisymmetric kernel is needed."""
    w = 4e-3
    errs = []
    for a in (1.0, 1e2, 1e4, 1e6):
        f = np.array([0.0, a - 0.5 * w, 0.0, a + 0.5 * w])
        pz, pr = 0.0, a + w
        bz, _ = ka.seg_field_axi(pz, pr, f)
        cz, _ = kc.seg_field(pz, pr, f[0], f[1], f[2], f[3])
        errs.append(m_rel(bz, cz))
    assert errs[0] < 2e-2 and errs[-1] < 1e-7
    assert all(b < a for a, b in pairwise(errs))


def test_z_mirror_reproduces_the_full_geometry():
    """A mirror about z = 0 with the current keeping its sign (Images.half_even_x) is the solenoid symmetry.
    Meshing half the geometry with that image must reproduce the full mesh exactly, for the potential matrix,
    the field and the flux function; and no mirror in r is accepted at all."""
    full = np.array([[-0.02, 0.5, 0.0, 0.5], [0.0, 0.5, 0.02, 0.5]])
    half = full[1:]
    im = kc.Images.half_even_x()
    pz = np.array([0.0, 0.03, 0.1]); pr = np.array([0.2, 0.55, 0.6])
    bf = ka.field_matrix_axi(pz, pr, full)
    bh = ka.field_matrix_axi(pz, pr, half, images=im)
    assert np.allclose(bf[0].sum(axis=1), bh[0].sum(axis=1), rtol=1e-12)
    assert np.allclose(bf[1].sum(axis=1), bh[1].sum(axis=1), rtol=1e-12, atol=1e-14)
    pf = ka.psi_points_axi(pz, pr, full).sum(axis=1)
    ph = ka.psi_points_axi(pz, pr, half, images=im).sum(axis=1)
    assert np.allclose(pf, ph, rtol=1e-12)
    assert ka.potential_matrix_axi(full).sum() == pytest.approx(
        2.0 * ka.potential_matrix_axi(half, images=im).sum(), rel=1e-9)
    with pytest.raises(ValueError):
        ka.axi_terms(kc.Images.quarter_odd())


# ------------------------------------------------------------------ the double layer of the iron's boundary
def _brute_dl(pz, pr, f, nz, nr, k):
    """D_k by adaptive quadrature of the kernel itself: no split, no closed form"""
    from scipy.integrate import quad

    L = np.hypot(f[2] - f[0], f[3] - f[1])

    def integrand(u):
        Bz, Br = ka.ring_b(pr, pz, f[1] + u * (f[3] - f[1]), f[0] + u * (f[2] - f[0]))
        return (-Br * nz + Bz * nr) * ((1 - u) if k == 0 else u) * L

    s = ((pz - f[0]) * (f[2] - f[0]) + (pr - f[1]) * (f[3] - f[1])) / L**2
    return quad(integrand, 0, 1, points=[s] if 0 < s < 1 else None, epsabs=1e-15, epsrel=1e-13, limit=400)[0]


def _brute_dl_field(pz, pr, f, nz, nr, k, d):
    """(B_z, B_r) = ((1/r) dD/dr, -(1/r) dD/dz) by Richardson-extrapolated differences of the brute-force D"""
    der = lambda fun, h: (4 * (fun(h / 2) - fun(-h / 2)) / h - (fun(h) - fun(-h)) / (2 * h)) / 3
    h = 0.02 * d
    hr = min(h, 0.45 * pr)
    return (der(lambda e: _brute_dl(pz, pr + e, f, nz, nr, k), hr) / pr, -der(lambda e: _brute_dl(pz + e, pr, f, nz, nr, k), h) / pr)


DL_EDGE = np.array([0.0, 1.0, 0.8, 1.6])  # an edge of unit length, 1 to 1.6 lengths from the axis, slanted
DL_N = np.array([-0.6, 0.8])


@pytest.mark.parametrize("pz,pr", [(0.9, 1.0), (0.3, 1.3), (0.45, 1.25), (0.4, 1.31), (2.5, 0.4), (-0.6, 3.0), (0.9, 0.025), (0.2, 1e-4), (30.0, 12.0)])
def test_double_layer_value_against_brute_force(pz, pr):
    """D_1 and D_2 against adaptive quadrature of the kernel, at points far, near (within the split), very near
    (0.04 edge lengths off the edge), and next to the axis."""
    (D1, D2), _ = ka.dl_linear_axi(np.array([pz]), np.array([pr]), DL_EDGE, DL_N[0], DL_N[1], want_grad=False)
    b1, b2 = (_brute_dl(pz, pr, DL_EDGE, DL_N[0], DL_N[1], k) for k in (0, 1))
    scale = abs(b1) + abs(b2)
    assert D1[0] == pytest.approx(b1, abs=1e-9 * scale + 1e-18)
    assert D2[0] == pytest.approx(b2, abs=1e-9 * scale + 1e-18)


@pytest.mark.parametrize("pr", [1.0, 0.25, 2.5e-2, 2.5e-3, 2.5e-4, 1e-5])
def test_double_layer_field_is_right_at_any_radius(pr):
    """The field of the double layer at a point about 1.3 edge lengths from the edge, from a radius of one edge
    length down to 1e-5. The research code was 44 % off at 2.5e-4 and returned 3200 instead of -0.09 at 1e-5:
    it differenced a remainder whose coefficients go like sqrt(r). Reference: differences of the brute-force D,
    good to about 1e-8 of the field."""
    pz = 0.9
    d = float(ka._seg_point_dist(np.array(pz), np.array(pr), DL_EDGE))
    _, ((B1z, B1r), (B2z, B2r)) = ka.dl_linear_axi(np.array([pz]), np.array([pr]), DL_EDGE, DL_N[0], DL_N[1])
    for k, (bz, br) in enumerate(((B1z, B1r), (B2z, B2r))):
        rz, rr = _brute_dl_field(pz, pr, DL_EDGE, DL_N[0], DL_N[1], k, d)
        scale = np.hypot(rz, rr)
        assert bz[0] == pytest.approx(rz, abs=3e-7 * scale)
        assert br[0] == pytest.approx(rr, abs=3e-7 * scale)


def test_double_layer_field_on_the_axis_and_just_off_it():
    """On the axis B_z = 2 D / r^2 and B_r = 0; the value must join the off-axis branch continuously (the
    research code's on-axis branch was 1e-4 off for this edge)."""
    pz = np.array([0.9, 0.9, 0.9, -0.5])
    pr = np.array([0.0, 1e-7, 1e-3, 0.0])
    _, ((B1z, B1r), (B2z, _)) = ka.dl_linear_axi(pz, pr, DL_EDGE, DL_N[0], DL_N[1])
    e = 1e-3
    for i in (0, 3):
        assert B1z[i] == pytest.approx(2 * _brute_dl(pz[i], e, DL_EDGE, DL_N[0], DL_N[1], 0) / e**2, rel=1e-5)
        assert B2z[i] == pytest.approx(2 * _brute_dl(pz[i], e, DL_EDGE, DL_N[0], DL_N[1], 1) / e**2, rel=1e-5)
        assert B1r[i] == 0.0
    assert B1z[1] == pytest.approx(B1z[0], rel=1e-9) and B1z[2] == pytest.approx(B1z[0], rel=1e-5)
    assert abs(B1r[2]) < 1e-2 * abs(B1z[2])  # B_r ~ r off the axis


def test_double_layer_field_near_the_edge_matches_differences_of_the_value():
    """Inside the near-field split (0.1 to 1 edge lengths off the edge), where the closed forms carry the field:
    against central differences of the function's own D, which is validated above."""
    f, n = DL_EDGE, DL_N
    t = np.array([0.8, 0.6])
    for s, v in ((0.5, 0.1), (0.2, 0.3), (0.9, -0.2), (1.2, 0.5)):
        pz, pr = f[0] + s * t[0] + v * n[0], f[1] + s * t[1] + v * n[1]
        _, ((B1z, B1r), _) = ka.dl_linear_axi(np.array([pz]), np.array([pr]), f, n[0], n[1])
        D = lambda z, r: ka.dl_linear_axi(np.array([z]), np.array([r]), f, n[0], n[1], want_grad=False)[0][0][0]
        h = 1e-4
        der = lambda fun: (8 * (fun(h) - fun(-h)) - (fun(2 * h) - fun(-2 * h))) / (12 * h)
        bz, br = der(lambda e: D(pz, pr + e)) / pr, -der(lambda e: D(pz + e, pr)) / pr
        scale = np.hypot(bz, br)
        assert B1z[0] == pytest.approx(bz, abs=2e-6 * scale) and B1r[0] == pytest.approx(br, abs=2e-6 * scale)


def test_double_layer_self_term_also_on_an_edge_that_ends_on_the_axis():
    """The collocation point on its own edge: the principal value, where only the logarithm is left. On an edge
    of an iron ball's surface that ends at the pole the radius varies from zero to twice its mean; the research
    code's plain Gauss rule was 5e-6 off there (1.3e-4 of the value), and 1e-9 to 4e-8 on ordinary edges."""
    import warnings

    R, th = 0.05, np.pi / 12
    cases = (
        (np.array([-R, 0.0, -R * np.cos(th), R * np.sin(th)]), 1e-9),  # from the pole
        (np.array([R * np.sin(-th / 2), R * np.cos(th / 2), R * np.sin(th / 2), R * np.cos(th / 2)]), 1e-8),  # at the equator
        (np.array([-0.12, 0.2, -0.09, 0.2]), 1e-12),  # an axial edge of a barrel
    )
    for f, tol in cases:
        t = np.array([f[2] - f[0], f[3] - f[1]]) / np.hypot(f[2] - f[0], f[3] - f[1])
        n = np.array([-t[1], t[0]])
        pz, pr = 0.5 * (f[0] + f[2]), 0.5 * (f[1] + f[3])
        (D1, D2), _ = ka.dl_linear_axi(np.array([pz]), np.array([pr]), f, n[0], n[1], want_grad=False)
        with warnings.catch_warnings():  # the adaptive rule reports the logarithm at the break point
            warnings.simplefilter("ignore")
            b1, b2 = (_brute_dl(pz, pr, f, n[0], n[1], k) for k in (0, 1))
        assert D1[0] == pytest.approx(b1, abs=tol * (abs(b1) + abs(b2)) + 1e-15)
        assert D2[0] == pytest.approx(b2, abs=tol * (abs(b1) + abs(b2)) + 1e-15)
