"""The field's derivatives in 2D (``em2d.derivatives``): Cartesian closed forms, and the axisymmetric bands as
sources of the 3D evaluation (``em3d.derivatives.Sources.add_bands``, ``kernels.local3d._band``).

References: the model's own field and harmonics (other kernels, other code paths), the iron's own boundary
kernels edge by edge, closed forms differentiated on power series (``Jet`` of test_em3d_derivatives.py: a
solenoid on its axis, a dipole), brute-force quadrature of a band, Maxwell's equations. Tolerances are stated
with the measured values.
"""

import numpy as np
import pytest
from test_em3d_derivatives import ORDER, Jet, assert_orders, dipole_derivatives, icosphere

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.em2d import derivatives as d2
from rebco_ai.em2d.iron import Iron, IronAxisymmetric, axi_torus_mesh, disc_mesh
from rebco_ai.em3d import derivatives as dv
from rebco_ai.kernels import local3d, log2d, ring, solid
from rebco_ai.materials.bh import BHCurve

OHM = Ohmic(1e-9)


# --------------------------------------------------------------------------------------------- Cartesian
def cart_model(images, iron=None):
    sheets = [Sheet((0.010, -0.002), (0.011, 0.002), OHM, group=0, ne=8), Sheet((0.014, 0.001), (0.016, 0.004), OHM, group=1, ne=6)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=0, weight=-0.4)], images=images, iron=iron, aperture=dict(x0=0.0, y0=0.0, R_ref=0.005, npts=128))


def model_field(m, x, px, py, st=None):
    bx, by = log2d.field_matrix(px, py, m.E, images=m.images)
    Bx, By = MU0 * bx @ m.K(x), MU0 * by @ m.K(x)
    if st is not None:
        bi = m.iron.B_points(st, px, py)
        Bx, By = Bx + bi[0], By + bi[1]
    return np.column_stack([Bx, By])


@pytest.mark.parametrize("images", ["half_odd_x", "quarter_odd", "sector4", "sector6_mirror"])
def test_cartesian_against_the_field_and_the_harmonics(images):
    """Two sheets with mirror or sector images. Order 0 is the model's field (``log2d.field_matrix``: another
    closed form) to 1e-13 (measured 3e-15); the Taylor coefficients about the aperture's centre are the model's
    harmonics, which come from an FFT of the field on the reference circle: 1e-12 of the largest (measured
    1e-14), to n = 9; and the expansion about a point gives the field a tenth of the way to the sheets
    to 1e-9 (0.1^9)."""
    img = dict(half_odd_x=log2d.Images.half_odd_x(), quarter_odd=log2d.Images.quarter_odd(), sector4=log2d.Images.sector(4),
               sector6_mirror=log2d.Images.sector(6, mirror=1.0))[images]  # fmt: skip
    m = cart_model(img)
    x = m.Uinc @ np.array([800.0, -300.0])
    px, py = np.array([0.0, 0.004, -0.02, 0.013, 0.02]), np.array([0.0, 0.003, 0.01, 0.0045, 0.02])
    r = m.field_derivatives(x, px, py, order=ORDER, guard=0.0)
    B = model_field(m, x, px, py)
    assert np.abs(r.B - B).max() < 1e-13 * np.abs(B).max() and r.info["images"] == len(img)
    c = m.harmonics(x, nmax=ORDER + 1)
    assert np.abs(r.multipoles(0.005)[0] - c).max() < 1e-12 * np.abs(c).max()
    dz = 0.1 * r.dmin * np.exp(0.7j)
    Bo = model_field(m, x, px + dz.real, py + dz.imag)
    assert np.all(np.abs(r.taylor(dz) - Bo).max(axis=1) < 1e-9 * np.abs(B).max(axis=1) + 1e-9 * np.abs(B).max())


def test_cartesian_derivatives_are_those_of_an_analytic_function():
    """d/dy = i d/dz: the mixed derivatives follow from the coefficients, div B = 0 and curl B = 0 hold term by
    term (dBx/dx = -dBy/dy, dBx/dy = dBy/dx), and each order is the difference quotient of the one below
    (1e-6: the quotient's own error, with a step of 1e-6 of the distance)."""
    m = cart_model(log2d.Images.half_odd_x())
    x = m.Uinc @ np.array([800.0, -300.0])
    px, py = np.array([0.004, -0.02, 0.02]), np.array([0.003, 0.01, 0.02])
    r = m.field_derivatives(x, px, py, order=5, guard=0.0)
    G = r.gradient()
    np.testing.assert_allclose(G[:, 0, 0], -G[:, 1, 1], rtol=1e-13, atol=0)
    np.testing.assert_allclose(G[:, 0, 1], G[:, 1, 0], rtol=1e-13, atol=0)
    np.testing.assert_allclose(r.derivative(1, 2), -r.derivative(3, 0), rtol=1e-13, atol=0)  # d2/dy2 = -d2/dx2
    for i, j in ((0, 0), (2, 0), (1, 2), (0, 4)):
        e = 1e-6 * r.dmin
        up, dn = m.field_derivatives(x, px + e, py, order=5, guard=0.0), m.field_derivatives(x, px - e, py, order=5, guard=0.0)
        fd = (up.derivative(i, j) - dn.derivative(i, j)) / (2 * e)[:, None]
        assert np.abs(r.derivative(i + 1, j) - fd).max() < 1e-6 * np.abs(fd).max()
    with pytest.raises(ValueError, match="order 6 was not computed"):
        r.derivative(3, 3)


def test_cartesian_iron_edge_by_edge_and_in_a_model():
    """The iron's reaction as segments with a complex density and point terms at their ends.
    One edge, either normal: the single layer and the double layer of each shape function against
    ``IronCartesian.single_field`` / ``double_field``, 1e-13 (measured 2e-16).
    A model with a ring yoke of mu_r = 500: field against ``Iron.B_points`` plus the sheets' (1e-12; measured
    2e-15), and the harmonics with iron (1e-12)."""
    from rebco_ai.em2d.iron import IronCartesian

    met = IronCartesian()
    f1, f2 = np.array([[0.1, 0.2]]), np.array([[0.4, 0.35]])
    za, zb = complex(*f1[0]), complex(*f2[0])
    L = abs(zb - za)
    tau = (zb - za) / L
    px, py = np.array([0.3, 0.0, 0.5]), np.array([0.5, 0.1, 0.2])
    z = px + 1j * py
    bx, by = met.single_field(px[:, None], py[:, None], f1[None], f2[None])
    c, *_ = d2.segments_field(z, [za], [zb], [1.0], 0)
    np.testing.assert_allclose(c[:, 0], (by + 1j * bx)[:, 0], rtol=1e-13)
    for sigma in (1.0, -1.0):
        n = sigma * 1j * tau
        (B1x, B1y), (B2x, B2y) = met.double_field(px[:, None], py[:, None], f1[None], f2[None], np.array([[[n.real, n.imag]]]))
        for Bx, By, a1, a2 in ((B1x, B1y, 1.0, 0.0), (B2x, B2y, 0.0, 1.0)):
            c, *_ = d2.segments_field(z, [za], [zb], [-1j * sigma * (a2 - a1) / L], 0, ZN=[zb, za], CN=[1j * sigma * a2, -1j * sigma * a1])
            np.testing.assert_allclose(c[:, 0], (By + 1j * Bx)[:, 0], rtol=1e-13)
    m = cart_model(log2d.Images.half_odd_x(), Iron(disc_mesh(0.06, nr=6, nt=96, R_in=0.03), BHCurve.linear(500.0), images=log2d.NO_IMAGES))
    x = m.Uinc @ np.array([800.0, -300.0])
    st = m.iron_state(x)
    px, py = np.array([0.0, 0.004, -0.02, 0.02]), np.array([0.0, 0.003, 0.01, 0.02])
    r = m.field_derivatives(x, px, py, order=ORDER, iron_state=st, guard=0.0)
    B = model_field(m, x, px, py, st)
    assert np.abs(r.B - B).max() < 1e-12 * np.abs(B).max() and r.info["iron_edges"] == m.iron.Nb
    assert np.abs(m.field_derivatives(x, px, py, order=2, guard=0.0).B - r.B).max() < 1e-12 * np.abs(B).max()  # the state is found if not given
    c = m.harmonics(x, nmax=ORDER + 1, iron_state=st)
    assert np.abs(r.multipoles(0.005)[0] - c).max() < 1e-12 * np.abs(c).max()


def test_cartesian_shell_discretisation_and_refusal():
    """A cos(theta) shell of 240 segments against its dipole, (mu0 K0 / 2) a^2 / z^2 with the polygon's own area.
    The discrete current jumps at every node; on a uniform mesh what that leaves falls off exponentially with
    the distance in element lengths h: at k lengths order k is within 1e-3 (measured 2e-3 at k = 1, 4e-4 at 2,
    1e-5 at 4, 5e-9 at 8), at 2 lengths order 8 is wrong by a factor of 1e6. The default guard is that rule:
    order k from k lengths, NaN closer, counted and warned. A point on a segment is NaN in every order."""
    N = 240
    th = 2 * np.pi * np.arange(N + 1) / N
    zn = np.exp(1j * th)
    A, B, K = zn[:-1], zn[1:], np.cos(0.5 * (th[:-1] + th[1:]))
    h = abs(B[0] - A[0])
    area = 0.5 * np.sum(A.real * B.imag - B.real * A.imag)
    exact = lambda Z: np.stack([MU0 * area / (2 * np.pi) * (-1) ** n * (n + 1) / Z ** (n + 2) for n in range(ORDER + 1)], axis=1)
    ang = np.random.default_rng(2).uniform(0, 2 * np.pi, 40)
    for k, lim in ((1, 1e-2), (2, 2e-3), (4, 1e-4), (8, 1e-7)):
        Z = (1 + k * h) * np.exp(1j * ang)
        coef, _, _, near = d2.segments_field(Z, A, B, MU0 * K, ORDER)
        err = np.median(np.abs(coef - exact(Z)) / np.abs(exact(Z)), axis=0)
        assert err[k] < lim and near.min() > 0.99 * k
    Z2 = (1 + 2 * h) * np.exp(1j * ang)
    assert np.median(np.abs(d2.segments_field(Z2, A, B, MU0 * K, ORDER)[0] - exact(Z2))[:, 8] / np.abs(exact(Z2))[:, 8]) > 1e4
    # through a model: the guard, the mask, the warning
    m = cart_model(log2d.Images.half_odd_x())
    x = m.Uinc @ np.array([800.0, -300.0])
    hm = m.h[0]
    px, py = np.array([0.0105, 0.0105 + 2.5 * hm * 0.97, 0.0]), np.array([0.0, 0.0, 0.0])
    with pytest.warns(UserWarning, match=r"refused.*1 on an element"):
        r = m.field_derivatives(x, px, py, order=4)
    assert not r.valid[0].any() and np.isnan(r.coef[0]).all() and r.near[0] == 0.0
    assert list(r.valid[1]) == [True, True, True, False, False] and np.isfinite(r.coef[1, :3]).all() and np.isnan(r.coef[1, 3:]).all()
    assert r.valid[2].all() and r.info["refused"] == [1, 1, 1, 2, 2]
    assert m.field_derivatives(x, px[1:], py[1:], order=4, guard=0.0).valid.all()
    with pytest.raises(TypeError, match="unknown arguments"):
        m.field_derivatives(x, px, py, tol=1e-6)


def test_cartesian_applied_field():
    """A uniform applied field is in order 0 when the time is given; an applied potential has no derivatives
    here and is refused rather than left out."""
    m = cart_model(log2d.Images.half_odd_x())
    m.Bext = lambda t: (0.1 * t, 0.2)
    x = m.Uinc @ np.array([800.0, -300.0])
    a, b = m.field_derivatives(x, [0.0], [0.001], order=2, t=3.0), m.field_derivatives(x, [0.0], [0.001], order=2)
    np.testing.assert_allclose(a.B - b.B, [[0.3, 0.2]], rtol=1e-12)
    np.testing.assert_allclose(a.coef[:, 1:], b.coef[:, 1:], rtol=1e-15)
    m.aext = lambda t, xc, yc: 0.0 * xc
    with pytest.raises(NotImplementedError, match="aext"):
        m.field_derivatives(x, [0.0], [0.001], order=2, t=3.0)


# ------------------------------------------------------------------------------------------ axisymmetric
BAND = (0.02, 0.15, 0.06, 0.17)


def brute_band(x0, z1, r1, z2, r2, P, nphi=4000, ns=64):
    """Wc and Wq of ``_band`` by the midpoint rule round the axis and 64 Gauss points along the generator."""
    xs, ws = np.polynomial.legendre.leggauss(ns)
    u, L = 0.5 * (xs + 1), np.hypot(z2 - z1, r2 - r1)
    phi = 2 * np.pi * (np.arange(nphi) + 0.5) / nphi
    z, r = z1 + u * (z2 - z1), r1 + u * (r2 - r1)
    Y = np.stack([r[None, :] * np.cos(phi)[:, None], r[None, :] * np.sin(phi)[:, None], np.broadcast_to(z, (nphi, ns))], axis=2)
    T = solid.irregular(Y - x0, P)
    w = (2 * np.pi / nphi) * (0.5 * ws * L)[None, :]
    ph = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], axis=1)
    return np.einsum("ps,pc,psk->ck", w * r[None, :], ph, T), np.einsum("ps,psk->k", w, T)


@pytest.mark.parametrize("x0", [(0.0, 0.0, 0.01), (0.02, 0.01, 0.03), (0.09, 0.0, 0.05), (0.3, 0.2, 0.1), (3.0, 1.0, 2.0)])
def test_band_against_brute_force_and_the_tolerance(x0):
    """A conical band, all degrees to 9, against 256 000 points on its surface: on the axis, in the bore, at
    half the radius, outside, far away. With the tolerance at 1e-10 within 2e-11 of the largest coefficient of
    the degree, at 1e-6 within 1e-6: the number of points round the axis follows the tolerance AND the degree (at
    M beta = 33 degree 0 is at round-off and degree 9 at 4e-3)."""
    x0 = np.array(x0)
    Wc0, Wq0 = brute_band(x0, *BAND, 9)
    for tol, lim in ((1e-10, 2e-11), (1e-6, 1e-6)):
        Wc, Wq, _ = local3d.band_local(x0, *BAND, 9, tol)
        for n in range(10):
            s = slice(solid.ncx(n - 1), solid.ncx(n))
            sc = np.abs(Wq0[s]).max()  # the current's coefficients vanish in some degrees on the axis: the charge's set the scale
            assert np.abs(Wq[s] - Wq0[s]).max() < lim * sc and np.abs(Wc[:, s] - Wc0[:, s]).max() < lim * max(np.abs(Wc0[:, s]).max(), 0.1 * sc)


def test_band_near_its_surface_field_exact_high_orders_reported():
    """Close to the band the trapezoid rule would need thousands of points and Gauss panels halved towards the
    point take over.
    * The FIELD of the band's current against ``kernels.ring.seg_field_axi`` (elliptic integrals, another route
      altogether) at 2 and 0.3 band lengths: 1e-12 with that kernel at order 32 (measured 1e-15). At 0.02 lengths
      the RING kernel is the one that is off, by 1e-3 at order 16 (KNOWN_ISSUES), while the band's value does not
      move from tol = 1e-11 to 1e-13.
    * The HIGH orders just above a band are what is left of terms that cancel by (length / distance)^order, and a
      surface quadrature cannot give them (``_band``): the evaluation says so. Through ``field_derivatives`` with
      the guard off, tol = 1e-9: from one band length every order is reached and within tol of the result at
      1e-12 (measured 1e-3 tol); at 0.1 lengths orders 0 to 2 are, and orders 4 to 8 are counted as not reached
      with a bound above tol that the measured error stays under (measured error 300 tol at order 8, bound 9e4 tol)."""
    f = np.array(BAND)
    L = np.hypot(f[2] - f[0], f[3] - f[1])
    nrm = np.array([-(f[3] - f[1]), f[2] - f[0]]) / L
    mid = np.array([0.5 * (f[0] + f[2]), 0.5 * (f[1] + f[3])])
    pts = []
    for dist in (2.0, 0.3, 0.02):
        pz, pr = mid + dist * L * nrm
        x0 = np.array([pr * np.cos(0.4), pr * np.sin(0.4), pz])
        pts.append(x0)
        B = solid.to_real(solid.curl(local3d.band_local(x0, *f, 2, 1e-11)[0]))[:, 0] / (4 * np.pi)
        bz, br = ring.seg_field_axi(np.array([pz]), np.array([pr]), f[None, :], order=32)
        if dist > 0.1:
            assert B[2] == pytest.approx(bz[0], rel=1e-12) and np.hypot(B[0], B[1]) == pytest.approx(abs(br[0]), rel=1e-11, abs=1e-12 * abs(bz[0]))
        else:
            tight = solid.to_real(solid.curl(local3d.band_local(x0, *f, 2, 1e-13)[0]))[2, 0] / (4 * np.pi)
            assert B[2] == pytest.approx(tight, rel=1e-12) and abs(ring.seg_field_axi(np.array([pz]), np.array([pr]), f[None, :], order=16)[0][0] / tight - 1.0) > 1e-4
    src = dv.Sources().add_bands(f[:2], f[2:], K=1.0)
    X = np.array([[*(mid[1] + d * L * nrm[1]) * np.array([np.cos(0.4), np.sin(0.4)]), mid[0] + d * L * nrm[0]] for d in (4.0, 1.0, 0.1)])
    ref = dv.field_derivatives(src, X, order=ORDER, tol=1e-12, guard=0.0, relative_to="sum")
    r = dv.field_derivatives(src, X, order=ORDER, tol=1e-9, guard=0.0)
    err = np.stack([np.abs(r.coef[:, :, k * k : (k + 1) ** 2] - ref.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) for k in range(ORDER + 1)], axis=1) / dv._order_size(ref.coef, ORDER)
    assert np.all(r.error_bound[:2] <= 1e-9) and err[:2].max() < 1e-9
    assert np.all(r.error_bound[2, :3] <= 1e-9) and err[2, :3].max() < 1e-9 and np.all(r.error_bound[2, 4:] > 1e-9)
    assert np.all(err[2] <= r.error_bound[2]) and r.info["tolerance_not_reached"][4:] == [1, 1, 1, 1, 1]


def test_axisymmetric_iron_edge_by_edge():
    """The iron's representation as bands: the single layer is the band's current q / mu0, the double layer of
    each shape function a charge on the band and on the circles through its ends. One edge, either normal,
    against ``IronAxisymmetric.single_field`` and ``double_field`` (order 32) at three points: 1e-8 of the
    field (measured 2e-10: the double layer's own quadrature)."""
    met = IronAxisymmetric(order=32)
    f = np.array(BAND)
    L = np.hypot(f[2] - f[0], f[3] - f[1])
    tz, tr = (f[2] - f[0]) / L, (f[3] - f[1]) / L
    grad = lambda W: solid.to_real(solid.grad(W))[:, 0] / (4 * np.pi)
    for pz, pr in ((0.05, 0.09), (0.1, 0.25), (-0.03, 0.02)):
        Wc, Wq, Wn = local3d.band_local(np.array([pr, 0.0, pz]), *f, 2, 1e-12)
        P1, P2 = np.array([pz])[:, None], np.array([pr])[:, None]
        sz, sr = met.single_field(P1, P2, f[None, None, :2], f[None, None, 2:])
        Bs = solid.to_real(solid.curl(Wc))[:, 0] / (4 * np.pi)
        assert Bs[2] == pytest.approx(sz[0, 0], rel=1e-10) and Bs[0] == pytest.approx(sr[0, 0], rel=1e-10)
        for sigma in (1.0, -1.0):
            (B1z, B1r), (B2z, B2r) = met.double_field(P1, P2, f[None, None, :2], f[None, None, 2:], sigma * np.array([[[-tr, tz]]]))
            for (Bz, Br), p1, p2 in (((B1z, B1r), 1.0, 0.0), ((B2z, B2r), 0.0, 1.0)):
                g = sigma * grad(p1 * Wn[0] - p2 * Wn[1] + (p2 - p1) / L * Wq)
                sc = np.hypot(Bz[0, 0], Br[0, 0])
                assert abs(g[2] - Bz[0, 0]) < 1e-8 * sc and abs(g[0] - Br[0, 0]) < 1e-8 * sc and abs(g[1]) < 1e-12 * sc


def solenoid_on_axis(zs, a, z1, z2, K, order=ORDER):
    """B_z = (mu0 K / 2) [ (z - z1) / sqrt(a^2 + (z - z1)^2) - (z - z2) / sqrt(a^2 + (z - z2)^2) ] of a cylindrical
    sheet and its z derivatives to ``order``, on jets: (n, order + 1)."""
    out = []
    for z0 in zs:
        z = Jet.variables(np.array([0.0, 0.0, z0]), order)[2]
        f = ((z - z1) * ((z - z1) * (z - z1) + a * a) ** -0.5 - (z - z2) * ((z - z2) * (z - z2) + a * a) ** -0.5) * (0.5 * MU0 * K)
        al = solid.multi_indices(order)
        out.append(f.derivatives()[(al[:, 0] == 0) & (al[:, 1] == 0)])
    return np.array(out)


def test_solenoid_on_its_axis_all_orders_and_on_a_tilted_axis():
    """A cylindrical sheet of radius 0.1 m and length 0.3 m, 30 bands: B_z on the axis and its z derivatives to
    order 8 against the closed form on jets, at the centre, inside near the end and outside: 1e-9 (measured
    4e-13), with tol = 1e-8 relative to each derivative; odd orders vanish at the centre and are reported so.
    The same solenoid about a tilted axis through another origin is the same field turned: B and its gradient
    at the turned points, 1e-12."""
    a, z1, z2, K = 0.1, -0.15, 0.15, 2.0e5
    ze = np.linspace(z1, z2, 31)
    bands = (np.column_stack([ze[:-1], np.full(30, a)]), np.column_stack([ze[1:], np.full(30, a)]))
    src = dv.Sources().add_bands(*bands, K=K)
    zs = np.array([0.0, 0.11, 0.24, -0.4])
    X = np.column_stack([0 * zs, 0 * zs, zs])
    r = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, guard=0.0)
    ref = solenoid_on_axis(zs, a, z1, z2, K)
    D, al = r.cartesian(), r.indices
    zonly = np.nonzero((al[:, 0] == 0) & (al[:, 1] == 0))[0]
    for i in range(len(zs)):
        for k in range(ORDER + 1):
            sc = np.abs(D[i][:, al.sum(axis=1) == k]).max()
            if i == 0 and k % 2:
                assert np.isinf(r.error_bound[0, k]) and abs(D[i, 2, zonly[k]]) < 1e-9 * 0.5 * MU0 * K / a**k
                continue
            assert abs(D[i, 2, zonly[k]] - ref[i, k]) < 1e-9 * sc and np.abs(D[i, :2, zonly[k]]).max() < 1e-9 * sc
    assert r.info["tolerance_not_reached"] == [0, 1, 0, 1, 0, 1, 0, 1, 0] and r.info["bands"] == 30
    # the same about another axis
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    org = np.array([0.3, -0.1, 0.2])
    Xo = np.array([[0.02, 0.01, 0.05], [0.15, 0.0, 0.2], [0.0, 0.0, 0.1]])
    r0 = dv.field_derivatives(src, Xo, order=2, tol=1e-10, guard=0.0)
    rt = dv.field_derivatives(dv.Sources().add_bands(*bands, K=K, origin=org, axis=R[:, 2]), Xo @ np.column_stack(local3d.axis_frame(R[:, 2])).T + org, order=2, tol=1e-10, guard=0.0)
    F = np.column_stack(local3d.axis_frame(R[:, 2]))
    np.testing.assert_allclose(rt.B, r0.B @ F.T, rtol=0, atol=1e-12 * np.abs(r0.B).max())
    np.testing.assert_allclose(rt.gradient(), np.einsum("ab,nbc,dc->nad", F, r0.gradient(), F), rtol=0, atol=1e-11 * np.abs(r0.gradient()).max())


def axi_model(iron=None):
    sheets = [Sheet((0.0, 0.10), (0.05, 0.10), OHM, group=0, ne=10), Sheet((0.01, 0.12), (0.05, 0.125), OHM, group=1, ne=8)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=0, weight=0.6)], images=log2d.Images.half_even_x(), metric="axi", iron=iron)


@pytest.mark.parametrize("with_iron", [False, True])
def test_axisymmetric_model_against_field_at_and_maxwell(with_iron):
    """A two-layer solenoid with its mirror about z = 0, alone and inside an iron barrel of mu_r = 300.
    ``Model2D.field_derivatives`` at (z, r) returns the 3D result at (r, 0, z): (B_z, B_r) against ``field_at``
    (ring kernels with elliptic integrals; the iron's double layer by its own quadrature) to 1e-12 without iron
    (measured 1e-15) and 1e-8 with (3e-11), B_y = 0, on the axis, in the bore, between the layers and outside;
    div B, curl B and the Laplacian of every component to 1e-9 in every order that does not vanish; the
    derivatives in (z, r) are the x and z derivatives there, checked by a difference of ``field_at``."""
    fe = Iron(axi_torus_mesh(0.16, 0.20, 0.0, 0.08, nr=4, nz=8), BHCurve.linear(300.0), metric="axi") if with_iron else None
    m = axi_model(fe)
    x = m.Uinc @ np.array([1000.0, 600.0])
    st = m.iron_state(x) if with_iron else None
    pz, pr = np.array([0.0, 0.02, 0.07, 0.03, 0.3, 0.02]), np.array([0.0, 0.03, 0.02, 0.11, 0.2, 0.14])
    r = m.field_derivatives(x, pz, pr, order=ORDER, tol=1e-9, iron_state=st, guard=0.0)
    bz, br = m.field_at(x, pz, pr, iron_state=st)
    lim = 1e-8 if with_iron else 1e-12
    assert np.abs(r.B[:, 2] - bz).max() < lim * np.abs(bz).max() and np.abs(r.B[:, 0] - br).max() < lim * np.abs(bz).max() and np.abs(r.B[:, 1]).max() < 1e-14 * np.abs(bz).max()
    assert r.info["bands"] == 2 * (m.Ne + (fe.Nb if with_iron else 0))
    res = r.residuals()
    assert max(res["div"].max(), res["curl"].max(), res["laplace"].max()) < 1e-9
    e = 1e-6
    up, dn = m.field_at(x, pz[1:], pr[1:] + e, iron_state=st), m.field_at(x, pz[1:], pr[1:] - e, iron_state=st)
    G = r.gradient()[1:]
    sc = np.abs(G).max(axis=(1, 2))
    assert np.all(np.abs(G[:, 2, 0] - (up[0] - dn[0]) / (2 * e)) < 1e-5 * sc) and np.all(np.abs(G[:, 0, 0] - (up[1] - dn[1]) / (2 * e)) < 1e-5 * sc)


def test_axisymmetric_sphere_discretisation_refusal_and_the_tree():
    """A sphere of 120 bands with K = sin(theta) is the dipole of its moment outside. At k band lengths order k is
    within 1e-3 (measured 2e-4 at k = 2, 2e-6 at 4, 6e-9 at 8); at 2 lengths order 8 is wrong by 4e4: the default
    guard, order k from k lengths, refuses it. And bands together with triangles: ``method="tree"`` takes the
    triangles into its tree and the bands one by one, the result that of the direct sum (1e-8 at tol = 1e-8)."""
    N = 120
    th = np.pi * np.arange(N + 1) / N
    z, rr = np.cos(th), np.sin(th)
    rr[0] = rr[-1] = 0.0
    h = np.hypot(z[1] - z[0], rr[1] - rr[0])
    K = -np.sin(0.5 * (th[:-1] + th[1:]))
    src = dv.Sources().add_bands(np.column_stack([z[:-1], rr[:-1]]), np.column_stack([z[1:], rr[1:]]), K=K)
    mom = np.sum(K * np.pi * (rr[:-1] ** 2 + rr[:-1] * rr[1:] + rr[1:] ** 2) / 3 * h)
    d = np.random.default_rng(2).normal(size=(8, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    for k, lim in ((2, 2e-3), (4, 2e-5), (8, 1e-7)):
        r = dv.field_derivatives(src, d * (1 + k * h), order=ORDER, tol=1e-9, guard=0.0)
        ref = dipole_derivatives(r.x, np.array([0.0, 0.0, mom]))
        w = np.median([assert_orders(r.cartesian()[i], ref[i], 1e30) for i in range(len(d))], axis=0)
        assert w[k] < lim and (k != 2 or w[8] > 1e3)
    with pytest.warns(UserWarning, match="refused"):
        rg = dv.field_derivatives(src, d * (1 + 2 * h), order=ORDER, tol=1e-9)
    assert rg.valid[:, :2].all() and not rg.valid[:, 3:].any() and rg.near.min() > 1.99
    # bands and triangles together, direct and with the tree
    p, f = icosphere(4)
    v = 0.3 * p[f] + np.array([0.0, 0.0, 2.5])
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    both = src + dv.Sources().add_triangles(v, np.cross([1.0, 0.0, 0.0], n / np.linalg.norm(n, axis=1)[:, None]))
    X = np.array([[0.0, 0.0, 1.6], [0.5, 0.3, 2.0], [1.5, 0.0, 0.5]])
    a, b = dv.field_derivatives(both, X, order=6, tol=1e-10, guard=0.0), dv.field_derivatives(both, X, order=6, tol=1e-8, guard=0.0, method="tree")
    assert b.info["tree"]["cells"] > 1 and b.info["bands"] == N and b.info["triangles"] == len(f)
    assert np.abs(b.coef - a.coef).max() < 1e-8 * np.abs(a.coef).max()
    for k in range(7):
        s = slice(k * k, (k + 1) ** 2)
        assert np.abs(b.coef[:, :, s] - a.coef[:, :, s]).max() < 1e-8 * np.abs(a.coef[:, :, s]).max()
    np.testing.assert_allclose(b.dmin, a.dmin, rtol=1e-12)
    np.testing.assert_allclose(b.near, a.near, rtol=1e-12)


# ------------------------------------------------------------------------------- the expansion about the axis
def reached_error(r, ref, tol):
    """The largest error over the point-orders both evaluations report as reached, relative to the order's size,
    and how many of them there are."""
    size = dv._order_size(ref.coef, r.order)
    err = np.stack([np.abs(r.coef[:, :, k * k : (k + 1) ** 2] - ref.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) for k in range(r.order + 1)], axis=1) / size
    ok = (r.error_bound <= tol) & (ref.error_bound <= 0.01 * tol)
    return float(np.where(ok, err, 0.0).max()), int(ok.sum())


def test_axis_expansion_against_every_band_by_itself():
    """Near an axis all its bands are one expansion about the axis point, shifted exactly to the point. Two
    windings, 200 bands each: one about z with a charge on every band and on its end circles (what the iron's
    boundary data are), one of 2 m radius about a tilted axis through another origin. 60 points within 3 cm of
    the first axis, tol = 1e-8, orders 0 to 8: against every band by itself (``axis_expansion=False``, tol = 1e-11)
    the orders that both report as reached, 81 % of all, are within tol (measured 2e-11). A point at 0.1 m,
    two thirds of the way to the inner winding, was beyond the expansion while its degree stopped at 64; to
    degree 200 it is within it (0.103.0). The points share centres on the axis, so the expansion costs less than
    10 rings per band and point (a recurrence each), where a band by itself takes some 70 kernel evaluations."""
    nb_ = 200
    z1, z2 = np.linspace(-0.5, 0.5, nb_ + 1), np.linspace(-2.0, 2.0, nb_ + 1)
    k = np.arange(nb_)
    src = dv.Sources().add_bands(np.column_stack([z1[:-1], np.full(nb_, 0.15)]), np.column_stack([z1[1:], np.full(nb_, 0.15)]), K=1e5, charge=3e3 * np.sin(k),
                                 rings=10.0 * np.column_stack([np.cos(k), -np.cos(k + 1)]))  # fmt: skip
    src = src + dv.Sources().add_bands(np.column_stack([z2[:-1], np.full(nb_, 2.0)]), np.column_stack([z2[1:], np.full(nb_, 2.0)]), K=3e5, origin=(0.01, 0.0, 0.1), axis=(0.02, -0.01, 1.0))
    rng = np.random.default_rng(0)
    X = np.column_stack([0.03 * rng.uniform(-1, 1, 60), 0.03 * rng.uniform(-1, 1, 60), rng.uniform(-0.8, 0.8, 60)])
    X[0] = 0.0
    X[1] = [0.1, 0.0, 0.2]
    ref = dv.field_derivatives(src, X, order=ORDER, tol=1e-11, guard=0.0, axis_expansion=False)
    r = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, guard=0.0)
    err, n = reached_error(r, ref, 1e-8)
    assert err < 1e-8 and n > 0.75 * r.valid.size
    assert reached_error(dv.field_derivatives(src, X[:2], order=ORDER, tol=1e-8, guard=0.0), ref_subset(ref, 2), 1e-8)[0] < 1e-8
    one = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, guard=0.0, relative_to="sum")
    assert one.info["points_by_axis_expansion"] == 2 * len(X) and one.info["kernel_evaluations"] < 10 * 2 * nb_ * len(X)
    np.testing.assert_allclose(r.dmin, ref.dmin, rtol=1e-12)
    np.testing.assert_allclose(r.near, ref.near, rtol=1e-12)


def test_band_seeds_against_the_band_expansion():
    """The two seeds per degree of the scalar potential about an off-axis point (``_band_seeds``), for a conical
    band with a current, a charge and charges on its end circles, against the full expansion of the same band
    (``local3d.band_local``): s_n^0 = Re (a_y)_n^1 - Im (a_x)_n^1 + q terms, s_n^1 = -(a_y)_n^0 + q terms. Degrees 1
    to 20 at tol = 1e-12, within 1e-10 of the terms' size (measured 2e-14): with the trapezoid rule round the axis,
    where that size is the band's own, and for a centre at a tenth of the band's length with the Gauss panels,
    where the terms of degree 20 cancel by 7e9 and the size says so."""
    N, K, q, g1, g2 = 20, 2.0, 0.7, 0.3, -0.4
    for rc, zc in ((0.8, 0.1), (1.0, 0.42)):
        Wc, Wq, Wn = local3d.band_local(np.array([rc, 0.0, zc]), 0.3, 1.0, 0.5, 1.05, N, tol=1e-13)
        i0, i1 = np.arange(N + 1) * (np.arange(N + 1) + 1) // 2, np.arange(N + 1) * (np.arange(N + 1) + 1) // 2 + 1
        i1[0] = 0
        s0 = K * (Wc[1][i1].real - Wc[0][i1].imag) + q * Wq[i0].real + g1 * Wn[0][i0].real + g2 * Wn[1][i0].real
        s1 = -K * Wc[1][i0].real + q * Wq[i1].real + g1 * Wn[0][i1].real + g2 * Wn[1][i1].real
        gx, gw, goff, rho = local3d.gauss_plan(N, 1e-12, 0)
        b0, b1, a0, a1, t0 = (np.zeros(N + 1) for _ in range(5))
        t1 = np.zeros(N + 1, complex)
        n = dv._band_seeds(rc, zc, 0.3, 1.0, 0.5, 1.05, K, q, g1, g2, N, gx, gw, goff, rho, *local3d.band_plan(N, 1e-12), b0, b1, a0, a1, t0, t1)
        assert n > 0 and np.all(a0[1:] >= np.abs(b0[1:]) * (1 - 1e-12))
        assert np.all(np.abs(b0[1:] - s0[1:]) <= 1e-10 * a0[1:]) and np.all(np.abs(b1[1:] - s1[1:]) <= 1e-10 * a1[1:])
        assert (a0[N] / abs(b0[N]) > 1e8) == (rc == 1.0)


def test_cluster_expansion_against_every_band_by_itself():
    """Off the axis the points are taken in clusters of their meridian plane: one expansion of all the bands of an
    axis about the centre of a cluster (two seeds per degree by quadrature, the others by the recurrence of the
    axial symmetry), shifted exactly to each point and turned to its azimuth. Two windings, 120 bands each: one
    about z with a current that varies along it, a conical one about a tilted axis through another origin with a
    charge on every band and on its end circles. 240 points at 0.77 to 0.93 of the inner winding's radius, at any
    azimuth, orders 0 to 8.

    One pass (tol = 1e-8 relative to the sum of the terms): against every band by itself at 1e-12 the error is
    below tol of that sum in every order (measured 8e-14 at order 0 to 8e-11 at order 8). The outer winding's axis
    takes every point, clusters take more than 100 of the 240 for the inner winding (the others have too few
    neighbours this close to it and go to its bands one by one), and the kernel evaluations are a fifth. With the
    tolerance relative to each order's value: the orders both report as reached are within tol, and the
    expansions reach at least as many as the bands one by one (their terms are those of the scalar potential,
    which cancel less than the vector potential's). Distances and the refusal are those of the bands one by one."""
    nb_, n = 120, 240
    z1 = np.linspace(-0.5, 0.5, nb_ + 1)
    src = dv.Sources().add_bands(np.column_stack([z1[:-1], np.full(nb_, 0.3)]), np.column_stack([z1[1:], np.full(nb_, 0.3)]), K=1e5 * (1 + 0.3 * np.cos(7 * z1[:-1])))
    src = src + dv.Sources().add_bands(np.column_stack([z1[:-1], np.full(nb_, 0.45)]), np.column_stack([z1[1:], np.full(nb_, 0.47)]), K=2e4, charge=3e3 * np.sin(5 * z1[:-1]),
                                       rings=10.0 * np.column_stack([z1[:-1], -z1[:-1]]), origin=(0.01, 0.0, 0.02), axis=(0.02, -0.01, 1.0))  # fmt: skip
    rng = np.random.default_rng(0)
    r, z, ph = rng.uniform(0.23, 0.28, n), rng.uniform(-0.3, 0.3, n), rng.uniform(0.0, 2.0 * np.pi, n)
    X = np.column_stack([r * np.cos(ph), r * np.sin(ph), z])
    ref = dv.field_derivatives(src, X, order=ORDER, tol=1e-12, guard=0.0, relative_to="sum", axis_expansion=False)
    one = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, guard=0.0, relative_to="sum")
    for k in range(ORDER + 1):
        err = np.abs(one.coef[:, :, k * k : (k + 1) ** 2] - ref.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) / ref.sum_abs[:, k]
        assert err.max() < 1e-8, (k, err.max())
    assert one.info["points_by_cluster_expansion"] > 100 and one.info["points_by_axis_expansion"] == n
    assert one.info["kernel_evaluations"] < 0.3 * ref.info["kernel_evaluations"]
    assert "points_by_cluster_expansion" not in dv.field_derivatives(src, X[:20], order=2, tol=1e-6, guard=0.0, relative_to="sum", cluster_expansion=False).info
    np.testing.assert_allclose(one.dmin, ref.dmin, rtol=1e-12)
    np.testing.assert_allclose(one.near, ref.near, rtol=1e-12)
    refv = dv.field_derivatives(src, X[:80], order=ORDER, tol=1e-11, guard=0.0, axis_expansion=False)
    rv = dv.field_derivatives(src, X[:80], order=ORDER, tol=1e-8, guard=0.0)
    err, m = reached_error(rv, refv, 1e-8)
    assert err < 1e-8 and m > 0.25 * rv.valid.size
    assert (rv.error_bound <= 1e-8).sum() >= (dv.field_derivatives(src, X[:80], order=ORDER, tol=1e-8, guard=0.0, axis_expansion=False).error_bound <= 1e-8).sum()
    g = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, relative_to="sum")  # with the guard: refused where the bands one by one refuse
    gr = dv.field_derivatives(src, X, order=ORDER, tol=1e-8, relative_to="sum", axis_expansion=False)
    assert np.array_equal(g.valid, gr.valid) and not g.valid.all()


def ref_subset(r, n):
    return dv.FieldDerivatives(r.x[:n], r.order, r.coef[:n], r.valid[:n], r.dmin[:n], r.near[:n], r.info, r.sum_abs[:n], r.error_bound[:n])


def test_axis_expansion_with_the_iron_of_a_model():
    """The axisymmetric model with its iron barrel and mirror, at points near the axis: with the expansion about
    the axis and with every band by itself, 1e-9 of each order at tol = 1e-9 where both are reached; and
    ``Model2D.field_derivatives`` takes the switch."""
    fe = Iron(axi_torus_mesh(0.16, 0.20, 0.0, 0.08, nr=4, nz=8), BHCurve.linear(300.0), metric="axi")
    m = axi_model(fe)
    x = m.Uinc @ np.array([1000.0, 600.0])
    st = m.iron_state(x)
    pz, pr = np.array([0.0, 0.02, 0.07, -0.04, 0.2]), np.array([0.0, 0.01, 0.02, 0.005, 0.015])
    a = m.field_derivatives(x, pz, pr, order=6, tol=1e-9, iron_state=st, guard=0.0)
    b = m.field_derivatives(x, pz, pr, order=6, tol=1e-11, iron_state=st, guard=0.0, axis_expansion=False)
    err, n = reached_error(a, b, 1e-9)
    assert err < 1e-9 and n > 0.7 * a.valid.size and a.info["points_by_axis_expansion"] > 0 and "points_by_axis_expansion" not in b.info


# ------------------------------------------------------------------------- the guard per source (DECISIONS D41)
def tape_winding(nturn=20, w=0.012, r=0.15, pitch=0.013):
    """A screening-winding-like stack: nturn tapes of width w along z at radius r, one band each."""
    z0 = (np.arange(nturn) - (nturn - 1) / 2) * pitch
    return np.column_stack([z0 - w / 2, np.full(nturn, r)]), np.column_stack([z0 + w / 2, np.full(nturn, r)])


def test_whole_turns_are_not_guarded_and_still_refused_on_the_tape():
    """Twenty turns of 12 mm tape, each one band with a uniform current: their edges are physical, not a mesh's.
    With the default guard the orders above 2 are refused at 2.5 tape widths (order k from k widths); with
    guard=False every order is given there, equal to the numbers with the guard switched off (guard=0), and
    the result counts the unguarded bands. A point ON a tape is still refused in every order, and just above a
    tape the high orders that cannot be had are still reported as not reached (D35 item 4)."""
    z1, z2 = tape_winding()
    w = 0.012
    X = np.array([[0.15 - 2.5 * w, 0.0, 0.004], [0.0, 0.15 - 2.5 * w, -0.03], [0.0, 0.0, 0.0]])
    on = np.array([[0.15, 0.0, 0.0065]])  # the middle of a tape (z = 0 is in the 1 mm gap between two)
    with pytest.warns(UserWarning, match="refused"):
        g = dv.field_derivatives(dv.Sources().add_bands(z1, z2, K=1e5), X, order=ORDER, tol=1e-8)
    assert not g.valid[:2, 3:].any() and g.valid[2].all()
    free = dv.Sources().add_bands(z1, z2, K=1e5, guard=False)
    r = dv.field_derivatives(free, X, order=ORDER, tol=1e-8)
    r0 = dv.field_derivatives(dv.Sources().add_bands(z1, z2, K=1e5), X, order=ORDER, tol=1e-8, guard=0.0)
    assert r.valid.all() and r.info["unguarded_elements"] == 20 and np.all(np.isinf(r.near)) and r.dmin[0] == pytest.approx(2.5 * w, rel=1e-9)
    np.testing.assert_allclose(r.coef, r0.coef, rtol=1e-12, atol=0)
    with pytest.warns(UserWarning, match="1 on an element"):
        ro = dv.field_derivatives(free, on, order=4, tol=1e-8)
    assert not ro.valid.any() and np.isnan(ro.coef).all()
    above = dv.field_derivatives(free, np.array([[0.15 - 0.1 * w, 0.0, 0.0]]), order=ORDER, tol=1e-9)
    assert above.valid.all() and above.info["tolerance_not_reached"][-1] == 1 and np.isfinite(above.coef[:, :, 0]).all()


def test_flags_survive_a_sum_and_reach_the_tree():
    """``+`` keeps each element's flag; triangles added with guard=False do not count for the refusal, through the
    direct sum and through the tree's own search (``FieldTree.nearest``) alike."""
    p, f = icosphere(4)
    v = 0.3 * p[f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    tri = dv.Sources().add_triangles(v, np.cross([1.0, 0.0, 0.0], n / np.linalg.norm(n, axis=1)[:, None]), guard=False)
    both = tri + dv.Sources().add_bands(*tape_winding(), K=1e5)
    assert both.info()["unguarded_elements"] == len(f) and both.info()["bands"] == 20
    h = np.linalg.norm(v[0, 1] - v[0, 0])
    X = np.array([[0.3 + 0.5 * h, 0.0, 0.0], [0.0, 0.0, 0.31]])
    for method in ("direct", "tree"):
        r = dv.field_derivatives(tri, X, order=6, tol=1e-8, method=method)
        assert r.valid.all() and np.all(np.isinf(r.near))
        with pytest.warns(UserWarning, match="refused"):
            assert not dv.field_derivatives(dv.Sources().add_triangles(v, np.zeros((len(f), 3))), X, order=6, tol=1e-8, method=method).valid[0, 1:].all()


def test_models_leave_a_sheet_of_one_element_unguarded():
    """In ``Model2D`` a sheet of ONE element is a whole conductor: both metrics leave it unguarded, while a sheet
    meshed into several elements keeps the guard. Axisymmetric: turns of tape as one-element sheets, all orders at
    2.5 widths; Cartesian: the same with straight tapes. In both the meshed sheet still refuses orders 3 and up at
    2.5 element lengths."""
    w = 0.012
    tapes = [Sheet((z - w / 2, 0.15), (z + w / 2, 0.15), OHM, group=0, ne=1) for z in (np.arange(6) - 2.5) * 0.013]
    meshed = Sheet((-0.04, 0.3), (0.04, 0.3), OHM, group=1, ne=8)
    for metric in ("axi", "cart"):
        m = Model2D(tapes + [meshed], [dict(circuit=0, weight=1.0), dict(circuit=0, weight=0.5)], metric=metric)
        x = m.Uinc @ np.r_[np.full(6, 500.0), 200.0]  # a current per sheet
        pz, pr = np.array([0.0, 0.0]), np.array([0.15 - 2.5 * w, 0.3 - 2.5 * 0.01])
        kw = dict(tol=1e-8) if metric == "axi" else {}
        with pytest.warns(UserWarning, match="refused"):
            r = m.field_derivatives(x, pz, pr, order=ORDER, **kw)
        assert r.valid[0].all(), metric
        assert r.valid[1, :3].all() and not r.valid[1, 3:].any(), metric


# ------------------------------------------------------------------------------------------ frames
def _turn_y(th):
    return np.array([[np.cos(th), 0.0, -np.sin(th)], [0.0, 1.0, 0.0], [np.sin(th), 0.0, np.cos(th)]])


def test_rotated_frame_and_points_off_the_meridian_plane():
    """``FieldDerivatives.rotated`` and ``Model2D.field_derivatives_3d`` on an axisymmetric model of two sheets
    with a mirror, orders 0 to 8, tol = 1e-10, guard off (the points are a band length or more away).

    * A point at azimuth phi: the result at (r, 0, z) turned per point by phi, against the bands evaluated at the
      3D point itself (two routes: the rotation of the 2 k + 1 numbers per order, and the kernels at another
      point). Per order within 1e-11 of the order's largest derivative (measured 7e-16 at order 0 to 4e-14 at
      order 8); phi = 0 is the identity to round-off (1e-13).
    * A frame turned about y (a beam at a crossing angle): d/dx' of order k - 1 by fourth-order differences of the
      rotated results at points displaced along the new x axis (step 0.2 mm), against order k of the rotated
      result, orders 1 to 8: 1e-6 of the order's largest derivative (measured 2e-10 at order 1 to 9e-8 at
      order 8: the differences).
    * Maxwell's equations hold in the new frame to round-off, the tensor is the turned tensor, and the refusals
      are carried over."""
    m = axi_model()
    x = m.Uinc @ np.array([1000.0, 600.0])
    rng = np.random.default_rng(5)
    n = 12
    r_, z_, phi = rng.uniform(0.0, 0.07, n), rng.uniform(-0.04, 0.04, n), rng.uniform(-np.pi, np.pi, n)
    r_[0], phi[1] = 0.0, 0.0  # one point on the axis, one in the plane y = 0
    loc = m.field_derivatives(x, z_, r_, order=ORDER, tol=1e-10, guard=0.0)
    c, s = np.cos(phi), np.sin(phi)
    Q = np.stack([np.stack([c, -s, 0 * c], axis=1), np.stack([s, c, 0 * c], axis=1), np.tile([0.0, 0.0, 1.0], (n, 1))], axis=1)
    X = np.column_stack([r_ * c, r_ * s, z_])
    rot = loc.rotated(Q)
    ref = m.field_derivatives_3d(x, X, order=ORDER, tol=1e-10, guard=0.0)
    np.testing.assert_allclose(rot.x, X, rtol=0, atol=1e-15)
    assert_orders(rot.cartesian(), ref.cartesian(), 1e-11)
    assert np.abs(rot.coef[1] - loc.coef[1]).max() < 1e-13 * np.abs(loc.coef[1]).max()
    res = rot.residuals()
    assert max(res["div"].max(), res["curl"].max()) < 1e-9
    # another frame for all points, and the derivative along its first axis by differences
    F, h = _turn_y(0.015), 2.0e-4
    beam = ref.rotated(F)
    np.testing.assert_allclose(beam.B, ref.B @ F.T, rtol=0, atol=1e-15)
    np.testing.assert_allclose(beam.tensor(2), np.einsum("ab,nbcd,ic,jd->naij", F, ref.tensor(2), F, F), rtol=0, atol=1e-11 * np.abs(ref.tensor(2)).max())
    at = lambda d: m.field_derivatives_3d(x, X + d * F[0], order=ORDER - 1, tol=1e-10, guard=0.0).rotated(F).cartesian()
    diff = (8.0 * (at(h) - at(-h)) - (at(2 * h) - at(-2 * h))) / (12.0 * h)
    D, al = beam.cartesian(), beam.indices
    pos = {tuple(a): j for j, a in enumerate(al)}
    for k in range(1, ORDER + 1):
        low = [a for a in al if a.sum() == k - 1]
        fd = np.stack([diff[:, :, pos[tuple(a)]] for a in low], axis=2)
        ex = np.stack([D[:, :, pos[(a[0] + 1, a[1], a[2])]] for a in low], axis=2)
        assert np.abs(fd - ex).max() < 1e-6 * np.abs(D[:, :, al.sum(axis=1) == k]).max(), k
    # refusals travel with the points
    with pytest.warns(UserWarning, match="refused"):
        near = m.field_derivatives_3d(x, [[0.0995, 0.0, 0.02], [0.0, 0.03, 0.0]], order=4)
    t = near.rotated(F)
    assert np.array_equal(t.valid, near.valid) and not near.valid[0, 4] and np.isnan(t.coef[0, :, 16:]).all() and np.isfinite(t.coef[1]).all()
    with pytest.raises(ValueError, match="orthonormal"):
        near.rotated(2.0 * F)
    with pytest.raises(ValueError, match="axisymmetric"):
        cart_model(log2d.Images.half_odd_x()).field_derivatives_3d(np.zeros(1), np.zeros((1, 3)))


def test_field_derivatives_3d_about_another_axis_with_the_applied_field():
    """The model about a tilted axis through another origin is the model about z, turned: all orders at the turned
    points, 1e-10 per order after ``rotated`` back into the model's frame (measured 4e-16 to 2e-13). The uniform applied
    field lies along the axis."""
    m = axi_model()
    m.Bext = lambda t: (0.3 * t, 0.0)
    x = m.Uinc @ np.array([1000.0, 600.0])
    ax, org = np.array([0.02, -0.01, 1.0]), np.array([0.3, -0.1, 0.2])
    F = np.column_stack(local3d.axis_frame(ax))  # columns: the model's axes in the frame of the points
    Xo = np.array([[0.02, 0.01, 0.03], [0.0, 0.0, 0.01], [-0.03, 0.05, -0.02]])
    r0 = m.field_derivatives_3d(x, Xo, order=ORDER, tol=1e-10, guard=0.0, t=2.0)
    rt = m.field_derivatives_3d(x, Xo @ F.T + org, order=ORDER, tol=1e-10, guard=0.0, t=2.0, origin=org, axis=ax)
    assert_orders(rt.rotated(F.T).cartesian(), r0.cartesian(), 1e-10)
    b0 = m.field_derivatives_3d(x, Xo, order=0, origin=(0, 0, 0)).B
    np.testing.assert_allclose(r0.B - b0, np.tile([0.0, 0.0, 0.6], (3, 1)), rtol=0, atol=1e-12)
