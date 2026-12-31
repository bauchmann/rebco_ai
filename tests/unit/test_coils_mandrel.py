"""``coils.mandrel``: curves drawn in the developed surface of a cylinder, the Bezier coil end, the uni-layer and
the serpentine coil. Against what does not come from its code: the wrapping keeps lengths and curvature in the
surface; the strip's two defining properties; the field of infinite straight lines; the resistance of the flat
strip. The numbers in the docstrings are measured (ARM, 2026-12-30)."""

import numpy as np
import pytest
from scipy.special import jv

from rebco_ai.coils import (
    CylinderCurve,
    Spline,
    Winding,
    bezier_elevate,
    optimise_end,
    strain_measure,
    u_turn,
    uni_layer,
    uni_layer_angles,
)
from rebco_ai.conductors.sheet import Ohmic

MU0 = 4e-7 * np.pi
RS, RHO, I0 = 1e-5, 2e-9, 50.0  # sheet resistance, terminal layer, current
LAM = np.sqrt(RHO / RS)
ENDS = [dict(name="in", end="start", rho=RHO), dict(name="out", end="end", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
SEVEN = np.radians([156.0, 30.0, -192.0, -360.0, -528.0, -750.0, -876.0])  # the paper's figure 4: d4, u3, d3, u2, d2, u1, d1


def filament(P, pts):
    """Flux density (T) at the points P of 1 A along the polyline pts: the closed form of every straight piece."""
    out = np.zeros((len(P), 3))
    for i, p in enumerate(P):
        r1, r2 = pts[:-1] - p, pts[1:] - p
        n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
        out[i] = 1e-7 * ((n1 + n2) / (n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=1)))) @ np.cross(r1, r2)
    return out


def test_a_bezier_end_on_the_mandrel_is_a_strip_that_stands_on_edge_where_it_is_straight():
    """A coil end of 40 degrees between its two lines on a 25 mm mandrel, 30 mm high, the smooth head.

    - The wrapped curve lies on the cylinder (3e-18 m) and is as long as it is drawn (the wrapping keeps
      lengths; its top is at 1.090 of the height).
    - As a strip: at both ends the width is along the radius (to 1e-9) and the direction along the axis, the
      conductor is not bent in its plane (0.006 1/m of 266 the easy way; 0.1 asked), and a 12 mm tape can be
      wound (regression 0.42); the sharpest bend has a radius of 3.8 mm.
    - On edge everywhere, the bending in the plane is the cylinder's curvature along the line, sin^2 of the
      line's angle to the axis over the radius (to 2e-5 of 1 / radius; 1e-3 asked).
    - Flat on the cylinder, the bending in the tape's plane is the DRAWN curve's curvature (the wrapping keeps
      that too): for the round head of 2 x 10 mm, a half circle, 1 / (10 mm) to 1.3e-2 of it away from the joints
      (the cubic's own curvature is that far from a circle's; 1.5e-2 asked)."""
    R = 0.025
    pts = u_turn(R * np.radians(40.0), 0.03)
    end = CylinderCurve(R, pts)
    L = np.linspace(0.0, end.length, 401)
    g = end.strip(L)
    radial = g["r"] * [1.0, 1.0, 0.0] / R
    assert np.abs(np.hypot(g["r"][:, 0], g["r"][:, 1]) - R).max() < 1e-15 and g["r"][:, 2].max() == pytest.approx(1.090 * 0.03, rel=1e-3)
    assert end.length == pytest.approx(Spline(np.column_stack([pts, np.zeros(10)])).length, rel=1e-14)
    np.testing.assert_allclose([g["b"][0] @ radial[0], g["b"][-1] @ radial[-1]], 1.0, atol=1e-7)
    np.testing.assert_allclose([g["t"][0], g["t"][-1]], [[0, 0, 1], [0, 0, -1]], atol=1e-12)
    np.testing.assert_allclose([end.azimuth([end.length])[0], end.height([end.length])[0]], [np.radians(40.0), 0.0], atol=1e-12)
    bd = end.bending(400)
    assert np.abs(bd["hard"]).max() < 0.1 and np.abs(bd["easy"]).max() > 250.0
    assert 0.3 < end.regression(12e-3).max() < 0.6 and 3.5e-3 < 1.0 / np.abs(g["curvature"]).max() < 4.0e-3
    edge = CylinderCurve(R, pts, lay="edge")
    be = edge.bending(400)
    t = edge.strip(0.5 * (L[:-1] + L[1:]))["t"]
    np.testing.assert_allclose(np.abs(be["hard"]) * R, 1.0 - t[:, 2] ** 2, atol=1e-3)
    a = 10e-3
    flat = CylinderCurve(R, u_turn(2.0 * a, a, head="round"), lay="flat", outward=False)
    bf = flat.bending(400)
    np.testing.assert_allclose(np.abs(bf["hard"][5:195]) * a, 1.0, atol=0.015)
    gf = flat.strip(np.linspace(0.0, flat.length, 9))
    np.testing.assert_allclose(np.sum(gf["b"] * gf["r"] * [1.0, 1.0, 0.0], axis=1), 0.0, atol=1e-15)  # the tape lies on the cylinder
    for bad in (dict(radius=0.0), dict(lay="up"), dict(points=[[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), dict(points=[[0.0, 0.0, 0.0], [0.0, 1.0, -0.03]])):
        with pytest.raises(ValueError, match="CylinderCurve"):
            CylinderCurve(**dict(dict(radius=R, points=pts), **bad))
    for bad in ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0, "square")):
        with pytest.raises(ValueError, match="u_turn"):
            u_turn(*bad)


def test_a_uni_layer_passes_its_lines_in_order_and_makes_the_field_of_the_lines():
    """Seven lines in the order of the paper's figure 4 (four on the left carrying the current down, three on the
    right carrying it up, the conductor going once round the bore with every turn) on a 25 mm cylinder, the
    straight part 1 m:

    - every line is at its azimuth (4e-9 rad as a strip, round-off on edge; 1e-6 asked), from z = +0.5 to -0.5 m,
      the directions alternating; the ends reach beyond the straight part by their heights and lie inside one
      another without touching (clearance 5.9 mm with heights of 10 mm + 0.35 x width);
    - in the middle the field is that of seven infinite lines at those azimuths with alternating current, to
      7.5e-4 of it (the ends are 20 radii away; 1e-3 asked), a dipole field along y; along the axis there is
      1.4e-4 of it, although the conductor goes round the bore three times: it does so at the ends only;
    - as a strip the conductor is nowhere bent in its plane (0.026 1/m; 0.1 asked), on edge it is, in the ends
      (40 1/m, the cylinder's own curvature).

    With the round ends it is a serpentine coil: the same lines, half ellipses between them."""
    R, Ls = 0.025, 1.0
    ul = uni_layer(R, SEVEN, Ls, lambda w: 0.01 + 0.35 * w)
    assert len(ul.pieces) == 13 and ul.closure[0] > 0.01 and 5.0e-3 < ul.clearance < 6.5e-3
    for at, z in ((0.0, 0.5), (0.5 * Ls, 0.0), (Ls, -0.5)):
        g = ul.strip(ul.lines + at)
        np.testing.assert_allclose(np.angle(np.exp(1j * (np.arctan2(g["r"][:, 1], g["r"][:, 0]) - SEVEN))), 0.0, atol=1e-6)
        np.testing.assert_allclose(g["r"][:, 2], z * np.array([1, -1, 1, -1, 1, -1, 1]), atol=1e-7)
        np.testing.assert_allclose(g["t"][:, 2], [-1, 1, -1, 1, -1, 1, -1], atol=1e-7)
    L = np.linspace(0.0, ul.length, 6001)
    r = ul.strip(L)["r"]
    assert r[:, 2].max() == pytest.approx(0.5 + 1.090 * (0.01 + 0.35 * R * np.radians(222.0)), rel=1e-3)
    B = filament(np.zeros((1, 3)), r)[0]
    sign = np.array([-1, 1, -1, 1, -1, 1, -1])  # the current along z
    lines = MU0 / (2.0 * np.pi * R) * np.array([np.sum(sign * np.sin(SEVEN)), -np.sum(sign * np.cos(SEVEN)), 0.0])
    np.testing.assert_allclose(B[:2], lines[:2], rtol=1e-3, atol=1e-3 * np.linalg.norm(lines))
    assert abs(B[2]) < 0.05 * np.linalg.norm(lines) and abs(lines[1]) > 5.0 * abs(lines[0])  # a dipole along y, and what is left of a solenoid
    assert np.abs(ul.bending(6000)["hard"]).max() < 0.1
    assert np.abs(uni_layer(R, SEVEN, Ls, lambda w: 0.01 + 0.35 * w, lay="edge").bending(6000)["hard"]).max() == pytest.approx(1.0 / R, rel=0.01)
    serp = uni_layer(R, SEVEN, Ls, lambda w: 0.5 * w, head="round", lay="edge")
    g = serp.strip(serp.lines + 0.5 * Ls)
    np.testing.assert_allclose(np.angle(np.exp(1j * (np.arctan2(g["r"][:, 1], g["r"][:, 0]) - SEVEN))), 0.0, atol=1e-12)
    assert serp.length == pytest.approx(7 * Ls + np.pi * 0.5 * R * np.abs(np.diff(SEVEN)).sum(), rel=1e-3)  # half circles
    for bad in (dict(angles=[0.0]), dict(angles=[0.0, 1.0, 0.5]), dict(angles=[0.0, 7.0]), dict(length=0.0), dict(height=-1.0), dict(height=[0.01, 0.02])):
        with pytest.raises(ValueError, match="uni_layer"):
            uni_layer(**dict(dict(radius=R, angles=SEVEN, length=Ls, height=0.03), **bad))


def test_a_tape_on_a_uni_layer_has_the_flat_strips_resistance():
    """Three lines of 60 mm on a 25 mm cylinder with smooth ends, a 2 mm tape as a strip, a terminal over 10 mm
    at each end: lines and ends are flat or developable and joined without a kink, so the terminal voltage is
    the line model's of the path's length, to -1.9e-6 with 1 mm elements (5e-4 asked), energy balanced to 1.1e-9
    (1e-6 asked)."""
    W = 2e-3
    path = uni_layer(0.025, np.radians([150.0, 20.0, -170.0]), 0.06, lambda w: 0.01 + 0.35 * w, terminal=10e-3)
    na = round(path.length / 1e-3)
    w = Winding(path, Ohmic(RS), height=W, n_along=na, n_across=2, terminals=ENDS)
    r = w.model().run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    Ln = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path._line(na)[1], axis=0), axis=1))])
    a, b = Ln[len(w.electrodes()[0]["sheet_triangles"]) // 4], Ln[-1] - Ln[-1 - len(w.electrodes()[1]["sheet_triangles"]) // 4]
    expected = RS / W * (LAM / np.tanh(a / LAM) + LAM / np.tanh(b / LAM) + Ln[-1] - a - b)
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * expected, rel=5e-4) and abs(balance(r)) < 1e-6


def test_line_azimuths_from_a_canted_windings_cross_section_and_a_newton_correction():
    """Where a canted dipole line of 17.5 pitches of modulation crosses one plane: 35 lines, each a root of the
    line's equation, passed alternately in the two directions, the azimuth going one way round. Frozen in that
    plane they make the dipole with 66, 19, 65 and 14 units of the orders 2 to 5 at 2/3 of the radius (cut at a
    quarter pitch), the size Poisson's sum over the crossings gives, 4 m J_(m-1)(pi N) / (pi N) (within a factor
    of 3 of it; in the canted winding they average out along z). Newton steps on the azimuths, the smallest
    changes that do it, remove every harmonic up to order 14, normal and skew, to 1e-12 of the main one, moving
    no line by more than 6.0 degrees and leaving 5.2 degrees between the closest two. The same for a quadrupole.
    A 1 m uni-layer wound on those azimuths has the same field 8 mm off the axis as on it, to 1.4e-5 (5e-4 asked:
    the ends), where the uncorrected lines differ by 3.5e-3."""
    N = 17.5
    start, i0 = uni_layer_angles(1, N, cut=0.25)
    assert len(start) == 35 and np.all(np.diff(start) > 0.0) and i0["moved"] == 0.0
    F = lambda th: 0.5 * N * np.sin(th) + th / (2.0 * np.pi) - 0.25
    np.testing.assert_allclose(F(start), 0.0, atol=1e-10)
    np.testing.assert_array_equal(np.sign(0.5 * N * np.cos(start) + 1.0 / (2.0 * np.pi)), i0["signs"] * np.sign(0.5 * N * np.cos(start[0])))
    units = lambda info, n=1: np.abs(info["harmonics"]) * (2.0 / 3.0) ** (info["orders"] - n) * 1e4
    u0 = units(i0)
    np.testing.assert_allclose(u0[1:5], [66.5, 19.1, 65.1, 13.5], atol=0.5)
    estimate = np.array([abs(4.0 * m * jv(m - 1, np.pi * N) / (np.pi * N)) * (2.0 / 3.0) ** (m - 1) * 1e4 for m in range(2, 6)])
    assert np.all(u0[1:5] < 3.0 * estimate.max()) and u0[1:5].max() > 0.5 * estimate.max()
    angles, info = uni_layer_angles(1, N, cut=0.25, null=14)
    u = units(info)
    assert np.abs(u[1:14]).max() < 1e-8 and abs(np.angle(info["harmonics"][0])) < 1e-12 and u[0] == pytest.approx(1e4)
    assert np.degrees(info["moved"]) < 6.5 and 5.0 < np.degrees(info["gap"]) < 5.5 and np.all(np.diff(angles) > 0.0)
    quad, iq = uni_layer_angles(2, 8.5, cut=0.25, null=12)
    assert len(quad) == 35 and np.delete(units(iq, 2)[:12], 1).max() < 1e-8
    R = 0.025
    off = []
    for az in (start, angles):
        layer = uni_layer(R, az, 1.0, lambda w: 0.01 + 0.35 * w, lay="edge")
        r = layer.strip(np.linspace(0.0, layer.length, 20001))["r"]
        B = filament(np.array([[0.0, 0.0, 0.0], [0.008, 0.0, 0.0], [0.0, 0.008, 0.0]]), r)
        off.append(np.linalg.norm(B[1:, :2] - B[0, :2], axis=1).max() / np.linalg.norm(B[0, :2]))
    assert off[1] < 5e-4 < off[0]
    for bad in (dict(order=0), dict(spacings=1.0), dict(cut=2.0), dict(null=40)):
        with pytest.raises(ValueError, match="uni_layer_angles"):
            uni_layer_angles(**dict(dict(order=1, spacings=N), **bad))


def test_a_combined_function_uni_layer_has_its_harmonics_in_the_ratio_of_the_modulations():
    """A dipole with a quadrupole in one layer: the canted line's two modulations, 17.5 and 2.625 pitches high.

    - The lines' density round the bore is the derivative of the modulation, so the quadrupole is to the dipole at
      the lines' radius as 2 x 2.625 is to 17.5: 0.3. The 37 crossings of the plane alone give 0.3009, with other
      harmonics up to 0.016 of the dipole; after the Newton steps the ratio is 0.3 and the others to order 10
      vanish (4e-15 measured), every line moved by at most 1.01 degrees.
    - A 1 m uni-layer on those azimuths, 25 mm radius: the field 8 mm off the axis is that of 1 + 0.3 (x + iy) / R
      to 1.1e-4 (4e-4 asked; the ends), on the uncorrected lines to 7.0e-4.
    - A negative spacing turns the sign of its harmonic; three orders at once keep their ratios."""
    R = 0.025
    P = np.array([[0.0, 0.0, 0.0], [0.008, 0.0, 0.0], [-0.008, 0.0, 0.0], [0.0, 0.008, 0.0]])
    want = 1.0 + 0.3 * (P[1:, 0] + 1j * P[1:, 1]) / R
    miss = []
    for null in (None, 10):
        az, info = uni_layer_angles([1, 2], [17.5, 2.625], null=null)
        h = info["harmonics"]
        assert len(az) == 37 and np.all(np.diff(az) > 0.0)
        np.testing.assert_allclose(info["ratios"], [1.0, 0.3], rtol=1e-14)
        if null is None:
            assert h[1].real / h[0].real == pytest.approx(0.3009, abs=5e-4) and 0.005 < np.abs(h[2:10]).max() < 0.03
        else:
            assert h[1].real / h[0].real == pytest.approx(0.3, abs=1e-10) and np.abs(h[2:10]).max() < 1e-10
            assert np.abs(h[:2].imag).max() < 1e-10 and 0.5 < np.degrees(info["moved"]) < 1.5 and np.degrees(info["gap"]) > 4.5
        layer = uni_layer(R, az, 1.0, lambda w: 0.01 + 0.35 * w, lay="edge")
        B = filament(P, layer.strip(np.linspace(0.0, layer.length, 20001))["r"])
        c = (B[1:, 1] + 1j * B[1:, 0]) / (B[0, 1] + 1j * B[0, 0])
        miss.append(np.abs(c - want).max())
    assert miss[1] < 4e-4 < miss[0] < 2e-3
    three, i3 = uni_layer_angles([2, 3, 1], [20.0, -4.0, 3.0], null=12)
    h = i3["harmonics"]
    assert np.all(np.diff(three) > 0.0)
    np.testing.assert_allclose(h[[1, 2, 0]].real / h[1].real, [1.0, -0.3, 0.075], atol=1e-10)
    assert np.abs(np.delete(h, [0, 1, 2])[:9]).max() < 1e-10
    for bad in (dict(order=[1, 1]), dict(spacings=[17.5]), dict(spacings=[1.0, 5.0]), dict(null=60)):
        with pytest.raises(ValueError, match="uni_layer_angles"):
            uni_layer_angles(**dict(dict(order=[1, 2], spacings=[17.5, 2.625]), **bad))


def test_a_coil_end_that_leaves_the_cylinder_and_when_its_lift_may_begin():
    """The Bezier end of 40 degrees on a 25 mm mandrel, 30 mm high, with a third coordinate: the lift off the
    cylinder (the owner, 2026-12-31: a real cable leaves the mandrel a little).

    - Twelve more control points (``bezier_elevate``) are the same curve: 22 points, the same length and frame
      to round-off; with a lift of zero the (n, 3) form is the (n, 2) one.
    - A lifted line lies at radius + lift (5e-18 m), and its length is its own (the polyline of 20 000 pieces is
      2.3e-10 m shorter).
    - A lift that begins where the bend does (control points 4 and 5 of the ten, 1 mm, 0.49 mm at the top): the
      strip's width leans by 12.9 degrees at the start of the end, where the straight part asks for the radius,
      and the generators' skew runs into its bound (28.6). Beginning four control points later (8 to 13 of 22)
      the width leaves along the radius (0 degrees) and the skew stays bounded (2.1).
    - What a lift buys the STRIP here: the largest twist 14.3 rad/m instead of 25.8 and its integral of the
      square 9.4 instead of 14.9, with 0.48 mm of lift, INWARDS; the bending is unchanged (275 against
      267 1/m at the sharpest) and the regression for a 12 mm tape gets worse (5.2 against 0.42)."""
    R = 0.025
    base = u_turn(R * np.radians(40.0), 0.03)
    P = bezier_elevate(base, 12)
    assert P.shape == (22, 2) and np.all(P[:4, 0] == 0.0) and P[4, 0] != 0.0
    on, same, zero = CylinderCurve(R, base), CylinderCurve(R, P), CylinderCurve(R, np.column_stack([P, np.zeros(22)]))
    assert same.length == pytest.approx(on.length, rel=1e-13) and zero.length == pytest.approx(on.length, rel=1e-13)
    q = np.linspace(0.0, 1.0, 41)
    for other in (same, zero):
        for a, b in zip(on.frame(q * on.length), other.frame(q * other.length), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9)

    def measure(curve):
        L = np.linspace(0.0, curve.length, 801)
        g, th = curve.strip(L), curve.azimuth(L)
        radial = np.column_stack([np.cos(th), np.sin(th), 0.0 * th])
        lean = np.degrees(np.arccos(np.clip(np.abs(np.sum(g["b"] * radial, axis=1)), 0.0, 1.0)))
        tau = np.abs(g["torsion"])
        return dict(g=g, L=L, lean=lean, twist=tau.max(), twist2=np.sum(tau**2 * np.gradient(L)), bend=np.abs(g["curvature"]).max(), skew=np.abs(g["skew"]).max())

    x = np.array([-0.803e-3, 0.035e-3, -0.98e-3])
    lift = np.zeros(22)
    lift[[8, 9, 10]], lift[[13, 12, 11]] = x, x
    late = CylinderCurve(R, np.column_stack([P, lift]))
    m0, m1 = measure(on), measure(late)
    np.testing.assert_allclose(np.hypot(m1["g"]["r"][:, 0], m1["g"]["r"][:, 1]), R + late.lift(m1["L"]), atol=1e-15)
    assert late.lift(m1["L"]).min() == pytest.approx(-0.476e-3, abs=2e-6) and late.lift(m1["L"]).max() <= 1e-12
    fine = late.strip(np.linspace(0.0, late.length, 20001))["r"]
    assert np.linalg.norm(np.diff(fine, axis=0), axis=1).sum() == pytest.approx(late.length, abs=1e-8)
    assert m1["lean"][[0, -1]].max() < 1e-3 and m1["skew"] < 3.0
    assert m0["twist"] == pytest.approx(25.8, abs=0.1) and m1["twist"] == pytest.approx(14.3, abs=0.1)
    assert m0["twist2"] == pytest.approx(14.9, abs=0.1) and m1["twist2"] == pytest.approx(9.4, abs=0.1)
    assert m0["bend"] == pytest.approx(266.5, abs=0.5) and m1["bend"] == pytest.approx(274.9, abs=0.5)
    assert on.regression(0.012, 800).max() < 0.45 and late.regression(0.012, 800).max() > 4.0
    early = np.zeros(10)
    early[[4, 5]] = 1e-3
    m2 = measure(CylinderCurve(R, np.column_stack([base, early])))
    assert m2["lean"][0] == pytest.approx(12.9, abs=0.1) and m2["skew"] > 28.0
    with pytest.raises(ValueError, match="bezier_elevate"):
        bezier_elevate(base[:1])


def test_the_end_of_least_strain_for_given_weights_of_hard_way_twist_and_easy_way():
    """The 40 degree end on a 25 mm mandrel, searched for the least weighted strain (the owner, 2026-12-31: the
    weights stand for a cable's three rigidities and are the user's to set; at most 0.25 mm off the mandrel.
    The default was 0.7 on the hard way and 0.3 on the twist, and is, by the owner's second word of that day, 1
    on the hard way with the twist and the easy way free).

    - The default weights, a cable on edge, two control points added, 200 elements: the objective is the
      hard-way integral, and it falls from 9.5 to 0.98, by 90 % (0.7 asked).
    - A tape as a strip with the default weights: nothing to make smaller (2e-7 of hard-way integral beside 445
      of the others), so the curve comes back as given after one evaluation, gain 0.
    - A cable on edge, 0.7 and 0.3, two control points added, 200 elements: the weighted integral falls
      by 64 % (0.5 asked), the hard-way part from 9.5 to 1.0 1/m; the easy-way part, which has no weight, rises
      from 420 to 1405 1/m. The lift stays between 0 and 0.25 mm (0.11 mm), the control points in the box of
      the end as given, the two lines and their four points each where they were.
    - The lift alone (eight points added): 2.6 % (between 1 and 6 asked).
    - A tape as a strip, 0.7 and 0.3 (four points added): no hard-way bending before or after (2e-7 1/m), the twist's
      integral from 14.9 to 9.1, 39 % of the objective (0.3 asked).
    - ``strain_measure`` is the three integrals of ``bending``; for the edge lay the hard-way one is that of
      sin^2 of the line's angle to the axis over the radius."""
    R = 0.025
    pts = u_turn(R * np.radians(40.0), 0.03)
    edge = CylinderCurve(R, pts, lay="edge")
    s0 = strain_measure(edge, 200)
    bd = edge.bending(200)
    assert s0["hard"] == pytest.approx(np.sum(bd["hard"] ** 2 * np.gradient(bd["length"])), rel=1e-12) and s0["hard"] == pytest.approx(9.52, abs=0.02)
    _, plain = optimise_end(edge, elevate=2, n_along=200)
    assert plain["before"]["objective"] == pytest.approx(s0["hard"], rel=1e-12) and plain["gain"] > 0.7 and plain["lean"] is None
    same, none = optimise_end(CylinderCurve(R, pts), elevate=4)
    assert none["gain"] == 0.0 and none["evaluations"] == 1 and none["before"]["hard"] < 1e-5
    np.testing.assert_allclose(same.segments[0], np.column_stack([bezier_elevate(pts, 4), np.zeros(len(pts) + 4)]), atol=1e-15)
    out, info = optimise_end(edge, hard=0.7, twist=0.3, elevate=2, n_along=200)
    assert info["before"]["objective"] == pytest.approx(0.7 * s0["hard"] + 0.3 * s0["twist"], rel=1e-12)
    assert info["gain"] > 0.5 and info["after"]["hard"] < 0.25 * s0["hard"] and info["after"]["easy"] > 2.0 * s0["easy"]
    Q, L = info["points"], np.linspace(0.0, out.length, 401)
    assert Q.shape == (12, 3) and -1e-15 <= out.lift(L).min() and info["lift_max"] <= 0.25e-3 + 1e-12 and info["lift_max"] == pytest.approx(out.lift(L).max(), abs=1e-6)
    np.testing.assert_allclose(Q[:4, :2], bezier_elevate(pts, 2)[:4], atol=1e-15)
    np.testing.assert_allclose(Q[-4:, :2], bezier_elevate(pts, 2)[-4:], atol=1e-15)
    assert np.all(Q[[0, 1, 2, 3, -4, -3, -2, -1], 2] == 0.0)
    assert Q[:, 0].min() >= -1e-15 and Q[:, 0].max() <= pts[-1, 0] + 1e-15 and Q[:, 1].min() >= -1e-15 and Q[:, 1].max() <= pts[:, 1].max() + 1e-15
    assert strain_measure(out, 200)["hard"] == pytest.approx(info["after"]["hard"], rel=1e-12) and out.lay == "edge"
    _, lifted = optimise_end(edge, hard=0.7, twist=0.3, shape=False)
    assert 0.01 < lifted["gain"] < 0.06 and 0.0 < lifted["lift_max"] <= 0.25e-3
    tape, strip = optimise_end(CylinderCurve(R, pts), hard=0.7, twist=0.3, elevate=4)
    assert strip["gain"] > 0.3 and strip["after"]["hard"] < 1e-5 and strip["before"]["hard"] < 1e-5 and strip["after"]["twist"] < 0.75 * strip["before"]["twist"]
    assert np.abs(tape.bending(400)["hard"]).max() < 0.1
    two = CylinderCurve(R, u_turn(R * np.radians(40.0), 0.03, head="round"))
    for bad in (dict(curve=two), dict(hard=-1.0), dict(hard=0.0, twist=0.0), dict(max_lift=-1.0), dict(max_lift=0.0, shape=False), dict(onset=0), dict(shape=False, elevate=0, onset=3), dict(lean=(0.0, 0.1)), dict(lean=(0.0, 0.1, 0.0), lean_free=0), dict(curve=CylinderCurve(R, pts), lean=(0.0, 0.1, 0.0))):
        with pytest.raises(ValueError, match="optimise_end"):
            optimise_end(**dict(dict(curve=edge), **bad))


def test_a_cable_that_leans_in_the_end_and_the_lean_of_least_strain_on_each_semi_arc():
    """The cable's lean about the line as a variable of the end, as in ROXIE's end (the owner, 2026-12-31: for
    the cross-over between two blocks; with the lean at the apex held, the semi-arc from the source block and
    the one from the target block are each optimised on their own). The 40 degree end on a 25 mm mandrel, the
    cable on edge.

    - A constant lean of 0.3 rad: the line and its direction are those without, the width makes 0.3 rad with
      the radius, turned right-handed about the direction (round-off, 1e-12).
    - Two lists of Bernstein coefficients meet at the apex, which is at half the length of this symmetric end
      (1e-9 of it asked); the lean is the first coefficient at the start, the common one at the apex and the
      last at the end (1e-12). The lean beyond the ends is the end's.
    - The semi-arcs do not see one another: with the second list changed, the bending on the first semi-arc is
      the same to round-off (1e-9 1/m asked of curvatures of 40 to 260 1/m).
      On the second they differ, by 4.3 1/m the hard way and 32 rad/m of twist (1 asked of each).
    - The lean that takes the hard-way bend away is atan(hard / easy) of the cable without lean: 8.6 degrees at
      this apex. Held there, at 0 at the source block and at 4 degrees at the target block, with the shape and
      the lift held and three free coefficients a semi-arc: the hard-way integral falls from 9.52 without lean
      to 0.002 (0.05 asked), 96 % of what the lean going straight between the three angles leaves (0.8 asked).
      The three angles and the zero twist there are as given (the coefficients, to round-off), the control
      points those of the curve given, the free coefficients within a quarter turn.
    - Refused: a lean on a strip, two lists that do not meet, two lists on a curve without an apex, a list of
      lists of three."""
    R = 0.025
    pts = u_turn(R * np.radians(40.0), 0.03)
    edge = CylinderCurve(R, pts, lay="edge")
    L = np.linspace(0.0, edge.length, 41)
    r0, t0, b0 = edge.frame(L)
    r1, t1, b1 = CylinderCurve(R, pts, lay="edge", lean=0.3).frame(L)
    np.testing.assert_allclose(r1, r0, atol=1e-15)
    np.testing.assert_allclose(t1, t0, atol=1e-15)
    np.testing.assert_allclose(np.sum(b1 * b0, axis=1), np.cos(0.3), atol=1e-12)
    np.testing.assert_allclose(np.sum(b1 * np.cross(t0, b0), axis=1), np.sin(0.3), atol=1e-12)
    first, second = [0.0, 0.0, 0.2, 0.1, 0.15, 0.15], [0.15, 0.15, -0.1, 0.07, 0.07]
    two = CylinderCurve(R, pts, lay="edge", lean=[first, second])
    assert two.apex == pytest.approx(0.5 * two.length, rel=1e-9) and two.info()["lean"] == [first, second] and edge.info()["lean"] is None
    np.testing.assert_allclose(two.lean_angle([0.0, two.apex, two.length, -1.0, 2.0 * two.length]), [0.0, 0.15, 0.07, 0.0, 0.07], atol=1e-12)
    other = CylinderCurve(R, pts, lay="edge", lean=[first, [0.15, 0.15, 0.4, -0.3, 0.0]])
    half = two.bending(400)["length"] < 0.999 * two.apex
    for key in ("hard", "easy", "twist"):
        np.testing.assert_allclose(other.bending(400)[key][half], two.bending(400)[key][half], atol=1e-9)
    for key in ("hard", "twist"):  # and on the second semi-arc they differ
        assert np.abs(other.bending(400)[key][~half] - two.bending(400)[key][~half]).max() > 1.0
    bd = edge.bending(400)
    natural = float(np.arctan(bd["hard"][200] / bd["easy"][200]))
    assert np.degrees(natural) == pytest.approx(8.63, abs=0.05)
    ends = (0.0, natural, np.radians(4.0))
    out, info = optimise_end(edge, shape=False, max_lift=0.0, lean=ends, n_along=200)
    assert info["before"]["objective"] == pytest.approx(info["before"]["hard"], rel=1e-12) and info["gain"] > 0.8
    assert info["after"]["hard"] < 0.05 and strain_measure(edge, 200)["hard"] == pytest.approx(9.52, abs=0.02) and info["lift_max"] == 0.0
    a, b = info["lean"]
    assert len(a) == len(b) == 7 and np.all(a[:2] == ends[0]) and np.all(a[-2:] == ends[1]) and np.all(b[:2] == ends[1]) and np.all(b[-2:] == ends[2])
    assert np.abs(np.concatenate([a, b])).max() <= 0.5 * np.pi + 1e-12
    np.testing.assert_allclose(info["points"][:, :2], bezier_elevate(pts, 8), atol=1e-15)
    assert out.lean_angle([out.apex])[0] == pytest.approx(natural, abs=1e-12)
    straight = np.array([[0.0, 0.0], [0.0, 0.01], [0.001, 0.02], [0.002, 0.03]])
    for bad in (dict(lay="strip", lean=0.1), dict(lean=[first, [0.1, 0.0]]), dict(points=straight, lean=[first, second]), dict(lean=[first, second, second]), dict(lean=[[], second])):
        with pytest.raises(ValueError, match="CylinderCurve"):
            CylinderCurve(**dict(dict(radius=R, points=pts, lay="edge"), **bad))
    assert CylinderCurve(R, pts, lean=0.0).lean_angle([0.0])[0] == 0.0
