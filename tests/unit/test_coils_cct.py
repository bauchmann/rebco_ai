"""``coils.cct``: the canted winding in general. Against what does not come from its code: the closed forms of the
base line (Koratzinos et al., eq. 1), the earlier ``CantedCosTheta`` (the same line by closed forms), the symmetry
between normal and skew terms, the closed-form curvatures of the lays, the property that defines the cone former
(the tape stands along the radius where the turns cross the midplane), and the resistance of the flat strip. The
numbers in the docstrings are measured (ARM, 2026-12-30)."""

import numpy as np
import pytest

from rebco_ai.coils import (
    CCT,
    CantedCosTheta,
    Winding,
    cct_amplitudes,
    elliptic_amplitudes,
    elliptic_transfer,
    perpendicular_radius,
)
from rebco_ai.conductors.sheet import Ohmic

RS, RHO, I0 = 1e-5, 2e-9, 50.0  # sheet resistance, terminal layer, current
LAM = np.sqrt(RHO / RS)
ENDS = [dict(name="in", end="inner", rho=RHO), dict(name="out", end="outer", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]


def test_the_base_line_with_any_multipoles_and_a_geometry_that_varies():
    """With one normal multipole and constant geometry the line is ``CantedCosTheta``'s: the points to 6e-17 m,
    the direction and the width to 5e-14 (the derivatives are differences; 1e-11 asked). With everything a
    function of the winding angle the points are the closed form
    x + i y = rho exp(i theta), z = z0 + sum a_n sin(n theta) + sum c_n cos(n theta) + integral of pitch / 2 pi,
    the integral to 3e-15 m of 24 mm (1e-12 asked). The derivatives by differences against the closed forms of
    the constant line: first 4e-13, second 1e-11, third 1.3e-8 of their sizes (1e-10, 1e-8, 1e-6 asked).
    A skew amplitude is the normal one turned by a quarter of its period about the axis: c_n cos(n theta) =
    c_n sin(n (theta + pi / 2n))."""
    R, w, tilt = 0.03, 6e-3, np.radians(40.0)
    old, new = CantedCosTheta(R, w, 3, tilt, order=2), CCT(R, w, 3, tilt=tilt, order=2)
    for a, c, tol in zip(old._line(48), new._line(48), (1e-15, 1e-15, 1e-11, 1e-11), strict=True):
        np.testing.assert_allclose(a, c, atol=tol)
    assert new.pitch == w and not new.wraps and new.info()["type"] == "CCT"
    phi = np.linspace(0.0, 6.0 * np.pi, 97)
    r, V, A, J = CCT(R, w, 3, tilt=tilt, order=2).derivatives(phi)
    amp = R / (2.0 * np.tan(tilt))
    exact = [np.column_stack([R * np.cos(phi), R * np.sin(phi), amp * np.sin(2 * phi) + w * phi / (2 * np.pi)]),
             np.column_stack([-R * np.sin(phi), R * np.cos(phi), 2 * amp * np.cos(2 * phi) + w / (2 * np.pi)]),
             np.column_stack([-R * np.cos(phi), -R * np.sin(phi), -4 * amp * np.sin(2 * phi)]),
             np.column_stack([R * np.sin(phi), -R * np.cos(phi), -8 * amp * np.cos(2 * phi)])]  # fmt: skip
    for got, want, tol in zip((r, V, A, J), exact, (1e-14, 1e-10, 1e-8, 1e-6), strict=True):
        assert np.abs(got - want).max() < tol * np.abs(want).max()
    rho, pitch, a3 = (lambda p: R * (1.0 + 0.02 * p)), (lambda p: w * (1.0 + 0.1 * np.sin(p / 3.0))), (lambda p: 1e-4 * p)
    var = CCT(rho, pitch, 4, tilt=lambda p: tilt + 0.01 * p, order=2, normal={3: a3}, skew={1: 2e-4}, z0=0.01, theta0=0.3, ccw=False)
    p = np.linspace(0.0, 8.0 * np.pi, 41)
    th = 0.3 - p
    adv = w * (p + 0.3 * (1.0 - np.cos(p / 3.0))) / (2.0 * np.pi)
    z = 0.01 + rho(p) / (2.0 * np.tan(tilt + 0.01 * p)) * np.sin(2 * th) + a3(p) * np.sin(3 * th) + 2e-4 * np.cos(th) + adv
    np.testing.assert_allclose(var.position(p), np.column_stack([rho(p) * np.cos(th), rho(p) * np.sin(th), z]), atol=1e-12)
    assert var.pitch == pytest.approx(0.9 * w, rel=1e-3) and var.info()["normal_orders"] == [3] and var.info()["skew_orders"] == [1]
    skew, normal = CCT(R, w, 2, skew={2: 3e-3}), CCT(R, w, 2, normal={2: 3e-3}, theta0=np.pi / 4)
    c, s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    np.testing.assert_allclose(skew.position(p[:20]), normal.position(p[:20]) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T, atol=1e-15)
    for bad in (dict(), dict(tilt=0.0), dict(tilt=tilt, lay="up"), dict(tilt=tilt, lay="strip", relief=True), dict(tilt=tilt, terminal=2.0), dict(normal={0: 1e-3}), dict(tilt=tilt, twist=0.1)):
        with pytest.raises(ValueError, match="CCT"):
            CCT(R, w, 3, **bad)
    with pytest.raises(ValueError, match="radius > 0 and pitch > 0"):
        CCT(lambda p: R - 0.01 * p, w, 3, tilt=tilt)


def test_what_each_lay_costs_in_bending():
    """A dipole layer, radius 27 mm, pitch 11 mm, the turns at 20 degrees to the axis on the midplane.

    - "edge": the bending in the cable's plane is the cylinder's curvature along the turn, cos^2(psi) / radius
      with psi the turn's angle to the azimuth: found by differences to 1e-5 of it (1e-3 asked); 37.0 1/m at the
      apex, where the turn runs round the bore.
    - "flat": hard and easy change places.
    - "strip": no bending in the plane, 1.4e-5 1/m (1e-3 asked).
    - the natural twist, from the radial width to the strip's, is a right angle on the midplane and
      atan(tan(tilt) / order) at the apex but for the pitch's share (20.04 degrees for 20).
    - relief, the radial width turned towards the strip's by sin^2(theta) of the natural twist: nothing left at
      the apex (0.011 1/m in the elements beside it), the radial cable on the midplane, and in between 14.7 1/m at most where the radial
      cable has 37.0: the worst is 2.5 times less and the root mean square 2.4 times (6.6 against 16.2).
      With all of the natural twist everywhere it is the strip's frame."""
    R, w, tilt = 0.027, 11e-3, np.radians(20.0)
    edge = CCT(R, w, 3, tilt=tilt)
    bd = edge.bending(720)
    _, V, _, _ = edge.derivatives(2.0 * np.pi * np.linspace(0.0, 3.0, 2161))
    Vm = 0.5 * (V[:-1] + V[1:])
    cos2 = (Vm[:, 0] ** 2 + Vm[:, 1] ** 2) / np.sum(Vm**2, axis=1)
    np.testing.assert_allclose(np.abs(bd["hard"]), cos2 / R, rtol=1e-3)
    assert np.abs(bd["hard"]).max() == pytest.approx(1.0 / R, rel=1e-3)
    flat = CCT(R, w, 3, tilt=tilt, lay="flat").bending(720)
    np.testing.assert_allclose(np.abs(flat["easy"]), np.abs(bd["hard"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.abs(flat["hard"]), np.abs(bd["easy"]), rtol=1e-9, atol=1e-9)
    strip = CCT(R, w, 3, tilt=tilt, lay="strip").bending(720)
    assert np.abs(strip["hard"]).max() < 1e-3 and np.abs(strip["easy"]).max() > 37.0
    nat = np.degrees(edge.natural_twist(np.array([0.0, 0.5 * np.pi, np.pi])))
    np.testing.assert_allclose(nat, [90.0, 20.0, 90.0], atol=0.1)
    for first in (-1e-9, 0.0, 1e-9):  # at the crossing the strip's width is perpendicular to the radius: the side is the apex's, not round-off's
        assert np.degrees(edge.natural_twist(np.array([first, 0.5 * np.pi])))[1] == pytest.approx(20.0, abs=0.1)
        assert np.degrees(edge.natural_twist(np.array([first, 0.25 * np.pi, 0.5 * np.pi])))[0] == pytest.approx(90.0, abs=0.1)
    relief = CCT(R, w, 3, tilt=tilt, relief=True).bending(720)
    apex = np.abs(np.abs(np.sin(2.0 * np.pi * (np.arange(2160) + 0.5) / 720)) - 1.0) < 1e-5
    assert np.abs(relief["hard"][apex]).max() < 0.05 and apex.sum() == 12  # the two elements beside each of six apexes
    assert 2.3 < np.abs(bd["hard"]).max() / np.abs(relief["hard"]).max() < 2.7
    assert 2.2 < np.sqrt(np.mean(bd["hard"] ** 2) / np.mean(relief["hard"] ** 2)) < 2.6
    whole = CCT(R, w, 3, tilt=tilt, relief=1.0)
    np.testing.assert_allclose(whole._line(90)[3], CCT(R, w, 3, tilt=tilt, lay="strip")._line(90)[3], atol=1e-12)
    turned = CCT(R, w, 3, tilt=tilt, twist=lambda p: 0.2 + 0.0 * p)._line(90)
    np.testing.assert_allclose(np.sum(turned[3] * edge._line(90)[3], axis=1), np.cos(0.2), atol=1e-12)


def test_on_the_cone_former_a_tape_stands_up_where_the_turns_cross_the_midplane():
    """A quadrupole and a sextupole layer as developable strips. On the round former the tape lies nearly flat
    where the turns cross the midplanes: 0.01 rad from a crossing its width is 88.8 (quadrupole, 60 degrees) and
    87.3 degrees (sextupole, 65 degrees) from the radius. On the former of ``perpendicular_radius`` it is 0.25
    degrees from the radius there, on both sides of the crossing (1 degree asked), and the tape is still not
    bent in its plane (0.06 and 0.18 1/m of 240 and 280; 1 1/m asked). The radius is the cylinder's at the
    crossings, with no step and no kink there (slope 5e-13), and larger at the apexes (25.4 mm for 20).

    The price is in the generators: a 2 mm tape on the 20 mm quadrupole cannot be wound (regression 1.5), on a
    100 mm former at 70 degrees it can (0.57); a 4 mm tape there cannot (1.15)."""
    for n, al, flat in ((2, 60.0, 88.0), (3, 65.0, 86.0)):
        rho = perpendicular_radius(n, 0.02, np.radians(al))
        roots = np.arange(2 * n) * np.pi / n
        np.testing.assert_allclose(rho(roots), 0.02, rtol=1e-12)
        h = 1e-5
        for k, th in enumerate(roots):
            assert abs(rho(np.array([th + h]), piece=k)[0] - rho(np.array([th - h]), piece=k)[0]) / (2.0 * h) < 1e-9
            assert rho(np.array([th - 1e-7]))[0] == pytest.approx(0.02, rel=1e-9)  # the piece before ends at the cylinder too
        assert 0.022 < rho(np.linspace(0.0, 2.0 * np.pi, 2001)).max() < 0.026 and np.all(rho.piece(roots + 1e-9) == np.arange(2 * n))
        near = np.concatenate([roots[1:] - 0.01, roots[1:] + 0.01])
        angle = lambda c: np.degrees(np.arccos(np.clip(np.abs(np.sum(c._frames(near)[3]["b"] * c._frames(near)[2], axis=1)), 0.0, 1.0)))
        cone, round_ = CCT(rho, 12e-3, 2, tilt=np.radians(al), order=n, lay="strip"), CCT(0.02, 12e-3, 2, tilt=np.radians(al), order=n, lay="strip")
        assert angle(cone).max() < 1.0 and angle(round_).min() > flat
        bd = cone.bending(1440)
        assert np.abs(bd["hard"]).max() < 1.0 and np.abs(bd["easy"]).max() > 200.0
    assert CCT(perpendicular_radius(2, 0.02, np.radians(60.0)), 12e-3, 2, tilt=np.radians(60.0), order=2, lay="strip").regression(2e-3, 720).max() > 1.0
    big = CCT(perpendicular_radius(2, 0.1, np.radians(70.0)), 14e-3, 2, tilt=np.radians(70.0), order=2, lay="strip")
    assert 0.4 < big.regression(2e-3, 720).max() < 0.7 and big.regression(4e-3, 720).max() > 1.0
    for bad in (dict(order=1), dict(radius=0.0), dict(tilt=0.0)):
        with pytest.raises(ValueError, match="perpendicular_radius"):
            perpendicular_radius(**dict(dict(order=2, radius=0.02, tilt=1.0), **bad))


def test_a_tape_on_a_canted_strip_has_the_flat_strips_resistance():
    """One and a half turns of a quadrupole layer, 100 mm radius, 70 degrees, a 2 mm tape as a developable strip
    with a terminal over an eighth of a turn at each end. The strip rolls out flat, so its terminal voltage is the
    line model's with the lengths of the line's own polygon: to -1.5e-5 on the round former and to -2.9e-4 on the
    cone former with 360 elements per turn (1e-3 asked: there the generators are close to crossing, regression
    0.57, and the mesh lines along them are strongly sheared); energy balanced to 1.3e-6 (1e-5 asked)."""
    W = 2e-3
    for radius in (0.1, perpendicular_radius(2, 0.1, np.radians(70.0))):
        path = CCT(radius, 14e-3, 1.5, tilt=np.radians(70.0), order=2, lay="strip", terminal=0.125)
        na = 360
        w = Winding(path, Ohmic(RS), height=W, n_along=na, n_across=2, terminals=ENDS)
        r = w.model().run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
        Ln = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path._line(na)[1], axis=0), axis=1))])
        a, b = Ln[len(w.electrodes()[0]["sheet_triangles"]) // 4], Ln[-1] - Ln[-1 - len(w.electrodes()[1]["sheet_triangles"]) // 4]
        expected = RS / W * (LAM / np.tanh(a / LAM) + LAM / np.tanh(b / LAM) + Ln[-1] - a - b)
        assert r["electrode_potential"]["in"] == pytest.approx(I0 * expected, rel=1e-3) and abs(balance(r)) < 1e-5
    with pytest.raises(ValueError, match="do not lie against each other"):
        Winding(path, Ohmic(RS), height=W, contact=1e-8, n_along=24, n_across=2)


def test_an_elliptic_bore_carries_circular_harmonics():
    """Brouwer's canted layer on an elliptic cylinder, half axes 25 and 10 mm, pitch 2 mm, 30 degrees, 300 turns:
    in the middle the field of the line itself (Biot-Savart of its polygon, 72 pieces per turn) at four points
    of the bore is the CIRCULAR harmonic B_y + i B_x = B_n (x + i y)^(n-1) with the paper's B_n, for the orders 1
    to 4 to 2.3e-3, 1.5e-3, 7.4e-3 and 9.0e-3 of the largest value among the points (2e-2 asked: the layer has
    ends, 0.3 m from the middle; with 400 turns the same numbers are 1.3e-3 to 3e-3), and along the axis the
    solenoid's mu0 I / pitch to 1.4e-3. The sextupole without its companion term of order 1 is no sextupole at all (it misses
    by 0.9 of the field's own size). For equal half axes the amplitudes and the harmonic are the round
    layer's."""
    A, B, w, tilt = 0.025, 0.010, 2e-3, np.radians(30.0)
    mu0 = 4e-7 * np.pi

    def field(path, P):
        pts = path._line(72)[1]
        out = np.zeros((len(P), 3))
        for i, p in enumerate(P):
            r1, r2 = pts[:-1] - p, pts[1:] - p
            n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
            out[i] = 1e-7 * ((n1 + n2) / (n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=1)))) @ np.cross(r1, r2)
        return out

    xy = np.array([[0.012, 0.0], [0.0, 0.006], [0.008, 0.004], [-0.01, 0.003]])
    for n in (1, 2, 3, 4):
        layer = CCT((A, B), w, 300, tilt=tilt, order=n)
        z = layer._line(72)[1][:, 2]
        Bf = field(layer, np.column_stack([xy, np.full(4, 0.5 * (z.min() + z.max()))]))
        want = elliptic_transfer(n, (A, B), w, tilt) * (xy[:, 0] + 1j * xy[:, 1]) ** (n - 1)
        scale = np.abs(want).max()
        np.testing.assert_allclose(Bf[:, 1], want.real, atol=2e-2 * scale)
        np.testing.assert_allclose(Bf[:, 0], want.imag, atol=2e-2 * scale)
        np.testing.assert_allclose(Bf[:, 2], mu0 / w, rtol=2e-3)
        assert layer.info()["semi_axes_m"] == [A, B] and sorted(layer.info()["normal_orders"]) == sorted(elliptic_amplitudes(n, (A, B), tilt))
        if n == 3:
            alone = CCT((A, B), w, 300, normal={3: B / np.tan(tilt) / 3.0})
            assert np.abs(field(alone, np.column_stack([xy, np.full(4, 0.5 * (z.min() + z.max()))]))[:, 1] - want.real).max() > 0.5 * scale
    # the edge lay's width is the ellipse's normal; equal half axes are the round layer
    _, r, t, b = CCT((A, B), w, 2, tilt=tilt)._line(48)
    normal = r * [B / A, A / B, 0.0]
    np.testing.assert_allclose(np.sum(b * normal, axis=1) / np.linalg.norm(normal, axis=1), np.sqrt(1.0 - np.sum(t * normal, axis=1) ** 2 / np.sum(normal**2, axis=1)), atol=1e-12)
    for n in (1, 2, 3, 4):
        assert elliptic_amplitudes(n, (0.03, 0.03), tilt) == pytest.approx({n: 0.03 / (n * np.tan(tilt))} | ({n - 2: 0.0} if n > 2 else {}))
    assert elliptic_transfer(1, (0.03, 0.03), w, tilt) == pytest.approx(-mu0 / (2.0 * w * np.tan(tilt)))
    np.testing.assert_allclose(CCT((0.03, 0.03), w, 2, tilt=tilt, order=2).position(np.linspace(0, 12, 9)), CCT(0.03, w, 2, tilt=tilt, order=2).position(np.linspace(0, 12, 9)), atol=1e-15)
    for bad in (dict(order=5), dict(semi_axes=(0.03, 0.0)), dict(tilt=0.0), dict(semi_axes=0.03)):
        with pytest.raises(ValueError, match="elliptic_amplitudes"):
            elliptic_amplitudes(**dict(dict(order=1, semi_axes=(A, B), tilt=tilt), **bad))


def test_multipoles_in_tesla_at_a_reference_radius_give_the_amplitudes():
    """A 30 mm layer of 4 mm pitch asked for B1 = 2 T, B2 = -0.5 T, B3 = 0.02 T, A1 = 0.1 T and A2 = 0.3 T at 20 mm.

    - With 8 kA: the field of the wound line (Biot-Savart of 320 turns, averaged over one pitch at the middle)
      has those harmonics to 2.3e-3 T for the dipoles and 1.1e-4 T for the others (5e-3 and 5e-4 asked). The
      dipoles' excess is the layer's ends, which are cut along the cant: 3.6e-2, 9.2e-3, 2.3e-3 T for 80, 160
      and 320 turns, falling with the square of the length.
    - With a tilt of 30 degrees instead: the strongest multipole at the line's radius (the dipole) has the
      amplitude radius / tan(tilt), the weights 1, -0.375, 0.0225 (normal) and 0.05, 0.225 (skew) are the
      multipoles at the line's radius in its units, and the current that makes the fields is returned,
      -7351 A: the amplitudes are the first case's times 8000 / -7351.
    - The weights are the ``geomHarm`` of the owner's Mathematica base line,
      z = sum_n geomHarm_n rad sin(n t) cot(tilt) / n + pitch t / (2 pi), which is this package's line."""
    R, w, R0, amps = 0.03, 0.004, 0.02, 8000.0
    normal, skew = {1: 2.0, 2: -0.5, 3: 0.02}, {1: 0.1, 2: 0.3}
    d = cct_amplitudes(R, w, R0, normal=normal, skew=skew, current=amps)
    mu0 = 4e-7 * np.pi
    assert d["normal"][2] == pytest.approx(-2.0 * w * R * -0.5 * (R / R0) / (mu0 * amps * 2), rel=1e-13) and d["current"] == amps

    def harmonics(turns):
        r = CCT(R, w, turns, normal=d["normal"], skew=d["skew"]).position(np.linspace(0.0, 2.0 * np.pi * turns, 180 * turns + 1))
        th, F = np.arange(16) * np.pi / 8.0, 0.0
        for k in range(4):
            P = np.column_stack([R0 * np.cos(th), R0 * np.sin(th), np.full(16, r[:, 2].mean() + ((k + 0.5) / 4.0 - 0.5) * w)])
            r1, r2 = r[None, :-1] - P[:, None], r[None, 1:] - P[:, None]
            n1, n2 = np.linalg.norm(r1, axis=2), np.linalg.norm(r2, axis=2)
            B = amps * 1e-7 * np.einsum("ps,psk->pk", (n1 + n2) / (n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=2))), np.cross(r1, r2))
            F = F + (B[:, 1] + 1j * B[:, 0]) / 4.0
        return np.fft.fft(F) / 16.0  # B_y + i B_x = sum_n C_n e^(i (n - 1) theta) on the reference circle

    C = harmonics(320)
    np.testing.assert_allclose(C[:1].real, [2.0], atol=5e-3)
    np.testing.assert_allclose(C[1:4].real, [-0.5, 0.02, 0.0], atol=5e-4)
    np.testing.assert_allclose(C[:4].imag, [0.1, 0.3, 0.0, 0.0], atol=5e-4)
    excess = [harmonics(t)[0].real - 2.0 for t in (80, 160)] + [C[0].real - 2.0]
    assert excess[0] == pytest.approx(4.0 * excess[1], rel=0.1) and excess[1] == pytest.approx(4.0 * excess[2], rel=0.1)
    tilt = np.radians(30.0)
    e = cct_amplitudes(R, w, R0, normal=normal, skew=skew, tilt=tilt)
    assert e["tilt"] == pytest.approx(tilt, rel=1e-13) and e["current"] == pytest.approx(-7351.05, abs=0.01)
    assert e["normal"][1] == pytest.approx(R / np.tan(tilt), rel=1e-13)
    assert e["weights_normal"] == pytest.approx({1: 1.0, 2: -0.375, 3: 0.0225}) and e["weights_skew"] == pytest.approx({1: 0.05, 2: 0.225})
    for kind in ("normal", "skew"):
        for n, a in e[kind].items():
            assert a == pytest.approx(d[kind][n] * amps / e["current"], rel=1e-12)
            assert a == pytest.approx(e["weights_" + kind][n] * R / (n * np.tan(tilt)), rel=1e-12)  # the Mathematica line's amplitude
    assert d["weights_normal"] == pytest.approx(e["weights_normal"]) and d["tilt"] == pytest.approx(np.arctan(R / d["normal"][1]))
    for bad in (dict(), dict(current=1.0, tilt=0.5), dict(current=0.0), dict(tilt=2.0), dict(current=1.0, normal={0: 1.0}), dict(current=1.0, normal={1: 0.0}, skew=None), dict(current=1.0, reference_radius=0.0)):
        with pytest.raises(ValueError, match="cct_amplitudes"):
            cct_amplitudes(**dict(dict(radius=R, pitch=w, reference_radius=R0, normal=normal, skew=skew), **bad))
