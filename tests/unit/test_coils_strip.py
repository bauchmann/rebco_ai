"""``coils.strip``: a tape as a developable strip along a base curve. Against what does not come from its code: the
closed forms of a circular helix, the two properties that define the strip (it rolls out flat, so every line at a
fixed place across the tape is as long as its image in the plane; the base curve is straight in it, so there is
no bending in the tape's plane), and the resistance of the flat strip. The numbers in the docstrings are measured
(ARM, 2026-12-30)."""

import numpy as np
import pytest

from rebco_ai.coils import BezierStrip, Winding, bezier_between, strip_frame
from rebco_ai.conductors.sheet import Ohmic

W, RS, RHO, I0 = 4e-3, 1e-5, 2e-9, 50.0  # the strip of ``test_em3d_windings``: width, sheet resistance, terminal layer, current
LAM = np.sqrt(RHO / RS)
ENDS = [dict(name="in", end="start", rho=RHO), dict(name="out", end="end", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
EX, EY, EZ = np.eye(3)


def ear(s1=12e-3, s3=5e-3, rise=20e-3, across=50e-3):
    """Control points of a connection out of the plane, of the kind a cloverleaf end is made of: it leaves along y
    at the origin with its normal along x and arrives along -x, ``rise`` higher, with its normal along y. Eight
    points belong to each end, the first four on the end's own line and all in the plane of its direction and
    normal (the multiples are those of Project-Rat's cloverleaf)."""
    uv = np.array([[0, 0], [s1, 0], [2 * s1, 0], [3 * s1, 0], [4 * s1, s3], [5 * s1, 2 * s3], [6 * s1, 4 * s3], [6 * s1, 10 * s3]], float)
    return bezier_between(((0.0, 0.0, 0.0), EY, EX), ((-across, 0.0, rise), -EX, EY), uv, uv)


def helix(R, c, th):
    """First, second and third derivative by the angle of the helix (R cos, R sin, c angle)."""
    o = np.zeros_like(th)
    return np.column_stack([-R * np.sin(th), R * np.cos(th), c + o]), np.column_stack([-R * np.cos(th), -R * np.sin(th), o]), np.column_stack([R * np.sin(th), -R * np.cos(th), o])


def test_the_strip_on_a_helix_has_its_generators_along_the_axis():
    """A circular helix of radius R and pitch 2 pi c: curvature R / (R^2 + c^2), torsion c / (R^2 + c^2), and the
    Darboux vector along the axis, so the strip is the cylinder's tape wound on edge (Nes et al., eq. 4.5 to 4.7).
    ``strip_frame`` gives all three to 2e-16. The skew is c / R, constant, so a tape of any width can be wound
    (regression zero). An extra twist angle zeta about the curve leaves kappa cos(zeta) of easy-way curvature
    and turns the width by zeta, right-handed about the direction of travel."""
    R, c = 10e-3, 20e-3 / (2.0 * np.pi)
    th = np.linspace(0.0, 6.0 * np.pi, 50)
    g = strip_frame(*helix(R, c, th))
    gen = g["b"] + g["skew"][:, None] * g["t"]
    np.testing.assert_allclose(gen / np.linalg.norm(gen, axis=1)[:, None], np.tile(EZ, (50, 1)), atol=1e-14)
    np.testing.assert_allclose(g["curvature"], R / (R**2 + c**2), rtol=1e-14)
    np.testing.assert_allclose(g["torsion"], c / (R**2 + c**2), rtol=1e-14)
    np.testing.assert_allclose(g["skew"], c / R, rtol=1e-14)
    assert g["defined"].all() and np.abs(np.sum(g["t"] * g["b"], axis=1)).max() < 1e-15
    np.testing.assert_allclose(strip_frame(*helix(R, c, th), like=-EZ)["b"], -g["b"], atol=1e-15)
    z = 0.3
    gz = strip_frame(*helix(R, c, th), zeta=z, dzeta=0.0)
    np.testing.assert_allclose(gz["curvature"], np.cos(z) * R / (R**2 + c**2), rtol=1e-14)
    np.testing.assert_allclose(gz["b"], np.cos(z) * g["b"] + np.sin(z) * np.cross(g["t"], g["b"]), atol=1e-15)
    with pytest.raises(ValueError, match="stands still"):
        strip_frame(np.zeros((2, 3)), np.ones((2, 3)), np.ones((2, 3)))
    straight = strip_frame(np.tile(EX, (3, 1)), np.zeros((3, 3)), np.zeros((3, 3)), like=EZ)
    np.testing.assert_allclose(straight["b"], np.tile(EZ, (3, 1)), atol=1e-15)
    assert not straight["defined"].any() and np.all(straight["skew"] == 0.0)


def test_a_bezier_strip_rolls_out_flat_and_is_not_bent_in_its_plane():
    """A connection that leaves along y and arrives along -x, 20 mm higher (sixteen control points, the
    cloverleaf's rule), with a 12 mm tape. What makes it a developable strip with the base curve straight in it:

    - every line at a fixed place w across the tape is as long as its image in the plane, the base curve's length
      plus w times the change of the skew, here the base curve's own length since the skew is zero at both ends.
      Measured on the sheet's mesh lines: the two edges and the middle agree to 2.5e-7 m of 0.17 m with 400
      elements (the polygons' own error is -3.0e-6 m; 5e-7 m asked for the difference), where the strip along
      the binormal alone, without the skew, has both edges 0.38 mm longer;
    - no bending in the tape's plane: 0.016 1/m by differences with 400 elements, of 234 1/m the easy way
      (0.1 1/m asked).

    The ends are straight and flat as the rule of the control points says: curvature and skew vanish there. The
    generators cross nowhere inside the tape (regression 0.44 at most). On a plane curve the width is the plane's
    normal and there is no skew."""
    Wt = 12e-3
    bz = BezierStrip(ear(), across=EZ)
    n = 400
    mesh, info = bz.sheet(Wt, n, 2)
    p = mesh.p[: (n + 1) * 3].reshape(n + 1, 3, 3)
    length = np.array([np.linalg.norm(np.diff(p[:, i], axis=0), axis=1).sum() for i in range(3)])
    assert info["length"] == pytest.approx(length[1], rel=1e-14) and abs(length[1] - bz.length) < 5e-6
    assert np.abs(length - length[1]).max() < 5e-7
    g = bz.strip(np.linspace(0.0, bz.length, n + 1))
    assert g["skew"][0] == 0.0 and abs(g["skew"][-1]) < 1e-9 and 0.5 < np.abs(g["skew"]).max() < 1.0
    assert g["curvature"][0] == 0.0 and abs(g["curvature"][-1]) < 1e-6 and np.abs(g["curvature"]).max() > 100.0
    np.testing.assert_allclose([g["t"][0], g["t"][-1], g["b"][0], g["b"][-1]], [EY, -EX, EZ, EZ], atol=1e-9)
    plain = (g["r"][:, None, :] + np.array([-0.5 * Wt, 0.5 * Wt])[None, :, None] * g["b"][:, None, :])
    assert np.all(np.linalg.norm(np.diff(plain, axis=0), axis=2).sum(axis=0) - length[1] > 2e-4)  # the binormal's strip is no strip of paper
    bd = bz.bending(n)
    assert np.abs(bd["hard"]).max() < 0.1 and np.abs(bd["easy"]).max() > 200.0
    assert 0.3 < bz.regression(Wt).max() < 1.0 and bz.regression(40e-3).max() > 1.0
    r, t, b = bz.frame([0.5 * bz.length, 0.0, bz.length + 0.01])
    np.testing.assert_allclose(r[2], g["r"][-1] - 0.01 * EX, atol=1e-12)
    np.testing.assert_allclose(np.sum(t * b, axis=1), 0.0, atol=1e-15)
    flat = BezierStrip(np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.03, 0.03, 0.0]]), across=-EZ)
    gf = flat.strip(np.linspace(0.0, flat.length, 9))
    np.testing.assert_allclose(gf["b"], np.tile(-EZ, (9, 1)), atol=1e-14)
    assert np.all(gf["skew"] == 0.0) and np.all(gf["curvature"] < 0.0)  # it bends away from b x t


def test_an_extra_twist_costs_hard_way_bending():
    """A quarter circle of 30 mm radius as a plane cubic, the tape turned about it by a constant angle zeta: of the
    curve's curvature, cos(zeta) is left the easy way and sin(zeta) is bending in the tape's plane. By differences
    on the frame with 200 elements: hard / easy = tan(zeta) and their root sum of squares the untwisted
    strip's curvature, both to round-off (2e-16; 1e-3 asked of each): the twist turns the frame and nothing else."""
    a, k = 30e-3, 4.0 / 3.0 * (np.sqrt(2.0) - 1.0)
    quarter = np.array([[0.0, 0.0, 0.0], [k * a, 0.0, 0.0], [a, (1.0 - k) * a, 0.0], [a, a, 0.0]])
    z = 0.4
    bz = BezierStrip(quarter, across=EZ, twist=(lambda u: z + 0.0 * u, lambda u: 0.0 * u))
    bd, plain = bz.bending(200), BezierStrip(quarter, across=EZ).bending(200)
    np.testing.assert_allclose(np.abs(bd["hard"] / bd["easy"]), np.tan(z), rtol=1e-3)
    np.testing.assert_allclose(np.hypot(bd["easy"], bd["hard"]), np.abs(plain["easy"]), rtol=1e-3)
    assert np.abs(plain["hard"]).max() < 1e-9 and 0.98 < np.abs(plain["easy"]).mean() * a < 1.02
    assert bz.info()["orientation"] == "developable strip with an extra twist"
    with pytest.raises(ValueError, match="twist is"):
        BezierStrip(quarter, twist=lambda u: u)


def test_control_points_between_two_ends_and_what_is_refused():
    """``bezier_between``: the points of the start in their order from it, those of the end in reverse; u counts
    into the curve from either end, v along the end's normal, w along normal x direction. A straight line needs
    ``across``."""
    P = bezier_between(((0, 0, 0), EX, EY), ((1, 1, 0), EY, -EX), [[0, 0, 0], [0.2, 0, 0], [0.4, 0.1, 0.05]], [[0, 0], [0.3, 0]])
    np.testing.assert_allclose(P, [[0, 0, 0], [0.2, 0, 0], [0.4, 0.1, -0.05], [1, 0.7, 0], [1, 1, 0]], atol=1e-15)
    with pytest.raises(ValueError, match="bezier_between"):
        bezier_between(((0, 0, 0), EX, EY), ((1, 1, 0), EY, -EX), [0, 0], [[0, 0]])
    with pytest.raises(ValueError, match="across is along the path"):
        bezier_between(((0, 0, 0), EX, EX), ((1, 1, 0), EY, -EX), [[0, 0]], [[0, 0]])
    with pytest.raises(ValueError, match="straight line"):
        BezierStrip(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    line = BezierStrip(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), across=(0.0, 1.0, 1.0))
    np.testing.assert_allclose(line.frame([0.5])[2], [[0.0, np.sqrt(0.5), np.sqrt(0.5)]], atol=1e-15)


def test_a_tape_on_a_bezier_strip_has_the_flat_strips_resistance():
    """The strip rolls out flat, so between two terminals it is the straight strip of its length: the terminal
    voltage of the ear with a 4 mm tape is the line model's to -1.6e-4 with 170 x 4 elements, -4.7e-5 with 340 x 4 (the straight
    strip's own error with 1 mm elements is -2.1e-4; 5e-4 asked), energy balanced to 1.4e-10 (1e-8 asked)."""
    path = BezierStrip(ear(), across=EZ, terminal=10e-3)
    n = 170
    w = Winding(path, Ohmic(RS), height=W, n_along=n, n_across=4, terminals=ENDS)
    r = w.model().run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    under = len(w.electrodes()[0]["sheet_triangles"]) / (4 * 2) * path.length / n  # the length under a terminal, in whole elements
    expected = RS / W * (2.0 * LAM / np.tanh(under / LAM) + path.length - 2.0 * under)
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * expected, rel=5e-4) and abs(balance(r)) < 1e-8
    assert w.info()["paths"][0]["type"] == "BezierStrip"
