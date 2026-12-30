"""``coils.joined``: paths joined end to end, a path reversed or mirrored, and the cloverleaf turn. Against what
does not come from its code: ``Route`` (the same pieces in one path), the symmetries of the constructions, the
properties of a developable strip, and the resistance of the flat strip. The numbers in the docstrings are measured
(ARM, 2026-12-30)."""

import numpy as np
import pytest

from rebco_ai.coils import BezierStrip, Joined, Reversed, Route, Winding, bezier_between, cloverleaf
from rebco_ai.conductors.sheet import Ohmic

W, RS, RHO, I0 = 4e-3, 1e-5, 2e-9, 50.0  # the strip of ``test_em3d_windings``: width, sheet resistance, terminal layer, current
LAM = np.sqrt(RHO / RS)
ENDS = [dict(name="in", end="start", rho=RHO), dict(name="out", end="end", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
EX, EY, EZ = np.eye(3)


def test_joined_pieces_are_the_route_of_the_same_sections():
    """Pieces given as paths of their own, each anywhere in space, are moved onto one another: a straight, a
    quarter bend the easy way, a twist and a bend the hard way as four separate paths give the stations of the one
    ``Route`` with those sections to 3e-17 m (1e-14 asked), frame and all; so do the sections given as tuples.
    Without a start the first piece stays where it is."""
    sections = [("straight", 0.02), ("easy", 0.03, 0.5 * np.pi), ("twist", 0.04, 0.7), ("hard", 0.05, -0.4)]
    route = Route((0.1, 0.2, 0.3), EZ, EX, sections)
    apart = [Route((1.0 + i, -2.0, 0.5 * i), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0), [sec]) for i, sec in enumerate(sections)]
    L = np.linspace(-0.01, route.length + 0.01, 41)
    for pieces in (apart, sections):
        j = Joined(pieces, start=(0.1, 0.2, 0.3), direction=EZ, across=EX)
        assert j.length == pytest.approx(route.length, rel=1e-15)
        for a, c in zip(j.frame(L), route.frame(L), strict=True):
            np.testing.assert_allclose(a, c, atol=1e-14)
    q, r, _, _, skew = Joined(sections, start=(0.1, 0.2, 0.3), direction=EZ, across=EX)._line(9)
    np.testing.assert_allclose(r, route._line(9)[1], atol=1e-14)
    assert np.all(skew == 0.0) and len(q) == 10
    here = Joined([apart[0], sections[1]])
    np.testing.assert_allclose(here.frame([0.0])[0], [[1.0, -2.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(here.end_direction, np.cross(here.frame([0.0])[2][0], here.frame([0.0])[1][0]), atol=1e-15)  # an easy quarter bend ends along the normal
    for bad in (dict(pieces=[]), dict(pieces=[("straight", 0.01)], start=(0, 0, 0)), dict(pieces=[42])):
        with pytest.raises(ValueError, match="Joined"):
            Joined(**bad)
    with pytest.raises(ValueError, match="at least one"):
        Joined(sections).sheet(W, 3, 1)


def test_a_reversed_path_is_the_path_run_backwards_and_a_mirrored_one_its_image():
    """Reversed: the same points from the other end, direction and width both turned over, so the sheet's normal
    b x t stays (round-off). Mirrored in a plane and reversed: the mirror image of every point, the normal the
    image of the normal, the skew of a strip's generators with the other sign; the image is as much a developable
    strip as the original (hard-way curvature 0.02 1/m of 234)."""
    route = Route((0.0, 0.0, 0.0), EZ, EX, [("straight", 0.02), ("easy", 0.03, 1.0), ("hard", 0.05, 0.5)])
    back = Reversed(route)
    L = np.linspace(0.0, route.length, 23)
    r, t, b = route.frame(route.length - L)
    for a, c in zip(back.frame(L), (r, -t, -b), strict=True):
        np.testing.assert_allclose(a, c, atol=1e-15)
    uv = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 1], [5, 2], [6, 4], [6, 10]], float) * [12e-3, 5e-3]
    ear = BezierStrip(bezier_between(((0.0, 0.0, 0.0), EY, EX), ((-0.05, 0.0, 0.02), -EX, EY), uv, uv), across=EZ)
    image = Reversed(ear, mirror=EX, point=(0.01, 0.0, 0.0))
    L = np.linspace(0.0, ear.length, 31)
    g, h = ear.strip(ear.length - L), image.strip(L)
    flip = lambda v: v * [-1.0, 1.0, 1.0]
    np.testing.assert_allclose(h["r"], flip(g["r"]) + [0.02, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(h["t"], -flip(g["t"]), atol=1e-15)
    np.testing.assert_allclose(np.cross(h["b"], h["t"]), flip(np.cross(g["b"], g["t"])), atol=1e-15)
    np.testing.assert_allclose(h["skew"], -g["skew"], atol=1e-15)
    bd = image.bending(400)
    assert np.abs(bd["hard"]).max() < 0.1 and np.abs(bd["easy"]).max() > 200.0
    with pytest.raises(ValueError, match="Reversed"):
        Reversed("a path")


def test_the_cloverleaf_turn_closes_and_is_a_strip_all_the_way():
    """Project-Rat's default cloverleaf (long sides 164 mm, bridge 60 mm, lifted 20 mm, strengths 12.95 and
    5.18 mm) 5 mm outside the aperture's dimensions:

    - the turn closes: the end is the start to 8e-19 m and its frame the start's (1e-8 asked: the ears' end frames are good
      to about 1e-10, a quotient of two quantities that vanish there);
    - it is the same turned by half a turn about z (1.3e-11 m; 1e-9 asked) and mirrored in x (the two ears of an
      end are images of one another);
    - the long sides lie in z = 0 at x = +-(30 + 5) mm, the bridges at z = 20 mm at y = +-(82 + 5) mm, and the
      ears reach 90.3 mm in x and 142.3 mm in y;
    - nowhere is the tape bent in its plane: 2.0e-4 1/m by differences with 2400 elements, of 41 1/m the easy
      way and 7.3 rad/m of twist (1e-2 asked); every joint is smooth (direction and width continuous);
    - a 12 mm tape can be wound: regression 0.10 on the ear (below 1)."""
    turn, ear = cloverleaf(0.164, 0.06, 0.020, pack=5e-3, parts=True)
    assert turn.closure[0] < 1e-8 and turn.closure[1] < 1e-7 and len(turn.pieces) == 12
    assert turn.length == pytest.approx(2.0 * 0.164 + 2.0 * 0.06 + 4.0 * ear.length, rel=1e-14)
    L = np.linspace(0.0, 0.5 * turn.length, 201)
    a, c = turn.strip(L), turn.strip(L + 0.5 * turn.length)
    np.testing.assert_allclose(c["r"], a["r"] * [-1.0, -1.0, 1.0], atol=1e-9)
    quarter = turn.strip(0.5 * turn.length - np.linspace(0.0, 0.25 * turn.length, 101))
    np.testing.assert_allclose(quarter["r"], turn.strip(np.linspace(0.0, 0.25 * turn.length, 101))["r"] * [-1.0, 1.0, 1.0] + [0.0, 0.0, 0.0], atol=1e-9)
    Lg = np.linspace(0.0, turn.length, 2401)
    g = turn.strip(Lg)
    r = g["r"]
    piece = np.clip(np.searchsorted(turn._L0, Lg, side="right") - 1, 0, 11)
    np.testing.assert_allclose([r[:, 0].max(), r[:, 1].max(), r[:, 2].min(), r[:, 2].max()], [0.0903, 0.1423, 0.0, 0.020], atol=1e-4)
    side, top = np.isin(piece, [0, 5, 6, 11]), np.isin(piece, [2, 3, 8, 9])  # the straight pieces: long sides, bridges
    np.testing.assert_allclose(r[side, 2], 0.0, atol=1e-8)  # 5e-12 m on ARM: the ear's binormal where its curvature vanishes is a quotient of two small numbers
    np.testing.assert_allclose(r[top, 2], 0.020, atol=1e-8)
    np.testing.assert_allclose(np.abs(r[side, 0]), 0.035, atol=1e-8)
    np.testing.assert_allclose(np.abs(r[top, 1]), 0.087, atol=1e-8)
    assert np.abs(np.sum(g["t"] * g["b"], axis=1)).max() < 1e-14
    bd = turn.bending(2400)
    assert np.abs(bd["hard"]).max() < 1e-2 and 35.0 < np.abs(bd["easy"]).max() < 45.0 and 5.0 < np.abs(bd["twist"]).max() < 9.0
    for L0 in turn._L0[1:-1]:
        j = turn.strip(np.array([L0 - 1e-9, L0 + 1e-9]))
        assert np.linalg.norm(j["t"][1] - j["t"][0]) < 1e-7 and np.linalg.norm(j["b"][1] - j["b"][0]) < 1e-7 and np.abs(j["skew"]).max() < 1e-7
    assert ear.regression(12e-3).max() < 0.2
    for bad in (dict(straight=0.0), dict(bridge=-1.0), dict(height=0.0), dict(pack=-1e-3), dict(strength=(0.01, 0.0))):
        with pytest.raises(ValueError, match="cloverleaf"):
            cloverleaf(**dict(dict(straight=0.164, bridge=0.06, height=0.02), **bad))


def test_a_tape_on_a_cloverleaf_turn_has_the_flat_strips_resistance():
    """The turn is flat pieces and developable strips joined without a kink, so a tape on it, cut where the turn
    starts and fed through a terminal at each end, is the straight strip of the turn's length: the terminal
    voltage is the line model's to -2.2e-5 with 608 x 2 elements of 2 mm (5e-4 asked), energy balanced to 3.0e-8
    (1e-6 asked)."""
    turn = cloverleaf(0.164, 0.06, 0.020, pack=5e-3, terminal=20e-3)
    n = 608
    w = Winding(turn, Ohmic(RS), height=W, n_along=n, n_across=2, terminals=ENDS)
    r = w.model().run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    Ln = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(turn._line(n)[1], axis=0), axis=1))])
    under_in = Ln[len(w.electrodes()[0]["sheet_triangles"]) // 4]
    under_out = Ln[-1] - Ln[-1 - len(w.electrodes()[1]["sheet_triangles"]) // 4]
    expected = RS / W * (LAM / np.tanh(under_in / LAM) + LAM / np.tanh(under_out / LAM) + Ln[-1] - under_in - under_out)
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * expected, rel=5e-4) and abs(balance(r)) < 1e-6
    assert w.info()["paths"][0]["type"] == "Joined" and len(w.info()["paths"][0]["pieces"]) == 12
