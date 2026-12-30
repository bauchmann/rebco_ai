"""``coils.Route``: a cable that goes straight, bends the hard way, bends the easy way and twists, piece after
piece. Against what does not come from its code: the closed forms of ROXIE's block types "hardway bend", "softway
bend" and "twist" with a circular bend (a rigid turn of the block's section about a fixed axis; written here from
their definition, not taken from a ROXIE run), closed figures, the curvatures that were asked for, and the line
model of a strip fed through its terminals. The numbers in the docstrings are measured (ARM, 2026-12-30)."""

import numpy as np
import pytest

from rebco_ai.coils import Route, Straight, Winding
from rebco_ai.coils.cable_path import cable_along
from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Roebel

W, RS, RHO, I0 = 4e-3, 1e-5, 2e-9, 50.0  # the strip of ``test_em3d_windings``: width, sheet resistance, terminal layer, current
LAM = np.sqrt(RHO / RS)
ENDS = [dict(name="in", end="start", rho=RHO), dict(name="out", end="end", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
EX, EY, EZ = np.eye(3)


def edges(mesh, n_along, n_across):
    """The nodes of a sheet of ``rect_mesh`` as (stations, across, 3)."""
    return mesh.p[: (n_along + 1) * (n_across + 1)].reshape(n_along + 1, n_across + 1, 3)


def test_a_hard_way_bend_is_roxies_block_turned_in_the_plane_of_its_wide_face():
    """ROXIE's hardway bend with a circular bend: after a straight part Z0 every corner of the block moves on a
    circle in the x-z plane, x = x_k - A_k (1 - cos phi), z = Z0 + A_k sin phi, y unchanged, A_k that corner's own
    radius (the radius of the inner edge, or that plus the cable's width). ``Route`` with the width along -x gives
    the two edges of the sheet on exactly those circles (2.8e-17 m; 1e-14 asked), the sheet flat in the plane y = y0
    and its normal along y. A negative angle bends to the other side, the mirror image in x."""
    Z0, R, gamma, x0, y0, n = 0.03, 0.05, np.radians(70.0), 0.2, 0.01, 40
    route = Route((x0, y0, 0.0), EZ, -EX, [("straight", Z0), ("hard", R, gamma)])
    mesh, info = route.sheet(W, n, 2)
    p = edges(mesh, n, 2)
    s = info["s"][: (n + 1) * 3].reshape(n + 1, 3)[:, 0] * route.length
    phi = np.clip(s - Z0, 0.0, None) / R
    for i, w in enumerate((-0.5 * W, 0.0, 0.5 * W)):  # the place across, along -x: the corner starts at x0 - w with the radius R - w
        xk, Ak = x0 - w, R - w
        np.testing.assert_allclose(p[:, i, 0], xk - Ak * (1.0 - np.cos(phi)), atol=1e-14)
        np.testing.assert_allclose(p[:, i, 2], np.minimum(s, Z0) + Ak * np.sin(phi), atol=1e-14)
    np.testing.assert_allclose(p[:, :, 1], y0, atol=1e-15)
    np.testing.assert_allclose(mesh.n, np.tile(EY, (mesh.Ne, 1)), atol=1e-12)
    assert route.length == pytest.approx(Z0 + R * gamma, rel=1e-15)
    other = Route((x0, y0, 0.0), EZ, -EX, [("straight", Z0), ("hard", R, -gamma)])
    np.testing.assert_allclose(other.frame(s)[0], route.frame(s)[0] * [-1.0, 1.0, 1.0] + [2.0 * x0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(other.end_across, route.end_across * [1.0, 1.0, -1.0], atol=1e-15)


def test_an_easy_way_bend_is_roxies_block_of_concentric_cables():
    """ROXIE's softway bend with a circular bend: the cables of the block lie on concentric circles about one axis,
    x = x_k - B_k (1 - cos phi), z = Z0 + B_k sin phi, B_k each cable's radius. ``Route`` with the width along y
    and a negative angle (towards -x, away from the sheet's normal +x): the line and two tapes beside it
    (``offset``) are those circles to 1.4e-17 m (1e-14 asked), the width stays along y, and the tapes' own lengths
    differ as their radii."""
    Z0, R, gamma, n = 0.02, 0.04, np.radians(120.0), 60
    route = Route((0.0, 0.0, 0.0), EZ, EY, [("straight", Z0), ("easy", R, -gamma)])
    for o in (-0.3e-3, 0.0, 0.3e-3):  # a tape this far along t x b = -x: nearer the axis, its radius R - o
        mesh, info = route.sheet(W, n, 1, offset=o)
        p = edges(mesh, n, 1)
        s = info["s"][: (n + 1) * 2].reshape(n + 1, 2)[:, 0] * route.length
        phi, Bk = np.clip(s - Z0, 0.0, None) / R, R - o
        np.testing.assert_allclose(p[:, :, 0], np.tile((-o - Bk * (1.0 - np.cos(phi)))[:, None], 2), atol=1e-14)
        np.testing.assert_allclose(p[:, :, 2], np.tile((np.minimum(s, Z0) + Bk * np.sin(phi))[:, None], 2), atol=1e-14)
        np.testing.assert_allclose(p[:, :, 1], np.tile([-0.5 * W, 0.5 * W], (n + 1, 1)), atol=1e-15)
    np.testing.assert_allclose(route.frame(np.linspace(0.0, route.length, 7))[2], np.tile(EY, (7, 1)), atol=1e-15)


def test_a_twist_is_roxies_section_turned_about_the_cable():
    """ROXIE's twist about the block's centre: the section turns in its plane by the angle, evenly with z,
    x = px + vx cos - vy sin, y = py + vx sin + vy cos. ``Route``'s twist along z is that turn for a point of the
    width and for a tape beside the line (3.5e-18 m; 1e-14 asked): right-handed about the direction for a positive
    angle. ``bending()`` reports the rate, angle / length, with that sign (to 2.6e-6 of it with 400 elements; 1e-4
    asked), and no bending of the line."""
    L, gamma, n = 0.05, np.radians(90.0), 50
    route = Route((0.01, 0.02, 0.0), EZ, EX, [("twist", L, gamma)])
    o = 0.4e-3
    mesh, _ = route.sheet(W, n, 2, offset=o)
    p = edges(mesh, n, 2)
    th = gamma * np.linspace(0.0, 1.0, n + 1)
    for i, w in enumerate((-0.5 * W, 0.0, 0.5 * W)):  # at the start: w along x, the offset along t x b = z x x = y
        vx, vy = w, o
        np.testing.assert_allclose(p[:, i, 0], 0.01 + vx * np.cos(th) - vy * np.sin(th), atol=1e-14)
        np.testing.assert_allclose(p[:, i, 1], 0.02 + vx * np.sin(th) + vy * np.cos(th), atol=1e-14)
        np.testing.assert_allclose(p[:, i, 2], L * np.linspace(0.0, 1.0, n + 1), atol=1e-14)
    np.testing.assert_allclose(route.end_across, EY, atol=1e-15)
    bd = route.bending(400)
    np.testing.assert_allclose(bd["twist"], gamma / L, rtol=1e-4)
    assert np.abs(bd["easy"]).max() == 0.0 and np.abs(bd["hard"]).max() == 0.0


def test_pieces_join_and_closed_figures_close():
    """Every piece starts where and as the one before ends. Four easy quarter bends with straights between them
    are a closed rounded square: the end is the start and its frame the start's (2.4e-16; 1e-14 asked). A layer jump
    is two hard bends of opposite sense: the cable ends parallel to itself, displaced along its width by
    2 R (1 - cos a) and advanced by 2 R sin a, its width where it was. A twist by pi between two equal hard bends
    turns the second one back: the figure ends on the first straight's line shifted by what an S gives. The
    curvatures that ``bending()`` finds by differences are the ones asked for inside every piece (hard 1 / R to
    2.4e-7 of it with 1600 elements, easy to 3.9e-6; 1e-4 asked); the frame stays orthonormal (2.2e-16). The stations
    hold every joint, and the elements are shared out by length, one at least for each piece."""
    R, S = 0.03, 0.02
    square = Route((0.0, 0.0, 0.0), EX, EZ, [("straight", S), ("easy", R, 0.5 * np.pi)] * 4)
    np.testing.assert_allclose(square.end, 0.0, atol=1e-14)
    np.testing.assert_allclose([square.end_direction, square.end_across], [EX, EZ], atol=1e-14)
    assert square.length == pytest.approx(4.0 * S + 2.0 * np.pi * R, rel=1e-15)
    a = np.radians(25.0)
    jump = Route((0.0, 0.0, 0.0), EZ, EX, [("straight", S), ("hard", R, a), ("hard", R, -a), ("straight", S)])
    np.testing.assert_allclose(jump.end, [2.0 * R * (1.0 - np.cos(a)), 0.0, 2.0 * S + 2.0 * R * np.sin(a)], atol=1e-15)
    np.testing.assert_allclose([jump.end_direction, jump.end_across], [EZ, EX], atol=1e-15)
    turned = Route((0.0, 0.0, 0.0), EZ, EX, [("hard", R, a), ("twist", S, np.pi), ("hard", R, a)])
    np.testing.assert_allclose(turned.end_direction, EZ, atol=1e-15)
    np.testing.assert_allclose(turned.end_across, -EX, atol=1e-15)
    q, _, t, b = jump._line(1600)
    assert np.abs(np.sum(t * b, axis=1)).max() < 1e-15 and np.abs(np.linalg.norm(b, axis=1) - 1.0).max() < 1e-15
    for L0 in jump._L0:
        assert np.abs(q * jump.length - L0).min() < 1e-15
    bd = jump.bending(1600)
    inside = lambda lo, hi: (bd["length"] > lo + 1e-3) & (bd["length"] < hi - 1e-3)
    np.testing.assert_allclose(bd["hard"][inside(S, S + R * a)], 1.0 / R, rtol=1e-4)
    np.testing.assert_allclose(bd["hard"][inside(S + R * a, S + 2.0 * R * a)], -1.0 / R, rtol=1e-4)
    assert np.abs(bd["easy"]).max() < 1e-9 and np.abs(bd["twist"]).max() < 1e-9
    assert np.abs(square.bending(1600)["easy"]).max() == pytest.approx(1.0 / R, rel=1e-4)
    ne = np.diff(np.searchsorted(jump._line(7)[0] * jump.length, jump._L0 - 1e-12))
    assert ne.sum() == 7 and ne.min() >= 1
    # beyond its ends the line goes straight on
    rr, tt, _ = jump.frame([-0.01, jump.length + 0.01])
    np.testing.assert_allclose(rr, [[0.0, 0.0, -0.01], jump.end + 0.01 * EZ], atol=1e-15)
    np.testing.assert_allclose(tt, [EZ, EZ], atol=1e-15)


def test_what_a_route_refuses():
    for bad in ([], [("bend", 0.01, 1.0)], [("hard", 0.01)], [("straight", 0.0)], [("easy", -0.01, 1.0)], [("twist", 0.01, 0.0)], [("straight", 0.01, 1.0)]):
        with pytest.raises(ValueError, match="Route"):
            Route((0, 0, 0), EZ, EX, bad)
    with pytest.raises(ValueError, match="Route"):
        Route((0, 0, 0), (0, 0, 0), EX, [("straight", 0.01)])
    with pytest.raises(ValueError, match="across is along the path"):
        Route((0, 0, 0), EZ, EZ, [("straight", 0.01)])
    with pytest.raises(ValueError, match="at least one"):
        Route((0, 0, 0), EZ, EX, [("straight", 0.01), ("easy", 0.01, 1.0)]).sheet(W, 1, 1)


def test_a_tape_on_a_route_is_a_winding_and_a_cable_is_laid_along_it():
    """A strip of 60 mm fed through a terminal over 10 mm at each end, its middle 30 mm one piece of each kind, 1 mm
    elements. Against the line model of the straight strip, whose own error with these elements is -2.1e-4:

        easy bend by 90 degrees   the flat strip rolled up, the same resistance: -2.0e-4
        twist by 90 degrees       the fibre at w from the line is longer by (w tau)^2 / 2, tau the twist's rate, so
                                  the piece's resistance rises by tau^2 W^2 / 24 (1.8e-3 of it): with that -8.6e-5
        hard bend by 90 degrees   a quarter ring, R = (pi / 2) Rs / ln(r_out / r_in), below the strip's by
                                  (W / R)^2 / 12 (3.6e-3 of it): with that -4.0e-4 (-1.7e-4 with 120 x 4
                                  elements, -2.6e-6 with 240 x 8; 8e-4 asked)

    (4e-4 asked of the first two), the energy balanced to 1.3e-10 (1e-8 asked). A Roebel cable along a route of two straight
    pieces is the cable along one ``Straight``, node for node."""
    T, S, M = 10e-3, 15e-3, 30e-3  # 60 elements: 15 on each straight, 30 on the piece between; a terminal is 10 whole elements
    R, tau = M / (0.5 * np.pi), 0.5 * np.pi / M
    pieces = {
        "easy": (("easy", R, 0.5 * np.pi), RS / W * M, 4e-4),
        "twist": (("twist", M, 0.5 * np.pi), RS / W * M * (1.0 + tau**2 * W**2 / 24.0), 4e-4),
        "hard": (("hard", R, 0.5 * np.pi), 0.5 * np.pi * RS / np.log((R + 0.5 * W) / (R - 0.5 * W)), 8e-4),
    }
    for kind, (mid, Rmid, tol) in pieces.items():
        path = Route((0.0, 0.0, 0.0), EX, EZ, [("straight", S), mid, ("straight", S)], terminal=T)
        w = Winding(path, Ohmic(RS), height=W, n_along=60, n_across=4, terminals=ENDS)
        assert len(w.electrodes()[0]["sheet_triangles"]) == 10 * 4 * 2
        r = w.model().run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
        expected = RS / W * (2.0 * LAM / np.tanh(T / LAM) + 2.0 * (S - T)) + Rmid
        assert r["electrode_potential"]["in"] == pytest.approx(I0 * expected, rel=tol) and abs(balance(r)) < 1e-8, kind
        assert w.info()["paths"][0]["type"] == "Route" and w.info()["paths"][0]["sections"][1][0] == kind
    cable = Roebel(Tape(Ohmic(RS), width=2e-3), N=3, g=0.2e-3, d=0.1e-3, r=5e-3, Lv=1e-3, gap=0.5e-3, ns_per_move=8, nu=4)
    Lp = cable.period
    one, _ = cable_along(Straight((0.0, 0.0, 0.0), (0.0, 0.0, Lp), across=EX), cable)
    two, _ = cable_along(Route((0.0, 0.0, 0.0), EZ, EX, [("straight", 0.3 * Lp), ("straight", 0.7 * Lp)]), cable)
    np.testing.assert_allclose(two.p, one.p, atol=1e-15)
    np.testing.assert_array_equal(two.t, one.t)
