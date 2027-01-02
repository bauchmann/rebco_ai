"""The end of a cos-theta coil (``coils.cos_theta``): ROXIE's differential-geometry coil end, written again.

Against ROXIE itself: ``data/roxie_coil_end_reference.json`` holds what ROXIE's routine ``coil_`` (``plancton.c``)
returns for four blocks, made by compiling that routine alone and calling it with the inputs stored beside the
results. Against the 2D cross-section: the straight part of a coil has to be ``cross_section.cos_theta_block``
corner for corner. And against what the construction states of itself. The numbers in the docstrings are measured
(ARM, 2026-12-30)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.coils import CableEnvelope, CosThetaTurn, cos_theta_block, cos_theta_block_end, cos_theta_end

REF = json.loads((Path(__file__).parent / "data" / "roxie_coil_end_reference.json").read_text())["cases"]
LHC = (1.736e-3, 2.064e-3, 15.1e-3)  # a keystoned cable: inner width, outer width, height (m)
CABLE = CableEnvelope(15.1e-3, 1.736e-3, 2.064e-3, ins_width=0.15e-3, ins_thick=0.12e-3)
FLAT = CableEnvelope(10e-3, 1.5e-3, 1.5e-3, ins_width=0.1e-3, ins_thick=0.1e-3)


def from_roxie(c):
    k = c["input"]
    return cos_theta_end(k["nc"], k["rho"] * 1e-3, np.radians(k["phi"]), np.radians(k["alpha"]), np.radians(k["beta"]), k["b0"] * 1e-3, [v * 1e-3 for v in k["ct"]],
                         order=k["order"], n=k["num"], knots=k["knots"], wedge=None if k["wt"] is None else [v * 1e-3 for v in k["wt"]],
                         insulation=None if k["ins"] is None else (k["ins"][1] * 1e-3, k["ins"][0] * 1e-3), outer_radius=k["rhoout"] * 1e-3, section=np.array(c["section_mm"]) * 1e-3)  # fmt: skip


@pytest.mark.parametrize("name", list(REF))
def test_the_corners_and_curvatures_are_roxies(name):
    """Every corner of every cable at every station, and the three curvatures of the cable's frame, as ROXIE's
    routine returns them: an ellipse with the edge of regression violated (ROXIE's alarm set, 11 sections cut), a
    hyperellipse of order 2.3, a block with end spacers, insulation and twist knots, and one without straight part.
    Measured: corners within 2.3e-10, 1.8e-9, 6.2e-10 and 1.2e-10 mm; curvatures within 3.1e-7 1/m of up to 230 1/m;
    ROXIE's deviation figure within 2e-12.
    The bounds: 1e-5 mm and 1e-4 1/m. ROXIE finds its stations by bisection to 1e-6 mm on a quadrature it stops at
    1e-5 of the value, and differentiates by extrapolation with a stopping rule; the port takes the same decisions
    here, but on another processor one of them may fall the other way, which moves a station by less than that."""
    c = REF[name]
    k, e = c["input"], from_roxie(c)
    P = np.array(c["xyz_mm"])[:, :, [0, 3, 2, 1]]  # ROXIE lists c1, c4, c3, c2
    np.testing.assert_allclose(e.roxie_points(k["z0"] * 1e-3) * 1e3, P, rtol=0.0, atol=1e-5)
    W = np.array(c["darboux_per_m"])
    for mine, col in ((e.torsion, 0), (e.normal, 1), (e.geodesic, 2)):
        np.testing.assert_allclose(mine, W[..., col], rtol=0.0, atol=1e-4)
    assert e.alarm == bool(c["genalarm"])
    assert e.deviation == pytest.approx(c["dev"], rel=1e-6, abs=1e-9)
    for mine, theirs in ((e.torsion, "w1max"), (e.normal, "w2max"), (e.geodesic, "w3max")):
        assert np.abs(mine).max() == pytest.approx(c[theirs], abs=1e-4)


def test_the_base_line_is_a_hyperellipse_on_the_mandrel():
    """What the construction states, checked on its result: the first cable's edge c1 lies on the mandrel (3e-18 m),
    on the hyperellipse (u / a)^2 + (z / b)^order = 1 of the developed cylinder (4e-16), from the azimuth phi to
    the pole at x = 0, z = b; at both ends the cable has its width along its side (2e-18 m) and everywhere its inner
    thickness (2e-17 m); at the pole its wide side is at right angles to (0, cos beta, sin beta); no corner of any
    cable is inside the mandrel (7e-18 m); and the stations' distances add up to the base line's length."""
    R, phi, beta, b, o = 0.028, np.radians(40.0), np.radians(80.0), 0.06, 2.3
    e = cos_theta_end(4, R, phi, np.radians(45.0), beta, b, LHC, order=o, n=24)
    c1 = e.corners[0, :, 0]
    assert np.abs(np.hypot(c1[:, 0], c1[:, 1]) - R).max() < 1e-15
    u, a = R * np.arctan2(c1[:, 0], c1[:, 1]), (0.5 * np.pi - phi) * R
    assert np.abs((u / a) ** 2 + (c1[:, 2] / b) ** o - 1.0).max() < 1e-13
    np.testing.assert_allclose(c1[0], [R * np.cos(phi), R * np.sin(phi), 0.0], atol=1e-15)
    np.testing.assert_allclose(c1[-1], [0.0, R, b], atol=1e-15)
    np.testing.assert_allclose(c1[:, 2], e.base, atol=1e-15)
    side = np.hypot(LHC[2], 0.5 * (LHC[1] - LHC[0]))
    np.testing.assert_allclose(np.linalg.norm(e.corners[:, [0, -1], 1] - e.corners[:, [0, -1], 0], axis=-1), side, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(e.corners[..., 3, :] - e.corners[..., 0, :], axis=-1), LHC[0], rtol=0.0, atol=1e-15)
    wide = e.corners[0, -1, 1] - e.corners[0, -1, 0]
    assert abs(wide @ np.array([0.0, np.cos(beta), np.sin(beta)])) < 1e-15 * side and abs(wide[0]) < 1e-18
    assert (np.hypot(e.corners[..., 0], e.corners[..., 1]) - R).min() > -1e-15
    assert e.step.sum() == pytest.approx(e.info["base_line_length"], rel=1e-12)


def last_face(block, radius):
    """(phi, alpha) of a 2D block's last turn as ROXIE's 2D code states them: where the line of its insulated face
    towards the pole meets the mandrel, and that line's angle."""
    c = block[-1].corners(True)
    p, d = c[3], (c[2] - c[3]) / np.linalg.norm(c[2] - c[3])
    m = p + (-(p @ d) + np.sqrt((p @ d) ** 2 - p @ p + radius**2)) * d
    return np.arctan2(m[1], m[0]), np.arctan2(d[1], d[0])


@pytest.mark.parametrize(("turns", "phi0", "alpha0"), [(5, 0.57, 0.0), (15, 0.57, 0.0), (6, 23.0, 27.0), (4, 52.0, 45.0)])
def test_the_straight_part_is_the_2d_block(turns, phi0, alpha0):
    """The owner's requirement: the cross-section of the straight part is the 2D cos-theta block with the same 2D
    parameters, one to one. With ``cos_theta_block_end`` every bare corner of every turn, at z = 0 and at the start
    of the end, is the 2D block's (0.0 m; the bound is rounding). And the end is still ROXIE's: from its third
    station on it is ``cos_theta_end`` with the phi and alpha of the block's last turn, point for point (to 7e-13 m;
    1e-11 asked)."""
    R, straight = 0.028, 0.1
    block = cos_theta_block(CABLE, turns, R, np.radians(phi0), np.radians(alpha0))
    e = cos_theta_block_end(block, R, np.radians(80.0), 0.06, n=12)
    bare = np.array([t.corners(False) for t in block])[::-1][:, [3, 2, 1, 0]]
    P = e.roxie_points(straight)
    for station, z in ((0, 0.0), (1, straight)):
        np.testing.assert_allclose(P[:, station, :, :2], bare, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(P[:, station, :, 2], z, rtol=0.0, atol=1e-15)
    phi, alpha = last_face(block, R)
    k = e.info
    assert (k["phi_rad"], k["alpha_rad"]) == pytest.approx((phi, alpha), abs=1e-14)
    own = cos_theta_end(turns, R, phi, alpha, np.radians(80.0), 0.06, k["cable"], n=12, insulation=k["insulation"])
    # the two ends start from angles that agree to 1e-14 rad only (derived twice, in the package and in this file), and
    # ROXIE's bisection and quadrature carry that to the corners: 0.0 m on ARM, 7.0e-13 m on the pipeline's x86_64
    np.testing.assert_allclose(e.corners[:, 1:], own.corners[:, 1:], rtol=0.0, atol=1e-11)


def test_why_roxie_replaces_the_first_section():
    """ROXIE's end construction alone does not give the 2D block for a keystoned cable, which is why ROXIE hands
    the 2D corners to it (and why ``section=`` exists). For a cable without keystone the construction's own first
    section IS the 2D block (measured 0.0 um for 8 turns); for the keystoned cable it drifts turn by turn: 10 um at
    the second turn from the pole and 27 um at the fifth, and 274 um at the fifteenth of a block of 15. If this
    test fails because the drift has gone, the 2D block or the end has changed its rule."""
    for cab, R, turns, least, most in ((FLAT, 0.03, 8, 0.0, 1e-12), (CABLE, 0.028, 5, 20e-6, 35e-6), (CABLE, 0.028, 15, 200e-6, 350e-6)):
        block = cos_theta_block(cab, turns, R, np.radians(0.57 if cab is CABLE else 1.0), 0.0)
        phi, alpha = last_face(block, R)
        dims = (2.0 * float(cab.half(-cab.ins_width, True)), 2.0 * float(cab.half(cab.width + cab.ins_width, True)), cab.width + 2.0 * cab.ins_width)
        own = cos_theta_end(turns, R, phi, alpha, np.radians(80.0), 0.06, dims, n=12)
        ins = np.array([t.corners(True) for t in block])[::-1][:, [3, 2, 1, 0]]
        drift = np.linalg.norm(own.corners[:, 0, :, :2] - ins, axis=-1).max(axis=1)
        assert drift[0] < 1e-12  # the first cable is where phi and alpha put it
        assert least <= drift[-1] <= most
        assert np.all(np.diff(drift) >= -1e-12)


def test_a_quadrupole_end_is_the_dipole_end_turned():
    """``poles`` = 2 closes the end at the azimuth of 45 degrees. ROXIE builds it as the dipole's end of a block 45
    degrees further round and turns the result back; so the corners, turned forward again, are those of that
    dipole block (9e-18 m)."""
    R, beta = 0.028, np.radians(75.0)
    quad = cos_theta_end(3, R, np.radians(15.0), np.radians(20.0), beta, 0.05, LHC, n=12, poles=2)
    dip = cos_theta_end(3, R, np.radians(60.0), np.radians(65.0), beta, 0.05, LHC, n=12)
    co = si = np.sqrt(0.5)
    turned = np.stack([quad.corners[..., 0] * co - quad.corners[..., 1] * si, quad.corners[..., 0] * si + quad.corners[..., 1] * co, quad.corners[..., 2]], axis=-1)
    np.testing.assert_allclose(turned, dip.corners, rtol=0.0, atol=1e-15)
    pole = quad.corners[0, -1, 0]
    assert np.arctan2(pole[1], pole[0]) == pytest.approx(0.25 * np.pi, abs=1e-14)


def test_a_turn_is_a_closed_path_through_roxies_points():
    """``CosThetaTurn``: the third turn from the pole of a block of six, 0.2 m of straight part. Its line passes
    through the middle of ROXIE's four corners at every station (0.0 m), is closed, has the mirror symmetries of a
    coil with two equal ends, and along the straight part it IS straight: x and y those of the 2D section, the
    tangent along z, the cable's width where the 2D turn has it (0.0 each). The curve's length exceeds the
    polygon's through the stations by 0.22 mm of 1.109 m, and a sheet of the cable's width on it has the area
    length x width to 4.1e-4 (the width is carried on a curved line)."""
    R, straight = 0.028, 0.2
    block = cos_theta_block(CABLE, 6, R, np.radians(23.0), np.radians(27.0))
    end = cos_theta_block_end(block, R, np.radians(80.0), 0.06, n=16)
    turn = CosThetaTurn(end, 2, straight)
    P = end.roxie_points(straight)[2]
    r, across0 = turn.stations()
    np.testing.assert_allclose(np.linalg.norm(across0[0]), CABLE.width, rtol=1e-12)
    np.testing.assert_allclose(r[: P.shape[0]], P.mean(axis=1), atol=1e-15)
    assert len(r) == 4 * 16 + 1 and np.linalg.norm(r[0] - r[-1]) == 0.0
    np.testing.assert_allclose(turn.frame(turn._L)[0], r, atol=1e-15)
    quarter = P.shape[0] - 1
    np.testing.assert_allclose(r[2 * quarter - np.arange(quarter + 1)] * [-1.0, 1.0, 1.0], r[: quarter + 1], atol=1e-15)  # x -> -x
    np.testing.assert_allclose(r[2 * quarter :][::-1] * [1.0, 1.0, -1.0], r[: 2 * quarter + 1], atol=1e-15)  # z -> -z
    assert r[:, 2].max() == pytest.approx(straight + end.corners[2, -1, :, 2].mean(), abs=1e-15)

    at, t, across = turn.frame(np.linspace(0.0, straight, 7))
    mid = block[3]  # cable 2 from the pole of six turns
    np.testing.assert_allclose(at[:, :2], np.tile(mid.to_global(0.5 * CABLE.width, 0.0), (7, 1)), atol=1e-15)
    np.testing.assert_allclose(t, np.tile([0.0, 0.0, 1.0], (7, 1)), atol=1e-15)
    np.testing.assert_allclose(across, np.tile([np.cos(mid.angle), np.sin(mid.angle), 0.0], (7, 1)), atol=1e-12)
    assert turn.width == pytest.approx(CABLE.width, rel=1e-12)

    polygon = np.linalg.norm(np.diff(r, axis=0), axis=1).sum()
    assert 0.0 < turn.length - polygon < 5e-4 * polygon
    mesh, info = turn.sheet(turn.width, 200, 2)
    area = 0.5 * np.linalg.norm(np.cross(mesh.p[mesh.t[:, 1]] - mesh.p[mesh.t[:, 0]], mesh.p[mesh.t[:, 2]] - mesh.p[mesh.t[:, 0]]), axis=1).sum()
    assert area == pytest.approx(turn.length * turn.width, rel=1e-3)
    assert info["turns"] == 1 and turn.info()["end"]["source"].startswith("ROXIE")


def test_what_is_refused():
    with pytest.raises(ValueError, match="section is"):
        cos_theta_end(2, 0.028, 0.5, 0.6, 1.3, 0.05, LHC, section=np.zeros((3, 4, 2)))
    with pytest.raises(ValueError, match="poles from 1"):
        cos_theta_end(2, 0.028, 0.5, 0.6, 1.3, 0.05, LHC, poles=6)
    with pytest.raises(ValueError, match="order > 1"):
        cos_theta_end(2, 0.028, 0.5, 0.6, 1.3, 0.05, LHC, order=1.0)
    with pytest.raises(ValueError, match="wedge is"):
        cos_theta_end(2, 0.028, 0.5, 0.6, 1.3, 0.05, LHC, wedge=(1e-3, 1e-3, 0.0))
    with pytest.raises(ValueError, match="does not meet the mandrel"):
        cos_theta_block_end(cos_theta_block(CABLE, 2, 0.028, 0.3, 1.2), 0.005, 1.3, 0.05)  # a mandrel the leaning face passes by
    with pytest.raises(ValueError, match="cannot be placed"):
        cos_theta_end(26, 0.028, np.radians(40.0), np.radians(45.0), np.radians(80.0), 0.06, LHC, n=12)  # 26 cables from 40 degrees pass the mid-plane


def test_a_quadrupole_blocks_end_joins_its_block_and_its_turn_closes_about_the_pole():
    """The end of a 2D block next to a quadrupole's pole (three cables of 3.63 mm on a 20 mm mandrel, the block
    from 21.4 degrees), reported from a magnet study against 0.122.60: ``cos_theta_block_end`` with ``poles`` = 2
    took the 45 degrees off phi and alpha, which ``cos_theta_end`` takes itself, so the end was built 45 degrees
    away from its block: the azimuth of the first cable's middle went 29.55, -14.03, -10.74, ... 45 degrees along
    the end, with no alarm.

    - Now it rises from the block's 29.55 degrees to the pole's 45 without ever going back (steps between 0 and
      4 degrees), for all three cables, and the first station is the block's own corners (1e-15 m).
    - It is the end ``cos_theta_end`` gives for the block's own phi and alpha and its section (1e-15 m).
    - ``CosThetaTurn`` of it is closed (0.0 m) and lies about the pole: its far side is the mirror image of its
      near side in the plane at 45 degrees (1e-15 m), every station between 29.5 and 60.5 degrees. Before, the
      far side was the mirror image in x = 0, a dipole's, which for this end is not a turn.
    - A dipole's turn is as it was: mirrored in x = 0 exactly."""
    env = CableEnvelope(3.63e-3, 1.098e-3, 1.098e-3, ins_width=0.1e-3, ins_thick=0.075e-3)
    block = cos_theta_block(env, 3, 0.02, np.radians(21.392), np.radians(21.392))
    end = cos_theta_block_end(block, 0.02, beta=np.radians(60.0), b=0.012, n=14, poles=2)
    mid = end.corners.mean(axis=2)
    az = np.degrees(np.arctan2(mid[..., 1], mid[..., 0]))
    assert az[0, 0] == pytest.approx(29.55, abs=0.01) and np.all(np.diff(az, axis=1) > 0.0) and np.all(np.diff(az, axis=1) < 4.0) and az.max() < 45.0 + 1e-9
    np.testing.assert_allclose(end.corners[:, 0, :, :2], np.array([t.corners(False) for t in block])[::-1][:, [3, 2, 1, 0]], atol=1e-15)
    ins = np.array([t.corners(True) for t in block])[::-1][:, [3, 2, 1, 0]]
    p, d = ins[0, 0], (ins[0, 1] - ins[0, 0]) / np.linalg.norm(ins[0, 1] - ins[0, 0])
    m = p + (-(p @ d) + np.sqrt((p @ d) ** 2 - p @ p + 0.02**2)) * d
    dims = (2.0 * float(env.half(-env.ins_width, True)), 2.0 * float(env.half(env.width + env.ins_width, True)), env.width + 2.0 * env.ins_width)
    direct = cos_theta_end(3, 0.02, np.arctan2(m[1], m[0]), np.arctan2(d[1], d[0]), np.radians(60.0), 0.012, dims, n=14, insulation=(env.ins_width, env.ins_thick), poles=2, section=ins)
    np.testing.assert_allclose(end.corners[:, 1:], direct.corners[:, 1:], atol=1e-15)
    turn = CosThetaTurn(end, 0, 0.1)
    R, B = turn.stations()
    assert np.linalg.norm(R[0] - R[-1]) == 0.0 and turn.length > 0.4
    a = np.degrees(np.arctan2(R[:, 1], R[:, 0]))
    assert 29.5 < a.min() and a.max() < 60.5
    k = len(end.base)  # the stations of the near side, the pole's included
    mirror = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(R[k : 2 * k - 1], (R[: k - 1] @ mirror)[::-1], atol=1e-15)
    np.testing.assert_allclose(B[k : 2 * k - 1], (B[: k - 1] @ mirror)[::-1], atol=1e-15)
    dip = CosThetaTurn(cos_theta_block_end(block, 0.02, beta=np.radians(60.0), b=0.012, n=14), 0, 0.1)
    Rd, _ = dip.stations()
    assert len(Rd) == 4 * k - 3 and np.array_equal(Rd[k : 2 * k - 1], (Rd[: k - 1] * np.array([-1.0, 1.0, 1.0]))[::-1])


def test_a_cable_whose_side_touches_the_mandrel_is_placed():
    """Three 3.63 mm cables from 40 degrees on a 20 mm mandrel, dipole: the line through one cable's narrow side
    touches the mandrel, so the discriminant of its cut is zero, and round-off made it -3.5e-13 mm^2 (ARM); the end
    was refused with a square root of a negative number. It is built now, its first section is the 2D block
    (0.0 m), and it is the neighbour of the ends a hair away: blocks 1e-9 degrees to either side, which never
    failed, differ from it by 3.2e-13 m (the bound leaves a factor of 30 for another platform's round-off).
    A cable that does not reach the mandrel is refused as before."""
    env = CableEnvelope(3.63e-3, 1.098e-3, 1.098e-3, ins_width=0.1e-3, ins_thick=0.075e-3)
    R = 0.02

    def end(degrees):
        block = cos_theta_block(env, 3, R, np.radians(degrees), np.radians(degrees))
        return block, cos_theta_block_end(block, R, np.radians(80.0), 0.04, n=12)

    block, e = end(40.0)
    assert np.all(np.isfinite(e.corners))
    np.testing.assert_allclose(e.corners[:, 0, :, :2], np.array([t.corners(False) for t in block])[::-1][:, [3, 2, 1, 0]], rtol=0.0, atol=1e-15)
    for hair in (1e-9, -1e-9):
        np.testing.assert_allclose(end(40.0 + hair)[1].corners, e.corners, rtol=0.0, atol=1e-11)
    with pytest.raises(ValueError, match="cannot be placed"):
        cos_theta_end(3, 0.02, np.radians(40.0), np.radians(45.0), np.radians(80.0), 0.05, (0.01, 0.01, 0.00363), n=12)
