"""A cable of several tapes along a winding's path (``docs/dev/COIL_INTERFACE.md`` step 3, the part left open):
``Winding(path, Stack(tape, N, d, contact=))`` carries the stack's cross-section along the path, every tape a sheet
of its own under the terminals, with the cable's contact between the tapes of a turn and the winding's from a turn
to the next."""

import numpy as np
import pytest

from rebco_ai.coils import Pancake, Racetrack, Winding
from rebco_ai.coils.windings import spiral_winding
from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Roebel, Stack
from rebco_ai.materials import thermal

H, R_IN, PITCH, D, TURNS, RS, RHO = 4e-3, 14e-3, 0.5e-3, 0.1e-3, 3, 1e-5, 1e-8
ENDS = [dict(name="in", end="outer", rho=RHO), dict(name="out", end="inner", rho=RHO, ground=True)]
TAPE = Tape(Ohmic(RS), width=H)


def test_the_tapes_of_a_cable_are_sheets_side_by_side_along_the_path():
    """Two tapes d apart about the pancake's line are two spirals whose inner radius is d / 2 less and more (1e-13:
    the offset is added to the radius after the pitch's share, not before). Along a racetrack the tapes keep the
    stations of the path, so node for node they are d apart all the way round (1e-12 m)."""
    w = Winding(Pancake(R_IN, PITCH, TURNS), Stack(TAPE, 2, D), n_along=24, n_across=2)
    assert w.regions_of_path == [[0, 1]] and len(w.sheets) == 2 and set(w.tape_of_tri) == {0, 1} and set(w.path_of_tri) == {0}
    assert w.laws() == {0: TAPE, 1: TAPE} and w.network() == []
    for j, off in enumerate((-0.5 * D, 0.5 * D)):
        ref, info = spiral_winding(R_IN + off, PITCH, TURNS, H, 24, 2)
        np.testing.assert_allclose(w.mesh.p[w.mesh.t[w.mesh.region == j]], ref.p[ref.t], rtol=0, atol=1e-13 * R_IN)
        np.testing.assert_allclose(w.s_tri[w.mesh.region == j], info["s_tri"], rtol=0, atol=1e-9)
    r = Winding(Racetrack(R_IN, 40e-3, PITCH, 2), Stack(TAPE, 3, D), n_along=(8, 4), n_across=2)
    n = r.mesh.N // 3
    for j in (1, 2):
        np.testing.assert_allclose(np.linalg.norm(r.mesh.p[j * n : (j + 1) * n] - r.mesh.p[:n], axis=1), j * D, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ccw", [True, False])
def test_the_cable_contact_and_the_turn_contact_pair_the_right_faces(ccw):
    """The contact between two tapes of a turn covers the whole tape; the one from a turn to the next the tape less
    one turn, between the outermost tape and the innermost of the next turn. Their areas against the spiral's
    length times the height on the mid-surface between the faces: 0.5 % (24 chords per turn fall short of the
    arc by 0.3 %). A pairing with the wrong side gives no area or twice."""
    N, turns = 3, TURNS
    w = Winding(Pancake(R_IN, PITCH, turns, ccw=ccw), Stack(TAPE, N, D, contact=4 * RHO), contact=RHO, n_along=24, n_across=2, terminals=ENDS)
    m = w.model()
    kinds = [k for k, _, _ in w._contacts()]
    assert kinds == ["cable", "cable", "turn"] and len(m.contacts) == 3
    line = lambda q0, q1, off: 2 * np.pi * (q1 - q0) * (R_IN + 0.5 * PITCH + off + 0.5 * PITCH * (q0 + q1))  # length of the spiral between two turn coordinates
    for c, j in zip(m.contacts[:2], range(N - 1), strict=True):
        assert c["rho"] == 4 * RHO and set(c["regions"]) == {j, j + 1}
        assert c["area"] == pytest.approx(H * line(0, turns, (j + 0.5 - 0.5 * (N - 1)) * D), rel=5e-3)
    c = m.contacts[2]
    assert c["rho"] == RHO and set(c["regions"]) == {0, N - 1}
    assert c["area"] == pytest.approx(H * line(0, turns - 1, 0.5 * PITCH), rel=5e-3)
    # the terminals hold every tape of the turn
    for el in w.electrodes():
        assert set(w.tape_of_tri[el["sheet_triangles"]]) == {0, 1, 2}


def test_two_insulated_tapes_under_one_pair_of_terminals_share_the_current():
    """Two ohmic tapes side by side, joined only under the terminals: at a steady current the winding's resistance is
    half that of one tape wound alone (their lengths differ by -+ d / 2 over a radius of 15 mm, which cancels to
    first order; the terminal's contact layer doubles its area as well). Tolerance 1 %: the run stops at 50 ms,
    some thirty time constants."""
    resistance = lambda conductor: Winding(Pancake(R_IN, PITCH, TURNS), conductor, n_along=16, n_across=2, terminals=ENDS).model().run(
        None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([10.0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]["electrode_potential"]["in"] / 10.0  # fmt: skip
    one, two = resistance(TAPE), resistance(Stack(TAPE, 2, D))
    assert one > 0.0 and two == pytest.approx(0.5 * one, rel=1e-2)


def test_the_cross_section_has_the_tapes_where_the_winding_has_them():
    w = Winding(Pancake(R_IN, PITCH, TURNS), Stack(TAPE, 2, D), n_along=24, n_across=2)
    m = w.cross_section().model(ne=4)
    assert m.nc == 1 and len(m.sheets) == 2 * TURNS
    r2d = np.sort([sh.p1[1] for sh in m.sheets])
    # the mean radius of every turn of every tape in 3D (the spiral's radius at the middle of the turn)
    r3d = np.sort([R_IN + off + PITCH * (k + 1.0) for k in range(TURNS) for off in (-0.5 * D, 0.5 * D)])
    np.testing.assert_allclose(r2d, r3d, rtol=1e-12)


def test_heat_between_the_tapes_and_what_is_refused():
    layup = thermal.Layup([(10e-6, thermal.Copper(50.0)), (50e-6, thermal.Hastelloy())])
    tape = Tape(Ohmic(RS), layup=layup, width=H)
    w = Winding(Pancake(R_IN, PITCH, 2), Stack(tape, 2, D, contact=RHO), contact=RHO, n_along=12, n_across=2, terminals=ENDS)
    m = w.model()
    steel = (20e-6, thermal.SS316())
    assert len(w.heat(m, 20.0).heat.ifaces) == 0
    assert len(w.heat(m, 20.0, between=steel).heat.ifaces) == 1 and len(w.heat(m, 20.0, inside=steel).heat.ifaces) == 1
    both = w.heat(m, 20.0, between=steel, inside=steel)
    # two shells of 60 um over the spiral's length (12 chords per turn fall short of the arc by 1.1 %)
    assert len(both.heat.ifaces) == 2 and both.heat.volume() == pytest.approx(2 * 60e-6 * H * 2 * np.pi * 2 * (R_IN + 0.5 * PITCH + PITCH), rel=2e-2)
    bare = Winding(Pancake(R_IN, PITCH, 2), Stack(tape, 2, D), contact=RHO, n_along=12, n_across=2)
    with pytest.raises(NotImplementedError, match="the cable's own contact"):
        bare.heat(bare.model(), 20.0, inside=steel)
    with pytest.raises(ValueError, match="its cross-section only"):
        Winding(Pancake(R_IN, PITCH, 2), Stack(tape, 2, D, L=0.01), n_along=12, n_across=2)
    with pytest.raises(NotImplementedError, match="change places along the cable"):
        Winding(Pancake(R_IN, 2e-3, 2), Roebel(tape, 3, ns_per_move=2, nu=2), n_along=12, n_across=2)
