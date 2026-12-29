"""``coils.Winding`` with the paths ``Pancake`` and ``Racetrack`` (``docs/dev/COIL_INTERFACE.md`` step 3, DECISIONS
D75): a winding described by its path, conductor, turn-to-turn contact and terminals gives the model that the two 3D
benchmarks put together by hand. The benchmarks stay as they are here and are the reference."""

import numpy as np
import pytest

from rebco_ai.benchmarks import pancake3d as P3
from rebco_ai.benchmarks import racetrack_quench as RQ
from rebco_ai.coils import Pancake, Racetrack, Winding
from rebco_ai.conductors.sheet import Ohmic, PowerLaw, Stabilised
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.materials.critical_current import KcConst


def same_model(a, b):
    """Mesh, contacts, electrodes and inductance of two ``Model3D``: the same arithmetic in the same order, so equal."""
    for k in ("p", "t", "region"):
        np.testing.assert_array_equal(getattr(a.mesh, k), getattr(b.mesh, k), err_msg=k)
    assert len(a.contacts) == len(b.contacts) and len(a.electrodes) == len(b.electrodes)
    for ca, cb in zip(a.contacts, b.contacts, strict=True):
        assert (ca["regions"], ca["rho"], ca["gap"]) == (cb["regions"], cb["rho"], cb["gap"]) and ca["area"] == cb["area"] > 0.0
        np.testing.assert_array_equal(ca["tk"], cb["tk"])
        np.testing.assert_array_equal(ca["tl"], cb["tl"])
    for ea, eb in zip(a.electrodes, b.electrodes, strict=True):
        assert (ea["name"], ea["ground"]) == (eb["name"], eb["ground"])
        np.testing.assert_array_equal(ea["nodes"], eb["nodes"])
    assert a.N == b.N
    np.testing.assert_array_equal(a.M, b.M)


def test_the_double_pancake_through_a_winding_is_the_benchmark_built_by_hand():
    G, turns = P3.GEOMETRY, 4
    hand, info = P3.build(n_az=12, n_z=2, turns=turns)
    pitch, th = G["t_tape"] + G["t_contact"], P3.thicknesses(turns)
    paths = [Pancake(G["r_in"], pitch, turns, z0=k * (G["height"] + G["gap"]), ccw=(k % 2 == 0)) for k in range(G["pancakes"])]
    rc = P3.RHO_CONTACT * G["t_contact"]
    last = G["pancakes"] - 1
    w = Winding(paths, [P3.Tape(th["cu"], th["hastelloy"]) for _ in paths], contact=rc, height=G["height"], n_along=12, n_across=2,
                terminals=[dict(name="in", end="outer", paths=[0], rho=rc), dict(name="mid", end="inner", rho=rc),
                           dict(name="out", end="outer", paths=[last], rho=rc, ground=True)])  # fmt: skip
    same_model(w.model(), hand)
    np.testing.assert_array_equal(w.s_tri, info["s_tri"])
    np.testing.assert_array_equal(w.path_of_tri, info["pancake"])
    # the winding says what it is: a sheet that touches itself one turn further on
    assert w.touching == [((0,), (0,)), ((1,), (1,))] and [c["regions"] for c in w.network()] == [(0, 0), (1, 1)]
    assert w.network()[0]["gap"] == 1.5 * pitch and w.network()[0]["oneside"] and w.period is None and w.images() == []
    d = w.info()
    assert d["type"] == "Winding" and [p["type"] for p in d["paths"]] == ["Pancake", "Pancake"] and d["contact_ohm_m2"] == rc and len(d["terminals"]) == 3


def test_the_racetrack_through_a_winding_is_the_benchmark_built_by_hand():
    G, turns = RQ.GEOMETRY, 3
    hand, info = RQ.build(6, 4, 2, turns=turns)
    pitch = G["t_tape"] + G["t_contact"]
    w = Winding(Racetrack(G["r_in"], G["straight"], pitch, turns), Stabilised(RQ.kc_model(), RQ.N_VALUE, RQ.T_CU, RQ.RRR, RQ.T_START), contact=RQ.RHO_CONTACT,
                height=G["height"], n_along=(6, 4), n_across=2, refine=RQ.heater_window(None, turns),
                terminals=[dict(name="in", end="outer", rho=RQ.RHO_TERMINAL), dict(name="out", end="inner", rho=RQ.RHO_TERMINAL, ground=True)])  # fmt: skip
    same_model(w.model(), hand)
    np.testing.assert_array_equal(w.s_tri, info["s_tri"])
    np.testing.assert_array_equal(w.sheets[0]["length_tri"], info["length_tri"])


def test_what_a_winding_takes_and_what_it_refuses():
    tape = Tape(PowerLaw(KcConst(3e4), 30.0), width=4e-3)
    p = Pancake(10e-3, 0.2e-3, 3)
    # the height is the tape's width; insulated turns have no contact, and no terminal means no electrode
    w = Winding(p, tape, n_along=8, n_across=2)
    assert w.height == 4e-3 and w.network() == [] and w.electrodes() == [] and w.model().contacts == []
    assert np.ptp(w.mesh.p[:, 2]) == pytest.approx(4e-3) and 0.0 <= w.s_tri.min() < w.s_tri.max() <= 3.0
    # a bare law has no width: the height is asked for
    with pytest.raises(ValueError, match="width"):
        Winding(p, Ohmic(1e-6), n_along=8, n_across=2)
    assert Winding(p, Ohmic(1e-6), height=4e-3, n_along=8, n_across=2).height == 4e-3
    # one conductor, or one per path; a cable of several tapes along the path is not built
    with pytest.raises(ValueError, match="one per path"):
        Winding([p, Pancake(10e-3, 0.2e-3, 3, z0=5e-3)], [tape], n_along=8, n_across=2)
    with pytest.raises(NotImplementedError, match="one tape per path"):
        Winding(p, Stack(tape, 3, 1e-4), n_along=8, n_across=2)
    with pytest.raises(ValueError, match="a terminal is"):
        Winding(p, tape, n_along=8, n_across=2, terminals=[dict(name="in", end="top", rho=1e-9)])
    # the terminals' triangles: the innermost and the outermost turn
    w = Winding(p, tape, contact=1e-9, n_along=8, n_across=2, terminals=[dict(name="a", end="inner", rho=1e-9), dict(name="b", end="outer", rho=1e-9, ground=True)])
    a, b = w.electrodes()
    assert np.all(w.s_tri[a["sheet_triangles"]] < 1) and np.all(w.s_tri[b["sheet_triangles"]] > 2) and "ground" not in a and b["ground"]
    assert len(a["sheet_triangles"]) == len(b["sheet_triangles"]) == 8 * 2 * 2
