"""``coils.Winding`` with the paths ``Pancake`` and ``Racetrack`` (``docs/dev/COIL_INTERFACE.md`` step 3, DECISIONS
D75): a winding described by its path, conductor, turn-to-turn contact and terminals gives the model that the two 3D
benchmarks put together by hand. The benchmarks stay as they are here and are the reference."""

import numpy as np
import pytest

from rebco_ai.benchmarks import pancake3d as P3
from rebco_ai.benchmarks import racetrack_quench as RQ
from rebco_ai.coils import Pancake, Racetrack, Winding
from rebco_ai.coils.windings import racetrack_winding, spiral_winding
from rebco_ai.conductors.sheet import Ohmic, PowerLaw, Stabilised
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.em3d import Model3D, join_meshes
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
    pitch, th = G["t_tape"] + G["t_contact"], P3.thicknesses(turns)
    # by hand, as ``benchmarks.pancake3d.build`` wrote it out until 0.122.42: the reference
    made = [spiral_winding(G["r_in"], pitch, turns, G["height"], 12, 2, z0=k * (G["height"] + G["gap"]), ccw=(k % 2 == 0)) for k in range(G["pancakes"])]
    mesh = join_meshes([m_ for m_, _ in made], regions="part")
    s_tri, pancake, rc0 = np.concatenate([i_["s_tri"] for _, i_ in made]), mesh.region.copy(), P3.RHO_CONTACT * G["t_contact"]
    hand = Model3D(mesh, {k: P3.Tape(th["cu"], th["hastelloy"]) for k in range(G["pancakes"])},
                   contacts=[dict(regions=(k, k), rho=rc0, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True) for k in range(G["pancakes"])],
                   electrodes=[dict(name="in", sheet_triangles=np.nonzero((pancake == 0) & (s_tri > turns - 1))[0], rho=rc0),
                               dict(name="mid", sheet_triangles=np.nonzero(s_tri < 1)[0], rho=rc0),
                               dict(name="out", sheet_triangles=np.nonzero((pancake == G["pancakes"] - 1) & (s_tri > turns - 1))[0], rho=rc0, ground=True)])  # fmt: skip
    info = dict(s_tri=s_tri, pancake=pancake)
    built, binfo = P3.build(n_az=12, n_z=2, turns=turns)  # the benchmark, through the object
    same_model(built, hand)
    assert binfo["winding"].info()["type"] == "Winding"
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
    pitch = G["t_tape"] + G["t_contact"]
    # by hand, as ``benchmarks.racetrack_quench.build`` wrote it out until 0.122.42: the reference
    mesh, info = racetrack_winding(G["r_in"], G["straight"], pitch, turns, G["height"], 6, 4, 2, refine=RQ.heater_window(None, turns))
    s = info["s_tri"]
    hand = Model3D(mesh, {0: Stabilised(RQ.kc_model(), RQ.N_VALUE, RQ.T_CU, RQ.RRR, RQ.T_START)},
                   contacts=[dict(regions=(0, 0), rho=RQ.RHO_CONTACT, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)],
                   electrodes=[dict(name="in", sheet_triangles=np.nonzero(s > turns - 1)[0], rho=RQ.RHO_TERMINAL),
                               dict(name="out", sheet_triangles=np.nonzero(s < 1)[0], rho=RQ.RHO_TERMINAL, ground=True)])  # fmt: skip
    built, binfo = RQ.build(6, 4, 2, turns=turns)  # the benchmark, through the object
    same_model(built, hand)
    np.testing.assert_array_equal(binfo["length_tri"], info["length_tri"])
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
    # one conductor, or one per path; a cable has to fit in the pitch (``test_coils_winding_cable.py`` winds one)
    with pytest.raises(ValueError, match="one per path"):
        Winding([p, Pancake(10e-3, 0.2e-3, 3, z0=5e-3)], [tape], n_along=8, n_across=2)
    with pytest.raises(ValueError, match="does not fit in a pitch"):
        Winding(p, Stack(tape, 3, 1e-4), n_along=8, n_across=2)
    with pytest.raises(ValueError, match="a terminal is"):
        Winding(p, tape, n_along=8, n_across=2, terminals=[dict(name="in", end="top", rho=1e-9)])
    # the terminals' triangles: the innermost and the outermost turn
    w = Winding(p, tape, contact=1e-9, n_along=8, n_across=2, terminals=[dict(name="a", end="inner", rho=1e-9), dict(name="b", end="outer", rho=1e-9, ground=True)])
    a, b = w.electrodes()
    assert np.all(w.s_tri[a["sheet_triangles"]] < 1) and np.all(w.s_tri[b["sheet_triangles"]] > 2) and "ground" not in a and b["ground"]
    assert len(a["sheet_triangles"]) == len(b["sheet_triangles"]) == 8 * 2 * 2


def test_a_winding_gives_its_cross_section_so_that_2d_and_3d_come_from_one_description():
    from rebco_ai.circuits import TurnLadder, turn_contact_resistance
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.kernels import log2d

    tape = Tape(PowerLaw(KcConst(3e4), 25.0), width=4e-3)
    r_in, pitch, turns, gap = 20e-3, 0.15e-3, 5, 1e-3
    # a double pancake: r-z, both halves written out, every turn at the mean radius of its turn of the spiral
    w = Winding([Pancake(r_in, pitch, turns), Pancake(r_in, pitch, turns, z0=4e-3 + gap, ccw=False)], tape, contact=1e-8, n_along=24, n_across=2)
    cs = w.cross_section()
    r = r_in + pitch * (np.arange(turns) + 1.0)
    assert (cs.metric, cs.symmetry, cs.contact, len(cs.turns)) == ("axi", (0, 0), 1e-8, 2 * turns)
    np.testing.assert_allclose([t.y for t in cs.turns], np.tile(r, 2), rtol=1e-15)
    assert [t.x for t in cs.turns] == [0.0] * turns + [4e-3 + gap] * turns and [t.group for t in cs.turns] == [0] * turns + [1] * turns
    for k in range(turns):  # the spiral's turn k, in the 3D mesh, has that mean radius
        on = (w.path_of_tri == 0) & (w.s_tri >= k) & (w.s_tri < k + 1)
        rr = np.hypot(*w.mesh.p[np.unique(w.mesh.t[on]), :2].T)
        assert 0.5 * (rr.min() + rr.max()) == pytest.approx(r[k], rel=2e-3)
    m = cs.model(ne=8)
    hand = Model2D([Sheet((z, rk), (z + 4e-3, rk), tape, group=j * turns + k, ne=8) for j, z in enumerate((0.0, 4e-3 + gap)) for k, rk in enumerate(r)],
                   [dict(circuit=c, weight=1.0) for c in range(2 * turns)], metric="axi")  # fmt: skip
    np.testing.assert_array_equal(m.xc, hand.xc)
    np.testing.assert_allclose(m.M, hand.M, rtol=1e-13, atol=0)  # the single image is summed as an image
    net, ref = cs.network(m, I_T=lambda t: 10.0 * t), TurnLadder(hand.nc, range(2 * turns), turn_contact_resistance(1e-8, 4e-3, 2 * np.pi * np.tile(r, 2)), I_T=lambda t: 10.0 * t)
    np.testing.assert_allclose(net.R, ref.R, rtol=1e-15)

    # a racetrack: the plane through its straights, the return legs as images with the current reversed
    rt = Winding(Racetrack(r_in, 0.3, pitch, turns), tape, contact=2e-7, n_along=(6, 4), n_across=2)
    cr = rt.cross_section()
    assert (cr.metric, cr.symmetry, cr.primary, len(cr.turns)) == ("cartesian", (-1, 0), turns, 2 * turns)
    np.testing.assert_allclose(cr.turn_lengths()[:turns], 2 * 0.3 + 2 * np.pi * r, rtol=1e-15)
    assert [t.sign for t in cr.turns] == [1.0] * turns + [-1.0] * turns and all(t.x > 0 for t in cr.turns[:turns])
    m2 = cr.model(ne=8)
    hand2 = Model2D([Sheet((rk, 0.0), (rk, 4e-3), tape, group=k, ne=8) for k, rk in enumerate(r)], [dict(circuit=k, weight=1.0, ell=float(2 * 0.3 + 2 * np.pi * rk)) for k, rk in enumerate(r)],
                    images=log2d.Images.half_odd_x())  # fmt: skip
    np.testing.assert_allclose(m2.xc, hand2.xc, rtol=0, atol=1e-18)
    np.testing.assert_allclose(m2.M, hand2.M, rtol=1e-13, atol=0)
    # insulated: one circuit; and paths that do not share a plane and a symmetry have no single cross-section
    class Tilted(Pancake):  # a further path is a further class: here one whose section claims another symmetry
        def section(self, height, group):
            t, metric, _, lengths = super().section(height, group)
            return t, metric, (1, 0), lengths

    assert Winding(Pancake(r_in, pitch, turns), tape, n_along=24, n_across=2).cross_section().model(ne=4).nc == 1
    with pytest.raises(NotImplementedError, match="no single cross-section"):
        Winding([Pancake(r_in, pitch, turns), Tilted(r_in, pitch, turns, z0=6e-3)], tape, n_along=24, n_across=2).cross_section()


def test_the_cross_section_of_the_pancake_benchmark_has_the_3d_windings_field():
    """The geometry check that ties the two descriptions: the FiQuS double pancake as a ``Winding``, its
    cross-section in r-z with uniform turn currents, against concentric loops at the turns' mean radii, each a
    strip of the tape's height. The 3D model is held to the same loops by ``test_benchmark_pancake3d`` (with its
    four terminal turns at half current, which a ladder in 2D does not have)."""
    G, turns, current = P3.GEOMETRY, 6, 130.0
    pitch = G["t_tape"] + G["t_contact"]
    paths = [Pancake(G["r_in"], pitch, turns, z0=k * (G["height"] + G["gap"]), ccw=(k % 2 == 0)) for k in range(G["pancakes"])]
    cs = Winding(paths, Ohmic(1e-8), contact=P3.RHO_CONTACT * G["t_contact"], height=G["height"], n_along=12, n_across=2).cross_section()
    m = cs.model(ne=16)
    assert m.nc == G["pancakes"] * turns
    z_mid = 0.5 * (G["pancakes"] * G["height"] + (G["pancakes"] - 1) * G["gap"])
    B = m.field_at(m.uniform_state(np.full(m.nc, current)), np.array([z_mid]), np.array([1e-6]))
    zq = (np.arange(256) + 0.5) / 256 * G["height"]
    loops = sum(current * np.mean(2e-7 * np.pi * r**2 / (r**2 + (k * (G["height"] + G["gap"]) + zq - z_mid) ** 2) ** 1.5)
                for k in range(G["pancakes"]) for r in G["r_in"] + pitch * (np.arange(turns) + 1.0))  # fmt: skip
    Bz = float(np.ravel(B[0])[0])
    assert abs(Bz) == pytest.approx(loops, rel=1e-4), (B, loops)


def test_the_heat_model_of_a_winding_is_the_one_assembled_by_hand():
    """``Winding.heat``: the paths as shells of the conductor's layup, the layer between the wraps on the faces of the
    turn-to-turn contact. Against ``Conduction.on_model`` called as the racetrack benchmark called it until 0.122.42."""
    from rebco_ai.materials import thermal as HM
    from rebco_ai.quench.sheets3d import Conduction

    G, turns = RQ.GEOMETRY, 3
    model, info = RQ.build(6, 4, 2, turns=turns)
    layup = HM.Layup([(RQ.T_CU, HM.Copper(RQ.RRR)), (RQ.T_HASTELLOY, HM.Hastelloy())])
    hand = Conduction.on_model(model, {0: (layup, G["t_tape"])}, T0=RQ.T_START, contacts={0: dict(layer=(G["t_contact"], HM.SS316()), name="turn to turn")})
    w = info["winding"]
    th = w.heat(model, RQ.T_START, between=(G["t_contact"], HM.SS316()), shells={0: (layup, G["t_tape"])})
    np.testing.assert_array_equal(th.heat.p, hand.heat.p)
    assert len(th.heat.ifaces) == len(hand.heat.ifaces) == 1 and th.heat.volume() == hand.heat.volume() > 0.0
    lumped = lambda h: np.concatenate([b.lv for b in h.heat.blocks])  # the shells' nodal volumes: the capacity's weights
    np.testing.assert_array_equal(lumped(th), lumped(hand))
    assert np.array_equal(th.heat.ifaces[0].na, hand.heat.ifaces[0].na) and th.heat.N == hand.heat.N  # the same faces and nodes; the benchmark's own test runs the quench
    # a conductor that brings its layup needs no shells (D70); the layup's thickness is the shell's
    tape = Tape(Stabilised(RQ.kc_model(), RQ.N_VALUE, RQ.T_CU, RQ.RRR, RQ.T_START), layup=layup, width=G["height"])
    w2 = Winding(Racetrack(G["r_in"], G["straight"], G["t_tape"] + G["t_contact"], turns), tape, contact=RQ.RHO_CONTACT, n_along=(6, 4), n_across=2,
                 terminals=[dict(name="in", end="outer", rho=RQ.RHO_TERMINAL), dict(name="out", end="inner", rho=RQ.RHO_TERMINAL, ground=True)])  # fmt: skip
    own = w2.heat(w2.model(), RQ.T_START, between=(G["t_contact"], HM.SS316()))
    assert own.heat.volume() == pytest.approx(hand.heat.volume(), rel=1e-12) and len(own.heat.ifaces) == 1
    # without a layer between the wraps the turns exchange no heat; an insulated winding has no faces for one
    assert len(w2.heat(w2.model(), RQ.T_START).heat.ifaces) == 0
    bare = Winding(Racetrack(G["r_in"], G["straight"], 1.1e-4, turns), tape, n_along=(6, 4), n_across=2)
    with pytest.raises(NotImplementedError, match="has none"):
        bare.heat(bare.model(), RQ.T_START, between=(G["t_contact"], HM.SS316()))
