"""Tape cables as objects (``conductors.tape_cables.TapeCable`` and its types; conductor interface, DECISIONS D70):
the cable holds its mesh, its conductors, which tapes touch and their contact resistance, and hands ``Model3D`` the
arguments a script used to write by hand. Each test compares the object with that hand-written recipe, or with a
symmetry the cable has."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import (
    T2,
    Helical,
    MeanderPair,
    Roebel,
    Stack,
    TapeCable,
    facing_pairs,
    ribbon_strands,
    stack_cable,
)
from rebco_ai.em3d import Model3D
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst

SC = PowerLaw(KcConst(2e4), n=25.0)


def per_tape(m):
    area = {}
    for c in m.contacts:
        for r in c["regions"]:
            area[r] = area.get(r, 0.0) + c["area"]
    return np.array([area[k] for k in sorted(area)])


def test_a_stack_is_the_hand_written_model():
    """Three tapes, neighbours in contact: the object's model has the contacts a script wrote ((0, 1) and (1, 2), each
    over the whole face, w L), and a ramp of the transport current gives the same state to rounding (the same
    mesh, laws and contacts in the same order)."""
    w, d, L, rho = 2e-3, 1e-4, 8e-3, 2e-10
    cable = Stack(Tape(SC, width=w), 3, d, L, contact=rho, nz=8, nu=4)
    m = cable.model(images=2)
    mesh, _ = stack_cable(3, w, d, L, nz=8, nu=4, parallel="all")
    ref = Model3D(mesh, {k: SC for k in range(3)}, images=periodic_images(L, 2, axis=2), contacts=[(0, 1, rho), (1, 2, rho)])
    assert [c["regions"] for c in m.contacts] == [(0, 1), (1, 2)]
    assert [c["area"] for c in m.contacts] == pytest.approx([w * L, w * L], rel=1e-12)
    cur = lambda t: np.array([30.0 * min(t, 1.0)])
    a, b = (mod.run(None, 1.0, currents=cur, dt_max=0.25, record=[1.0])[-1] for mod in (m, ref))
    assert np.allclose(a["x"], b["x"], rtol=1e-12, atol=1e-12 * np.abs(b["x"]).max()) and a["Qtr"] == pytest.approx(b["Qtr"], rel=1e-10)
    # insulated tapes: no contacts, and nothing joins them unless asked
    free = Stack(Tape(SC, width=w), 3, d, L, nz=8, nu=4)
    assert free.network() == [] and free.model().contacts == [] and free.mesh.n_terminals == 3 and cable.mesh.n_terminals == 1
    assert cable.info()["contact_ohm_m2"] == rho and cable.info()["tapes"] == 3 and cable.period == L


@pytest.mark.parametrize("N", [3, 4, 5])
def test_roebel_strands_touch_their_neighbours_and_all_alike(N):
    """In a Roebel cable the strands keep their order round the loop of slots, so a strand lies only on the one before
    and the one after it; and one transposition length takes every strand through every slot, so all strands have
    the same contact area. Found from the strands' paths (``facing_pairs``) and from the mesh's overlap: equal within
    1e-3 (measured: 0 for N = 3 and 4, 4e-5 for N = 5 on this mesh, the triangles of two strands not being images
    of each other)."""
    cable = Roebel(Tape(SC, width=2e-3), N=N, contact=1e-10, nu=4)
    cyclic = sorted({tuple(sorted((k, (k + 1) % N))) for k in range(N)})
    assert sorted(a + b for a, b in cable.touching) == cyclic
    area = per_tape(cable.model(images=1))
    assert len(area) == N and np.ptp(area) < 1e-3 * area.mean() and area.min() > 0.0


def test_t2_tapes_touch_over_nearly_their_whole_faces():
    """Three full-width tapes of a T^2 cable ("jump" scheme): between the crossings they lie face to face, so every
    tape touches both others in the course of a transposition, with the same area by the cable's symmetry (asserted
    to 1e-6) and a little less than two thirds of two faces, 2 (N - 1) / N w L, because of the notches and the
    level changes (measured 0.970 of it)."""
    w, cable = 4e-3, T2(Tape(SC, width=4e-3), N=3, contact=1e-10, nu=4, scheme="jump", stations="slope")
    assert sorted(a + b for a, b in cable.touching) == [(0, 1), (0, 2), (1, 2)]
    area = per_tape(cable.model(images=1))
    full = 2 * 2 / 3 * w * cable.period
    assert np.ptp(area) < 1e-6 * area.mean() and 0.93 < area.mean() / full < 1.0


def test_helical_layers_and_meander_pair_give_the_recipes_of_their_generators():
    """The contacts the generators' docstrings spell out: between two layers every material of one against every
    material of the other (regions numbered per layer), between two meander tapes every region of one against every
    region of the other; the reach 1.5 times the layer between them. A groove without a conductor of its own takes
    the tape's (a tape that is not striated)."""
    cu = Ohmic(2e-3)
    hel = Helical(Tape(SC), 2e-3, 10e-3, [2, 2], nfil=2, wf=0.8e-3, wg=0.1e-3, dr=0.1e-3, groove=cu, contact=1e-10, cf=2, cg=1, ns=8)
    assert hel.network() == [dict(regions=(a, 2 + b), rho=1e-10, gap=pytest.approx(0.15e-3)) for a in (0, 1) for b in (0, 1)]
    assert hel.laws() == {0: hel.conductors["filament"], 1: cu, 2: hel.conductors["filament"], 3: cu} and hel.tapes == 4
    m = hel.model(images=2)
    assert len(m.contacts) == 4 and m.laws[1] is cu and m.laws[0] is SC
    plain = Helical(Tape(SC, width=2e-3), 2e-3, 10e-3, [3], cf=3, ns=8)
    assert plain.network() == [] and plain.laws() == {0: plain.conductors["filament"]} and plain.touching == []
    pair = MeanderPair(Tape(SC, width=4e-3), 8e-3, [-0.625e-3, 0.0, 0.625e-3], 0.5e-3, 1.0e-3, 8e-3, gap=200e-6, edge=cu, contact=1e-9, cf=3, cg=1, cs=1, ns=8, periodic=True)
    assert pair.network() == [dict(regions=(k, 3 + l_), rho=1e-9, gap=pytest.approx(300e-6)) for k in range(3) for l_ in range(3)]
    assert pair.laws()[1] is pair.conductors["filament"] and pair.laws()[5] is cu and pair.axis == 1
    assert [tuple(np.round(t, 12)) for _, t, _ in pair.images(1)] == [(0.0, -8e-3, 0.0), (0.0, 0.0, 0.0), (0.0, 8e-3, 0.0)]
    assert len(pair.model(images=1).contacts) == 9


def test_a_new_cable_type_is_a_mesh_and_who_touches_whom():
    """The way a further type is added (a rope, a cable of stacks in a grooved core): its generator's mesh, the role
    of every region and the pairs of tapes that face each other, given to ``TapeCable``. Here two ribbons side by
    side over a third: the third touches both, the two do not touch each other."""
    w, d, L, nz = 2e-3, 1e-4, 8e-3, 8
    z, one = np.linspace(0.0, L, nz + 1), np.ones(nz + 1)
    X, Y = np.array([-0.6 * w * one, 0.6 * w * one, 0.0 * one]), np.array([0.0 * one, 0.0 * one, d * one])
    assert facing_pairs(X - 0.5 * w, X + 0.5 * w, Y, 1.5 * d) == [(0, 2), (1, 2)]
    mesh, info = ribbon_strands(z, X, Y, w, nu=4, parallel="all")
    cable = TapeCable(mesh, info, Tape(SC, width=w), {k: "tape" for k in range(3)}, [((0,), (2,)), ((1,), (2,))], contact=1e-10, gap=1.5 * d, name="three ribbons")
    m = cable.model(images=1)
    assert [c["area"] for c in m.contacts] == pytest.approx([0.4 * w * L, 0.4 * w * L], rel=1e-9)
    assert cable.info()["type"] == "TapeCable" and cable.info()["touching_pairs"] == 2
    with pytest.raises(ValueError, match="have no role"):
        TapeCable(mesh, info, SC, {0: "tape"})
    with pytest.raises(ValueError, match="positive"):
        TapeCable(mesh, info, SC, {k: "tape" for k in range(3)}, contact=-1.0)
    with pytest.raises(ValueError, match="width"):
        Stack(SC, 3, d, L)
