"""A turn-to-turn contact in a cross-section (``docs/dev/COIL_INTERFACE.md`` step 4, DECISIONS D75): with ``contact``
every turn is a circuit of its own and ``network()`` is the ladder that closes them. Against the two cases that
``tests/unit/test_em2d_circuit.py`` builds by hand: a no-insulation pancake in r-z, and a racetrack in the plane with
the turn's length lumped."""

import numpy as np
import pytest

from rebco_ai.circuits import TurnLadder, turn_contact_resistance
from rebco_ai.coils import CableEnvelope, CrossSection, Turn
from rebco_ai.conductors.rutherford import copper_wire
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcKim


def same_run(a, na, b, nb, t_end, dt0):
    """Two models with their networks give the same charge: the same unknowns, currents and books."""
    assert (a.N, a.nc, len(a.groups)) == (b.N, b.nc, len(b.groups))
    np.testing.assert_array_equal(a.xc, b.xc)
    np.testing.assert_array_equal(a.yc, b.yc)
    np.testing.assert_array_equal(a.M, b.M)
    ra, rb = (m.run_circuit(n, t_end, dt0=dt0, record=[t_end], scheme="euler")[-1] for m, n in ((a, na), (b, nb)))
    np.testing.assert_array_equal(ra["I"], rb["I"])
    np.testing.assert_array_equal(ra["x"], rb["x"])
    assert ra["Q"] == rb["Q"] and ra["W"] == rb["W"]
    return ra


def test_a_no_insulation_pancake_in_r_z_is_the_ladder_built_by_hand():
    nt, w, r0, pitch, rho = 6, 4e-3, 0.02, 0.15e-3, 1e-8
    law = PowerLaw(KcKim(), n=25.0)
    r = r0 + np.arange(nt) * pitch
    hand = Model2D([Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=12, grade=0.5) for j in range(nt)],
                   [dict(circuit=j, weight=1.0) for j in range(nt)], images=log2d.Images.half_even_x(), metric="axi")  # fmt: skip
    I_T = lambda t: 50.0 * min(t, 1.0)
    hand_net = TurnLadder(hand.nc, range(nt), turn_contact_resistance(rho, w, 2 * np.pi * r), mult=2, I_T=I_T)

    # the same: turns lying along z at their radius, the other pancake the mirror image in z, one tape per turn
    outline = CableEnvelope(w, 0.1e-3, 0.1e-3)
    cs = CrossSection.symmetric([Turn(outline, 0.2e-3, r[j], 0.0) for j in range(nt)], {0: 1.0}, {0: (1, 1)}, {0: Tape(law, width=w)},
                                (1, 0), metric="axi", contact=rho)  # fmt: skip
    np.testing.assert_array_equal(cs.turn_lengths()[:nt], 2 * np.pi * r)
    m = cs.model(ne=12, grade=0.5)
    net = cs.network(m, I_T=I_T, mult=2)
    np.testing.assert_array_equal(net.R, hand_net.R)
    out = same_run(m, net, hand, hand_net, 2.0, 0.1)
    assert np.all(out["I"] > 0.0) and np.ptp(out["I"]) > 0.0  # the turns charge through their contacts, not alike


def test_a_racetrack_in_the_plane_needs_the_turns_length_and_is_the_ladder_built_by_hand():
    N, rin, pitch, w, gap, Ls, rho = 6, 15e-3, 0.3e-3, 4e-3, 4e-3, 0.3, 2e-7
    law = PowerLaw(KcKim(), n=25.0)
    x = rin + (np.arange(N) + 0.5) * pitch
    P = 2 * Ls + 2 * np.pi * x
    quarter = log2d.Images(((1, 1, 1.0), (1, -1, 1.0), (-1, 1, -1.0), (-1, -1, -1.0)))  # the return leg at -x, the other racetrack at -y
    hand = Model2D([Sheet((x[k], gap / 2), (x[k], gap / 2 + w), law, group=k, ne=10, grade=0.6) for k in range(N)],
                   [dict(circuit=k, weight=1.0, ell=float(P[k])) for k in range(N)], images=quarter)  # fmt: skip
    I_T = lambda t: 100.0 * min(t, 1.0)
    hand_net = TurnLadder(hand.nc, range(N), turn_contact_resistance(rho, w, P), mult=2, I_T=I_T)

    outline = CableEnvelope(w, 0.1e-3, 0.1e-3)
    turns = [Turn(outline, x[k], gap / 2, np.pi / 2) for k in range(N)]
    kw = dict(contact=rho, turn_length=lambda t: 2 * Ls + 2 * np.pi * t.x)
    cs = CrossSection.symmetric(turns, {0: 1.0}, {0: (1, 1)}, {0: Tape(law, width=w)}, (-1, 1), **kw)
    m = cs.model(ne=10, grade=0.6)
    assert [g["ell"] for g in m.groups] == [float(v) for v in P]
    net = cs.network(m, I_T=I_T, mult=2)
    np.testing.assert_array_equal(net.R, hand_net.R)
    same_run(m, net, hand, hand_net, 2.0, 0.1)
    # the lengths as a list, one per turn of the part given: the copies take their turn's
    listed = CrossSection.symmetric(turns, {0: 1.0}, {0: (1, 1)}, {0: Tape(law, width=w)}, (-1, 1), contact=rho, turn_length=list(P))
    np.testing.assert_array_equal(listed.turn_lengths(), np.tile(P, 4))
    # a callable contact gives a resistance that follows the temperature
    hot = CrossSection.symmetric(turns, {0: 1.0}, {0: (1, 1)}, {0: Tape(law, width=w)}, (-1, 1), contact=lambda T: 1e-9 * T, turn_length=list(P))
    ladder = hot.network(m, I_T=I_T, T0=20.0)
    np.testing.assert_allclose(ladder.R, 2e-8 / (w * P), rtol=1e-14)


def test_what_a_contact_needs_and_what_is_refused():
    law = PowerLaw(KcKim(), n=25.0)
    tape = Tape(law, width=4e-3)
    turns = [Turn(CableEnvelope(4e-3, 1e-4, 1e-4), 0.02 + k * 2e-4, 0.0, np.pi / 2) for k in range(3)]
    # in the plane the cross-section does not know its turns' length
    with pytest.raises(ValueError, match="give turn_length"):
        CrossSection(turns, 3, {0: 1.0}, {0: (1, 1)}, {0: tape}, contact=1e-8).model(ne=4)
    # insulated turns in series: one circuit, no ladder
    plain = CrossSection(turns, 3, {0: 1.0}, {0: (1, 1)}, {0: tape})
    m = plain.model(ne=4)
    assert m.nc == 1
    with pytest.raises(ValueError, match="no network"):
        plain.network(m)
    with pytest.raises(ValueError, match="metric is"):
        CrossSection(turns, 3, {0: 1.0}, {0: (1, 1)}, {0: tape}, metric="polar").model(ne=4)
    # with a contact: a circuit per turn, with the turn's sign
    back = [Turn(CableEnvelope(4e-3, 1e-4, 1e-4), 0.03, 0.0, np.pi / 2, 0, -1.0)]
    cs = CrossSection(turns + back, 4, {0: 1.0}, {0: (1, 1)}, {0: tape}, contact=1e-8, turn_length=0.5)
    m = cs.model(ne=4)
    assert m.nc == 4 and [g["weight"] for g in m.groups] == [1.0, 1.0, 1.0, -1.0] and {g["ell"] for g in m.groups} == {0.5}
    assert cs.network(m).R == pytest.approx(1e-8 / (4e-3 * 0.5))
    # an axisymmetric coil without contact is one circuit in the axisymmetric metric
    ax = CrossSection([Turn(CableEnvelope(4e-3, 1e-4, 1e-4), 0.0, 0.02 + k * 2e-4, 0.0) for k in range(3)], 3, {0: 1.0}, {0: (1, 1)}, {0: tape}, metric="axi").model(ne=4)
    assert ax.nc == 1 and type(ax.metric).__name__.lower().startswith("axi")
    # the strand model has neither
    wire = copper_wire("wire", 2e-3, 1e-3)
    with pytest.raises(NotImplementedError, match="no turn-to-turn contact"):
        CrossSection([Turn(wire.cable, 0.02, 0.0, np.pi / 2, 2)], 1, {2: 100.0}, {2: (1, 1)}, {2: wire}, contact=1e-8, turn_length=1.0).model(current=lambda t: t, tau=1e-3)
