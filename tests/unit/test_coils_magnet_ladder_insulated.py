"""A coil with turn-to-turn contacts beside an insulated coil in one ``coils.Magnet`` (0.122.47; refused in
0.122.46): the insulated coil is one circuit that carries its terminal's current, a ``series`` circuit of the
``circuits.TurnLadder``, whose row is I = I_T and whose voltage is part of the terminal's."""

from dataclasses import replace

import numpy as np
import pytest

from rebco_ai.circuits import Ladders, TurnLadder, turn_contact_resistance
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, Turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcKim

W, PITCH, RHO = 4e-3, 0.15e-3, 1e-8
R_IN, R_OUT, N_IN, N_OUT = 0.020, 0.030, 4, 3
LAW = PowerLaw(KcKim(), n=25.0)
RAMP = lambda t: 50.0 * min(t, 1.0)


def pancake(r0, n, contact):
    """A pancake in r-z, the other half of the pair its mirror image in z; with a contact or insulated."""
    env = CableEnvelope(W, 0.1e-3, 0.1e-3)
    return CrossSection.symmetric([Turn(env, 0.2e-3, r0 + k * PITCH, 0.0) for k in range(n)], {0: 1.0}, {0: (1, 1)}, {0: Tape(LAW, width=W)},
                                  (1, 0), metric="axi", contact=contact)  # fmt: skip


def magnet(circuit=None, contact=RHO):
    return Magnet(dict(inner=pancake(R_IN, N_IN, contact), outer=pancake(R_OUT, N_OUT, None)), circuit=circuit)


def by_hand(ne=8):
    """The model written out: the inner coil's four turns a circuit each, the outer coil's three turns one circuit."""
    r = np.r_[R_IN + np.arange(N_IN) * PITCH, R_OUT + np.arange(N_OUT) * PITCH]
    model = Model2D([Sheet((0.2e-3, rj), (0.2e-3 + W, rj), LAW, group=j, ne=ne, grade=0.5) for j, rj in enumerate(r)],
                    [dict(circuit=min(j, N_IN), weight=1.0) for j in range(len(r))], images=log2d.Images.half_even_x(), metric="axi")  # fmt: skip
    return model, turn_contact_resistance(RHO, W, 2 * np.pi * r[:N_IN])


class _Rows:
    """The network written out: V_k + R_k (I_k - I_T) = 0 for the turns with a contact, I = I_T for the insulated coil."""

    nz, mult = 0, 2

    def __init__(self, Rc, I_T):
        self.R, self.I_T, self.free = Rc, I_T, list(range(len(Rc) + 1))

    def rows(self, t, dt, V, I, z, z_old):
        n = len(self.R)
        jV, jI = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))
        jV[:n, :n], jI[:n, :n], jI[n, n] = np.eye(n), np.diag(self.R), 1.0
        return np.r_[V[:n] + self.R * (I[:n] - self.I_T(t)), I[n] - self.I_T(t)], jV, jI, np.zeros((n + 1, 0))


def charge(model, net, t_end=2.0):
    return model.run_circuit(net, t_end, dt0=0.1, record=[t_end], scheme="euler")[-1]


def test_an_insulated_coil_in_series_with_a_ladder_is_the_model_by_hand():
    """The magnet's model and ladder against the model and the rows written out: the same matrices bit for bit, the
    same rows in the same order, so the runs are equal. The insulated coil carries the terminal current to the
    linear solver's tolerance on a circuit row (measured: exactly; asserted 1e-8), the turns with a contact lag it."""
    mag = magnet()
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=RAMP, mult=2)
    assert isinstance(net, TurnLadder) and net.turns == [0, 1, 2, 3] and net.series == [4] and net.free == [0, 1, 2, 3, 4]
    assert mag.turn_circuits() == dict(inner=[0, 1, 2, 3], outer=[4]) and m.nc == 5 and m.ng == 7
    assert mag.coil.ladder_circuits()[0].tolist() == [0, 1, 2, 3, 4, 4, 4]
    hand, Rc = by_hand()
    np.testing.assert_array_equal(m.M, hand.M)
    np.testing.assert_array_equal(net.R, Rc)
    a, b = charge(m, net), charge(hand, _Rows(Rc, RAMP))
    np.testing.assert_array_equal(a["I"], b["I"])
    np.testing.assert_array_equal(a["x"], b["x"])
    assert a["Q"] == b["Q"] and a["W"] == b["W"]
    assert a["I"][4] == pytest.approx(50.0, rel=1e-8) and np.all(a["I"][:4] < 50.0) and np.all(a["I"][:4] > 0.0)


def test_an_insulated_coil_is_the_limit_of_a_contact_that_does_not_conduct():
    """The same magnet with a contact of 1 ohm m^2 on the outer coil (2e3 ohm a turn, against 5e-5 of the inner's):
    its turns then carry the terminal current to 2e-11 A of 50, and the inner coil's currents, the loss and the
    energy are those of the insulated coil (measured 4e-13, 3e-10 and 7e-13; asserted 1e-6)."""
    mag = magnet()
    m = mag.model(ne=8, grade=0.5)
    a = charge(m, mag.network(m, I_T=RAMP, mult=2))
    lim = Magnet(dict(inner=pancake(R_IN, N_IN, RHO), outer=pancake(R_OUT, N_OUT, 1.0)))
    ml = lim.model(ne=8, grade=0.5)
    b = charge(ml, lim.network(ml, I_T=RAMP, mult=2))
    np.testing.assert_allclose(b["I"][4:], 50.0, rtol=1e-6)
    np.testing.assert_allclose(b["I"][:4], a["I"][:4], rtol=1e-6)
    assert b["Q"] == pytest.approx(a["Q"], rel=1e-6) and b["W"] == pytest.approx(a["W"], rel=1e-6)


def test_extraction_sees_the_insulated_coil_and_the_books_close():
    """Charged to 50 A and switched onto a dump resistor of 2 micro-ohm (a time constant of about 5 s, resolved by
    steps of 20 ms): the terminal current becomes an unknown, the insulated coil still carries exactly it (the
    solver's tolerance on a circuit row; 1e-8), and the dump sees both coils' voltages. The books over the two
    seconds after the switch, in which the current falls from 50 to 34 A:
    - what the dump and the contacts took (trapezoid) is what the field model gave back at its terminals
      (trapezoid): measured 8e-5 apart at these steps (7e-6 at steps of 5 ms), asserted 1e-3;
    - and it is the field energy that went, 6.95 of 13.0 mJ: 2e-3 (the Euler steps' own dissipation), asserted 5e-3.
    The same run with a contact that does not conduct on the outer coil (1 ohm m^2) ends at the same terminal
    current and dump energy (1e-5)."""

    def run(mag):
        m = mag.model(ne=8, grade=0.5)
        net = mag.network(m, I_T=RAMP, mult=2)

        def switch(state):
            net.extract(R_ee=2e-6)
            return np.array([RAMP(state["t"])])

        return net, m.run_circuit(net, 4.0, dt0=0.02, dt_max=0.02, events={2.0: switch}, record=[2.0, 4.0], scheme="euler")

    net, (at, end) = run(magnet())
    assert net.nz == 1 and at["z"] == pytest.approx([50.0]) and 30.0 < end["z"][0] < 40.0
    assert end["I"][4] == pytest.approx(end["z"][0], rel=1e-8) and np.all(end["I"][:4] > end["z"][0])  # the turns with a contact lag the falling current
    taken = sum(end["Enet"][k] - at["Enet"][k] for k in ("contacts", "ee"))
    assert taken == pytest.approx(-(end["Wsrctr"] - at["Wsrctr"]), rel=1e-3)
    assert taken == pytest.approx(at["W"] - end["W"], rel=5e-3) and end["Enet"]["ee"] > 0.99 * taken
    _, lim = run(Magnet(dict(inner=pancake(R_IN, N_IN, RHO), outer=pancake(R_OUT, N_OUT, 1.0))))
    assert lim[1]["z"][0] == pytest.approx(end["z"][0], rel=1e-5) and lim[1]["Enet"]["ee"] == pytest.approx(end["Enet"]["ee"], rel=1e-5)


def test_on_separate_supplies_the_insulated_coil_is_a_ladder_without_turns():
    """``circuit="separate"``: a ladder per coil, the insulated coil's with no turns and its circuit in ``series``.
    With one current in both it is the series magnet (the same equations, rows in another order: 1e-9); with the
    insulated coil held at zero the ladder coil charges as if alone (3e-8: what the open coil's screening currents
    do to it; asserted 1e-5)."""
    mag = magnet("separate")
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=dict(inner=RAMP, outer=RAMP), mult=2)
    assert isinstance(net, Ladders) and net["outer"].turns == [] and net["outer"].series == [4] and net["inner"].series == []
    ser = magnet()
    ms = ser.model(ne=8, grade=0.5)
    a, b = charge(m, net), charge(ms, ser.network(ms, I_T=RAMP, mult=2))
    np.testing.assert_allclose(a["I"], b["I"], rtol=1e-9)
    assert a["Q"] == pytest.approx(b["Q"], rel=1e-8)
    m0 = mag.model(ne=8, grade=0.5)
    open_ = charge(m0, mag.network(m0, I_T=dict(inner=RAMP, outer=lambda t: 0.0), mult=2))
    alone = Magnet(dict(inner=pancake(R_IN, N_IN, RHO)))
    ma = alone.model(ne=8, grade=0.5)
    ref = charge(ma, alone.network(ma, I_T=RAMP, mult=2))
    assert abs(open_["I"][4]) < 1e-8 * 50.0
    np.testing.assert_allclose(open_["I"][:4], ref["I"], rtol=1e-5)


def test_in_the_plane_the_insulated_coil_needs_its_turns_lengths_and_one_cross_section_may_mix_blocks():
    env = CableEnvelope(W, 0.1e-3, 0.1e-3)
    tape = Tape(LAW, width=W)
    leg = lambda x0, n, contact, **kw: CrossSection.symmetric([Turn(env, x0 + k * PITCH, 0.2e-3, 0.5 * np.pi) for k in range(n)], {0: 1.0}, {0: (1, 1)}, {0: tape},
                                                              (-1, 1), contact=contact, **kw)  # fmt: skip
    with pytest.raises(ValueError, match="give turn_length"):
        Magnet([leg(0.02, 3, RHO, turn_length=0.5), leg(0.03, 2, None)])
    mag = Magnet([leg(0.02, 3, RHO, turn_length=0.5), leg(0.03, 2, None, turn_length=0.7)])
    m = mag.model(ne=4)
    assert m.nc == 4 and [g["circuit"] for g in m.groups] == [0, 1, 2, 3, 3] and [g["ell"] for g in m.groups] == [0.5, 0.5, 0.5, 0.7, 0.7]
    net = mag.network(m, I_T=RAMP)
    assert net.turns == [0, 1, 2] and net.series == [3] and net.R == pytest.approx(RHO / (W * 0.5))
    # one cross-section with a block that has a contact and a block that has none
    a, b = leg(0.02, 3, RHO, turn_length=0.5), leg(0.03, 2, None, turn_length=0.7)
    turns = [*a.turns[:3], *(replace(t, group=1) for t in b.turns[:2])]
    one = CrossSection.symmetric(turns, {0: 1.0, 1: 1.0}, {0: (1, 1), 1: (1, 1)}, {0: tape, 1: tape}, (-1, 1), contact={0: RHO}, turn_length=[0.5] * 3 + [0.7] * 2)
    mo = one.model(ne=4)
    no = one.network(mo, I_T=RAMP)
    assert mo.nc == 4 and no.turns == [0, 1, 2] and no.series == [3]
    np.testing.assert_array_equal(mo.M, m.M)
    with pytest.raises(ValueError, match="only once"):
        TurnLadder(3, [0, 1], 1.0, series=[1])
    assert TurnLadder(3, [], 1.0, series=[2], I_T=RAMP).describe()["series"] == 1
