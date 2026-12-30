"""Coils with turn-to-turn contacts in one ``coils.Magnet`` (``docs/dev/COIL_INTERFACE.md`` step 5): in series they
are one ladder of all their turns, on separate supplies a ladder per coil (``circuits.Ladders``). Each case against
the same model and network written out by hand."""

import numpy as np
import pytest

from rebco_ai.circuits import Ladders, Network, R, TurnLadder, Winding, turn_contact_resistance
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, Turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcKim

W, PITCH = 4e-3, 0.15e-3
COILS = dict(inner=(0.020, 4, 1e-8), outer=(0.030, 3, 4e-8))  # first radius (m), turns, contact (ohm m^2)
LAW = PowerLaw(KcKim(), n=25.0)


def radii(name):
    r0, n, _ = COILS[name]
    return r0 + np.arange(n) * PITCH


def pancake(name):
    """A no-insulation pancake in r-z, the other half of the pair its mirror image in z."""
    env = CableEnvelope(W, 0.1e-3, 0.1e-3)
    return CrossSection.symmetric([Turn(env, 0.2e-3, r, 0.0) for r in radii(name)], {0: 1.0}, {0: (1, 1)}, {0: Tape(LAW, width=W)},
                                  (1, 0), metric="axi", contact=COILS[name][2])  # fmt: skip


def by_hand(ne=8):
    r = np.concatenate([radii(n) for n in COILS])
    model = Model2D([Sheet((0.2e-3, r[j]), (0.2e-3 + W, r[j]), LAW, group=j, ne=ne, grade=0.5) for j in range(len(r))],
                    [dict(circuit=j, weight=1.0) for j in range(len(r))], images=log2d.Images.half_even_x(), metric="axi")  # fmt: skip
    Rc = np.concatenate([turn_contact_resistance(COILS[n][2], W, 2 * np.pi * radii(n)) for n in COILS])
    return model, Rc


def charge(model, net, t_end=2.0):
    return model.run_circuit(net, t_end, dt0=0.1, record=[t_end], scheme="euler")[-1]


def test_two_ladder_coils_in_series_are_one_ladder_of_all_turns():
    hand, Rc = by_hand()
    I_T = lambda t: 50.0 * min(t, 1.0)
    hand_net = TurnLadder(hand.nc, range(hand.nc), Rc, mult=2, I_T=I_T)
    mag = Magnet({n: pancake(n) for n in COILS})
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=I_T, mult=2)
    assert isinstance(net, TurnLadder) and mag.turn_circuits() == dict(inner=[0, 1, 2, 3], outer=[4, 5, 6])
    # the same operations in the same order: bit for bit
    np.testing.assert_array_equal(m.M, hand.M)
    np.testing.assert_array_equal(net.R, Rc)
    a, b = charge(m, net), charge(hand, hand_net)
    np.testing.assert_array_equal(a["I"], b["I"])
    np.testing.assert_array_equal(a["x"], b["x"])
    assert a["Q"] == b["Q"] and a["W"] == b["W"]
    assert a["I"][:4].max() < a["I"][4:].min() < 50.0  # the outer coil's contact is four times as resistive: it charges faster (L / R)


def test_separate_supplies_with_one_current_are_the_series_ladder():
    I_T = lambda t: 50.0 * min(t, 1.0)
    mag = Magnet({n: pancake(n) for n in COILS}, circuit="separate")
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=dict(inner=I_T, outer=I_T), mult=2)
    assert isinstance(net, Ladders) and net.nz == 0 and net.free == list(range(7))
    hand, Rc = by_hand()
    a, b = charge(m, net), charge(hand, TurnLadder(hand.nc, range(hand.nc), Rc, mult=2, I_T=I_T))
    # the same equations with the rows in another order: equal to the solves' round-off (Newton to 1e-8 of the residual)
    np.testing.assert_allclose(a["I"], b["I"], rtol=1e-9)
    np.testing.assert_allclose(a["Q"], b["Q"], rtol=1e-8)
    assert {k.split(": ")[0] for k in a["Enet"]} == {"inner", "outer"}
    np.testing.assert_allclose(sum(v for k, v in a["Enet"].items() if k.endswith("contacts")), b["Enet"]["contacts"], rtol=1e-8)


class _Rows:
    """The network of the next test written out: V_k + R_k (I_k - I_T,k) = 0 for every turn."""

    nz, mult = 0, 2

    def __init__(self, Rc, I_T):
        self.R, self.I_T, self.free = Rc, I_T, list(range(len(Rc)))

    def rows(self, t, dt, V, I, z, z_old):
        n = len(self.R)
        return V + self.R * (I - self.I_T(t)), np.eye(n), np.diag(self.R), np.zeros((n, 0))


def test_a_coil_at_rest_beside_a_coil_that_is_charged():
    ramp = lambda t: 50.0 * min(t, 1.0)
    mag = Magnet({n: pancake(n) for n in COILS}, circuit="separate")
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=dict(inner=ramp, outer=lambda t: 0.0), mult=2)
    hand, Rc = by_hand()
    a, b = charge(m, net), charge(hand, _Rows(Rc, lambda t: np.r_[np.full(4, ramp(t)), np.zeros(3)]))
    np.testing.assert_allclose(a["I"], b["I"], rtol=1e-9, atol=1e-9 * 50.0)  # round-off of the solves, as above
    # the coil at rest carries what the other induces in it, against its rise (Lenz), and it sums to no net current
    # only through its contacts: every turn's current returns through its own contact
    assert np.all(a["I"][4:] < 0.0) and np.abs(a["I"][4:]).max() < 0.2 * a["I"][:4].min()


def test_one_coil_extracted_while_the_other_is_held():
    hold = lambda t: 50.0
    mag = Magnet({n: pancake(n) for n in COILS}, circuit="separate")
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=dict(inner=lambda t: 50.0 * min(t, 1.0), outer=lambda t: 50.0 * min(t, 1.0)), mult=2)

    def switch(state):
        net["outer"].extract(R_ee=1e-3)
        return net.z_of(outer=hold(state["t"]))

    out = m.run_circuit(net, 4.0, dt0=0.05, dt_max=0.1, events={2.0: switch}, record=[2.0, 4.0], scheme="euler")
    assert net.nz == 1 and out[0]["z"] == pytest.approx([50.0]) and out[1]["z"].shape == (1,)  # the record at the event is made after it
    assert 0.0 < out[1]["z"][0] < 50.0  # the extracted coil's terminal current decays
    assert out[1]["Enet"]["outer: ee"] > 0.0 and out[1]["Enet"]["inner: ee"] == 0.0
    with pytest.raises(ValueError, match="in extraction are"):
        net.z_of(inner=1.0)
    # the books close: what went in at the terminals is the loss, the field energy and (Euler) the numerical dissipation
    last = out[1]
    assert last["Wsrc"] == pytest.approx(last["Q"] + last["W"] + last["Dnum"], rel=1e-6)


def test_split_contact_heat_stays_within_a_coil_and_what_is_refused():
    mag = Magnet({n: pancake(n) for n in COILS})
    m = mag.model(ne=4)
    net = mag.network(m, I_T=lambda t: 1.0, contact_heat="split")
    assert net.heat_to[3, 3] == 1.0 and net.heat_to[3, 4] == 0.0 and net.heat_to[2, 3] == 0.5  # the inner coil's last contact heats its own turn
    # a network on top of ladders was refused until 0.122.47 (test_coils_magnet_ladder_network.py)
    assert type(Magnet({n: pancake(n) for n in COILS}, circuit=Network([Winding("magnet", "a", "0"), R("r", "a", "0", 1.0)])).network(m)).__name__ == "LadderNetwork"
    with pytest.raises(ValueError, match="no coil"):
        Magnet({n: pancake(n) for n in COILS}, circuit="separate").network(m, I_T=dict(middle=lambda t: 0.0))
    with pytest.raises(ValueError, match="one ladder only"):
        Ladders(dict(a=TurnLadder(3, [0, 1], 1.0), b=TurnLadder(3, [1, 2], 1.0)))
