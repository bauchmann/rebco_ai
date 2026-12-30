"""A ``circuits.Network`` on top of coils with turn-to-turn contacts (``circuits.LadderNetwork``, 0.122.47; refused in
0.122.46): the network's windings are ladders, each terminal current an unknown that the network closes."""

import numpy as np
import pytest

from rebco_ai.circuits import LadderNetwork, Ladders, Network, R, Switch, TurnLadder, V
from rebco_ai.circuits import Winding as Branch
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, Turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.materials.critical_current import KcKim

W, PITCH = 4e-3, 0.15e-3
COILS = dict(inner=(0.020, 4, 1e-8), outer=(0.030, 3, 4e-8))  # first radius (m), turns, contact (ohm m^2)
LAW = PowerLaw(KcKim(), n=25.0)
RAMP = lambda t: 50.0 * min(t, 1.0)
REE = 2e-6  # a dump of 2 micro-ohm: a time constant of seconds, resolved by steps of 20 ms


def pancake(name, contact="own"):
    r0, n, rho = COILS[name]
    env = CableEnvelope(W, 0.1e-3, 0.1e-3)
    return CrossSection.symmetric([Turn(env, 0.2e-3, r0 + k * PITCH, 0.0) for k in range(n)], {0: 1.0}, {0: (1, 1)}, {0: Tape(LAW, width=W)},
                                  (1, 0), metric="axi", contact=rho if contact == "own" else contact)  # fmt: skip


def coils(outer="own"):
    return dict(inner=pancake("inner"), outer=pancake("outer", outer))


def charged(mag):
    """The state after charging to 50 A on a supply, held for a second."""
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=RAMP if not isinstance(mag.circuit, str) else dict(inner=RAMP, outer=RAMP), mult=2)
    m.run_circuit(net, 2.0, dt0=0.1, record=[2.0], scheme="euler")
    return {k: m.last[k] for k in ("x", "u", "I")}


@pytest.mark.parametrize("outer", ["own", None])
def test_a_dump_resistor_as_a_network_is_the_ladders_own_extraction(outer):
    """A charged magnet closed on a resistor, once by ``TurnLadder.extract`` and once as the network "winding in
    parallel with a resistor": the same equations with the terminal's row written by two codes (and the node's
    potential as one more unknown), so the turns' currents and the terminal current after two seconds agree to the
    solves' round-off (asserted 1e-7), and so does the dump's energy. The state handed over holds the node's
    potential, -R I. It need not (0.122.49): the first step of a run that goes on from a state books the network
    from its end, so the same run with the node left at zero gives the same dump energy to rounding (1e-12 asked);
    until then its first trapezoid started from a network at rest and the dump's energy came out half a step's
    worth short (5e-5 J of 6.9e-3, 0.72 %). With the outer coil insulated (a series circuit of the ladder) the same."""
    state = charged(Magnet(coils(outer)))
    own = Magnet(coils(outer))
    mo = own.model(ne=8, grade=0.5)
    lad = own.network(mo, I_T=RAMP, mult=2)
    lad.extract(REE)
    a = mo.run_circuit(lad, 4.0, t_start=2.0, state=dict(state, z=np.array([50.0])), dt0=0.02, dt_max=0.02, record=[4.0], scheme="euler")[-1]

    mag = Magnet(coils(outer), circuit=Network([Branch("magnet", "a", "0"), R("dump", "a", "0", REE)]))
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, mult=2)
    assert isinstance(net, LadderNetwork) and net.nz == 2 and net.free == lad.free and net["magnet"].series == lad.series
    b = m.run_circuit(net, 4.0, t_start=2.0, state=dict(state, z=net.z_of(I_T=dict(magnet=50.0), z=[-REE * 50.0])), dt0=0.02, dt_max=0.02, record=[4.0], scheme="euler")[-1]
    assert 30.0 < a["z"][0] < 40.0
    assert net.terminal_currents(b["z"])["magnet"] == pytest.approx(a["z"][0], rel=1e-7)
    np.testing.assert_allclose(b["I"], a["I"], rtol=1e-7)
    assert b["Enet"]["dump"] == pytest.approx(a["Enet"]["ee"], rel=1e-7) and b["Enet"]["magnet: contacts"] == pytest.approx(a["Enet"]["contacts"], rel=1e-7)
    assert b["z"][0] == pytest.approx(-REE * a["z"][0], rel=1e-7)  # the node's potential: the dump's voltage, against the current
    m0 = mag.model(ne=8, grade=0.5)
    n0 = mag.network(m0, mult=2)
    c = m0.run_circuit(n0, 4.0, t_start=2.0, state=dict(state, z=n0.z_of(I_T=dict(magnet=50.0))), dt0=0.02, dt_max=0.02, record=[4.0], scheme="euler")[-1]
    assert c["Enet"]["dump"] == pytest.approx(b["Enet"]["dump"], rel=1e-12)  # the node left at zero


def test_two_ladder_coils_as_two_windings_are_the_two_ladders_on_their_dumps():
    """Two windings, each closed on its own resistor, against ``circuits.Ladders`` with both coils extracted: 1e-7."""
    state = charged(Magnet(coils(), circuit="separate"))
    own = Magnet(coils(), circuit="separate")
    mo = own.model(ne=8, grade=0.5)
    lads = own.network(mo, I_T=dict(inner=RAMP, outer=RAMP), mult=2)
    lads["inner"].extract(REE)
    lads["outer"].extract(3 * REE)
    a = mo.run_circuit(lads, 4.0, t_start=2.0, state=dict(state, z=lads.z_of(inner=50.0, outer=50.0)), dt0=0.02, dt_max=0.02, record=[4.0], scheme="euler")[-1]
    assert isinstance(lads, Ladders)
    mag = Magnet(coils(), circuit=Network([Branch("inner", "a", "0"), R("dump a", "a", "0", REE), Branch("outer", "b", "0"), R("dump b", "b", "0", 3 * REE)]))
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, mult=2)
    assert list(net.ladders) == ["inner", "outer"] and net["inner"].turns == [0, 1, 2, 3] and net["outer"].turns == [4, 5, 6]
    b = m.run_circuit(net, 4.0, t_start=2.0, state=dict(state, z=net.z_of(I_T=dict(inner=50.0, outer=50.0))), dt0=0.02, dt_max=0.02, record=[4.0], scheme="euler")[-1]
    np.testing.assert_allclose(b["I"], a["I"], rtol=1e-7)
    assert list(net.terminal_currents(b["z"]).values()) == pytest.approx(a["z"].tolist(), rel=1e-7)
    assert a["z"][1] < a["z"][0] < 50.0  # the coil on three times the resistance has fallen further


def test_a_supply_a_switch_and_a_dump_across_a_magnet_of_two_ladder_coils():
    """The circuit of a test stand: a voltage source behind a lead resistor and a switch, and a dump resistor across
    the magnet. From rest the source charges the magnet (time constant L / R_lead, about a second) through the
    contacts; the current settles at V0 / (R_lead + R_switch), less 1e-4 of it: the turns' own voltage at 50 A (the
    power law's, 5e-8 V) is seen by the lead and the dump across them. Every turn then carries the terminal
    current. When the switch opens the current goes on through the dump and falls from 50 to 7.5 A in two seconds,
    and what the dump and the contacts take in that time is the field energy that goes: measured 2.7e-5 apart at
    steps of 20 ms and 7e-6 at 10 ms (second order; the trapezoid books of the default scheme), asserted 5e-4.
    The lead, behind the open switch, takes nothing more: the step after a breakpoint books the network by the
    end-point rule (0.122.47; until then the trapezoid went across the switch: the lead's book counted half a step
    of its old power, 0.125 mJ, and the dump's missed half a step of its new one. In an implicit-Euler run the two
    books then agreed to 4e-4, by cancellation: Euler's trapezoid book is high by half a step over the time
    constant, 9e-3 here, and it is that with the fault removed)."""
    V0, R_lead, R_dump = 5e-4, 1e-5, 1e-5
    mag = Magnet(coils(), circuit=Network([Branch("magnet", "a", "0"), R("dump", "a", "0", R_dump), V("source", "s", "0", V0), R("lead", "s", "c", R_lead),
                                           Switch("switch", "c", "a", t_open=20.0, closed=True, r_on=1e-9, r_off=1e3)]))  # fmt: skip
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, mult=2)
    out = m.run_circuit(net, 22.0, dt0=0.01, dt_max=0.02, growth=1.2, breakpoints=[20.0], record=[20.0, 22.0])
    on, off = out
    I_on, I_off = (net.terminal_currents(r["z"])["magnet"] for r in out)
    assert I_on == pytest.approx(V0 / (R_lead + 1e-9), rel=5e-4) and on["I"] == pytest.approx(I_on, rel=5e-4)
    assert 0.0 < I_off < 0.2 * I_on and np.all(off["I"] > I_off)  # the turns lag the falling terminal current
    taken = sum(off["Enet"][k] - on["Enet"][k] for k in ("dump", "magnet: contacts"))
    assert abs(off["Enet"]["lead"] - on["Enet"]["lead"]) < 1e-9 * on["Enet"]["lead"]  # 1e-13 A in the lead after the switch
    assert taken == pytest.approx(on["W"] - off["W"], rel=5e-4) and off["Enet"]["dump"] - on["Enet"]["dump"] > 0.95 * taken
    # while the supply is on, the dump sees the magnet's voltage only as long as the current rises: about half the field energy (6.4 of 13.0 mJ), 1.4 % of what the lead takes
    assert on["Enet"]["dump"] == pytest.approx(0.5 * on["W"], rel=0.05) and on["Enet"]["dump"] < 0.02 * on["Enet"]["lead"]
    with pytest.raises(ValueError, match="no I_T"):
        mag.network(m, I_T=RAMP)
    with pytest.raises(ValueError, match="one ladder for each"):
        LadderNetwork(mag.circuit, dict(other=TurnLadder(m.nc, [0], 1.0)))
    with pytest.raises(ValueError, match="one ladder only"):
        LadderNetwork(Network([Branch("p", "a", "0"), Branch("q", "a", "0"), R("r", "a", "0", 1.0)]), dict(p=TurnLadder(3, [0, 1], 1.0), q=TurnLadder(3, [1, 2], 1.0)))
