"""``circuits.LadderNetwork`` (a network on coils with turn-to-turn contacts, 0.122.47) in the runs it was built for
and not run in: with a thermal model, and with an inductor, a capacitor or a diode in the network.

References: the ladder's own extraction (``TurnLadder.extract``, another code for the terminal's row); the same
circuit written out turn by turn as a plain ``circuits.Network`` (every turn a winding shunted by its contact
resistor: the tested ``NetworkRows``, which knows no ladder); the energy that the magnet, the inductor and the
capacitor hold, against what the books say was dissipated; an exponential and a straight line.

Two faults were found by these runs and are fixed with them (0.122.53): a run from rest whose network is not at rest
booked its first step from a network at rest, and a ladder network handed a magnet at current mistook that current
for the history of its own inductors and capacitors."""

import numpy as np
import pytest

from rebco_ai.circuits import C, Diode, L, Network, R, Switch, V
from rebco_ai.circuits import Winding as Branch
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, Turn
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcKim

W, PITCH, T0 = 4e-3, 0.15e-3, 20.0
COILS = dict(inner=(0.020, 4, 1e-8), outer=(0.030, 3, 4e-8))  # first radius (m), turns, contact (ohm m^2)
LAW = PowerLaw(KcKim(), n=25.0)
LAYUP = thermal.Layup([(20e-6, thermal.Copper(50.0)), (50e-6, thermal.Hastelloy())])
RAMP = lambda t: 50.0 * min(t, 1.0)
WARMING = lambda rho: lambda T: rho * (1.0 + 20.0 * (np.asarray(T, float) - T0))  # made up: three times the contact for a tenth of a kelvin


def pancake(name, contact="own", follows=False):
    r0, n, rho = COILS[name]
    env = CableEnvelope(W, 0.1e-3, 0.1e-3, 0.0, 25e-6)  # 25 um of insulation a side: the pitch
    contact = (WARMING(rho) if follows else rho) if contact == "own" else contact
    return CrossSection.symmetric([Turn(env, 0.2e-3, r0 + k * PITCH, 0.0) for k in range(n)], {0: 1.0}, {0: (1, 1)}, {0: Tape(LAW, LAYUP, width=W)},
                                  (1, 0), metric="axi", contact=contact)  # fmt: skip


def coils(outer="own", follows=False):
    return dict(inner=pancake("inner", follows=follows), outer=pancake("outer", outer, follows))


def charged(outer="own"):
    """The state after charging to 50 A on a supply and a second's hold, and the field energy of both pancakes."""
    m = Magnet(coils(outer)).model(ne=8, grade=0.5)
    m.run_circuit(Magnet(coils(outer)).network(m, I_T=RAMP, mult=2), 2.0, dt0=0.1, record=[2.0], scheme="euler")
    return {k: m.last[k] for k in ("x", "u", "I")}, 2 * m.energy_circuits(m.last["x"], m.last["I"])


@pytest.mark.parametrize("outer, follows", [("own", False), (None, False), ("own", True)])
def test_a_ladder_network_with_a_heat_model_is_the_ladders_extraction_and_keeps_the_energy(outer, follows):
    """A magnet of two pancakes at 50 A dumped on 0.2 milli-ohm, with the coils' heat model (Kapton between the
    turns): the contacts take 0.47 of what the dump takes (0.28 with the outer coil insulated) and warm the turns
    by 0.06 to 0.09 K. As the network "winding across a resistor" and as the ladder's own extraction the
    temperatures agree to 1.2e-11 of the rise (asserted 1e-8: the solves' round-off, two codes for one row), with
    the outer coil insulated and with contacts that follow the temperature as well (a made-up law that triples
    them in 0.1 K: the contacts end at 2.2 times their resistance, each at the mean temperature of its turn).
    The books, independent of both: what the dump took (``Enet``) and what the heat model holds (its enthalpy,
    twice: two pancakes) is the field energy that went, to 2.7e-5 with steps up to 5 ms, 5.8e-6 with 2.5 ms and
    1.1e-6 with 1.25 ms (outer coil insulated: 4.2e-5, 2.0e-5, 9.6e-6; asserted 2e-4); with the contacts that
    follow the temperature 4.9e-4, 2.0e-4, 6.6e-5 (asserted 1.5e-3). The heat model received the contacts' book
    (to 1e-15, asserted 1e-9: one book since 0.122.48)."""
    state, W0 = charged(outer)
    REE, kw = 2e-4, dict(t_start=2.0, dt0=2e-4, dt_max=5e-3, growth=1.2, record=[2.3])
    own = Magnet(coils(outer, follows))
    mo = own.model(ne=8, grade=0.5)
    lad = own.network(mo, I_T=RAMP, mult=2, **(dict(T0=T0) if follows else {}))
    lad.extract(REE)
    a = mo.run_circuit(lad, 2.3, state=dict(state, z=np.array([50.0])), thermal=own.heat(mo, T0, between=thermal.Kapton()), **kw)[-1]

    mag = Magnet(coils(outer, follows), circuit=Network([Branch("magnet", "a", "0"), R("dump", "a", "0", REE)]))
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, mult=2, **(dict(T0=T0) if follows else {}))
    th = mag.heat(m, T0, between=thermal.Kapton())
    b = m.run_circuit(net, 2.3, state=dict(state, z=net.z_of(I_T=dict(magnet=50.0), z=[-REE * 50.0])), thermal=th, **kw)[-1]
    rise = a["T"].max() - T0
    assert 0.05 < rise < 0.2 and np.abs(b["T"] - a["T"]).max() < 1e-8 * rise
    assert net.terminal_currents(b["z"])["magnet"] == pytest.approx(a["z"][0], rel=1e-8) and 0.2 < a["z"][0] < 2.0
    assert b["Enet"]["magnet: contacts"] > 0.25 * b["Enet"]["dump"]
    assert b["Enet"]["dump"] + 2 * th.heat.energy["stored"] == pytest.approx(W0 - b["W"], rel=1.5e-3 if follows else 2e-4)
    assert 2 * th.energy["network"] == pytest.approx(b["Enet"]["magnet: contacts"], rel=1e-9)
    if follows:
        lad_b = net["magnet"]
        np.testing.assert_allclose(lad_b.T_contact, [b["T"][m.esheet == c].mean() for c in lad_b.turns], rtol=1e-12)
        assert lad_b.R[0] > 2.0 * COILS["inner"][2] / (W * 2 * np.pi * COILS["inner"][0])


def written_out(ladder, outside):
    """The ladder's circuit as a plain network: every turn a winding shunted by its contact, the insulated circuits
    windings without one, all in series from "a" to ground, with ``outside`` across them."""
    chain = [(c, ladder.R[k]) for k, c in enumerate(ladder.turns)] + [(c, None) for c in ladder.series]
    els = []
    for j, (c, Rk) in enumerate(chain):
        n1, n2 = "a" if j == 0 else f"t{j}", "0" if j == len(chain) - 1 else f"t{j + 1}"
        els += [Branch(f"turn {c}", n1, n2)] + ([] if Rk is None else [R(f"contact {c}", n1, n2, Rk)])
    return Network(els + outside), {f"turn {c}": c for c, _ in chain}


def both(outer, outside, state, t0, t1, **kw):
    """The magnet (two pancakes, ``mult=2``) on the network ``outside(1)``, and one pancake written out turn by turn
    on ``outside(2)``, the same elements for half the voltage. Returns (the ladder network, its records, its
    trace, the other's records)."""
    mag = Magnet(coils(outer), circuit=Network([Branch("magnet", "a", "0"), *outside(1)]))
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, mult=2)
    a = m.run_circuit(net, t1, t_start=t0, state=None if state is None else dict(state, z=net.z_of(I_T=dict(magnet=50.0))), **kw)
    m2 = Magnet(coils(outer)).model(ne=8, grade=0.5)
    plain, circuits = written_out(net["magnet"], outside(2))
    b = m2.run_circuit(plain.rows_for(circuits, m2.nc, 1), t1, t_start=t0, state=None if state is None else dict(state), **kw)
    return net, a, m.trace, b


def contacts_twice(rec):
    return 2 * sum(v for k, v in rec["Enet"].items() if k.startswith("contact"))


@pytest.mark.parametrize("outer", ["own", None])
def test_an_inductor_in_series_with_a_magnet_of_ladder_coils(outer):
    """A magnet at 50 A (10.4 uH) discharged through a choke of 20 uH that carries the same 50 A (``L(i0=)``) into
    2e-5 ohm. Against the circuit written out turn by turn: the turns' currents to 8e-16 of 50 A (asserted 1e-9),
    the contacts' and the dump's energy to 2e-15. The terminal current after two seconds is 50 exp(-R t / (L + L
    choke)) to 1.7e-3 (1.2e-3 with the outer coil insulated; asserted 5e-3: the turns lag by what passes their
    contacts, and L is the field energy at a uniform 50 A). What the dump and the contacts took is the energy the
    magnet and the choke lost: 9.1e-5 apart at steps of 20 ms, 2.0e-5 at 10 ms (second order; asserted 3e-4).
    Until 0.122.53 this run was wrong: the magnet's state comes without the network's unknowns
    (``z_of(I_T=...)``), the terminal current in z made the time loop take that z for a history, and the second
    step combined the choke's current with zero instead of its 50 A: 20.8 A instead of 13.4 after two seconds at
    steps of 20 ms, 17.9 A at 10 ms."""
    Lc, Rd = 2e-5, 2e-5
    state, W0 = charged(outer)
    outside = lambda n: [L("choke", "b", "a", Lc / n, i0=50.0), R("dump", "b", "0", Rd / n)]  # the choke's current runs into the winding's first node
    net, a, _, b = both(outer, outside, state, 2.0, 4.0, dt0=0.01, dt_max=0.02, record=[3.0, 4.0])
    for ra, rb in zip(a, b, strict=True):
        np.testing.assert_allclose(ra["I"], rb["I"], rtol=1e-9)
    end, I_T = a[-1], net.terminal_currents(a[-1]["z"])["magnet"]
    i_choke = end["z"][len(net.net.nodes)]
    assert i_choke == pytest.approx(I_T, rel=1e-12) and I_T == pytest.approx(50.0 * np.exp(-Rd * 2.0 / (2 * W0 / 50.0**2 + Lc)), rel=5e-3)
    assert end["Enet"]["magnet: contacts"] == pytest.approx(contacts_twice(b[-1]), rel=1e-9) and end["Enet"]["dump"] == pytest.approx(2 * b[-1]["Enet"]["dump"], rel=1e-9)
    lost = W0 + 0.5 * Lc * 50.0**2 - end["W"] - 0.5 * Lc * i_choke**2
    assert sum(end["Enet"].values()) == pytest.approx(lost, rel=3e-4) and end["Enet"]["magnet: contacts"] > 3e-3 * lost


@pytest.mark.parametrize("outer", ["own", None])
def test_a_charged_capacitor_across_a_magnet_of_ladder_coils(outer):
    """A capacitor of 25 F at 10 mV (1.25 mJ) closed on the magnet at rest. With a contact on every turn the
    contacts pass part of the current by the turns (which reach 8.9 A) and the capacitor's voltage crosses zero
    three times in 0.2 s; with the outer coil insulated all current has to go through its turns (17.5 A) and it
    crosses five times. Against the circuit written out turn by turn: the turns' currents to 5e-14 A (asserted
    1e-9 of the largest). After 0.2 s nothing is left in the capacitor or the field (1.2e-9 and 1.7e-6 of the
    start, asserted 1e-5), and the contacts' book holds what the capacitor held: short by 1.0e-3 at steps of
    0.5 ms (4.1e-3 at 1 ms, 2.4e-4 at 0.25 ms: second order; asserted 2e-3), with the outer coil insulated by
    4.8e-3 (1.9e-2, 1.2e-3; asserted 8e-3).
    Until 0.122.53 the book of a run from rest started its first trapezoid from a network at rest, though the
    capacitor drives 21 A through the contacts from the first instant: with a contact on every turn 4.0 % of the
    energy was missing at these steps, 7.5 % at 1 ms, 2.0 % at 0.25 ms: first order."""
    Cv, V0 = 25.0, 0.01
    outside = lambda n: [C("cap", "a", "0", n * Cv, v0=V0 / n)]
    _, a, trace, b = both(outer, outside, None, 0.0, 0.2, dt0=5e-4, dt_max=5e-4, record=[0.01, 0.2])
    for ra, rb in zip(a, b, strict=True):
        assert np.abs(ra["I"] - rb["I"]).max() < 1e-9 * np.abs(a[0]["I"]).max()
    assert np.abs(a[0]["I"]).max() > 1.0 and a[0]["Enet"]["magnet: contacts"] == pytest.approx(contacts_twice(b[0]), rel=1e-9)
    end, held = a[-1], 0.5 * Cv * V0**2
    assert end["W"] + 0.5 * Cv * end["z"][0] ** 2 < 1e-5 * held
    assert end["Enet"]["magnet: contacts"] == pytest.approx(held, rel=2e-3 if outer == "own" else 8e-3)
    v = np.array([z[0] for z in trace["z"]])
    assert np.count_nonzero(v[1:-1] * v[2:] < 0.0) == (3 if outer == "own" else 5)


@pytest.mark.parametrize("outer", ["own", None])
def test_a_crowbar_diode_across_a_magnet_of_ladder_coils(outer):
    """A magnet held at 50 A by a source behind a lead and a switch, with a diode across it (threshold 0.2 mV,
    0.1 micro-ohm) that blocks while the supply is on: 3e-8 V across it then, and 1e-22 of the lead's energy in
    it. The switch opens at 2.1 s and the current turns into the diode. Against the circuit written out turn by
    turn, with the diode, the source, the lead and the switch at half their values: the turns' currents to 1e-15
    (asserted 1e-9). After the switch the diode holds its threshold across the magnet, so the current falls on a
    straight line, from 39.7 A at 2.6 s to 29.9 A at 3.1 s: the rate between the two is -(vf + r_on I) / L to
    3.1e-4 (2.0e-4 with the outer coil insulated; asserted 2e-3, L the field energy at a uniform 50 A), and what
    the diode and the contacts take is the field energy that goes, to 2.5e-5 at steps of 10 ms and 6.5e-6 at 5 ms
    (3.1e-5 and 9.1e-6; asserted 2e-4). The diode takes 0.988 of it."""
    vf, r_on, V0, R_lead = 2e-4, 1e-7, 5e-4, 1e-5
    state, W0 = charged(outer)
    outside = lambda n: [Diode("crowbar", "0", "a", vf=vf / n, r_on=r_on / n), V("source", "s", "0", V0 / n), R("lead", "s", "c", R_lead / n),
                         Switch("switch", "c", "a", t_open=2.1, closed=True, r_on=1e-9 / n, r_off=1e3 / n)]  # fmt: skip
    rec = [2.1, 2.6, 3.1]
    net, a, _, b = both(outer, outside, state, 2.0, 3.1, dt0=0.01, dt_max=0.01, breakpoints=[2.1], record=rec)
    for ra, rb in zip(a, b, strict=True):
        np.testing.assert_allclose(ra["I"], rb["I"], rtol=1e-9)
    on, mid, end = a
    assert on["Enet"]["crowbar"] < 1e-9 * on["Enet"]["lead"] and net.terminal_currents(on["z"])["magnet"] == pytest.approx(50.0, rel=1e-3)
    I_mid, I_end = (net.terminal_currents(r["z"])["magnet"] for r in (mid, end))
    assert 25.0 < I_end < I_mid < 45.0
    assert (I_end - I_mid) / 0.5 == pytest.approx(-(vf + r_on * 0.5 * (I_mid + I_end)) / (2 * W0 / 50.0**2), rel=2e-3)
    taken = {k: end["Enet"][k] - on["Enet"][k] for k in end["Enet"]}
    assert sum(taken.values()) == pytest.approx(on["W"] - end["W"], rel=2e-4) and taken["crowbar"] > 0.95 * sum(taken.values()) and taken["lead"] < 1e-9 * taken["crowbar"]
    assert end["Enet"]["crowbar"] == pytest.approx(2 * b[-1]["Enet"]["crowbar"], rel=1e-9)
