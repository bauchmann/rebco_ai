"""Two pieces of ``coils`` that were built and tested for their structure only, run here:

- an insulated coil beside a coil with turn-to-turn contacts in one ``Magnet`` IN THE PLANE (0.122.47 ran it in r-z):
  the turns' lengths are given there (``turn_length``) and enter the voltages as the groups' ``ell``;
- heat across the narrow edges of turns with an edge LAYER in r-z (``CrossSection.heat(edges=)``; run in the plane):
  the layer's element carries the edge's circumference in its conductance and in its heat capacity.

References: the model and the rows written out by hand; an insulated magnet with ``model(length=)`` on the same
network (another route to the same lengths); the supply's work at the terminal against the field energy and the
contacts' loss; the temperature two rings settle at, from their capacities by hand."""

import numpy as np
import pytest

from rebco_ai.circuits import LadderNetwork, Network, R, TurnLadder, V
from rebco_ai.circuits import Winding as Branch
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, Turn
from rebco_ai.conductors.sheet import OhmicT, PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.quench.sheets2d import Conduction
from rebco_ai.thermal import Block, HeatModel, mesh

W, PITCH, RHO = 4e-3, 0.15e-3, 1e-8
X_IN, X_OUT, N_IN, N_OUT = 0.020, 0.030, 4, 3
LAW = PowerLaw(KcKim(), n=25.0)
RAMP = lambda t: 50.0 * min(t, 1.0)


def leg(x0, n, contact, length):
    """The leg at x > 0, y > 0 of a pair of racetracks in the plane: upright tapes side by side. The return leg
    (x < 0, the current reversed) and the second racetrack (y < 0) are images; a turn's length is both its legs."""
    env = CableEnvelope(W, 0.1e-3, 0.1e-3)
    return CrossSection.symmetric([Turn(env, x0 + k * PITCH, 0.2e-3, 0.5 * np.pi) for k in range(n)], {0: 1.0}, {0: (1, 1)}, {0: Tape(LAW, width=W)},
                                  (-1, 1), contact=contact, turn_length=length)  # fmt: skip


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


def test_in_the_plane_an_insulated_coil_in_series_with_a_ladder_is_the_model_by_hand():
    """Turns of 0.5 m with contacts and an insulated coil of 0.7 m a turn, ramped to 50 A in a second and held for
    one: the magnet's model and ladder against sheets, groups (with their ``ell``), images and rows written out.
    The same matrices and the same rows, so the runs are equal to the last bit. The insulated coil carries the
    terminal current (exactly here; asserted 1e-8), the turns with a contact lag it at 46.7 A."""
    mag = Magnet(dict(inner=leg(X_IN, N_IN, RHO, 0.5), outer=leg(X_OUT, N_OUT, None, 0.7)))
    m = mag.model(ne=8, grade=0.5)
    net = mag.network(m, I_T=RAMP, mult=2)
    assert isinstance(net, TurnLadder) and net.turns == [0, 1, 2, 3] and net.series == [4]
    xs = np.r_[X_IN + np.arange(N_IN) * PITCH, X_OUT + np.arange(N_OUT) * PITCH]
    hand = Model2D([Sheet((x, 0.2e-3), (x, 0.2e-3 + W), LAW, group=j, ne=8, grade=0.5) for j, x in enumerate(xs)],
                   [dict(circuit=min(j, N_IN), weight=1.0, ell=0.5 if j < N_IN else 0.7) for j in range(len(xs))],
                   images=log2d.Images(((1, 1, 1.0), (1, -1, 1.0), (-1, 1, -1.0), (-1, -1, -1.0))))  # fmt: skip
    np.testing.assert_array_equal(m.M, hand.M)
    charge = lambda model, rows: model.run_circuit(rows, 2.0, dt0=0.02, dt_max=0.05, breakpoints=[1.0], record=[2.0])[-1]
    a, b = charge(m, net), charge(hand, _Rows(np.full(N_IN, RHO / (W * 0.5)), RAMP))
    np.testing.assert_array_equal(a["I"], b["I"])
    np.testing.assert_array_equal(a["x"], b["x"])
    assert a["W"] == b["W"] and a["Qtr"] == b["Qtr"]
    assert a["I"][4] == pytest.approx(50.0, rel=1e-8) and np.all(a["I"][:4] < 47.0) and np.all(a["I"][:4] > 46.0)


@pytest.mark.parametrize("outer", [None, 1.0])
def test_in_the_plane_contacts_that_do_not_conduct_are_the_insulated_magnet_with_its_length(outer):
    """Two routes to the turns' lengths. Coils whose contacts do not conduct (1 ohm m^2 on the inner coil; the outer
    insulated, or the same contact), every turn 0.6 m, as a ladder network with ``mult=2``; and the insulated
    magnet with ``model(length=0.3)``: one circuit, the quarter with all four images' length. Both on a source of
    5 mV behind 0.1 milli-ohm, which charges the 54.3 uH towards 50 A with a time constant of 0.54 s. After 0.3 and
    1 s (21.2 and 42.1 A) the currents agree to 1.7e-8, the field energy to 2.6e-8 and the lead's energy to 5.4e-8
    (asserted 1e-6: a contact of 4e2 ohm a turn still passes a little), and the sheet loss to 4.8e-7 (asserted
    1e-4; it is 4e-26 J). The current at 0.3 s is V0 / R (1 - exp(-R t / L)) with L from the field energy at
    the end, to 3.9e-5 (asserted 1e-3)."""
    V0, R_lead = 5e-3, 1e-4
    circuit = lambda: Network([Branch("magnet", "a", "0"), V("source", "s", "0", V0), R("lead", "s", "a", R_lead)])
    kw = dict(dt0=2e-3, dt_max=0.01, record=[0.3, 1.0])
    ins = Magnet(dict(inner=leg(X_IN, N_IN, None, 0.6), outer=leg(X_OUT, N_OUT, None, 0.6)), circuit=circuit())
    mi = ins.model(ne=8, grade=0.5, length=0.3)
    a = mi.run_circuit(ins.network(mi), 1.0, **kw)
    lim = Magnet(dict(inner=leg(X_IN, N_IN, 1.0, 0.6), outer=leg(X_OUT, N_OUT, outer, 0.6)), circuit=circuit())
    ml = lim.model(ne=8, grade=0.5)
    net = lim.network(ml, mult=2)
    assert isinstance(net, LadderNetwork) and mi.nc == 1 and ml.nc == (5 if outer is None else 7)
    b = ml.run_circuit(net, 1.0, **kw)
    for ra, rb in zip(a, b, strict=True):
        assert net.terminal_currents(rb["z"])["magnet"] == pytest.approx(ra["I"][0], rel=1e-6)
        np.testing.assert_allclose(rb["I"], ra["I"][0], rtol=1e-6)
        assert rb["W"] == pytest.approx(ra["W"], rel=1e-6) and rb["Enet"]["lead"] == pytest.approx(ra["Enet"]["lead"], rel=1e-6)
        assert rb["Qtr"] == pytest.approx(ra["Qtr"], rel=1e-4)
    L_magnet = 2 * a[-1]["W"] / a[-1]["I"][0] ** 2
    assert L_magnet == pytest.approx(54.2e-6, rel=5e-3) and 40.0 < a[-1]["I"][0] < 45.0
    assert a[0]["I"][0] == pytest.approx(V0 / R_lead * (1.0 - np.exp(-R_lead * 0.3 / L_magnet)), rel=1e-3)


def test_in_the_plane_the_supplys_work_is_the_field_energy_and_the_contacts_loss():
    """The magnet of the first test with every turn 0.6 m long, charged to 50 A and held (the turns with contacts
    reach 42 A), then switched onto a dump of 20 micro-ohm for a second.
    Charging: the terminal's voltage times its current, summed by the trapezoid over the steps (the trace's ``U``
    and ``IT``; the step after the ramp's corner from its end), is the field energy plus what the contacts took:
    1.2e-5 apart at steps up to 50 ms, 1.3e-5 at 25 ms, 4.9e-6 at 12.5 ms (asserted 2e-4).
    The dump, in which the terminal current falls to 27.4 A: what it and the contacts take is the field energy
    that goes, to 2.0e-3 at 50 ms, 5.8e-4 at 25 ms (the steps here) and 1.5e-4 at 12.5 ms (second order; asserted
    1.5e-3).
    The lengths have to be alike for this. With 0.5 m and 0.7 m (the first test's coils) the same books stay open
    by +3.0 % in the charge and -3.0 % in the dump at all three steps, and by 0.9 % with 0.60 and 0.66 m: the
    voltage a turn sees from another is the flux
    per metre times its OWN length, so two coils of different lengths have two mutual inductances, and the lumped
    model has no field energy that both agree on. A property of lumping lengths on a cross-section, not of the
    ladder; in r-z the turns have their lengths and the books close."""

    def run(lengths, dt_max=0.025):
        mag = Magnet(dict(inner=leg(X_IN, N_IN, RHO, lengths[0]), outer=leg(X_OUT, N_OUT, None, lengths[1])))
        m = mag.model(ne=8, grade=0.5)
        net = mag.network(m, I_T=RAMP, mult=2)

        def switch(state):
            net.extract(R_ee=2e-5)
            return np.array([50.0])

        at, end = m.run_circuit(net, 3.0, dt0=0.4 * dt_max, dt_max=dt_max, breakpoints=[1.0], events={2.0: switch}, record=[2.0, 3.0])
        t, P = np.array(m.trace["t"]), np.array(m.trace["IT"]) * np.array(m.trace["U"])
        k, n = int(np.argmin(np.abs(t - 1.0))), int(np.argmin(np.abs(t - 2.0)))
        work = np.sum(0.5 * (P[1 : n + 1] + P[:n]) * np.diff(t[: n + 1])) - 0.5 * (t[k + 1] - t[k]) * (P[k] - P[k + 1])
        return work, at, end

    work, at, end = run((0.6, 0.6))
    assert 41.0 < at["I"][0] < 43.0 and at["I"][4] == pytest.approx(50.0, rel=1e-8) and at["Qtr"] < 1e-12 * at["W"]
    assert work == pytest.approx(at["W"] + at["Enet"]["contacts"], rel=2e-4) and at["Enet"]["contacts"] > 0.3 * at["W"]
    taken = sum(end["Enet"][k] - at["Enet"][k] for k in ("contacts", "ee"))
    assert taken == pytest.approx(at["W"] - end["W"], rel=1.5e-3) and end["z"][0] < 0.8 * 50.0 and end["I"][4] == pytest.approx(end["z"][0], rel=1e-8)
    work, at, _ = run((0.5, 0.7))
    assert work / (at["W"] + at["Enet"]["contacts"]) - 1.0 == pytest.approx(0.030, abs=0.003)  # no energy that both coils agree on


# -- heat across narrow edges with a layer, in r-z

T0, GAP, TCU = 20.0, 100e-6, 20e-6
CU = thermal.Copper(50.0)
OHMIC = OhmicT.copper(TCU, 50.0, T0)
ALONG = dict(z=(0.0, lambda j, r0: (j * (W + GAP), r0)), r=(0.5 * np.pi, lambda j, r0: (0.0, r0 + j * (W + GAP))))  # a turn's x is z, its y is r


@pytest.mark.parametrize("along", ["z", "r"])
def test_two_rings_edge_to_edge_settle_at_the_mean_of_their_capacities_in_r_z(along):
    """Two rings at 30 K and 20 K, the second twice as thick, edge to edge across a layer whose capacity per volume
    makes it as heavy as the thin tape, left alone (constant properties): they settle at the mean weighted by each
    ring's capacity plus half the layer's, every capacity with its circumference.
    Along z (one radius, 10 mm): 23.750 K as in the plane, the circumference cancels. Along r (the tapes' width
    radial: 10 to 14 mm and 14.1 to 18.1 mm) the outer ring is longer: 23.2646 K with the layer, 22.7149 K with a
    conductance alone, where the plane gives 23.750 and 23.333. Measured 1.4e-7 K from these (the spread left after
    50 time constants is 1e-6 K; asserted 1e-5). The heat model's volume is the three bodies' to 1e-15.
    The layer has the circumference of the EDGE it starts from (r = 14 mm), not of its middle (14.05 mm): its
    capacity is low by gap / 2r, 3.6e-3 here, which would move the end by 1.5e-3 K."""
    k, cv, t, r0 = 400.0, 1e3, 50e-6, 0.01
    cu, heavy = thermal.Const(k=k, cv=cv), thermal.Const(k=1.0, cv=cv * W / GAP)
    angle, place = ALONG[along]
    env1, env2 = CableEnvelope(W, t, t, 0.5 * GAP, 0.0), CableEnvelope(W, 2 * t, 2 * t, 0.5 * GAP, 0.0)
    cs = CrossSection([Turn(env1, *place(0, r0), angle, 1), Turn(env2, *place(1, r0), angle, 2)], 2, {1: 1.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: OHMIC, 2: OHMIC}, metric="axi")
    r1, r2, r_edge = (r0, r0, r0) if along == "z" else (r0 + 0.5 * W, r0 + 1.5 * W + GAP, r0 + W)
    C1, C2 = cv * t * W * r1, cv * 2 * t * W * r2  # per 2 pi
    for spec, CL in ((heavy, heavy.cv(T0) * GAP * t * r_edge), (dict(h=1.0 / GAP, gap=GAP), 0.0)):
        m = cs.model(ne=4)
        heat = cs.heat(m, T0, edges=spec, shells={1: (cu, t), 2: (cu, 2 * t)}).heat
        tau = cv * W * t / (1.0 * t / GAP)
        T = heat.run(np.where(np.arange(len(heat.p)) < 5, 30.0, 20.0), 50 * tau, tau / 50, dT_max=1e9)
        assert np.ptp(T) < 1e-5
        assert T.mean() == pytest.approx(((C1 + 0.5 * CL) * 30.0 + (C2 + 0.5 * CL) * 20.0) / (C1 + C2 + CL), abs=1e-5)
        assert heat.volume() == pytest.approx(2 * np.pi * (t * W * r1 + 2 * t * W * r2 + (GAP * t * r_edge if CL else 0.0)), rel=1e-12)
    if along == "r":
        assert T.mean() == pytest.approx(22.7149, abs=1e-4) and abs(T.mean() - (20.0 + 10.0 / 3.0)) > 0.5  # not the plane's


@pytest.mark.parametrize("along", ["z", "r"])
def test_a_ring_that_carries_current_warms_its_neighbour_through_the_edge_layer_in_r_z(along):
    """Two copper rings at 30 mm edge to edge across 0.1 mm of Kapton, 60 A in the first for 50 ms: it warms by
    35.6 K, and the second by 2.25 K at the edge it shares (along r: 2.13 K), which stays cold (2e-12 K) without
    ``edges``. Against the field model and the heat model built by hand, the layer one element between the two end
    nodes: along z the same element, 5e-15 of the rise (asserted 1e-10); along r the element by hand lies between
    the radii of its two nodes and the coil's at the edge it starts from (volumes 1.5e-3 apart, gap / 2r):
    7.1e-5 of the rise, 2.5 mK (asserted 2e-4). The books: the heat model, layer included, holds what the field
    model dissipated (trapezoid book, the default scheme) to 1e-13 (asserted 1e-9)."""
    r0, ne, t_end, dt = 0.03, 6, 0.05, 5e-4
    kap = thermal.Kapton()
    angle, place = ALONG[along]
    ends = lambda j: (place(j, r0), tuple(np.add(place(j, r0), (W, 0.0) if along == "z" else (0.0, W))))
    run = lambda m, th: m.run(lambda t: np.array([60.0]), t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th)[-1]
    hand = Model2D([Sheet(*ends(0), OHMIC, group=0, ne=ne), Sheet(*ends(1), OHMIC, group=1, ne=ne)], [dict(circuit=0, weight=1.0), dict(circuit=0, weight=0.0)], metric="axi")
    pa, ea = mesh.line(*ends(0), ne)
    pb, eb = mesh.line(*ends(1), ne)
    p, eb = np.vstack([pa, pb]), eb + len(pa)
    b0, b1 = Block(ea, CU, weight=TCU, axisym=True), Block(eb, CU, weight=TCU, axisym=True)
    layer = Block(np.array([[ne, ne + 1]]), kap, weight=TCU, axisym=True)  # the nodes are GAP apart: the element is the layer
    ref = run(hand, Conduction(hand, HeatModel(p, [b0, b1, layer]), {0: b0, 1: b1}, T0, dT_max=50.0))

    env = CableEnvelope(W, TCU, TCU, 0.5 * GAP, 0.0)
    cs = CrossSection([Turn(env, *place(0, r0), angle, 1), Turn(env, *place(1, r0), angle, 2)], 2, {1: 60.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: OHMIC, 2: OHMIC}, metric="axi")
    m = cs.model(ne=ne)
    th = cs.heat(m, T0, edges=kap, shells={1: (CU, TCU), 2: (CU, TCU)}, dT_max=50.0)
    out = run(m, th)
    rise, warm = out["T"].max() - T0, out["T"][m.esheet == 1] - T0
    assert 20.0 < rise < 50.0 and 1.5 < warm.max() < 3.0 and warm[0] == warm.max()
    assert np.abs(out["T"] - ref["T"]).max() < (1e-10 if along == "z" else 2e-4) * rise
    r_edge = r0 if along == "z" else r0 + W
    assert th.heat.blocks[-1].name == "edges" and th.heat.blocks[-1].vol.tolist() == pytest.approx([2 * np.pi * r_edge * GAP * TCU], rel=1e-12)
    assert layer.vol[0] == pytest.approx(2 * np.pi * (r_edge + (0.0 if along == "z" else 0.5 * GAP)) * GAP * TCU, rel=1e-12)
    assert th.heat.energy["stored"] == pytest.approx(th.heat.energy["source"], rel=1e-9) and out["Qtr"] == pytest.approx(th.heat.energy["stored"], rel=1e-9)
    m0 = cs.model(ne=ne)
    cold = run(m0, cs.heat(m0, T0, shells={1: (CU, TCU), 2: (CU, TCU)}, dT_max=50.0))
    assert np.abs(cold["T"][m0.esheet == 1] - T0).max() < 1e-4 * warm.max()
