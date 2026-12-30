"""Quench of a coil of cables in the cross-section (``quench.strands``): the conductor's law, a cable's hot spot
against the MIITs integral, and the energy of a coil that quenches on its crowbar."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.circuits import Network, R, Winding
from rebco_ai.io.roxie import read_coil
from rebco_ai.materials import cryo
from rebco_ai.quench.strands import CableLaw, StrandQuench, current_sharing, miits, named_sources
from rebco_ai.thermal.fem import Block, HeatModel

DATA = Path(__file__).parent / "data" / "roxie"
A_CU = 15e-6


def test_current_sharing_laws():
    """The sharp law: no field below Ic, the matrix's resistance for the excess. The power law tends to it for a large
    exponent, is below it everywhere above Ic (the superconductor carries more than Ic there), and its slope is the
    derivative of its field (1e-5, central difference)."""
    rho, I = 3e-10, np.array([500.0, 999.0, 1500.0, 4000.0])
    E0, dE0 = current_sharing(I, 1000.0, rho, A_CU)
    assert np.all(E0[:2] == 0) and np.allclose(E0[2:], rho / A_CU * np.array([500.0, 3000.0])) and np.allclose(dE0, [0, 0, rho / A_CU, rho / A_CU])
    E, dE = current_sharing(I, 1000.0, rho, A_CU, n=40)
    assert np.all(E[2:] < E0[2:]) and E[0] < 1e-12  # at 1.5 Ic the superconductor still carries 1.18 Ic for n = 40
    assert np.all(current_sharing(I, 1000.0, rho, A_CU, n=2000)[0][2:] > 0.98 * E0[2:])
    h = 1e-3
    fd = (current_sharing(I + h, 1000.0, rho, A_CU, n=40)[0] - current_sharing(I - h, 1000.0, rho, A_CU, n=40)[0]) / (2 * h)
    assert np.abs(dE[1:] - fd[1:]).max() < 1e-5 * fd[1:].max()
    assert current_sharing(2000.0, 0.0, rho, A_CU, n=40)[0] == rho / A_CU * 2000.0  # no superconductor left: the matrix alone


def test_hot_spot_of_one_cable_against_the_miits_integral():
    """One adiabatic cable (``CableLaw`` on the heat model) at a constant 12 kA above its critical temperature: the time
    to reach a temperature is the integral of C(T) A_cu / rho(T) dT over I^2 (the MIITs). From 10 to 300 K in 300
    second-order steps the temperature is within 0.2 % of the one the quadrature of the same fits gives for that time,
    while the heat capacity rises a thousandfold on the way."""
    cu, rho, sc = cryo.fit("copper", "cv"), cryo.fit("copper", "rho"), cryo.fit("nbti", "cv")
    a_sc, rrr, B, I, area = 9e-6, 150.0, 5.0, 12000.0, 30e-6
    law = CableLaw([(cu, A_CU / area), (lambda T: sc(T, 0.0, superconducting=False), a_sc / area)], A_CU / area, cryo.fit("copper", "k"), rrr)
    w = np.sqrt(area)
    model = HeatModel(np.array([[0, 0], [w, 0], [w, w], [0, w]], float), [Block(np.array([[0, 1, 2], [0, 2, 3]]), law)])
    Tq = np.geomspace(10.0, 320.0, 20001)
    f = (A_CU * cu(Tq) + a_sc * sc(Tq, 0.0, superconducting=False)) * A_CU / rho(Tq, rrr, B) / I**2
    tq = np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(Tq))]
    t_end = float(np.interp(300.0, Tq, tq))
    assert 0.05 < t_end < 2.0  # tenths of a second for an LHC-like cable at 12 kA
    share = np.array([2, 1, 2, 1]) / 6.0  # of the cable's volume per node: a third of each triangle it is a corner of
    heat = lambda T: (share * rho(share @ T, rrr, B) / A_CU * I**2, np.zeros(4))
    T, hist = np.full(4, 10.0), None
    for _ in range(300):
        Tn, info = model.step(T, t_end / 300, qfun=heat, prev=hist)
        assert info["ok"]
        hist, T = (T, t_end / 300), Tn
    assert np.ptp(T) < 1e-6 * T.mean() and abs(T.mean() / 300.0 - 1) < 2e-3
    # the same integral as a curve: the MIITs to 300 K are I^2 times that time
    assert abs(miits(A_CU, a_sc, B, np.array([10.0, 300.0]), rrr)[1] / (I**2 * t_end) - 1) < 1e-3


def test_a_coil_that_quenches_on_its_crowbar():
    """The invented coil at 8 kA, every cable normal at the start, short-circuited: the current dies in its own
    resistance within a second and the field's energy becomes heat. The cables are blocks of the heat model with the
    polyimide between turns resolved through its thickness. At the end the field's energy at the start is found in the
    cables' and the insulation's enthalpy, the crowbar and what the field still holds: to 1 % with 120 steps (0.4 %
    measured), and more than eight times closer than with 30 (both steps are second order: 7.4 % there)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    I0, length = 8000.0, 1.0
    sd0 = coil.dynamics(Network([Winding("magnet", "a", "0", I0), R("crowbar", "0", "a", 1e-5)]), length=length, strands=(1, 6))
    own = StrandQuench(sd0, n_layer=3, sources={})  # the package's copper, asked for
    assert own.rho is cryo.fit("copper", "rho") is not cryo.rho_cu_nist and own.strands[0]._fit("copper", "k") is cryo.k_cu_closed

    def run(n):
        sd = coil.dynamics(Network([Winding("magnet", "a", "0", I0), R("crowbar", "0", "a", 1e-5)]), length=length, strands=(1, 6))
        q = StrandQuench(sd, n_layer=3)
        # a coil from a ROXIE file is computed with ROXIE's copper unless the caller names another (0.122.31)
        assert q.sources == cryo.COPPER_ROXIE and q.rho is cryo.rho_cu_nist and q.strands[0]._fit("copper", "k") is cryo.k_cu_nist
        out = q.run(np.r_[0, np.geomspace(1e-4, 0.6, n)], hot={k: 15.0 for k in range(q.nc)})
        W = lambda o: 0.5 * length * float(o["Iw"] @ sd.linkage(o))
        s = out[-1]
        return q, out, (W(s) + s["H"] + s["circuit"]["energy"]["crowbar"]) / W(out[0]) - 1

    q, out, err = run(120)
    assert [f.name for f in q.interfaces] == ["turn to turn, CONA"] and q.heat.N > 4 * q.nc  # the layer has nodes of its own
    I = np.array([o["Iw"][0] for o in out])
    T = np.array([o["T_max"] for o in out])
    assert np.all(np.diff(I) < 0) and I[-1] < 0.05 * I0 and np.all(np.diff(T[:60]) > 0) and 40.0 < T[-1] < 90.0
    assert out[-1]["R_quench"][0] > 2 * out[0]["R_quench"][0] > 0  # the copper warms
    assert abs(err) < 0.01
    assert abs(run(30)[2]) > 8 * abs(err)


def test_a_quench_heater_does_not_heat_before_it_fires():
    """A heater fired at 50 ms, with a step of 20 ms that ENDS at the firing time (the documentation says to put the
    firing time among the times stepped to). At the firing time nothing has been heated and nothing booked; at the
    end the enthalpy is the pulse's energy to 1.3 % (the 60 steps' own error, 2 % asked) whatever the step before.
    Until 0.122.50 the heater was at full power AT its firing time and the heat step takes its source at the step's
    end, so that step was heated for its whole length: 90 J/m in the coil at the firing time and 38 % too much at
    the end (13 % with a step of 5 ms, 2.6 % with 0.5 ms)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    sd = coil.dynamics(Network([Winding("magnet", "a", "0", 0.0), R("crowbar", "0", "a", 1e-5)]), length=1.0, strands=(1, 6))
    q = StrandQuench(sd, n_value=30, heaters=[dict(turns=[2, 3, 4, 5, 6], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.05)])
    assert q.heater_power(0.05)[0] == 0.0 and q.heater_power(0.05, after=True)[0] == 7e5 and q.heater_power(0.04)[0] == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = q.run(np.r_[0.0, 0.03, 0.05, 0.05 + np.geomspace(1e-4, 0.3, 60)])
    pulse = q.nim * q.heaters[0]["width"] * 7e5 * 0.0385 * (1 - np.exp(-0.3 / 0.0385))
    fired = out[2]
    assert fired["t"] == 0.05 and abs(fired["H"]) < 1e-9 * pulse and fired["E_heaters"] == 0.0
    assert abs(out[-1]["H"] / pulse - 1) < 2e-2 and abs(out[-1]["E_heaters"] / pulse - 1) < 1e-2


def test_quench_heaters():
    """A steel strip behind an insulation sheet on the outer face of five cables, fired with ROXIE's pulse
    (7e5 W/m^2, 38.5 ms). Without current the pulse's energy is all found as enthalpy of strip, sheet and coil (2 % with these 60 steps, 0.6 % with 80),
    the strip is far warmer than the cables under it and those warmer than their uncovered neighbours. With 9 kA the
    covered cables quench; with the sheet twice as thick they quench later (the delay is the heat's way through it).
    The quench's onset goes through the heat step's sub-steps (ALGORITHMS dup. 33)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    cov = [2, 3, 4, 5, 6]

    def model(I0, ins):
        sd = coil.dynamics(Network([Winding("magnet", "a", "0", I0), R("crowbar", "0", "a", 1e-5)]), length=1.0, strands=(1, 6))
        return StrandQuench(sd, n_value=30, heaters=[dict(turns=cov, face="outer", insulation=ins, P0=7e5, tau=0.0385, t_fire=0.0)])

    q = model(0.0, 0.2e-3)
    assert "heater to coil" in [f.name for f in q.interfaces]
    out = q.run(np.r_[0, np.geomspace(1e-4, 0.3, 60)])
    s = out[-1]
    assert abs(s["H"] / s["E_heaters"] - 1) < 2e-2 and abs(s["E_heaters"] / (q.nim * q.heaters[0]["width"] * 7e5 * 0.0385 * (1 - np.exp(-0.3 / 0.0385))) - 1) < 1e-2
    assert max(o["T_heaters"][0] for o in out) > 100.0 and s["T"][4] > s["T"][0] > s["T"][20] and abs(s["T"][20] - q.T0) < 1e-3
    delay = []
    for ins in (0.2e-3, 0.4e-3):
        q = model(9000.0, ins)
        out = q.run(np.r_[0, np.geomspace(1e-4, 0.05, 20)])  # to 50 ms: the 0.4 mm sheet takes 31 ms with the default 6 elements (26 with 3)
        delay.append(next(o["t"] for o in out if o["P_joule"].sum() > 10.0))
        hot = np.flatnonzero(out[-1]["T"] > 20.0)
        assert set(cov) <= set(hot) and out[-1]["Iw"][0] < 9000.0
        # the onset of the quench is where the implicit heat step has no solution near the old state and the step is
        # made in sub-steps with the Joule heat of each sub-step's start (``StrandQuench._heat``; measured over this
        # test: 18 heat steps fall back, in 677 sub-steps). Until 0.122.27 no test said that this path is taken at all.
        assert q.stats.get("heat_substeps", 0) > 50
    assert delay[1] > 1.3 * delay[0] > 0


def test_temperature_in_the_magnetisation_and_quench_back():
    """A heater-fired discharge at 3 kA onto a dump resistor, with persistent currents and an interfilament time
    constant from the copper's resistivity (twist pitch 18 mm). The cable under the heater loses its filament
    magnetisation as it passes its critical temperature (to the law's floor, 1e-6 of its start), and a cable far from
    the heater warms too, from the interfilament loss of the fast discharge alone (quench-back), and loses its
    magnetisation later than the heated one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    sd = coil.dynamics(Network([Winding("magnet", "a", "0", 3000.0), R("dump", "0", "a", 0.05)]), length=1.0, strands=(1, 6), pc=True, filament_twist=0.018)
    assert sd._tau_T and sd.T_points.shape == (sd.N,)
    T_own, T_law = sd.T_points.copy(), np.array(sd.pc.T, float).copy()
    q = StrandQuench(sd, n_value=30, heaters=[dict(turns=[2, 3, 4, 5, 6], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385, t_fire=0.0)])
    out = q.run(np.r_[0, np.geomspace(1e-4, 0.05, 24)])
    hot, cold = int(np.flatnonzero(q.cable == 4)[2]), int(np.flatnonzero(q.cable == 40)[2])
    m = lambda o, k: float(np.hypot(*o["m_pc"][k]))
    assert m(out[0], hot) > 1e-3 and m(out[-1], hot) < 1e-6 * m(out[0], hot) and m(out[-1], cold) < 1e-6 * m(out[0], cold)
    gone = lambda k: next(o["t"] for o in out if m(o, k) < 1e-3 * m(out[0], k))
    assert gone(hot) < gone(cold)
    s = out[-1]
    assert s["T"][40] > 9.0 and s["T"][4] > s["T"][40] and s["Iw"][0] < 0.2 * 3000.0  # 4.2 K at the start: warmed without a heater
    assert max(o["P_if"][cold] for o in out) > 1.0  # W/m per point, the loss that did it
    # The quench model hands its temperatures to the field step as an argument (0.122.19; D70, question 3). Until
    # then it overwrote the strand model's ``T_points`` and the magnetisation law's ``T``, and this line checked that
    # they held the last iteration's guess. They are the conductors' own temperature, before and after.
    assert np.array_equal(sd.T_points, T_own) and np.array_equal(np.array(sd.pc.T, float), T_law) and sd._T_now is None


def test_detection_validation_and_protection():
    """One cable of the invented coil normal at 8 kA. With detection on the resistive voltage (0.1 V, validated after
    10 ms), the converter and the dump switch open at the validation and a heater fires 5 ms later: the times are those,
    the dump takes most of the stored energy and the hot spot stays far below that of the same quench left to itself
    on the crowbar (heaters not fired, switches closed)."""
    from rebco_ai.circuits import energy_extraction

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    heater = dict(turns=[24, 25, 26, 27, 28], face="outer", insulation=0.2e-3, P0=7e5, tau=0.0385)
    times = np.r_[0, np.geomspace(1e-4, 0.3, 30)]

    def run(protected):
        sd = coil.dynamics(energy_extraction(0.03, None, 8000.0), length=2.0, strands=(1, 6))
        q = StrandQuench(sd, n_value=30, heaters=[heater])
        q.protect(0.1 if protected else 1e9, validation=0.01, switches=dict(converter_switch=("open", 0.0), dump_switch=("open", 0.0)), heaters={0: 0.005})
        return q, sd, q.run(times, hot={4: 15.0})

    q, sd, out = run(True)
    d = q.detection
    assert d["t_detect"] is not None and abs(d["t_valid"] - d["t_detect"] - 0.01) < 1e-12
    by = {e.name: e for e in sd.net.elements}
    assert by["dump_switch"].t_open == d["t_valid"] and by["converter_switch"].t_open == d["t_valid"] and abs(q.heaters[0]["t_fire"] - d["t_valid"] - 0.005) < 1e-12
    s = out[-1]
    W0 = 0.5 * 2.0 * float(out[0]["Iw"] @ sd.linkage(out[0]))
    assert s["Iw"][0] < 0.02 * 8000.0 and s["circuit"]["energy"]["dump"] > 0.8 * W0 and s["T"][26] > 9.0  # the heater's cables quenched too
    q0, _, out0 = run(False)
    assert q0.detection["t_valid"] is None and not np.isfinite(q0.heaters[0]["t_fire"])
    assert out0[-1]["T_max"] > 3 * s["T_max"] and out0[-1]["Iw"][0] > 0.3 * 8000.0


def test_a_copper_winding_beside_the_coil():
    """A normal-conducting winding added to the cross-section (``arc_layer`` of ``copper_wire``, ``Coil.with_winding``):
    a single layer of 2 x 1 mm wires on the outside of the invented coil, on a capacitor (the ESC circuit), the coil
    short-circuited. The input's static field is unchanged (the new block has no current of its own). The wires touch
    at their insulation. The winding's resistance is the copper fit's at each wire's temperature and field over its
    cross-section (1e-9). The shorted superconducting coil keeps its flux: its current falls by M / L times the
    winding's (1e-3 asked, 3e-5 measured). The capacitor's energy is found as heat, in the circuit's elements and in
    the field: 2 % asked with 80 steps (0.9 % measured; 5 % with 40)."""
    from rebco_ai.circuits import esc
    from rebco_ai.coils import arc_layer
    from rebco_ai.conductors.rutherford import copper_wire

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    c = np.concatenate([t.corners(True) for t in coil.turns])
    wire = copper_wire("wire", 2e-3, 1e-3, insulation=0.05e-3, T=4.2, rrr=80.0)
    go = arc_layer(wire.cable, np.hypot(c[:, 0], c[:, 1]).max() + 0.2e-3, np.radians(5), np.radians(50))
    a, b = go[0].corners(True), go[1].corners(True)
    assert len(go) == 40 and np.linalg.norm(a[3] - b[0]) < 1e-7 and np.linalg.norm(a[2] - b[1]) > 1e-5  # touching at the inner radius, fanned
    coil2, idx = coil.with_winding(go + [t.mapped((-1.0, 0.0, 0.0, 1.0, -1.0)) for t in go], wire)
    assert np.allclose(coil2.harmonics(0.01), coil.harmonics(0.01), rtol=0, atol=0)
    I0, length, Cap, U0 = 5000.0, 2.0, 5e-3, 400.0
    net = esc(C_esc=Cap, U0=U0, t_fire=0.0, I0=I0, n_coils=1, V_crowbar=0.0, R_crowbar=1e-7)
    sd = coil2.dynamics(net, length=length, strands=(1, 6), sections=dict(magnet=range(len(coil.turns)), esc1=idx))
    q = StrandQuench(sd, n_layer=2)
    out = q.run(np.r_[0, np.geomspace(1e-4, 0.1, 80)])
    s = out[-1]
    assert [f.name for f in q.interfaces] == ["turn to turn, CONA", "turn to turn, wire", "block to block"]
    m = np.isin(sd.turn, idx)
    rho = q.rho(s["T"][sd.turn[m]], 80.0, np.hypot(*s["B"][m].T))
    assert s["R_quench"][0] == 0.0 and abs(s["R_quench"][1] / (length * rho.sum() / 2e-6) - 1) < 1e-9
    L = np.array([[sd.weights[i] @ sd.units[j][1] for j in range(2)] for i in range(2)])
    Im, Ie = (np.array([o["Iw"][k] for o in out]) for k in (0, 1))
    k = np.abs(Ie).argmax()
    assert abs(Ie[k]) > 500.0 and abs((Im[k] - I0) / (-L[0, 1] / L[0, 0] * Ie[k]) - 1) < 1e-3
    W = lambda o: 0.5 * length * float(o["Iw"] @ sd.linkage(o))
    found = W(s) - W(out[0]) + s["H"] + sum(s["circuit"]["energy"].values())
    assert abs(found / (0.5 * Cap * U0**2) - 1) < 0.02
    assert s["T"][len(coil.turns) :].max() > 20.0 > s["T"][: len(coil.turns)].max() > 4.2  # the wires warm, and the coil a little through the insulation
    # The voltage to ground: the cables' voltages add up to each winding's terminal voltage of the network (the
    # resistive part is exact, the inductive shares are scaled to the solver's own rate: 1e-6 asked), and the wires'
    # peak to ground is the capacitor's voltage when it is closed onto them (1 %).
    from rebco_ai.post.roxie_view import _ground

    u = q.turn_voltages(out[k - 1], out[k])
    V = out[k]["circuit"]["V"]
    assert abs(u[len(coil.turns) :].sum() / V["e1"] - 1) < 1e-6 and abs(u[: len(coil.turns)].sum() - V["a"]) < 1e-6 * abs(V["e1"])
    Vg, peak = _ground(q, out)
    assert Vg.shape == (len(out), q.nc) and abs(peak["esc1"].max() / U0 - 1) < 0.01 and peak["magnet"].max() < 0.1 * U0


def test_a_set_heat_input_per_cable():
    """``extra_loss`` (W/m per cable, for calibration runs) is found in the enthalpy: 3 W/m on every cable of the
    invented coil at rest at 6 kA for 2 ms is 88 cables x 3 W/m x 2 ms = 0.528 J/m, and nothing else happens (no
    cable reaches current sharing, the field model's own losses at constant current are nil). To 1e-3: the heat
    step is implicit and conserves heat to its Newton tolerance. Without it the enthalpy does not move."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")

    def gain(extra):
        sd = coil.dynamics(Network([Winding("magnet", "a", "0", 6000.0), R("crowbar", "0", "a", 1e-5)]), length=1.0, strands=(1, 6))
        q = StrandQuench(sd)
        q.extra_loss = None if extra is None else np.full(q.nc, extra)
        s = q.run(np.linspace(0.0, 2e-3, 5))[-1]
        assert s["P_joule"].max() == 0.0
        return s["H"], q.nc

    H, nc = gain(3.0)
    assert abs(H / (nc * 3.0 * 2e-3) - 1) < 1e-3
    assert abs(gain(None)[0]) < 1e-3 * H


def test_the_conductor_answers_for_the_current_sharing_field():
    """``StrandQuench`` asks one ``conductors.strand.Strand`` per conductor of the input for the field along a point
    (0.122.17, DECISIONS D70) where it put Ic, the copper's resistivity and the sharing law together itself. The
    same numbers as that assembly, written out here: Ic = Jc(B, T) x the superconductor's area in the point, the
    copper's area in the point, ``current_sharing``. To 1e-9 with the power law (one Newton solve either way, on a
    current scaled by the strands in the point) and to 1e-12 with the sharp law."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    sd = coil.dynamics(Network([Winding("magnet", "a", "0", 8000.0), R("crowbar", "0", "a", 1e-5)]), length=1.0, strands=(1, 6))
    rng = np.random.default_rng(3)
    for n in (None, 30.0):
        q = StrandQuench(sd, n_layer=3, n_value=n)
        assert len(q.strands) == len({id(c) for c in coil.conductor.values()}) and all(s.n == n for s in q.strands)
        I, T, B = np.array([9000.0]), rng.uniform(1.9, 12.0, q.nc), rng.uniform(0.0, 9.0, sd.N)
        E, Ia = q._fields(I, T, B)
        cond = [coil.conductor[t.group] for t in sd.turns]
        Ip, Tp = I[q.winding] * q.share, T[q.cable]
        Ic = np.array([max(cond[k].jc(max(b, 1e-3), t), 0.0) * cond[k].area_sc for k, b, t in zip(q.cable, B, Tp)]) * q.share
        Er, _ = current_sharing(Ip, Ic, q.rho(Tp, q.rrr_c[q.cable], B), q.A_cu[q.cable] * q.share, n)
        assert np.array_equal(Ia, np.abs(Ip)) and np.allclose(E, Er, rtol=1e-9 if n else 1e-12, atol=1e-18)
        assert (E > 0).sum() > 0.2 * sd.N and (E == 0).sum() > 0 or n is not None  # some points share, some do not (sharp law)


def test_the_fits_that_a_coils_conductors_name_are_joined():
    """A coil from a ROXIE file is computed with the fits its conductors name (0.122.31). A hybrid coil has an Nb3Sn
    and an Nb-Ti quench set on the same copper: the two differ only in which superconductor they name, and the model
    takes the union. A winding added by hand names nothing and follows. Two different sources for the same copper
    property are refused: the model has one resistivity."""
    from types import SimpleNamespace as C

    cu = dict(cryo.COPPER_ROXIE)
    a, b = C(sources={**cu, ("nb3sn", "cv"): "MATPRO"}), C(sources={**cu, ("nbti", "cv"): "CUDI"})
    assert named_sources([a, b, C(sources=None), C()]) == {**cu, ("nb3sn", "cv"): "MATPRO", ("nbti", "cv"): "CUDI"}
    assert named_sources([C(sources=None)]) == {} and named_sources([]) == {}
    with pytest.raises(ValueError, match=r"two fits for \('copper', 'rho'\)"):
        named_sources([a, C(sources={**cu, ("copper", "rho"): "CUDI"})])
