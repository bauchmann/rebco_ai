"""The FiQuS Pancake3D benchmark module (``benchmarks.pancake3d``): its critical-current fit, its geometry
against uniform currents, and a six-turn version of the coil with heat (the whole case is a run of minutes:
``docs/dev/profile_3d/pancake3d.py``)."""

import numpy as np
import pytest

from rebco_ai.benchmarks import pancake3d as P3


def test_superpower_fit_values():
    """Values of this implementation, which was equal to the research code's ``jc_superpower.jc`` on 2000
    random points and reproduced that code's ten reference values of the fit's own library to 2e-16 when it
    was ported (2026-11-27)."""
    pts = [(4.0, 0.0, 90.0), (4.0, 0.5, 30.0), (20.0, 2.0, 0.0), (77.0, 0.1, 90.0)]
    ref = [1.614086805e12, 6.087529088e11, 1.729873371e11, 1.923818857e9]
    for (T, B, th), v in zip(pts, ref, strict=True):
        assert float(P3.jc_superpower(T, B, th)) == pytest.approx(v, rel=1e-9)
    assert float(P3.jc_superpower(95.0, 1.0, 45.0)) == 0.0  # above Tc0 = 93 K
    assert float(P3.jc_superpower(4.0, 0.001, 90.0)) == float(P3.jc_superpower(4.0, 0.01, 90.0))  # the floor of the field
    assert float(P3.jc_superpower(20.0, 1.0, 90.0)) > float(P3.jc_superpower(20.0, 1.0, 0.0))  # field in the plane hurts less
    kc = P3.TapeKc()
    assert float(kc(0.0, 0.0, 4.0)) == pytest.approx(770.0 / 4.042e-3, rel=1e-12)  # the anchor: 770 A over the tape's height
    assert float(kc(1.0, 0.0, 4.0)) > float(kc(0.0, 1.0, 4.0)) and float(kc(0.0, 0.0, 100.0)) == pytest.approx(1e-6 * kc.kc0)
    assert P3.supply(25.0) == 65.0 and P3.supply(55.0) == 130.0 and P3.supply(70.015) == pytest.approx(65.0)
    th = P3.thicknesses(40)
    assert th["w"] == pytest.approx(129.756e-6, rel=1e-5) and th["cu"] == pytest.approx(48.39e-6, rel=1e-3) and th["hastelloy"] == pytest.approx(81.1e-6, rel=1e-3)


def test_geometry_against_uniform_currents():
    """Six turns per pancake, the sheets ohmic and a hundred times less resistive than the contacts, a steady
    130 A: the field at the centre against concentric loops with the four terminal turns at half current
    (-0.7 %: one per cent of the current still crosses the contacts), and the terminal voltage the four passages
    of the terminals' contact layers, 1.12e-9 ohm m^2 over the area of a turn each."""
    turns = 6
    m, info = P3.build(n_az=24, n_z=4, turns=turns, ohmic=1e-8)
    assert [e["name"] for e in m.electrodes] == ["in", "mid", "out"] and m.electrodes[2]["ground"]
    r = m.run(None, 40.0, dt_max=2.0, record=[40.0], breakpoints=[0.5], electrode_currents=lambda t: np.array([130.0 * min(t / 0.5, 1.0), 0.0]), scheme="euler")[-1]
    o = P3.observables(m, info, r)
    assert abs(o["Bz0"]) == pytest.approx(P3.loops_bz0(turns), rel=0.012)
    rc = P3.RHO_CONTACT * P3.GEOMETRY["t_contact"]
    inner = sum(m.mesh.area[(info["pancake"] == k) & (info["s_tri"] < 1)].sum() for k in range(2)) / 2
    R = 2 * rc / m.electrodes[0]["area"] + 2 * rc / inner
    assert o["V"] == pytest.approx(130.0 * R, rel=0.03)  # +2.4 %: the current is not uniform over a terminal turn
    assert r["electrode_potential"]["mid"] == pytest.approx(0.5 * o["V"], rel=1e-3)
    # FiQuS's transition notch (one sixtieth of each terminal's turn at ten times the resistivity) and the terminal
    # tubes' own copper: the terminals' layers 1.52 % more resistive, and 0.136 micro-ohm in series
    mn, _ = P3.build(n_az=24, n_z=4, turns=turns, ohmic=1e-8, notch=P3.NOTCH_TURNS)
    assert mn.electrodes[0]["rho"] / m.electrodes[0]["rho"] == pytest.approx(1.0 / (1.0 - 0.9 / 60.0), rel=1e-12)
    rn = mn.run(None, 40.0, dt_max=2.0, record=[40.0], breakpoints=[0.5], electrode_currents=lambda t: np.array([130.0 * min(t / 0.5, 1.0), 0.0]), scheme="euler")[-1]
    on = P3.observables(mn, info, rn)
    assert on["V"] / o["V"] == pytest.approx(1.0152, abs=5e-4)  # 1.01487: the sheets' own share of the voltage does not grow
    tb = P3.tube_resistance(turns=40)
    assert tb["total"] == pytest.approx(2 * tb["outer"] + tb["inner"]) and tb["total"] == pytest.approx(0.136e-6, rel=0.02)
    assert P3.tube_resistance(B=0.7)["total"] > tb["total"]  # copper's magnetoresistance


def test_six_turn_coil_with_heat():
    """The benchmark's laws, contacts, terminals and heat model on six turns per pancake, the supply 50 times
    faster (1 s to 130 A): the tape stays superconducting, the loss is that of the terminals' layers, all of it
    is the heat model's source, and it leaves through the cold ends of the terminal tubes."""
    m, info = P3.build(n_az=24, n_z=4, turns=6)
    th = P3.heat(m, info, dT_max=1.0)
    assert len(th.heat.ifaces) == 6 and {tb["name"] for tb in th.tubes} == {"in", "out", "mid"}
    ts = 0.02
    out = m.run(None, 60.0 * ts, breakpoints=[50.0 * ts], record=[50.0 * ts, 60.0 * ts], dt_max=0.5 * ts, electrode_currents=lambda t: P3.currents(t / ts), thermal=th)
    r = out[-1]
    o = P3.observables(m, info, r)
    loss = r["Qtr"] + r["Qctr"]
    assert r["Qtr"] < 1e-6 * r["Qctr"]  # superconducting: nothing in the sheets
    assert th.energy["source"] == pytest.approx(loss, rel=1e-9) and th.energy["unheated"] == 0.0
    assert -th.energy["dirichlet"] == pytest.approx(th.energy["source"] - th.energy["stored"], rel=1e-6)
    assert abs((r["Wsrctr"] - r["W"] - loss) / r["Wsrctr"]) < 1e-3
    P = r["electrode_power"]
    assert o["V"] * 130.0 == pytest.approx(sum(P.values()), rel=0.02)  # on the plateau the supply feeds the terminals' layers
    assert 4.2 < o["T_probe"] < o["Tmax"] < 5.0 and abs(o["Bz0"]) == pytest.approx(P3.loops_bz0(6), rel=0.1)
    assert m.nrej == 0 and m.stats.get("thermal_unconverged", 0) == 0
