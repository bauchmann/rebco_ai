"""Quench in 2D (``em2d.quench``): the conductor's temperature coupled to the currents, adiabatic and with
heat conduction. There is no research-code reference for this (its adiabatic update lived in one magnet's
driver and lagged the heat capacity), so everything here is against independent solutions: the hot-spot ODE of a
copper sheet at constant current, implicit Euler's own equation for one step, the current-sharing temperature,
an L-R ring that heats as it decays, and the conduction variant against the adiabatic one where they must agree
and where they must not.

Tolerances. The coupled scheme is implicit Euler, first order in the step: against an ODE solved to 1e-10 the
error is asked to fall as the step and to be below 1 % at the finest step used. Energy statements are exact
properties of the scheme and are asked to 1e-9.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.circuit import Diagonal
from rebco_ai.em2d.quench import Adiabatic, Conduction
from rebco_ai.materials import copper, thermal
from rebco_ai.materials.critical_current import KcConst, KcLinearT, KcOfT
from rebco_ai.materials.sheet import OhmicT, Stabilised
from rebco_ai.report import RunReport
from rebco_ai.thermal import Block, HeatModel, Interface, edge_edge, mesh

W, TCU, RRR, T0, I0 = 4e-3, 20e-6, 50.0, 20.0, 400.0
CU = thermal.Copper(RRR)


def copper_strip(ne=1):
    return Model2D([Sheet((-W / 2, 0.0), (W / 2, 0.0), OhmicT.copper(TCU, RRR, T0), group=0, ne=ne)], [dict(circuit=0, weight=1.0)])


def hot_spot_ode(t_end, J=I0 / (W * TCU)):
    sol = solve_ivp(lambda t, h: [copper.rho_cu(CU.T_of_h(h[0]), RRR, 0.0) * J**2], (0, t_end), [CU.h(T0)], rtol=1e-10, atol=1e-6)
    return float(CU.T_of_h(sol.y[0, -1]))


# ------------------------------------------------------------------ adiabatic
def test_adiabatic_copper_strip_follows_the_hot_spot_ode():
    """A copper strip at constant current, no heat leaving: cv dT/dt = rho(T) J^2, from 20 K to 190 K in 4 ms.
    First order in the step; the loss book of the currents is the heat source is the stored enthalpy."""
    t_end = 4e-3
    T_ode = hot_spot_ode(t_end)
    assert 150.0 < T_ode < 250.0
    err = []
    for dt in (4e-5, 2e-5, 1e-5):
        m = copper_strip()
        th = Adiabatic(m, CU, TCU, T0, dT_max=50.0)
        out = m.run(lambda t: np.array([I0]), t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th)
        err.append(out[-1]["T"][0] / T_ode - 1.0)
        assert out[-1]["Q"] == pytest.approx(th.energy["source"], rel=1e-9) and th.energy["source"] == pytest.approx(th.energy["stored"], rel=1e-9)
        assert th.energy["stored"] == pytest.approx(W * TCU * float(CU.h(out[-1]["T"][0]) - CU.h(T0)), rel=1e-12) and th.energy["unheated"] == 0.0
    assert 0.0 < err[2] < 0.01 and err[1] == pytest.approx(2 * err[2], rel=0.05) and err[0] == pytest.approx(4 * err[2], rel=0.1)


def test_one_coupled_step_is_implicit_euler():
    """h(T1) - h(T0) = dt rho(T1) J^2 for the strip: the fixed point must land on its root."""
    dt, J = 2e-4, I0 / (W * TCU)
    T1 = brentq(lambda T: float(CU.h(T) - CU.h(T0)) - dt * float(copper.rho_cu(T, RRR, 0.0)) * J**2, T0, 300.0, xtol=1e-12)
    m = copper_strip()
    th = Adiabatic(m, CU, TCU, T0, dT_max=1e3, couple_tol=1e-9, couple_it=60)
    out = m.run(lambda t: np.array([I0]), dt, dt_max=dt, dt_plateau=(dt, 1.0), record=[dt], thermal=th)
    assert out[-1]["T"][0] == pytest.approx(T1, abs=1e-7) and T1 - T0 > 3.0
    assert m.stats["thermal_iterations"] > 3
    loose = copper_strip()
    out2 = loose.run(lambda t: np.array([I0]), dt, dt_max=dt, dt_plateau=(dt, 1.0), record=[dt], thermal=Adiabatic(loose, CU, TCU, T0, dT_max=1e3))
    assert out2[-1]["T"][0] == pytest.approx(T1, abs=0.05)  # the default tolerance


def test_a_step_that_heats_too_much_is_redone_shorter():
    t_end, T_ode = 2e-3, hot_spot_ode(2e-3)
    m = copper_strip()
    th = Adiabatic(m, CU, TCU, T0, dT_max=0.5)
    out = m.run(lambda t: np.array([I0]), t_end, dt_max=2e-4, dt_plateau=(2e-4, 1.0), record=[t_end], thermal=th)
    assert m.nrej > 3 and m.nsteps > 20
    assert np.max(np.abs(np.diff(m.trace["Tmax"]))) <= 2 * 0.5 + 1e-9
    assert out[-1]["T"][0] == pytest.approx(T_ode, rel=0.02)
    assert out[-1]["Q"] == pytest.approx(th.energy["stored"], rel=1e-9)  # rejected steps leave no trace in the books


def tape(T_start, ne=8, T_stop=None):
    """a 4 mm tape with Ic = 400 A at 20 K falling linearly to zero at 80 K, on 20 um of copper"""
    law = Stabilised(KcLinearT(KcConst(1e5), T0=20.0, Tc=80.0), n=30.0, t_cu=TCU, RRR=RRR, T0=20.0)
    m = Model2D([Sheet((-W / 2, 0.0), (W / 2, 0.0), law, group=0, ne=ne)], [dict(circuit=0, weight=1.0)])
    lay = thermal.Layup([(TCU, CU), (50e-6, thermal.Hastelloy())])
    return m, Adiabatic(m, lay, lay.t, T_start, cells="sheet", dT_max=5.0, T_stop=T_stop), lay


def test_current_sharing_temperature_decides_whether_a_tape_quenches():
    """300 A in a tape with Ic(20 K) = 400 A and a linear Ic(T) to 80 K: T_cs = 20 + 60 (1 - 300/400) = 35 K.
    Started at 30 K nothing happens. Started at 40 K the tape is 12 % above its critical current, which with
    n = 30 is an electric field of 30 Ec, about 1 W/m: it warms at 12 K/s, loses critical current, warms faster, and
    is past 80 K after 0.2 s, from where the copper carries everything. The run ends at the hot-spot limit."""
    kc = KcLinearT(KcConst(1e5), 20.0, 80.0)
    assert kc(0.0, 0.0, np.array([20.0, 35.0, 50.0, 80.0, 90.0, 10.0])) == pytest.approx([1e5, 0.75e5, 0.5e5, 10.0, 10.0, 1e5])
    cur = lambda t: np.array([300.0])
    m, th, _ = tape(30.0)
    out = m.run(cur, 0.02, dt_max=1e-3, dt_plateau=(1e-4, 1.5), record=[0.02], thermal=th)
    assert out[-1]["T"].max() - 30.0 < 0.5  # 5 K below current sharing: E = Ec (300/333)^30
    m, th, lay = tape(40.0, T_stop=150.0)
    out = m.run(cur, 1.0, dt_max=2e-3, dt_plateau=(1e-5, 1.5), record=[1.0], thermal=th)
    Tend = out[-1]["T"].max()
    assert m.stopped is not None and 0.2 < m.stopped["t"] < 0.22 and out[-1]["t"] == m.stopped["t"]
    assert 150.0 <= Tend < 160.0 and np.all(np.diff(m.trace["Tmax"]) > 0.0)
    assert 0.19 < m.trace["t"][np.argmax(m.trace["Tmax"] > 80.0)] < 0.21  # when it passes Tc
    # above Tc the copper carries everything: the power is rho_cu I^2 / (w t_cu), and all of it is in the tape
    K = m.Dx @ out[-1]["x"]
    E, _ = m.Efield(K)
    assert float((m.hw * E * K).sum()) == pytest.approx(float(copper.rho_cu(Tend, RRR, 0.0)) * 300.0**2 / (W * TCU), rel=0.05)
    assert out[-1]["Q"] == pytest.approx(W * lay.t * float(lay.h(Tend) - lay.h(40.0)), rel=1e-9)


def test_kc_interpolated_between_temperatures():
    kc = KcOfT({20.0: KcConst(1e5), 50.0: KcConst(4e4), 80.0: KcConst(10.0)})
    T = np.array([10.0, 20.0, 35.0, 50.0, 65.0, 95.0])
    np.testing.assert_allclose(kc(np.zeros(6), np.zeros(6), T), [1e5, 1e5, 7e4, 4e4, 2e4 + 5.0, 10.0])
    assert kc(0.0, 0.0) == pytest.approx(1e5)
    with pytest.raises(ValueError, match="two temperatures"):
        KcOfT({20.0: KcConst(1.0)})
    with pytest.raises(ValueError, match="above T0"):
        KcLinearT(KcConst(1.0), 50.0, 40.0)


def test_cells_and_unheated_sheets():
    """What is isothermal is a choice: per element, per sheet, per group. A sheet without a thermal law stays
    at its temperature, and what it dissipates is booked as not heated."""
    law = OhmicT.copper(TCU, RRR, T0)
    sheets = [Sheet((-W / 2, y), (W / 2, y), law, group=g, ne=6) for y, g in ((0.0, 0), (1e-4, 0), (5e-3, 1))]
    cur = lambda t: np.array([3e5 * t, 2e5 * t])
    mk = lambda: Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=1, weight=1.0)])
    res = {}
    for cells in ("element", "sheet", "group"):
        m = mk()
        th = Adiabatic(m, [CU, CU, None], TCU, T0, cells=cells, dT_max=20.0)
        out = m.run(cur, 2e-3, dt_max=1e-4, dt_plateau=(1e-4, 1.0), record=[2e-3], thermal=th)
        res[cells] = out[-1]["T"]
        assert th.ncell == dict(element=18, sheet=3, group=2)[cells]
        assert np.all(out[-1]["T"][m.esheet == 2] == T0) and th.energy["unheated"] > 0.0
        assert out[-1]["Q"] == pytest.approx(th.energy["source"] + th.energy["unheated"], rel=1e-9)
        assert th.energy["stored"] == pytest.approx(th.energy["source"], rel=1e-9)
    assert np.ptp(res["element"][:6]) > 0.1  # the current crowds at the edges while it rises, and nothing evens the heat out
    assert np.ptp(res["sheet"][:6]) == 0.0 and res["sheet"][0] != res["sheet"][6]
    assert np.ptp(res["group"][:12]) == 0.0
    with pytest.raises(ValueError, match="different thermal laws"):
        Adiabatic(mk(), [CU, None, None], TCU, T0, cells="group")


# ------------------------------------------------------------------ with a circuit
def test_a_shorted_ring_heats_as_it_decays():
    """An axisymmetric copper ring carrying 3 kA, shorted: L dI/dt = -R(T) I and C(T) dT/dt = R(T) I^2, with the
    ring's own L from the model. The magnetic energy ends as heat."""
    a, w, t_cu, Ia = 0.05, 4e-3, 50e-6, 3000.0
    rho0 = lambda T, B: copper.rho_cu(T, RRR, 0.0)  # no magnetoresistance: the ODE below has none
    m = Model2D([Sheet((-w / 2, a), (w / 2, a), OhmicT(t_cu, rho0, T0), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    L, vol = float(m.M[0, 0]), 2 * np.pi * a * w * t_cu
    R = lambda T: float(copper.rho_cu(T, RRR, 0.0)) * 2 * np.pi * a / (w * t_cu)
    t_end = 0.5 * L / R(T0)  # half the initial time constant: the current is still a third of its start

    def rhs(t, y):
        T = float(CU.T_of_h(y[1]))
        return [-R(T) * y[0] / L, R(T) * y[0] ** 2 / vol]

    sol = solve_ivp(rhs, (0, t_end), [Ia, float(CU.h(T0))], rtol=1e-10, atol=1e-8)
    I_ode, T_ode = sol.y[0, -1], float(CU.T_of_h(sol.y[1, -1]))
    assert T_ode - T0 > 10.0 and 0.2 * Ia < I_ode < 0.5 * Ia  # at constant R it would be 0.61 Ia: the heating shortens the decay
    err = []
    for nstep in (100, 200):
        th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
        st = dict(x=m.Uinc @ np.array([Ia]), u=np.zeros(1), I=np.array([Ia]))
        out = m.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), t_end, state=st, record=[t_end], dt0=t_end / nstep, growth=1.0, thermal=th)
        r = out[-1]
        err.append((r["I"][0] / I_ode - 1.0, r["T"][0] / T_ode - 1.0))
        assert r["Q"] == pytest.approx(th.energy["stored"], rel=1e-9)
        assert 0.5 * L * Ia**2 - r["W"] == pytest.approx(r["Q"] + r["Dnum"], rel=1e-9)  # the energy that left the field
    assert abs(err[1][0]) < 0.02 and abs(err[1][1]) < 0.01
    assert abs(err[1][0]) < 0.6 * abs(err[0][0])  # first order


# ------------------------------------------------------------------ heat conduction
def conduction_strip(ne=6, cooled=False):
    m = copper_strip(ne)
    p, el = mesh.line((-W / 2, 0.0), (W / 2, 0.0), ne)
    blk = Block(el, CU, weight=TCU, name="tape")
    return m, HeatModel(p, [blk]), blk


def test_conduction_without_anything_to_conduct_to_is_adiabatic():
    """The heat model of the tape alone, uniformly heated, no cooling: the adiabatic result, and the heat
    model's own book holds the electromagnetic loss."""
    t_end, dt = 2e-3, 2e-5
    cur = lambda t: np.array([I0])
    ma = copper_strip(6)
    oa = ma.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=Adiabatic(ma, CU, TCU, T0, cells="sheet", dT_max=50.0))
    m, heat, blk = conduction_strip()
    th = Conduction(m, heat, {0: blk}, T0, dT_max=50.0)
    oc = m.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th)
    # a strip at constant total current: the current density is uniform only after the initial redistribution,
    # so "sheet" cells and conduction along the strip agree in the mean, and closely in every element
    assert np.average(oc[-1]["T"], weights=m.h) == pytest.approx(oa[-1]["T"][0], rel=2e-3)
    assert np.ptp(oc[-1]["T"]) < 0.02 * (oc[-1]["T"].mean() - T0)
    assert oc[-1]["Q"] == pytest.approx(heat.energy["source"], rel=1e-9) and heat.energy["stored"] == pytest.approx(heat.energy["source"], rel=1e-8)
    assert th.energy["source"] == pytest.approx(heat.energy["source"], rel=1e-12) and heat.stats["steps"] == m.nsteps
    with pytest.raises(ValueError, match="does not lie on the sheet"):
        Conduction(m, heat, {0: Block(blk.el[::-1], CU, weight=TCU)}, T0)
    with pytest.raises(ValueError, match="elements, its heat block"):
        Conduction(copper_strip(5), heat, {0: blk}, T0)


def test_conduction_to_a_neighbour_lowers_the_hot_spot(tmp_path):
    """Two tapes 150 um apart across Kapton, one carrying the current: with conduction the neighbour warms and
    the hot tape ends colder than adiabatically; the heat in both is the loss of the one."""
    ne, t_end, dt = 6, 0.05, 5e-4
    law = OhmicT.copper(TCU, RRR, T0)
    sheets = [Sheet((-W / 2, 0.0), (W / 2, 0.0), law, group=0, ne=ne), Sheet((-W / 2, 150e-6), (W / 2, 150e-6), law, group=1, ne=ne)]
    cur = lambda t: np.array([150.0, 0.0])
    mk = lambda: Model2D(sheets, [dict(circuit=0, weight=1.0), dict(circuit=1, weight=1.0)])
    ma = mk()
    oa = ma.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=Adiabatic(ma, CU, TCU, T0, dT_max=50.0))
    m = mk()
    pa, ea = mesh.line((-W / 2, 0.0), (W / 2, 0.0), ne)
    pb, eb = mesh.line((-W / 2, 150e-6), (W / 2, 150e-6), ne)
    p, eb = np.vstack([pa, pb]), eb + len(pa)
    b0, b1 = Block(ea, CU, weight=TCU, name="tape 1"), Block(eb, CU, weight=TCU, name="tape 2")
    heat = HeatModel(p, [b0, b1], interfaces=[Interface(edge_edge(p, ea, eb, gap=300e-6), layer=(150e-6, thermal.Kapton()), n_layer=3, name="kapton")])
    th = Conduction(m, heat, {0: b0, 1: b1}, T0, dT_max=50.0)
    with RunReport("quench_test", purpose="two tapes, one heated", path=tmp_path / "quench.html") as rep:
        oc = m.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th, report=rep)
    Ta, Tc = oa[-1]["T"], oc[-1]["T"]
    hot, cold = m.esheet == 0, m.esheet == 1
    assert Ta[cold].max() - T0 < 1.0 and Ta[hot].mean() - T0 > 10.0  # adiabatic: the neighbour only sees its own eddy currents
    assert Tc[cold].mean() - T0 > 1.0 and Tc[hot].mean() < Ta[hot].mean() - 1.0
    assert Tc[cold].mean() < Tc[hot].mean()
    assert oc[-1]["Q"] == pytest.approx(heat.energy["stored"], rel=1e-7)
    titles = [r["title"] for r in rep.rec["results"]]
    assert "Temperature of the conductor" in titles and any(t.startswith("Temperature in the heat model, to scale") for t in titles)
    assert rep.rec["inputs"]["thermal coupling"]["variant"] == "Conduction"
    assert any(s["name"] == "[thermal] highest temperature reached" and s["value"] == pytest.approx(m.trace["Tmax"].max()) for s in rep.rec["scalars"])
    assert any(mt["role"].startswith("thermal:") for mt in rep.rec["materials"])
