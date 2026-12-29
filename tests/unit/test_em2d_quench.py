"""Quench in 2D (``quench.sheets2d``): the conductor's temperature coupled to the currents, adiabatic and with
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

from rebco_ai.circuits import Diagonal, TurnLadder, turn_contact_resistance
from rebco_ai.conductors.sheet import OhmicT, PowerLaw, Stabilised
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials import copper, thermal
from rebco_ai.materials.critical_current import KcConst, KcLinearT, KcOfT
from rebco_ai.post.report import RunReport
from rebco_ai.quench.sheets2d import Adiabatic, Conduction
from rebco_ai.thermal import Block, HeatModel, Interface, axi_width, edge_edge, mesh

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
        out = m.run(lambda t: np.array([I0]), t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th, scheme="euler")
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
    out = m.run(lambda t: np.array([I0]), dt, dt_max=dt, dt_plateau=(dt, 1.0), record=[dt], thermal=th, scheme="euler")
    assert out[-1]["T"][0] == pytest.approx(T1, abs=1e-7) and T1 - T0 > 3.0
    assert m.stats["thermal_iterations"] > 3
    loose = copper_strip()
    out2 = loose.run(lambda t: np.array([I0]), dt, dt_max=dt, dt_plateau=(dt, 1.0), record=[dt], thermal=Adiabatic(loose, CU, TCU, T0, dT_max=1e3), scheme="euler")
    assert out2[-1]["T"][0] == pytest.approx(T1, abs=0.05)  # the default tolerance


def test_a_step_that_heats_too_much_is_redone_shorter():
    t_end, T_ode = 2e-3, hot_spot_ode(2e-3)
    m = copper_strip()
    th = Adiabatic(m, CU, TCU, T0, dT_max=0.5)
    out = m.run(lambda t: np.array([I0]), t_end, dt_max=2e-4, dt_plateau=(2e-4, 1.0), record=[t_end], thermal=th, scheme="euler")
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
    out = m.run(cur, 0.02, dt_max=1e-3, dt_plateau=(1e-4, 1.5), record=[0.02], thermal=th, scheme="euler")
    assert out[-1]["T"].max() - 30.0 < 0.5  # 5 K below current sharing: E = Ec (300/333)^30
    m, th, lay = tape(40.0, T_stop=150.0)
    out = m.run(cur, 1.0, dt_max=2e-3, dt_plateau=(1e-5, 1.5), record=[1.0], thermal=th, scheme="euler")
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
        out = m.run(cur, 2e-3, dt_max=1e-4, dt_plateau=(1e-4, 1.0), record=[2e-3], thermal=th, scheme="euler")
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
        out = m.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), t_end, state=st, record=[t_end], dt0=t_end / nstep, growth=1.0, thermal=th, scheme="euler")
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
    oa = ma.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=Adiabatic(ma, CU, TCU, T0, cells="sheet", dT_max=50.0), scheme="euler")
    m, heat, blk = conduction_strip()
    th = Conduction(m, heat, {0: blk}, T0, dT_max=50.0)
    oc = m.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th, scheme="euler")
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
    oa = ma.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=Adiabatic(ma, CU, TCU, T0, dT_max=50.0), scheme="euler")
    m = mk()
    pa, ea = mesh.line((-W / 2, 0.0), (W / 2, 0.0), ne)
    pb, eb = mesh.line((-W / 2, 150e-6), (W / 2, 150e-6), ne)
    p, eb = np.vstack([pa, pb]), eb + len(pa)
    b0, b1 = Block(ea, CU, weight=TCU, name="tape 1"), Block(eb, CU, weight=TCU, name="tape 2")
    heat = HeatModel(p, [b0, b1], interfaces=[Interface(edge_edge(p, ea, eb, gap=300e-6), layer=(150e-6, thermal.Kapton()), n_layer=3, name="kapton")])
    th = Conduction(m, heat, {0: b0, 1: b1}, T0, dT_max=50.0)
    with RunReport("quench_test", purpose="two tapes, one heated", path=tmp_path / "quench.html") as rep:
        oc = m.run(cur, t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th, report=rep, scheme="euler")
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


# ------------------------------------------------------------------ Joule heat of turn-to-turn contacts
def ni_pancake(nt=5, ne=8):
    """half of a 2 x nt-turn no-insulation double pancake, every turn a circuit; superconducting, far below Ic"""
    w, r0, pitch = 4e-3, 0.02, 0.15e-3
    r = r0 + np.arange(nt) * pitch
    law = PowerLaw(KcConst(2e5), n=25.0)
    sheets = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=ne, grade=0.5) for j in range(nt)]
    m = Model2D(sheets, [dict(circuit=j, weight=1.0) for j in range(nt)], images=log2d.Images.half_even_x(), metric="axi")
    return m, turn_contact_resistance(1e-8, w, 2 * np.pi * r), r


def test_one_turn_discharging_through_its_contact_heats_as_the_closed_form_says():
    """One superconducting turn carrying 1 kA, its terminals opened: L dI/dt = -R_c I, and the contact's heat
    R_c I^2 goes into the turn, which nothing cools:
        h(T(t)) = h(T0) + L I0^2 / 2 (1 - exp(-2 R_c t / L)) / volume.
    Implicit Euler: the error falls as the step, and is below 1 % at the finer one."""
    a, w, t_cu, Ia, Rc = 0.05, 4e-3, 50e-6, 1000.0, 2e-6
    m = Model2D([Sheet((-w / 2, a), (w / 2, a), PowerLaw(KcConst(1e6), n=25.0), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    L, vol = float(m.M[0, 0]), 2 * np.pi * a * w * t_cu
    t_end = L / Rc
    T_exact = float(CU.T_of_h(CU.h(T0) + 0.5 * L * Ia**2 * (1.0 - np.exp(-2.0)) / vol))
    assert T_exact - T0 > 5.0
    err = []
    for nstep in (100, 200):
        th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
        net = TurnLadder(1, [0], [Rc], I_T=lambda t: 0.0)
        st = dict(x=m.Uinc @ np.array([Ia]), u=np.zeros(1), I=np.array([Ia]))
        r = m.run_circuit(net, t_end, state=st, record=[t_end], dt0=t_end / nstep, growth=1.0, thermal=th, scheme="euler")[-1]
        err.append(((r["T"][0] - T0) / (T_exact - T0) - 1.0, r["I"][0] / (Ia * np.exp(-1.0)) - 1.0))
        assert r["Q"] < 1e-6 * th.energy["network"]  # the tape itself dissipates nothing to speak of
        assert th.energy["stored"] == pytest.approx(th.energy["network"] + r["Q"], rel=1e-9)
        assert 0.5 * L * Ia**2 - r["W"] == pytest.approx(th.energy["network"] + r["Q"] + r["Dnum"], rel=1e-8)  # the field's energy, all of it
    assert abs(err[1][0]) < 0.01 and abs(err[1][1]) < 0.01
    assert abs(err[1][0]) < 0.6 * abs(err[0][0])  # first order
    # without contact heat the turn stays cold (this was the package's behaviour up to 0.14.0)
    th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
    r = m.run_circuit(TurnLadder(1, [0], [Rc], I_T=lambda t: 0.0, contact_heat=None), t_end, state=st, record=[t_end], dt0=t_end / 100, growth=1.0, thermal=th, scheme="euler")[-1]
    assert r["T"][0] - T0 < 1e-4 and th.energy["network"] == 0.0


@pytest.mark.parametrize("where", ["split", "turn"])
def test_every_turn_stores_its_own_loss_and_its_share_of_the_contacts(where):
    """A no-insulation pancake charged through its contacts and then opened, each turn an adiabatic cell. The
    heat book of every turn is its own sheet loss plus its share of the contact heat, step by step, in the
    scheme's own (implicit Euler) book: to solver accuracy. In total, the heat stored is the sheet loss of
    one copy plus the contacts' heat; after the terminals are opened it is the magnetic energy less implicit
    Euler's numerical dissipation."""
    m, R, _ = ni_pancake()
    nt, tcu = len(R), 20e-6
    IT = lambda t: 150.0 * min(t / 0.5, 1.0) if t <= 0.8 else 0.0
    net = TurnLadder(m.nc, range(nt), R, mult=2, I_T=IT, contact_heat=where)
    th = Adiabatic(m, CU, tcu, T0, cells="group", dT_max=20.0)
    ec = m.gc[m.sheet_group][m.esheet]
    book = dict(sheet=np.zeros(nt), contact=np.zeros(nt), t=0.0)

    def follow(model, s):
        dt = s["t"] - book["t"]
        K = model.Dx @ s["x"]
        book["sheet"] += dt * np.bincount(ec, weights=model.hw * model.Efield(K)[0] * K, minlength=nt)
        book["contact"] += dt * R * (IT(s["t"]) - s["I"]) ** 2
        book["t"] = s["t"]
        if abs(s["t"] - 0.8) < 1e-9:
            book["network_when_opened"] = th.energy["network"]

    out = m.run_circuit(net, 3.0, breakpoints=[0.5, 0.8], record=[0.8, 3.0], dt0=5e-3, growth=1.2, dt_max=lambda t: 0.05 if t < 0.8 else 0.2,
                        thermal=th, callback=follow, scheme="euler")  # fmt: skip
    charged, end = out
    c = book["contact"]
    share = c.copy() if where == "turn" else 0.5 * c + 0.5 * np.concatenate([[0.0], c[:-1]]) + np.concatenate([np.zeros(nt - 1), [0.5 * c[-1]]])
    stored = th.vol * (CU.h(th.T) - CU.h(T0))  # per cell = per turn, J
    np.testing.assert_allclose(stored, book["sheet"] + share, rtol=1e-9)
    assert th.energy["network"] == pytest.approx(c.sum(), rel=1e-12) and c.sum() > 20 * book["sheet"].sum()
    assert th.energy["source"] == pytest.approx(end["Q"] / 2 + th.energy["network"], rel=1e-9) and th.energy["unheated"] == 0.0
    assert th.energy["stored"] == pytest.approx(th.energy["source"], rel=1e-9)
    assert end["W"] < 0.02 * charged["W"] and np.all(end["T"] > charged["T"]) and np.all(th.T - T0 > 3.0)
    # With the terminals open the field's energy can only go into the sheets and the contacts. Implicit Euler
    # books dt x (power at the end of the step), which on a decay is short by its numerical dissipation Dnum:
    released = charged["W"] - end["W"]
    heat = (end["Q"] - charged["Q"]) + 2 * (th.energy["network"] - book["network_when_opened"])  # both copies
    lost = end["Dnum"] - charged["Dnum"]
    assert released == pytest.approx(heat + lost, rel=1e-7)
    # ... 11 % of the released energy with these steps (growing by 1.2 from 5 ms on time constants of
    # milliseconds), 0.8 % with steps growing by 1.02 from 0.2 ms: the turns end 0.5 K colder than they should.
    # (Enet, the trapezoid book, is no witness here: the terminal current of this test jumps at 0.8 s, and a
    # trapezoid book across a jump misses half a step. See KNOWN_ISSUES, 0.15.0.)
    assert 0.05 < lost / released < 0.15
    if where == "turn":  # the last contact heats the last turn only: with "split" that turn has half of its neighbour's heat as well
        assert stored[-1] == pytest.approx(book["sheet"][-1] + c[-1], rel=1e-9)


def test_contact_heat_enters_the_conduction_model_and_spreads_to_the_neighbours(tmp_path):
    """The same pancake with the heat-conduction model: every turn a line of elements, neighbours joined
    through 50 um of Kapton. What the heat model received is the sheet loss plus the contacts' heat, and it
    holds all of it; the conduction between the turns evens out what the adiabatic turns keep apart. All
    contact heat is put into the innermost turn here, an extreme choice that makes the conduction visible."""
    m, R, r = ni_pancake(nt=4, ne=6)
    nt, tcu = len(R), 20e-6
    IT = lambda t: 150.0 * min(t / 0.5, 1.0) if t <= 0.8 else 0.0
    share = np.zeros((nt, nt))
    share[:, 0] = 1.0
    run = lambda mm, th, rep=None: mm.run_circuit(TurnLadder(mm.nc, range(nt), R, mult=2, I_T=IT, contact_heat=share), 3.0, breakpoints=[0.5, 0.8],
                                                  record=[3.0], dt0=5e-3, growth=1.2, dt_max=0.1, thermal=th, report=rep, scheme="euler")[-1]  # fmt: skip
    tha = Adiabatic(m, CU, tcu, T0, cells="group", dT_max=20.0)
    ra = run(m, tha)
    mc, _, _ = ni_pancake(nt=4, ne=6)
    lines = [mesh.line((0.2e-3, r[j]), (0.2e-3 + 4e-3, r[j]), 6, grade=0.5) for j in range(nt)]
    off = np.cumsum([0] + [len(p) for p, _ in lines])
    p = np.vstack([p for p, _ in lines])
    els = [el + off[j] for j, (_, el) in enumerate(lines)]
    blocks = [Block(el, CU, weight=tcu, axisym=True, name=f"turn {j + 1}") for j, el in enumerate(els)]
    pairs = [edge_edge(p, els[j], els[j + 1], gap=0.2e-3) for j in range(nt - 1)]  # below the pitch of 0.15 mm x 2: neighbours only
    ifaces = [Interface(pr, width=axi_width(pr, p), layer=(50e-6, thermal.Kapton()), name=f"kapton {j + 1}") for j, pr in enumerate(pairs)]
    heat = HeatModel(p, blocks, interfaces=ifaces)
    thc = Conduction(mc, heat, dict(enumerate(blocks)), T0, dT_max=20.0)
    with RunReport("contact_heat_test", purpose="contact heat into the conduction model", path=tmp_path / "contact.html") as rep:
        rc = run(mc, thc, rep)
    assert rc["Q"] == pytest.approx(ra["Q"], rel=1e-6)  # the law does not depend on the temperature: the same currents
    assert thc.energy["network"] == pytest.approx(tha.energy["network"], rel=1e-6)
    assert heat.energy["source"] == pytest.approx(rc["Q"] / 2 + thc.energy["network"], rel=1e-9)
    assert heat.energy["stored"] == pytest.approx(heat.energy["source"], rel=1e-6)
    turn = lambda T, mm: np.array([np.average(T[mm.esheet == j], weights=mm.hw[mm.esheet == j]) for j in range(nt)])
    Ta, Tc = turn(ra["T"], m), turn(rc["T"], mc)
    assert Ta[0] - T0 > 2.0 and np.all(Ta[1:] - T0 < 0.05 * (Ta[0] - T0))  # adiabatic: only the heated turn warms
    # conduction: 50 um of Kapton pass the heat on in much less than the 3 s, the four turns end at one
    # temperature, and it is the one at which they hold the heat that the adiabatic run kept in one turn
    assert np.ptp(Tc) < 1e-3 and T0 + 1.0 < Tc[0] < Ta[0] - 5.0
    assert heat.energy["stored"] == pytest.approx(tha.energy["stored"], rel=1e-6)
    names = {s_["name"]: s_["value"] for s_ in rep.rec["scalars"]}
    key = next(k for k in names if "Joule heat of the circuit network" in k)
    assert names[key] == pytest.approx(thc.energy["network"])
    assert rep.rec["inputs"]["circuit network"]["contact_heat"] == "array"


def test_a_contact_that_warms_with_its_turn_follows_the_coupled_ode():
    """One superconducting turn carrying 3 kA discharging through a contact that is a layer of copper, 20 um
    thick, at the turn's temperature: L dI/dt = -R(T) I, volume dh/dt = R(T) I^2, R(T) = rho_cu(T) d / (w 2 pi a).
    The turn goes from 20 K to 55 K and the contact's resistance rises 3.3 times, which shortens the decay: after
    half the initial time constant the current is 0.31 of its start instead of 0.61. A contact kept at its
    start value leaves twice the current. First order in the step, 0.2 % at the finer one."""
    a, w, t_cu, d, Ia = 0.05, 4e-3, 50e-6, 20e-6, 3000.0
    m = Model2D([Sheet((-w / 2, a), (w / 2, a), PowerLaw(KcConst(2e6), n=25.0), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    L, vol = float(m.M[0, 0]), 2 * np.pi * a * w * t_cu
    R = turn_contact_resistance(lambda T: copper.rho_cu(T, RRR, 0.0) * d, w, 2 * np.pi * a)
    R0 = float(R(np.array([T0]))[0])
    t_end = 0.5 * L / R0

    def rhs(t, y):
        r = float(R(np.array([float(CU.T_of_h(y[1]))]))[0])
        return [-r * y[0] / L, r * y[0] ** 2 / vol]

    sol = solve_ivp(rhs, (0, t_end), [Ia, float(CU.h(T0))], rtol=1e-10, atol=1e-8)
    I_ode, T_ode = sol.y[0, -1], float(CU.T_of_h(sol.y[1, -1]))
    assert T_ode - T0 > 30.0 and float(R(np.array([T_ode]))[0]) > 3.0 * R0 and I_ode < 0.6 * Ia * np.exp(-0.5)
    st = dict(x=m.Uinc @ np.array([Ia]), u=np.zeros(1), I=np.array([Ia]))
    err = []
    for nstep in (100, 200):
        th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
        net = TurnLadder(1, [0], R, I_T=lambda t: 0.0, T0=T0)
        r = m.run_circuit(net, t_end, state=st, record=[t_end], dt0=t_end / nstep, growth=1.0, thermal=th, scheme="euler")[-1]
        err.append((r["I"][0] / I_ode - 1.0, (r["T"][0] - T0) / (T_ode - T0) - 1.0))
        assert net.T_contact[0] == pytest.approx(r["T"][0], abs=1e-9) and net.R[0] == pytest.approx(float(R(r["T"][:1])[0]), rel=1e-12)
        assert th.energy["stored"] == pytest.approx(th.energy["network"] + r["Q"], rel=1e-9)
        assert 0.5 * L * Ia**2 - r["W"] == pytest.approx(th.energy["network"] + r["Q"] + r["Dnum"], rel=1e-8)
    assert abs(err[1][0]) < 0.005 and abs(err[1][1]) < 0.005  # measured 0.16 % and 0.14 %
    assert abs(err[1][0]) < 0.6 * abs(err[0][0]) and abs(err[1][1]) < 0.6 * abs(err[0][1])  # first order
    # The run does not depend on the last bit (0.122.38). The loop's rows are of the order of nano-volts per ampere here,
    # and the circuit step judged them closed by a threshold in amperes: the line search then cut steps by a field
    # residual at round-off, Newton took 4 to 9 iterations a pass and failed now and then, and a failed step is
    # redone at half the length for the rest of the run (growth 1). A copper table moved by 1e-13 changed the
    # current by 1.6e-3 that way, and CI and a laptop disagreed on this test. Now: two iterations a pass, always.
    seen = []
    for k in range(6):
        cu = thermal.Copper(RRR)
        cu._c = cu._c * (1.0 + 1e-13 * k)
        cu._h = np.concatenate([[0.0], np.cumsum(0.5 * (cu._c[1:] + cu._c[:-1]) * cu._dT)])
        n0, p0 = m.stats["newton"], m.stats["thermal_iterations"]
        r = m.run_circuit(TurnLadder(1, [0], R, I_T=lambda t: 0.0, T0=T0), t_end, state=st, record=[t_end], dt0=t_end / 100, growth=1.0,
                          thermal=Adiabatic(m, cu, t_cu, T0, dT_max=20.0), scheme="euler")[-1]  # fmt: skip
        seen.append((r["I"][0], m.stats["newton"] - n0, m.stats["thermal_iterations"] - p0))
    assert len({s_[1:] for s_ in seen}) == 1 and seen[0][1] == 2 * seen[0][2], seen
    assert np.ptp([s_[0] for s_ in seen]) < 1e-9 * seen[0][0]
    # the same contact frozen at its start temperature: a different answer
    th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
    r = m.run_circuit(TurnLadder(1, [0], [R0], I_T=lambda t: 0.0), t_end, state=st, record=[t_end], dt0=t_end / 200, growth=1.0, thermal=th, scheme="euler")[-1]
    assert r["I"][0] > 1.5 * I_ode
    # and without a thermal model the contact stays at T0
    net = TurnLadder(1, [0], R, I_T=lambda t: 0.0, T0=T0)
    r0 = m.run_circuit(net, t_end, state=st, record=[t_end], dt0=t_end / 200, growth=1.0, scheme="euler")[-1]
    assert r0["I"][0] == pytest.approx(r["I"][0], rel=1e-12) and net.R[0] == R0


def test_newton_cap_measures_the_superconductors_share():
    """A quenched tape carries its current in the copper, thousands of Kc: the cut of a Newton update to 2 Kc
    must not count the copper's share. Reported by a session that uses the package, 2026-12-23: one stabilised turn
    with Kc = 0.3 A/m at 55 kA/m, a resistor switched in at 1 ms, steps of 0.5 ms: 5642 Newton iterations and 103
    steps for 12, because every update was cut to 2 Kc and the steps that failed were halved.
    Tolerances: the counts are bounds with a margin (measured 25 iterations, 12 steps; the copper alone 30);
    the current against the copper sheet alone to 1e-3 (measured 3.1e-4: what 0.3 A/m of superconductor adds)."""
    from rebco_ai.circuits import Diagonal
    from rebco_ai.conductors.sheet import Ohmic, OhmicT, PowerLaw

    W, I0, cu = 0.012, 660.0, 120e-6

    def run(law, ne=1, rule="share"):
        S = [Sheet((-W / 2, 0.100), (W / 2, 0.100), law, 0, ne=ne), Sheet((-W / 2, 0.101), (W / 2, 0.101), Ohmic(1e-14), 1, ne=1)]
        m = Model2D(S, [dict(circuit=0, weight=-1.0), dict(circuit=0, weight=-1.0)], metric="axi")
        m.cut_rule = rule
        net = Diagonal({0: (0.0, 1.0, -I0)}, 1)

        def switch(state):
            net.rows_of[0] = (1.0, 2e-4, 0.0)

        rec = m.run_circuit(net, 6e-3, state=dict(x=m.uniform_state(np.array([I0])), u=np.zeros(2), I=np.array([I0])),
                            events={1e-3: switch}, dt0=5e-4, dt_max=5e-4, record_all=True)  # fmt: skip
        return m, m.stats["newton"], len(rec) - 1, rec[-1]["I"][0]

    _, _, steps_cu, I_cu = run(OhmicT.copper(cu, 100.0, 90.0))
    m, n, steps, I = run(Stabilised(KcConst(0.3), 25.0, cu, 100.0, 90.0))
    assert steps == steps_cu == 12
    assert n <= 40
    assert abs(I / I_cu - 1.0) < 1e-3
    # the measure itself: all of an update below Kc, none of it where the copper carries the current, and all
    # of it on a law without a conductance in parallel
    dK = np.full(m.Ne, 10.0 * m.kc[0])
    _, dE = m.Efield(np.full(m.Ne, 0.2 * m.kc[0]))
    assert m._cap_ratio(dK, dE) == pytest.approx(10.0, rel=1e-6)
    _, dE = m.Efield(np.full(m.Ne, 1e5 * m.kc[0]))
    assert m._cap_ratio(dK, dE) < 1e-3
    mp = run(PowerLaw(KcConst(1e5), 25.0))[0]
    _, dE = mp.Efield(np.full(mp.Ne, 1.2e5))
    assert mp._cap_ratio(np.full(mp.Ne, 3e5), dE) == pytest.approx(3.0, rel=1e-12)
    # the 3D model's rule (``cut_rule="carried"``: against the current carried) lets the quenched tape go as well,
    # in the same iterations; on a law without a conductance in parallel it is the same number
    _, n3, steps3, I3 = run(Stabilised(KcConst(0.3), 25.0, cu, 100.0, 90.0), rule="carried")
    assert (n3, steps3) == (n, steps) and I3 == pytest.approx(I, rel=1e-9)
    mp.cut_rule = "carried"
    assert mp._cap_ratio(np.full(mp.Ne, 3e5), dE, np.full(mp.Ne, 1.2e5)) == pytest.approx(3.0, rel=1e-12)
