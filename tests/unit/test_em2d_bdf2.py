"""The second-order time integration of ``Model2D.run`` and ``run_circuit`` (``scheme="bdf2"``).

BDF2 replaces d/dt y = (y_new - y_old) / dt by a0 (y_new - y*) / dt with y* a combination of the last two
states, for everything the equations differentiate: the currents (M x), the yoke's reaction potential, the
applied potential and the circuit currents through lumped inductances. Each of those terms is tested by a case
in which it carries the dynamics: if one of them stayed at implicit Euler, that case would converge at first
order. Order is asked as "halving the step divides the error by more than 3" (4 in the limit, 2 for Euler).

References are closed forms (L-R decays), or the same model with much finer steps (nonlinear cases, where
the reference's own error is below a tenth of the tolerance asked). Magnitudes: `docs/dev/PROFILE_2D.md`,
"A second-order integrator"; the numbers in the comments were measured on a MacBook (ARM).
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import hts14
from rebco_ai.circuits import Diagonal, TurnLadder, turn_contact_resistance
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.linalg.stepctl import bdf2_as_euler
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.post.report import RunReport
from rebco_ai.quench.sheets2d import Adiabatic

W, NT = 4e-3, 5
RAD = 0.02 + np.arange(NT) * 0.15e-3
SC = PowerLaw(KcConst(2e5), n=25.0)
CU = thermal.Copper(50.0)


def pancake(series=False, ne=8):
    sheets = [Sheet((0.2e-3, RAD[j]), (0.2e-3 + W, RAD[j]), SC, group=j, ne=ne, grade=0.5) for j in range(NT)]
    return Model2D(sheets, [dict(circuit=0 if series else j, weight=1.0) for j in range(NT)], images=log2d.Images.half_even_x(), metric="axi")


def test_coefficients_differentiate_a_parabola_exactly():
    assert bdf2_as_euler(0.1, 0.1) == pytest.approx((4.0 / 3.0, -1.0 / 3.0, 1.5))
    for dt, dtp in ((0.1, 0.1), (0.3, 0.2), (0.05, 0.4), (0.2, 0.1)):
        c1, c2, a0 = bdf2_as_euler(dt, dtp)
        y = lambda t: 2.0 - 3.0 * t + 0.7 * t * t
        t1 = 1.3
        assert c1 + c2 == pytest.approx(1.0)
        assert a0 * (y(t1) - (c1 * y(t1 - dt) + c2 * y(t1 - dt - dtp))) / dt == pytest.approx(-3.0 + 1.4 * t1, rel=1e-12)


def ring(lumped=0.0):
    a, w, rho = 0.4, 2e-3, 1e-6
    m = Model2D([Sheet((0.0, a - 0.5 * w), (0.0, a + 0.5 * w), Ohmic(rho), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    m.Llump[0, 0] = lumped * float(m.M[0, 0])
    return m, (1.0 + lumped) * float(m.M[0, 0]) / (rho * 2.0 * np.pi * a / w)


@pytest.mark.parametrize("lumped", [0.0, 3.0], ids=["field inductance", "three quarters of the inductance lumped"])
@pytest.mark.parametrize("growth", [1.0, 1.15])
def test_shorted_ring_decays_at_second_order(lumped, growth):
    """I = I0 exp(-t / tau), tau = (L + L_lumped) / R. With a lumped inductance most of the dynamics is in the
    circuit-current term of the voltage; with growing steps the variable-step coefficients are exercised."""
    m, tau = ring(lumped)
    st = dict(x=m.Uinc @ np.array([100.0]), u=np.zeros(1), I=np.array([100.0]))
    err = {}
    for scheme in ("euler", "bdf2"):
        for n in (20, 40):
            r = m.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), 2.0 * tau, state=st, record=[2.0 * tau], dt0=2.0 * tau / n if growth == 1.0 else 0.2 * tau / n,
                              growth=growth, dt_max=2.0 * tau / n, scheme=scheme)[-1]  # fmt: skip
            err[scheme, n] = r["I"][0] / (100.0 * np.exp(-2.0)) - 1.0
    # measured: 0.09 % and 0.02 % with uniform steps, 0.52 % and 0.15 % with growing ones; Euler 9.8 % and 5.0 %
    assert abs(err["bdf2", 20]) < 0.01 and abs(err["bdf2", 40]) < 0.003
    assert abs(err["bdf2", 40]) < abs(err["bdf2", 20]) / 3.0
    assert abs(err["euler", 40]) > abs(err["euler", 20]) / 2.5 and abs(err["bdf2", 40]) < 0.1 * abs(err["euler", 40])


def test_current_ramp_of_a_superconducting_pancake():
    """Turns in series ramped to 0.75 Ic in 1 s and held 1 s. Loss at the end of the ramp against 400 steps per
    second (itself within 0.002 % of 1600): BDF2 with the trapezoid book -0.39 % at 20 steps and -0.17 % at 40
    (-0.05 %, -0.014 % at 80 and 160: second order once the steps resolve the penetration); implicit Euler at
    20 steps +2.2 % (its own book) and -7.5 % (trapezoid). The supply's work less the stored energy and the
    loss, which the second-order books leave open, tells how far off the loss is."""
    cur = lambda t: np.array([600.0 * min(t, 1.0)])

    def run(scheme, n):
        m = pancake(series=True)
        return m, m.run(cur, 2.0, breakpoints=[1.0], record=[1.0, 2.0], dt_max=1.0 / n, dt_plateau=(1.0 / n, 1.0), scheme=scheme, dt_corner=False)

    ref = run("bdf2", 400)[1]
    m20, b20 = run("bdf2", 20)
    _, b40 = run("bdf2", 40)
    m_e, e20 = run("euler", 20)
    e = lambda out, k=0: out[k]["Qtr"] / ref[k]["Qtr"] - 1.0
    assert abs(e(b20)) < 0.006 and abs(e(b40)) < abs(e(b20)) / 2.0
    assert abs(e(e20)) > 10 * abs(e(b20)) and abs(e20[0]["Q"] / ref[0]["Qtr"] - 1.0) > 4 * abs(e(b20))
    assert m20.nsteps == m_e.nsteps == 40 and abs(m20.stats["newton"] - m_e.stats["newton"]) <= 0.1 * m_e.stats["newton"]  # no dearer
    # After the hold: +2.6 % and +1.0 %. The relaxation behind the corner is fastest at its start and these
    # steps are uniform (dt_corner=False): it needs short steps there in any scheme, which BDF2 takes by
    # default since 0.39.0.
    assert abs(e(b40, 1)) < 0.02 and abs(e(b40, 1)) < abs(e(b20, 1))
    # the energy balance of the second-order books: +0.47 % and +0.10 % of the loss. Euler's rectangle books
    # close exactly by construction (with Dnum), which says nothing about their accuracy.
    bal = lambda out: (out[0]["Wsrctr"] - out[0]["W"] - out[0]["Qtr"]) / ref[0]["Qtr"]
    assert abs(bal(b20)) < 0.01 and abs(bal(b40)) < abs(bal(b20)) / 3.0 and abs(bal(ref)) < 1e-4
    assert np.isnan(b20[0]["Dnum"]) and np.isfinite(e20[0]["Dnum"])
    assert e20[0]["Wsrc"] == pytest.approx(e20[0]["Q"] + e20[0]["W"] + e20[0]["Dnum"], rel=1e-7)
    with pytest.raises(ValueError, match="'euler' or 'bdf2'"):
        m20.run(cur, 0.1, scheme="trapezoid")


def test_a_short_first_step_after_the_corner():
    """``dt_corner``: the step right after every breakpoint, growing from there. The loss of the hold alone
    (the relaxation after the ramp has ended) against 400 steps per second, at 10, 20 and 50 steps per second:
    uniform steps +19 % in either scheme at 10; with a first step of a twentieth, growing by 1.3, BDF2
    -4.6 %, -2.1 %, -0.7 % and implicit Euler's trapezoid book -1.4 %, +1.0 %, +1.6 % (not converging: a
    cancellation). With ``dt_corner=False`` (and with implicit Euler by default) a plateau continues with the
    ramp's step, whatever dt_plateau says; BDF2 takes the twentieth by default."""
    cur = lambda t: np.array([600.0 * min(t, 1.0)])

    def hold(scheme, n, corner):
        m, ts = pancake(series=True), []
        out = m.run(cur, 2.0, breakpoints=[1.0], record=[1.0, 2.0], dt_max=1.0 / n, dt_plateau=(1.0 / n, 1.3), scheme=scheme, dt_corner=corner,
                    callback=lambda mm, x, t: ts.append(t))  # fmt: skip
        d = np.diff([0.0, *ts])
        k = int(np.argmin(np.abs(np.array(ts) - 1.0)))
        return out[1]["Qtr"] - out[0]["Qtr"], d[: k + 1], d[k + 1 :]

    ref = hold("bdf2", 400, 0.0025)[0]
    plain, ramp_steps, hold_steps = hold("bdf2", 10, False)
    np.testing.assert_allclose(ramp_steps, 0.1, rtol=1e-9)
    np.testing.assert_allclose(hold_steps, 0.1, rtol=1e-9)  # dt_plateau[0] is not a restart
    auto, ramp_steps, hold_steps = hold("bdf2", 10, None)  # the default with BDF2 since 0.39.0: a twentieth of the step
    np.testing.assert_allclose(ramp_steps, 0.1, rtol=1e-9)
    np.testing.assert_allclose(hold_steps[:3], [0.005, 0.0065, 0.00845], rtol=1e-9)
    assert hold_steps.max() <= 0.1 + 1e-12 and abs(auto / ref - 1.0) < 0.06
    np.testing.assert_allclose(hold("euler", 10, None)[2], 0.1, rtol=1e-9)  # implicit Euler keeps its uniform steps
    b10, ramp_steps, hold_steps = hold("bdf2", 10, 0.005)
    np.testing.assert_allclose(ramp_steps, 0.1, rtol=1e-9)  # the run does not start with it
    np.testing.assert_allclose(hold_steps[:3], [0.005, 0.0065, 0.00845], rtol=1e-9)
    assert hold_steps.max() <= 0.1 + 1e-12
    b20 = hold("bdf2", 20, 0.0025)[0]
    assert abs(plain / ref - 1.0) > 0.15 and abs(b10 / ref - 1.0) < 0.06 and abs(b20 / ref - 1.0) < abs(b10 / ref - 1.0) / 1.8


def test_with_the_yoke_and_field_dependent_critical_current():
    """The 14 T block coil, one line per cable, its first 600 s: the yoke's reaction potential and Kc(B) are in
    the step. Against steps of 2.5 s the loss is -1.75 % with steps of 40 s and -0.40 % with 20 s (second
    order); implicit Euler at 20 s -1.8 % (its own book) and -8.0 % (trapezoid). The loss is 0.5 % of the
    stored energy here, so the energy balance, a difference of large numbers, is a coarse witness: -8 % and
    -2.1 % of the loss, five times the loss's own error, falling with it."""
    cur = lambda t: np.array([hts14.RAMP_RATE * t])

    def run(scheme, dt):
        r = hts14.build(n_lines=1, ne=6).run(cur, 600.0, record=[600.0], dt_max=dt, dt_plateau=(dt, 1.0), scheme=scheme)[-1]
        return r["Qtr"], r["Q"], 1e4 * r["C"][2].real / r["C"][0].real, (r["Wsrctr"] - r["Wtot"] - r["Qtr"]) / r["Qtr"]

    ref, b40, b20, e20 = run("bdf2", 2.5), run("bdf2", 40.0), run("bdf2", 20.0), run("euler", 20.0)
    err = lambda r: r[0] / ref[0] - 1.0
    assert abs(err(b40)) < 0.03 and abs(err(b20)) < abs(err(b40)) / 3.0
    assert abs(err(b20)) < abs(err(e20)) / 10.0 and abs(err(b20)) < abs(e20[1] / ref[0] - 1.0) / 3.0
    assert abs(b20[2] - ref[2]) < abs(e20[2] - ref[2]) / 2.0  # the sextupole too: 0.005 against 0.021 units
    assert abs(b20[3]) < 0.04 and abs(b20[3]) < abs(b40[3]) / 3.0 and abs(ref[3]) < 1e-3  # the balance, with the yoke's energy in it


def test_an_applied_field_ramp_is_differentiated_at_second_order():
    """A normal-conducting band in a field ramped as t^2: the induced current follows the exact solution of
    L dI/dt + R I = -dPhi/dt only if the applied potential is differenced like everything else."""
    a, w, rho = 0.4, 2e-3, 1e-6
    m = Model2D([Sheet((0.0, a - 0.5 * w), (0.0, a + 0.5 * w), Ohmic(rho), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    L, R = float(m.M[0, 0]), rho * 2.0 * np.pi * a / w
    tau, k = L / R, 0.3
    m.Bext = lambda t: (k * t * t, 0.0)  # B_z; flux through the ring pi a^2 k t^2 (the band has no radial width to speak of)
    t_end = 2.0 * tau
    # L I' + R I = -2 c t with c = pi a^2 k (1 + w^2 / (12 a^2)), I(0) = 0: I = -(2 c / R) (t - tau (1 - exp(-t / tau)))
    c = np.pi * k * (a * a + w * w / 12.0)
    exact = -(2.0 * c / R) * (t_end - tau * (1.0 - np.exp(-t_end / tau)))
    err = {}
    for scheme in ("euler", "bdf2"):
        for n in (20, 40):
            r = m.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), t_end, record=[t_end], dt0=t_end / n, growth=1.0, scheme=scheme)[-1]
            err[scheme, n] = r["I"][0] / exact - 1.0
    assert abs(err["bdf2", 40]) < 2e-3 and abs(err["bdf2", 40]) < abs(err["bdf2", 20]) / 3.0
    assert abs(err["euler", 40]) > 10 * abs(err["bdf2", 40])


def test_thermal_model_receives_the_trapezoid_of_the_powers():
    """One turn discharging through its contact, heating itself (closed form as in test_em2d_quench). With
    BDF2 the heat of a step is the mean of the powers at its two ends, so that the thermal book IS the
    trapezoid book of the currents; 50 steps are then closer than implicit Euler with 200."""
    a, w, t_cu, Ia, Rc, T0 = 0.05, 4e-3, 50e-6, 1000.0, 2e-6, 20.0
    m = Model2D([Sheet((-w / 2, a), (w / 2, a), PowerLaw(KcConst(1e6), n=25.0), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    L, vol = float(m.M[0, 0]), 2 * np.pi * a * w * t_cu
    t_end = L / Rc
    T_exact = float(CU.T_of_h(CU.h(T0) + 0.5 * L * Ia**2 * (1.0 - np.exp(-2.0)) / vol))
    st = dict(x=m.Uinc @ np.array([Ia]), u=np.zeros(1), I=np.array([Ia]))
    err = {}
    for scheme, n in (("euler", 200), ("bdf2", 50), ("bdf2", 100)):
        th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
        net = TurnLadder(1, [0], [Rc], I_T=lambda t: 0.0)
        r = m.run_circuit(net, t_end, state=st, record=[t_end], dt0=t_end / n, growth=1.0, thermal=th, scheme=scheme)[-1]
        err[scheme, n] = (r["T"][0] - T0) / (T_exact - T0) - 1.0
        if scheme == "bdf2":
            assert th.energy["network"] == pytest.approx(r["Enet"]["contacts"], rel=1e-9)  # one copy: the same book
            assert th.energy["source"] == pytest.approx(r["Qtr"] + r["Enet"]["contacts"], rel=1e-9)
            assert th.energy["stored"] == pytest.approx(th.energy["source"], rel=1e-9)
            assert 0.5 * L * Ia**2 - r["W"] == pytest.approx(th.energy["stored"], rel=5e-3)  # the field's energy, to the scheme's accuracy
    assert abs(err["bdf2", 50]) < abs(err["euler", 200]) and abs(err["bdf2", 100]) < abs(err["bdf2", 50]) / 3.0
    assert abs(err["bdf2", 100]) < 1e-3


def test_discharge_switched_by_an_event(tmp_path):
    """A no-insulation pancake charged through its contacts, then opened by an event (which restarts the books
    and the second-order history): the heat in contacts and tapes against the field energy released.
    With steps growing by 1.3 from 5 ms: BDF2 +4.6 %, implicit Euler -12.7 % (its own book) and +17.3 %."""
    R = turn_contact_resistance(1e-8, W, 2 * np.pi * RAD)
    res = {}
    for scheme in ("euler", "bdf2"):
        m = pancake()
        net = TurnLadder(m.nc, range(NT), R, mult=2, I_T=lambda t: 150.0 * min(t / 0.5, 1.0))

        def opened(state, net=net):
            net.supply(lambda t: 0.0)

        with RunReport("bdf2_test", purpose="discharge of a pancake", path=tmp_path / f"{scheme}.html") as rep:
            charged, end = m.run_circuit(net, 3.0, breakpoints=[0.5], events={0.8: opened}, record=[0.8, 3.0], dt0=5e-3, growth=1.3,
                                         dt_max=lambda t: 0.01 if t < 0.8 else 0.2, scheme=scheme, report=rep)  # fmt: skip
        released = charged["W"] - end["W"]
        trap = (end["Qtr"] - charged["Qtr"]) + (end["Enet"]["contacts"] - charged["Enet"]["contacts"])
        res[scheme] = trap / released - 1.0
        assert rep.rec["solver"]["stepping"]["scheme"] == scheme and end["W"] < 0.01 * charged["W"]
        books = next(r_ for r_ in rep.rec["results"] if r_["title"] == "Energy books")
        assert ("trapezoid books only" in books["note"]) == (scheme == "bdf2")  # a second-order report shows no rectangle book
    assert abs(res["bdf2"]) < 0.07 and abs(res["euler"]) > 2.0 * abs(res["bdf2"])


def test_error_driven_steps_with_the_second_order_scheme():
    """``lte`` estimates the error of the scheme that is running: second order with BDF2 (since 0.43.0; before,
    implicit Euler's estimate for both, which took the same steps for either). At the same tolerance BDF2 now
    takes 19 steps where implicit Euler takes 48, and ends at 1.8 % where Euler ends at 4.5 %."""
    m, tau = ring()
    st = dict(x=m.Uinc @ np.array([100.0]), u=np.zeros(1), I=np.array([100.0]))
    err = {}
    for scheme in ("euler", "bdf2"):
        r = m.run_circuit(Diagonal({0: (1.0, 0.0, 0.0)}, 1), 2.0 * tau, state=st, record=[2.0 * tau], dt0=1e-3 * tau, lte=dict(rtol=1e-3), scheme=scheme)[-1]
        err[scheme] = (abs(r["I"][0] / (100.0 * np.exp(-2.0)) - 1.0), m.nsteps)
    assert err["bdf2"][0] < 0.5 * err["euler"][0] and err["bdf2"][1] <= 0.5 * err["euler"][1]


def test_the_conduction_variant_takes_the_same_source():
    """A copper strip at constant current with the heat-conduction model (nothing to conduct to): what the heat
    model receives over the run is the trapezoid book of the loss, as in the adiabatic variant. The heat
    model's own time integration stays implicit Euler."""
    from rebco_ai.conductors.sheet import OhmicT
    from rebco_ai.quench.sheets2d import Conduction
    from rebco_ai.thermal import Block, HeatModel, mesh

    w, tcu, T0, ne = 4e-3, 20e-6, 20.0, 6
    m = Model2D([Sheet((-w / 2, 0.0), (w / 2, 0.0), OhmicT.copper(tcu, 50.0, T0), group=0, ne=ne)], [dict(circuit=0, weight=1.0)])
    p, el = mesh.line((-w / 2, 0.0), (w / 2, 0.0), ne)
    blk = Block(el, CU, weight=tcu, name="tape")
    heat = HeatModel(p, [blk])
    th = Conduction(m, heat, {0: blk}, T0, dT_max=50.0)
    r = m.run(lambda t: np.array([400.0]), 2e-3, dt_max=2e-5, dt_plateau=(2e-5, 1.0), record=[2e-3], thermal=th, scheme="bdf2")[-1]
    assert r["T"].mean() - T0 > 20.0
    assert heat.energy["source"] == pytest.approx(r["Qtr"], rel=1e-9) and heat.energy["source"] != pytest.approx(r["Q"], rel=1e-3)
    assert heat.energy["stored"] == pytest.approx(heat.energy["source"], rel=1e-8)


def test_the_networks_heat_and_its_loss_book_stay_one_through_a_jump_of_the_terminal_current():
    """One turn with its contact, held at 1000 A through the terminal and then cut off at a BREAKPOINT (not an
    event): the contact's current jumps from nothing to the turn's whole current. The step after the breakpoint
    books the network from its end (0.122.47), and the heat the network gives the conductor takes the same rule
    (0.122.48), so the thermal book is the loss book to rounding (1e-9 asked). Before, the loss book was booked
    from the step's end and the heat by the trapezoid from the power before the jump: half a step's heat apart."""
    a, w, t_cu, Ia, Rc, T0 = 0.05, 4e-3, 50e-6, 1000.0, 2e-6, 20.0
    m = Model2D([Sheet((-w / 2, a), (w / 2, a), PowerLaw(KcConst(1e6), n=25.0), group=0, ne=1)], [dict(circuit=0, weight=1.0)], metric="axi")
    tau = float(m.M[0, 0]) / Rc
    th = Adiabatic(m, CU, t_cu, T0, dT_max=20.0)
    net = TurnLadder(1, [0], [Rc], I_T=lambda t: Ia if t <= 0.2 * tau else 0.0)
    st = dict(x=m.Uinc @ np.array([Ia]), u=np.zeros(1), I=np.array([Ia]))
    out = m.run_circuit(net, 1.2 * tau, state=st, breakpoints=[0.2 * tau], record=[0.2 * tau, 1.2 * tau], dt0=tau / 50, growth=1.0, thermal=th)
    held, r = out
    assert held["Enet"]["contacts"] < 1e-6 * r["Enet"]["contacts"] and r["T"][0] - T0 > 1.0  # nothing while held, then the discharge
    assert th.energy["network"] == pytest.approx(r["Enet"]["contacts"], rel=1e-9)
    assert th.energy["stored"] == pytest.approx(r["Qtr"] + r["Enet"]["contacts"], rel=1e-9)
