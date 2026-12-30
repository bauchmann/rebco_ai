"""One Newton loop per model, with what closes the circuit as its border (0.122.47): ``Model2D._newton``,
``Model3D._newton`` and ``StrandDynamics._newton`` each serve the step with prescribed currents and the step with
a circuit or a network. A network whose only row prescribes the current must then give the step without one."""

import numpy as np
import pytest

from rebco_ai.circuits import Diagonal
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.materials.critical_current import KcConst


def test_2d_a_network_that_prescribes_the_current_gives_the_step_without_one():
    """Row I - 60 A = 0 (alpha = 0, beta = 1): the bordered iteration must reach the state of ``step`` with 60 A.
    Both stop when the update is below 1e-8 of the current scale, so the states agree to about 1e-7 of the largest
    entry; measured, they agree to rounding (2e-16). The bound is 1e-6."""
    m = Model2D([Sheet((-2e-3, 0.0), (2e-3, 0.0), PowerLaw(KcConst(3e4), 30.0), group=0, ne=24)], [dict(circuit=0, weight=1.0)])
    x0 = np.zeros(m.N)
    xa, ua, ia = m.step(x0, 0.0, 0.1, m.group_currents(np.array([60.0])))
    xb, ub, Ib, _, Vb, ib = m.step_net(x0, 0.0, 0.1, np.zeros(1), Diagonal({0: (0.0, 1.0, -60.0)}, m.nc), np.zeros(1), np.zeros(0))
    assert ia["ok"] and ib["ok"] and Ib[0] == pytest.approx(60.0, rel=1e-9)
    assert np.abs(xb - xa).max() < 1e-6 * np.abs(xa).max() and np.abs(ub - ua).max() < 1e-6 * np.abs(ua).max()
    assert Vb[0] == pytest.approx(m.circuit_voltage(ua, np.array([60.0]), np.zeros(1), 0.1)[0], rel=1e-6)


def test_3d_a_network_that_prescribes_the_current_gives_the_step_without_one():
    """The same in 3D, a strip with a terminal and 30 A of its 100 A: the bordered iteration (no line search) and
    the plain one (with it) reach one state: measured to rounding (4e-16); the bound is 1e-6. (On this one step from
    rest the bordered iteration takes 3 iterations and the plain one 28; in 2D 22 and 12. Not explained, and not a
    statement about runs, whose steps are short: ALGORITHMS, 0.122.47.)"""
    m = Model3D(rect_mesh(np.linspace(0, 4e-3, 9), np.linspace(0, 20e-3, 21), open_ends=True), PowerLaw(KcConst(2.5e4), 25.0))
    x0, B0, dt = np.zeros(m.N + m.nt), np.zeros(3), 0.1
    xa, ia = m.step(x0, B0, B0, dt, I_new=np.array([30.0]))
    xb, Ib, _, Vb, ib = m.step_net(x0, B0, B0, dt, Diagonal({0: (0.0, 1.0, -30.0)}, m.nc), dt, np.zeros(1), np.zeros(1), np.zeros(0))
    assert ia["ok"] and ib["ok"] and Ib[0] == pytest.approx(30.0, rel=1e-9) and ib["r3"] < 1e-9
    assert np.abs(xb - xa).max() < 1e-6 * np.abs(xa).max()
    assert Vb[0] == pytest.approx(ia["V"][0], rel=1e-5, abs=1e-12)


def test_every_step_of_a_model_goes_through_its_one_loop(monkeypatch):
    """``step`` and ``step_net`` are callers of ``_newton`` in both sheet models, and the strand model's solves with
    a drive and with a network are callers of its ``_newton``."""
    from rebco_ai.em2d.strands import StrandDynamics, StrandOperators, _Windings

    calls = []
    for cls in (Model2D, Model3D, StrandDynamics):
        orig = cls._newton

        def spy(self, *a, _orig=orig, _name=cls.__name__, **k):
            border = a[3] if _name != "Model3D" else a[-1]
            calls.append((_name, "plain" if border is None else "border" if _name != "StrandDynamics" else type(border).__name__))
            return _orig(self, *a, **k)

        monkeypatch.setattr(cls, "_newton", spy)
    test_2d_a_network_that_prescribes_the_current_gives_the_step_without_one()
    test_3d_a_network_that_prescribes_the_current_gives_the_step_without_one()
    sd = StrandDynamics(StrandOperators([[0.0, 0.0]], 4e-4), lambda t: (np.array([[0.0, 0.5 * t]]), np.zeros(1)), tau=0.02)
    sd.run(np.linspace(0.0, 0.01, 3))
    assert calls[:4] == [("Model2D", "plain"), ("Model2D", "border"), ("Model3D", "plain"), ("Model3D", "border")]
    assert calls[4:] and set(calls[4:]) == {("StrandDynamics", "_Scalar")}
    assert _Windings.search is False  # the strands' border for a network: no line search, as in 3D


def test_3d_the_start_value_search_of_a_network_step_is_an_option():
    """``Model3D.net_start``: a step with a network starts between the last state and the extrapolated one where the
    field residual is smallest, as the step without a network always did (``_start``); off by default, the bordered
    step then starts at the extrapolated state. A strip driven by a voltage source through a resistor to 1.2 of its
    critical current, 50 steps: the same current and loss (1e-6 asked; measured equal to rounding) in
    fewer Newton iterations (measured 85 against 104; with 100 steps 140 against 158, compressed 410 against 495;
    one to three fewer without the search since the bordered loop ends on a residual at rounding)."""
    res = {}
    for on in (False, True):
        m = Model3D(rect_mesh(np.linspace(0, 4e-3, 13), np.linspace(0, 40e-3, 41), open_ends=True), PowerLaw(KcConst(2.5e4), 25.0))
        assert m.net_start is False
        m.net_start = on
        r = m.run(None, 2.0, dt_max=0.04, record=[2.0], network=Diagonal({0: (1.0, 1e-5, -1.2e-3)}, m.nc))[-1]
        res[on] = (r["circuit_current"][0], r["Qtr"], m.stats["newton"], m.nsteps)
    assert res[True][0] == pytest.approx(res[False][0], rel=1e-6) and res[True][1] == pytest.approx(res[False][1], rel=1e-6)
    assert res[True][3] == res[False][3] and res[True][2] < res[False][2]


def test_3d_the_supplys_work_is_not_booked_across_a_corner_of_the_current():
    """A strip with a terminal, ramped to 70 % of its critical current in 1 s and held for 1 s. At the corner the
    terminal's voltage falls by a factor of ten (the inductive part goes), so the trapezoid of I V over the step
    after it must not start from the value before: that step is booked from its end, as ``Model2D`` does
    (0.122.48). The check is the balance of the second-order scheme, work of the supply = change of the field
    energy + loss: at the end of the hold it is off by 5.0e-4 of the loss (2.8e-4 at half the steps); before, by
    1.6e-2 and 8e-3, all of it made in the one step after the corner. Asserted: 2e-3."""
    m = Model3D(rect_mesh(np.linspace(0, 4e-3, 13), np.linspace(0, 40e-3, 21), open_ends=True), PowerLaw(KcConst(2.5e4), 25.0))
    out = m.run(None, 2.0, currents=lambda t: np.array([70.0 * min(t, 1.0)]), breakpoints=[1.0], record=[1.0, 2.0], dt_max=0.02)
    for r in out:
        balance = r["Wexttr"] + r["Wsrctr"] - r["W"] - r["Qtr"] - r["Qctr"] - r["Qvtr"]
        assert abs(balance) < 2e-3 * r["Qtr"]


def test_3d_a_network_step_ends_when_its_residual_is_at_rounding():
    """The bordered loop ended only on a small update: below 1e-8 Kc. With a compressed operator the linear solver
    stops at an absolute floor (``krylov_compressed["floor"]`` = 1e-13 of the residual's scale), and on a
    no-insulation pancake the update computed from a residual at that floor is 1e-8 to 4e-8 Kc: the iteration had
    converged after 2 or 3 updates and went on until an update fell below by chance, or to maxit and a rejected
    step. The plain step leaves through ``_residual_at_rounding``; the border has that test now, with the
    network's rows in it (``_NetBorder.at_rounding``).
    The pancake of ``benchmarks.pancake3d`` with 6 turns (1018 unknowns), charged through 1 mohm by a source
    ramped at 13 mV/s, 2 s with steps of at most 0.5 s. Measured: 4 steps, none redone, 7 Newton iterations
    (before: 7 to 9 steps, 2 or 3 redone, 140 to 321 iterations, from run to run of the same code with what the
    Kc passes started from). Asked: no step redone and at most 3 iterations a step.
    Against the loop without the test and the solver's floor at 1e-15 (13 iterations, the same 4 steps): current
    5e-10, voltage 2e-8, field at the centre 1.6e-7, state 1.5e-7 of its largest entry; asked 1e-7, 1e-6, 1e-5,
    1e-5 (the test stops at 1e-10 of the rows' terms, the floor leaves 0.6e-11 to 2.5e-11)."""
    from rebco_ai.benchmarks import pancake3d as P3
    from rebco_ai.em3d import model as M3

    class Ramped(Diagonal):
        def rows(self, t, dt, V, I, z, z_old):
            r, jV, jI, jz = super().rows(t, dt, V, I, z, z_old)
            r[0] -= 0.13 * min(t / 10.0, 1.0)
            return r, jV, jI, jz

    def charge(floor):
        m, info = P3.build(n_az=12, n_z=2, turns=6, compress=dict(pc_factor=0.5), near_factor=2.0)
        m.krylov_compressed["floor"] = floor
        r = m.run(None, 2.0, record=[2.0], dt_max=0.5, electrode_currents=lambda t: np.zeros(2), network=Ramped({m.nt: (1.0, 1e-3, 0.0)}, m.nc))[-1]
        return m, r, float(m.field_at(r["x"], info["centre"])[0, 2])

    m, r, bz = charge(1e-13)
    assert m.nrej == 0 and m.stats["newton"] <= 3 * m.nsteps and m.nsteps == 4
    orig = M3._NetBorder.at_rounding
    M3._NetBorder.at_rounding = lambda self, r, tol=0.0: False
    try:
        m0, r0, bz0 = charge(1e-15)
    finally:
        M3._NetBorder.at_rounding = orig
    assert m0.nsteps == m.nsteps and m0.nrej == 0
    c = m.nt
    assert r["circuit_current"][c] == pytest.approx(r0["circuit_current"][c], rel=1e-7)
    assert r["circuit_voltage"][c] == pytest.approx(r0["circuit_voltage"][c], rel=1e-6)
    assert bz == pytest.approx(bz0, rel=1e-5)
    assert np.abs(r["x"] - r0["x"]).max() < 1e-5 * np.abs(r0["x"]).max()


def test_3d_the_rounding_test_of_a_network_step_counts_the_networks_rows():
    """From rest the field residual is zero whatever the network asks: a step is at rounding only if the network's
    rows are too. A strip at rest closed by a row that holds for no current (I = 0, or a resistor alone) takes no
    iteration; with a voltage source in the row it iterates and ends with the row satisfied (measured: 2
    iterations, the row at 0.0 V exactly; asked 1e-12 of the source's 1e-4 V)."""
    m = Model3D(rect_mesh(np.linspace(0, 4e-3, 9), np.linspace(0, 20e-3, 21), open_ends=True), PowerLaw(KcConst(2.5e4), 25.0))
    x0, B0 = np.zeros(m.N + m.nt), np.zeros(3)
    for row in ((0.0, 1.0, 0.0), (1.0, 1e-5, 0.0)):
        x, Ic, _, V, info = m.step_net(x0, B0, B0, 0.1, Diagonal({0: row}, m.nc), 0.1, np.zeros(1), np.zeros(1), np.zeros(0))
        assert info["ok"] and info["newton"] == 0 and not np.any(x) and Ic[0] == 0.0
    x, Ic, _, V, info = m.step_net(x0, B0, B0, 0.1, Diagonal({0: (1.0, 1e-5, -1e-4)}, m.nc), 0.1, np.zeros(1), np.zeros(1), np.zeros(0))
    assert info["ok"] and info["newton"] >= 1 and Ic[0] > 1.0 and info["r3"] < 1e-16
    assert V[0] + 1e-5 * Ic[0] == pytest.approx(1e-4, rel=1e-12)
