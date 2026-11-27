"""The default time integration is BDF2 (decision D16, in force since 0.38.0), and what that means in 3D: the
loss of a ramp at second order, the trapezoid books of the works for a balance, and the one thing it does not
repair: the relaxation right after a corner needs short first steps in either scheme (``dt_corner``)."""

import inspect

import numpy as np
import pytest

from rebco_ai.em2d import Model2D
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import Ohmic, PowerLaw

strip = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-6e-3, 6e-3, 25))


def test_the_default_scheme_is_bdf2():
    for f in (Model2D.run, Model2D.run_circuit, Model3D.run):
        assert inspect.signature(f).parameters["scheme"].default == "bdf2"
    m = Model3D(strip(), Ohmic(2e-6))
    r = m.run(lambda t: np.array([0.0, 0.0, 0.02 * t]), 0.01, dt_max=1e-3, record=[0.01])[-1]
    assert np.isnan(r["Dnum"])  # the numerical dissipation is implicit Euler's book: not defined here


def test_second_order_on_a_smooth_linear_case():
    """An ohmic strip (time constant about 2.5 ms) in a field pulse B0 sin^2(pi t / T) of 20 ms: the loss
    against 320 steps of BDF2. BDF2: +5.3 %, +1.4 %, +0.37 % with 20, 40, 80 steps (a quarter per halving);
    implicit Euler: -3.6 %, -1.6 %, -0.74 % (a half). Below about 30 steps per pulse Euler is the closer one."""
    T = 0.02
    B = lambda t: np.array([0.0, 0.0, 0.02 * np.sin(np.pi * t / T) ** 2])
    loss = lambda n, scheme: Model3D(strip(), Ohmic(2e-6)).run(B, T, record=[T], dt_max=T / n, scheme=scheme)[-1]["Qtr"]
    ref = loss(320, "bdf2")
    e2 = [abs(loss(n, "bdf2") / ref - 1.0) for n in (40, 80)]
    e1 = [abs(loss(n, "euler") / ref - 1.0) for n in (40, 80)]
    assert e2[1] < 0.3 * e2[0] and e2[1] < 5e-3
    assert 0.4 * e1[0] < e1[1] < 0.6 * e1[0] and e1[1] > 1.5 * e2[1]


def test_power_law_ramp_and_hold_needs_short_steps_after_the_corner():
    """A superconducting strip (n = 25) in a field ramp of 50 ms and a hold of 50 ms, loss at the end against 80
    steps with short steps after the corner (8.39e-6 J; 640 steps: 8.41e-6).
    With ``dt_corner`` (a twentieth of the step): BDF2 -0.2 % with 10 steps, implicit Euler -11 %.
    Without it BDF2 is +14 %: the ramp is right (-2 %, Euler -21 %) but the trapezoid of the power over the
    long first step of the hold, where it falls steeply, is far too large; Euler's -2 % there is its two errors
    cancelling. The balance of the trapezoid books shows which is which."""
    Bf = lambda t: np.array([0.0, 0.0, 0.02 * min(t / 0.05, 1.0)])

    def run(n, scheme, corner):
        m = Model3D(strip(), PowerLaw(KcConst(2.5e4), n=25.0))
        out = m.run(Bf, 0.1, breakpoints=[0.05], record=[0.05, 0.1], dt_max=0.1 / n, dt_corner=0.1 / n / 20 if corner else None, scheme=scheme)
        r = out[-1]
        return out[0]["Qtr"], r["Qtr"], (r["Wexttr"] + r["Wsrctr"] - r["W"] - r["Qtr"]) / r["Qtr"]

    ramp_ref, ref, _ = run(80, "bdf2", True)
    ramp, total, bal = run(10, "bdf2", True)
    assert total == pytest.approx(ref, rel=0.01) and ramp == pytest.approx(ramp_ref, rel=0.01) and abs(bal) < 0.01
    ramp, total, bal = run(10, "euler", True)
    assert total < 0.93 * ref and ramp < 0.9 * ramp_ref and bal > 0.05
    ramp, total, bal = run(10, "bdf2", False)
    assert total > 1.1 * ref and ramp == pytest.approx(ramp_ref, rel=0.03) and bal < -0.1  # the balance gives it away
