"""The default time integration is BDF2 (decision D16, in force since 0.38.0), and what that means in 3D: the
loss of a ramp at second order, the trapezoid books of the works for a balance, and the one thing the scheme
does not repair: the relaxation right after a corner needs short first steps in either scheme. With BDF2 they
are taken by default since 0.39.0 (``dt_corner``, decision D20)."""

import inspect

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em2d import Model2D
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.materials.critical_current import KcConst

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
    BDF2 as it comes (a twentieth of the step after the corner, 19 steps for 10): -2.3 %, which is the ramp's
    own error with 5 steps (-2.0 %); -0.9 % and -0.4 % with 20 and 40. Implicit Euler with short steps after the
    corner and at the start: -11 %.
    BDF2 with ``dt_corner=False`` is +14 %: the ramp is right (-2 %, Euler -21 %) but the trapezoid of the power
    over the long first step of the hold, where it falls steeply, is far too large; Euler's -2 % there is its
    two errors cancelling. The balance of the trapezoid books shows which is which."""
    Bf = lambda t: np.array([0.0, 0.0, 0.02 * min(t / 0.05, 1.0)])

    def run(n, scheme, corner):
        m = Model3D(strip(), PowerLaw(KcConst(2.5e4), n=25.0))
        out = m.run(Bf, 0.1, breakpoints=[0.05], record=[0.05, 0.1], dt_max=0.1 / n, dt_corner=corner, scheme=scheme)
        r = out[-1]
        return out[0]["Qtr"], r["Qtr"], (r["Wexttr"] + r["Wsrctr"] - r["W"] - r["Qtr"]) / r["Qtr"], m.nsteps

    ramp_ref, ref, _, _ = run(80, "bdf2", None)
    ramp, total, bal, nsteps = run(10, "bdf2", None)
    assert total == pytest.approx(ref, rel=0.03) and ramp == pytest.approx(ramp_ref, rel=0.03) and abs(bal) < 0.01 and nsteps == 19
    assert abs(run(20, "bdf2", None)[1] / ref - 1.0) < 0.012
    ramp, total, bal, nsteps = run(10, "euler", 0.1 / 10 / 20)
    assert total < 0.93 * ref and ramp < 0.9 * ramp_ref and bal > 0.05
    ramp, total, bal, nsteps = run(10, "bdf2", False)
    assert total > 1.1 * ref and ramp == pytest.approx(ramp_ref, rel=0.03) and bal < -0.1 and nsteps == 10  # the balance gives it away
    assert run(10, "euler", None)[3] == 10  # implicit Euler's default has no short step: its reference values stand


def test_a_default_corner_step_grows_back_whatever_the_growth_factor():
    """With ``growth=1`` (uniform steps asked for) the short step after a corner still returns to dt_max, by 1.3
    per step: 19 steps for 10, as with the default growth."""
    Bf = lambda t: np.array([0.0, 0.0, 0.02 * min(t / 0.05, 1.0)])
    ts = []
    m = Model3D(strip(), Ohmic(2e-6))
    m.run(Bf, 0.1, breakpoints=[0.05], dt_max=0.01, growth=1.0, callback=lambda mm, x, t: ts.append(t))
    d = np.diff([0.0, *ts])
    assert m.nsteps == 19 and d[:5] == pytest.approx(0.01) and d[5] == pytest.approx(5e-4) and d[6] == pytest.approx(6.5e-4)
    assert np.allclose(d[6:17] / d[5:16], 1.3) and d[16] > 0.85 * 0.01  # grown back to the step before the hold ends
