"""Error-driven step control on a driven RL-type ODE, x' = -(x - g(t)) / tau, g piecewise linear (ramp, hold,
ramp down): the error follows the tolerance, and the step count falls as it is relaxed."""

import numpy as np
import pytest

from rebco_ai.linalg.stepctl import LTEController

TAU = 0.7
LUT_t = [0.0, 5.0, 6.0, 8.0, 10.0]
LUT_g = [0.0, 1.0, 1.0, 0.0, 0.0]


def exact(t_end, n=200000):
    t = np.linspace(0, t_end, n + 1)  # fine implicit trapezoid as the reference
    dt = t[1] - t[0]
    x = 0.0
    g = np.interp(t, LUT_t, LUT_g)
    for k in range(n):
        x = (x * (1 - dt / (2 * TAU)) + dt / (2 * TAU) * (g[k] + g[k + 1])) / (1 + dt / (2 * TAU))
    return x


def run(rtol, t_end=10.0):
    ctl = LTEController(rtol=rtol, atol={"x": 1e-6}, dt_restart=1e-3)
    t, x, dt = 0.0, 0.0, 1e-3
    ctl.start({"x": [x]})
    nacc = 0
    while t < t_end - 1e-12:
        dt = min(dt, t_end - t)
        for bp in LUT_t:
            if t < bp - 1e-12 < t + dt:
                dt = bp - t
        x1 = (x + dt / TAU * np.interp(t + dt, LUT_t, LUT_g)) / (1 + dt / TAU)
        r = ctl.ratio({"x": [x1]}, dt)
        if r is not None and r > 1:
            dt = ctl.retry_dt(dt, r)
            continue
        t += dt
        x = x1
        nacc += 1
        ctl.accept({"x": [x]}, dt)
        dt = ctl.next_dt(dt, r)
        if any(abs(t - bp) < 1e-12 for bp in LUT_t):
            ctl.reset({"x": [x]})
            dt = ctl.dt_restart
    return x, nacc, ctl.n_reject


def test_error_follows_the_tolerance_and_cost_falls_with_it():
    ref = exact(7.0)
    res = {rtol: run(rtol, 7.0) for rtol in (1e-2, 1e-3, 1e-4)}
    errs = [abs(res[r][0] - ref) for r in (1e-2, 1e-3, 1e-4)]
    steps = [res[r][1] for r in (1e-2, 1e-3, 1e-4)]
    assert errs[0] > errs[1] > errs[2] and errs[1] < 2e-2 and errs[2] < 5e-3
    assert steps[0] < steps[1] < steps[2] and steps[2] < 3000


def test_no_estimate_without_history_and_reset_at_a_breakpoint():
    ctl = LTEController(rtol=1e-3, atol={"x": 1e-6})
    ctl.start({"x": [0.0]})
    assert ctl.ratio({"x": [0.1]}, 0.1) is None and not ctl.can_estimate
    ctl.accept({"x": [0.1]}, 0.1)
    assert ctl.can_estimate and ctl.ratio({"x": [0.2]}, 0.1) == 0.0  # a straight line has no error
    assert ctl.ratio({"x": [0.5]}, 0.1) > 1.0
    assert ctl.retry_dt(0.1, 100.0) < 0.1 and ctl.n_reject == 1
    ctl.reset({"x": [0.1]})
    assert not ctl.can_estimate


def test_second_order_estimate_is_the_local_error_of_bdf2():
    """One BDF2 step of x' = -x + sin 3t from exact past values, with equal and with unequal steps: the estimate
    (the distance to the quadratic through the last three states, times the constant of the actual steps)
    against the true local error. 0.92 to 0.97 of it at steps of 2 to 8 ms, 0.993 at 0.5 ms; a parabola has no
    error; with two states only it falls back to the first-order estimate, which is the larger one."""
    xe = lambda t: -0.3 * np.cos(3 * t) + 0.1 * np.sin(3 * t) + 1.3 * np.exp(-t)

    def one(h2, h1, h, order=2):
        ts = [1.0 - h1 - h2, 1.0 - h1, 1.0]
        c = LTEController(order=order, rtol=1.0, atol={"x": 1e-30})
        c.start({"x": [xe(ts[0])]})
        c.accept({"x": [xe(ts[1])]}, h2)
        c.accept({"x": [xe(ts[2])]}, h1)
        w = h / h1
        c1, c2, a0 = (1 + w) ** 2 / (1 + 2 * w), -w * w / (1 + 2 * w), (1 + 2 * w) / (1 + w)
        x1 = (c1 * xe(ts[2]) + c2 * xe(ts[1]) + h / a0 * np.sin(3 * (1.0 + h))) / (1 + h / a0)
        return c.ratio({"x": [x1]}, h) * max(abs(x1), abs(xe(ts[2]))), abs(x1 - xe(1.0 + h)), c

    for h2, h1, h in ((0.005, 0.005, 0.005), (0.003, 0.005, 0.008), (0.008, 0.005, 0.003), (0.002, 0.002, 0.004)):
        est, true, _ = one(h2, h1, h)
        assert 0.9 < est / true < 1.0
    est, true, c = one(5e-4, 5e-4, 5e-4)
    assert est / true == pytest.approx(1.0, abs=0.01) and c._p == 2
    assert c.next_dt(1.0, 8.0) == pytest.approx(0.9 * 8.0 ** (-1 / 3))  # the step follows the cube root
    first = one(0.005, 0.005, 0.005, order=1)
    assert first[0] > 10 * first[1] and first[2]._p == 1  # Euler's estimate of a BDF2 step: far too large
    q = LTEController(order=2, rtol=1e-3, atol={"x": 1e-9})
    q.start({"x": [1.0]})
    q.accept({"x": [1.21]}, 0.1)
    assert q.ratio({"x": [1.44]}, 0.1) > 1.0 and q._p == 1  # two states: first order, and a parabola is not a line
    q.accept({"x": [1.44]}, 0.1)
    assert q.ratio({"x": [1.69]}, 0.1) < 1e-9 and q._p == 2  # (1 + t)^2 exactly
    with pytest.raises(ValueError, match="order is 1"):
        LTEController(order=3)
