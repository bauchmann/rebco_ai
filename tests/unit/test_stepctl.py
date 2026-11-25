"""Error-driven step control on a driven RL-type ODE, x' = -(x - g(t)) / tau, g piecewise linear (ramp, hold,
ramp down): the error follows the tolerance, and the step count falls as it is relaxed."""

import numpy as np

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
