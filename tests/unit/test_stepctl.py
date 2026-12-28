"""Error-driven step control on a driven RL-type ODE, x' = -(x - g(t)) / tau, g piecewise linear (ramp, hold,
ramp down): the error follows the tolerance, and the step count falls as it is relaxed."""

import numpy as np
import pytest

from rebco_ai.linalg.stepctl import LTEController, bdf, bdf2_as_euler, bdf2_weights, bdf3_weights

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
        LTEController(order=4)


def test_one_set_of_bdf_coefficients():
    """The three forms the models use are one scheme (``ALGORITHMS.md`` dup. 25: seven places until 0.122.8), and
    each differentiates the polynomial of its order exactly on unequal steps."""
    y = lambda t: 2.0 - 3.0 * t + 0.7 * t * t
    dy = lambda t: -3.0 + 1.4 * t
    t1 = 1.3
    assert bdf2_weights(1.0) == pytest.approx((1.5, -2.0, 0.5))
    assert bdf(0.1) == pytest.approx((10.0, -10.0, 0.0)) and bdf(0.1, 0.2, order=1) == bdf(0.1)
    for dt, dtp in ((0.1, 0.1), (0.3, 0.2), (0.05, 0.4), (0.2, 0.1)):
        a = bdf(dt, dtp, 2)
        w = bdf2_weights(dt / dtp)
        c1, c2, a0 = bdf2_as_euler(dt, dtp)
        assert np.asarray(w) / dt == pytest.approx(a, rel=1e-14)
        assert (a0 / dt, -a0 * c1 / dt, -a0 * c2 / dt) == pytest.approx(a, rel=1e-14)
        assert a[0] * y(t1) + a[1] * y(t1 - dt) + a[2] * y(t1 - dt - dtp) == pytest.approx(dy(t1), rel=1e-12)
    z = lambda t: y(t) + 0.4 * t**3
    dz = lambda t: dy(t) + 1.2 * t * t
    for h, h1, h2 in ((0.1, 0.1, 0.1), (0.2, 0.1, 0.3), (0.05, 0.2, 0.1)):
        al, lag = bdf3_weights(h, h1, h2)
        old = [z(t1 - h), z(t1 - h - h1), z(t1 - h - h1 - h2)]
        assert al[0] * z(t1) + al[1:] @ np.array(old) == pytest.approx(dz(t1), rel=1e-11)
        yo = [y(t1 - h), y(t1 - h - h1), y(t1 - h - h1 - h2)]
        assert np.dot(lag, yo) == pytest.approx(y(t1), rel=1e-12)  # the quadratic predictor
    assert bdf3_weights(0.1, 0.1, 0.1)[0] * 0.1 == pytest.approx((11.0 / 6.0, -3.0, 1.5, -1.0 / 3.0))


def test_third_order_estimate_is_the_local_error_of_bdf3():
    """``order=3``: on a quartic and unequal steps the estimate is the error of the BDF3 step itself (both the
    scheme and the cubic predictor are exact for cubics, so the weights are those of t^4). With three states
    behind it the controller falls back to the second-order estimate."""
    y = lambda t: t**4 + 0.3 * t**3 - t
    dy = lambda t: 4 * t**3 + 0.9 * t**2 - 1
    hs = [0.07, 0.1, 0.13, 0.11]
    ts = np.cumsum([1.0, *hs])
    c = LTEController(rtol=0.0, atol=dict(x=1.0), order=3)
    c.start(dict(x=[y(ts[0])]))
    for i in (1, 2):
        c.accept(dict(x=[y(ts[i])]), hs[i - 1])
    c.ratio(dict(x=[y(ts[3])]), hs[2])
    assert c._p == 2
    c.accept(dict(x=[y(ts[3])]), hs[2])
    al, _ = bdf3_weights(hs[3], hs[2], hs[1])
    xb = (dy(ts[4]) - al[1] * y(ts[3]) - al[2] * y(ts[2]) - al[3] * y(ts[1])) / al[0]
    assert c.ratio(dict(x=[xb]), hs[3]) == pytest.approx(abs(xb - y(ts[4])), rel=1e-9) and c._p == 3
    assert c.next_dt(0.1, 1e-4) == pytest.approx(0.1 * min(2.0, 0.9 * 1e-4 ** (-0.25)))
    with pytest.raises(ValueError, match="order"):
        LTEController(order=4)


def test_tolerance_relative_to_the_largest_state_of_the_run():
    """``scale="run"``: where an oscillating state passes through zero a tolerance relative to the state of the
    instant has only atol left; relative to the largest value of the run it is the same at every phase. A
    breakpoint does not forget the largest value."""
    kw = dict(rtol=1e-2, atol=dict(x=1e-12))
    a, b = LTEController(**kw), LTEController(scale="run", **kw)
    for c in (a, b):
        c.start(dict(x=[1.0]))
        c.accept(dict(x=[0.02]), 0.1)
    new = dict(x=[-0.01])  # the straight line through 1.0 and 0.02 gives -0.96 here
    assert a.ratio(new, 0.1) == pytest.approx(0.5 * 0.95 / (1e-12 + 1e-2 * 0.02))
    assert b.ratio(new, 0.1) == pytest.approx(0.5 * 0.95 / (1e-12 + 1e-2 * 1.0))
    b.reset(dict(x=[0.0]))
    b.accept(dict(x=[0.1]), 0.1)
    assert b.ratio(dict(x=[0.3]), 0.1) == pytest.approx(0.5 * 0.1 / 1e-2, rel=1e-9)
    with pytest.raises(ValueError, match="scale"):
        LTEController(scale="mean")


def test_extrapolation_estimate_is_the_volume_conductors_rule():
    """``estimate="extrapolation"``: the distance to the extrapolation of one order lower, times 1/2 (Euler),
    w / (3 (1 + w)) (BDF2, from two states on) and 1/4 (BDF3, from three states on, against the quadratic), with the
    exponent of the scheme; ``fmin_accept`` bounds the factor after an accepted step. The numbers measured with it
    against the local-error estimate are in the module's text."""
    mk = lambda order, **kw: LTEController(rtol=0.0, atol=dict(x=1.0), order=order, estimate="extrapolation", ratio_max=np.inf, **kw)
    c = mk(1)
    c.start(dict(x=[1.0]))
    c.accept(dict(x=[2.0]), 0.1)
    assert c.ratio(dict(x=[5.0]), 0.2) == pytest.approx(0.5 * 1.0) and c._p == 1
    c = mk(2, fmin_accept=0.5)
    c.start(dict(x=[1.0]))
    c.accept(dict(x=[2.0]), 0.1)
    assert c.ratio(dict(x=[6.0]), 0.3) == pytest.approx(3.0 / 4.0 / 3.0 * 1.0) and c._p == 2  # w = 3, still BDF2
    assert c.next_dt(0.1, 1e6) == pytest.approx(0.05) and c.retry_dt(0.1, 1e6) == pytest.approx(0.02)
    c = mk(3)
    q = lambda t: 1.0 + t + 2.0 * t * t
    c.start(dict(x=[q(0.0)]))
    c.accept(dict(x=[q(0.1)]), 0.1)
    assert c.ratio(dict(x=[q(0.3) + 1.0]), 0.2) is not None and c._p == 2
    c.accept(dict(x=[q(0.3)]), 0.2)
    assert c.ratio(dict(x=[q(0.45) + 0.8]), 0.15) == pytest.approx(0.25 * 0.8) and c._p == 3
    with pytest.raises(ValueError, match="estimate"):
        LTEController(estimate="milne")
