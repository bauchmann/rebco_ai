"""The run loop that the sheet models and the heat model share (``linalg.runloop``): where a run lands, what a
failed step does, what the error controller's verdict does. The numbers here are exact (times are sums and halves
of binary fractions), so they are compared with ``==``; where a float is compared, the tolerance is stated."""

import numpy as np
import pytest

from rebco_ai.linalg.runloop import Collapsed, History, RunLoop, Stops


def test_stops_hold_breakpoints_and_records_inside_the_run_only():
    st = Stops(0.0, 8.0, breakpoints=[2.0, 8.0, -1.0], record=[0.0, 4.0, 8.0, 9.0])
    assert st.times == [0.0, 2.0, 4.0, 8.0]
    assert st.is_corner(2.0) and not st.is_corner(4.0) and not st.is_corner(8.0)
    assert st.is_record(0.0) and st.is_record(8.0) and not st.is_record(2.0)  # the ends are records when named
    ev = Stops(0.0, 8.0, breakpoints=[2.0], record=[4.0], hard=[2.0, 6.0])  # events restart like breakpoints
    assert ev.times == [0.0, 2.0, 4.0, 6.0, 8.0] and ev.is_corner(6.0)


def test_landing_even_never_leaves_a_sliver():
    """Within 1e-9 of a step of the stop: land on it exactly. Less than two steps left: half the rest."""
    st = Stops(0.0, 1.0)
    assert st.land(0.0, 0.25) == (0.25, 0.25, False)
    assert st.land(0.5, 0.5) == (1.0, 0.5, True)
    assert st.land(0.5, 0.5 * (1 - 5e-10)) == (1.0, 0.5, True)  # a rounding short of the stop still lands
    assert st.land(0.25, 0.5) == (0.625, 0.375, False)  # 1.5 steps left: two of 0.375, not 0.5 and 0.25
    assert st.land(0.0, 3.0) == (1.0, 1.0, True)


def test_landing_clip_cuts_the_step_to_what_is_left():
    st = Stops(0.0, 1.0, rule="clip")
    assert st.land(0.25, 0.5) == (0.75, 0.5, False)
    assert st.land(0.75, 0.5) == (1.0, 0.25, True)
    with pytest.raises(ValueError):
        Stops(0.0, 1.0, rule="other")


def test_history_extrapolates_by_two_at_most_and_takes_bdf2_up_to_twice_the_last_step():
    h = History(True)
    assert h.factor(1.0) is None and h.bdf2(1.0) is None  # the first step: no start value, Euler
    h.accepted(1.0)
    assert h.factor(0.5) == 0.5 and h.factor(5.0) == 2.0
    assert h.bdf2(1.0) == pytest.approx((4 / 3, -1 / 3, 3 / 2), rel=1e-15)  # equal steps: the textbook weights
    assert h.bdf2(2.0) is not None and h.bdf2(2.0 + 1e-6) is None
    h.corner()
    assert h.bdf2(1.0) is None and h.factor(1.0) == 1.0  # Euler after a corner, the start value still extrapolated
    h.corner(forget=True)
    assert h.factor(1.0) is None
    e = History(False)
    e.accepted(1.0)
    assert e.bdf2(1.0) is None  # implicit Euler asked for


def _loop(fail=lambda t, t1: False, ratio=None, dt_min=1e-3, at="raise", stop_at=None, breakpoints=(), dt0=0.25):
    """A loop on a model that does nothing: returns the loop and the list of accepted (t0, t1), with what was undone."""
    st = Stops(0.0, 1.0, breakpoints=breakpoints)
    loop = RunLoop(st, dt_min, "test", at_dt_min=at)
    log = dict(steps=[], undone=0, dt=dt0, lands=[])

    def failed(t, t1, dt, res):
        log["dt"] = 0.5 * dt

    def retry(h, r):
        log["dt"] = 0.5 * h

    def commit(res, t, t1, dt, land, wanted, r):
        log["steps"].append((t, t1))
        log["lands"].append((land, st.done or st.next))
        return "enough" if stop_at is not None and t1 >= stop_at else None

    def undo(res):
        log["undone"] += 1

    t = loop.run(0.0, lambda t, tb: log["dt"], lambda t, t1, dt, land: (not fail(t, t1), (t, t1)), commit, undo=undo, failed=failed,
                 judge=None if ratio is None else (lambda res, h: ratio(*res)), retry=retry, state=lambda: dict(t=log["steps"][-1][1] if log["steps"] else 0.0))  # fmt: skip
    return loop, log, t


def test_loop_takes_the_steps_and_moves_the_stops_before_the_commit():
    loop, log, t = _loop(breakpoints=[0.5])
    assert log["steps"] == [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)] and t == 1.0
    assert (loop.nsteps, loop.nrej, loop.nrej_error) == (4, 0, 0)
    assert log["lands"] == [(False, 0.5), (True, 1.0), (False, 1.0), (True, True)]  # after landing the next stop is there


def test_a_failed_step_is_undone_and_redone_at_half():
    loop, log, _ = _loop(fail=lambda t, t1: t1 - t > 0.2 and t == 0.0)
    assert log["steps"][0] == (0.0, 0.125) and loop.nrej == 1 and log["undone"] == 1 and loop.nrej_error == 0


def test_newton_failing_down_to_the_smallest_step_raises_with_the_last_good_state():
    """A step is retried as long as it was longer than dt_min; the one at or below it raises. Before 0.122.46
    ``run_circuit`` and ``Model3D.run`` raised one halving earlier and without the state."""
    with pytest.raises(Collapsed, match="collapsed") as e:
        _loop(fail=lambda t, t1: t >= 0.25, dt_min=0.05)
    assert e.value.state == dict(t=0.25)
    assert isinstance(e.value, RuntimeError)  # what callers caught before


def test_a_model_may_accept_the_step_at_the_smallest_step():
    tried = []

    def fail(t, t1):
        tried.append(t1 - t)
        return t == 0.0

    loop, log, _ = _loop(fail=fail, dt_min=0.1, at="accept")
    assert tried[:3] == [0.25, 0.125, 0.0625] and log["steps"][0] == (0.0, 0.0625)  # 0.0625 <= dt_min: taken as it is
    assert loop.nrej == 2


def test_the_controllers_verdict_redoes_a_step_unless_it_is_at_the_smallest():
    loop, log, _ = _loop(ratio=lambda t, t1: 4.0 if t1 - t > 0.2 else 0.5)
    assert log["steps"][0] == (0.0, 0.125) and loop.nrej_error >= 1 and loop.nrej == loop.nrej_error
    loop, log, _ = _loop(ratio=lambda t, t1: 4.0, dt_min=0.25, dt0=0.25)  # never satisfied, but at dt_min: accepted
    assert loop.nrej == 0 and loop.nsteps == 4


def test_a_reason_from_the_commit_ends_the_run():
    loop, _, t = _loop(stop_at=0.5)
    assert t == 0.5 and loop.stopped == "enough" and loop.nsteps == 2


def test_the_circuit_run_and_the_3d_run_hand_over_the_last_good_state_when_they_collapse():
    """What ``Model2D.run`` did since 0.122.9: the exception carries the state. Now the three field runs do."""
    from rebco_ai.circuits import Diagonal
    from rebco_ai.conductors.sheet import PowerLaw
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em3d import Model3D, rect_mesh
    from rebco_ai.materials.critical_current import KcConst

    law = PowerLaw(KcConst(1e5), 30.0)
    m = Model2D([Sheet((-2e-3, 0.0), (2e-3, 0.0), law, group=0, ne=8)], [dict(circuit=0, weight=1.0)])
    step_net = m.step_net

    def failing(*a, **k):
        out = step_net(*a, **k)
        return (*out[:5], dict(out[5], ok=False))

    m.step_net = failing
    with pytest.raises(RuntimeError, match="collapsed") as e:
        m.run_circuit(Diagonal({0: (1.0, 1e-3, 0.0)}, m.nc), 1.0, dt0=0.1, dt_min=1e-2)
    assert e.value.state["t"] == 0.0 and set(e.value.state) >= {"x", "I", "z"}

    m3 = Model3D(rect_mesh(np.linspace(-2e-3, 2e-3, 5), np.linspace(-4e-3, 4e-3, 9)), law)
    step = m3.step

    def failing3(*a, **k):
        xn, info = step(*a, **k)
        return xn, dict(info, ok=False)

    m3.step = failing3
    with pytest.raises(RuntimeError, match="collapsed") as e:
        m3.run(lambda t: np.array([0.0, 0.0, 0.01 * t]), 1.0, dt_max=0.1, dt_min=1e-2)
    assert e.value.state["t"] == 0.0 and e.value.state["x"].shape == (m3.N + m3.nt,)
