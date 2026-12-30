"""The run loop, once (ALGORITHMS dup. 1; REORGANISATION package 2).

Until 0.122.46 ``Model2D.run``, ``Model2D.run_circuit``, ``Model3D.run`` and ``HeatModel.run`` each had their own
``while`` loop that landed on the times of the run, solved a step, halved it when Newton failed, asked the error
controller, booked and went on. The four did the same things in the same order with small differences that nobody
had decided: three raised when the step collapsed and one of them with the last good state, two tested the smallest
step before halving and two after, and the three lines that land on a breakpoint were written out three times.

Here are the parts that are not physics:

``Stops``     the times a run lands on (breakpoints, record times, the end), and the landing rule.
``History``   what a second-order step and an extrapolated start value need to know of the steps before: the last
              step's length and whether two states of one smooth stretch are there.
``RunLoop``   the loop. A model hands it four functions (propose a step, attempt it, undo an attempt, commit an
              accepted one) and keeps its proposal rule and its books; the loop owns the order of things, the
              counters and what happens when a step fails.

What a model keeps, and why it is not joined here: the PROPOSAL. ``Model2D.run`` caps the change of current per
step on a ramp and grows geometrically on a plateau, ``run_circuit`` and ``Model3D.run`` grow by a factor from a
restart step, the heat model grows while the largest nodal move stays under half its cap. Those are rules about the
physics of each run (``docs/user`` and the parent repository's notes: "dI_max is the cost invariant on ramps, not
dt"), not three copies of one rule.

**The rules that are one now**

- *Landing* (``Stops.land``, rule "even"). A step that would end within 1e-9 of a step of the next stop lands on
  it exactly; where less than two steps are left, the rest is halved, so that no run ends a stretch with a sliver
  of a step (after which a BDF2 step would be more than twice its predecessor, that is an Euler step, at the very
  place where a corner follows). The volume conductor took a third rule until 0.122.47 (a step that ends within
  1e-3 of itself of the stop takes the rest; otherwise the remainder is left for the next step). Measured against
  the exact solution of a ball in a field ramp: without record times the same steps; with 40 and 200 record times
  the even rule takes 103 and 245 steps against 113 and 263 at rtol 1e-3, 236 and 367 against 252 and 415 at
  1e-4, and with BDF3 139 and 438 against 170 and 572, at the same error: a sliver before a record is followed by
  steps that may only double. The heat model keeps "clip" (the step is cut to what is left): it has no
  breakpoints, its runs end where the coupled loop that calls it says, and its step sequence is part of the
  reference values of every quench case.
- *A failed step* is redone at half its length as long as it was longer than ``dt_min``. Until 0.122.46
  ``run_circuit`` and ``Model3D.run`` raised already when the HALVED step would be shorter than ``dt_min``, so a
  step between dt_min and 2 dt_min was not retried; ``Model2D.run`` and the heat model tested the failed step
  itself. The second form is kept: it is the one that tries every step it is allowed to take.
- *At the smallest step* a failed step raises ``Collapsed`` with the last good state in ``.state``
  (``at_dt_min="raise"``; all field runs since 0.122.9, now also with the state in ``run_circuit`` and
  ``Model3D.run``), or is accepted and counted (``"accept"``: the heat model, measured and kept in 0.122.28: its
  steps at the onset of a quench are accepted with their energy residual booked, and the coupled loop above it
  decides).
- *The error controller's verdict*: a ratio above one redoes the step unless it is at ``dt_min`` already. The
  controller itself (``linalg.stepctl.LTEController``) is the model's, with its norm and its blocks.
- *Counting*: ``nsteps``, ``nrej`` (all redone steps) and ``nrej_error`` (those the controller redid).
"""

import numpy as np

from .stepctl import bdf2_as_euler


class Collapsed(RuntimeError):
    """Newton fails down to the smallest step. ``state``: the last good state (what the model handed over)."""

    def __init__(self, msg, state=None):
        super().__init__(msg)
        self.state = state


class Stops:
    """The times a run lands on. ``times`` holds t_start, t_end and, inside them, the breakpoints, the ``hard``
    times and the record times, sorted. ``corners``: the times at which the excitation's derivative jumps (default:
    the breakpoints; ``hard=`` to name them, e.g. breakpoints and events), where a model restarts its history.
    Membership is tested on times rounded to 1e-9 s, as the loops always did (``digits``; the volume conductor,
    whose transients are short, rounds to 1e-12 s).

    rule: "even" (see the module's text) or "clip"."""

    def __init__(self, t_start, t_end, breakpoints=(), record=None, hard=None, rule="even", digits=9):
        if rule not in ("even", "clip"):
            raise ValueError("Stops: rule is 'even' or 'clip'")
        inside = lambda ts: [b for b in ts if t_start < b < t_end]
        hard = inside(breakpoints) if hard is None else inside(hard)
        self.t_start, self.t_end, self.rule = t_start, t_end, rule
        self.times = sorted({t_start, t_end, *inside(breakpoints), *hard, *(inside(record) if record is not None else [])})
        self.digits = digits
        self.corners = set(np.round(hard, digits))
        self.records = set(np.round(record, digits)) if record is not None else set()
        self.i = 1
        self.tol = 1e-12 * max(1.0, abs(t_end))

    def more(self, t):
        return t < self.t_end - self.tol

    @property
    def done(self):
        return self.i >= len(self.times)

    @property
    def next(self):
        """The stop the run is heading for."""
        return self.times[self.i]

    def passed(self):
        self.i += 1

    def is_record(self, t):
        return round(t, self.digits) in self.records

    def is_corner(self, t):
        return round(t, self.digits) in self.corners

    def land(self, t, dt):
        """A step of ``dt`` wanted at t: returns (t1, the step taken, whether it lands on the next stop)."""
        tb = self.times[self.i]
        if self.rule == "clip":
            h = min(dt, tb - t)
            return t + h, h, h >= tb - t
        nrem = (tb - t) / dt
        if nrem <= 1.0 + 1e-9:
            return tb, tb - t, True
        if nrem < 2.0:
            h = 0.5 * (tb - t)
            return t + h, h, False
        return t + dt, dt, False


class History:
    """What the steps before allow. ``dt``: the last accepted step (None: none, or forgotten). ``smooth``: two
    states of one smooth stretch are there, so a second-order step may be taken.

    Two rules live here, each written out in every loop before:
    - the start value of Newton is the last state plus the last change times min(h / dt, 2): an extrapolation over
      more than twice the last step is not trusted (a plateau step after a ramp's last short one);
    - a BDF2 step is taken only where h <= 2 dt (``stepctl.bdf2_as_euler``: beyond 1 + sqrt(2) the scheme is not
      zero-stable); otherwise the step is implicit Euler."""

    def __init__(self, second_order=True):
        self.second_order = bool(second_order)
        self.dt = None
        self.smooth = False

    def factor(self, h):
        """The factor of the extrapolated start value, or None without a step before."""
        return None if self.dt is None else min(h / self.dt, 2.0)

    def bdf2(self, h):
        """(c1, c2, a0) of the BDF2 step of length h written as an Euler step, or None where the step is Euler."""
        if self.second_order and self.smooth and self.dt is not None and h <= 2.0 * self.dt * (1.0 + 1e-12):
            return bdf2_as_euler(h, self.dt)
        return None

    def accepted(self, h):
        self.dt, self.smooth = h, True

    def corner(self, forget=False):
        """The excitation's derivative jumps: the next step is Euler. forget: no extrapolated start value either
        (a switch has opened; ``run_circuit`` at its events and breakpoints)."""
        self.smooth = False
        if forget:
            self.dt = None


class RunLoop:
    """The loop. ``run(t, propose, attempt, commit, ...)`` goes from t to the end of ``stops``:

      propose(t, tb) -> dt            the step the model wants at t, heading for the stop tb
      attempt(t, t1, dt, land) -> (ok, result)
                                      solve the step to t1; NOTHING is committed. ok False: Newton (or the
                                      model's own cap, e.g. the heat model's largest nodal move) says no
      undo(result)                    put back what the attempt changed (Kc, a thermal state)
      failed(t, t1, dt, result)       a step was refused: lower the proposal
      judge(result, h) -> ratio       the error controller's verdict (None: no estimate); above one the step is
                                      redone, and ``retry(h, ratio)`` lowers the proposal
      commit(result, t, t1, dt, land, wanted, ratio) -> None or a reason
                                      the step is accepted: books, records, the next proposal. ``stops`` has
                                      moved on already when the step landed. A reason ends the run (``stopped``)
      state() -> dict                 the last good state, for ``Collapsed``

    at_dt_min: "raise" or "accept" (module text). Returns the time reached."""

    def __init__(self, stops, dt_min, who, at_dt_min="raise"):
        if at_dt_min not in ("raise", "accept"):
            raise ValueError("RunLoop: at_dt_min is 'raise' or 'accept'")
        self.stops, self.dt_min, self.who, self.at_dt_min = stops, dt_min, who, at_dt_min
        self.nsteps = self.nrej = self.nrej_error = 0
        self.stopped = None

    def run(self, t, propose, attempt, commit, undo=None, failed=None, judge=None, retry=None, state=None):
        st = self.stops
        while st.more(t):
            wanted = propose(t, st.next)
            t1, dt, land = st.land(t, wanted)
            ok, res = attempt(t, t1, dt, land)
            if not ok:
                if dt > self.dt_min:
                    if undo is not None:
                        undo(res)
                    self.nrej += 1
                    if failed is not None:
                        failed(t, t1, dt, res)
                    continue
                if self.at_dt_min == "raise":
                    raise Collapsed(f"{self.who}: the step collapsed at t = {t:.6g} s (Newton fails down to dt = {dt:.3g} s); "
                                    "the last good state is in the exception's .state", None if state is None else state())  # fmt: skip
            ratio = None
            if judge is not None:
                ratio = judge(res, t1 - t)
                if ratio is not None and ratio > 1.0 and t1 - t > self.dt_min:
                    if undo is not None:
                        undo(res)
                    self.nrej += 1
                    self.nrej_error += 1
                    retry(t1 - t, ratio)
                    continue
            if land:
                st.passed()
            self.nsteps += 1
            why = commit(res, t, t1, dt, land, wanted, ratio)
            t = t1
            if why:
                self.stopped = why
                break
        return t
