"""Error-driven step control for implicit-Euler time stepping.

Local truncation error of backward Euler, x_{n+1} - x(t_{n+1}) ~ -dt^2/2 x'', estimated without extra solves from
the divided difference of the last three states:

    x''  ~ 2/(dt + dt_prev) * ((x_{n+1} - x_n)/dt - (x_n - x_{n-1})/dt_prev)
    LTE  ~ dt^2/2 |x''| = dt/(dt + dt_prev) * |x_{n+1} - x_pred|,   x_pred = x_n + dt (x_n - x_{n-1})/dt_prev,

the classical predictor-corrector (Milne) estimate. Each state block b (sheet currents, potentials, circuit
currents, temperatures, ...) has its own absolute tolerance; one relative tolerance applies to all:

    ratio = max_b max_i |LTE_i| / (atol_b + rtol * max(|x_{n+1,i}|, |x_{n,i}|)).

The max norm is used, not a weighted RMS, so that a local event (a defect, a hot spot) is not averaged away over
a large model. Accept if ratio <= 1; the next step is dt * clip(safety * ratio^(-1/2), fmin, fmax) (order 1:
exponent 1/(p+1)). A rejected step is redone at dt * clip(safety * ratio^(-1/2), fmin, 1).

Breakpoints (corners of a piecewise-linear excitation, switching events, the start of a defect) make x' jump, so
the estimate across them is meaningless: reset() keeps only the state at the breakpoint, the next step is not
checked (there is no history) and starts from dt_restart.

A loss quoted from a run with error-driven steps must come from the trapezoid book (``Qtr``), not from implicit
Euler's own (``Q``): on long steps through an ohmic transient the latter ran 10 % low while the state was right
to 1e-3.

Ported from ``striation/stepctl.py`` of the research code (``tests/unit/test_stepctl.py``).
"""
import numpy as np


class LTEController:
    def __init__(self, rtol=1e-2, atol=None, safety=0.9, fmin=0.2, fmax=2.0, dt_min=1e-9, dt_max=np.inf,
                 dt_restart=None):
        self.rtol = float(rtol)
        self.atol = dict(atol or {})
        self.safety, self.fmin, self.fmax = safety, fmin, fmax
        self.dt_min, self.dt_max = dt_min, dt_max
        self.dt_restart = dt_restart
        self.hist = []                      # [(state dict, dt that led to it)], at most 2 entries
        self.last = dict(ratio=None, block=None, index=None)
        self.n_reject = 0

    # ---------------------------------------------------------------- history
    def start(self, state):
        """the initial state (or the state at a breakpoint)"""
        self.hist = [({k: np.array(v, float, copy=True) for k, v in state.items()}, None)]

    def reset(self, state):
        self.start(state)

    def accept(self, state, dt):
        self.hist.append(({k: np.array(v, float, copy=True) for k, v in state.items()}, float(dt)))
        self.hist = self.hist[-2:]

    @property
    def can_estimate(self):
        return len(self.hist) == 2 and self.hist[1][1] is not None

    # ---------------------------------------------------------------- estimate
    def ratio(self, state, dt):
        """error ratio of the candidate new state reached with step dt (None without history)"""
        if not self.can_estimate:
            self.last = dict(ratio=None, block=None, index=None)
            return None
        (x0, _), (x1, dtp) = self.hist
        c = dt / (dt + dtp)
        worst, wb, wi = 0.0, None, None
        for k, xn in state.items():
            if k not in x1:
                continue
            xn = np.asarray(xn, float)
            pred = x1[k] + dt * (x1[k] - x0[k]) / dtp
            err = c * np.abs(xn - pred)
            sc = self.atol.get(k, 0.0) + self.rtol * np.maximum(np.abs(xn), np.abs(x1[k]))
            r = err / np.maximum(sc, 1e-300)
            i = int(np.argmax(r)) if r.size else 0
            if r.size and r[i] > worst:
                worst, wb, wi = float(r[i]), k, i
        self.last = dict(ratio=worst, block=wb, index=wi)
        return worst

    def next_dt(self, dt, ratio, dt_wanted=None):
        """step after an accepted step of length dt. dt_wanted: the step the controller had proposed before it was
        cut short to land on a record time or breakpoint; the proposal is then not shrunk because of the cut."""
        if ratio is None:
            f = self.fmax
        else:
            f = self.safety * max(ratio, 1e-12) ** -0.5
            f = min(self.fmax, max(self.fmin, f))
        new = dt * f
        if dt_wanted is not None and dt_wanted > dt and (ratio is None or ratio <= 1.0):
            new = max(new, min(dt_wanted, dt_wanted * f if f < 1 else dt_wanted))
        return float(min(self.dt_max, max(self.dt_min, new)))

    def describe(self):
        r = self.last
        return "-" if r["ratio"] is None else f"{r['ratio']:.2f}({r['block']})"

    def retry_dt(self, dt, ratio):
        """step for the retry of a rejected step"""
        self.n_reject += 1
        f = min(1.0, max(self.fmin, self.safety * max(ratio, 1e-12) ** -0.5))
        return float(max(self.dt_min, dt * f))
