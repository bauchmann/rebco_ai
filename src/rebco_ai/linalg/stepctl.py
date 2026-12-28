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

Second order (``order=2``, for variable-step BDF2, not in the research code). With three states behind it
the error of a BDF2 step is estimated from the distance of the new state to the QUADRATIC through the last
three, x_pred: both are exact for quadratics, and for a cubic their errors are known in closed form for the
actual step sizes h, h1, h2 (newest first),

    BDF2:        e_b = -c2 h1^3 + 3 h^3 / a0 - h^3        (c2, a0: the scheme's coefficients for w = h / h1)
    predictor:   e_p = -h (h + h1) (h + h1 + h2)

so that LTE ~ e_b / (e_b - e_p) |x_{n+1} - x_pred| (2/7 of the distance for equal steps), and the step follows
ratio^(-1/3). With fewer than three states (the step after a restart is an implicit-Euler step, the one after
it has two states behind it) the first-order estimate above is used: it is the larger of the two, so those
steps are short rather than wrong.

Ported from ``striation/stepctl.py`` of the research code (``tests/unit/test_stepctl.py``).

Third order (``order=3``, 0.122.9, for the volume conductor's BDF3): with four states behind it, the distance of
the new state to the CUBIC through them, weighted with the two schemes' errors on t^4 for the steps as they are,
and ratio^(-1/4). With three states the second-order estimate, with two the first-order one.

``scale="run"`` (0.122.9): the tolerance is rtol times the largest value the block has had in the run so far, one
number per block, instead of the value at the point and the instant. For a state that oscillates: relative to the
instant's state "rejected a quarter of the steps" where it passes through zero (the volume conductor, 0.9x).

``scale="block"`` (0.122.9): rtol times the largest value of the block in the candidate state, one number per
block. For blocks whose entries differ by orders of magnitude and where the small ones do not matter by
themselves: the field that the magnetisation and the coupling currents of round strands make
(``StrandDynamics.run_adaptive``, which until then rewrote the controller's ``atol`` before every estimate to
get this norm, and thereby counted rtol twice at the largest entry).

``estimate="extrapolation"`` (0.122.9) is the rule the volume conductor's run had inline until then, and is its
setting. It does NOT estimate the local error of the step. It measures the distance of the new state to the
extrapolation of one order lower than the scheme (the straight line through the last two states for implicit
Euler and for BDF2, the quadratic through the last three for BDF3), times 1/2 (Euler), w / (3 (1 + w)) (BDF2, 1/6 on
equal steps) or 1/4 (BDF3, "the size of BDF3's error on a forced oscillation"), and still steps with the exponent
of the scheme, 1 / (p + 1). The quantity is one power of the step larger than the scheme's own error, so at a given
rtol the steps are shorter than the local error asks for, and the error that results is close to rtol itself.
Measured on the conducting ball of the unit tests (largest error of the state over its size; steps):

    field ramp, BDF2      rtol 1e-3 / 1e-4 / 1e-5   extrapolation  5.9e-4 / 7.5e-5 / 1.1e-5   in  74 / 207 / 626
                                                    lte            2.4e-3 / 6.1e-4 / 1.4e-4   in  48 /  90 / 174
    field ramp, BDF3                                extrapolation  2.6e-4 / 3.4e-5 / 4.5e-6   in  53 / 101 / 199
                                                    lte            7.1e-4 / 1.9e-4 / 4.4e-5   in  49 /  64 / 102
    50 Hz, six periods, BDF2                        extrapolation  1.4e-3 / 1.4e-4 / 1.4e-5   in 488 / 1525 / 4809
                                                    lte            1.3e-2 / 3.3e-3 / 7.6e-4   in 223 /  474 / 1012
    50 Hz, six periods, BDF3                        extrapolation  2.0e-4 / 2.7e-5 / 2.7e-6   in 255 /  541 / 1157
                                                    lte            2.2e-3 / 4.0e-4 / 5.5e-5   in 147 /  249 /  436

With implicit Euler the two agree (the same steps within 2 %). At EQUAL error the extrapolation rule needs fewer
steps: on the oscillation 488 steps for 1.4e-3 where "lte" needs about 750 (BDF2), 255 for 2.0e-4 against about 310
(BDF3); on the ramp 15 to 20 % fewer. And its error follows rtol (0.6 to 1.4 times rtol on these cases), where
that of "lte" is 2 to 70 times rtol and falls more slowly than rtol. So the volume keeps it.

The sheet models (power law, BDF2, loss from the trapezoid book), measured in 0.122.12 against runs with thousands
of fixed steps; ``lte=dict(estimate=..., scale=...)`` of their run loops. Steps, error of the loss, error of the
state, for rtol 1e-2 / 1e-3 / 1e-4 (the default atol, which bounds the tolerance from below at the tight end):

    strip, transport current, 1.25 periods (n = 30)
        lte, state              67 / 108 / 131 steps    loss +2.7e-2 / +9.3e-3 / +6.0e-3    state 1.1e-3 / 5.5e-4 / 4.0e-4
        extrapolation, state    72 / 140 / 245               +1.9e-2 / +1.0e-4 / -4.8e-4          5.7e-4 / 1.1e-4 / 2.2e-5
        extrapolation, run      38 / 100 / 225               +3.6e-2 / +2.5e-3 / -5.3e-4          9.9e-4 / 1.1e-4 / 2.2e-5
    strip in a field: ramp, plateau, ramp down (n = 40; two corners)
        lte, state              75 / 165 / 351               -4.1e-3 / -1.6e-3 / -5.4e-4          2.6e-3 / 9.9e-4 / 2.9e-4
        extrapolation, state    71 / 181 / 473               -5.7e-3 / -2.2e-3 / -3.4e-4          3.4e-3 / 8.9e-4 / 1.4e-4
        extrapolation, run      42 / 100 / 243               -1.5e-2 / -3.4e-3 / -8.0e-4          4.8e-3 / 1.1e-3 / 2.6e-4
    stack of 12 tapes, transport current, one period (steps capped at 1/20 of it)
        lte, state              29 /  39 /  47               +1.1e-2 / +1.9e-2 / +3.5e-2
        extrapolation, state    34 /  74 / 104               +3.1e-4 / +1.9e-3 / +6.8e-4
        extrapolation, run      32 /  69 / 102               +1.3e-3 / +2.2e-3 / +7.1e-4
    strip in 3D, field ramp and hold (n = 25; rtol 1e-2 / 1e-3 / 3e-4)
        lte, state              28 /  45 /  62               -1.8e-2 / -6.6e-3 / -3.2e-3
        extrapolation, state    26 /  52 /  80               -2.2e-2 / -6.5e-3 / -2.4e-3
        extrapolation, run      25 /  48 /  75               -2.3e-2 / -7.5e-3 / -2.7e-3

On the transport cases the extrapolation rule's loss is 10 to 60 times closer at the same number of steps (the
local-error estimate lets the steps grow where the state is smooth and the power, n + 1 times as sensitive, is
not); on the two field cases with corners the two are level, in 2D and ``scale="run"`` reaches a given state error in about
30 % fewer steps and rejects fewer. With implicit Euler the two estimates are the same rule. Not adopted as the
default of the sheet models on four small cases: the option is there, and the reference values of the
error-driven tests are those of "lte".
``fmin_accept``: the least factor after an ACCEPTED step where it differs from ``fmin`` (the volume: 0.5 against
0.2 on a retry). ``ratio_max``: the largest dt / dt_prev for which the model takes a second-order step (2 in the
sheet models' run loops, where a longer step is an Euler step; the volume takes BDF2 whatever the ratio).
"""
import numpy as np

__all__ = ["LTEController", "bdf", "bdf2_as_euler", "bdf2_weights", "bdf3_weights"]


def bdf2_weights(w):
    """(a0, a1, a2) of the variable-step BDF2 for the step ratio w = dt / dt_prev, without the 1 / dt:
    dt dx/dt at the new time = a0 x_new + a1 x_old + a2 x_older; (3/2, -2, 1/2) for equal steps.

    The one place where the package writes these down since 0.122.9. Before, the same three numbers stood in seven
    places (`ALGORITHMS.md` dup. 25): the sheets' run loops, the volume conductor, the heat model, the strands, the
    circuits, the lines and this module's own error estimate."""
    return (1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)


def bdf(dt, dt_prev=None, order=1):
    """(a0, a1, a2): dx/dt at the new time = a0 x_new + a1 x_old + a2 x_older. Backward Euler, or the variable-step
    BDF2 where ``order`` is 2 and there is a step before this one."""
    if order == 1 or dt_prev is None:
        return 1.0 / dt, -1.0 / dt, 0.0
    w = dt / dt_prev
    return (1.0 + 2.0 * w) / ((1.0 + w) * dt), -(1.0 + w) / dt, w * w / ((1.0 + w) * dt)


def bdf2_as_euler(dt, dt_prev):
    """The variable-step BDF2 step written as an implicit-Euler step: with w = dt / dt_prev,
    d/dt y at the new time = a0 (y_new - y*) / dt with y* = c1 y_n + c2 y_(n-1). Returns c1, c2, a0 (4/3, -1/3, 3/2
    for equal steps). So a BDF2 step is an implicit-Euler step of length dt / a0 from y*, and a model that has an
    Euler step has a BDF2 step: of the currents, the yoke's reaction potential, the applied potential and the circuit
    currents alike, since the equations are d/dt of their sum.

    The models use it only where dt <= 2 dt_prev: beyond a ratio of 1 + sqrt(2) the scheme is not zero-stable, and a
    step more than twice the one before is an Euler step in every run loop."""
    w = dt / dt_prev
    return (1.0 + w) ** 2 / (1.0 + 2.0 * w), -w * w / (1.0 + 2.0 * w), (1.0 + 2.0 * w) / (1.0 + w)


def bdf3_weights(h, h1, h2):
    """Variable-step BDF3 on the steps as they are (h the new one, h1 and h2 the two before, newest first).
    Returns (al, lag): dx/dt at the new time = al[0] x_new + al[1] x_n + al[2] x_(n-1) + al[3] x_(n-2), the
    derivative at the new time of the cubic through the four values; and lag, the weights of the quadratic through
    the last three at the new time (the predictor its error estimate is measured against).

    Used by the volume conductor only (DECISIONS D69): not A-stable, which diffusion does not ask for."""
    tau = np.array([h, 0.0, -h1, -h1 - h2])
    al = np.empty(4)
    al[0] = np.sum(1.0 / (tau[0] - tau[1:]))
    for j in (1, 2, 3):
        others = [m_ for m_ in (1, 2, 3) if m_ != j]
        al[j] = np.prod(tau[0] - tau[others]) / np.prod(tau[j] - tau[[m_ for m_ in range(4) if m_ != j]])
    lag = [np.prod([(h - tau[m_]) / (tau[j] - tau[m_]) for m_ in (1, 2, 3) if m_ != j]) for j in (1, 2, 3)]
    return al, lag


class LTEController:
    def __init__(self, rtol=1e-2, atol=None, safety=0.9, fmin=0.2, fmax=2.0, dt_min=1e-9, dt_max=np.inf,
                 dt_restart=None, order=1, scale="state", estimate="lte", fmin_accept=None, ratio_max=2.0):
        if order not in (1, 2, 3):
            raise ValueError("order is 1 (implicit Euler), 2 (BDF2) or 3 (BDF3)")
        if scale not in ("state", "run", "block"):
            raise ValueError("scale is 'state', 'block' or 'run'")
        if estimate not in ("lte", "extrapolation"):
            raise ValueError("estimate is 'lte' or 'extrapolation'")
        self.scale, self._largest = scale, {}
        self.estimate, self.fmin_accept, self.ratio_max = estimate, fmin_accept, float(ratio_max)
        self.order, self._p = int(order), 1  # _p: the order of the estimate last made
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
        for k, v in state.items():  # the largest value of the run is not forgotten at a breakpoint
            self._largest[k] = max(self._largest.get(k, 0.0), float(np.abs(v).max()) if np.size(v) else 0.0)

    def reset(self, state):
        self.start(state)

    def accept(self, state, dt):
        self.hist.append(({k: np.array(v, float, copy=True) for k, v in state.items()}, float(dt)))
        for k, v in self.hist[-1][0].items():
            self._largest[k] = max(self._largest.get(k, 0.0), float(np.abs(v).max()) if v.size else 0.0)
        self.hist = self.hist[-(self.order + 1) :]

    @property
    def can_estimate(self):
        return len(self.hist) >= 2 and self.hist[-1][1] is not None

    # ---------------------------------------------------------------- estimate
    def ratio(self, state, dt):
        """error ratio of the candidate new state reached with step dt (None without history)"""
        if not self.can_estimate:
            self.last = dict(ratio=None, block=None, index=None)
            return None
        (x0, _), (x1, dtp) = self.hist[-2:]
        # a third-order step needs three states behind it; the estimate of its local error a fourth
        need = 3 if self.estimate == "extrapolation" else 4
        third = self.order == 3 and len(self.hist) >= need and all(q[1] is not None for q in self.hist[-(need - 1):])
        if self.estimate == "extrapolation":  # a BDF2 step needs two states, and so does this estimate of it
            second = not third and self.order >= 2 and dt <= self.ratio_max * dtp * (1.0 + 1e-12)
        else:
            second = not third and self.order >= 2 and len(self.hist) >= 3 and self.hist[-2][1] is not None and dt <= self.ratio_max * dtp * (1.0 + 1e-12)
        self._p = 3 if third else 2 if second else 1
        if self.estimate == "extrapolation":
            # the distance to the extrapolation of one order LOWER than the step, with the exponent of the step
            w = dt / dtp
            if third:
                _, lag = bdf3_weights(dt, dtp, self.hist[-2][1])
                c, lw, olds = 0.25, [lag[0], lag[1], lag[2], 0.0], [self.hist[-1][0], self.hist[-2][0], self.hist[-3][0], self.hist[-3][0]]
            else:
                c = w / (1.0 + w) / 3.0 if second else 0.5
                second = False  # the predictor of both is the straight line through the last two states
        elif third:  # BDF3 against the cubic through the last four states: both exact for cubics, their errors on t^4
            h2, h3 = self.hist[2][1], self.hist[1][1]
            tau = np.array([-dt, -dt - dtp, -dt - dtp - h2, -dt - dtp - h2 - h3])  # the old states, seen from the new time
            al, _ = bdf3_weights(dt, dtp, h2)
            e_b = -float(al[1:] @ tau[:3] ** 4) / al[0]
            e_p = -float(np.prod(-tau))
            c = abs(e_b / (e_b - e_p))
            lw = [float(np.prod([(0.0 - tau[m]) / (tau[j] - tau[m]) for m in range(4) if m != j])) for j in range(4)]
            olds = [self.hist[3][0], self.hist[2][0], self.hist[1][0], self.hist[0][0]]
        elif second:  # BDF2 against the quadratic through the last three states
            xm, h2 = self.hist[-3][0], self.hist[-2][1]
            _, c2, a0 = bdf2_as_euler(dt, dtp)
            e_b = -c2 * dtp**3 + 3.0 * dt**3 / a0 - dt**3
            e_p = -dt * (dt + dtp) * (dt + dtp + h2)
            c = abs(e_b / (e_b - e_p))
            # Lagrange weights of the three states (at -h1 - h2, -h1, 0) at +h
            l0 = dt * (dt + dtp) / (h2 * (dtp + h2))
            l1 = -dt * (dt + dtp + h2) / (dtp * h2)
            l2 = (dt + dtp) * (dt + dtp + h2) / (dtp * (dtp + h2))
        else:
            c = dt / (dt + dtp)
        worst, wb, wi = 0.0, None, None
        for k, xn in state.items():
            if k not in x1:
                continue
            xn = np.asarray(xn, float)
            if third:
                pred = lw[0] * olds[0][k] + lw[1] * olds[1][k] + lw[2] * olds[2][k] + lw[3] * olds[3][k]
            else:
                pred = l0 * xm[k] + l1 * x0[k] + l2 * x1[k] if second else x1[k] + dt * (x1[k] - x0[k]) / dtp
            err = c * np.abs(xn - pred)
            if self.scale == "run":
                # relative to the largest value of the run so far, not of this instant: an oscillating state passes
                # through zero, and a tolerance relative to it there rejected a quarter of the steps (VolumeModel)
                # (a rejected candidate counts too, as it did in the volume's own loop: at the start from rest it is
                # the only measure of the state's size there is)
                big = self._largest[k] = max(self._largest.get(k, 0.0), float(np.abs(xn).max()) if xn.size else 0.0)
                sc = self.atol.get(k, 0.0) + self.rtol * big
            elif self.scale == "block":  # relative to the block's largest value now
                sc = self.atol.get(k, 0.0) + self.rtol * (float(np.abs(xn).max()) if xn.size else 0.0)
            else:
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
            f = self.safety * max(ratio, 1e-12) ** (-1.0 / (self._p + 1))
            f = min(self.fmax, max(self.fmin if self.fmin_accept is None else self.fmin_accept, f))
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
        f = min(1.0, max(self.fmin, self.safety * max(ratio, 1e-12) ** (-1.0 / (self._p + 1))))
        return float(max(self.dt_min, dt * f))
