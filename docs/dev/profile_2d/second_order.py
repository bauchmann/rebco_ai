"""Would a second-order time integrator give better losses than implicit Euler at the same steps? A prototype
of BDF2 (variable step), driven from outside the solver, against implicit Euler on the three cases of
heat_books.py (a no-insulation pancake of 5 turns), with converged references.

BDF2 replaces (x - x_old) / dt by (a0 x + a1 x_old + a2 x_older) / dt. That is an implicit-Euler step of length
dt / a0 from the state -(a1 x_old + a2 x_older) / a0, so ``Model2D.step`` and ``step_net`` do it unchanged
(no yoke, no applied field and no lumped inductance here: those terms would need the same treatment).
The first step after a corner of the excitation is an Euler step (the derivative jumps there).
Loss books for both schemes: "rectangle" (dt x power at the end of the step) and "trapezoid".

    python second_order.py
Results: ../PROFILE_2D.md, "A second-order integrator".
"""

import time

import numpy as np

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.circuit import TurnLadder, turn_contact_resistance
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

W, R0, PITCH, NT = 4e-3, 0.02, 0.15e-3, 5
RAD = R0 + np.arange(NT) * PITCH
LAW = PowerLaw(KcConst(2e5), n=25.0)
RC = turn_contact_resistance(1e-8, W, 2 * np.pi * RAD)


def pancake(series=False, ne=8):
    sheets = [Sheet((0.2e-3, RAD[j]), (0.2e-3 + W, RAD[j]), LAW, group=j, ne=ne, grade=0.5) for j in range(NT)]
    return Model2D(sheets, [dict(circuit=0 if series else j, weight=1.0) for j in range(NT)], images=log2d.Images.half_even_x(), metric="axi")


def grid(t0, t1, dt0, growth=1.0, dt_max=np.inf):
    t, dt, out = t0, dt0, [t0]
    while t < t1 - 1e-12:
        dt = min(dt, dt_max)
        t = t1 if t + 1.5 * dt > t1 else t + dt
        out.append(t)
        dt *= growth
    return out


def integrate(scheme, times, corners, step, power, state):
    """state: dict of arrays that are differentiated in time (x, and I for a network) plus what the step carries."""
    hist = [state]
    P = [power(state, times[0])]
    newton = 0
    for k in range(1, len(times)):
        t, dt = times[k], times[k] - times[k - 1]
        s1 = hist[-1]
        restart = scheme == "euler" or len(hist) < 2 or any(abs(times[k - 1] - c) < 1e-12 for c in corners)
        if restart:
            old, dte = s1, dt
        else:
            w = dt / (times[k - 1] - times[k - 2])
            a0, a1, a2 = (1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)
            old = {q: -(a1 * s1[q] + a2 * hist[-2][q]) / a0 if q in ("x", "I") else s1[q] for q in s1}
            dte = dt / a0
        guess = None if len(hist) < 2 else {q: s1[q] + (s1[q] - hist[-2][q]) * min(dt / (times[k - 1] - times[k - 2]), 2.0) for q in ("x", "I") if q in s1}
        new, nn = step(old, t - dte, t, guess, s1)
        newton += nn
        hist.append(new)
        P.append(power(new, t))
    t, P = np.array(times), np.array(P)
    d = np.diff(t)
    return dict(rect=np.concatenate([[0.0], np.cumsum(d * P[1:])]), trap=np.concatenate([[0.0], np.cumsum(0.5 * d * (P[1:] + P[:-1]))]), t=t,
                state=hist[-1], newton=newton, steps=len(t) - 1)  # fmt: skip


def at(res, t, book):
    return float(res[book][int(np.argmin(np.abs(res["t"] - t)))])


# ---------------------------------------------------------------- C: prescribed current ramp, turns in series
def ramp(scheme, nstep, restart=False):
    """restart: the hold begins with a step of a twentieth, growing by 1.3 (what ``Model2D.run`` does on a plateau)."""
    m = pancake(series=True, ne=16)
    cur = lambda t: np.array([600.0 * min(t, 1.0)])

    def step(old, t_old, t, guess, last):
        x, u, info = m.step(old["x"], t_old, t, m.group_currents(cur(t)), x_guess=None if guess is None else guess["x"], u0=last["u"])
        assert info["ok"]
        return dict(x=x, u=u), info["newton"]

    def power(s, t):
        K = m.Dx @ s["x"]
        return m.n_copies * float((m.hw * m.Efield(K)[0] * K).sum())

    hold = grid(1.0, 2.0, 0.05 / nstep, 1.3, 1.0 / nstep) if restart else grid(1.0, 2.0, 1.0 / nstep)
    return integrate(scheme, grid(0.0, 1.0, 1.0 / nstep) + hold[1:], [1.0], step, power, dict(x=np.zeros(m.N), u=np.zeros(m.ng)))


# ---------------------------------------------------------------- A, B: the ladder, charged and then opened
def ladder(scheme, times, state=None):
    """state None: charging, 0 -> 150 A in 0.5 s and hold. With a state: the terminals are open from the first
    instant (terminal current zero), so that the power at the start of the discharge is the discharge's."""
    m = pancake()
    net = TurnLadder(m.nc, range(NT), RC, mult=2, I_T=(lambda t: 150.0 * min(t / 0.5, 1.0)) if state is None else (lambda t: 0.0))

    def step(old, t_old, t, guess, last):
        x, u, I, _, _, info = m.step_net(old["x"], t_old, t, np.zeros(m.nc), net, old["I"], np.zeros(0), x_guess=None if guess is None else guess["x"],
                                         u0=last["u"], I_guess=None if guess is None else guess["I"])  # fmt: skip
        assert info["ok"]
        return dict(x=x, u=u, I=I), info["newton"]

    def power(s, t):
        K = m.Dx @ s["x"]
        return 2.0 * float((m.hw * m.Efield(K)[0] * K).sum()) + net.power(t, s["I"], [])["contacts"]

    s0 = dict(x=np.zeros(m.N), u=np.zeros(m.ng), I=np.zeros(m.nc)) if state is None else state
    res = integrate(scheme, times, [0.5, 0.8], step, power, s0)
    res["W"] = 2.0 * m.energy_circuits(res["state"]["x"], res["state"]["I"])
    return res


def line(label, res, ref, t):
    return (f"   {label:28s} steps {res['steps']:5d}  Newton {res['newton']:5d}   rectangle {at(res, t, 'rect') / ref - 1:+8.2%}   "
            f"trapezoid {at(res, t, 'trap') / ref - 1:+8.2%}")  # fmt: skip


t0 = time.perf_counter()
ref = {s: ramp(s, 2000) for s in ("euler", "bdf2")}
print("C  reference, 2000 steps per second: loss at the end of the ramp, Euler rectangle / trapezoid, BDF2 rectangle / trapezoid:",
      [round(at(ref[s], 1.0, b), 7) for s in ref for b in ("rect", "trap")])  # fmt: skip
refC = [at(ref["bdf2"], t, "trap") for t in (1.0, 2.0)]
for k, (t, name) in enumerate(((1.0, "C1 current ramp to 0.75 Ic: loss at the end of the ramp"), (2.0, "C2 the same, after 1 s of hold, uniform steps"))):
    print(name, f"(reference {refC[k]:.6g} J)")
    for n in (10, 20, 50, 200):
        for s in ("euler", "bdf2"):
            print(line(f"{s:5s} {n:3d} steps per second", ramp(s, n), refC[k], t))
print(f"C3 loss of the hold alone ({refC[1] - refC[0]:.6g} J), uniform steps / the hold started with a twentieth of the step, growing by 1.3")
for n in (10, 20, 50):
    for s in ("euler", "bdf2"):
        for rs in (False, True):
            r = ramp(s, n, rs)
            print(f"   {s:5s} {n:3d} steps per second, {'restart' if rs else 'uniform':8s} steps {r['steps']:4d}  Newton {r['newton']:4d}   "
                  + "   ".join(f"{b} {(at(r, 2.0, b) - at(r, 1.0, b)) / (refC[1] - refC[0]) - 1:+8.2%}" for b in ("rect", "trap")))  # fmt: skip

fineA = {s: ladder(s, grid(0.0, 0.5, 2e-4) + grid(0.5, 0.8, 2e-4)[1:]) for s in ("euler", "bdf2")}
print("A  reference, steps of 0.2 ms: heat to 0.8 s, Euler rectangle / trapezoid, BDF2 rectangle / trapezoid:",
      [round(at(fineA[s], 0.8, b), 8) for s in fineA for b in ("rect", "trap")])  # fmt: skip
refA = at(fineA["bdf2"], 0.8, "trap")
print(f"A  charging through the contacts, heat in contacts and tapes to 0.8 s (reference {refA:.6g} J)")
for dt in (0.05, 0.02, 0.01, 0.005):
    for s in ("euler", "bdf2"):
        print(line(f"{s:5s} steps of {dt:g} s", ladder(s, grid(0.0, 0.5, dt) + grid(0.5, 0.8, dt)[1:]), refA, 0.8))
start = fineA["bdf2"]
print(f"B  discharge with open terminals from the reference state ({start['W']:.6g} J stored): heat against the field energy released")
for dt0, g in ((5e-3, 1.3), (1e-3, 1.3), (1e-3, 1.1), (1e-3, 1.05), (2e-4, 1.02)):
    for s in ("euler", "bdf2"):
        r = ladder(s, grid(0.8, 3.0, dt0, g, 0.2), state=start["state"])
        rel = start["W"] - r["W"]
        print(f"   {s:5s} dt0 {dt0:g}, growth {g:g}".ljust(32) + f"steps {r['steps']:5d}  Newton {r['newton']:5d}   rectangle {r['rect'][-1] / rel - 1:+8.2%}   "
              f"trapezoid {r['trap'][-1] / rel - 1:+8.2%}   left in the field {r['W'] / start['W']:.2e}")  # fmt: skip
print(f"{time.perf_counter() - t0:.0f} s")
