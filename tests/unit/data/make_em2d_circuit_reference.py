"""Regenerate em2d_circuit_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, sc2d): steps with
free circuit currents (``step_circ``, ``step_net``) in both metrics.

    python make_em2d_circuit_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-26 (macOS arm64, numpy 2.5 with Accelerate, scipy 1.18).
The old code has no time loop for circuits (its drivers wrote their own), so what is stored is a sequence of
steps: the times, and x, u, I, z, V after each.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from sc2d.circuit import DiodeString, TurnLadder
from sc2d.kernels import Images
from sc2d.materials import KcKim, Ohmic, PowerLaw
from sc2d.model import Model2D, Sheet

L = lambda a: np.asarray(a, float).tolist()
ref = {}


def times(t0, t1, dt0, growth, dt_max):
    """geometric steps from t0 landing on t1"""
    out, t, dt = [], t0, dt0
    while t < t1 - 1e-12:
        h = min(dt, dt_max)
        tn = t1 if t1 - t <= h * (1 + 1e-9) else (t + 0.5 * (t1 - t) if t1 - t < 2 * h else t + h)
        out.append(tn)
        t, dt = tn, dt * growth
    return out


# ---------------------------------------------------------------- A. Cartesian ladder with lumped turn length
# Quarter model of a small double racetrack (x >= 0: one leg, y >= 0: one racetrack), the return leg and the other
# racetrack as images. 6 turns, each its own circuit with ell = its perimeter; a copper ring soldered to turn 0
# (same group: "composite") and a separate closed copper ring (its own circuit, V = 0); a lumped end inductance.
def ladder_model():
    N, rin, pitch, w, gap, Ls = 6, 15e-3, 0.3e-3, 4e-3, 4e-3, 0.3
    law = PowerLaw(KcKim(), n=25.0)
    x = rin + (np.arange(N) + 0.5) * pitch
    P = 2 * Ls + 2 * np.pi * x
    y0, y1 = gap / 2, gap / 2 + w
    sheets = [Sheet((x[k], y0), (x[k], y1), law, group=k, ne=10, grade=0.6) for k in range(N)]
    groups = [dict(circuit=k, weight=1.0, ell=float(P[k])) for k in range(N)]
    cu = Ohmic(3e-10 / 0.5e-3)
    for i in range(2):                                   # ring soldered to turn 0
        sheets.append(Sheet((rin - 1e-3 + (i + 0.5) * 0.5e-3, y0), (rin - 1e-3 + (i + 0.5) * 0.5e-3, y1), cu, group=0, ne=4))
    xr = rin + N * pitch + 1e-3
    groups.append(dict(circuit=N, weight=1.0, ell=float(2 * Ls + 2 * np.pi * xr)))
    sheets.append(Sheet((xr, y0), (xr, y1), cu, group=N, ne=4))        # separate closed ring
    m = Model2D(sheets, groups, images=Images(((1, 1, 1.0), (-1, 1, -1.0), (1, -1, 1.0), (-1, -1, -1.0))))
    r = np.arange(N + 1)
    m.Llump[:, :] = 2e-7 * np.exp(-np.abs(r[:, None] - r[None, :]) / 3.0)
    m.Llump[N, :] = m.Llump[:, N] = 0.0
    R = 2e-7 / (w * P)                                    # rho_ct = 2 mOhm cm^2
    return m, N, R


m, N, R = ladder_model()
IT = lambda t: 400.0 * min(t / 0.5, 1.0)
net = TurnLadder(m.nc, range(N), R, loops=[N], mult=2, I_T=IT)
presc = np.full(m.nc, np.nan)
x, u, I, z, t = np.zeros(m.N), np.zeros(m.ng), np.zeros(m.nc), np.zeros(0), 0.0
steps = []
seq = times(0.0, 0.5, 5e-3, 1.3, 0.1) + times(0.5, 1.5, 1e-2, 1.3, 0.3)
for tn in seq:
    x, u, I, z, V, info = m.step_net(x, t, tn, presc, net, I, z, x_guess=x, u0=u, I_guess=I)
    assert info["ok"]
    t = tn
    steps.append(dict(t=t, x=L(x), u=L(u), I=L(I), z=L(z), V=L(V), P=net.power(t, I, z)))
net.extract(1e-4, DiodeString(1e-3, 1e-6))                # open the supply into 0.1 mOhm and a (weak) diode string
z = np.array([IT(t)])
for tn in times(1.5, 2.5, 1e-3, 1.3, 0.2):
    x, u, I, z, V, info = m.step_net(x, t, tn, presc, net, I, z, x_guess=x, u0=u, I_guess=I)
    assert info["ok"]
    t = tn
    steps.append(dict(t=t, x=L(x), u=L(u), I=L(I), z=L(z), V=L(V), P=net.power(t, I, z)))
ref["ladder_cart"] = dict(steps=steps, N=int(m.N), nc=int(m.nc), t_switch=1.5, R=L(R), Llump=L(m.Llump),
                          L_uniform=L(m.inductance_uniform()))

# the same charge with step_circ's rows
m, N, R = ladder_model()
x, u, I, t = np.zeros(m.N), np.zeros(m.ng), np.zeros(m.nc), 0.0
steps = []
for tn in seq[:8]:
    free = {k: (1.0, float(R[k]), -float(R[k]) * IT(tn)) for k in range(N)}
    free[N] = (1.0, 0.0, 0.0)
    x, u, I, V, info = m.step_circ(x, t, tn, presc, free, I, x_guess=x, u0=u, I_guess=I)
    t = tn
    steps.append(dict(t=t, x=L(x), u=L(u), I=L(I), V=L(V)))
ref["ladder_cart_circ"] = dict(steps=steps)


# ---------------------------------------------------------------- B. axisymmetric no-insulation pancake
# Half of a double pancake (mirror about z = 0), 6 turns wound face-on, every turn a circuit shunted by its
# contact to the next: charge through the contacts, hold, then open the terminals (I_T = 0) and let it decay.
def pancake_model():
    nt, w, r0, pitch = 6, 4e-3, 0.02, 0.15e-3
    law = PowerLaw(KcKim(), n=25.0)
    r = r0 + np.arange(nt) * pitch
    sheets = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=12, grade=0.5) for j in range(nt)]
    m = Model2D(sheets, [dict(circuit=j, weight=1.0) for j in range(nt)], images=Images.half_even_x(), metric="axi")
    return m, nt, 1e-8 / (w * 2 * np.pi * r)              # rho_ct = 100 uOhm cm^2


m, nt, R = pancake_model()
IT = lambda t: 200.0 * min(t / 2.0, 1.0) if t <= 4.0 else 0.0
net = TurnLadder(m.nc, range(nt), R, mult=2, I_T=IT)
presc = np.full(m.nc, np.nan)
x, u, I, z, t = np.zeros(m.N), np.zeros(m.ng), np.zeros(m.nc), np.zeros(0), 0.0
steps = []
for tn in times(0.0, 2.0, 0.02, 1.3, 0.25) + times(2.0, 4.0, 0.02, 1.3, 0.5) + times(4.0, 4.0 + 1e-3, 1e-3, 1.0, 1.0) + times(4.0 + 1e-3, 8.0, 5e-3, 1.4, 1.0):
    x, u, I, z, V, info = m.step_net(x, t, tn, presc, net, I, z, x_guess=x, u0=u, I_guess=I)
    assert info["ok"]
    t = tn
    steps.append(dict(t=t, x=L(x), u=L(u), I=L(I), z=L(z), V=L(V), P=net.power(t, I, z)))
ref["pancake_ni_contact"] = dict(steps=steps, N=int(m.N), nc=int(m.nc), R=L(R))

Path(__file__).with_name("em2d_circuit_reference.json").write_text(json.dumps(ref))
print({k: len(v["steps"]) for k, v in ref.items()}, {k: v["steps"][-1]["I"][:3] for k, v in ref.items()})
