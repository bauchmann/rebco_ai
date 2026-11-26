"""Time steps with free circuit currents on a no-insulation double pancake: charge through the turn-to-turn
contacts, hold, open the terminals and decay.

    python time_circuit.py NT NE [key=value ...]          this code
    python time_circuit.py NT NE old=/path/to/old/repo    the research code (sc2d), same steps

NT turns per pancake wound face-on (4 mm tape, 0.15 mm pitch, inner radius 20 mm), NE elements per turn, the
upper pancake modelled and mirrored about z = 0. Every turn is a circuit, shunted by its contact to the next
(rho_ct = 100 uOhm cm^2, one contact per turn). Terminal current: ramp to Ipk = 300 A in 10 s, hold 10 s, then
zero. Both codes take the same steps (the research code has no time loop for circuits; its drivers stepped
geometrically, as here). Options: linear=direct, Ipk=A, rho=Ohm m^2.
Results: docs/dev/PERFORMANCE.md.
"""

import sys
import time

import numpy as np

nt, ne = int(sys.argv[1]), int(sys.argv[2])
opt = dict(a.split("=", 1) for a in sys.argv[3:])
old = opt.get("old")
if old:
    sys.path.insert(0, old)
    from sc2d import kernels as log2d
    from sc2d.circuit import TurnLadder
    from sc2d.materials import KcKim, PowerLaw
    from sc2d.model import Model2D, Sheet
else:
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.circuit import TurnLadder
    from rebco_ai.kernels import log2d
    from rebco_ai.materials.critical_current import KcKim
    from rebco_ai.materials.sheet import PowerLaw

w, r0, pitch = 4e-3, 0.02, 0.15e-3
Ipk, rho = float(opt.get("Ipk", 300.0)), float(opt.get("rho", 1e-8))
law = PowerLaw(KcKim(), n=30.0)
r = r0 + np.arange(nt) * pitch
sheets = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=ne, grade=0.7) for j in range(nt)]
t0 = time.perf_counter()
m = Model2D(sheets, [dict(circuit=j, weight=1.0) for j in range(nt)], images=log2d.Images.half_even_x(), metric="axi")
t_setup = time.perf_counter() - t0
if not old and "linear" in opt:
    m.linear = opt["linear"]
IT = lambda t: Ipk * min(t / 10.0, 1.0) if t <= 20.0 else 0.0
net = TurnLadder(m.nc, range(nt), rho / (w * 2 * np.pi * r), mult=2, I_T=IT)


def times(t0, t1, dt0, growth, dt_max):
    out, t, dt = [], t0, dt0
    while t < t1 - 1e-12:
        h = min(dt, dt_max)
        tn = t1 if t1 - t <= h * (1 + 1e-9) else (t + 0.5 * (t1 - t) if t1 - t < 2 * h else t + h)
        out.append(tn)
        t, dt = tn, dt * growth
    return out


seq = times(0.0, 10.0, 0.02, 1.3, 0.1) + times(10.0, 20.0, 0.02, 1.3, 1.0) + times(20.0, 60.0, 1e-3, 1.3, 2.0)
presc = np.full(m.nc, np.nan)
x, u, I, z, t = np.zeros(m.N), np.zeros(m.ng), np.zeros(m.nc), np.zeros(0), 0.0
newton = 0
Ihold = None
t0 = time.perf_counter()
for tn in seq:
    x, u, I, z, V, info = m.step_net(x, t, tn, presc, net, I, z, x_guess=x, u0=u, I_guess=I)
    assert info["ok"], (t, tn)
    newton += info["newton"]
    t = tn
    if abs(t - 20.0) < 1e-9:
        Ihold = I.copy()
t_run = time.perf_counter() - t0
print(f"{'old' if old else 'new'} NT {nt} NE {ne}: N {m.N}, setup {t_setup:.2f} s, run {t_run:.2f} s, steps {len(seq)}, Newton {newton}")
print(f"    I(20 s) turn 0 / last {Ihold[0]!r} / {Ihold[-1]!r} A, I(60 s) {I[0]!r} / {I[-1]!r} A")
if not old:
    print("   ", m.stats)
