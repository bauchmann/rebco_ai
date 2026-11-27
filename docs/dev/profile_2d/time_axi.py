"""Time the axisymmetric 2D solver on a double pancake: setup (ring-kernel matrices) and a current ramp.

    python time_axi.py NT NE [key=value ...]          this code
    python time_axi.py NT NE old=/path/to/old/repo    the research code (sc2d), same case

NT turns per pancake wound face-on (4 mm tape, 0.15 mm pitch, inner radius 20 mm), NE elements per turn, the
upper pancake modelled and mirrored about z = 0; insulated turns in series, Kim law (Kc(B) in the Newton
Jacobian). Ramp to Ipk = 300 A in 100 s, then a 100 s plateau, 100 steps each; 300 A is about 60 % of the in-field
critical current of the 20-turn coil (0.35 T in the bore) and 40 % for 10 turns.
Options: graded=0 (uniform Gauss order, as the research code), linear=direct, steps=N, Ipk=A.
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
    from sc2d.materials import KcKim, PowerLaw
    from sc2d.model import Model2D, Sheet

    metric = "axi"
else:
    from rebco_ai.em2d import Axisymmetric, Model2D, Sheet
    from rebco_ai.kernels import log2d
    from rebco_ai.materials.critical_current import KcKim
    from rebco_ai.materials.sheet import PowerLaw

    metric = Axisymmetric(graded=opt.get("graded", "1") != "0")

law = PowerLaw(KcKim(), n=30.0)
sheets = [Sheet((0.2e-3, 0.02 + j * 0.15e-3), (4.2e-3, 0.02 + j * 0.15e-3), law, group=j, ne=ne, grade=0.7) for j in range(nt)]
t0 = time.perf_counter()
m = Model2D(sheets, [dict(circuit=0, weight=1.0) for _ in range(nt)], images=log2d.Images.half_even_x(), metric=metric)
t_setup = time.perf_counter() - t0
if not old and "linear" in opt:
    m.linear = opt["linear"]
Ipk = float(opt.get("Ipk", 300.0))
steps = int(opt.get("steps", 100))
cur = lambda t: np.array([Ipk * min(t, 100.0) / 100.0])
t0 = time.perf_counter()
out = m.run(cur, 200.0, breakpoints=[100.0], record=[100.0, 200.0], dt_max=100.0 / steps, dI_max=Ipk / steps, dt_plateau=(100.0 / steps, 1.5), scheme="euler")
t_run = time.perf_counter() - t0
x = out[-1]["x"]
print(f"{'old' if old else 'new'} NT {nt} NE {ne}: N {m.N}, setup {t_setup:.2f} s, run {t_run:.2f} s, steps {m.nsteps}, rejected {m.nrej}")
print(f"    Q {out[-1]['Q']!r} J, Qtr {out[-1]['Qtr']!r} J, W {out[-1]['W']!r} J, Bz(0,0) {float(m.bz_axis(x, 0.0)[0])!r} T, u1 {out[0]['u'][0]!r} V")
if not old:
    print("   ", m.stats)
