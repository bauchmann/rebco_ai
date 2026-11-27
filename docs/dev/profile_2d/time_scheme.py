"""Implicit Euler against BDF2 on the 14 T block-coil benchmark's first ramp and flat top, development mesh
(3 lines per cable x 20 elements, 4560 unknowns, yoke, Kc(B) in the Jacobian, n = 30), dense.

    python time_scheme.py [steps=20,10,5] [ref=2.5] [lines=3] [ne=20] [corner=1]

corner=1: the flat top starts with a twentieth of the step, growing by 1.3 (the relaxation behind the corner
needs it in any scheme); the ramp has uniform steps either way. corner=0 (the first measurement, 2026-11-27):
the RUN starts with a twentieth of the step and the flat top continues with the ramp's step.
Reference: BDF2 with steps of ``ref`` seconds. Results: ../PROFILE_2D.md and ../PERFORMANCE.md.
"""

import sys
import time

from rebco_ai.benchmarks import hts14

opt = dict(a.split("=", 1) for a in sys.argv[1:])
steps = [float(v) for v in opt.get("steps", "20,10,5").split(",")]
nl, ne = int(opt.get("lines", 3)), int(opt.get("ne", 20))


def run(scheme, dt):
    t0 = time.perf_counter()
    if int(opt.get("corner", 1)):
        res = hts14.first_ramp(n_lines=nl, ne=ne, dt_max=dt, scheme=scheme, dt_plateau=(dt, 1.3), dt_corner=dt / 20.0)
    else:
        res = hts14.first_ramp(n_lines=nl, ne=ne, dt_max=dt, scheme=scheme, dt_plateau=(dt / 20.0, 1.3))
    m, (ramp, flat) = res["model"], res["records"]
    b3 = [mp[1][2] for mp in res["multipoles"]]
    bal = [(r["Wsrctr"] - r["Wtot"] - r["Qtr"]) / r["Qtr"] for r in (ramp, flat)]
    return dict(Qtr=[ramp["Qtr"], flat["Qtr"]], Q=[ramp["Q"], flat["Q"]], b3=b3, B1=[mp[0] for mp in res["multipoles"]], bal=bal, steps=m.nsteps,
                newton=m.stats["newton"], rej=m.nrej, wall=time.perf_counter() - t0)  # fmt: skip


ref = run("bdf2", float(opt.get("ref", 2.5)))
print(f"reference bdf2 {opt.get('ref', 2.5)} s: ramp loss {ref['Qtr'][0]:.6g} J/m, with flat top {ref['Qtr'][1]:.6g}, b3 {ref['b3'][0]:.4f} / {ref['b3'][1]:.4f}, "
      f"balance {ref['bal'][0]:+.2e} / {ref['bal'][1]:+.2e}, {ref['steps']} steps, {ref['newton']} Newton, {ref['wall']:.0f} s", flush=True)  # fmt: skip
for dt in steps:
    for scheme in ("euler", "bdf2"):
        r = run(scheme, dt)
        print(f"{scheme:5s} {dt:5.1f} s  steps {r['steps']:4d}  Newton {r['newton']:5d}  rejected {r['rej']}  {r['wall']:6.0f} s   "
              f"ramp loss: trapezoid {r['Qtr'][0] / ref['Qtr'][0] - 1:+7.2%} rectangle {r['Q'][0] / ref['Qtr'][0] - 1:+7.2%}   "
              f"with flat top: trapezoid {r['Qtr'][1] / ref['Qtr'][1] - 1:+7.2%} rectangle {r['Q'][1] / ref['Qtr'][1] - 1:+7.2%}   "
              f"b3 {r['b3'][0] - ref['b3'][0]:+.4f} / {r['b3'][1] - ref['b3'][1]:+.4f}   balance {r['bal'][0]:+.2%} / {r['bal'][1]:+.2%}", flush=True)  # fmt: skip
