"""Newton iterations per time step on the 14 T block-coil benchmark, against the mesh, the power-law exponent
and the grading: the first seconds of the first ramp at 20.6 A/s in steps of 10 s, dense matrices.

    python newton_count.py [cases=3x20,15x4] [T=100] [n=30] [grade=0.78] [noiron=1] [direct=1] [history=8]

cases: lines per cable x elements across the tape. history=k also prints the Newton history of step k (largest
update, largest change of K over Kc, residual norm of the field equations before each linear solve).
Results and what they mean: ../PROFILE_2D.md, "Newton iterations per step".
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import hts14

opt = dict(a.split("=", 1) for a in sys.argv[1:])
T, hist = float(opt.get("T", 100.0)), int(opt.get("history", 0))
for case in opt.get("cases", "3x20,15x4").split(","):
    nl, ne = (int(v) for v in case.split("x"))
    m = hts14.build(n_lines=nl, ne=ne, n=float(opt.get("n", 30.0)), grade=float(opt.get("grade", 0.78)), iron=not opt.get("noiron"))
    if opt.get("direct"):
        m.linear = "direct"
    per, last, log, logs = [], [0], [], []
    solve = m._lin_solve

    def lin_solve(dt, dE, rhs, R=None, ext=None, UW=None, solve=solve, m=m, log=log):
        d = solve(dt, dE, rhs, R, ext, UW=UW)
        dx = d[: m.N]
        log.append((float(np.max(np.abs(dx))), float(np.max(np.abs(m.Dx @ dx)[m.pl_mask] / m.kc[m.pl_mask])), float(np.linalg.norm(rhs[: m.N]))))
        return d

    def after_step(mm, x, t, per=per, last=last, log=log, logs=logs):
        per.append(mm.stats["newton"] - last[0])
        last[0] = mm.stats["newton"]
        logs.append(list(log))
        log.clear()

    m._lin_solve = lin_solve
    t0 = time.perf_counter()
    out = m.run(lambda t: np.array([hts14.RAMP_RATE * t]), T, record=[T], dt_max=10.0, dt_plateau=(10.0, 1.0), callback=after_step, scheme="euler")
    print(f"{nl:2d} x {ne:2d}  N {m.N:5d}  Newton per step {per}  total {sum(per)}  rejected {m.nrej}  {time.perf_counter() - t0:.1f} s  "
          f"loss {out[-1]['Q']:.4g} J/m", flush=True)  # fmt: skip
    if hist:
        for dx, dk, r in logs[hist - 1]:
            print(f"      step {hist}: max|dx| {dx:9.3e} A   max|dK|/Kc {dk:9.3e}   |r| {r:9.3e}")
