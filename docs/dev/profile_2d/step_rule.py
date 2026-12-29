"""The two rules of the error-driven step on a production case with transport current: the first ramp of the 14 T
block coil (``benchmarks.hts14``, 27485 A at 20.6 A/s, 600 s of flat top, nonlinear yoke, Kc(B)).

    python step_rule.py [lines=3] [ne=20] [dt=10 | rtol=1e-3 rule=lte|volume] [scheme=bdf2]

dt: fixed steps (the reference with a small one). rtol with rule: error-driven steps, "lte" (the sheet models'
default: estimate "lte", scale "state") or "volume" (estimate "extrapolation", scale "run")."""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import hts14

opt = dict(a.split("=", 1) for a in sys.argv[1:])
m = hts14.build(n_lines=int(opt.get("lines", 3)), ne=int(opt.get("ne", 20)))
t_ramp = float(round(hts14.I_NOM / hts14.RAMP_RATE))
tr = np.array([[0.0, 0.0], [t_ramp, hts14.I_NOM], [t_ramp + 600.0, hts14.I_NOM]])
cur = lambda t: np.array([np.interp(t, tr[:, 0], tr[:, 1])])
kw = dict(breakpoints=list(tr[:, 0]), record=list(tr[1:, 0]), scheme=opt.get("scheme", "bdf2"))
if "rtol" in opt:
    lte = dict(rtol=float(opt["rtol"]))
    if opt.get("rule", "lte") == "volume":
        lte.update(estimate="extrapolation", scale="run")
    kw.update(lte=lte, dt_max=600.0)
else:
    dt = float(opt.get("dt", 10.0))
    kw.update(dt_max=dt, dt_plateau=(dt, 1.0), dt_corner=False)
t0 = time.perf_counter()
out = m.run(cur, tr[-1, 0], **kw)
st = m.stats
for r in out:
    B1, bn, _ = hts14.multipoles(r["C"])
    print(f"RESULT {opt} t {r['t']:.0f} Qtr {r['Qtr']:.9e} Q {r['Q']:.9e} B1 {B1:.9f} b3 {bn[2]:.6f} b5 {bn[4]:.6f}", flush=True)
print(f"COUNT {opt} N {m.N} steps {m.nsteps} rejected {m.nrej} newton {st['newton']} wall {time.perf_counter() - t0:.0f} s", flush=True)
