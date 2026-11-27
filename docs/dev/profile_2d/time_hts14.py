"""Time the 2D solver with iron on the 14 T block-coil benchmark (``rebco_ai.benchmarks.hts14``), the case
`dev_par` of PROFILE_2D.md: 3 homogenised lines per cable x 20 elements (4560 unknowns), nonlinear yoke, first
ramp to 27485 A in 1334 s and a 600 s plateau, steps of 10 s.

    python time_hts14.py [ramp=short] [linear=direct]          this code
    python time_hts14.py old=/path/to/research/repo            the research code (sc2d), same case

ramp=short: the first 100 s only (2060 A), for a quick check.
Results: docs/dev/PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
old = opt.get("old")
if opt.get("ramp") == "short":
    tr, rec = np.array([[0, 0], [100.0, 2060.0]]), [100.0]
else:
    tr, rec = np.array([[0, 0], [1334.0, 27485.0], [1934.0, 27485.0]]), [1334.0, 1934.0]
cur = lambda t: np.array([np.interp(t, tr[:, 0], tr[:, 1])])
t0 = time.perf_counter()
if old:
    sys.path.insert(0, old)
    from sc2d.models import hts14

    m = hts14.build(n_lines=3, ne=20, grade=0.78, circuit="parallel", h_hole=4e-3, h_outer=16e-3)
else:
    from rebco_ai.benchmarks import hts14

    m = hts14.build(n_lines=3, ne=20, grade=0.78, circuit="parallel", yoke="h4_16mm")
    if "linear" in opt:
        m.linear = opt["linear"]
t_setup = time.perf_counter() - t0
t0 = time.perf_counter()
out = m.run(cur, tr[-1, 0], breakpoints=list(tr[:, 0]), record=rec, dt_max=10.0, dt_plateau=(10.0, 1.0), kappa_iters=3, scheme="euler")
t_run = time.perf_counter() - t0
Cn = out[-1]["C"]
print(f"{'old' if old else 'new'}: N {m.N}, setup {t_setup:.1f} s, run {t_run:.1f} s, steps {m.nsteps}, rejected {m.nrej}")
print(f"    Q {[r['Q'] for r in out]!r} J/m, Qtr {[r['Qtr'] for r in out]!r}, B1 {Cn[0].real!r} T, b3 {1e4 * Cn[2].real / Cn[0].real!r}")
if not old:
    print("   ", m.stats, m.iron.stats)
