"""Time the 2D solver with iron on the 14 T block-coil benchmark (HTS14), the case `dev_par` of PROFILE_2D.md:
3 homogenised lines per cable x 20 elements (4560 unknowns), nonlinear yoke, first ramp to 27485 A in 1334 s
and a 600 s plateau, steps of 10 s.

    python time_hts14.py old=/path/to/research/repo [code=old] [ramp=short] [linear=direct]

The benchmark's definition is NOT in this repository: turn positions, cable data, the yoke mesh and the B-H
curve are read from the research repository at run time (sc2d/models/hts14.py, sc2d/data/hts14_yoke_h4_16mm.npz,
block_benchmark/getdp_model/bh.txt). code=old runs the research code itself on the same case.
ramp=short: the first 100 s only (2060 A), for a quick check.
Results: docs/dev/PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
old = opt["old"]
sys.path.insert(0, old)
from sc2d.models import hts14  # noqa: E402  (geometry constants only, unless code=old)

n_lines, ne, grade = 3, 20, 0.78
if opt.get("ramp") == "short":
    tr, rec = np.array([[0, 0], [100.0, 2060.0]]), [100.0]
else:
    tr, rec = np.array([[0, 0], [1334.0, 27485.0], [1934.0, 27485.0]]), [1334.0, 1934.0]
cur = lambda t: np.array([np.interp(t, tr[:, 0], tr[:, 1])])
t0 = time.perf_counter()
if opt.get("code") == "old":
    m = hts14.build(n_lines=n_lines, ne=ne, grade=grade, circuit="parallel", h_hole=4e-3, h_outer=16e-3)
else:
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em2d.iron import Iron, IronMesh
    from rebco_ai.kernels.log2d import Images
    from rebco_ai.materials.bh import BHCurve
    from rebco_ai.materials.critical_current import KcFleiter
    from rebco_ai.materials.sheet import PowerLaw

    C = hts14.CABLE
    mult = C["n_tapes"] // n_lines
    pitch = C["bare_w"] / n_lines
    law = PowerLaw(KcFleiter.hts14(T=20.0, delta=1.9e-6, Beps=0.6, layers=mult), n=30.0)
    sheets, groups = [], []
    for k, t in enumerate(hts14.turns()):
        for j in range(n_lines):
            x = t["xc"] + (j - (n_lines - 1) / 2) * pitch
            sheets.append(Sheet((x, t["yc"] - C["bare_h"] / 2), (x, t["yc"] + C["bare_h"] / 2), law, group=k, ne=ne, grade=grade))
        groups.append(dict(circuit=0, weight=1.0))
    fe = Iron(IronMesh.load(old + "/sc2d/data/hts14_yoke_h4_16mm.npz"), BHCurve.from_file(hts14.BH_FILE, source="HTS14 benchmark, bh.txt"))
    m = Model2D(sheets, groups, images=Images.quarter_odd(), iron=fe, aperture=dict(x0=0.0, y0=hts14.Y_AP, R_ref=17e-3, npts=128))
    if "linear" in opt:
        m.linear = opt["linear"]
t_setup = time.perf_counter() - t0
t0 = time.perf_counter()
out = m.run(cur, tr[-1, 0], breakpoints=list(tr[:, 0]), record=rec, dt_max=10.0, dt_plateau=(10.0, 1.0), kappa_iters=3)
t_run = time.perf_counter() - t0
Cn = out[-1]["C"]
print(f"{opt.get('code', 'new')}: N {m.N}, setup {t_setup:.1f} s, run {t_run:.1f} s, steps {m.nsteps}, rejected {m.nrej}")
print(f"    Q {[r['Q'] for r in out]!r} J/m, Qtr {[r['Qtr'] for r in out]!r}, B1 {Cn[0].imag if abs(Cn[0].imag) > abs(Cn[0].real) else Cn[0].real!r} T, "
      f"b3 {1e4 * Cn[2].real / Cn[0].real!r}, b_max iron {float(np.sqrt(m.iron.state['b2'].max())):.4f} T")
if opt.get("code") != "old":
    print("   ", m.stats, m.iron.stats)
