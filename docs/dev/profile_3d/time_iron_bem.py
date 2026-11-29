"""The 3D iron's dense boundary elements against the compressed, iterative path (``Iron3D(bem="hmat")``,
``docs/dev/IRON_BEM_COMPRESSED.md``) on the yoke of ``time_iron.py``: a rectangular yoke 300 x 230 x 240 mm with a
through hole of 96 x 170 mm, in the field of a current loop.

    python time_iron_bem.py h=10 bem=dense|hmat [tol=1e-6] [At=3e5] [out=file.npz]

One path per process, so that the peak memory (``ru_maxrss``) is that path's own. Timed: set-up, a linear solve
(mu_r = 1000), a nonlinear one (the curve of ``time_iron.py``). Written: psi, q and the field at 200 points in the
bore, for the comparison of the two paths (``out=``). Results: ../PERFORMANCE.md.
"""

import resource
import sys
import time

import numpy as np

from rebco_ai.em3d.iron import MU0, Iron3D
from rebco_ai.em3d.volume import box_tets
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.materials.bh import BHCurve

opt = dict(a.split("=", 1) for a in sys.argv[1:])
h, bem, tol = float(opt.get("h", 15.0)) * 1e-3, opt.get("bem", "hmat"), float(opt.get("tol", 1e-6))
edges = lambda a, b: np.linspace(a, b, max(2, round((b - a) / h)) + 1)
xe = np.unique(np.concatenate([edges(-0.15, -0.048), edges(-0.048, 0.048), edges(0.048, 0.15)]))
ye = np.unique(np.concatenate([edges(-0.115, -0.085), edges(-0.085, 0.085), edges(0.085, 0.115)]))
p, tet = box_tets(xe, ye, edges(-0.12, 0.12), keep=lambda c: ~((np.abs(c[:, 0]) < 0.048) & (np.abs(c[:, 1]) < 0.085)))
coil = circular_loop(0.04, center=(0.0, 0.0, 0.0), axis=1, n=180)
Hs = lambda X: float(opt.get("At", 3e5)) * coil.B(X) / MU0
Hpts, Bpts = np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]), np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2])
X = np.random.default_rng(0).uniform([-0.04, -0.07, -0.1], [0.04, 0.07, 0.1], (200, 3))

t0 = time.perf_counter()
fe = Iron3D(p, tet, BHCurve.linear(1000.0), bem=bem, bem_tol=tol, verbose=True)
t1 = time.perf_counter()
st = fe.solve(Hs)
t2 = time.perf_counter()
g1 = dict(fe.stats)
fe.bh = BHCurve(Bpts, Hpts)
stn = fe.solve(Hs, tol=1e-9)
t3 = time.perf_counter()
B = fe.field_at(stn, X)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
extra = ""
if bem == "hmat":
    mb = fe._SH.megabytes() + fe._DH.megabytes()
    extra = (f"; operators {mb:.0f} MB (S {fe._SH.info()['mean_rank']}, D {fe._DH.info()['mean_rank']} mean rank), HODLR {fe._Shod.megabytes():.0f} + "
             f"{fe._Sinv.megabytes():.0f} MB, ranks by level {fe._Shod.rank_by_level()}; GMRES linear {g1.get('gmres')} in {g1.get('linear')} solves, "
             f"total {fe.stats.get('gmres')} in {fe.stats.get('linear')}, misses {fe.stats.get('gmres_fail', 0)}; robin/sphere {[round(r['gamma'] / r['sphere'], 3) for r in fe.robin]}")  # fmt: skip
print(f"{bem} h={h * 1e3:g} mm: {len(tet)} tetrahedra, {fe.nv} nodes, {fe.nt} boundary triangles, {fe.nb} boundary nodes; set-up {t1 - t0:.2f} s, "
      f"linear {t2 - t1:.2f} s ({st.it} Newton), nonlinear {t3 - t2:.2f} s ({stn.it} Newton, residual {stn.res:.1e}); peak RSS {rss:.2f} GB{extra}", flush=True)  # fmt: skip
if "out" in opt:
    np.savez(opt["out"], psi=st.psi, q=st.q, psin=stn.psi, qn=stn.q, B=B)
