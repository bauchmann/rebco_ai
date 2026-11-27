"""Time the 3D iron solver (``em3d.iron.Iron3D``) against the research code's (``striation/iron3d.py``) on the
same mesh: a rectangular yoke with a through hole in the field of a current loop.

    python time_iron.py [h=15] [old=/path/to/research/repo] [points=2000] [At=3e5]

h: element size (mm). Yoke 300 x 230 x 240 mm, hole 96 x 170 mm (the size of the research code's cost table).
Timed: set-up (boundary-element matrices and their factorisation), a linear solve (mu_r = 1000), a nonlinear
one with each code's own curve through the same points, the field operator at ``points`` points in the bore.
Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

from rebco_ai.em3d.iron import MU0, Iron3D
from rebco_ai.em3d.volume import box_tets
from rebco_ai.kernels.segments import circular_loop
from rebco_ai.materials.bh import BHCurve

opt = dict(a.split("=", 1) for a in sys.argv[1:])
h, npts = float(opt.get("h", 15.0)) * 1e-3, int(opt.get("points", 2000))
edges = lambda a, b: np.linspace(a, b, max(2, round((b - a) / h)) + 1)
xe = np.unique(np.concatenate([edges(-0.15, -0.048), edges(-0.048, 0.048), edges(0.048, 0.15)]))
ye = np.unique(np.concatenate([edges(-0.115, -0.085), edges(-0.085, 0.085), edges(0.085, 0.115)]))
p, tet = box_tets(xe, ye, edges(-0.12, 0.12), keep=lambda c: ~((np.abs(c[:, 0]) < 0.048) & (np.abs(c[:, 1]) < 0.085)))
coil = circular_loop(0.04, center=(0.0, 0.0, 0.0), axis=1, n=180)
Hs = lambda X: float(opt.get("At", 3e5)) * coil.B(X) / MU0  # ampere-turns: enough to saturate the yoke round the bore
Hpts, Bpts = np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]), np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2])
rng = np.random.default_rng(0)
X = rng.uniform([-0.04, -0.07, -0.1], [0.04, 0.07, 0.1], (npts, 3))


def new():
    t0 = time.perf_counter()
    fe = Iron3D(p, tet, BHCurve.linear(1000.0))
    t1 = time.perf_counter()
    st = fe.solve(Hs)
    t2 = time.perf_counter()
    fe.bh = BHCurve(Bpts, Hpts)
    stn = fe.solve(Hs, tol=1e-9)
    t3 = time.perf_counter()
    op = fe.field_operator(X)
    t4 = time.perf_counter()
    B = fe.field_from(op, st)
    print(f"new: {len(tet)} tetrahedra, {fe.nt} boundary triangles, {fe.nb} boundary nodes; set-up {t1 - t0:.2f} s, linear solve {t2 - t1:.2f} s, "
          f"nonlinear {t3 - t2:.2f} s ({stn.it} Newton, residual {stn.res:.1e}), field operator at {npts} points {t4 - t3:.2f} s")  # fmt: skip
    return st.psi, B


def old(path):
    sys.path.insert(0, path + "/striation")
    import iron3d as I3

    t0 = time.perf_counter()
    mesh = I3.TetMesh(p, tet)
    fe = I3.Iron3D(mesh, I3.MuCurve(mu_r=1000.0))
    t1 = time.perf_counter()
    st = fe.solve(Hs, maxit=4)
    t2 = time.perf_counter()
    fe.mu = I3.MuCurve(H=Hpts, B=Bpts)
    stn = fe.solve(Hs, tol=1e-9, maxit=30)
    t3 = time.perf_counter()
    op = fe.B_operator(X)
    t4 = time.perf_counter()
    B = fe.B_apply(op, st)
    print(f"old: set-up {t1 - t0:.2f} s, linear solve {t2 - t1:.2f} s, nonlinear {t3 - t2:.2f} s ({stn.it} Newton, residual {stn.res:.1e}), "
          f"field operator {t4 - t3:.2f} s")  # fmt: skip
    return st.psi, B


psi, B = new()
if "old" in opt:
    psi_o, B_o = old(opt["old"])
    print(f"linear case, new against old: psi {np.max(np.abs(psi - psi_o)) / np.max(np.abs(psi_o)):.1e}, B in the bore {np.max(np.abs(B - B_o)) / np.max(np.abs(B_o)):.1e}")
