"""A stack of long straight tapes on needle elements, compressed, with either preconditioner.

    python needle_stack.py [tapes=12] [L=1.5] [nx=12] [pc=near|hlu] [pc_tol=1e-3] [pc_leaf=128]

tapes of 4 mm x L (m), 0.3 mm apart, nx elements across, rows from ``graded_nodes`` (ratio 1.6), the extruded pair
rule and the needle far field; a perpendicular field ramped to 50 mT in 10 steps, constant Kc.
pc=hlu: the hierarchical factorisation (``linalg.hodlr``): its ranks do not depend on the tapes' length.
Results: ../PERFORMANCE.md, "The hierarchical factorisation".
"""

import resource
import sys
import time
import warnings

import numpy as np

from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.mesh import graded_nodes, join_meshes
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

warnings.simplefilter("ignore")
opt = dict(a.split("=", 1) for a in sys.argv[1:])
tapes, L, nx = int(opt.get("tapes", 12)), float(opt.get("L", 1.5)), int(opt.get("nx", 12))
w = 4e-3
ye = graded_nodes(L, w / nx, 1.6, None)
mesh = join_meshes([rect_mesh(np.linspace(-w / 2, w / 2, nx + 1), ye, transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(tapes)])
comp = dict(needle_far=10)
if opt.get("pc", "near") == "hlu":
    comp.update(pc="hlu", **{k: (float if k == "pc_tol" else int)(opt[k]) for k in ("pc_tol", "pc_leaf") if k in opt})
t0 = time.perf_counter()
m = Model3D(mesh, PowerLaw(KcConst(2e4), n=25.0), pair_rule="extruded", compress=comp)
t1 = time.perf_counter()
r = m.run(lambda t: np.array([0.0, 0.0, 0.05 * min(t, 1.0)]), 1.0, dt_max=0.1, record=[1.0])
t2 = time.perf_counter()
print(f"{mesh.Ne} triangles, {m.N} unknowns, pc {opt.get('pc', 'near')}: set-up {t1 - t0:.1f} s, run {t2 - t1:.1f} s, Qtr {r[-1]['Qtr']:.8e}, {m.stats}, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB")
if m._hodlr is not None:
    print("   ", m._hodlr.info(), m._slu[0].info())
