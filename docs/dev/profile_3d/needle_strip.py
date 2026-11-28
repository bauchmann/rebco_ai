"""A long tape meshed with needles against the same tape meshed isotropically: what the pair rule does to the answer.

    python needle_strip.py [L=96] [w=4] [nx=16] [steps=20] [B=0.03] [ratio=1.6] [hmax=0]

A tape of w x L mm (Kc 2e4 A/m, n = 25) in a perpendicular field ramped to B and held for a fifth of the ramp.
Meshes: isotropic (cells of w / nx); needles (rows of w / nx at the two ends, growing by ``ratio`` to hmax mm, 0: no
limit), with the classic pair rule and with the extruded one (``Model3D(pair_rule="extruded")``, ``kernels.needles``).
Prints triangles, set-up and run time, the loss, the moment and the largest difference of the sheet current across
the middle of the tape from the isotropic mesh. Results: ../PERFORMANCE.md, KNOWN_ISSUES.
"""

import sys
import time

import numpy as np

from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.mesh import graded_nodes
from rebco_ai.kernels.needles import aspect
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

opt = dict(a.split("=", 1) for a in sys.argv[1:])
L, w, nx, steps = float(opt.get("L", 96)) * 1e-3, float(opt.get("w", 4)) * 1e-3, int(opt.get("nx", 16)), int(opt.get("steps", 20))
Bm, ratio, hmax = float(opt.get("B", 0.03)), float(opt.get("ratio", 1.6)), float(opt.get("hmax", 0)) * 1e-3
Kc = 2e4
xe = np.linspace(-w / 2, w / 2, nx + 1)
field = lambda t: np.array([0.0, 0.0, Bm * min(t, 1.0)])


def run(name, ye, rule):
    mesh = rect_mesh(xe, ye)
    t0 = time.perf_counter()
    m = Model3D(mesh, PowerLaw(KcConst(Kc), n=25.0), pair_rule=rule, **({} if mesh.Ne < 3000 else dict(compress={})))
    t1 = time.perf_counter()
    r = m.run(field, 1.2, breakpoints=[1.0], dt_max=1.0 / steps, record=[1.0, 1.2])
    t2 = time.perf_counter()
    K = m.K(r[0]["x"])
    mid = np.abs(mesh.cent[:, 1] - L / 2) < 0.5 * np.diff(ye).max() + 1e-12  # the row(s) at the middle of the tape
    prof = np.array([K[mid & (np.abs(mesh.cent[:, 0] - 0.5 * (xe[i] + xe[i + 1])) < 0.26 * (xe[1] - xe[0])), 1].mean() for i in range(nx)])
    return dict(name=name, Ne=mesh.Ne, aspect=float(aspect(mesh.p, mesh.t).max()), setup=t1 - t0, run=t2 - t1, Q=r[0]["Qtr"], Q2=r[1]["Qtr"], mz=r[0]["m"][2], prof=prof, newton=m.stats["newton"])


iso = run("isotropic", np.linspace(0.0, L, round(L / (w / nx)) + (round(L / (w / nx)) % 2) + 1), "classic")
ye = graded_nodes(L, w / nx, ratio, hmax or None)
rows = [iso, run("needles, classic rule", ye, "classic"), run("needles, extruded rule", ye, "extruded"),
        run("isotropic, extruded rule", np.linspace(0.0, L, round(L / (w / nx)) + (round(L / (w / nx)) % 2) + 1), "extruded")]  # fmt: skip
ref = rows[3]
print(f"{'mesh':28s} {'triangles':>9} {'aspect':>7} {'set-up s':>9} {'run s':>7} {'Newton':>6} {'loss at 1.0':>12} {'at 1.2':>9} {'moment':>9} {'|dK| mid / Kc':>13}")
for r in rows:
    print(f"{r['name']:28s} {r['Ne']:9d} {r['aspect']:7.0f} {r['setup']:9.1f} {r['run']:7.1f} {r['newton']:6d} {r['Q'] / ref['Q'] - 1:+12.2e} {r['Q2'] / ref['Q2'] - 1:+9.2e} "
          f"{r['mz'] / ref['mz'] - 1:+9.2e} {np.abs(r['prof'] - ref['prof']).max() / Kc:13.2e}")
print(f"reference: the isotropic mesh with the extruded rule; loss {ref['Q']:.6e} J, moment {ref['mz']:.6e} A m^2")
