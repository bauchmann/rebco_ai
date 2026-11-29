"""The compressed inductance with several far points per triangle (``compress=dict(far_points=6)``, 0.73.0)
against the default, on a mock of a striated cable's stack: layers of flat tapes 50 um apart, each tape filaments
of 0.392 mm with grooves of 10 um, periodic images along the tapes.

    python time_far_points.py [layers=21] [ny=20] [L=0.02] [images=3] [cases=default,fp6nf1,fp6nf2: names of KW below; the ones with x take the extruded pair rule]

Prints set-up time, near pairs, megabytes, the time of a product and its difference to the first case.
Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

from rebco_ai.em3d import operators, rect_mesh
from rebco_ai.em3d.compressed import CompressedInductance
from rebco_ai.em3d.mesh import join_meshes
from rebco_ai.linalg.hmat_point import periodic_images

opt = dict(a.split("=", 1) for a in sys.argv[1:])
layers, ny, L, nimg = int(opt.get("layers", 21)), int(opt.get("ny", 20)), float(opt.get("L", 0.02)), int(opt.get("images", 3))
xe = [0.0]
for f in range(5):
    xe.append(xe[-1] + 0.392e-3)
    if f < 4:
        xe.append(xe[-1] + 10e-6)
xe, ye = np.array(xe) - xe[-1] / 2, np.linspace(0.0, L, ny + 1)
mesh = join_meshes([rect_mesh(xe, ye, transform=lambda p, k=k: p + np.array([0.0, 0.0, 5e-5 * k])) for k in range(layers)])
img = operators.Images(periodic_images(L, nimg, axis=1))
KW = dict(default=dict(), fp6nf1=dict(far_points=6, near_factor=1.0), fp6nf2=dict(far_points=6, near_factor=2.0),
          fp6nf1needle=dict(far_points=6, near_factor=1.0, extruded=True, needle_far=10), needle=dict(extruded=True, needle_far=10),
          fp6nf2x=dict(far_points=6, near_factor=2.0, extruded=True), fp6nf1x=dict(far_points=6, near_factor=1.0, extruded=True), x=dict(extruded=True))  # fmt: skip
v = np.random.default_rng(0).normal(size=mesh.N)
ref = None
for name in opt.get("cases", "default,fp6nf1,fp6nf2").split(","):
    t0 = time.perf_counter()
    C = CompressedInductance(mesh, img, tol=1e-5, **KW[name])
    t1 = time.perf_counter() - t0
    y = C.apply(v)
    t0 = time.perf_counter()
    for _ in range(3):
        y = C.apply(v)
    t2 = (time.perf_counter() - t0) / 3
    ref = y if ref is None else ref
    print(f"{name}: {mesh.Ne} triangles, set-up {t1:.0f} s, {C.n_near / 1e6:.2f} M near pairs ({C.n_near / mesh.Ne:.0f} per triangle), {C.megabytes():.0f} MB, "
          f"product {t2 * 1e3:.0f} ms, difference to the first {np.linalg.norm(y - ref) / np.linalg.norm(ref):.1e}", flush=True)  # fmt: skip
