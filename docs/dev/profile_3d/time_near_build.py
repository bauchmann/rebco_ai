"""Time the near part of ``em3d.field.SheetField`` (exact minus point for every near pair): the compiled passes
of 0.64.0 against the numpy build they replaced, on a stack of flat tapes with periodic images, which has what
made the old build slow on a CORC cable: layers closer than a triangle is long, so thousands of near pairs per
triangle.

    python time_near_build.py [layers=21] [nx=3] [ny=96] [gap=5e-5] [w=2e-3] [L=0.02] [old=1] [threads=...]

Triangles are about w / nx by L / ny. Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
if "threads" in opt:
    import numba

    numba.set_num_threads(int(opt["threads"]))
from rebco_ai.em3d import rect_mesh
from rebco_ai.em3d.field import SheetField
from rebco_ai.em3d.mesh import join_meshes
from rebco_ai.linalg.hmat_point import periodic_images

layers, nx, ny = int(opt.get("layers", 21)), int(opt.get("nx", 3)), int(opt.get("ny", 96))
gap, w, L = float(opt.get("gap", 5e-5)), float(opt.get("w", 2e-3)), float(opt.get("L", 0.02))
xe, ye = np.linspace(-w / 2, w / 2, nx + 1), np.linspace(0.0, L, ny + 1)
mesh = join_meshes([rect_mesh(xe, ye, transform=lambda p, k=k: p + np.array([0.0, 0.0, gap * k])) for k in range(layers)])
images = periodic_images(L, 3, axis=1)
SheetField(join_meshes([rect_mesh(xe[:2], ye[:3])]), images)  # compile
for build in ["compiled"] + (["numpy"] if int(opt.get("old", 1)) else []):
    t0 = time.perf_counter()
    f = SheetField(mesh, images, near_build=build)
    t1 = time.perf_counter() - t0
    print(f"{build}: {mesh.Ne} triangles, {f.n_near / 1e6:.1f} M near pairs ({f.n_near / mesh.Ne:.0f} per triangle), near part {f.t_near:.1f} s of {t1:.1f} s, "
          f"{f.t_near / f.n_near * 1e9:.0f} ns per pair, {f.megabytes():.0f} MB")  # fmt: skip
