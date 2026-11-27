"""Time the field of the sheet currents at the triangle centroids (``em3d.field.SheetField``) against the
research code's tree and near-field correction (``striation/bsfield.py`` TreeBS, ``striation/bsnear.py`` NearB)
on the same flat strip and the same currents.

    python time_field.py [nx=32] [ny=192] [old=/path/to/research/repo]

Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

opt = dict(a.split("=", 1) for a in sys.argv[1:])
nx, ny = int(opt.get("nx", 32)), int(opt.get("ny", 192))
xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, nx + 1))
ye = np.linspace(-6.0, 6.0, ny + 1)

from rebco_ai.em3d import MU0, rect_mesh
from rebco_ai.em3d.field import SheetField

mesh = rect_mesh(xe, ye)
T = np.cos(0.5 * np.pi * mesh.p[:, 0]) * (1.0 + 0.3 * np.sin(mesh.p[:, 1]))
K = mesh.current_density(T)
res = {}
for th in (0.1, 0.4):
    t0 = time.perf_counter()
    f = SheetField(mesh, theta=th)
    t1 = time.perf_counter()
    f.at_centroids(K)
    t2 = time.perf_counter()
    for _ in range(5):
        B = f.at_centroids(K)
    t3 = time.perf_counter()
    res[th] = B
    print(f"new, theta {th}: {mesh.Ne} triangles, set-up {t1 - t0:.2f} s, evaluation {(t3 - t2) / 5 * 1e3:.1f} ms, {f.megabytes():.0f} MB, {f.n_near / mesh.Ne:.0f} near pairs per triangle")
if opt.get("old"):
    sys.path.insert(0, opt["old"] + "/striation")
    import bsfield
    import bsnear
    import surfT

    om = surfT.rect_mesh(xe, ye, np.ones(nx, int), 1.0, n_value=25)
    assert np.allclose(om.cent, mesh.cent)
    images = [(np.eye(3), np.zeros(3), 1.0)]
    t0 = time.perf_counter()
    tb = bsfield.TreeBS(om, images)
    nb_ = bsnear.NearB(om, images, 4.0 * float(np.max(mesh.diam)))
    t1 = time.perf_counter()
    tb.field(K)
    t2 = time.perf_counter()
    for _ in range(5):
        Bo = tb.field(K) + nb_.correction(K)
    t3 = time.perf_counter()
    print(f"old (theta 0.4, one radius of 4 x the largest triangle): set-up {t1 - t0:.2f} s, evaluation {(t3 - t2) / 5 * 1e3:.1f} ms, {len(nb_.rows) / mesh.Ne:.0f} near pairs per triangle")
    for th, B in res.items():
        print(f"  largest difference new (theta {th}) - old over the largest field: {np.max(np.abs(B / MU0 - Bo)) / np.abs(Bo).max():.1e}")
