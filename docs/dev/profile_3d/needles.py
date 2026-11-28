"""What elements stretched along z cost the compressed 3D operator as it is: a stack of straight tapes, the
cross-section's mesh fixed, the elements' length along z growing.

    python needles.py [tapes=10] [nx=12] [nz=32] [aspects=1,4,16,64,256] [nf=4]

tapes of 4 mm, 0.3 mm apart, nx elements across each (0.33 mm), nz slices along z of length aspect x 0.33 mm.
Per aspect ratio: near pairs per triangle, the operator's memory (near part and far field), set-up time, time of
a product, and the product's error against the dense matrix with exact near field everywhere (for sizes where
that fits). Results: ../PERFORMANCE.md, KNOWN_ISSUES.
"""

import resource
import sys
import time

import numpy as np

from rebco_ai.em3d import operators, rect_mesh
from rebco_ai.em3d.compressed import CompressedInductance
from rebco_ai.em3d.mesh import join_meshes

opt = dict(a.split("=", 1) for a in sys.argv[1:])
tapes, nx, nz, nf = int(opt.get("tapes", 10)), int(opt.get("nx", 12)), int(opt.get("nz", 32)), float(opt.get("nf", 4.0))
aspects = [float(a) for a in opt.get("aspects", "1,4,16,64,256").split(",")]
w = 4e-3
hx = w / nx
print(f"{tapes} tapes x {nx} across x {nz} slices = {tapes * nx * nz * 2} triangles; near field {nf:g} sizes")
print(f"{'aspect':>7} {'length':>8} {'near/tri':>9} {'near MB':>8} {'far MB':>7} {'rank':>5} {'setup s':>8} {'product ms':>10} {'error':>9} {'peak GB':>8}")
for a in aspects:
    ze = np.linspace(0.0, nz * a * hx, nz + 1)
    parts = [rect_mesh(np.linspace(-w / 2, w / 2, nx + 1), ze, transform=lambda p, k=k: p + np.array([0.0, 0.0, 0.3e-3 * k])) for k in range(tapes)]
    mesh = join_meshes(parts)
    t0 = time.perf_counter()
    C = CompressedInductance(mesh, operators.Images(None), near_factor=nf, tol=1e-7, pc_store=0.5)
    ts = time.perf_counter() - t0
    v = np.random.default_rng(0).normal(size=mesh.N)
    C.apply(v)
    t0 = time.perf_counter()
    for _ in range(5):
        y = C.apply(v)
    tp = (time.perf_counter() - t0) / 5
    near_mb = sum((Cm.data.nbytes + Cm.indices.nbytes) / 1e6 for Cm, _, _ in C.group.values())
    far_mb = sum(h.info()["megabytes"] for _, h, _ in C.group.values())
    rank = np.mean([h.info()["mean_rank"] for _, h, _ in C.group.values()])
    err = float("nan")
    if mesh.Ne <= 8000:  # the dense matrix with every pair integrated exactly: near field out to everything
        Md = operators.inductance_dense(mesh, operators.laplace_dense(mesh, operators.Images(None), near_factor=1e9))
        ref = Md @ v
        err = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    print(f"{a:7g} {ze[-1]:8.3f} {C.n_near / mesh.Ne:9.0f} {near_mb:8.1f} {far_mb:7.1f} {rank:5.1f} {ts:8.1f} {1e3 * tp:10.1f} {err:9.1e} "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6):8.2f}", flush=True)
