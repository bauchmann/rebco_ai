"""The field of the sheet currents at their centroids (``SheetField.at_centroids``, Kc(B)) on the CPU and on the
GPU (``field_gpu``, 0.XX.0), at several sizes. A GPU job (``submit(gpus=1)``):

    python gpu_field.py [geom=stack|strip|both] [sizes=5000,10000,25000,50000,100000] [reps=10] [needle_far=0]

stack: 8 flat tapes 2 mm wide, 0.1 mm apart, one period of 12 mm with 3 periodic images each way (the case of
``time_stack.py``); strip: a bent strip, no images. Per case, ms per evaluation (median of reps, the device
synchronised): cpu (the compiled path on the job's threads), gpu (K there, the four kernels, B back), on-device
(without the transfers), and the largest difference of the GPU's B from the CPU's, relative to the largest field.
Results: ../PERFORMANCE.md.
"""

import os
import subprocess
import sys
import time

import numpy as np

from rebco_ai.em3d import rect_mesh
from rebco_ai.em3d.cables import stack_cable
from rebco_ai.em3d.field import SheetField
from rebco_ai.linalg.hmat_point import periodic_images

opt = dict(a.split("=", 1) for a in sys.argv[1:])
geoms = ["stack", "strip"] if opt.get("geom", "both") == "both" else [opt["geom"]]
sizes = [int(s) for s in opt.get("sizes", "5000,10000,25000,50000,100000").split(",")]
reps, nf = int(opt.get("reps", 10)), int(opt.get("needle_far", 0))
import cupy

sync = cupy.cuda.Device().synchronize
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip())
except OSError:
    pass
print(f"threads {os.environ.get('NUMBA_NUM_THREADS', 'default')}", flush=True)


def med(f):
    f()
    sync()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        f()
        sync()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def stack(n):
    k = max(4, 2 * round(np.sqrt(n / 16) / 2))  # 8 tapes, k x k cells of two triangles (k even: the seam closes)
    mesh, info = stack_cable(8, 2e-3, 1e-4, 12e-3, nz=k, nu=k, parallel="all")
    return mesh, periodic_images(info["period"], 3, axis=2)


def strip(n):
    nx = max(8, round(np.sqrt(n / 2 / 6)))
    ny = max(8, round(n / 2 / nx))
    bend = lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1] / 8.0) * 8.0, 8.0 * (1.0 - np.cos(p[:, 1] / 8.0)) + 0.1 * p[:, 0]])
    return rect_mesh(np.linspace(-1, 1, nx + 1), np.linspace(-6, 6, ny + 1), transform=bend), None


print(f"{'geom':6s} {'triangles':>9s} {'near/tri':>8s} {'set-up s':>8s} {'gpu set-up s':>12s} {'GPU MB':>7s} {'cpu ms':>8s} {'gpu ms':>8s} {'on-device':>9s} {'speed-up':>8s} {'max rel diff':>12s}", flush=True)
def case(g, n):
    from rebco_ai.em3d.field_gpu import CentroidField

    mesh, images = (stack if g == "stack" else strip)(n)
    K = np.random.default_rng(0).normal(size=(mesh.Ne, 3))
    K -= np.einsum("ij,ij->i", K, mesh.n)[:, None] * mesh.n
    t0 = time.perf_counter()
    F = SheetField(mesh, images, needle_far=nf)
    t1 = time.perf_counter()
    G = CentroidField(F, "gpu")
    sync()
    t2 = time.perf_counter()
    ref = F.at_centroids(K)
    err = np.abs(G(K) - ref).max() / np.abs(ref).max()
    cpu = med(lambda: F.at_centroids(K))
    gpu = med(lambda: G(K))
    Kd = cupy.asarray(K)
    dev = med(lambda: G.device_call(Kd))
    print(f"{g:6s} {mesh.Ne:9d} {F.n_near / mesh.Ne:8.0f} {t1 - t0:8.1f} {t2 - t1:12.2f} {G.nbytes / 1e6:7.0f} {cpu:8.2f} {gpu:8.2f} {dev:9.2f} {cpu / gpu:8.1f} {err:12.1e}", flush=True)


for g in geoms:
    for n in sizes:
        case(g, n)
        cupy.get_default_memory_pool().free_all_blocks()
