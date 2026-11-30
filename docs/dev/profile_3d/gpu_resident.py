"""One operator product on the CPU, with the far field alone on the GPU (the path until 0.93.0), and with the vectors
resident on the GPU (0.93.0), at several sizes: where the GPU starts to pay (``linalg.device.GPU_MIN_POINTS``) and
what the transfers cost. A GPU job (``submit(gpus=1)``):

    python gpu_resident.py [kind=sheet|volume|both] [sizes=4000,10000,30000,60000,120000] [reps=20]

Per size and kind, milliseconds per product (median of reps, the device synchronised):
    cpu        the compiled path on the job's threads
    kernel     the GPU's H-matrix product: "batched" (blocks grouped by shape, until 0.93.0) or "fused" (linalg.hmat_gpu)
    far-gpu    the far field on the GPU, its vector sent there and back at each product, the rest on the CPU
    resident   v to the GPU, the whole product there, the result back (what Mv / Lv cost a Newton iteration)
    on-device  the same without the two transfers (what a GMRES iteration's product costs)
    transfer   one vector of the unknowns there and back
and the largest difference between the paths, relative to the result. Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

opt = dict(a.split("=", 1) for a in sys.argv[1:])
kinds = ["sheet", "volume"] if opt.get("kind", "both") == "both" else [opt["kind"]]
sizes = [int(s) for s in opt.get("sizes", "4000,10000,30000,60000,120000").split(",")]
reps = int(opt.get("reps", 20))
import cupy

sync = cupy.cuda.Device().synchronize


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


def sheet(n):
    nx = max(8, round(np.sqrt(n / 2 / 6)))  # a strip 6 times as long as wide, bent, two triangles a cell
    ny = max(8, round(n / 2 / nx))
    bend = lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1] / 8.0) * 8.0, 8.0 * (1.0 - np.cos(p[:, 1] / 8.0)) + 0.1 * p[:, 0]])
    t0 = time.perf_counter()
    m = Model3D(rect_mesh(np.linspace(-1, 1, nx + 1), np.linspace(-6, 6, ny + 1), transform=bend), PowerLaw(KcConst(1.0), n=25.0, Ec=MU0), compress=dict(tol=1e-5))
    return m, m.mesh.Ne, m.N + m.nt, time.perf_counter() - t0, m.Mv, m._Mv_resident, lambda kernel: [H.to_device("gpu", kernel=kernel) for _, H, _ in m.cop.group.values()]


def volume(n):
    k = max(4, round((n / 6 / 3) ** 0.5))  # a square plate of k x k cells, 3 layers, 6 tetrahedra a cell
    t0 = time.perf_counter()
    mesh = TetMesh(*box_tets(np.linspace(0, 0.3, k + 1), np.linspace(0, 0.3, k + 1), np.linspace(0, 0.02, 4)), 1.0 / 3.5e7)
    m = VolumeModel(mesh, compress=dict(tol=1e-5))
    return m, mesh.Nt, mesh.ndof, time.perf_counter() - t0, m.Lv, m.op.apply_resident, lambda kernel: m.op.H.to_device("gpu", kernel=kernel)


print(f"{'kind':7s} {'points':>8s} {'unknowns':>9s} {'set-up s':>9s} {'cpu ms':>8s} {'kernel':>8s} {'far-gpu':>8s} {'resident':>9s} {'on-device':>10s} {'transfer':>9s}  max rel. diff", flush=True)


def row(kind, n):
    m, pts, nu, tsu, Mv, Mres, far_to_gpu = (sheet if kind == "sheet" else volume)(n)
    prod = m.Mv if kind == "sheet" else m.Lv
    v = np.random.default_rng(0).normal(size=nu)
    ref = Mv(v)
    t_cpu = med(lambda: Mv(v))
    t_tr = med(lambda: cupy.asnumpy(cupy.asarray(v)))
    for kernel in ("batched", "fused"):
        m.make_resident(None)
        far_to_gpu(kernel)
        y_far = Mv(v)
        t_far = med(lambda: Mv(v))
        m.make_resident("gpu")
        y_res = prod(v)
        t_res = med(lambda: prod(v))
        vd = cupy.asarray(v)
        t_dev = med(lambda: Mres(vd))  # noqa: B023
        d = max(np.abs(y_far - ref).max(), np.abs(y_res - ref).max()) / np.abs(ref).max()
        print(f"{kind:7s} {pts:8d} {nu:9d} {tsu:9.1f} {t_cpu:8.2f} {kernel:>8s} {t_far:8.2f} {t_res:9.2f} {t_dev:10.2f} {t_tr:9.3f}  {d:.1e}", flush=True)
        cupy.get_default_memory_pool().free_all_blocks()


for kind in kinds:
    for n in sizes:
        row(kind, n)
        cupy.get_default_memory_pool().free_all_blocks()
