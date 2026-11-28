"""The far-field product of the 3D operators on a GPU (``PointHMatrix.apply_batched`` with cupy) against the
compiled product on the CPU, same blocks, same vector.

    python gpu_farfield.py [n=40000] [tol=1e-7] [nd=3] [reps=20]

n points on a strip wound into a few turns (a sheet-like cloud, as the solvers have). Prints the agreement and
the time per product on both. Without cupy or without a GPU it runs the batched product with numpy and says so.
As a cluster job:  python -m rebco_ai.cluster submit --box BOX --name gpu --gpus 1 --cpus 4 --memory 16 --hours 1
                   --file gpu_farfield.py -- python gpu_farfield.py n=80000
Results: ../PERFORMANCE.md, KNOWN_ISSUES.
"""

import os
import sys
import time

import numpy as np

from rebco_ai.linalg.hmat_point import PointHMatrix

opt = dict(a.split("=", 1) for a in sys.argv[1:])
n, tol, nd, reps = int(opt.get("n", 40000)), float(opt.get("tol", 1e-7)), int(opt.get("nd", 3)), int(opt.get("reps", 20))
rng = np.random.default_rng(0)
s, z = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 4e-3, n)
r = 5e-3 + 0.13e-3 * 40 * s
X = np.column_stack([r * np.cos(2 * np.pi * 40 * s), r * np.sin(2 * np.pi * 40 * s), z])  # 40 turns of a 4 mm tape
Q = rng.normal(size=(n, nd))
t0 = time.perf_counter()
H = PointHMatrix(X, tol=tol)
print(f"{n} points, {H.nlr} low-rank and {H.ndn} stored blocks, {H.info()['megabytes']:.0f} MB, set-up {time.perf_counter() - t0:.1f} s; "
      f"threads {os.environ.get('NUMBA_NUM_THREADS', '?')}", flush=True)
H.apply(Q)
t0 = time.perf_counter()
for _ in range(reps):
    ref = H.apply(Q)
t_cpu = (time.perf_counter() - t0) / reps
print(f"compiled product on the CPU: {1e3 * t_cpu:.1f} ms", flush=True)

try:
    import cupy as xp
    import cupyx

    dev = xp.cuda.Device()
    name = xp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
    print(f"cupy {xp.__version__}, device {dev.id}: {name}, {dev.mem_info[1] / 1e9:.0f} GB", flush=True)
    scatter, sync, where = cupyx.scatter_add, xp.cuda.Stream.null.synchronize, "GPU"
except Exception as e:  # noqa: BLE001  (no cupy, no driver, no device: all end here, and the reason is printed)
    print(f"no GPU path here ({type(e).__name__}: {e}); the batched product with numpy instead", flush=True)
    xp, scatter, sync, where = np, None, (lambda: None), "CPU, numpy"

t0 = time.perf_counter()
bt = H.batches(xp)
sync()
t_batches = time.perf_counter() - t0
Qx = xp.asarray(Q)
Y = H.apply_batched(Qx, bt, xp=xp, scatter_add=scatter)  # the first call compiles the device's kernels
sync()
t0 = time.perf_counter()
for _ in range(reps):
    Y = H.apply_batched(Qx, bt, xp=xp, scatter_add=scatter)
sync()
t_b = (time.perf_counter() - t0) / reps
Yh = Y.get() if hasattr(Y, "get") else Y
err = float(np.abs(Yh - ref).max() / np.abs(ref).max())
print(f"batched product ({where}): {1e3 * t_b:.1f} ms; {len(bt['low'])} + {len(bt['dense'])} groups made in {t_batches:.1f} s; "
      f"difference from the compiled product {err:.1e}; CPU / batched = {t_cpu / t_b:.2f}")
if "REBCO_OUT" in os.environ:
    with open(os.path.join(os.environ["REBCO_OUT"], "gpu_farfield.txt"), "w") as fh:
        fh.write(f"n {n} where {where} cpu_ms {1e3 * t_cpu:.3f} batched_ms {1e3 * t_b:.3f} error {err:.3e}\n")
