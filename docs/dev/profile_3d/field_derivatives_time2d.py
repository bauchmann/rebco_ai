"""Timings of the field derivatives in 2D (PERFORMANCE.md, "The field's derivatives in 2D").

    NUMBA_NUM_THREADS=6 python field_derivatives_time2d.py

Cartesian: a circle of 20 000 segments, 10 000 points inside it. Axisymmetric: two solenoids of 1000 bands each
(radius 0.15 m, 1 m long; radius 2 m, 4 m long), 1000 points within 3 cm of the axis: the geometry of a field map
near the axis of a detector solenoid with an inner winding. Compilation is not timed.
"""

import time
import warnings

import numba
import numpy as np

warnings.simplefilter("ignore")
from rebco_ai.em2d import derivatives as d2
from rebco_ai.em3d import derivatives as dv

MU0 = 4e-7 * np.pi
rng = np.random.default_rng(0)
print(numba.get_num_threads(), "threads")
# Cartesian: 20 000 segments (a block coil's worth), 10 000 points in the aperture
N = 20000
th = 2 * np.pi * np.arange(N + 1) / N
zn = 0.05 * np.exp(1j * th)
Z = 0.03 * np.sqrt(rng.uniform(size=10000)) * np.exp(2j * np.pi * rng.uniform(size=10000))
d2.segments_field(Z[:4], zn[:-1], zn[1:], MU0 * np.cos(th[:-1]), 8)
for order in (0, 4, 8):
    t = time.time(); d2.segments_field(Z, zn[:-1], zn[1:], MU0 * np.cos(th[:-1]), order); el = time.time() - t
    print("cartesian order %d: %.2f s, %.1f core-ns per pair" % (order, el, 1e9 * el * numba.get_num_threads() / N / len(Z)))
# axisymmetric: two solenoids, 2000 bands, 1000 points within 3 cm of the axis and along it
nb_ = 1000
z1 = np.linspace(-0.5, 0.5, nb_ + 1); z2 = np.linspace(-2.0, 2.0, nb_ + 1)
src = dv.Sources().add_bands(np.column_stack([z1[:-1], np.full(nb_, 0.15)]), np.column_stack([z1[1:], np.full(nb_, 0.15)]), K=1e5)
src = src + dv.Sources().add_bands(np.column_stack([z2[:-1], np.full(nb_, 2.0)]), np.column_stack([z2[1:], np.full(nb_, 2.0)]), K=3e5)
X = np.column_stack([0.03 * rng.uniform(-1, 1, 1000), 0.03 * rng.uniform(-1, 1, 1000), rng.uniform(-0.8, 0.8, 1000)])
dv.field_derivatives(src, X[:4], order=8, tol=1e-8)
for order in (0, 4, 8):
    for rel in ("value", "sum"):
        t = time.time(); r = dv.field_derivatives(src, X, order=order, tol=1e-8, relative_to=rel); el = time.time() - t
        print("axisymmetric order %d relative_to=%s: %.2f s, %.1f ms per point, %.1f core-us per band and point evaluation, %d kernel evaluations per pair, not reached %s" % (
            order, rel, el, 1e3 * el / len(X), 1e6 * el * numba.get_num_threads() / r.info["point_evaluations"] / 2000, r.info["kernel_evaluations"] / r.info["point_evaluations"] / 2000, r.info["tolerance_not_reached"]))
