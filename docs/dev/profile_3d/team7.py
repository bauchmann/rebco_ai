"""TEAM 7 (``benchmarks.team7``) with the volume model: Bz on the two measured lines at 50 and 200 Hz, as the
RMS difference from the measurement over the largest measured value of the line, and the run time.

    python team7.py mesh=/path/to/ec3d_team7_h7.npz        an unstructured mesh (p, t) of the plate with its hole
    python team7.py h=6 nz=3                               a structured mesh: cells of h mm, nz layers

The npz meshes are the research code's (gmsh, ``sc2d/data/ec3d_team7_h*.npz`` in the parent repository).
Results: ../PERFORMANCE.md and ../../user/KNOWN_ISSUES.md.
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import team7
from rebco_ai.em3d.volume import TetMesh, VolumeModel, box_tets

opt = dict(a.split("=", 1) for a in sys.argv[1:])
t0 = time.perf_counter()
if "mesh" in opt:
    d = np.load(opt["mesh"])
    p, t = d["p"], d["t"]
else:
    h, nz = float(opt.get("h", 6.0)) * 1e-3, int(opt.get("nz", 3))
    n = round(0.294 / h)
    xe = np.linspace(0.0, 0.294, n + 1)
    # the hole's edges (18 and 126 mm) must be node planes
    for edge in (0.018, 0.126):
        xe[np.argmin(np.abs(xe - edge))] = edge
    hx, hy = team7.HOLE["x"], team7.HOLE["y"]
    keep = lambda c: ~((c[:, 0] > hx[0]) & (c[:, 0] < hx[1]) & (c[:, 1] > hy[0]) & (c[:, 1] < hy[1]))
    p, t = box_tets(xe, xe, np.linspace(0.0, 0.019, nz + 1), keep=keep)
mesh = TetMesh(p, t, 1.0 / team7.SIGMA, holes=[((0.072, 0.072, 0.0), (0.0, 0.0, 1.0))], verbose=True)
model = VolumeModel(mesh, sources=[team7.coil()], compress=dict(tol=float(opt.get("tol", 1e-6))))
t1 = time.perf_counter()
print(f"{mesh.Nt} tetrahedra, {mesh.ndof} unknowns, set-up {t1 - t0:.1f} s, {model.op.megabytes():.0f} MB", flush=True)
rms = lambda sim, meas: float(np.sqrt(np.mean((sim - meas) ** 2)) / np.abs(meas).max())
for f in team7.FREQUENCIES:
    t2 = time.perf_counter()
    x = model.frequency(f, source_currents=[1.0])
    t3 = time.perf_counter()
    out, sim, meas = [], {}, {}
    for line in ("A1-B1", "A2-B2"):
        _, re, im = team7.bz(line, f)
        B = model.field_at(x, team7.points(line), source_currents=[1.0])[:, 2]
        sim[line], meas[line] = B, re - 1j * im
        out.append(f"{line}: in phase {100 * rms(B.real, re):.2f} %, quarter period later {100 * rms(-B.imag, im):.2f} %")
    # one phase offset of the measurement for both lines (its reference turned by delta): the least total difference
    turned = lambda d, sim=sim, meas=meas: [e for line in sim for e in (rms(sim[line].real, (meas[line] * np.exp(1j * np.radians(d))).real), rms(sim[line].imag, (meas[line] * np.exp(1j * np.radians(d))).imag))]
    ds = np.linspace(-8.0, 8.0, 321)
    best = float(ds[int(np.argmin([np.sum(np.square(turned(d))) for d in ds]))])
    out.append(f"with the measurement's phase turned by {best:+.2f} deg: " + ", ".join(f"{100 * e:.1f}" for e in turned(best)) + " %")
    print(f"{f:g} Hz: " + "; ".join(out) + f"; power in the plate {model.power(x):.4g} W; GMRES {model.stats['gmres']} so far; solve {t3 - t2:.1f} s, fields {time.perf_counter() - t3:.1f} s", flush=True)
