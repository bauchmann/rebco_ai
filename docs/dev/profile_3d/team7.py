"""TEAM 7 (``benchmarks.team7``) with the volume model: Bz on the two measured lines at 50 and 200 Hz, as the
RMS difference from the measurement over the largest measured value of the line, and the run time.

    python team7.py mesh=/path/to/ec3d_team7_h7.npz        an unstructured mesh (p, t) of the plate with its hole
    python team7.py h=6 nz=3                               a structured mesh: cells of h mm, nz layers

The npz meshes are the research code's (gmsh, ``sc2d/data/ec3d_team7_h*.npz`` in the parent repository).
Results: ../PERFORMANCE.md and ../../user/KNOWN_ISSUES.md.

    far=mlfmm nexp=6 li=0|1 prec=fp32|fp64 device=gpu    the far field by Project-Rat's MLFMM (D34)
    ftol=1e-6                                             GMRES tolerance of the frequency domain (default: the model's, 1e-8 or 1e-6 with far=mlfmm)
    save=out.npz                                          power, largest |J| and Bz on the lines, for comparing runs
    device=gpu resident=0|1 gpu_min=... kernel=fused|batched   the H-matrix on a GPU: vectors resident there (0.93.0) or only the far field; its kernel
"""

import os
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
cmp = dict(tol=float(opt.get("tol", 1e-6)), **({"device": opt["device"]} if "device" in opt else {}))
cmp.update({k: (bool(int(opt[k])) if k == "resident" else int(opt[k])) for k in ("resident", "gpu_min") if k in opt}, **({"gpu_kernel": opt["kernel"]} if "kernel" in opt else {}))
if opt.get("far", "hmat") == "mlfmm":
    # Project-Rat's MLFMM as the far field (D34): far=mlfmm nexp=6 li=0|1 prec=fp32|fp64 device=gpu|cpu
    cmp.update(far="mlfmm", far_options=dict(num_exp=int(opt.get("nexp", 6)), large_ilist=int(opt.get("li", 0)), prec=opt.get("prec", "fp32")))
model = VolumeModel(mesh, sources=[team7.coil()], compress=cmp)
saved = {}
t1 = time.perf_counter()
print(f"{mesh.Nt} tetrahedra, {mesh.ndof} unknowns, set-up {t1 - t0:.1f} s, {model.op.megabytes():.0f} MB", flush=True)
rms = lambda sim, meas: float(np.sqrt(np.mean((sim - meas) ** 2)) / np.abs(meas).max())
for f in team7.FREQUENCIES:
    t2 = time.perf_counter()
    x = model.frequency(f, source_currents=[1.0], tol=float(opt["ftol"]) if "ftol" in opt else None)
    t3 = time.perf_counter()
    out, sim, meas = [], {}, {}
    for line in ("A1-B1", "A2-B2"):
        _, re, im = team7.bz(line, f)
        B = model.field_at(x, team7.points(line), source_currents=[1.0])[:, 2]
        sim[line], meas[line] = B, re - 1j * im
        saved[f"Bz_{line}_{f:g}"] = B
        saved[f"x_{f:g}"] = x
        out.append(f"{line}: in phase {100 * rms(B.real, re):.2f} %, quarter period later {100 * rms(-B.imag, im):.2f} %")
    # one phase offset of the measurement for both lines (its reference turned by delta): the least total difference
    turned = lambda d, sim=sim, meas=meas: [e for line in sim for e in (rms(sim[line].real, (meas[line] * np.exp(1j * np.radians(d))).real), rms(sim[line].imag, (meas[line] * np.exp(1j * np.radians(d))).imag))]
    ds = np.linspace(-8.0, 8.0, 321)
    best = float(ds[int(np.argmin([np.sum(np.square(turned(d))) for d in ds]))])
    out.append(f"with the measurement's phase turned by {best:+.2f} deg: " + ", ".join(f"{100 * e:.1f}" for e in turned(best)) + " %")
    saved[f"P_{f:g}"], saved[f"Jmax_{f:g}"], saved[f"gmres_{f:g}"], saved[f"solve_s_{f:g}"] = model.power(x), np.abs(model.current(x)).max(), model.stats["gmres"], t3 - t2
    print(f"{f:g} Hz: " + "; ".join(out) + f"; power in the plate {model.power(x):.10g} W; GMRES {model.stats['gmres']} so far; solve {t3 - t2:.1f} s, fields {time.perf_counter() - t3:.1f} s", flush=True)
if "transient" in opt:
    # as the time-domain codes run the benchmark (RAT-EC: at most 1 / (100 f) per step, some periods until the
    # response is periodic): the coil current sin(2 pi f t) from rest, the mean power of the last period against
    # the frequency domain's
    f, n = 50.0, float(opt["transient"])
    T = 1.0 / f
    model.stats["gmres"] = 0
    t4 = time.perf_counter()
    rec = model.run(n * T, source_currents=lambda t: [np.sin(2 * np.pi * f * t)], dt_max=T / 100, rtol=float(opt.get("rtol", 1e-4)), scheme=opt.get("scheme", "bdf2"), record_all=True,
                    record=[(n - 1) * T, n * T])  # a step lands on the start of the last period: its mean is over exactly one
    t5, its = time.perf_counter(), model.stats["gmres"]
    tt, PP = np.array([r["t"] for r in rec]), np.array([r["P"] for r in rec])
    last = tt >= (n - 1) * T * (1 - 1e-12)
    mean = np.trapezoid(PP[last], tt[last]) / (tt[last][-1] - tt[last][0])
    Pf = model.power(model.frequency(f, source_currents=[1.0], tol=float(opt["ftol"]) if "ftol" in opt else None))
    print(f"transient, {n:g} periods of 50 Hz: {t5 - t4:.1f} s, {model.stats['steps']} steps ({model.stats['rejected']} rejected), {(t5 - t4) / model.stats['steps']:.3f} s per step, "
          f"{its / model.stats['steps']:.1f} GMRES per step, {model.stats['factorisations']} factorisations; mean power of the last period {mean:.10g} W, {mean / Pf - 1:+.3%} from the frequency domain's")
if "save" in opt:
    np.savez(os.path.join(os.environ.get("REBCO_OUT", "."), opt["save"]), **saved)  # REBCO_OUT: what a cluster job sends back
