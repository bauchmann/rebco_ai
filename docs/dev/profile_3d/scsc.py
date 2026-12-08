"""The SCSC cable benchmark (``benchmarks.scsc``): coupling time constant and magnetisation loss of the cable
without bridges, against the values of the source.

    python scsc.py tau [cf=4] [ns=48] [rg=2.475e-3] [bridges=31] small-signal sweep at 0.15 mT, Debye fit
    python scsc.py ac B=0.05 [f=65.44] [cf=4] [ns=48] [rg=...] [steps=160] [newton=primal] [n=15] [device=gpu]
                                                                1.25 periods, loss of the last full period
                                       [resident=0|1] [gpu_min=...] [kernel=fused|batched]   with device=gpu: the vectors on the GPU (0.93.0) or only the far field; the GPU product kernel

rg: sheet resistance of the grooves (ohm). steps: per period. bridges: the sample with bridges every 31, 21 or
11 mm (its period is 7, 3 or 5 pitches; the loss readings are those of the sample without). Results: ../PERFORMANCE.md, KNOWN_ISSUES 0.35.0.
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import scsc
from rebco_ai.em3d.ac import debye_fit, frequency_response

MU0 = 4e-7 * np.pi
mode = sys.argv[1]
opt = dict(a.split("=", 1) for a in sys.argv[2:])
cf, ns, rg = int(opt.get("cf", 4)), int(opt.get("ns", 48)), float(opt.get("rg", scsc.GROOVE_SHEET_RESISTANCE))
t0 = time.perf_counter()
sample = float(opt["bridges"]) * 1e-3 if "bridges" in opt else None  # bridges=31 | 21 | 11: the interval in mm
# device=gpu: the far field on a GPU; tol=: the H-matrix tolerance (1e-7, the default; MLFMM_FARFIELD.md section 4)
# far=mlfmm [nexp=6] [prec=fp32]: Project-Rat's MLFMM for the far field (linalg.mlfmm, a prototype; run through with_rat.py)
compress = dict(tol=float(opt.get("tol", 1e-7)), **({"device": opt["device"]} if "device" in opt else {}), **({"far": opt["far"], "far_options": dict(num_exp=int(opt.get("nexp", 6)), prec=opt.get("prec", "fp32"), device=opt.get("device", "gpu"))} if opt.get("far") == "mlfmm" else {})) if ("device" in opt or "tol" in opt or "far" in opt) else None
if compress is not None:  # resident=0: only the far field on the GPU (the path until 0.93.0); gpu_min=: the size gate (linalg.device)
    compress.update({k: (bool(int(opt[k])) if k == "resident" else int(opt[k])) for k in ("resident", "gpu_min") if k in opt}, **({"gpu_kernel": opt["kernel"]} if "kernel" in opt else {}))
model, info = scsc.build(cf=cf, ns=ns, groove_resistance=rg, sample=sample, n=float(opt.get("n", scsc.N_VALUE)), compress=compress)
L = info["period"]
print(f"{model.mesh.Ne} triangles, {model.N} unknowns, set-up {time.perf_counter() - t0:.1f} s, {model.cop.megabytes():.0f} MB; "
      f"Kc {scsc.kc(sample):.5g} A/m, winding angle {info['alpha_deg']:.1f} deg, groove sheet resistance {rg:.4g} ohm", flush=True)  # fmt: skip
if mode == "tau":
    B0 = 0.15e-3
    f = np.logspace(2.5, 5.5, 13)
    t1 = time.perf_counter()
    out = frequency_response(model, f, B=[B0, 0.0, 0.0], verbose=True)
    Q = np.array([o["Q"] for o in out]) / L
    Qp, tau = debye_fit(f, Q)
    fit = Qp * 2 * (2 * np.pi * f * tau) / (1 + (2 * np.pi * f * tau) ** 2)
    print(f"tau = {tau * 1e6:.3f} us (measured {scsc.TAU[sample] * 1e6:g}); geometry factor 4 mu0 Qp / B^2 = {4 * MU0 * Qp / B0**2:.3e} m^2 "
          f"(measured {scsc.GEOMETRY_FACTOR[sample]:.2e}); largest deviation of the points from the Debye curve {np.max(np.abs(Q / fit - 1)):.1%}; "
          f"groove resistance for 14 us if tau goes as 1 / rg: {rg * tau / scsc.TAU[sample]:.4g} ohm; sweep {time.perf_counter() - t1:.1f} s")  # fmt: skip
else:
    Bm, f, steps = float(opt["B"]), float(opt.get("f", 65.44)), int(opt.get("steps", 160))
    model.newton = opt.get("newton", "primal")
    T = 1.0 / f
    t1 = time.perf_counter()
    out = model.run(lambda t: np.array([Bm * np.sin(2 * np.pi * f * t), 0.0, 0.0]), 1.25 * T, record=[0.25 * T, 1.25 * T], dt_max=T / steps, scheme="euler")
    Q = (out[1]["Qtr"] - out[0]["Qtr"]) / L
    try:
        meas = scsc.measured_loss(Bm, f)
    except KeyError:
        meas = float("nan")
    print(f"B {Bm * 1e3:g} mT, f {f:g} Hz: loss {Q:.10e} J/m per cycle (reading of the measurement {meas:.3e}: {Q / meas - 1:+.1%}); "
          f"run {time.perf_counter() - t1:.0f} s, {model.stats}, rejected {model.nrej}")  # fmt: skip
