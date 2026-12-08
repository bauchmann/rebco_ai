"""Case C of docs/dev/ANISOTROPIC_SHEET.md: the SCSC cable (one layer of three striated tapes on a round core)
as three UNSTRIATED helical sheets with a filament cell per triangle (``em3d.striated``), against the resolved
benchmark (``scsc.py ac``: every filament and groove meshed, 14 112 triangles, 1.3871e-3 J/m per cycle at 50 mT; 1.3765e-3 with the groove resistance up to 0.104.0).

    python striated_scsc.py [B=0.05] [f=65.44] [steps=160] [nc=5] [ns=48] [scheme=euler|bdf2] [compress=0|1] [rg=...] [n=...]

nc: macro elements across a tape (the tape has 10 filaments). The protocol is that of ``scsc.py ac``: Bx =
B sin(2 pi f t), the loss of the cycle from a quarter period to five quarters, per metre of cable.
Results: ../PERFORMANCE.md and ANISOTROPIC_SHEET.md.
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import scsc
from rebco_ai.em3d import Model3D
from rebco_ai.em3d.cables import helical_tapes
from rebco_ai.em3d.striated import StriatedSheet, cells_across
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

opt = dict(a.split("=", 1) for a in sys.argv[1:])
Bm, f, steps = float(opt.get("B", 0.05)), float(opt.get("f", 65.44)), int(opt.get("steps", 160))
nc, ns, scheme = int(opt.get("nc", 5)), int(opt.get("ns", 48)), opt.get("scheme", "euler")
rg, nexp = float(opt.get("rg", scsc.GROOVE_SHEET_RESISTANCE)), float(opt.get("n", scsc.N_VALUE))
s = scsc.SAMPLES[None]
wf, wg, nfil = s["wf"], s["wg"], scsc.N_FILAMENTS
W = nfil * wf + (nfil - 1) * wg
t0 = time.perf_counter()
mesh, info = helical_tapes(R=scsc.RADIUS, pitch=scsc.PITCH, ntape=scsc.N_TAPES, nfil=1, wf=W, wg=0.0, cf=nc, cg=1, ns=ns)
law = PowerLaw(KcConst(scsc.kc()), n=nexp, Ec=scsc.EC)
model = Model3D(mesh, law, images=periodic_images(info["period"], 3, axis=2), compress=dict(tol=1e-7) if int(opt.get("compress", 0)) else None)
cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
mixes = [c.mix for c in cells]
ss = StriatedSheet(model, cells, info["direction"], scsc.kc(), n=nexp, Ec=scsc.EC, R_groove=rg, index=index, scheme=scheme)
t1 = time.perf_counter()
T = 1.0 / f
Bf = lambda t: np.array([Bm * np.sin(2 * np.pi * f * t), 0.0, 0.0])
ss.run(Bf, 0.25 * T, T / steps)
Q0 = ss.Q
ss.run(Bf, 1.25 * T, T / steps)
Q = (ss.Q - Q0) / info["period"]
try:
    meas = scsc.measured_loss(Bm, f)
except KeyError:
    meas = float("nan")
print(f"macro: {mesh.Ne} triangles, {model.N} unknowns, {nc} columns across 10 filaments, cells of mix {list(mixes)}; set-up {t1 - t0:.0f} s, run {time.perf_counter() - t1:.0f} s, {ss.stats}")
print(f"B {Bm * 1e3:g} mT, f {f:g} Hz, {scheme}, {steps} steps per cycle: loss {Q:.4e} J/m per cycle (reading of the measurement {meas:.3e})")
