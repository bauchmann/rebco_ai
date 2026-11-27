"""The SCSC cable benchmark (``benchmarks.scsc``): coupling time constant and magnetisation loss of the cable
without bridges, against the values of the source.

    python scsc.py tau [cf=4] [ns=48] [rg=2.6e-3]              small-signal sweep at 0.15 mT, Debye fit
    python scsc.py ac B=0.05 [f=65.44] [cf=4] [ns=48] [rg=...] [steps=160] [newton=primal]
                                                                1.25 periods, loss of the last full period

rg: sheet resistance of the grooves (ohm). steps: per period. Results: ../PERFORMANCE.md, KNOWN_ISSUES 0.35.0.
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
model, info = scsc.build(cf=cf, ns=ns, groove_resistance=rg)
L = info["period"]
print(f"{model.mesh.Ne} triangles, {model.N} unknowns, set-up {time.perf_counter() - t0:.1f} s, {model.cop.megabytes():.0f} MB; "
      f"Kc {scsc.kc():.5g} A/m, winding angle {info['alpha_deg']:.1f} deg, groove sheet resistance {rg:.4g} ohm", flush=True)  # fmt: skip
if mode == "tau":
    B0 = 0.15e-3
    f = np.logspace(2.5, 5.5, 13)
    t1 = time.perf_counter()
    out = frequency_response(model, f, B=[B0, 0.0, 0.0], verbose=True)
    Q = np.array([o["Q"] for o in out]) / L
    Qp, tau = debye_fit(f, Q)
    fit = Qp * 2 * (2 * np.pi * f * tau) / (1 + (2 * np.pi * f * tau) ** 2)
    print(f"tau = {tau * 1e6:.3f} us (measured {scsc.TAU[None] * 1e6:g}); geometry factor 4 mu0 Qp / B^2 = {4 * MU0 * Qp / B0**2:.3e} m^2 "
          f"(measured {scsc.GEOMETRY_FACTOR[None]:.2e}); largest deviation of the points from the Debye curve {np.max(np.abs(Q / fit - 1)):.1%}; "
          f"groove resistance for 14 us if tau goes as 1 / rg: {rg * tau / scsc.TAU[None]:.4g} ohm; sweep {time.perf_counter() - t1:.1f} s")  # fmt: skip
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
    print(f"B {Bm * 1e3:g} mT, f {f:g} Hz: loss {Q:.4e} J/m per cycle (reading of the measurement {meas:.3e}: {Q / meas - 1:+.1%}); "
          f"run {time.perf_counter() - t1:.0f} s, {model.stats}, rejected {model.nrej}")  # fmt: skip
