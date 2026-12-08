"""Case C of docs/dev/ANISOTROPIC_SHEET.md, the coupling time constant: the SCSC cable as three unstriated helical
sheets with a filament cell per triangle (``em3d.striated``), in a field of 0.15 mT at a sweep of frequencies, in
the time domain (the sheet has no frequency-domain form), fitted to a Debye curve as the resolved model's
small-signal response is (``scsc.py tau``: 14.6 us and 3.61e-5 m^2 at 4 elements per filament, 14.0 us and
3.51e-5 extrapolated; ANISOTROPIC_SHEET.md section 25).

    python striated_scsc_tau.py [nc=5] [ns=48] [steps=160] [cycles=2] [scheme=bdf2] [rg=...] [f=f1,f2,...] [B=0.15e-3]

The loss of a frequency is that of the LAST of ``cycles`` cycles after a quarter period (Bx = B sin(2 pi f t)),
per metre of cable. Results: ANISOTROPIC_SHEET.md section 23.
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import scsc
from rebco_ai.em3d import MU0, Model3D
from rebco_ai.em3d.ac import debye_fit
from rebco_ai.em3d.cables import helical_tapes
from rebco_ai.em3d.striated import StriatedSheet, cells_across
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw


def sweep(freqs, B0=0.15e-3, nc=5, ns=48, steps=160, cycles=2, scheme="bdf2", rg=scsc.GROOVE_SHEET_RESISTANCE, verbose=False):
    """Loss per cycle and metre (J/m) of the macro model at each frequency, and the moments' record of the last."""
    s = scsc.SAMPLES[None]
    wf, wg, nfil = s["wf"], s["wg"], scsc.N_FILAMENTS
    W = nfil * wf + (nfil - 1) * wg
    mesh, info = helical_tapes(R=scsc.RADIUS, pitch=scsc.PITCH, ntape=scsc.N_TAPES, nfil=1, wf=W, wg=0.0, cf=nc, cg=1, ns=ns)
    model = Model3D(mesh, PowerLaw(KcConst(scsc.kc()), n=scsc.N_VALUE, Ec=scsc.EC), images=periodic_images(info["period"], 3, axis=2))
    cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
    Q = []
    for f in freqs:
        t0 = time.perf_counter()
        ss = StriatedSheet(model, cells, info["direction"], scsc.kc(), n=scsc.N_VALUE, Ec=scsc.EC, R_groove=rg, index=index, scheme=scheme)
        Bf = lambda t, f=f: np.array([B0 * np.sin(2 * np.pi * f * t), 0.0, 0.0])
        T = 1.0 / f
        q = []
        ss.run(Bf, 0.25 * T, T / steps)
        for c in range(cycles):
            q0 = ss.Q
            ss.run(Bf, (1.25 + c) * T, T / steps)
            q.append((ss.Q - q0) / info["period"])
        Q.append(q[-1])
        if verbose:
            print(f"  f = {f:.5g} Hz: " + ", ".join(f"{v:.4e}" for v in q) + f" J/m per cycle (cycle by cycle); {time.perf_counter() - t0:.0f} s, {ss.stats}", flush=True)
    return np.array(Q)


if __name__ == "__main__":
    opt = dict(a.split("=", 1) for a in sys.argv[1:])
    B0 = float(opt.get("B", 0.15e-3))
    f = np.array([float(v) for v in opt["f"].split(",")]) if "f" in opt else 1.0 / (2 * np.pi * 14e-6) * 2.0 ** np.arange(-3, 4)
    Q = sweep(f, B0, int(opt.get("nc", 5)), int(opt.get("ns", 48)), int(opt.get("steps", 160)), int(opt.get("cycles", 2)), opt.get("scheme", "bdf2"),
              float(opt.get("rg", scsc.GROOVE_SHEET_RESISTANCE)), verbose=True)  # fmt: skip
    if len(f) >= 3:
        Qp, tau = debye_fit(f, Q)
        fit = Qp * 2 * (2 * np.pi * f * tau) / (1 + (2 * np.pi * f * tau) ** 2)
        print(f"tau = {tau * 1e6:.3f} us (resolved, converged: 14.0; measured {scsc.TAU[None] * 1e6:g}); geometry factor 4 mu0 Qp / B^2 = {4 * MU0 * Qp / B0**2:.3e} m^2 "
              f"(resolved, converged: 3.51e-5; measured {scsc.GEOMETRY_FACTOR[None]:.2e}); largest deviation from the Debye curve {np.max(np.abs(Q / fit - 1)):.1%}")  # fmt: skip
