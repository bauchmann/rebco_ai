"""PSI 'FEM modelling benchmark of ReBCO cables for HTS HFM' (25 July 2024): a straight stack of 5 REBCO tapes in
self field, sinusoidal transport current. Reference values and what they are worth:
tests/reference/test_psi_stack.py (cases E1-E3 of the research code's list).

Tapes are vertical (width along y), stacked along x with ``pitch``; Kim-type Jc(B) law of the benchmark.
circuit "INS": every tape carries I/5 (insulated); "NI": tapes joined at the ends (one parallel group).
"""

import numpy as np

from ..coils import CableEnvelope, CrossSection, Turn
from ..conductors.sheet import PowerLaw
from ..conductors.tape import Tape
from ..conductors.tape_cables import Stack
from ..materials.critical_current import KcKim

DEFAULT = dict(n_tapes=5, width=4e-3, pitch=76e-6, ne=100, grade=0.78, delta=2e-6, Jc0=3e11, B0=42.65e-3, alpha=0.7,
               k=0.29515, Beps=2e-3, Ec=1e-4, n=30.0, Ipk=500.0, Tp=400.0, ncycles=2, circuit="INS")  # fmt: skip
# the COMSOL variant of the benchmark (case E3): 500 A per tape
COMSOL = dict(Jc0=2.75e11, width=3.99e-3, Ipk=2500.0)


def build(**over):
    """(model, parameters as used)."""
    p = dict(DEFAULT, **over)
    law = PowerLaw(KcKim(p["Jc0"], p["B0"], p["alpha"], p["k"], p["delta"], p["Beps"]), n=p["n"], Ec=p["Ec"])
    nt, w, pitch = p["n_tapes"], p["width"], p["pitch"]
    # the stack as an object (``coils.CrossSection`` with a ``Stack``, 0.122.37): one turn of nt tapes upright,
    # each with its share ("INS") or joined at the ends; until 0.122.42 the sheets were placed here
    stack = Stack(Tape(law, width=w), nt, pitch, parallel=None if p["circuit"] == "INS" else "all")
    turn = Turn(CableEnvelope(w, nt * pitch, nt * pitch), 0.0, -w / 2, np.pi / 2)
    return CrossSection([turn], 1, {0: 1.0}, {0: (nt, 1)}, {0: stack}).model(ne=p["ne"], grade=p["grade"]), p


def run(verbose=False, dt=1.0, report=None, **over):
    """Loss of the last cycle (J/m) and the tape currents at its peak. Two cycles by default: the first
    traverse is not representative, so the loss is taken over the second."""
    m, p = build(**over)
    Ipk, Tp, nc = p["Ipk"], p["Tp"], p["ncycles"]
    cur = lambda t: np.array([Ipk * np.sin(2 * np.pi * t / Tp)])
    rec = [(nc - 1) * Tp, nc * Tp, (nc - 1) * Tp + Tp / 4]
    if report is not None:
        report.add_inputs(dict(p, dt=dt), group="PSI stack benchmark")
    out = m.run(cur, nc * Tp, record=rec, dt_max=dt, dt_plateau=(dt, 1.0), verbose=verbose, report=report, scheme="euler")
    by_t = {round(r["t"], 6): r for r in out}
    r0, r1 = by_t[round((nc - 1) * Tp, 6)], by_t[round(nc * Tp, 6)]
    rp = by_t[round((nc - 1) * Tp + Tp / 4, 6)]
    res = dict(Q=r1["Q"] - r0["Q"], Qtr=r1["Qtr"] - r0["Qtr"], I_peak=rp["I"].tolist(), model=m, params=p)
    if report is not None:
        report.add_scalar("loss of the last cycle (implicit Euler book)", res["Q"], "J/m")
        report.add_scalar("loss of the last cycle (trapezoid book)", res["Qtr"], "J/m")
    return res
