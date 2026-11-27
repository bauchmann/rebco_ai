"""Which book of the dissipation is right? Implicit Euler's own (dt x power at the end of the step), the same
plus its numerical dissipation Dnum = sum of 1/2 dx M dx, and the trapezoid book, against converged references,
on three cases with a no-insulation pancake of 5 turns (the one of tests/unit/test_em2d_quench.py):

    A  charging through the contacts, 0 -> 150 A in 0.5 s, hold to 0.8 s    reference: 2378 steps
    B  the discharge after the terminals are opened at 0.8 s                reference: the field energy released
    C  the turns in series, current ramped to 600 A (0.75 Ic) in 1 s, held  reference: 2000 steps per second
       for 1 s; also (trapezoid book of the supply's work) - (stored energy)

    python heat_books.py
Results and what they mean: ../PROFILE_2D.md, "Which loss book".
"""

import numpy as np

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.circuit import TurnLadder, turn_contact_resistance
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

W, R0, PITCH, NT = 4e-3, 0.02, 0.15e-3, 5
RAD = R0 + np.arange(NT) * PITCH
LAW = PowerLaw(KcConst(2e5), n=25.0)


def pancake(series=False, ne=8):
    sheets = [Sheet((0.2e-3, RAD[j]), (0.2e-3 + W, RAD[j]), LAW, group=j, ne=ne, grade=0.5) for j in range(NT)]
    return Model2D(sheets, [dict(circuit=0 if series else j, weight=1.0) for j in range(NT)], images=log2d.Images.half_even_x(), metric="axi")


def ladder(t_end, t0=0.0, state=None, **kw):
    """state None: charging. With a state: the terminals are open from the first instant, so that the power at
    the start of the discharge, which the trapezoid book uses, is the discharge's (with a terminal current that
    jumps at t0 it would be the power just BEFORE the jump, and the book of the first step half missing)."""
    m = pancake()
    I_T = (lambda t: 150.0 * min(t / 0.5, 1.0)) if state is None else (lambda t: 0.0)
    net = TurnLadder(m.nc, range(NT), turn_contact_resistance(1e-8, W, 2 * np.pi * RAD), mult=2, I_T=I_T)
    out = m.run_circuit(net, t_end, t_start=t0, state=state, breakpoints=[0.5, 0.8], record=[t_end], **kw, scheme="euler")[-1]
    contacts = float(sum(dt * P["contacts"] for dt, P in zip(m.trace["dt"][1:], m.trace["P"][1:], strict=True)))
    return dict(euler=out["Q"] + contacts, euler_dnum=out["Q"] + contacts + out["Dnum"], trapezoid=out["Qtr"] + out["Enet"]["contacts"], W=out["W"],
                steps=m.nsteps, last=m.last)  # fmt: skip


def ramp(nstep):
    m = pancake(series=True, ne=16)
    cur = lambda t: np.array([600.0 * min(t, 1.0)])
    out = m.run(cur, 2.0, breakpoints=[1.0], record_all=True, dt_max=1.0 / nstep, dt_plateau=(1.0 / nstep, 1.0), scheme="euler")
    t = np.array([o["t"] for o in out])
    p = np.array([-float(o["u"] @ m.group_currents(cur(o["t"]))) for o in out]) * m.n_copies  # power of the supply
    res = []
    for t_rec in (1.0, 2.0):
        k = int(np.argmin(np.abs(t - t_rec)))
        supply = float(np.sum(0.5 * np.diff(t[: k + 1]) * (p[1 : k + 1] + p[:k])))
        o = out[k]
        res.append(dict(euler=o["Q"], euler_dnum=o["Q"] + o["Dnum"], trapezoid=o["Qtr"], balance=supply - o["W"], steps=k, W=o["W"],
                        supply_euler=o["Wsrc"], supply_trapezoid=supply))  # fmt: skip
    return res


def show(title, rows):
    print(title)
    for label, r, ref in rows:
        extra = f"   supply work - stored energy {r['balance'] / ref - 1:+8.2%}" if "balance" in r else ""
        print(f"   {label:36s} steps {r['steps']:5d}   Euler {r['euler'] / ref - 1:+8.2%}   Euler + Dnum {r['euler_dnum'] / ref - 1:+8.2%}   "
              f"trapezoid {r['trapezoid'] / ref - 1:+8.2%}{extra}")  # fmt: skip


fine = ladder(0.8, dt0=2e-5, growth=1.02, dt_max=5e-4)
print(f"A, reference run ({fine['steps']} steps): Euler {fine['euler']:.6g} J, Euler + Dnum {fine['euler_dnum']:.6g} J, trapezoid {fine['trapezoid']:.6g} J")
show("A  charging through the contacts: heat in contacts and tapes",
     [(f"dt0 {d:g}, growth {g:g}, dt_max {dm:g}", ladder(0.8, dt0=d, growth=g, dt_max=dm), fine["trapezoid"])
      for d, g, dm in ((5e-3, 1.3, 0.05), (5e-3, 1.3, 0.1), (1e-3, 1.1, 0.05), (1e-3, 1.05, 0.02))])  # fmt: skip
rows = []
for d, g in ((5e-3, 1.3), (1e-3, 1.3), (1e-3, 1.1), (1e-3, 1.05), (2e-4, 1.02)):
    r = ladder(3.0, t0=0.8, state=fine["last"], dt0=d, growth=g, dt_max=0.2)
    rows.append((f"dt0 {d:g}, growth {g:g}", r, fine["W"] - r["W"]))
show(f"B  discharge with open terminals, {fine['W']:.5g} J stored when opened: heat against the field energy released", rows)
ref = ramp(2000)
print(f"C, reference run: stored {ref[0]['W']:.5g} J, loss at the end of the ramp {ref[0]['trapezoid']:.5g} J, of the hold {ref[1]['trapezoid']:.5g} J")
runs = {n: ramp(n) for n in (10, 20, 50, 200)}
for k, name in ((0, "C1 current ramp of the turns in series: loss at the end of the ramp"), (1, "C2 the same, at the end of the hold")):
    show(name, [(f"{n} steps per second", runs[n][k], ref[k]["trapezoid"]) for n in runs])
print("   supply's work at the end of the ramp, against the reference: " +
      ", ".join(f"{n} steps/s Euler {runs[n][0]['supply_euler'] / ref[0]['supply_trapezoid'] - 1:+.2%} trapezoid {runs[n][0]['supply_trapezoid'] / ref[0]['supply_trapezoid'] - 1:+.2%}" for n in runs))  # fmt: skip
