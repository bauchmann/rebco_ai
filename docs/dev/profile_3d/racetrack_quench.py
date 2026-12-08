"""The racetrack quench yardstick (``benchmarks.racetrack_quench``, docs/dev/QUENCH_YARDSTICK.md): charge, open
circuit with a local heater, and the quench left to progress.

    python racetrack_quench.py [variant=open|held|insulated] [n_arc=12] [n_straight=8] [n_z=4] [turns=12] [I=320] [t_end=4.3]
                               [dt=0.02] [dT=2] [energy=1] [rho=...] [held=0|1] [compress=0|1] [T_stop=300] [heat=n_arc,n_straight,n_z] [refine=half_width_m,k] [heat_refine=half_width_m,k]
                               [out=racetrack_quench.csv]

Every step is appended to ``out``: t, supply current, terminal voltage, B_z at the centre, magnetic energy,
hottest temperature, the two fronts of the normal zone along the inner turn. At 0.05, 0.1, 0.2 and 0.3 s after
the heater's start the temperature along the tape goes to ``out`` with ``_profiles.npz`` in place of ``.csv``.
"""

import os
import sys
import time

import numpy as np

from rebco_ai.benchmarks import racetrack_quench as RQ

opt = dict(a.split("=", 1) for a in sys.argv[1:])
n = [int(opt.get(k, d)) for k, d in (("n_arc", 12), ("n_straight", 8), ("n_z", 4))]
var = RQ.VARIANTS[opt.get("variant", "open")]
turns, I0 = int(opt.get("turns", RQ.GEOMETRY["turns"])), float(opt.get("I", var["I"]))
t_end, dt, held = float(opt.get("t_end", 4.3)), float(opt.get("dt", 0.02)), bool(int(opt.get("held", var["held"])))
t0 = time.perf_counter()
pair = lambda key: (float(opt[key].split(",")[0]), int(opt[key].split(",")[1])) if key in opt else None  # finer along the tape about the heater
model, info = RQ.build(*n, turns=turns, refine=pair("refine"), rho_contact=float(opt.get("rho", var["rho_contact"])), **({"compress": {}} if int(opt.get("compress", 0)) else {}))
heat_n = tuple(int(v) for v in opt["heat"].split(",")) if "heat" in opt else None  # a heat mesh of its own on the same winding
th = RQ.heat(model, info, energy=float(opt.get("energy", var["energy"])), heat_n=heat_n, heat_refine=pair("heat_refine"), dT_max=float(opt.get("dT", 2.0)), T_stop=float(opt.get("T_stop", 300.0)))
print(f"{model.mesh.Ne} triangles, {model.N} unknowns ({model.nT} T, {model.npsi} psi, {model.nV} V), {th.heat.N} heat nodes, heater on {len(info['heater'])} triangles; "
      f"tape {info['length']:.3f} m; set-up {time.perf_counter() - t0:.1f} s", flush=True)  # fmt: skip
csv = open(opt.get("out", os.path.join(os.environ.get("REBCO_OUT", "."), "racetrack_quench.csv")), "w")  # noqa: SIM115
csv.write(f"# benchmarks.racetrack_quench, {n[0]} x {n[1]} x {n[2]}, {turns} turns, I0 {I0:g} A, dt_max {dt:g} s\n# t,I,V,Bz0,W,Tmax,front_lo,front_hi\n")
t1 = time.perf_counter()
count = [0]


def follow(m, x, t):
    o = RQ.observables(m, info, x, m.thermal)
    csv.write(",".join(f"{v:.9g}" for v in (t, RQ.supply(t, I0, held), o["V"], o["Bz0"], o["W"], o["Tmax"], o["front_lo"], o["front_hi"])) + "\n")
    csv.flush()
    count[0] += 1
    if count[0] % 10 == 0:
        print(f"  t = {t:8.5f} s  I = {RQ.supply(t, I0, held):6.1f} A  V = {o['V'] * 1e3:9.4f} mV  Bz0 = {o['Bz0'] * 1e3:8.3f} mT  W = {o['W']:.4e} J  Tmax = {o['Tmax']:7.2f} K  "
              f"fronts {o['front_lo'] * 1e3:7.2f} {o['front_hi'] * 1e3:7.2f} mm  {time.perf_counter() - t1:.0f} s", flush=True)  # fmt: skip


bp = [t for t in (RQ.T_RAMP, RQ.T_OPEN, RQ.T_OPEN + RQ.T_SWITCH, RQ.T_OPEN + RQ.T_HEATER) if t < t_end]
times = [t for t in (RQ.T_OPEN + 0.05, RQ.T_OPEN + 0.1, RQ.T_OPEN + 0.2, RQ.T_OPEN + 0.3) if t <= t_end + 1e-9]
recs = model.run(None, t_end, breakpoints=bp, record=times, dt_max=dt, electrode_currents=lambda t: np.array([RQ.supply(t, I0, held)]), thermal=th, callback=follow)
csv.close()
# the temperature along the tape at the compared times (mean over the tape's height per station): the fronts' shape
if recs:
    order = np.argsort(info["length_tri"])
    cells = info["length_tri"][order].reshape(-1, 2 * n[2])  # (with refine= too: the triangles are in rows along the tape)
    np.savez(csv.name.replace(".csv", "_profiles.npz"), t=np.array([r["t"] for r in recs]), length=cells.mean(axis=1), turn=info["s_tri"][order].reshape(-1, 2 * n[2]).mean(axis=1),
             T=np.array([r["temperature"][order].reshape(-1, 2 * n[2]).mean(axis=1) for r in recs]), heater_at=info["heater_at"])  # fmt: skip
print(f"run {time.perf_counter() - t1:.0f} s: {model.nsteps} steps, {model.nrej} redone, {model.stats['newton']} Newton; stopped: {getattr(model, 'stopped', None)}; heat book {th.energy}")
