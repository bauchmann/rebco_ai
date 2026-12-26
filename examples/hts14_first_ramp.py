"""The 14 T block-coil benchmark, the whole first ramp to 27485 A at 20.6 A/s and 600 s of flat top, with
screening currents and the nonlinear yoke, on a mesh of your choice. Meant for the long runs: every record is
appended to a CSV file as it is made and the state is saved with it, so a run that is killed leaves what it had.

    python examples/hts14_first_ramp.py [lines=3] [ne=20] [yoke=h4_16mm] [threads=4] [tol=1e-7] [dense=1] [compress=1] [t_plateau=600]
                                        [scheme=euler] [dt=10]
    python examples/hts14_first_ramp.py lines=15 ne=40 restart=1      # continue a killed run from its last record

lines x ne: lines per cable (15 = every tape) and elements across the 12 mm. 3 x 20 is the development mesh
(4560 unknowns, 2.5 minutes, dense); 15 x 40 has every tape (45 600 unknowns: hours, compressed, about 7 GB).
Dense matrices are used up to 10 000 unknowns, or with dense=1; compressed operators above, or with compress=1.
scheme=bdf2: second-order time integration (the output names then end in _bdf2); dt: the step (s). With bdf2
the ramp has uniform steps and the flat top starts with a twentieth of the step, growing by 1.3 (the relaxation
behind the corner needs short steps); with euler the steps are uniform throughout, as in the benchmark's
reference values. m_max=...: the size of the Krylov basis of the compressed solve (default the model's, 400).
verbose=1: a line of progress (time, steps, Newton iterations) every progress_s seconds (default 600).
Output: runs/hts14_first_ramp_L<lines>_ne<ne>.html (the run report), .csv (the records), _state.npz (t and x at
the last record).
restart=1 continues from that state: the records are appended to the same CSV file with the loss books carried
on, and the report (written to ..._restart.html) covers the continued part only. The state is all that a step
needs (the yoke and Kc(B) follow from it), so the continued run differs from an uninterrupted one by the
solver's tolerance only.
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import hts14
from rebco_ai.post.report import RunReport

opt = dict(a.split("=", 1) for a in sys.argv[1:])
p = dict(n_lines=int(opt.get("lines", 3)), ne=int(opt.get("ne", 20)), grade=0.78, circuit="parallel", yoke=opt.get("yoke", "h4_16mm"),
         ramp_rate=hts14.RAMP_RATE, I_nom=hts14.I_NOM, t_plateau=float(opt.get("t_plateau", 600.0)), dt_max=float(opt.get("dt", 10.0)),
         scheme=opt.get("scheme", "euler"))  # fmt: skip
n_unknowns = 76 * p["n_lines"] * p["ne"]
compress = None
if (n_unknowns > 10000 and not opt.get("dense")) or opt.get("compress"):
    compress = dict(tol=float(opt.get("tol", 1e-7)), threads=int(opt.get("threads", 4)))
p["compress"] = compress
stem = f"runs/hts14_first_ramp_L{p['n_lines']}_ne{p['ne']}" + ("" if p["scheme"] == "euler" else "_" + p["scheme"])

t0 = time.perf_counter()
model = hts14.build(n_lines=p["n_lines"], ne=p["ne"], grade=p["grade"], circuit=p["circuit"], yoke=p["yoke"], compress=compress)
if compress is not None and "m_max" in opt:
    model.krylov_compressed.update(m_max=int(opt["m_max"]), basis_bytes=16.0 * (model.N + 2000) * int(opt["m_max"]))
    p["krylov_m_max"] = int(opt["m_max"])
print(f"{model.N} unknowns, set up in {time.perf_counter() - t0:.0f} s", flush=True)
t_ramp = float(round(hts14.I_NOM / hts14.RAMP_RATE))
t_end = t_ramp + p["t_plateau"]
current = lambda t: np.array([np.interp(t, [0.0, t_ramp, t_end], [0.0, hts14.I_NOM, hts14.I_NOM])])
record = [t for t in np.arange(100.0, t_ramp, 100.0)] + [t_ramp] + [t_ramp + f * p["t_plateau"] for f in (0.5, 1.0)]

t_start, x0, Q0, Qtr0, wall0 = 0.0, None, 0.0, 0.0, 0.0
if opt.get("restart"):
    st = np.load(stem + "_state.npz")
    done = np.atleast_2d(np.loadtxt(stem + ".csv", delimiter=",", skiprows=1))
    last = done[np.argmin(np.abs(done[:, 0] - float(st["t"])))]
    if abs(last[0] - float(st["t"])) > 1e-6:
        raise SystemExit(f"the saved state is at t = {float(st['t']):g} s, which is not a record of {stem}.csv")
    t_start, x0, Q0, Qtr0, wall0 = float(st["t"]), st["x"], last[2], last[3], last[10]
    record = [t for t in record if t > t_start + 1e-9]
    p["restarted_from_t"] = t_start
    print(f"continuing from t = {t_start:g} s", flush=True)
else:
    with open(stem + ".csv", "w") as f:
        f.write("t_s,I_A,loss_euler_J_per_m,loss_trapezoid_J_per_m,energy_J_per_m,B1_T,b3,b5,b7,b9,wall_s\n")


def on_record(r):
    B1, bn, _ = hts14.multipoles(r["C"])
    r["Q"], r["Qtr"] = r["Q"] + Q0, r["Qtr"] + Qtr0  # the books of the run so far
    row = [r["t"], current(r["t"])[0], r["Q"], r["Qtr"], r["Wtot"], B1, bn[2], bn[4], bn[6], bn[8], wall0 + time.perf_counter() - t0]
    with open(stem + ".csv", "a") as f:
        f.write(",".join(f"{v:.10g}" for v in row) + "\n")
    np.savez(stem + "_state.npz", t=r["t"], x=r["x"])
    print(f"t {r['t']:7.1f} s  I {row[1] / 1e3:6.2f} kA  loss {r['Qtr'] / 1e3:8.3f} kJ/m  B1 {B1:9.4f} T  b3 {bn[2]:8.3f}  wall {row[-1] / 60:6.1f} min", flush=True)


purpose = f"14 T block-coil benchmark: first ramp to 27485 A and {p['t_plateau']:g} s of flat top, {p['n_lines']} lines per cable x {p['ne']} elements"
if x0 is not None:
    purpose += f"; continued from the record at t = {t_start:g} s of an earlier run, whose loss books are carried on in the scalars and the CSV file"
with RunReport(stem.split("/")[1] + ("_restart" if x0 is not None else ""), purpose=purpose, path=stem + ("_restart" if x0 is not None else "") + ".html") as rep:
    rep.add_inputs(dict(p, cable=hts14.CABLE, blocks=hts14.BLOCKS, y_aperture=hts14.Y_AP, r_ref=hts14.R_REF, yoke_geometry=hts14.YOKE), group="benchmark")
    out = model.run(current, t_end, t_start=t_start, x0=x0, breakpoints=[0.0, t_ramp, t_end], record=record, dt_max=p["dt_max"],
                    dt_plateau=(p["dt_max"], 1.0) if p["scheme"] == "euler" else (p["dt_max"], 1.3), kappa_iters=3,
                    dt_corner=None if p["scheme"] == "euler" else p["dt_max"] / 20.0, on_record=on_record, report=rep, scheme=p["scheme"],
                    verbose=bool(opt.get("verbose")), progress_s=float(opt.get("progress_s", 600.0)))  # fmt: skip
    I = np.array([current(r["t"])[0] for r in out])
    mp = [hts14.multipoles(r["C"]) for r in out]
    geo = [hts14.geometric(model, i) for i in I]  # the same currents without screening currents
    rep.add_result("Sextupole at 17 mm", I / 1e3, {"with screening currents": [m[1][2] for m in mp], "uniform turn currents": [g["bn"][2] for g in geo]},
                   xlabel="I (kA)", ylabel="b3 (units of 1e-4 of B1)")  # fmt: skip
    k_ramp = int(np.argmin([abs(r["t"] - t_ramp) for r in out]))
    rep.add_scalar("loss of the ramp, full cross-section (trapezoid book)", out[k_ramp]["Qtr"], "J/m")
    rep.add_scalar("loss of the ramp, full cross-section (Euler book)", out[k_ramp]["Q"], "J/m")
    rep.add_scalar("loss of ramp and flat top (trapezoid book)", out[-1]["Qtr"], "J/m")
    rep.add_scalar("B1 at the end of the flat top", float(mp[-1][0]), "T")
    for n in (3, 5, 7, 9):
        rep.add_scalar(f"b{n} at the end of the flat top", float(mp[-1][1][n - 1]), "units")
    rep.add_scalar("b3 at the end of the flat top, uniform turn currents", float(geo[-1]["bn"][2]), "units")
    rep.add_data_file(stem + ".csv", embed=True)
print(f"steps {model.nsteps}, rejected {model.nrej}, wall {(time.perf_counter() - t0) / 60:.1f} min; report: {rep.path}")
print({k: v for k, v in model.stats.items() if v})
