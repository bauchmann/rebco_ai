"""The 14 T block-coil benchmark, the whole first ramp to 27485 A at 20.6 A/s and 600 s of flat top, with
screening currents and the nonlinear yoke, on a mesh of your choice. Meant for the long runs: every record is
appended to a CSV file as it is made and the state is saved with it, so a run that is killed leaves what it had.

    python examples/hts14_first_ramp.py [lines=3] [ne=20] [yoke=h4_16mm] [threads=4] [tol=1e-7] [dense=1] [compress=1] [t_plateau=600]

lines x ne: lines per cable (15 = every tape) and elements across the 12 mm. 3 x 20 is the development mesh
(4560 unknowns, 2.5 minutes, dense); 15 x 40 has every tape (45 600 unknowns: hours, compressed, about 7 GB).
Dense matrices are used up to 10 000 unknowns, or with dense=1; compressed operators above, or with compress=1.
Output: runs/hts14_first_ramp_L<lines>_ne<ne>.html (the run report), .csv (the records), _state.npz (t and x at
the last record).
"""

import sys
import time

import numpy as np

from rebco_ai.benchmarks import hts14
from rebco_ai.report import RunReport

opt = dict(a.split("=", 1) for a in sys.argv[1:])
p = dict(n_lines=int(opt.get("lines", 3)), ne=int(opt.get("ne", 20)), grade=0.78, circuit="parallel", yoke=opt.get("yoke", "h4_16mm"),
         ramp_rate=hts14.RAMP_RATE, I_nom=hts14.I_NOM, t_plateau=float(opt.get("t_plateau", 600.0)), dt_max=10.0)  # fmt: skip
n_unknowns = 76 * p["n_lines"] * p["ne"]
compress = None
if (n_unknowns > 10000 and not opt.get("dense")) or opt.get("compress"):
    compress = dict(tol=float(opt.get("tol", 1e-7)), threads=int(opt.get("threads", 4)))
p["compress"] = compress
stem = f"runs/hts14_first_ramp_L{p['n_lines']}_ne{p['ne']}"

t0 = time.perf_counter()
model = hts14.build(n_lines=p["n_lines"], ne=p["ne"], grade=p["grade"], circuit=p["circuit"], yoke=p["yoke"], compress=compress)
print(f"{model.N} unknowns, set up in {time.perf_counter() - t0:.0f} s", flush=True)
t_ramp = float(round(hts14.I_NOM / hts14.RAMP_RATE))
t_end = t_ramp + p["t_plateau"]
current = lambda t: np.array([np.interp(t, [0.0, t_ramp, t_end], [0.0, hts14.I_NOM, hts14.I_NOM])])
record = [t for t in np.arange(200.0, t_ramp, 200.0)] + [t_ramp] + [t_ramp + f * p["t_plateau"] for f in (0.5, 1.0)]

with open(stem + ".csv", "w") as f:
    f.write("t_s,I_A,loss_euler_J_per_m,loss_trapezoid_J_per_m,energy_J_per_m,B1_T,b3,b5,b7,b9,wall_s\n")


def on_record(r):
    B1, bn, _ = hts14.multipoles(r["C"])
    row = [r["t"], current(r["t"])[0], r["Q"], r["Qtr"], r["Wtot"], B1, bn[2], bn[4], bn[6], bn[8], time.perf_counter() - t0]
    with open(stem + ".csv", "a") as f:
        f.write(",".join(f"{v:.10g}" for v in row) + "\n")
    np.savez(stem + "_state.npz", t=r["t"], x=r["x"])
    print(f"t {r['t']:7.1f} s  I {row[1] / 1e3:6.2f} kA  loss {r['Qtr'] / 1e3:8.3f} kJ/m  B1 {B1:9.4f} T  b3 {bn[2]:8.3f}  wall {row[-1] / 60:6.1f} min", flush=True)


with RunReport(stem.split("/")[1], purpose=f"14 T block-coil benchmark: first ramp to 27485 A and {p['t_plateau']:g} s of flat top, {p['n_lines']} lines per cable x {p['ne']} elements",
               path=stem + ".html") as rep:  # fmt: skip
    rep.add_inputs(dict(p, cable=hts14.CABLE, blocks=hts14.BLOCKS, y_aperture=hts14.Y_AP, r_ref=hts14.R_REF, yoke_geometry=hts14.YOKE), group="benchmark")
    out = model.run(current, t_end, breakpoints=[0.0, t_ramp, t_end], record=record, dt_max=p["dt_max"], dt_plateau=(p["dt_max"], 1.0), kappa_iters=3,
                    on_record=on_record, report=rep)  # fmt: skip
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
