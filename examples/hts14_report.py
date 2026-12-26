"""The 14 T block-coil benchmark with its run report: the first 15 kA of the first ramp, with screening currents
and the nonlinear yoke, on the development mesh.

    python examples/hts14_report.py [t_end]      # writes runs/hts14_ramp.html; default 728 s (15 kA): about 1.5 min

The report shows conductor and yoke to scale, and |B| with field lines across both at six currents (a slider),
once for the whole quarter and once around the coil. ``benchmarks.hts14`` has the definition; the full first
ramp is ``hts14.first_ramp(report=rep)``.
"""

import sys

import numpy as np

from rebco_ai.benchmarks import hts14
from rebco_ai.post.report import RunReport

t_end = float(sys.argv[1]) if len(sys.argv) > 1 else 728.0
p = dict(n_lines=3, ne=20, grade=0.78, circuit="parallel", yoke="h4_16mm", t_end=t_end, ramp_rate=hts14.RAMP_RATE, dt_max=10.0)
model = hts14.build(n_lines=p["n_lines"], ne=p["ne"], grade=p["grade"], circuit=p["circuit"], yoke=p["yoke"])
current = lambda t: np.array([hts14.RAMP_RATE * t])
record = list(np.linspace(0.0, t_end, 7)[1:])

with RunReport("hts14_ramp", purpose=f"14 T block-coil benchmark: first ramp to {hts14.RAMP_RATE * t_end / 1e3:.1f} kA with screening currents and nonlinear yoke",
               path="runs/hts14_ramp.html") as rep:  # fmt: skip
    rep.add_inputs(dict(p, cable=hts14.CABLE, blocks=hts14.BLOCKS, y_aperture=hts14.Y_AP, r_ref=hts14.R_REF, yoke=hts14.YOKE), group="benchmark")
    out = model.run(current, t_end, record=record, dt_max=p["dt_max"], dt_plateau=(p["dt_max"], 1.0), report=rep, scheme="euler")
    I = np.array([current(r["t"])[0] for r in out])
    mp = [hts14.multipoles(r["C"]) for r in out]
    geo = [hts14.geometric(model, i) for i in I]  # the same currents without screening currents
    rep.add_result("Sextupole at 17 mm", I / 1e3, {"with screening currents": [m[1][2] for m in mp], "uniform turn currents": [g["bn"][2] for g in geo]},
                   xlabel="I (kA)", ylabel="b3 (units of 1e-4 of B1)")  # fmt: skip
    rep.add_result("Transfer function", I / 1e3, {"with screening currents": [abs(m[0]) / i * 1e3 for m, i in zip(mp, I, strict=True)],
                                                  "uniform turn currents": [abs(g["B1"]) / i * 1e3 for g, i in zip(geo, I, strict=True)]},
                   xlabel="I (kA)", ylabel="|B1| / I (T/kA)")  # fmt: skip
    rep.add_scalar("loss up to the last current, full cross-section", out[-1]["Qtr"], "J/m")
    rep.add_scalar("b3 at the last current", float(mp[-1][1][2]), "units")
    rep.add_scalar("largest field in the yoke at the last current", float(np.sqrt(model.iron.state["b2"]).max()), "T")
    np.savetxt("runs/hts14_ramp_multipoles.csv", np.column_stack([I, [m[0] for m in mp], [m[1][2] for m in mp], [m[1][4] for m in mp]]),
               header="I_A, B1_T, b3_units, b5_units", delimiter=",")  # fmt: skip
    rep.add_data_file("runs/hts14_ramp_multipoles.csv", embed=True)
print(f"I {I[-1] / 1e3:.2f} kA: B1 {mp[-1][0]:.4f} T, b3 {mp[-1][1][2]:.2f} (uniform currents {geo[-1]['bn'][2]:.2f}), loss {out[-1]['Qtr'] / 1e3:.2f} kJ/m; report: {rep.path}")
