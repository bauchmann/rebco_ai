"""A small double pancake in axisymmetry, with its run report: ramp to 300 A, hold, and what the screening
currents do to the field in the bore during the hold.

    python examples/double_pancake_report.py       # writes runs/double_pancake.html, about 3 s

20 turns per pancake of 4 mm tape wound face-on (pitch 0.15 mm, inner radius 20 mm), the two pancakes 0.4 mm
apart; the upper one is modelled and mirrored about z = 0. Insulated turns in series. A generic geometry for
showing the axisymmetric metric, not a model of a particular magnet.
"""

import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.post.report import RunReport

p = dict(turns=20, width=4e-3, pitch=0.15e-3, r_inner=20e-3, gap=0.4e-3, ne=40, grade=0.7, n=30.0,
         I_max=300.0, t_ramp=100.0, t_hold=900.0, steps_ramp=100)  # fmt: skip

law = PowerLaw(KcKim(), n=p["n"])  # the Kim law of the PSI benchmark: 2400 A in self field on 4 mm
z0 = 0.5 * p["gap"]
turns = [Sheet((z0, p["r_inner"] + j * p["pitch"]), (z0 + p["width"], p["r_inner"] + j * p["pitch"]), law, group=j, ne=p["ne"],
               grade=p["grade"], tag=f"turn {j + 1}") for j in range(p["turns"])]  # fmt: skip
model = Model2D(turns, [dict(circuit=0, weight=1.0)] * p["turns"], metric="axi", images=Images.half_even_x())
current = lambda t: np.array([p["I_max"] * min(t, p["t_ramp"]) / p["t_ramp"]])
t_end = p["t_ramp"] + p["t_hold"]

with RunReport("double_pancake", purpose="axisymmetric double pancake: ramp to 300 A and hold; loss and the drift of the bore field",
               path="runs/double_pancake.html") as rep:  # fmt: skip
    rep.add_inputs(p, group="double pancake")
    bore = []  # (t, Bz at the centre): recorded at every step
    model_cb = lambda m, x, t: bore.append((t, float(m.bz_axis(x, 0.0)[0])))
    out = model.run(current, t_end, breakpoints=[p["t_ramp"]], record=[p["t_ramp"], t_end], dI_max=p["I_max"] / p["steps_ramp"],
                    dt_max=100.0, dt_plateau=(1.0, 1.3), callback=model_cb, report=rep, scheme="euler")  # fmt: skip
    t, b = np.array(bore).T
    hold = t >= p["t_ramp"]
    rep.add_result("Field at the centre of the bore during the hold", t[hold] - p["t_ramp"], {"Bz(0, 0) - Bz at the end of the ramp (mT)": 1e3 * (b[hold] - b[hold][0])},
                   xlabel="time since the end of the ramp (s)", ylabel="mT", logx=True,
                   note="The current is constant; the drift is the relaxation of the screening currents (flux creep, n = 30).")  # fmt: skip
    z = np.linspace(0.0, 0.03, 61)
    x_ramp, x_hold = out[0]["x"], out[1]["x"]
    uniform = model.Uinc @ np.full(model.ns, p["I_max"])  # the same current without screening currents
    rep.add_result("Field on the axis", z * 1e3, {"end of the ramp": model.bz_axis(x_ramp, z), "end of the hold": model.bz_axis(x_hold, z),
                                                  "uniform current density": model.bz_axis(uniform, z)}, xlabel="z (mm)", ylabel="Bz (T)")  # fmt: skip
    rep.add_scalar("loss during the ramp", out[0]["Qtr"], "J")
    rep.add_scalar("loss during the hold", out[1]["Qtr"] - out[0]["Qtr"], "J")
    rep.add_scalar("stored magnetic energy at 300 A", out[1]["W"], "J")
    rep.add_scalar("field at the centre, end of the hold", float(model.bz_axis(x_hold, 0.0)[0]), "T")
    rep.add_scalar("screening-current field at the centre, end of the hold", float((model.bz_axis(x_hold, 0.0) - model.bz_axis(uniform, 0.0))[0]) * 1e3, "mT")
    rep.add_scalar("axial moment, end of the hold", model.moment_z(x_hold), "A m^2")
    np.savetxt("runs/double_pancake_bore.csv", np.column_stack([t, b]), header="t_s, Bz_centre_T", delimiter=",")
    rep.add_data_file("runs/double_pancake_bore.csv", embed=True)
print(f"ramp loss {out[0]['Qtr']:.4f} J, hold loss {out[1]['Qtr'] - out[0]['Qtr']:.4f} J, Bz(0,0) {b[-1]:.5f} T, report: {rep.path}")
