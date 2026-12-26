"""A pancake with an iron ring around it, axisymmetric, with its run report: the ring raises the field at the
tape and saturates during the ramp, which shows in the bore field per ampere.

    python examples/pancake_in_iron_report.py       # writes runs/pancake_in_iron.html, about 10 s

20 turns of 4 mm tape wound face-on (pitch 0.15 mm, inner radius 20 mm), insulated turns in series, as in
``double_pancake_report.py`` but a single pancake centred on z = 0. Around it a ring of iron, 3 mm thick and 8 mm
high, 1 mm outside the last turn, with an illustrative saturating B-H curve (not a steel grade: no iron table
is shipped). A generic geometry for showing the iron coupling, not a model of a particular magnet.
"""

import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.iron import Iron, axi_torus_mesh
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.post.report import RunReport

p = dict(turns=20, width=4e-3, pitch=0.15e-3, r_inner=20e-3, ne=30, grade=0.7, n=30.0, kim_B0=0.2, ring_gap=1e-3, ring_thickness=3e-3,
         ring_height=8e-3, ring_nr=6, ring_nz=16, I_max=400.0, t_ramp=100.0, t_hold=200.0, steps_ramp=50)  # fmt: skip
bh_B = [0.0, 0.2, 0.5, 1.0, 1.4, 1.6, 1.8, 2.0, 2.2]
bh_H = [0.0, 100.0, 260.0, 600.0, 1400.0, 3000.0, 1.2e4, 6e4, 2.0e5]

law = PowerLaw(KcKim(B0=p["kim_B0"]), n=p["n"])
r = p["r_inner"] + np.arange(p["turns"]) * p["pitch"]
turns = [Sheet((-0.5 * p["width"], r[j]), (0.5 * p["width"], r[j]), law, group=j, ne=p["ne"], grade=p["grade"], tag=f"turn {j + 1}") for j in range(p["turns"])]
r0 = r[-1] + p["ring_gap"]
bh = BHCurve(bh_B, bh_H, source="illustrative points for this example, not a measured steel", name="example iron")
mesh = axi_torus_mesh(r0, r0 + p["ring_thickness"], -0.5 * p["ring_height"], 0.5 * p["ring_height"], nr=p["ring_nr"], nz=p["ring_nz"])
groups = [dict(circuit=0, weight=1.0)] * p["turns"]
model = Model2D(turns, groups, metric="axi", iron=Iron(mesh, bh, metric="axi"))
bare = Model2D(turns, groups, metric="axi")  # the same pancake without the ring, for comparison
current = lambda t: np.array([p["I_max"] * min(t, p["t_ramp"]) / p["t_ramp"]])
t_end = p["t_ramp"] + p["t_hold"]
kw = dict(breakpoints=[p["t_ramp"]], record=[p["t_ramp"], t_end], dI_max=p["I_max"] / p["steps_ramp"], dt_max=50.0, dt_plateau=(2.0, 1.4))

with RunReport("pancake_in_iron", purpose="axisymmetric pancake inside a saturating iron ring: bore field per ampere and loss, with and without the ring",
               path="runs/pancake_in_iron.html") as rep:  # fmt: skip
    rep.add_inputs(dict(p, bh_B_T=bh_B, bh_H_A_per_m=bh_H), group="pancake and ring")
    hist = []
    probe = lambda m, x, t: hist.append((t, float(current(t)[0]), float(m.bz_axis(x, 0.0, iron_state=m.iron.state)[0]), float(np.sqrt(m.iron.state["b2"].max()))))
    out = model.run(current, t_end, callback=probe, report=rep, **kw, scheme="euler")
    out0 = bare.run(current, t_end, **kw, scheme="euler")
    t, I, bz, bmax = np.array(hist).T
    b_bare = float(bare.bz_axis(bare.Uinc @ np.ones(bare.ns), 0.0)[0])  # T per ampere without iron, uniform current
    ramp = t <= p["t_ramp"]
    rep.add_result("Bore field per ampere during the ramp", I[ramp], {"with the ring (mT/A)": 1e3 * bz[ramp] / I[ramp],
                                                                     "without the ring, uniform current (mT/A)": np.full(ramp.sum(), 1e3 * b_bare)},
                   xlabel="I (A)", ylabel="mT/A", note="The ring adds field while it is unsaturated; the gain falls as it saturates.")  # fmt: skip
    rep.add_result("Largest field in the iron", t, {"max |B| over the triangles (T)": bmax}, xlabel="t (s)", ylabel="T")
    rep.add_scalar("loss during the ramp, with the ring", out[0]["Qtr"], "J")
    rep.add_scalar("loss during the ramp, without the ring", out0[0]["Qtr"], "J")
    rep.add_scalar("field at the centre at full current, with the ring", float(bz[-1]), "T")
    rep.add_scalar("field at the centre at full current, without the ring", float(bare.bz_axis(out0[1]["x"], 0.0)[0]), "T")
    rep.add_scalar("stored energy with the ring (sheets + iron)", out[1]["Wtot"], "J")
    rep.add_scalar("stored energy without the ring", out0[1]["W"], "J")
    np.savetxt("runs/pancake_in_iron_bore.csv", np.array(hist), header="t_s, I_A, Bz_centre_T, B_iron_max_T", delimiter=",")
    rep.add_data_file("runs/pancake_in_iron_bore.csv", embed=True)
print(f"ramp loss {out[0]['Qtr']:.4f} J with the ring, {out0[0]['Qtr']:.4f} J without; Bz(0,0) {bz[-1]:.5f} T against {bare.bz_axis(out0[1]['x'], 0.0)[0]:.5f} T; "
      f"iron up to {bmax.max():.2f} T; report: {rep.path}")
