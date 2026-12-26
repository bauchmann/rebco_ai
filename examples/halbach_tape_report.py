"""A tape in the bore of a permanent-magnet Halbach ring, with its run report: the magnets as regions of the
finite-element mesh, the tape's critical current in their field, a current ramp.

    python examples/halbach_tape_report.py       # writes runs/halbach_tape.html, about 10 s

Sixteen segments, inner radius 20 mm, outer radius 30 mm, each magnetised uniformly in the direction 2 theta
of its centre (remanence 1.1 T, recoil permeability 1.05: illustrative numbers, not a grade). The bore field
of the ideal ring is Br ln(Ro / Ri) sin(2 pi / 16) / (2 pi / 16) = 0.435 T for mu_r = 1. A 4 mm tape lies at
the centre, its face perpendicular to the field, and is ramped to 80 % of its critical current in that field.
The magnets are static: the tape starts without screening currents, as if cooled in the field.
A generic geometry for showing permanent magnets, not a model of a particular magnet.
"""

import numpy as np

from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.iron import Iron, IronMesh, PermanentMagnet, disc_mesh
from rebco_ai.materials.critical_current import KcKim
from rebco_ai.post.report import RunReport

p = dict(segments=16, r_inner=20e-3, r_outer=30e-3, Br=1.1, mu_r=1.05, tape_width=4e-3, ne=40, grade=0.7, n=30.0, t_ramp=10.0, t_hold=10.0,
         rings=5, elements_around=96)  # fmt: skip

ring = disc_mesh(p["r_outer"], nr=p["rings"], nt=p["elements_around"], R_in=p["r_inner"])
cen = ring.p[ring.tri].mean(axis=1)
M = p["segments"]
seg = np.floor((np.arctan2(cen[:, 1], cen[:, 0]) % (2 * np.pi)) / (2 * np.pi / M)).astype(int)
ang = 2.0 * (np.arange(M) + 0.5) * 2 * np.pi / M  # the easy axis of segment k: twice the angle of its centre
magnets = {k: PermanentMagnet((p["Br"] * np.cos(ang[k]), p["Br"] * np.sin(ang[k])), mu_r=p["mu_r"], source="illustrative values", name=f"segment {k + 1}")
           for k in range(M)}  # fmt: skip
iron = Iron(IronMesh(ring.p, ring.tri, ring.iface, [], region=seg), magnets)

law = PowerLaw(KcKim(), n=p["n"])  # the Kim law of the PSI benchmark
tape = Sheet((0.0, -0.5 * p["tape_width"]), (0.0, 0.5 * p["tape_width"]), law, group=0, ne=p["ne"], grade=p["grade"], tag="tape")
model = Model2D([tape], [dict(circuit=0, weight=1.0)], iron=iron)

st0 = model.iron_state(np.zeros(model.N))
bx, by = iron.B_sheets(st0)
model.update_kc(np.zeros(model.N), 0.0, st0)
Ic = float(np.sum(model.kc * model.h))  # in the magnets' field, before any current flows
p["I_max"] = 0.8 * Ic
current = lambda t: np.array([p["I_max"] * min(t / p["t_ramp"], 1.0)])
t_end = p["t_ramp"] + p["t_hold"]

with RunReport("halbach_tape", purpose="a tape in the bore of a 16-segment permanent-magnet Halbach ring: critical current in the magnets' field, a current ramp",
               path="runs/halbach_tape.html") as rep:  # fmt: skip
    rep.add_inputs(p, group="Halbach ring and tape")
    out = model.run(current, t_end, breakpoints=[p["t_ramp"]], record=[0.5 * p["t_ramp"], p["t_ramp"], t_end], dt_max=0.25,
                    dt_plateau=(0.02, 1.3), scheme="bdf2", report=rep)  # fmt: skip
    wp = iron.magnet_working_point(model.iron.state)
    rep.add_scalar("field at the tape from the magnets alone, mean of |B|", float(np.hypot(bx, by).mean()), "T")
    rep.add_scalar("ideal ring with mu_r = 1: Br ln(Ro/Ri) sin(2 pi/M) / (2 pi/M)",
                   p["Br"] * np.log(p["r_outer"] / p["r_inner"]) * np.sin(2 * np.pi / M) / (2 * np.pi / M), "T")  # fmt: skip
    rep.add_scalar("critical current of the tape in that field", Ic, "A")
    rep.add_scalar("loss of ramp and hold", out[-1]["Qtr"], "J/m")
    rep.add_result("Where the magnets work: mu0 H along the magnetisation, lowest value per segment", np.arange(1, M + 1),
                   {"mu0 H (T)": [wp[k]["mu0_H_parallel_T"][0] for k in range(M)]}, xlabel="segment", ylabel="T",
                   note="Compare with the knee field of the grade at its temperature: below the knee a magnet demagnetises, which this model does not follow.")  # fmt: skip
print(f"field at the tape {np.hypot(bx, by).mean():.4f} T; Ic there {Ic:.0f} A; ramp to {p['I_max']:.0f} A: loss {out[-1]['Qtr']:.4g} J/m; "
      f"lowest mu0 H in a magnet {min(v['mu0_H_parallel_T'][0] for v in wp.values()):.3f} T; report: {rep.path}")
