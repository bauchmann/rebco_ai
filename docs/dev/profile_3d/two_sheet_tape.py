"""A straight tape whose stabiliser is separated from the REBCO by a resistive layer, quenching with the supply
held: does a normal zone run, and how fast against the layer's resistance (docs/dev/QUENCH_YARDSTICK.md, the
moving-front case; the owner's construction of 2026-12-08). Generic numbers, no conductor of anyone's.

    python two_sheet_tape.py [rho=1e-9] [I=300] [L=0.2] [ny=200] [nx=2] [t_end=0.5] [energy=0.3] [dt=2e-3]
                             [t_cu=40e-6] [t_ag=3e-6] [T0=20] [compress=0|1] [fit=0.02,0.08] [out=two_sheet_tape.csv]

Two sheets 4 mm wide, one above the other: the REBCO with ``t_ag`` of copper-like metal that stays with it (a
power law, critical current 400 A at T0, linear to zero at 85 K, in parallel with that metal; it also carries the
50 um of Hastelloy thermally), and ``t_cu`` of copper (RRR 50). Between them a contact of ``rho`` ohm m^2 that is
also the only thermal link (1 um of stainless steel). Both sheets are fed over their first and last 10 mm
through soldered terminals. The current is ramped in 50 ms, a heater puts ``energy`` into 10 mm of the REBCO
sheet in the middle within 5 ms, and the run goes on to ``t_end`` or 300 K.
Written per step: t, terminal voltage, hottest temperature, the two ends of the stretch of the REBCO sheet above
half-way to the critical temperature. At the end: the front's speed from a line through its position against
time between 20 and 80 mm from the heater.
"""

import os
import sys
import time

import numpy as np

from rebco_ai.em3d import Model3D, join_meshes, rect_mesh
from rebco_ai.em3d.quench import Conduction
from rebco_ai.materials import thermal as HM
from rebco_ai.materials.critical_current import KcConst, KcLinearT
from rebco_ai.materials.sheet import OhmicT, Stabilised

opt = dict(a.split("=", 1) for a in sys.argv[1:])
rho, I0, L = float(opt.get("rho", 1e-9)), float(opt.get("I", 300.0)), float(opt.get("L", 0.2))
ny, nx, t_end, energy, dt = int(opt.get("ny", 200)), int(opt.get("nx", 2)), float(opt.get("t_end", 0.5)), float(opt.get("energy", 0.3)), float(opt.get("dt", 2e-3))
t_cu, t_ag, T0 = float(opt.get("t_cu", 40e-6)), float(opt.get("t_ag", 3e-6)), float(opt.get("T0", 20.0))
W, Le, IC, TC, RRR, GAP, T_RAMP, T_HEAT, L_HEAT = 4e-3, 10e-3, 400.0, 85.0, 50.0, 20e-6, 0.05, 5e-3, 10e-3
T_FRONT = 0.5 * (T0 + TC)

xe, ye = np.linspace(0.0, W, nx + 1), np.linspace(0.0, L, ny + 1)
lift = lambda p: p + np.array([0.0, 0.0, GAP])
mesh = join_meshes([rect_mesh(xe, ye), rect_mesh(xe, ye, transform=lift)], regions="part")
laws = {0: Stabilised(KcLinearT(KcConst(IC / W), T0, TC), 25.0, t_ag, RRR, T0), 1: OhmicT.copper(t_cu, RRR, T0)}
ends = lambda c: c[:, 1] < Le
far = lambda c: c[:, 1] > L - Le
model = Model3D(mesh, laws, contacts=[dict(regions=(0, 1), rho=rho)],
                electrodes=[dict(name="in", sheet_triangles=ends, rho=1e-10), dict(name="out", sheet_triangles=far, rho=1e-10, ground=True)],
                **({"compress": {}} if int(opt.get("compress", 0)) else {}))  # fmt: skip
rebco = HM.Layup([(t_ag, HM.Copper(RRR)), (50e-6, HM.Hastelloy())])
th = Conduction.on_model(model, {0: (rebco, t_ag + 50e-6), 1: (HM.Copper(RRR), t_cu)}, T0=T0, contacts={0: dict(layer=(1e-6, HM.SS316()), gap=1.5 * GAP, name="REBCO to stabiliser")},
                         dT_max=float(opt.get("dT", 3.0)), T_stop=300.0)  # fmt: skip
m = model.mesh
heater = np.nonzero((m.region == 0) & (np.abs(m.cent[:, 1] - 0.5 * L) < 0.5 * L_HEAT))[0]
load = np.zeros(th.heat.N)
a = m.area[heater]
np.add.at(load, th.node_of[m.t[heater]].ravel(), np.repeat(a / (3.0 * a.sum()), 3))
t_on = T_RAMP + 0.05


def F_heater(t0, t1):
    on = max(0.0, min(t1, t_on + T_HEAT) - max(t0, t_on))
    return load * (energy / T_HEAT) * on / max(t1 - t0, 1e-300)


th.F_extra = F_heater
print(f"{m.Ne} triangles, {model.N} unknowns, {th.heat.N} heat nodes; interface {rho:g} ohm m^2, transfer length {np.sqrt(rho / (3.4e-10 / t_cu)) * 1e3:.1f} mm at 20 K "
      f"against elements of {L / ny * 1e3:.2f} mm; I = {I0:g} A of {IC:g}", flush=True)  # fmt: skip
csv = open(opt.get("out", os.path.join(os.environ.get("REBCO_OUT", "."), "two_sheet_tape.csv")), "w")  # noqa: SIM115
csv.write(f"# two_sheet_tape rho {rho:g} I {I0:g} L {L:g} ny {ny} nx {nx} t_cu {t_cu:g} t_ag {t_ag:g} T0 {T0:g} energy {energy:g}\n# t,V,Tmax,front_lo,front_hi\n")
r0 = m.region == 0
y0 = m.cent[r0, 1] - 0.5 * L
t1 = time.perf_counter()
rows = []


def follow(mod, x, t):
    T = mod.thermal.T_elem[: m.Ne]
    hot = T[r0] > T_FRONT
    V = float(x[mod.driven[0]["index"]]) if mod.driven else 0.0
    row = (t, V, float(T.max()), float(y0[hot].min()) if hot.any() else np.nan, float(y0[hot].max()) if hot.any() else np.nan)
    rows.append(row)
    csv.write(",".join(f"{v:.9g}" for v in row) + "\n")
    csv.flush()


supply = lambda t: np.array([I0 * min(t / T_RAMP, 1.0)])
model.run(None, t_end, breakpoints=[T_RAMP, t_on, t_on + T_HEAT], dt_max=dt, electrode_currents=supply, thermal=th, callback=follow)
csv.close()
R = np.array(rows)
f0, f1 = (float(v) for v in opt.get("fit", "0.02,0.08").split(","))
sel = np.isfinite(R[:, 4]) & (R[:, 4] > f0) & (R[:, 4] < f1)
v = float(np.polyfit(R[sel, 0], R[sel, 4], 1)[0]) if sel.sum() >= 3 else float("nan")
print(f"run {time.perf_counter() - t1:.0f} s, {model.nsteps} steps ({model.nrej} redone); ends at {R[-1, 0]:.4f} s with Tmax {R[-1, 2]:.1f} K, V {R[-1, 1] * 1e3:.1f} mV, "
      f"zone {R[-1, 3] * 1e3:.1f} .. {R[-1, 4] * 1e3:.1f} mm; front speed between {f0 * 1e3:.0f} and {f1 * 1e3:.0f} mm: {v:.3f} m/s ({int(sel.sum())} points); Tmax at the end of that stretch: "
      f"{R[sel, 2][-1] if sel.any() else float('nan'):.0f} K; contact loss book {model.last.get('Qctr', float('nan')):.3f} J, sheets {model.last.get('Qtr', float('nan')):.3f} J")  # fmt: skip
