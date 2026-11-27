"""A REBCO tape soldered at its end on a copper block, quenched by a heater on its free length: the target case
of the 3D port (currents, contact, volume conductor and heat conduction in one run).

    python quench_block.py [h=0.25] [hb=1.5] [f=0.8] [P=5] [t_end=0.06] [dt=1] [dTmax=2] [scheme=bdf2] [nw=1]
                           [conductor=linear|superox] [I=...] [report=quench_block.html]

h: element size on the tape (mm). hb: in the block (mm). f: current as a fraction of Ic at 4.2 K. P: heater
power (W). dt: largest step (ms). dTmax: a step that moves a node by more than twice this (K) is redone
shorter. nw: element size across the tape's width (mm).
The defaults are what the convergence study of 0.41.0 found sufficient for 1 %: only the mesh along the tape
matters (second order), and the scheme (implicit Euler is 4 % early at the same step control).

Tape: 4 mm wide, 40 um of copper (RRR 100) and 50 um of Hastelloy, Ic 800 A at 4.2 K falling linearly to zero
at 92 K, n = 25; 30 mm free, 20 mm on the block. Block: copper RRR 100, 8 x 30 x 3 mm, its far end the
grounded terminal, its bottom held at 4.2 K. Solder: 5e-12 ohm m^2, 1e5 W/(m^2 K). The current is ramped up in
10 ms; from 12 to 14 ms a heater puts P into the tape 15 mm from the block. The run ends at 200 K.

conductor=linear (the default) is that textbook tape: no field dependence, Ic linear in T. conductor=superox is
a measured one: Kc(B, angle, T) of the fit to the Robinson Research Institute's SuperOx data (``materials.
senatore.superox``) between 20 and 90 K, in the field of the tape's and the block's own currents, everything
starting from and cooled at 20 K, the current I (default 1000 A; the fit gives about 2300 A for 4 mm at 20 K
in 0.1 T) in place of f.
Results: ../PERFORMANCE.md, KNOWN_ISSUES 0.37.0 and 0.40.0.
"""

import sys
import time

import numpy as np

from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.quench import Conduction
from rebco_ai.em3d.volume import TetMesh, box_tets
from rebco_ai.materials import thermal as HM
from rebco_ai.materials.copper import rho_cu
from rebco_ai.materials.critical_current import KcConst, KcLinearT
from rebco_ai.materials.sheet import Stabilised
from rebco_ai.report import RunReport

opt = dict(a.split("=", 1) for a in sys.argv[1:])
h, hb, f, t_end = float(opt.get("h", 0.25)) * 1e-3, float(opt.get("hb", 1.5)) * 1e-3, float(opt.get("f", 0.8)), float(opt.get("t_end", 0.06))
P_HEAT = float(opt.get("P", 5.0))
DT, DTMAX, SCHEME = float(opt.get("dt", 1.0)) * 1e-3, float(opt.get("dTmax", 2.0)), opt.get("scheme", "bdf2")
HW = float(opt.get("nw", 1.0)) * 1e-3
TIMES = [t for t in (16e-3, 18e-3, 20e-3, 22e-3) if t < t_end]
W, FREE, LO, WB, LB, HB, GAP = 4e-3, 30e-3, 20e-3, 8e-3, 30e-3, 3e-3, 50e-6
T0, TC, IC0, T_CU, T_HA, RRR, RHO_C, H_C = 4.2, 92.0, 800.0, 40e-6, 50e-6, 100.0, 5e-12, 1e5
I0 = f * IC0
MEASURED = opt.get("conductor", "linear") == "superox"
if MEASURED:
    T0, I0 = 20.0, float(opt.get("I", 1000.0))
edges = lambda a, b, d: np.linspace(a, b, max(2, round((b - a) / d)) + 1)

t0 = time.perf_counter()
tape = rect_mesh(edges(-W / 2, W / 2, HW), edges(-FREE, LO, h), transform=lambda p: p + np.array([0.0, 0.0, GAP]))
block = TetMesh(*box_tets(edges(-WB / 2, WB / 2, hb), edges(0.0, LB, hb), edges(-HB, 0.0, hb)), rho_cu(T0, RRR))
if MEASURED:
    from rebco_ai.materials import senatore
    from rebco_ai.materials.critical_current import KcOfT
    from rebco_ai.materials.sheet import KcFromFit

    class Floored(KcOfT):
        """The fit is zero from 90 K on, and a power law divides by Kc: held at 1e-6 of its value at 20 K."""

        def __call__(self, Bt, Bn, T=None):
            return np.maximum(super().__call__(Bt, Bn, T), self.floor)

    kc_T = Floored({T_: KcFromFit(senatore.superox(T_)) for T_ in (20.0, 30.0, 40.0, 50.0, 65.0, 77.5, 85.0, 88.0, 90.0)}, T0=T0)
    kc_T.floor = 0.0
    kc_T.floor = 1e-6 * float(kc_T(np.zeros(1), np.full(1, 0.1), np.full(1, T0))[0])
    law = Stabilised(kc_T, 25.0, T_CU, RRR, T0)
else:
    law = Stabilised(KcLinearT(KcConst(IC0 / W), T0, TC, floor=1e-6), 25.0, T_CU, RRR, T0)
model = Model3D(tape, law, volume=block, contacts=[dict(regions=(0, "volume"), rho=RHO_C, gap=2 * GAP)], compress={},
                electrodes=[dict(name="lead", sheet_nodes=lambda p: p[:, 1] < -FREE + 1e-9),
                            dict(name="ground", volume_nodes=lambda p: p[:, 1] > LB - 1e-9, ground=True)])  # fmt: skip
layup = HM.Layup([(T_CU, HM.Copper(RRR)), (T_HA, HM.Hastelloy())])
heater = (np.abs(tape.p[:, 1] + 15e-3) < 2e-3).astype(float)
heater *= P_HEAT / heater.sum()
bottom = tape.N + np.nonzero(block.p[:, 2] < -HB + 1e-9)[0]


def F_extra(ta, tb):
    F = np.zeros(th.heat.N)
    F[: tape.N] = heater * max(0.0, min(tb, 14e-3) - max(ta, 12e-3)) / (tb - ta)
    return F


th = Conduction.on_model(model, {0: (layup, T_CU + T_HA)}, volume=HM.Copper(RRR), T0=T0, contacts={0: dict(h=H_C)},
                         rho_volume=lambda T: rho_cu(T, RRR), fixed=bottom, T_fixed=T0, F_extra=F_extra, T_stop=200.0, dT_max=DTMAX)  # fmt: skip
print(f"{tape.Ne} triangles, {block.Nt} tetrahedra, {model.N} unknowns ({model.nT} T, {model.npsi} psi, {model.nV} V, {model.nvol} volume), "
      f"{th.heat.N} heat nodes, set-up {time.perf_counter() - t0:.1f} s", flush=True)  # fmt: skip

log = []


def follow(m, x, t):
    Te = m.thermal.T_elem
    log.append((t, Te[: tape.Ne].max(), Te[tape.Ne :].max(), x[m.driven[0]["index"]]))
    if len(log) % 20 == 0:
        print(f"  t = {t * 1e3:7.3f} ms  tape {log[-1][1]:7.2f} K  block {log[-1][2]:6.3f} K  U = {log[-1][3] * 1e3:9.4f} mV  "
              f"{m.stats['newton']} Newton, {m.stats['gmres']} GMRES, {time.perf_counter() - t1:.0f} s", flush=True)  # fmt: skip


t1 = time.perf_counter()
with RunReport("quench_block", purpose="a REBCO tape soldered on a copper block, quenched by a heater", path=opt.get("report", "quench_block.html")) as rep:
    out = model.run(None, t_end, breakpoints=[10e-3, 12e-3, 14e-3], dt_max=DT, dt_corner=1e-4, record=[10e-3, 12e-3, *TIMES, t_end],
                    electrode_currents=lambda t: np.array([I0 * min(t / 10e-3, 1.0)]), thermal=th, callback=follow, report=rep, scheme=SCHEME)  # fmt: skip
for r in out:
    if any(abs(r["t"] - t_) < 1e-9 for t_ in TIMES):
        print(f"at {r['t'] * 1e3:.0f} ms: tape {r['temperature'].max():7.2f} K, U = {r['electrode_potential']['lead'] * 1e3:8.3f} mV, loss in the tape "
              f"{(r['Qtr'] if SCHEME == 'bdf2' else r['Q']):.4f} J, block {r['temperature_volume'].max():.3f} K")  # fmt: skip
r, E = out[-1], th.energy
wall = time.perf_counter() - t1
book = (lambda k: r[k + "tr"]) if SCHEME == "bdf2" else (lambda k: r[k])
loss = book("Q") + book("Qc") + book("Qv")
print(f"ended at {r['t'] * 1e3:.3f} ms ({model.stopped['reason'] if model.stopped else 't_end'}): {model.nsteps} steps, {model.nrej} redone, "
      f"{model.stats['newton']} Newton, {model.stats['gmres']} GMRES ({model.stats['gmres_failures']} failed), {model.stats.get('thermal_iterations', 0)} coupling passes "
      f"({model.stats.get('thermal_unconverged', 0)} steps not converged), {wall:.1f} s")  # fmt: skip
print(f"tape {r['temperature'].max():.1f} K, block {r['temperature_volume'].max():.3f} K, U = {r['electrode_potential']['lead'] * 1e3:.3f} mV, "
      f"current through the contact {r['contact_net_current'][0]:.2f} A")  # fmt: skip
print(f"loss: tape {book('Q'):.4g} J, contact {book('Qc'):.4g} J, block {book('Qv'):.4g} J; heat source {E['source']:.4g} J (loss + heater "
      f"{loss + 2e-3 * P_HEAT:.4g}), stored {E['stored']:.4g} J, into the cold bottom {-E['dirichlet']:.4g} J, "
      f"balance {(E['source'] + E['dirichlet'] - E['stored']) / E['source']:.1e}")  # fmt: skip
