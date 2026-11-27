"""A normal zone along one tape: the coupled 3D model against the same laws on a line, and the run time
(the research code's ``val_nzpv_tape.py``; the unit test of ``em3d.quench`` is this case on a coarser mesh).

    python nzp_tape.py [dx=0.25] [ny=4] [dt=2e-5] [t_end=3e-3] [f=0.9] [linear=auto] [feed=electrodes|terminal]

feed=terminal: the strip has open ends and the current is a terminal's (T only, a third of the unknowns);
feed=electrodes: two electrodes at the ends (psi and V on every node as well).

Research code, same case: python val_nzpv_tape.py f=0.9 dx=0.25 ny=4 dt=2e-5 t_end=3e-3 L=60 hot=16
Results: ../PERFORMANCE.md, KNOWN_ISSUES 0.37.0.
"""

import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.em3d.quench import Conduction
from rebco_ai.materials import thermal as HM
from rebco_ai.materials.critical_current import KcConst, KcLinearT
from rebco_ai.materials.sheet import Stabilised
from rebco_ai.thermal import Block, HeatModel

opt = dict(a.split("=", 1) for a in sys.argv[1:])
dx, ny, dt, t_end, f = float(opt.get("dx", 0.25)) * 1e-3, int(opt.get("ny", 4)), float(opt.get("dt", 2e-5)), float(opt.get("t_end", 3e-3)), float(opt.get("f", 0.9))
W, L, T0, TC, IC0, T_CU, T_HA, HOT = 4e-3, 60e-3, 4.2, 92.0, 800.0, 40e-6, 50e-6, 16e-3
I, T_CS = f * IC0, T0 + (1 - f) * (TC - T0)
tape = HM.Layup([(T_CU, HM.Copper(100.0)), (T_HA, HM.Hastelloy())])
law = Stabilised(KcLinearT(KcConst(IC0 / W), T0, TC, floor=1e-6), 25.0, T_CU, 100.0, T0)
hot_spot = lambda x: T0 + (T_CS + 10.0 - T0) * 0.5 * (1 + np.tanh((HOT / 2 - np.abs(x)) / 0.5e-3))
nx, nsteps = round(L / dx), round(t_end / dt)


def front(x, T):
    o = np.argsort(x)
    x, T = x[o], T[o]
    hot = np.flatnonzero(T > T_CS)
    i, j = hot.max(), hot.min()
    return 0.5 * (x[i] + (T[i] - T_CS) / (T[i] - T[i + 1]) * (x[i + 1] - x[i]) - x[j] + (T[j] - T_CS) / (T[j] - T[j - 1]) * (x[j] - x[j - 1]))


def line():
    x = np.linspace(-L / 2, L / 2, nx + 1)
    e = np.column_stack([np.arange(nx), np.arange(1, nx + 1)])
    m = HeatModel(np.column_stack([x, 0 * x, 0 * x]), [Block(e, tape, weight=W * (T_CU + T_HA))])
    lv = np.bincount(e.ravel(), weights=np.repeat(m.blocks[0].vol / 2, 2), minlength=m.N)

    def G(T):
        z = np.zeros_like(T)
        return law.E(np.full_like(T, I / W), law.kc(z, z, T), law.aux(z, z, T))[0] * I / (W * (T_CU + T_HA))

    def qfun(T):
        g = G(T)
        return g * lv, (G(T + 1e-3) - g) / 1e-3 * lv

    T, out = hot_spot(x), []
    for _ in range(nsteps):
        T, _ = m.step(T, dt, qfun=qfun)
        out.append((front(x, T), T.max()))
    return np.array(out)


ref = line()
t0 = time.perf_counter()
terminal = opt.get("feed", "electrodes") == "terminal"
if terminal:  # the strip along y (rect_mesh's convention for its ends), turned so that it lies along x like the other
    sh = rect_mesh(np.linspace(0, W, ny + 1), np.linspace(-L / 2, L / 2, nx + 1), transform=lambda q: np.column_stack([q[:, 1], q[:, 0], q[:, 2]]), open_ends=True)
    m = Model3D(sh, law)
else:
    sh = rect_mesh(np.linspace(-L / 2, L / 2, nx + 1), np.linspace(0, W, ny + 1))
    m = Model3D(sh, law, electrodes=[dict(name="in", sheet_nodes=lambda p: p[:, 0] < -L / 2 + 1e-9), dict(name="out", sheet_nodes=lambda p: p[:, 0] > L / 2 - 1e-9, ground=True)])
m.linear = opt.get("linear", "auto")
th = Conduction.on_model(m, {0: (tape, T_CU + T_HA)}, T0=hot_spot(sh.p[:, 0]), dT_max=1e9)
if terminal:  # the uniform current as the starting state: T linear across the width, the terminal's value I
    x0 = np.concatenate([spla.lsqr(m.Q[:, : m.N], I * sh.p[:, 1] / W - m.Q[:, m.N :] @ np.array([I]), atol=1e-14, btol=1e-14)[0], [I]])
    feed = dict(currents=lambda t: np.array([I]))
else:  # K = grad psi
    psi = I / W * sh.p[:, 0]
    x0 = spla.lsqr(m.Ppsi, psi - psi[np.argmin(np.abs(m.Ppsi).sum(axis=1))], atol=1e-14, btol=1e-14)[0]
    feed = dict(electrode_currents=lambda t: np.array([I]))
mid = np.abs(sh.p[:, 1] - W / 2) < 1e-12
got = []
t1 = time.perf_counter()
r = m.run(None, nsteps * dt, dt_max=dt, x0=x0, thermal=th, record=[nsteps * dt], scheme="euler", **feed,
          callback=lambda model, x, t: got.append((front(sh.p[mid, 0], model.thermal.Tn[mid]), model.thermal.Tn.max())))[-1]  # fmt: skip
got = np.array(got)
t = dt * np.arange(1, nsteps + 1)
sel = (ref[:, 0] > 0.75 * HOT) & (ref[:, 0] < 0.45 * L)
v_ref, v = np.polyfit(t[sel], ref[sel, 0], 1)[0], np.polyfit(t[sel], got[sel, 0], 1)[0]
print(f"{sh.Ne} triangles, {m.N} unknowns ({m.nT} T, {m.npsi} psi, {m.nV} V); set-up {t1 - t0:.1f} s, run {time.perf_counter() - t1:.1f} s: {m.nsteps} steps, "
      f"{m.stats['newton']} Newton, {m.stats['factorisations']} factorisations, {m.stats['gmres']} GMRES, {m.stats['thermal_iterations']} coupling passes")  # fmt: skip
print(f"front speed {v:.4f} m/s, on the line {v_ref:.4f} ({v / v_ref - 1:+.1e}); front at the end {got[-1, 0] * 1e3:.3f} mm, largest difference "
      f"{np.max(np.abs(got[:, 0] - ref[:, 0])) * 1e6:.1f} um; peak temperature within {np.max(np.abs(got[:, 1] - ref[:, 1])) * 1e3:.1f} mK; "
      f"heat source / loss book - 1 = {th.energy['source'] / r['Q'] - 1:.1e}, stored / source - 1 = {th.energy['stored'] / th.energy['source'] - 1:.1e}")  # fmt: skip
