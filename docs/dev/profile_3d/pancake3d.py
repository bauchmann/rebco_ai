"""The FiQuS Pancake3D benchmark (``benchmarks.pancake3d``): the no-insulation double pancake charged to 130 A,
with heat, against FiQuS's own results.

    python pancake3d.py [n_az=30] [n_z=4] [turns=40] [defect=0] [t_end=60] [dt=0.5] [nf=2] [pcf=0.5]
                        [out=pancake3d.csv] [report=pancake3d.html] [kcn=0|1] [kctol=1e-5] [notch=0] [tubes=0] [rule=classic]
                        [pc=hlu] [pc_tol=1e-3] [pc_leaf=128] [cuts=turns] [tol=1e-7: the far field's H-matrix tolerance]
                        [far=mlfmm nexp=6 prec=fp32 device=gpu: RAT's MLFMM, a prototype, through with_rat.py]

n_az, n_z: elements per turn and across the tape (FiQuS: 60 and 8). defect: length in turns of the stretch
without critical current from turn 10 of the first pancake, acting from the start as in FiQuS's run (0: the
ramp, FiQuS job 655; 0.4 with t_end=100: job 654). dt: largest step (s). nf: near-field radius in element
sizes, for the operator and for the field in Kc (4 is the package's default and does not fit in 24 GB at 40
turns; 2 changes the stored energy by 0.12 % on 20 turns). pcf: the near field of the preconditioner.
Every step is appended to ``out`` as it is made. Results: ../PERFORMANCE.md, KNOWN_ISSUES 0.40.0.
"""

import os
import resource
import sys
import time

from rebco_ai.benchmarks import pancake3d as P3
from rebco_ai.report import RunReport

opt = dict(a.split("=", 1) for a in sys.argv[1:])
n_az, n_z, turns, defect = int(opt.get("n_az", 30)), int(opt.get("n_z", 4)), int(opt.get("turns", 40)), float(opt.get("defect", 0.0))
t_end, dt, nf, pcf = float(opt.get("t_end", 60.0)), float(opt.get("dt", 0.5)), float(opt.get("nf", 2.0)), float(opt.get("pcf", 0.5))
t0 = time.perf_counter()
notch, tubes = float(opt.get("notch", 0.0)), bool(int(opt.get("tubes", 0)))  # notch=0.016667 (1/60 turn) and tubes=1: FiQuS's terminals
pc = dict(pc=opt["pc"], **{k: (float if k == "pc_tol" else int)(opt[k]) for k in ("pc_tol", "pc_leaf") if k in opt}) if "pc" in opt else {}  # pc=hlu: linalg.hodlr
model, info = P3.build(n_az=n_az, n_z=n_z, turns=turns, defect=defect, notch=notch, compress=dict(pc_factor=pcf, **pc, **({"tol": float(opt["tol"])} if "tol" in opt else {}), **({"far": opt["far"], "far_options": dict(num_exp=int(opt.get("nexp", 6)), prec=opt.get("prec", "fp32"), device=opt.get("device", "gpu"))} if opt.get("far") == "mlfmm" else {})), near_factor=nf, field=dict(near_factor=nf),
                       pair_rule=opt.get("rule", "classic"))  # rule=extruded: kernels.needles for the pairs that share a vertex
model.krylov_compressed["ordering"] = "symmetric"
if opt.get("cuts") == "turns":  # pc=hlu bisecting by pancake and turn number instead of by planes in space
    import numpy as np

    m_ = model.mesh
    u = info["pancake"] * (2.0 * turns) + info["s_tri"]
    cnt = np.bincount(m_.t.ravel(), minlength=m_.N)
    model.pc_coords = np.bincount(m_.t.ravel(), weights=np.repeat(u, 3), minlength=m_.N) / np.maximum(cnt, 1)
if "kcn" in opt:  # Kc inside the Newton iteration (1) or by passes (0); default: the model's
    model.kc_in_newton = bool(int(opt["kcn"]))
    model.kc_newton_tol = float(opt.get("kctol", model.kc_newton_tol))
th = P3.heat(model, info, dT_max=1.0)
print(f"{model.mesh.Ne} triangles, {model.N} unknowns ({model.nT} T, {model.npsi} psi, {model.nV} V), {th.heat.N} heat nodes; operator "
      f"{model.cop.megabytes():.0f} MB; set-up {time.perf_counter() - t0:.1f} s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6):.1f} GB", flush=True)  # fmt: skip

outdir = os.environ.get("REBCO_OUT", ".")  # a cluster job's outputs come back from there
csv = open(opt.get("out", os.path.join(outdir, "pancake3d.csv")), "w")  # noqa: SIM115  (written to through the run, closed after it)
csv.write(f"# benchmarks.pancake3d, {n_az} x {n_z} per turn, {turns} turns, defect {defect:g} turn, dt_max {dt:g} s, near field {nf:g}\n# t,I,V,Bz0,W,T_probe,Tmax,newton,gmres\n")
t1 = time.perf_counter()
nlog = [0]


def follow(m, x, t):
    Te = m.thermal.T_elem
    V = 0.0 if not m.driven else x[m.driven[0]["index"]]
    row = (t, P3.supply(t), V, float(m.field_at(x, info["centre"])[0, 2]), m.energy(x), float(Te[info["probe"]].mean()), float(Te.max()), m.stats["newton"], m.stats["gmres"])
    csv.write(",".join(f"{v:.9g}" for v in row) + "\n")
    csv.flush()
    nlog[0] += 1
    if nlog[0] % 20 == 0:
        print(f"  t = {t:7.3f} s  I = {row[1]:6.2f} A  V = {V * 1e3:7.4f} mV  Bz0 = {row[3] * 1e3:8.2f} mT  T = {row[5]:.3f} / {row[6]:.3f} K  "
              f"{m.stats['newton']} Newton, {m.stats['gmres']} GMRES, {m.stats['factorisations']} factorisations, {time.perf_counter() - t1:.0f} s", flush=True)  # fmt: skip


ref = P3.FIQUS_DEFECT if defect > 0 else P3.FIQUS_RAMP
times = [t for t in ref["t"] if t <= t_end + 1e-9]
with RunReport("pancake3d", purpose="FiQuS Pancake3D benchmark: no-insulation double pancake, charge to 130 A with heat", path=opt.get("report", os.path.join(outdir, "pancake3d.html"))) as rep:
    out = model.run(None, t_end, breakpoints=[t for t, _ in P3.SUPPLY[1:-1] if t < t_end], record=times, dt_max=dt, electrode_currents=P3.currents,
                    thermal=th, callback=follow, report=rep)  # fmt: skip
    for r in out:
        for k, v in P3.observables(model, info, r, tubes=tubes).items():
            if k != "t":
                rep.add_scalar(f"[benchmark] {k} at {r['t']:g} s", v, dict(Bz0="T", V="V", W="J").get(k, "K"))
csv.close()
wall = time.perf_counter() - t1
print(f"run {wall:.0f} s: {model.nsteps} steps, {model.nrej} redone, {model.stats['newton']} Newton, {model.stats['gmres']} GMRES ({model.stats['gmres_failures']} failed), "
      f"{model.stats['factorisations']} factorisations, {model.stats.get('thermal_iterations', 0)} coupling passes; peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6):.1f} GB")  # fmt: skip
if getattr(model, "_hodlr", None) is not None:  # pc=hlu: ranks, memory and times of the compression and of the last factorisation
    print("   ", model._hodlr.info(), model._slu[0].info(), f"factorising {model.stats['hlu_factor_s']:.1f} s")
print(f"{'t (s)':>6} | {'Bz0 (mT) FiQuS / here':>26} | {'V (mV)':>22} | {'W (J)':>24} | {'T turn 10.2 (K)':>18} | {'T max (K)':>18}")
for r in out:
    o = P3.observables(model, info, r, tubes=tubes)
    i = ref["t"].index(min(ref["t"], key=lambda t: abs(t - r["t"])))
    d = lambda a, b: f"{(b / a - 1) * 100:+.1f} %" if abs(a) > 1e-12 else ""
    print(f"{r['t']:6.1f} | {ref['Bz0'][i] * 1e3:8.2f} / {o['Bz0'] * 1e3:8.2f} {d(ref['Bz0'][i], o['Bz0']):>7} | {ref['V'][i] * 1e3:6.3f} / {o['V'] * 1e3:6.3f} {d(ref['V'][i], o['V']):>7} | "
          f"{ref['W'][i]:7.4f} / {o['W']:7.4f} {d(ref['W'][i], o['W']):>7} | {ref['T_probe'][i]:6.3f} / {o['T_probe']:6.3f} | {ref['Tmax'][i]:6.3f} / {o['Tmax']:6.3f}")  # fmt: skip
r, E = out[-1], th.energy
loss = r["Qtr"] + r["Qctr"]
print(f"loss: sheets {r['Qtr']:.4g} J, contacts and terminals {r['Qctr']:.4g} J (terminals' layers now {sum(r['electrode_power'].values()):.4g} W); supply {r['Wsrctr']:.4g} J, "
      f"balance {(r['Wsrctr'] - r['W'] - loss) / r['Wsrctr']:.1e}; heat source {E['source']:.4g} J, stored {E['stored']:.4g} J, into the cold ends {-E['dirichlet']:.4g} J")  # fmt: skip
