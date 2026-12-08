"""Regenerate materials_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private).

    python make_materials_reference.py /path/to/old/rebco_ai NAME

NAME is the old code's module with the law of variable n (Kc and n per sheet element from the Robinson fit).

The JSON holds inputs and the old code's outputs, so the tests need neither the old code nor this script.
It was generated at old-code commit 291f50c on 2026-11-25 (macOS arm64, numpy 2.5, scipy 1.18).
"""
import importlib
import json
import os
import sys

import numpy as np

OLD = sys.argv[1]
sys.path.insert(0, OLD)
sys.path.insert(0, os.path.join(OLD, "striation"))

import cu_props
import heatmat
import jc_fit
import rebco_thermal
from sc2d import materials as M

jcn = importlib.import_module(sys.argv[2])

L = lambda a: np.asarray(a, float).tolist()
ref = {}

# ---------------------------------------------------------------- field grid for the Kc models
bt, bn = np.meshgrid([-12.0, -1.5, -0.02, 0.0, 1e-3, 0.3, 4.0, 19.0], [-8.0, -0.4, 0.0, 2e-3, 0.7, 6.0, 15.0])
Bt, Bn = bt.ravel(), bn.ravel()
ref["field"] = dict(Bt=L(Bt), Bn=L(Bn))
ref["KcConst"] = L(M.KcConst(1.234e5)(Bt, Bn))
ref["KcKim"] = L(M.KcKim()(Bt, Bn))
ref["KcKim_cp"] = L(M.KcKim(Jc0=2.75e11, layers=3.0)(Bt, Bn))
ref["KcFleiter_20"] = L(M.KcFleiter(T=20.0)(Bt, Bn))
ref["KcFleiter_4p5_nocap"] = L(M.KcFleiter(T=4.5, cap=False, Beps=0.1, layers=15.0)(Bt, Bn))
ref["KcFleiter_77"] = L(M.KcFleiter(T=77.0, delta=1.35e-6)(Bt, Bn))

rng = np.random.default_rng(20261125)
tB = np.array([0.0, 0.1, 0.5, 1.0, 3.0, 8.0])
tth = np.arange(0.0, 91.0, 5.0)
tab = 1e5 * (1.0 + rng.random((len(tB), len(tth)))) / (1.0 + tB[:, None])
ref["KcTable"] = dict(B=L(tB), th=L(tth), tab=L(tab), out=L(M.KcTable(tB, tth, tab, layers=8.0, s_T=1.7)(Bt, Bn)))

# ---------------------------------------------------------------- sheet laws
K = np.array([-4.1e5, -1.0e5, -9.9e4, -1e3, 0.0, 1e-6, 5e4, 1.0e5, 1.01e5, 2.9e5, 3.1e5, 1e6])
kc = np.full(K.shape, 1.0e5)
kc[::3] = 0.7e5
ref["sheet"] = dict(K=L(K), kc=L(kc))
for name, law in [("PowerLaw_30", M.PowerLaw(M.KcConst(1e5), n=30.0)), ("PowerLaw_5", M.PowerLaw(M.KcConst(1e5), n=5.0)),
                  ("PowerLaw_100", M.PowerLaw(M.KcConst(1e5), n=100.0)), ("PowerLaw_xmax", M.PowerLaw(M.KcConst(1e5), n=25.0, xmax=1.5)),
                  ("PowerLawCu", M.PowerLawCu(M.KcConst(1e5), n=30.0, g_cu=2.0e9)), ("Ohmic", M.Ohmic(3.3e-5))]:
    E, dE = law.E(K, kc)
    ref[name] = dict(E=L(E), dE=L(dE), xmax=getattr(law, "xmax", None))
aux = np.linspace(1e8, 5e9, len(K))
E, dE = M.PowerLawCu(M.KcConst(1e5), n=30.0).E(K, kc, aux)
ref["PowerLawCu_aux"] = dict(aux=L(aux), E=L(E), dE=L(dE))

# ---------------------------------------------------------------- Robinson fit (dataset 13708690)
B = np.array([0.0, 0.01, 0.2, 1.0, 3.0, 7.9, 8.0, 8.5, 12.0, 20.0])
ths = np.array([-90.0, -77.0, -30.0, -3.0, 0.0, 2.0, 15.0, 45.0, 88.0, 90.0])   # angle with the tape SURFACE
thn = np.array([0.0, 1.0, 30.0, 60.0, 85.0, 89.0, 90.0, 120.0, 179.0, 250.0])   # angle from the NORMAL
BB, TS = [a.ravel() for a in np.meshgrid(B, ths)]
_, TN = [a.ravel() for a in np.meshgrid(B, thn)]
ref["robinson_grid"] = dict(B=L(BB), th_surf=L(TS), th_norm=L(TN))
ref["robinson"] = {}
for T in (4.5, 10.0, 15.0, 17.3, 20.0, 42.0, 77.5, 85.0, 90.0):
    f = jc_fit.JcFit(T=T)
    f2 = jc_fit.JcFit(T=T, f2f=True, n_layers=8, s_T=0.83)
    ref["robinson"][f"{T:g}"] = dict(ic=L(f.ic(BB, TS)), sigma_c=L(f.sigma_c(BB, TN)), sigma_c_f2f=L(f2.sigma_c(BB, TN)))
    if T <= 85.0:      # above 85 K the old n model diverges (88.2 K) and then turns complex: not a reference
        ref["robinson"][f"{T:g}"]["n"] = L(f.n_value(BB, TN))
ref["robinson"]["4.5_clamp"] = dict(ic=L(jc_fit.JcFit(T=4.5, t_extrap="clamp").ic(BB, TS)))
Bv = rng.standard_normal((20, 3)) * 3.0
nrm = np.tile([0.0, 1.0, 0.0], (20, 1))
wid = np.tile([1.0, 0.0, 0.0], (20, 1))
ref["robinson_signed"] = dict(Bv=L(Bv), out=L(jc_fit.JcFit(T=30.0).sigma_c_signed(Bv, nrm, wid)))

fit = jcn.make_fit(T=40.0, s_T=0.9, n_layers=2)
law = jcn.PowerLawJcN(fit)
kcv = law.kc(Bt, Bn)
Kv = kcv * np.linspace(-3.5, 3.5, len(kcv))
E, dE = law.E(Kv, kcv)
ref["PowerLawJcN"] = dict(kc=L(kcv), n=L(law._n), K=L(Kv), E=L(E), dE=L(dE), n_clipped=law.n_clipped,
                          KcJcFit=L(jcn.KcJcFit(fit)(Bt, Bn)))
ref["calibrate_sT"] = L(jcn.calibrate_sT(fit, 1163.0, 12e-3, 2.8, 20.0))

# ---------------------------------------------------------------- copper and thermal laws
T = np.array([1.0, 2.5, 4.0, 4.5, 10.0, 17.0, 20.0, 30.0, 50.0, 77.0, 120.0, 300.0, 350.0])
ref["T"] = L(T)
ref["rho_cu"] = {f"{R:g}_{Bf:g}": L(cu_props.rho_cu(T, R, Bf)) for R in (30.0, 58.0, 100.0, 300.0) for Bf in (0.0, 0.5, 6.1, 20.0)}
ref["cv_cu"] = L(cu_props.cv_cu(T))
ref["k_cu_nist"] = {f"{R:g}": L(heatmat.k_cu_nist(T, R)) for R in (30.0, 50.0, 58.0, 100.0, 220.0, 500.0, 800.0)}
ref["cv_hast"] = L(rebco_thermal.cv_hast(T))
ref["cv_stack"] = L(rebco_thermal.cv_stack(T))
laws = dict(Const=heatmat.Const(k=3.0, cv=2.0e3), Debye3=heatmat.Debye3(a=0.7, k=1.5), Copper100=heatmat.Copper(100.0),
            Copper58=heatmat.Copper(58.0), Hastelloy=heatmat.Hastelloy(), G10_normal=heatmat.G10("normal"),
            G10_warp=heatmat.G10("warp"), SS316=heatmat.SS316(), Kapton=heatmat.Kapton())
laws["Layup"] = heatmat.Layup([(40e-6, laws["Copper58"]), (60e-6, laws["Hastelloy"]), (25e-6, laws["Kapton"])])
ref["thermal"] = {}
for name, law in laws.items():
    h = law.h(T)
    d = dict(cv=L(law.cv(T)), h=L(h), k0=L(law.k(T) * np.ones_like(T)), k5=L(law.k(T, 5.0) * np.ones_like(T)),
             T_of_h=L(law.T_of_h(h)))
    if hasattr(law, "k_perp"):
        d["k_perp"] = L(law.k_perp(T, 5.0))
    if hasattr(law, "rho"):
        d["rho5"] = L(law.rho(T, 5.0))
    ref["thermal"][name] = d

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "materials_reference.json")
with open(out, "w") as fh:
    json.dump(ref, fh)
print(out, os.path.getsize(out), "bytes")
