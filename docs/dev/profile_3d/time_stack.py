"""A flat stack of tapes with a field-dependent critical current (the database fit of a SuperOx tape at 77.5 K,
signed angle), one period of the endless stack, the tapes joined at the ends, in a perpendicular AC field: the case
in which Kc follows the field of the currents inside the Newton iteration, and in which long steps make that
iteration fail (``model.stats["kc_fallbacks"]``). The cable project's ``stack3`` with the defaults.

    python time_stack.py [N=3] [w=2e-3] [d=1e-4] [nu=12] [nz=12] [steps=150] [B=0.05] [compress=0] [tol=1e-7] [kc=fit|const] [pc=hlu] [pc_tol=1e-3] [pc_leaf=128]
                         [device=gpu] [resident=0|1] [gpu_min=...] [field=gpu|cpu] [field_gpu_min=...]

device=gpu (with compress=1): the operator on the GPU, the vectors resident (0.93.0), and the field for Kc(B) on the
GPU too (0.XX.0); field=cpu keeps the field on the CPU, field=gpu puts it there without device=.

nu, nz: elements across and along a tape per period; steps: in the 1.25 periods that are run (BDF2).
With ``where.py time_stack.py ...`` the shares of the run. Results: ../PERFORMANCE.md.
"""

import sys
import time

import numpy as np

from rebco_ai.em3d import Model3D
from rebco_ai.em3d.cables import stack_cable
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials import senatore
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import KcFromFit, PowerLaw

opt = dict(a.split("=", 1) for a in sys.argv[1:])
N, nu, nz, steps = int(opt.get("N", 3)), int(opt.get("nu", 12)), int(opt.get("nz", 12)), int(opt.get("steps", 150))
w, d, Bm, L, f = float(opt.get("w", 2e-3)), float(opt.get("d", 1e-4)), float(opt.get("B", 0.05)), 12e-3, 65.44
t0 = time.perf_counter()
mesh, info = stack_cable(N, w, d, L, nz=nz, nu=nu, parallel="all")
kc = KcConst(5e4) if opt.get("kc", "fit") == "const" else KcFromFit(senatore.superox(77.5), Bfloor=0.0, signed=True)
law = PowerLaw(kc, n=25.0)
kw = dict(compress=dict(tol=float(opt.get("tol", 1e-7)))) if int(opt.get("compress", 0)) else {}  # tol=: the far field's H-matrix tolerance
if kw and "device" in opt:
    kw["compress"].update(device=opt["device"], **{k: (bool(int(opt[k])) if k == "resident" else int(opt[k])) for k in ("resident", "gpu_min") if k in opt})
if "field" in opt:
    kw["field"] = dict(device="gpu" if opt["field"] == "gpu" else None, **({"gpu_min": int(opt["field_gpu_min"])} if "field_gpu_min" in opt else {}))
if kw.get("compress") and "pc" in opt:  # pc=hlu: the hierarchical factorisation as preconditioner (``linalg.hodlr``)
    kw["compress"].update(pc=opt["pc"], **{k: (float if k == "pc_tol" else int)(opt[k]) for k in ("pc_tol", "pc_leaf") if k in opt})
model = Model3D(mesh, {int(r): law for r in np.unique(mesh.region)}, images=periodic_images(info["period"], 3, axis=2), tape_direction=info["direction"],
                angle_plane="transverse", **kw)  # fmt: skip
t1 = time.perf_counter()
T = 1.0 / f
out = model.run(lambda t: np.array([0.0, Bm * np.sin(2 * np.pi * f * t), 0.0]), 1.25 * T, record=[0.25 * T, 1.25 * T], dt_max=1.25 * T / steps)
t2 = time.perf_counter()
print(f"field for Kc: {model.field.info()}")
print(f"{mesh.Ne} triangles, {model.N} unknowns, {'compressed' if kw else 'dense'}, Kc {type(kc).__name__}: set-up {t1 - t0:.1f} s, run {t2 - t1:.1f} s; "
      f"loss per cycle {(out[1]['Qtr'] - out[0]['Qtr']) / info['period']:.5e} J/m; {model.stats}")  # fmt: skip
if getattr(model, "_hodlr", None) is not None:
    print("   ", model._hodlr.info(), model._slu[0].info())
