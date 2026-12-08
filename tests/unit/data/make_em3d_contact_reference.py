"""Regenerate em3d_contact_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private,
striation/surfT_contact.py: MultiSheet + ramp_multi, exact mortar): a copper strip under two superconducting
filaments, in resistive contact with both, on non-matching meshes, in a perpendicular field ramp.

    python make_em3d_contact_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-27 (macOS arm64, numpy 2.5, scipy 1.18).
The old code is dimensionless: lengths / a, currents / (Kc a), H / Kc, t / (mu0 Kc a / Ec), sheet resistivity and
contact resistance in units of mu0 (times a per time unit); potentials in the matching unit.
Tolerances of the old run tightened (Newton 1e-9, GMRES 1e-10, H-matrix 1e-10) so that what is left is its
discretisation: the self terms by a 4 x 4 subdivision (``Model3D(self_term=4)`` reproduces it).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import surfT
import surfT_contact

GAP, RHO_CU = 0.05, 2.0
cases = dict(weak=dict(rc=5.0), strong=dict(rc=0.05))
ref = dict(gap=GAP, rho_cu=RHO_CU, xe_cu=np.linspace(-1.0, 1.0, 9).tolist(), ye_cu=np.linspace(-2.0, 2.0, 9).tolist(),
           xe_f=[np.linspace(-1.0, -0.1, 5).tolist(), np.linspace(0.1, 1.0, 5).tolist()], ye_f=np.linspace(-2.0, 2.0, 13).tolist(), cases={})
lift = lambda p: p + np.array([0.0, 0.0, GAP])
for name, c in cases.items():
    cu = surfT.rect_mesh(np.array(ref["xe_cu"]), np.array(ref["ye_cu"]), np.zeros(8, int), RHO_CU, n_value=25)
    fil = [surfT.rect_mesh(np.array(xe), np.array(ref["ye_f"]), np.ones(4, int), RHO_CU, n_value=25, transform=lift) for xe in ref["xe_f"]]
    ms = surfT_contact.MultiSheet([cu, *fil], contacts=[(0, 1, c["rc"]), (0, 2, c["rc"])], hm_tol=1e-10)
    uf, hist, st = surfT_contact.ramp_multi(ms, Hdot=1.0, h=(0, 0, 1), Hmax=0.4, dH=0.04, tol=1e-9, gm_tol=1e-10)
    Tn, psin, Vn = ms.split(uf)
    sig = ms.sigma(uf[: ms.nu])
    j1, w1, _ = ms.transfer(uf, 0, 1, c["rc"])
    ref["cases"][name] = dict(rc=c["rc"], T=Tn.tolist(), V=Vn.tolist(), sigma=sig.tolist(), steps=len(hist),
                              transfer_abs=float(np.abs(j1) @ w1), contact_power=float(uf[ms.nu:] @ (ms.Lc @ uf[ms.nu:])))
    print(name, st, "max|T|", np.abs(Tn).max(), "max|V|", np.abs(Vn).max(), "transfer", ref["cases"][name]["transfer_abs"])
Path(__file__).with_name("em3d_contact_reference.json").write_text(json.dumps(ref))
