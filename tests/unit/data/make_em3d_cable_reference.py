"""Regenerate em3d_cable_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private): a small helical cable
of striated tapes (``striation/cable_mesh.scsc_cable``) on ``surfT_img.Problem`` with periodic images, one
period of a transverse AC field with ``run_waveform``.

    python make_em3d_cable_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-27 (macOS arm64, numpy 2.5, scipy 1.18).
The dimensions are generic (not those of a particular cable). The old code is dimensionless: lengths / a,
T / (Kc a), H / Kc, t / (mu0 Kc a / Ec), the grooves' sheet resistivity in units of mu0 a / time unit.
Its tolerances tightened (Newton 1e-9, GMRES 1e-9, H-matrix 1e-9); its self terms are a 4 x 4 subdivision,
which ``Model3D(self_term=4)`` reproduces.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import cable_mesh
import surfT_img

geo = dict(R=1.5, p=10.0, ntape=3, nfil=3, wf=0.5, wg=0.06, cf=2, cg=1, ns=12)
RHO_G, NV, K, HM, STEPS = 5.0, 15.0, 2, 0.6, 40
ref = dict(geo=geo, rho_g=RHO_G, n=NV, K=K, Hm=HM, steps=STEPS, cases={})
for name, flat in (("round", 0.0), ("oblong", 1.2)):
    mesh, Q, fixed, info = cable_mesh.scsc_cable(rho_g=RHO_G, n_value=NV, flat=flat, **geo)
    prob = surfT_img.Problem(mesh, surfT_img.periodic_images(info["period"], K), Q=Q, fixed=fixed, hm_tol=1e-9)
    tg = np.linspace(0.0, 1.0, STEPS + 1)
    rec = []
    T, hist, st = surfT_img.run_waveform(prob, tg, lambda t: HM * np.sin(2 * np.pi * t), (1, 0, 0), tol=1e-9, gm_tol=1e-9,
                                         record=lambda t, Tn, inf: rec.append((t, inf["energy"], *prob.moment_periodic(Tn))))
    ref["cases"][name] = dict(flat=flat, p=mesh.p.tolist(), t=mesh.t.tolist(), sc=mesh.sc.astype(int).tolist(), T=T.tolist(), rec=np.array(rec).tolist())
    print(name, len(mesh.t), "triangles", st, "max |T|", np.abs(T).max(), "energy", rec[-1][1])
Path(__file__).with_name("em3d_cable_reference.json").write_text(json.dumps(ref))
