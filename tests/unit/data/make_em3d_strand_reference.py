"""Regenerate em3d_strand_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private): endless cables whose
tapes are joined at the cable's ends (``surfT_pc.StrandProblem(connection="parallel")`` with ``run_strands``),
in a transverse AC field and with a transport current at once. One layer of three striated tapes, and two
layers of two tapes with opposite helicity (``corcN.corc_layer_mesh``, assembled as ``cable_layers.build_layers``
does), all four tapes joined.

    python make_em3d_strand_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-28 (macOS arm64, numpy 2.5, scipy 1.18).
The dimensions are generic. The old code is dimensionless: lengths / a, T / (Kc a), H / Kc,
t / (mu0 Kc a / Ec), the grooves' sheet resistivity in units of mu0 a / time unit. Tolerances tightened
(Newton 1e-9, GMRES 1e-9 at every iteration, H-matrix 1e-9), primal Newton.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import corcN
import surfT_pc
from surfT import SurfaceMesh
from surfT_img import periodic_images

geo = dict(R=1.5, p=10.0, nfil=2, wf=0.5, wg=0.06, cf=2, ns=12, dr=0.1, phase=0.37)
RHO_G, NV, K, HM, I0, STEPS = 5.0, 15.0, 2, 0.5, 1.2, 40
W = geo["nfil"] * geo["wf"] + (geo["nfil"] - 1) * geo["wg"]
ref = dict(geo=geo, rho_g=RHO_G, n=NV, K=K, Hm=HM, I0=I0, steps=STEPS, cases={})
for name, counts in (("one_layer", [3]), ("two_layers", [2, 2])):
    P, T, sc, strand, master, e1, e2 = [], [], [], [], [], [], []
    noff = toff = 0
    for i, nt in enumerate(counts):
        mesh, mst, strd, a1, a2, inf = corcN.corc_layer_mesh(geo["R"] + i * geo["dr"], geo["p"], nt, w=W, cf=geo["cf"], ns=geo["ns"], helicity=1 if i % 2 == 0 else -1,
                                                             phase=geo["phase"] * i, n_value=NV, rho_g=RHO_G, nfil=geo["nfil"], wg=geo["wg"], mono=False)
        P.append(mesh.p); T.append(mesh.t + noff); sc.append(mesh.sc); strand.append(strd + toff); master.append(mst + noff); e1.append(a1); e2.append(a2)
        noff += len(mesh.p); toff += nt
    mesh = SurfaceMesh(np.vstack(P), np.vstack(T), np.concatenate(sc), RHO_G, NV)
    strand, master, e1, e2 = (np.concatenate(v) for v in (strand, master, e1, e2))
    prob = surfT_pc.StrandProblem(mesh, master, strand, e1, e2, periodic_images(geo["p"], K), connection="parallel", hm_tol=1e-9)
    rec = []
    tg = np.linspace(0.0, 1.0, STEPS + 1)
    X, V, hist, st = surfT_pc.run_strands(prob, tg, lambda t: HM * np.sin(2 * np.pi * t), (1, 0, 0), I_fun=lambda t: I0 * np.sin(2 * np.pi * t), tol=1e-9, gm_tol=1e-9,
                                          forcing="fixed", newton="primal", record=lambda t, X_, V_, info: rec.append((t, info["energy"], info["U"], *prob.strand_currents(X_))))
    Tn = prob.QT @ X[: prob.nT] + prob.q_src * X[-1]
    ref["cases"][name] = dict(counts=counts, p=mesh.p.tolist(), t=mesh.t.tolist(), sc=mesh.sc.astype(int).tolist(), T=Tn.tolist(), rec=np.array(rec).tolist())
    print(name, len(mesh.t), "triangles", st, "energy", rec[-1][1], "U", rec[-1][2], "currents at t = 0.25", rec[STEPS // 4 - 1][3:])
Path(__file__).with_name("em3d_strand_reference.json").write_text(json.dumps(ref))
