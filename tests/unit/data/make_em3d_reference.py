"""Regenerate em3d_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, striation/surfT.py): the
dense 3D stream-function solver on a small flat strip in a perpendicular field ramp, and a bent one.

    python make_em3d_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-27 (macOS arm64, numpy 2.5, scipy 1.18).
The old code is dimensionless: lengths / a, T / (Kc a), H / Kc, t / (mu0 Kc a / Ec).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import surfT

ref = {}
xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, 9))
ye = np.linspace(-2.0, 2.0, 9)
bend = lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1] / 2.0) * 2.0, 2.0 * (1.0 - np.cos(p[:, 1] / 2.0)) + 0.1 * p[:, 0]])
for name, tr, col in (("flat", None, np.ones(8, int)), ("bent", bend, np.ones(8, int)), ("striated", None, np.array([1, 1, 1, 0, 1, 1, 1, 1]))):
    mesh = surfT.rect_mesh(xe, ye, col, 50.0, n_value=25, transform=tr)
    mesh.build()
    T, hist = surfT.ramp(mesh, Hdot=1.0, h=(0, 0, 1), Hmax=0.6, dH=0.04, tol=1e-10, gm_tol=1e-10)
    ref[name] = dict(xe=xe.tolist(), ye=ye.tolist(), col=col.tolist(), P_sample=mesh.P[:3, :12].tolist(), M_diag=np.diag(mesh.M).tolist(), T=T.tolist(),
                     H=[h[0] for h in hist])
Path(__file__).with_name("em3d_reference.json").write_text(json.dumps(ref))
print({k: (len(v["T"]), float(np.abs(v["T"]).max())) for k, v in ref.items()})
