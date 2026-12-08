"""Regenerate em3d_volume_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, striation/volT.py): the
volume eddy-current operators on a small plate with a hole, meshed in a structured way (the same nodes and
tetrahedra are built by ``em3d.volume.box_tets``), and their modal response to a field step.

    python make_em3d_volume_reference.py /path/to/old/rebco_ai /path/to/new/rebco_ai/src

Generated at old-code commit 291f50c on 2026-11-27 (macOS arm64, numpy 2.5, scipy 1.18). SI units in both codes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
sys.path.insert(0, sys.argv[2])
import volT

from rebco_ai.em3d.volume import box_tets

SIG = 3.526e7
ref = dict(sigma=SIG, cases={})
xe, ye, ze = np.linspace(0.0, 0.06, 7), np.linspace(0.0, 0.05, 6), np.linspace(0.0, 0.01, 3)
hole = lambda c: ~((c[:, 0] > 0.01) & (c[:, 0] < 0.03) & (c[:, 1] > 0.01) & (c[:, 1] < 0.03))
for name, keep, holes in (("plate", None, []), ("plate_with_hole", hole, [((0.02, 0.02, 0.0), (0.0, 0.0, 1.0))])):
    p, t = box_tets(xe, ye, ze, keep=keep)
    m = volT.TetMesh(p, t, 1.0 / SIG, holes=holes)
    R, L = m.R().toarray(), volT.L_dense(m)
    b = m.rhs_uniform([0.3, -0.2, 1.0])
    lam, V = sl.eigh(R, L)
    xinf = V @ ((V.T @ (-b)) / lam)
    J = m.current(xinf)
    X = np.array([[0.02, 0.02, 0.02], [0.05, 0.01, 0.005], [-0.01, 0.03, 0.0]])
    ref["cases"][name] = dict(xe=xe.tolist(), ye=ye.tolist(), ze=ze.tolist(), tets=int(m.Nt), ndof=int(m.ndof), n_missing=int(m.n_missing),
                              holes=[[list(c), list(a)] for c, a in holes], R_diag=np.diag(R).tolist(), L_diag=np.diag(L).tolist(),
                              L_row0=L[0].tolist(), b=b.tolist(), tau=(1.0 / lam[:5]).tolist(), P_steady=float(xinf @ R @ xinf),
                              J_steady=J.tolist(), B_points=volT.field_B(m.p, m.t, J, X).tolist(), X=X.tolist())
    print(name, m.Nt, "tets", m.ndof, "dof, missing", m.n_missing, "P", ref["cases"][name]["P_steady"], "tau", ref["cases"][name]["tau"][:2])
Path(__file__).with_name("em3d_volume_reference.json").write_text(json.dumps(ref))
