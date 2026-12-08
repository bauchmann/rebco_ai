"""Regenerate em3d_mixed_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, striation/ec3d_op.py:
MixedOp): the inductance of a sheet and a volume conductor together, with and without a mirror image.

    python make_em3d_mixed_reference.py /path/to/old/rebco_ai /path/to/new/rebco_ai/src

Generated at old-code commit 291f50c on 2026-11-27 (macOS arm64, numpy 2.5, scipy 1.18). SI units in both codes.
The sheet is graded across so that no pair of triangles sits exactly on the near-field radius (on a uniform mesh
the two codes break that tie differently, a 0.4 % difference in such an entry and no error of either).
The old code's unknowns are the sheet's nodal values and the volume's unknowns; L x is stored for three vectors x,
and its sparse near-field matrix by its action on them.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
sys.path.insert(0, sys.argv[2])
import ec3d_op
import surfT
import volT

from rebco_ai.em3d import rect_mesh
from rebco_ai.em3d.volume import box_tets

xe = 0.01 * np.sin(0.5 * np.pi * np.linspace(-1, 1, 8))
ye = np.linspace(-0.015, 0.015, 10) + 0.0007 * np.sin(np.linspace(0, 3, 10))
sheet = rect_mesh(xe, ye, transform=lambda p: p + np.array([0.004, 0.0, 0.0045]))
bx = (np.linspace(-0.012, 0.012, 7).tolist(), np.linspace(-0.011, 0.013, 7).tolist(), np.linspace(-0.003, 0.003, 3).tolist())
p, t = box_tets(*bx)
osheet = surfT.SurfaceMesh(sheet.p, sheet.t, np.ones(sheet.Ne, bool), 1.0, 25)
ovol = volT.TetMesh(p, t, 1e-8)
rng = np.random.default_rng(0)
X = rng.normal(size=(3, len(sheet.p) + ovol.ndof)) * np.concatenate([np.ones(len(sheet.p)), 1e3 * np.ones(ovol.ndof)])
ref = dict(xe=xe.tolist(), ye=ye.tolist(), lift=[0.004, 0.0, 0.0045], box=bx, X=X.tolist(), cases={})
for name, images in (("free", [(np.eye(3), np.zeros(3), 1.0)]),
                     ("mirror", [(np.eye(3), np.zeros(3), 1.0), (np.diag([-1.0, 1.0, 1.0]), np.array([-0.04, 0.0, 0.0]), -1.0)])):
    op = ec3d_op.MixedOp(osheet, ovol, images, hm_tol=1e-12)
    Ln = op.near_L(1.0, True)
    ref["cases"][name] = dict(images=[[np.asarray(R).tolist(), np.asarray(t_).tolist(), float(s)] for R, t_, s in images],
                              LX=[op.matvec(x).tolist() for x in X], LnX=[(Ln @ x).tolist() for x in X], n_sheet=int(op.n_sheet), n_vol=int(op.n_vol))
    print(name, op.n_sheet, op.n_vol, np.abs(ref["cases"][name]["LX"][0]).max())
Path(__file__).with_name("em3d_mixed_reference.json").write_text(json.dumps(ref))
