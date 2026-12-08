"""Regenerate kernels_tri3d_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private, striation):
the near-field Galerkin integrals of ``nearfield_nb`` on a small random mesh.

    python make_kernels_tri3d_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-27 (macOS arm64, numpy 2.5, numba).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import nearfield_nb as nf

rng = np.random.default_rng(11)
P = rng.normal(size=(12, 3))
P[:, 2] *= 0.3
T = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6], [6, 7, 8], [2, 9, 10], [3, 10, 11], [0, 5, 9], [7, 1, 11]])
area = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
I, J = np.nonzero(~np.eye(len(T), dtype=bool))
pts = rng.normal(size=(9, 3))
pts[:3] = P[T[0]].mean(axis=0) + np.array([[0, 0, 0], [0.01, 0.02, 0.0], [0.0, 0.0, 1e-3]])  # on and next to triangle 0
ref = dict(P=P.tolist(), T=T.tolist(), I=I.tolist(), J=J.tolist(), points=pts.tolist(),
           potential=[float(nf._tri_pot(*p, P[T[0]])) for p in pts],
           pairs=nf.exact_pairs_nb(P, T, area, I, J, nf._Q).tolist(),
           pairs_sub4=nf.exact_pairs_sub_nb(P, T, area, I, J, 4, nf._Q).tolist(),
           self4=nf.self_terms_nb(P, T, area, 4, nf._Q).tolist())
Path(__file__).with_name("kernels_tri3d_reference.json").write_text(json.dumps(ref))
print("written", len(I), "pairs")
