"""Regenerate sst_reference.json from the OLD code (github.com/bauchmann/rebco_ai, sc2d/sst.py).

    python make_sst_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-25 (macOS arm64, numpy 2.5).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from sc2d import sst

L = lambda a: np.asarray(a, float).tolist()
B = np.array([0.0, 0.02, 0.07, 0.33, 1.0, 1.9, 3.3, 4.9, 5.0, 6.5, 7.0, 9.9, 10.0, 13.0, 19.0, 24.0, 30.0])
th = np.array([-90.0, -45.0, -3.3, 0.0, 0.05, 0.7, 2.2, 7.5, 15.0, 33.0, 61.0, 80.0, 88.5, 89.5, 90.0, 135.0, 181.0])
T = np.array([1.9, 4.2, 4.6, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 55.0, 62.0, 77.0, 86.0, 91.0, 92.5, 93.0, 95.0])
g = np.meshgrid(B, th, T, indexing="ij")
ref = dict(B=L(B), th=L(th), T=L(T), lift=L(sst.lift(*g)))
ref["mem_node"] = {f"{Tn}_{Bn:g}": L(sst.mem_node(Tn, Bn, th)) for Tn in sst.T_DATA for Bn in sst._fields(Tn)}
bt, bn = np.meshgrid([-12.0, -1.5, -0.02, 0.0, 1e-3, 0.3, 4.0, 19.0], [-8.0, -0.4, 0.0, 2e-3, 0.7, 6.0, 15.0])
ref["Bt"], ref["Bn"] = L(bt.ravel()), L(bn.ravel())
ref["KcSST"] = {f"{Tk:g}": L(sst.KcSST(42750.0, T=Tk)(bt.ravel(), bn.ravel())) for Tk in (4.2, 20.0, 77.0)}
ref["KcSST_Bmax20"] = L(sst.KcSST(42750.0, T=4.2, Bmax=20.0)(bt.ravel(), bn.ravel()))
Path(__file__).with_name("sst_reference.json").write_text(json.dumps(ref))
