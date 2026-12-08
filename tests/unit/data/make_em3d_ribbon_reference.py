"""Regenerate em3d_ribbon_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private): the meshes of a
stack and of Roebel cables of 3 and 4 strands (``striation/roebel_mesh.py``: ``stack_cable``, ``roebel_paths``,
``ribbon_strands``, ``ribbon_tdir``), nodes, triangles and strand directions.

    python make_em3d_ribbon_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-28 (macOS arm64, numpy 2.5). Lengths in mm, as the old code.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import roebel_mesh as rm

ref = {}
for name, N in (("roebel3", 3), ("roebel4", 4)):
    z, X, Y, L, moves, loop = rm.roebel_paths(N=N, ns_per_move=4)
    mesh, master, strand, e1, e2 = rm.ribbon_strands(z, X, Y, 1.9, 2)
    tdir = rm.ribbon_tdir(mesh, N, len(z), 2, L)
    ref[name] = dict(N=N, L=L, p=mesh.p.tolist(), t=mesh.t.tolist(), tdir=tdir.tolist(), moves=[list(map(int, m)) for m in moves], loop=[list(map(int, s)) for s in loop])
    print(name, len(mesh.t), "triangles, L", L, "moves", len(moves))
mesh, Q, fixed, info = rm.stack_cable(N=3, w=2.0, d=0.1, L=6.0, nz=4, nu=2)
ref["stack"] = dict(p=mesh.p.tolist(), t=mesh.t.tolist())
Path(__file__).with_name("em3d_ribbon_reference.json").write_text(json.dumps(ref))

# the T^2 cable (striation/t2_mesh.py), both schemes, coarse stations; appended to the same file
import t2_mesh

ref = json.loads(Path(__file__).with_name("em3d_ribbon_reference.json").read_text())
for scheme in ("step", "jump"):
    z, XL, XR, Y, info = t2_mesh.t2_paths(N=3, dz_fine=0.25, dz_coarse=3.0, scheme=scheme)
    mesh, master, strand, e1, e2 = rm.ribbon_strands_var(z, XL, XR, Y, 2)
    ref["t2_" + scheme] = dict(z=z.tolist(), XL=XL.tolist(), XR=XR.tolist(), Y=Y.tolist(), p=mesh.p.tolist(), t=mesh.t.tolist(), order=info["order"])
    print("t2", scheme, len(z), "stations", len(mesh.t), "triangles, smallest width", (XR - XL).min())
Path(__file__).with_name("em3d_ribbon_reference.json").write_text(json.dumps(ref))
