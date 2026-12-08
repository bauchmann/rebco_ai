"""Regenerate em3d_meander_reference.json from the OLD code (github.com/bauchmann/rebco_ai_archived, private): the meshes of
meander-striated tapes (``striation/meander_mesh.py``: ``meander_tape``), three filaments and one, nodes,
triangles and the filament flag per triangle.

    python make_em3d_meander_reference.py /path/to/old/rebco_ai

Generated at old-code commit 291f50c on 2026-11-28 (macOS arm64, numpy 2.5). The old code's tape is 2 wide
(x from -1 to 1) and its lengths are in units of half the tape's width.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "striation"))
import meander_mesh as mm

ref = {}
for name, kw in (("three filaments", dict(B=4.0, centres=[-0.3125, 0.0, 0.3125], wf=0.25, amp=0.5, pitch=4.0, phase=0.0, cells_fil=3, cells_gr=1, cells_side=2, ny_per_pitch=8)),
                 ("three filaments, shifted", dict(B=4.0, centres=[-0.3125, 0.0, 0.3125], wf=0.25, amp=0.5, pitch=4.0, phase=3.141592653589793, cells_fil=3, cells_gr=1, cells_side=2, ny_per_pitch=8, z=0.005)),
                 ("one filament", dict(B=2.0, centres=[0.0], wf=0.875, amp=0.05, pitch=4.0, phase=0.4, cells_fil=4, cells_gr=1, cells_side=1, ny_per_pitch=6))):
    m = mm.meander_tape(rho_n=976.5625, **kw)
    ref[name] = dict(kw=kw, p=m.p.tolist(), t=m.t.tolist(), sc=[bool(v) for v in m.sc] if hasattr(m, "sc") else None)
    print(name, len(m.p), "nodes", len(m.t), "triangles")
Path(__file__).with_name("em3d_meander_reference.json").write_text(json.dumps(ref))
