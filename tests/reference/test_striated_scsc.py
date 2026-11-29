"""Case C of docs/dev/ANISOTROPIC_SHEET.md: the SCSC cable as three unstriated helical sheets with a filament
cell per triangle (``em3d.striated``), against the resolved benchmark.

The reference number is NOT recomputed here: 1.3765e-3 J/m per cycle at 50 mT and 65.44 Hz is the loss of
``docs/dev/profile_3d/scsc.py ac B=0.05`` (every filament and groove meshed, 14 112 triangles, implicit Euler at
160 steps per cycle, trapezoid book), run on lxplus on 2026-11-29 at four far-field tolerances and on a GPU with
the same five digits (PERFORMANCE.md, "The far field's tolerance for sheets"); 617 to 683 s on four cores there.
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import scsc
from rebco_ai.em3d import Model3D
from rebco_ai.em3d.cables import helical_tapes
from rebco_ai.em3d.striated import StriatedSheet, cells_across
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

RESOLVED = 1.3765e-3  # J/m per cycle


@pytest.mark.reference
def test_scsc_cable_loss_with_filament_cells():
    """Five macro columns across a tape of ten filaments: 1440 triangles and 576 unknowns against 14 112
    triangles. BDF2 at 160 steps per cycle. Measured 1.3401e-3, -2.6 % (asked 3 %, the note's threshold for the
    hysteresis loss). With 8 and 10 columns -1.5 % and -1.2 %; 96 elements along instead of 48: -2.5 %; 320 steps
    per cycle: -2.7 %. 33 s on an M3 Max. Tolerance: the comparison is between two models, not between
    platforms; the macro run itself is deterministic to rounding."""
    s = scsc.SAMPLES[None]
    wf, wg = s["wf"], s["wg"]
    W = scsc.N_FILAMENTS * wf + (scsc.N_FILAMENTS - 1) * wg
    mesh, info = helical_tapes(R=scsc.RADIUS, pitch=scsc.PITCH, ntape=scsc.N_TAPES, nfil=1, wf=W, wg=0.0, cf=5, cg=1, ns=48)
    model = Model3D(mesh, PowerLaw(KcConst(scsc.kc()), n=scsc.N_VALUE, Ec=scsc.EC), images=periodic_images(info["period"], 3, axis=2))
    cells, index = cells_across(info["across"], info["across_width"], W, wf, wg)
    ss = StriatedSheet(model, cells, info["direction"], scsc.kc(), n=scsc.N_VALUE, Ec=scsc.EC, R_groove=scsc.GROOVE_SHEET_RESISTANCE, index=index, scheme="bdf2")
    f, B = 65.44, 0.05
    Bf = lambda t: np.array([B * np.sin(2 * np.pi * f * t), 0.0, 0.0])
    ss.run(Bf, 0.25 / f, 1.0 / (160 * f))
    q0 = ss.Q
    ss.run(Bf, 1.25 / f, 1.0 / (160 * f))
    assert ss.stats["cell_fail"] == 0
    assert (ss.Q - q0) / info["period"] == pytest.approx(RESOLVED, rel=0.03)
