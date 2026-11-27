"""Reference test: the 14 T HTS block-coil benchmark (``rebco_ai.benchmarks.hts14``).

Two references, of different worth.

1. The GetDP model of the benchmark (finite elements with the air meshed, T-A formulation, written for the
   benchmark in 2026): an independent code and an independent discretisation.
   - Uniform turn currents, nonlinear yoke, six currents (its `ms_vs_I` table). Tolerances B1 1e-3, b3 0.4,
     b5 0.1, b7 0.05, b9 0.07 units: this code is within them on the fine yoke mesh with every tape resolved;
     its own yoke-mesh convergence is 0.01 to 0.1 units, so most of the difference is GetDP's (8 mm iron mesh,
     P1 field on the reference circle, A = 0 at 1 m).
   - Stored energy at four currents, 3e-3.
   - Screening currents, first ramp and 600 s of flat top on the development mesh (3 lines per cable x 20
     elements, both codes): ramp loss 103.0 kJ/m, b3 -25.0, b5 3.94, |B1|/I 0.502 T/kA at the end of the
     plateau. Asked: 1 % on the loss, 1 unit on b3, 0.5 on b5, 0.5 % on B1/I. Measured: 0.08 %, 0.84, 0.39,
     0.03 %. THIS MESH IS NOT CONVERGED (GetDP with all 15 tapes: loss 109.8, b3 -27.5): the test compares two
     codes on the same coarse model, it does not validate that model.
   - Every tape resolved, with this code (15 lines per cable x 20 elements, 22 800 unknowns, compressed,
     implicit Euler in steps of 10 s; run once on 2026-11-27, 4 hours, ``examples/hts14_first_ramp.py``; not
     part of this test): ramp loss 109.10 kJ/m in implicit Euler's own book and 108.03 in the trapezoid book
     (GetDP 109.8); at the end of the flat top b3 -27.93 (GetDP -27.5), b5 4.04, b7 2.09, b9 -0.62,
     B1 -13.799 T, loss 124.6 kJ/m. On the development mesh implicit Euler's own book at these steps is
     0.5 % below the time-converged loss; if that carries over, the time-converged ramp loss is near 109.6.
     So the two codes agree to 0.6 % in the loss and 0.4 units in b3 with all tapes resolved as well.
   - Twice the elements across each tape (15 x 40, 45 600 unknowns, compressed, BDF2 in steps of 20 s; run on
     2026-11-27 in four pieces continued from their records, 8.3 hours of computing; not part of this test):
     ramp loss 109.52 kJ/m (trapezoid book; GetDP 109.8); at the end of the flat top b3 -27.80 (GetDP -27.5),
     b5 4.02, b7 2.09, b9 -0.62, B1 -13.801 T, loss 125.07 kJ/m. Against 15 x 20: the harmonics move by 0.13
     units in b3 and 0.02 or less in the others, B1 by 2 mT, the loss by +0.4 % at the end of the flat top (the
     two runs also differ in the time integration: the +1.4 % in the ramp loss is against implicit Euler's
     trapezoid book, which is low there). The mesh across the tape is converged to that. With this mesh the two
     codes are 0.3 % apart in the ramp loss and 0.3 units in b3.
     Caveat: between 100 and 400 s of that run, before the Newton start was changed (0.25.0), some linear solves
     stopped at 400 and 800 GMRES iterations with a warning; the steps were accepted by Newton's own criterion.
     From 400 s on (87 steps, 974 Newton iterations) there was no such failure and no rejected step.
2. The research code (sc2d), same algorithm: losses, B1 and b3 of that ramp to 1e-8 (measured 5e-15 on the
   same machine). A regression guard, not an independent check.

No measurement exists: the magnet is a design.
"""

import numpy as np
import pytest
from conftest import assert_close

from rebco_ai.benchmarks import hts14

pytestmark = pytest.mark.reference

# I (A), B1 (T), b3, b5, b7, b9: GetDP, uniform J, nonlinear yoke
GETDP_FIELD = np.array([[2060, -1.2584, -44.472, 2.934, 2.036, -0.347], [5000, -3.0462, -42.204, 2.826, 2.051, -0.347],
                        [10000, -5.8371, -17.237, 2.448, 2.16, -0.36], [15000, -8.3674, -2.486, 2.457, 2.268, -0.376],
                        [20000, -10.6853, 0.624, 2.404, 2.361, -0.392], [27485, -14.0329, 0.544, 2.295, 2.462, -0.41]])  # fmt: skip
GETDP_ENERGY = {2750.0: 25.9e3, 10000.0: 312.6e3, 20000.0: 1075.6e3, 27485.0: 1907e3}  # J/m, full cross-section
GETDP_RAMP = dict(ramp_loss=103.0e3, b3=-25.0, b5=3.94, B1_per_kA=0.502)
SC2D_RAMP = dict(Q=[102923.70919922154, 118478.44348727167], B1=-13.80203287279086, b3=-25.83736609593254)


@pytest.fixture(scope="module")
def fine():
    return hts14.build(n_lines=15, ne=2, grade=0.0, yoke="h2_8mm", field_ops=False)


@pytest.mark.parametrize("row", GETDP_FIELD, ids=[f"{int(r[0])} A" for r in GETDP_FIELD])
def test_uniform_current_field_all_tapes_fine_yoke(fine, row):
    r = hts14.geometric(fine, row[0])
    assert_close("B1", r["B1"], row[1], rtol=1e-3)
    for n, ref, tol in ((3, row[2], 0.4), (5, row[3], 0.1), (7, row[4], 0.05), (9, row[5], 0.07)):
        assert_close(f"b{n}", r["bn"][n - 1], ref, rtol=0.0, atol=tol)


def test_stored_energy(fine):
    for current, W in GETDP_ENERGY.items():
        assert_close(f"W at {current:g} A", hts14.geometric(fine, current)["W"], W, rtol=3e-3)


def test_first_ramp_with_screening_currents():
    res = hts14.first_ramp()  # 3 lines x 20 elements: 4560 unknowns, about 2.5 minutes
    m, (ramp, flat), (_, (B1, bn, _)) = res["model"], res["records"], res["multipoles"]
    assert (m.N, m.nsteps, m.nrej) == (4560, 194, 0) and m.iron.stats["unconverged"] == 0
    # the research code
    assert_close("loss (Euler book) at the end of ramp and plateau", [ramp["Q"], flat["Q"]], SC2D_RAMP["Q"], rtol=1e-8)
    assert_close("B1", B1, SC2D_RAMP["B1"], rtol=1e-8)
    assert_close("b3", bn[2], SC2D_RAMP["b3"], rtol=1e-8)
    # GetDP, same coarse model
    assert_close("ramp loss", ramp["Q"], GETDP_RAMP["ramp_loss"], rtol=1e-2)
    assert_close("b3 at the end of the plateau", bn[2], GETDP_RAMP["b3"], rtol=0.0, atol=1.0)
    assert_close("b5 at the end of the plateau", bn[4], GETDP_RAMP["b5"], rtol=0.0, atol=0.5)
    assert_close("|B1| / I", abs(B1) / 27.485, GETDP_RAMP["B1_per_kA"], rtol=5e-3)
    # the screening currents cost field and energy against uniform currents, and relax on the plateau
    assert abs(B1) < 14.03 and flat["Wtot"] < 1907e3 and flat["Q"] - ramp["Q"] > 0.1 * ramp["Q"]
