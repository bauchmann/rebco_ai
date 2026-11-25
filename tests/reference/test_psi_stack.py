"""PSI benchmark 'FEM modelling of ReBCO cables' (2024): straight stack of five tapes, sinusoidal transport
current, loss of the second cycle. Cases E1-E3 of the research code's reference list. Needs no private data.

Two kinds of reference:

1. The research code (sc2d, old-code commit 291f50c, macOS arm64, 2026-11-25), same mesh and steps. The first
   port (0.7.0) reproduced it bit for bit on that machine. Since 0.8.0 the Newton systems are solved iteratively
   to 1e-6 of their residual; measured agreement of the loss on that machine is 1e-13 to 1e-14 in all four
   cases, with the same number of steps. Tolerance 1e-5 relative: on another platform the last bits differ and
   ~2500-7000 Newton iterations carry that to about 1e-8 of the state; 1e-5 leaves three orders of margin and
   is still a hundred times tighter than any physical agreement.

2. GetDP (T-A formulation, FiQuS-style model of the benchmark), an independent code:
     E1  insulated, 500 A total         1.370 mJ/m at ny = 100; 1.311 mJ/m with a converged gap mesh (nx_gap = 6)
     E2  non-insulated, 500 A total     1.457 mJ/m (gap mesh not converged)
     E3  COMSOL parameters, 500 A/tape  insulated 1.179 J/m, non-insulated 1.174 J/m
   This code at ne = 100: E1 1.2845 mJ/m (-2.0 % against the gap-converged GetDP value), E2 1.3447 (-7.7 %
   against a value known not to be converged), E3 1.1452 / 1.1643 J/m (-2.9 % / -0.8 %). Tolerances below are
   those deviations plus one point: they pin the disagreement, they do not claim agreement better than it is.
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import psi_stack

pytestmark = pytest.mark.reference

CASES = {
    #  name: (parameters, loss of the old code, GetDP value, allowed deviation from GetDP)
    "E1_INS": (dict(circuit="INS", ne=100), 0.0012845069671566741, 1.311e-3, 0.03),
    "E2_NI": (dict(circuit="NI", ne=100), 0.0013447305727054177, 1.457e-3, 0.09),
    "E3_INS": (dict(circuit="INS", ne=100, **psi_stack.COMSOL), 1.1451599461569981, 1.179, 0.04),
    "E3_NI": (dict(circuit="NI", ne=100, **psi_stack.COMSOL), 1.1643352048736433, 1.174, 0.02),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.filterwarnings("error::scipy.linalg.LinAlgWarning")  # E3 raised them until 0.8.0: KNOWN_ISSUES
def test_loss_of_the_second_cycle(name):
    kw, q_old, q_getdp, tol_getdp = CASES[name]
    res = psi_stack.run(**kw)
    m = res["model"]
    assert m.nsteps == 800 and m.nrej == 0 and m.N == 500
    assert res["Q"] == pytest.approx(q_old, rel=1e-5)
    assert abs(res["Q"] / q_getdp - 1) < tol_getdp
    assert abs(res["Qtr"] / res["Q"] - 1) < 2e-3  # both loss books agree at this step size
    Ipk = np.array(res["I_peak"])
    total = kw.get("Ipk", 500.0)
    assert Ipk.sum() == pytest.approx(total, rel=1e-9)
    if kw["circuit"] == "INS":
        np.testing.assert_allclose(Ipk, total / 5, rtol=1e-9)
    else:  # joined at the ends: the outer tapes carry more, symmetrically
        assert Ipk[0] == pytest.approx(Ipk[4], rel=1e-6) and Ipk[0] > Ipk[1] and Ipk[2] <= Ipk[1] + 1e-9 * total


def test_mesh_refinement_moves_the_loss_by_less_than_one_percent():
    """E1 at ne = 200 against ne = 100: 1.2768 against 1.2845 mJ/m (-0.6 %); and the old code's value at 200."""
    res = psi_stack.run(circuit="INS", ne=200)
    assert res["Q"] == pytest.approx(0.0012767798532273842, rel=1e-5)
    assert abs(res["Q"] / 0.0012845069671566741 - 1) < 0.01
