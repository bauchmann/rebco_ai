"""The filaments of one cross-section of a striated tape solved together (``em3d.tapecell``): the kernel alone,
against the 2D solver. It is not joined to the striated sheet yet."""

import numpy as np
import pytest

from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em3d import MU0
from rebco_ai.em3d.tapecell import RowStates, TapeCell
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

KC, NEXP = 2e4, 25.0
LAW = PowerLaw(KcConst(KC), n=NEXP)


@pytest.mark.parametrize("b", [0.0, 0.3])
def test_row_of_unlike_filaments_against_the_2d_solver(b):
    """Three filaments of 0.39 mm with grooves of 10 um carrying UNLIKE transport currents (0.8, 0.5 and 0.45 Ic,
    which is how the filaments of a tape share a transport current), ramped up in one unit of time and down to a
    tenth in the next, without a field and with a normal field of 0.3 mu0 Kc ramped with them. This is the case the
    single-filament cell cannot hold: it takes a filament's neighbours to be in its own state.

    Reference: three sheets of the 2D solver, each its own circuit, 16 elements, implicit Euler at 0.005. The two
    share the power law and nothing else (the row has its own kernel, grading and Newton). Loss per length at the
    end of each ramp, measured: -0.11 % and +0.31 % without field, +0.12 % and +0.11 % with; asked 1 %, which is
    the agreement of the single cell with the same solver. Every row's Newton converges."""
    wf, g, nf, dt = 0.39e-3, 0.01e-3, 3, 0.005
    frac = np.array([0.8, 0.5, 0.45])
    tri = lambda t: min(t, 1.0) if t <= 1.0 else 1.0 - 0.9 * (t - 1.0)
    cell = TapeCell(wf, g, nf)
    sheets = [Sheet((c - wf / 2, 0.0), (c + wf / 2, 0.0), LAW, group=i, ne=16, grade=0.6) for i, c in enumerate(cell.centre)]
    m2 = Model2D(sheets, [dict(circuit=i, weight=1.0) for i in range(nf)])
    m2.Bext = lambda t: (0.0, b * MU0 * KC * tri(t))
    rec = m2.run(lambda t: frac * wf * KC * tri(t), 2.0, record=[1.0, 2.0], dt_max=dt, dt_plateau=(dt, 1.0), scheme="euler")
    rs = RowStates(cell, 1)
    Q, q = 0.0, []
    for i in range(400):
        t = (i + 1) * dt
        out = rs.step(frac * wf * KC * tri(t) / cell.a, 0.0, b * MU0 * KC * (tri(t) - tri(t - dt)), dt, KC, 1e-4, NEXP, commit=True)
        assert (out[0, :, 4] > 0).all()
        Q += out[0, :, 2].sum() * cell.a * dt
        if i in (199, 399):
            q.append(Q)
    print([q[i] / rec[i]["Q"] - 1 for i in range(2)])
    assert q[0] == pytest.approx(rec[0]["Q"], rel=0.01) and q[1] == pytest.approx(rec[1]["Q"], rel=0.01)
    # the filaments carry what was asked: the profile's integral over a filament is the period's current
    I = (rs.profile(0) * cell.h[None, :]).sum(axis=1)
    assert I == pytest.approx(frac * wf * KC * 0.1, rel=1e-12)


def test_one_filament_is_the_isolated_strip():
    """A row of one filament in a normal AC field of amplitude mu0 Kc, no current, 1.25 cycles: the loss of one
    sheet of the 2D solver (measured 4e-5 apart, as the single cell without neighbours; asked 1 %)."""
    wf, B0 = 0.94e-3, MU0 * KC
    m2 = Model2D([Sheet((-wf / 2, 0.0), (wf / 2, 0.0), LAW, group=0, ne=16, grade=0.6)], [dict(circuit=0, weight=1.0)])
    m2.Bext = lambda t: (0.0, B0 * np.sin(2 * np.pi * t))
    ref = m2.run(lambda t: np.zeros(1), 1.25, record=[1.25], dt_max=0.005, dt_plateau=(0.005, 1.0), scheme="euler")[-1]["Q"]
    cell = TapeCell(wf, 0.08e-3, 1)
    rs, Q, dt = RowStates(cell, 1), 0.0, 0.005
    Bf = lambda t: B0 * np.sin(2 * np.pi * t)
    for i in range(250):
        out = rs.step(0.0, 0.0, Bf((i + 1) * dt) - Bf(i * dt), dt, KC, 1e-4, NEXP, commit=True)
        Q += out[0, 0, 2] * cell.a * dt
    print(Q / ref - 1)
    assert Q == pytest.approx(ref, rel=0.01)
