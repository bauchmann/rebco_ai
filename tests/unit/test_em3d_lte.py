"""Error-driven time steps in 3D (``Model3D.run(lte=)``)."""

import numpy as np
import pytest

from rebco_ai.circuits import Diagonal
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, rect_mesh
from rebco_ai.materials.critical_current import KcConst

strip = lambda: rect_mesh(np.linspace(-2e-3, 2e-3, 9), np.linspace(-6e-3, 6e-3, 25))
FIELD = lambda t: np.array([0.0, 0.0, 0.02 * min(t / 0.05, 1.0)])


def test_steps_follow_the_tolerance_on_a_ramp_and_hold():
    """A superconducting strip, field ramp and hold. Loss against 640 fixed steps (8.409e-6 J): -1.8 %, -0.7 %,
    -0.3 % at tolerances of 1e-2, 1e-3, 3e-4 with 28, 45, 62 steps; the steps restart short after the corner
    and grow on the hold. On a uniform ramp the controller buys nothing over fixed steps with the default
    short step after the corner (49 fixed steps: -0.4 %): it controls the state, not the loss."""
    ref, res = 8.409e-6, {}
    for rtol in (1e-2, 1e-3, 3e-4):
        ts = []
        m = Model3D(strip(), PowerLaw(KcConst(2.5e4), n=25.0))
        r = m.run(FIELD, 0.1, breakpoints=[0.05], record=[0.1], lte=rtol, callback=lambda mm, x, t: ts.append(t))[-1]
        res[rtol] = (abs(r["Qtr"] / ref - 1.0), m.nsteps, m.stats["lte_rejected"], np.diff([0.0, *ts]))
    assert res[1e-2][0] > res[1e-3][0] > res[3e-4][0] and res[1e-3][0] < 0.012 and res[3e-4][0] < 0.006
    assert res[1e-2][1] < res[1e-3][1] < res[3e-4][1] < 90
    d = res[1e-3][3]
    k = int(np.argmin(np.abs(np.cumsum(d) - 0.05)))
    assert d[k + 1] == pytest.approx(5e-5) and d[k + 1] < 0.05 * d[k]  # a restart: 1e-3 of the span to the next breakpoint
    assert d[-3] > 20 * d[k + 1] and res[1e-3][2] > 0  # grown on the hold; some steps were redone
    # the volume conductor's rule as an option (0.122.12): level with the default on a field ramp (measured 48
    # steps, -0.75 %, against 45 and -0.66 %); it gains on transport current, which ``test_em2d_model`` shows
    m = Model3D(strip(), PowerLaw(KcConst(2.5e4), n=25.0))
    r = m.run(FIELD, 0.1, breakpoints=[0.05], record=[0.1], lte=dict(rtol=1e-3, estimate="extrapolation", scale="run"))[-1]
    assert abs(r["Qtr"] / ref - 1.0) < 0.012 and m.nsteps < 1.3 * res[1e-3][1]


def test_first_and_second_order_estimates():
    """The same tolerance with implicit Euler takes more steps (its estimate is first order) and ends further
    from the reference in the ramp's loss."""
    out = {}
    for scheme in ("euler", "bdf2"):
        m = Model3D(strip(), PowerLaw(KcConst(2.5e4), n=25.0))
        r = m.run(FIELD, 0.05, record=[0.05], lte=1e-3, scheme=scheme)[-1]
        out[scheme] = (abs(r["Qtr"] / 6.853e-6 - 1.0), m.nsteps)
    assert out["bdf2"][1] < out["euler"][1] and out["bdf2"][0] < 0.3 * out["euler"][0]


def test_error_driven_steps_with_a_network():
    """An ohmic strip charged from a voltage source: the current after two time constants within the tolerance
    of the fine fixed-step result, in far fewer steps, and closer as the tolerance falls; the network's current
    is one of the controlled blocks."""
    W, L, RS, Rext, V0 = 4e-3, 40e-3, 1e-5, 2e-4, 0.03

    def run(**kw):
        m = Model3D(rect_mesh(np.linspace(0, W, 3), np.linspace(0, L, 21), open_ends=True), Ohmic(RS))
        r = m.run(None, 2e-4, record=[2e-4], network=Diagonal({0: (1.0, Rext, -V0)}, m.nc), **kw)[-1]
        return r["circuit_current"][0], m.nsteps

    ref, _ = run(dt_max=2e-4 / 640)
    (I2, n2), (I3, n3), (I4, n4) = (run(lte=dict(rtol=r_, dt_restart=1e-7)) for r_ in (1e-2, 1e-3, 1e-4))
    e2, e3, e4 = abs(I2 / ref - 1), abs(I3 / ref - 1), abs(I4 / ref - 1)
    assert e2 > e3 > e4 and e3 < 1e-2 and e4 < 2e-3 and n2 < n3 < n4 < 200  # the tolerance is local: the end is 5 times it
    I5, n5 = run(lte=dict(rtol=1e-3, dt_restart=1e-7, atol=dict(I=1e-6)))  # a tighter floor on the current: no fewer steps
    assert n5 >= n3 and I5 == pytest.approx(ref, rel=1e-2)
