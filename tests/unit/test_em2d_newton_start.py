"""Where the Newton iteration of a 2D step starts: between the last state and its linear extrapolation, at the
fraction with the smallest residual (``Model2D.predictor_fractions``, ``Model2D._start``).

The choice changes the path of the iteration and not its root: states are compared at 1e-7 of their scale
(Newton stops at 1e-8). Iteration counts are compared loosely; the measured ones are in the comments.
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import hts14
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.em2d.circuit import TurnLadder, turn_contact_resistance
from rebco_ai.kernels import log2d
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import PowerLaw

FULL = ()  # the full extrapolation, as before 0.25.0


def block_coil(fractions, **kw):
    m = hts14.build(n_lines=3, ne=6, iron=False, **kw)
    m.predictor_fractions = fractions
    return m


def test_shielded_start_keeps_the_full_extrapolation():
    """Start of a ramp from the virgin state: everything is below Kc and the extrapolation is exact, so the
    full one must win the comparison of residuals (one Newton iteration per step). Without the fraction 1
    in the list the same steps took 27 iterations instead of 11."""
    cur, kw = (lambda t: np.array([20.6 * t])), dict(record=[20.0], dt_max=10.0)
    a, b = block_coil(FULL), block_coil((1.0, 0.5, 0.25, 0.0))
    ra, rb = a.run(cur, 20.0, **kw, scheme="euler")[-1], b.run(cur, 20.0, **kw, scheme="euler")[-1]
    assert np.max(np.abs(ra["x"] - rb["x"])) < 1e-7 * np.abs(ra["x"]).max()
    assert b.stats["newton"] == a.stats["newton"]
    c = block_coil((0.5, 0.25, 0.0))
    c.run(cur, 20.0, **kw, scheme="euler")
    assert c.stats["newton"] > 1.5 * a.stats["newton"]  # why 1 is in the default list


@pytest.mark.parametrize("scheme", ["euler", "bdf2"])
def test_penetrated_ramp_needs_fewer_iterations(scheme):
    """A ramp far into penetration (the block coil at 40 times the benchmark's rate, so that few steps reach
    it). Measured Newton iterations, full extrapolation / default: see the assertion's message."""
    cur = lambda t: np.array([800.0 * t])
    kw = dict(record=[10.0, 30.0], dt_max=1.0, scheme=scheme)
    a, b = block_coil(FULL), block_coil((1.0, 0.5, 0.25, 0.0))
    ra, rb = a.run(cur, 30.0, **kw), b.run(cur, 30.0, **kw)
    for u, v in zip(ra, rb, strict=True):
        assert np.max(np.abs(u["x"] - v["x"])) < 1e-7 * np.abs(u["x"]).max()
        assert v["Qtr"] == pytest.approx(u["Qtr"], rel=1e-7)
    assert a.nrej == b.nrej == 0
    assert b.stats["newton"] < 0.9 * a.stats["newton"], (a.stats["newton"], b.stats["newton"])


def test_network_step_with_free_currents():
    """The same start in ``step_net``: the extrapolated free currents are scaled with the field. A ladder of
    turns charged through its contacts (every current free but the terminal's)."""
    def ladder(fractions):
        nt, w, pitch, r0 = 6, 4e-3, 0.3e-3, 20e-3
        law = PowerLaw(KcConst(400.0 / w), n=25.0)
        r = r0 + np.arange(nt) * pitch
        sheets = [Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=12, grade=0.5) for j in range(nt)]
        m = Model2D(sheets, [dict(circuit=j, weight=1.0) for j in range(nt)], images=log2d.Images.half_even_x(), metric="axi")
        m.predictor_fractions = fractions
        net = TurnLadder(m.nc, range(nt), turn_contact_resistance(1e-8, w, 2 * np.pi * r), I_T=lambda t: 440.0 * min(t / 0.5, 1.0))
        return m, m.run_circuit(net, 1.0, dt0=5e-3, growth=1.3, dt_max=0.05, record=[0.5, 1.0], scheme="euler")

    (a, ra), (b, rb) = ladder(FULL), ladder((1.0, 0.5, 0.25, 0.0))
    for u, v in zip(ra, rb, strict=True):
        assert np.max(np.abs(u["x"] - v["x"])) < 1e-7 * np.abs(u["x"]).max()
        assert np.max(np.abs(np.asarray(u["I"]) - np.asarray(v["I"]))) < 1e-7 * 440.0
    assert b.stats["newton"] <= a.stats["newton"] + 2, (a.stats["newton"], b.stats["newton"])
