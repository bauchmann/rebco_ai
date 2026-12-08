"""The racetrack quench yardstick (``benchmarks.racetrack_quench``, docs/dev/QUENCH_YARDSTICK.md): the case's
pieces on a coil of three turns. Its numbers on the real case are in the note, not here (minutes to hours)."""

import numpy as np
import pytest

from rebco_ai.benchmarks import racetrack_quench as RQ


def test_the_case_and_its_variants():
    """The Kim law has the stated numbers; the supply opens or stays; the heater sits on the inner turn in the
    half circle at -x and delivers its energy whatever the steps are; a short piece of the protocol runs with
    the heat model and its book closes (the heat source is the loss of the currents plus the heater's)."""
    kc = RQ.kc_model()
    h = RQ.GEOMETRY["height"]
    assert float(kc(0.0, 0.0, RQ.T_START)) * h == pytest.approx(RQ.IC_ZERO_FIELD, rel=1e-12)
    assert float(kc(0.0, RQ.B_HALF, RQ.T_START)) * h == pytest.approx(0.5 * RQ.IC_ZERO_FIELD, rel=1.1e-2)  # 1 % from the 2 mT of the law's floor
    assert float(kc(0.0, 0.0, 0.5 * (RQ.T_START + RQ.T_CRITICAL))) * h == pytest.approx(0.5 * RQ.IC_ZERO_FIELD, rel=1e-12)
    assert RQ.supply(RQ.T_RAMP / 2) == 0.5 * RQ.I0 and RQ.supply(RQ.T_OPEN + 1.0) == 0.0 and RQ.supply(RQ.T_OPEN + 1.0, held=True) == RQ.I0
    V = RQ.VARIANTS
    assert V["open"]["rho_contact"] < V["held"]["rho_contact"] < V["insulated"]["rho_contact"] and V["held"]["held"] and not V["open"]["held"]
    assert V["insulated"]["I"] < V["held"]["I"] == RQ.I0 and V["open"]["energy"] == RQ.HEATER_ENERGY
    model, info = RQ.build(6, 4, 2, turns=3)
    m = model.mesh
    assert m.Ne == 2 * 3 * (2 * 6 + 2 * 4) * 2 and len(model.electrodes) == 2 and model.electrodes[1].get("ground")
    ht = info["heater"]
    assert len(ht) > 0 and np.all(info["s_tri"][ht] < 1) and np.all(info["stretch_tri"][ht] == 1) and np.all(m.cent[ht, 0] < -0.5 * RQ.GEOMETRY["straight"])
    assert np.ptp(info["length_tri"][ht]) < RQ.HEATER_LENGTH
    th = RQ.heat(model, info, energy=0.25, dT_max=5.0)
    t0, parts = RQ.T_OPEN - 1e-3, [0.0007, 0.0021, 0.0013, 0.004]  # steps that straddle both ends of the pulse
    E = 0.0
    for dt in parts:
        F = th.F_extra(t0, t0 + dt)
        assert np.all(F >= 0.0)
        E += F.sum() * dt
        t0 += dt
    assert pytest.approx(0.25, rel=1e-12) == E
    out = model.run(None, 0.02, dt_max=5e-3, electrode_currents=lambda t: np.array([RQ.supply(t)]), thermal=th, record=[0.02])
    o = RQ.observables(model, info, out[-1]["x"], th)
    assert o["Bz0"] < 0.0 and o["W"] > 0.0 and RQ.T_START <= o["Tmax"] < RQ.T_START + 5.0 and np.isnan(o["front_hi"])
    book = th.energy
    # the book closes to round-off. The source of these 20 ms is 8e-8 J, so a purely relative test asks for less
    # than the rounding of the enthalpy sums (1e-16 J on x86, which failed 1e-9 relative in the first pipeline):
    # 1e-13 J absolute, a millionth of the source, with the relative test for larger sources.
    assert abs(book["residual"]) < 1e-9 * book["source"] + 1e-13 and book["stored"] == pytest.approx(book["source"], rel=1e-6, abs=1e-13)
