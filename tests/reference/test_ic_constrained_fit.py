"""How good is a fit extended with borrowed ratios (fitting.constrain_with_ratios, DECISIONS D12)?

Measured the only honest way available: part of an RRI dataset is hidden, rebuilt from the rest with the
ratios of the other tape (Babouche et al. 2026, FFJ/SuperOx #3155), and compared with the hidden measurements.
The tests therefore include the error of transferring ratios from one tape to another. Needs no private data.

  temperature  the nodes below 40 K are hidden; the 20 K node is rebuilt from the 40 K node with the other
               tape's Ic(20 K)/Ic(40 K). This is the construction of the shipped 4.2 K node, over a 20 K step
               instead of 11-16 K, and at a higher temperature.
  field        everything above 4 T is hidden; 6-8 T is rebuilt with the other tape's Ic(B)/Ic(4 T). This is
               the construction of the shipped 8-19 T range, over a factor 2 in field instead of 2.4.

Reference numbers (2026-11-25, macOS arm64), bias / rms of ln(Ic_rebuilt / Ic_measured):
  temperature, SuperOx: B < 2 T +5.5 % / 6.9 %, B >= 2 T +3.8 % / 6.4 %   (free extrapolation: +11 % / 12-15 %)
  temperature, FFJ:     B < 2 T -2.5 % / 5.0 %, B >= 2 T  0.0 % / 6.1 %   (free extrapolation: +10 % / 11-19 %)
  field, SuperOx: 20 K -0.1 % / 6.0 %, 40 K -2.6 % / 5.8 %   (free: -2.9 % / 5.5 %, +0.9 % / 9.5 %)
  field, FFJ:     20 K -5.2 % / 8.0 %, 40 K -8.9 % / 10.9 %  (free: -2.1 % / 9.1 %, +2.7 % / 7.4 %)
So in temperature the borrowing halves the error and removes the bias; in field it is no better on average
than the fit's own continuation, it only removes the worst outliers. Tolerances below are these numbers
with a margin for a different optimiser path on another platform (the quantities are fit residuals, not
round-off: 2-3 percentage points).
"""

import numpy as np
import pytest

from rebco_ai.materials import fitting, rri

pytestmark = pytest.mark.reference


def _stat(pred, y):
    r = np.log(pred / y)
    return float(np.exp(r.mean()) - 1), float(np.sqrt(np.mean(r**2))), float(np.exp(np.abs(r).max()) - 1)


@pytest.mark.parametrize("dataset", ["13708690", "23536374"])
def test_rebuilding_a_hidden_temperature(dataset):
    data = rri.load(dataset)
    R = fitting.RatioData.babouche_ffj3155()
    base = fitting.fit_ic(data[data[:, 0] >= 40.0], dataset=dataset, self_field="raw")
    con = fitting.constrain_with_ratios(base, R, B_high=[], T_new=20.0, T_anchor=40.0)
    assert con["T"][0] == 20.0 and con["T_data_min"] == 40.0 and "Bmax_by_T" not in con
    GR = [tuple(g) for g in base["GR"]]
    B, th, y = fitting.select(data, 20.0)
    m = (y > 5) & (B <= 8)
    B, th, y = B[m], th[m], y[m]
    rebuilt = fitting._ic_model(con["p"][0], B, th, GR, base["c_kind"])
    p40, p45 = base["p"][0], base["p"][1]
    lf = lambda p: np.log(fitting._ic_model(p, B, th, GR, base["c_kind"]))
    free = np.exp(lf(p40) + 20.0 * (lf(p40) - lf(p45)) / 5.0)
    for sel in (B < 2, B >= 2):
        bias, rms, worst = _stat(rebuilt[sel], y[sel])
        assert abs(bias) < 0.08 and rms < 0.09 and worst < 0.30, (dataset, bias, rms, worst)
    assert _stat(free, y)[1] > 0.10 and _stat(free, y)[0] > 0.07  # what the borrowing replaces: biased high
    assert _stat(rebuilt, y)[1] < 0.6 * _stat(free, y)[1]
    z = fitting._ic_model(con["p"][0], np.zeros(5), np.radians([0.0, 15.0, 45.0, 80.0, 90.0]), GR, base["c_kind"])
    assert z.max() / z.min() < 1.20  # zero field: (nearly) no dependence on the angle


@pytest.mark.parametrize("dataset", ["13708690", "23536374"])
def test_rebuilding_hidden_fields(dataset):
    data = rri.load(dataset)
    R = fitting.RatioData.babouche_ffj3155()
    low = data[data[:, 1] <= 4.0]
    base = fitting.fit_ic(low, temps=[T for T in fitting.temperatures(data) if T <= 40.0], dataset=dataset, self_field="raw")
    con = fitting.constrain_with_ratios(base, R, B_ref=4.0, B_high=[6.0, 7.0, 8.0], T_new=None, data=low)
    assert con["T"] == base["T"] and con["Bmax_by_T"] == [[40.0, 8.0], [1e9, 4.0]]
    GR = [tuple(g) for g in base["GR"]]
    for T in (20.0, 40.0):
        B, th, y = fitting.select(data, T)
        m = (B >= 6) & (y > 5)
        bias, rms, worst = _stat(fitting._ic_model(con["p"][con["T"].index(T)], B[m], th[m], GR, base["c_kind"]), y[m])
        assert abs(bias) < 0.12 and rms < 0.14 and worst < 0.40, (dataset, T, bias, rms, worst)
