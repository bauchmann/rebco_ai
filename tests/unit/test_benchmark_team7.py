"""The TEAM 7 benchmark's data and coil (``benchmarks.team7``). The eddy-current solve itself needs the volume
solver, which is not in the package yet; what can be checked today is the coil and the consistency of the
tables."""

import numpy as np
import pytest

from rebco_ai.benchmarks import team7

MU0 = 4e-7 * np.pi


def test_tables_have_the_shapes_and_scales_of_the_problem_description():
    for line in ("A1-B1", "A2-B2"):
        for f in team7.FREQUENCIES:
            x, re, im = team7.bz(line, f)
            assert len(x) == len(re) == len(im) == 17 and x[1] - x[0] == pytest.approx(0.018)
            assert 50e-4 < np.abs(re).max() < 80e-4 and np.abs(im).max() < 15e-4  # gauss -> tesla
        assert team7.points(line).shape == (17, 3)
    for line in ("A3-B3", "A4-B4"):
        for f in team7.FREQUENCIES:
            x, re, im = team7.jy(line, f)
            assert len(x) == len(re) == len(im) == 12 and 0.2e6 < np.abs(re).max() < 5e6
            assert not np.any((x > 0.018 + 1e-9) & (x < 0.126 - 1e-9))  # no point in the hole
    # the row that the research code had wrong: the two frequencies differ on line A1-B1, in phase
    assert team7.bz("A1-B1", 50)[1][0] == pytest.approx(-4.90e-4) and team7.bz("A1-B1", 200)[1][0] == pytest.approx(-3.63e-4)


def test_coil_carries_the_ampere_turns_where_the_description_puts_them():
    c = team7.coil()
    lo, hi = np.minimum(c.S0, c.S1).min(axis=0), np.maximum(c.S0, c.S1).max(axis=0)
    assert np.all(lo > [0.094, 0.0, 0.049]) and np.all(hi < [0.294, 0.200, 0.149])  # inside the winding's box
    # far above, the dipole of 2742 ampere-turns times the mean enclosed area (straight part 0.1, corner radius r)
    xg, wg = np.polynomial.legendre.leggauss(8)
    r = 0.05 - (xg + 1.0) / 2.0 * 0.025
    area = float(wg @ (0.01 + 0.4 * r + np.pi * r**2)) / 2.0
    far = c.B(np.array([[0.194, 0.100, 10.099]]))[0, 2]
    assert far == pytest.approx(MU0 * 2742.0 * area / (2.0 * np.pi * 10.0**3), rel=1e-3)
    # the coil alone, at the measurement points: the measured in-phase field has its sign and size (the plate's
    # eddy currents change it by tens of percent, they do not reverse it under the winding)
    for line in ("A1-B1", "A2-B2"):
        b0 = c.B(team7.points(line))[:, 2]
        _, re, _ = team7.bz(line, 50)
        under = team7.X_B > 0.15
        assert np.all(np.sign(b0[under]) == np.sign(re[under])) and 0.5 < np.abs(b0[under]).mean() / np.abs(re[under]).mean() < 2.0
