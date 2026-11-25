"""Dataset loader and fitter. The full regeneration of the shipped fits (30 s each) is in
tests/reference/test_ic_fit_regeneration.py; here the fitter is started from the shipped solution, which
must then be a fixed point."""

import json

import numpy as np
import pytest

from rebco_ai.materials import DATA_DIR, fitting, rri, senatore


@pytest.fixture(scope="module")
def superox():
    return rri.load("13708690")


@pytest.fixture(scope="module")
def ffj():
    return rri.load("23536374")


def test_loader_reproduces_the_research_codes_array(superox, ffj):
    """Shape and column sums of the old robinson_all.npy, with which the loader's output was found identical
    (np.array_equal) on 2026-11-25. 53 workbook rows without a measurable Ic are dropped."""
    assert superox.shape == (17470, 8)
    np.testing.assert_allclose(superox.sum(axis=0), [898817.5, 24852.6, 2035035.0, 33841155.9, 379961.38, 898737.81,
                                                     24852.598, 2043483.78], rtol=1e-12)  # fmt: skip
    assert ffj.shape == (18575, 8) and len(rri.COLUMNS) == 8
    assert set(np.unique(ffj[:, 0])) >= {20.0, 77.5, 85.0, 90.0}
    assert all(rri.DATASETS[k].url.startswith("https://doi.org/10.6084/m9.figshare.") for k in rri.DATASETS)


def test_shipped_superox_fit_is_a_fixed_point_of_the_fitter(superox):
    ref = json.loads((DATA_DIR / "fits" / "pert2_fit.json").read_text())
    fit = fitting.fit_ic(superox, temps=[15.0, 20.0], start=ref["p"][0])
    # the optimiser stops at its own tolerance: coefficients agree to ~1e-3, the Ic they give far better
    np.testing.assert_allclose(fit["rms"], ref["rms"][:2], rtol=1e-3)
    B, th = (a.ravel() for a in np.meshgrid([0.0, 0.1, 1.0, 8.0], np.radians(np.linspace(-90, 90, 19))))
    for k in range(2):
        new = sum(senatore.components(dict(zip(senatore.NAMES, fit["p"][k])), B, th, fit["GR"], fit["c_kind"]))
        old = sum(senatore.components(dict(zip(senatore.NAMES, ref["p"][k])), B, th, ref["GR"], "L"))
        np.testing.assert_allclose(new, old, rtol=1e-4)


def test_n_fit_reproduces_the_shipped_coefficients(superox):
    ref = json.loads((DATA_DIR / "fits" / "n_fit.json").read_text())
    nf = fitting.fit_n(superox, Tc=ref["Tc"])
    np.testing.assert_allclose(nf["p"], ref["p"], rtol=1e-4)
    assert 0.10 < nf["rms"] < 0.20  # n scatters by ~15 % around a function of Ic alone


@pytest.mark.parametrize("make, key, lo", [(senatore.superox, "superox", 15.0), (senatore.ffj, "ffj", 20.0)])
def test_fits_follow_their_data(make, key, lo, request):
    """Independent of the old code: at measured points the fit is within its stated residual. Checked at the
    principal orientations, low and high field, at a low and a liquid-nitrogen temperature."""
    data = request.getfixturevalue(key)
    for T in (lo, 77.5):
        fit = make(T)
        for B in (0.0, 1.0, 5.0):
            for ang in (0.0, 45.0, 90.0):  # angle from the tape normal, as in the dataset
                m = (data[:, 0] == T) & (data[:, 1] == B) & (data[:, 2] == ang)
                meas = np.median(data[m, 3])
                if meas < 5.0:
                    continue  # near the irreversibility line the relative error is meaningless
                got = float(fit.ic(np.array([B]), ang - 90.0)[0])  # signed angle with the surface
                assert abs(got / meas - 1) < (0.06 if T == lo else 0.20), (key, T, B, ang, got, meas)


def test_unsigned_angle_picks_one_of_two_mirror_orientations(superox):
    """sigma_c takes an UNSIGNED angle from the normal, but a single tape is not mirror symmetric: its ab peak
    is tilted. sigma_c(theta) is the dataset's orientation 180 - theta, not theta: at 15 K, 1 T and 45 degrees
    the two differ by 12 %. f2f=True gives their mean, which is exact for face-to-face pairs. A model that
    needs the orientation of a single tape must use sigma_c_signed."""
    B = np.array([1.0])
    meas = lambda ang: float(np.median(superox[(superox[:, 0] == 15.0) & (superox[:, 1] == 1.0) & (superox[:, 2] == ang), 3]))
    one = float(senatore.superox(15.0).sigma_c(B, 45.0)[0]) / 100.0
    both = float(senatore.superox(15.0, f2f=True).sigma_c(B, 45.0)[0]) / 100.0
    assert abs(one / meas(135.0) - 1) < 0.03 and abs(one / meas(45.0) - 1) > 0.08
    assert abs(both / (0.5 * (meas(45.0) + meas(135.0))) - 1) < 0.03


def test_ffj_goes_to_zero_through_its_measured_self_field_points(ffj):
    sf = lambda T: float(np.median(ffj[(ffj[:, 0] == T) & (ffj[:, 1] == 0.0), 3]))
    ic = lambda T: float(senatore.ffj(T).ic(np.array([0.0]), 0.0)[0])
    np.testing.assert_allclose(ic(87.5) / ic(85.0), sf(87.5) / sf(85.0), rtol=0.02)
    assert ic(88.2) == 0.0 and sf(90.0) < 0.5
    assert senatore.ffj(20.0).info()["source"]["url"].endswith("23536374.v4")
