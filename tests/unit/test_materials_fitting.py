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
    fit = fitting.fit_ic(superox, temps=[15.0, 20.0], start=ref["p"][0], self_field="raw")
    # the optimiser stops at its own tolerance: coefficients agree to ~1e-3, the Ic they give far better
    np.testing.assert_allclose(fit["rms"], ref["rms"][:2], rtol=1e-3)
    B, th = (a.ravel() for a in np.meshgrid([0.0, 0.1, 1.0, 8.0], np.radians(np.linspace(-90, 90, 19))))
    for k in range(2):
        new = sum(senatore.components(dict(zip(senatore.NAMES, fit["p"][k])), B, th, fit["GR"], fit["c_kind"]))
        old = sum(senatore.components(dict(zip(senatore.NAMES, ref["p"][k])), B, th, ref["GR"], "L"))
        np.testing.assert_allclose(new, old, rtol=1e-4)


def test_n_fit_reproduces_the_shipped_coefficients(superox):
    ref = json.loads((DATA_DIR / "fits" / "n_fit.json").read_text())
    nf = fitting.fit_n(superox, Tc=ref["Tc"], self_field="raw")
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


def _fleiter_grid(Ts, p, delta=2e-6):
    """Synthetic dataset in the rri.load layout from a Fleiter parameter set."""
    from rebco_ai.materials import critical_current as cc

    T, B, ang = (a.ravel() for a in np.meshgrid(Ts, [0.5, 1.0, 2.0, 5.0, 8.0, 12.0, 17.0], np.arange(0.0, 181.0, 7.5), indexing="ij"))
    th = np.radians(ang)
    ic = 0.01 * delta * cc.fleiter_jc(p, B, np.arctan2(np.abs(np.sin(th)), np.abs(np.cos(th))), T)
    out = np.zeros((len(T), 8))
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = T, B, ang, ic
    return out


def test_fleiter_fit_recovers_a_known_parameter_set():
    """Data generated from the note's parameters, fit started from a perturbed set: Ic is recovered. (The
    parameters themselves are not all unique: only products like alpha * Bi0^-p are determined by the data.)"""
    from rebco_ai.materials import critical_current as cc

    ref = cc.FLEITER_FUJIKURA_2014
    data = _fleiter_grid([4.2, 20.0, 40.0, 65.0, 77.0], ref)
    start = {**ref, "ac": 1.4 * ref["ac"], "aab": 0.7 * ref["aab"], "qab": 4.0, "qc": 3.0, "g0": 0.05, "gc": 2.0, "n2": 4.0}
    fit = fitting.fit_fleiter(data, p0=start, ic_min=0.0, self_field="raw")
    assert fit["rms"] < 2e-3 and fit["T_range"] == [4.2, 77.0] and fit["B_range"] == [0.5, 17.0]
    law = cc.KcFleiter.from_fit(fit, T=30.0)
    B = np.array([1.0, 6.0, 15.0])
    for th in (0.0, 20.0, 90.0):
        np.testing.assert_allclose(law.ic(B, th), cc.KcFleiter.fujikura_2014(30.0).ic(B, th), rtol=1e-2)
    with pytest.warns(UserWarning, match="4.2-77 K"):
        cc.KcFleiter.from_fit(fit, T=85.0)


def test_fleiter_fit_to_a_shipped_dataset(ffj, tmp_path):
    """On the FFJ dataset: one temperature fits to ~4 % (and confirms that the HTS14 benchmark set is such a
    20 K fit); all temperatures together only to ~18 %, against 1-10 % for the Senatore-type fit. That is the
    price of the law, and the user of a Fleiter-only code should know it."""
    from rebco_ai.materials import critical_current as cc

    one = fitting.fit_fleiter(ffj, T_range=(20.0, 20.0), dataset="23536374", self_field="raw")
    assert one["free"] == list(fitting.FLEITER_FREE_ONE_T) and 0.03 < one["rms"] < 0.06
    every = fitting.fit_fleiter(ffj, T_range=(20.0, 77.5), dataset="23536374", self_field="raw")
    assert every["free"] == list(fitting.FLEITER_FREE_ALL) and 0.12 < every["rms"] < 0.25
    assert every["rms_by_T"]["77.5"] > 2 * every["rms_by_T"]["40"]
    fitting.save(one, tmp_path / "fleiter.json")
    law = cc.KcFleiter.from_fit(tmp_path / "fleiter.json", T=20.0)
    assert "23536374" in law.info()["source"]["citation"] and law.origin == "user"
    d = ffj[(ffj[:, 0] == 20.0) & (ffj[:, 1] >= 0.5)]
    ts = 90.0 - np.degrees(np.arctan2(np.abs(np.sin(np.radians(d[:, 2]))), np.abs(np.cos(np.radians(d[:, 2])))))
    rms = lambda k: float(np.sqrt(np.mean(np.log(k.ic(d[:, 1], ts) / d[:, 3]) ** 2)))
    assert abs(rms(law) - one["rms"]) < 2e-3  # the saved fit evaluates as it was fitted
    assert rms(cc.KcFleiter.hts14()) < 0.07  # the benchmark set is a fit of this dataset at 20 K (5.9 % from 0.5 T)


@pytest.mark.parametrize("key, base, ext, T_low", [("superox", "pert2_fit.json", "superox_13708690_extended_ic.json", 15.0),
                                                   ("ffj", "ffj_23536374_ic.json", "ffj_23536374_extended_ic.json", 20.0)])  # fmt: skip
def test_extended_fit_regenerates_and_keeps_the_data(key, base, ext, T_low, request):
    """The shipped extended fit is what constrain_with_ratios makes of the shipped fit, dataset and ratio table
    (tolerance as in test_ic_fit_regeneration: an optimiser result). Inside the dataset it still follows the
    data; how good the borrowed part is, is measured in tests/reference/test_ic_constrained_fit.py."""
    data = request.getfixturevalue(key)
    fit = json.loads((DATA_DIR / "fits" / base).read_text())
    ref = json.loads((DATA_DIR / "fits" / ext).read_text())
    new = fitting.constrain_with_ratios(fit, fitting.RatioData.babouche_ffj3155(), data=data)
    assert new["T"] == ref["T"] == [4.2, *fit["T"]] and new["Bmax_by_T"] == ref["Bmax_by_T"] == [[40.0, 19.0], [1e9, 8.0]]
    GR = [tuple(g) for g in fit["GR"]]
    B, th = (a.ravel() for a in np.meshgrid([0.0, 1.0, 5.0, 8.0, 12.0, 19.0], np.radians(np.linspace(-90, 90, 13))))
    for pn, pr in zip(new["p"][:7], ref["p"][:7]):
        np.testing.assert_allclose(fitting._ic_model(pn, B, th, GR, "L"), fitting._ic_model(pr, B, th, GR, "L"), rtol=1e-3)
    for k, node in ref["constraint"]["nodes"].items():
        assert node["rms_targets"] < 0.08, k  # the fit follows the borrowed ratios
        if node["rms_data"] is not None:  # ... at little cost to the dataset: at most 1.0 point (FFJ, 40 K)
            assert node["rms_data"] < fit["rms"][fit["T"].index(float(k))] + 0.012, k
    make = getattr(senatore, key)
    Bd = np.array([0.0, 0.5, 2.0, 8.0])
    for T in (T_low, 40.0, 77.5):  # inside the dataset the extended fit is the plain fit to within the residual
        np.testing.assert_allclose(make(T, extended=True).ic(Bd, 60.0), make(T).ic(Bd, 60.0), rtol=0.06)


def test_extended_fit_range_and_provenance():
    B = np.array([0.0, 1.0, 8.0, 19.0])
    f = senatore.superox(4.2, extended=True)
    ic = f.ic(B, 90.0)
    assert np.all(np.diff(ic) < 0) and f.Bmax == 19.0 and f.T_data_min == 15.0
    z = f.ic(np.zeros(4), np.array([0.0, 15.0, 45.0, 90.0]))
    assert z.max() / z.min() < 1.06  # zero field: no dependence on the angle
    assert 1.3 < ic[2] / senatore.superox(15.0).ic(B[:3], 90.0)[2] < 2.0  # lift from 15 K to 4.2 K at 8 T
    # the lift is the other tape's ratio applied to this tape's 20 K value
    R = fitting.RatioData.babouche_ffj3155()
    lift = f.ic(np.array([10.0]), 90.0)[0] / senatore.superox(20.0, extended=True).ic(np.array([10.0]), 90.0)[0]
    np.testing.assert_allclose(lift, R.temp(4.2, 20.0, 90.0, 10.0), rtol=0.08)
    info = f.info()
    assert info["parameters"]["borrowed_below_K"] == 15.0 and info["parameters"]["borrowed_above_T"] == 8.0
    assert "085021" in info["source"]["citation"] and "Borrowed, not measured" in info["source"]["validity"]
    assert senatore.superox(20.0).info()["parameters"]["borrowed_below_K"] is None
    assert np.all(np.isfinite(f.n_value(B, 0.0))) and np.all(f.n_value(B, 0.0) > 5)
    assert senatore.superox(40.0, extended=True).Bmax == 19.0 and senatore.superox(45.0, extended=True).Bmax == 8.0
    for bad in (lambda: senatore.superox(4.0, extended=True), lambda: f.ic(np.array([19.5]), 0.0),
                lambda: senatore.superox(45.0, extended=True).ic(np.array([9.0]), 0.0), lambda: senatore.superox(4.2)):  # fmt: skip
        with pytest.raises(ValueError, match="fitted range"):
            bad()
    assert senatore.ffj(4.2, extended=True).ic(B, 90.0)[3] > 0


def test_sst_full_width_data_from_the_paper():
    """Tape SST YP-506, fig. 1 of Babouche et al. (2026), read off the figure: checked against the three values
    the paper states in words or in table 1. Data only: there is no SST law (DECISIONS D11)."""
    R = fitting.RatioData.babouche_sst_yp506()
    assert R.T == [4.2, 20.0, 40.0] and R.angles == [0.0, 7.5, 15.0, 80.0, 90.0]
    assert sum(len(v) for d in R.t.values() for v in d.values()) == 214
    np.testing.assert_allclose(R.ic(4.2, 0.0, 19), 1444.0, rtol=0.025)  # text of section 3.1
    np.testing.assert_allclose(R.ic(40.0, 0.0, 19), 210.0, rtol=0.025)
    np.testing.assert_allclose(R.ic(20.0, 90.0, 19), 136.0, rtol=0.025)  # table 1
    assert np.isnan(R.ic(40.0, 7.5, 10)) and 1.5 < R.temp(4.2, 20.0, 90.0, 10) < 2.2
    tab = json.loads((DATA_DIR / "babouche2026" / "sst_yp506_tables.json").read_text())
    assert tab["table1"]["Ic_77K_sf_A"] == 171 and tab["table2"]["19T_20K"]["L2"] == [3.325, 0.75, 0]


def test_sst_model_parameters_from_the_paper():
    """Fig. 8 of Babouche et al. (2026), tape SST YP-506, against the numbers the paper prints in its table 2.
    Data of the paper, not a law of this package."""
    tab = fitting.mem_table_sst_yp506()
    assert sorted(tab) == [5.0, 10.0, 20.0, 40.0, 55.0]
    how = [h for comps in tab.values() for rows in comps.values() for r in rows for h in r[3:]]
    assert how.count("pixel") == 168 and how.count("hand") == 28
    printed = json.loads((DATA_DIR / "babouche2026" / "sst_yp506_tables.json").read_text())["table2"]
    for key, (B, T) in (("19T_20K", (19.0, 20.0)), ("10T_55K", (10.0, 55.0))):
        for comp, (I0, G, _) in printed[key].items():
            row = next(r for r in tab[T][comp] if r[0] == B)
            np.testing.assert_allclose(row[2], G, rtol=0.03, err_msg=f"{key} {comp} Gamma")
            if (key, comp) == ("10T_55K", "L1"):
                np.testing.assert_allclose(row[1], I0 / 10.0, rtol=0.06)  # the table's factor-10 misprint
            elif (key, comp) == ("10T_55K", "G1"):
                np.testing.assert_allclose(row[1], I0, rtol=0.12)  # printed to one digit: 0.005
            else:
                np.testing.assert_allclose(row[1], I0, rtol=0.04, err_msg=f"{key} {comp} I0")
    th = np.array([0.0, 30.0, 60.0, 90.0])
    c = fitting.mem_curve(tab, 20.0, 19.0, th)
    assert c[0] > 3.8 * c[3] and np.all(c > 0)  # the paper: ab peak / perpendicular above 3.8 at 19 T
    with pytest.raises(ValueError):
        fitting.mem_curve(tab, 20.0, 7.5, th)
    # the paper's two measurements of this tape disagree: its model lies above its full-width data at 80-90 deg
    R = fitting.RatioData.babouche_sst_yp506()
    for T in (20.0, 40.0):
        for B in (10.0, 19.0):
            r = 171.0 * fitting.mem_curve(tab, T, B, np.array([80.0, 90.0])) / np.array([R.ic(T, 80.0, B), R.ic(T, 90.0, B)])
            assert 1.05 < r[1] < 1.35 and 1.25 < r[0] < 1.50, (T, B, r)
