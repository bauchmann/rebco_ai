"""Self-field correction of the critical-current fits (DECISIONS D26, docs/dev/KC_SELF_FIELD.md): the bridge
model, the explicit choice in the fitters, the corrected fits' round trip, and the raw fits unchanged."""

import hashlib
import json
import warnings

import numpy as np
import pytest

from rebco_ai.conductors import sheet
from rebco_ai.materials import DATA_DIR, SelfFieldMismatchWarning, fitting, rri, senatore
from rebco_ai.materials.bridge import Bridge, kc_of

# Values of the raw fits from the code BEFORE the self-field work (commit 7261bf7), same points as below. The
# change must leave them alone; 1e-13 allows only for another platform's libm (the Mac gave them bit for bit).
PINNED = {
    ('superox', 20.0, False): ([6006.673092489191, 6065.063258069319, 5599.421958834663, 3783.0632894425326, 1012.2183031143737], [38.0191595795503, 37.63450408662237, 36.869959072190674, 31.07715392954552, 17.636174154995995]),
    ('superox', 20.0, True): ([6019.680856264975, 6066.350292211114, 5629.6693594948365, 3752.5150704639764, 1007.3998791828355], [38.055147021001495, 37.59628868269979, 36.95686422438102, 30.967818118154984, 17.600556176464956]),
    ('superox', 77.5, False): ([502.15885855296915, 484.15427225494216, 128.3425202855688, 37.65711921409316, 0.7909636759815774], [21.946729601745677, 19.224132402945997, 12.742137348984107, 7.9793021421869526, 2.355232299834296]),
    ('superox', 77.5, True): ([502.15885855296915, 484.15427225494216, 128.3425202855688, 37.65711921409316, 0.7909636759815774], [21.946729601745677, 19.224132402945997, 12.742137348984107, 7.9793021421869526, 2.355232299834296]),
    ('ffj', 20.0, False): ([9304.817305080065, 9077.85266788752, 9013.110606788547, 8305.067805457009, 2406.7401735587323], [31.490174062655036, 31.01737085105841, 30.94297086844117, 29.58202431890792, 15.133673314370053]),
    ('ffj', 20.0, True): ([9317.434597604308, 9067.938973930544, 8988.2385817655, 8338.944095330377, 2385.0592880465047], [31.513674166308483, 31.00567583383764, 30.895963206453462, 29.64825246541589, 15.061141563578975]),
    ('ffj', 77.5, False): ([605.3325383194699, 437.4415079289162, 196.49026068962664, 76.43190292352048, 1.1464703171302608], [19.262426485453457, 17.411210092373352, 11.808300605200676, 7.959723678379058, 1.982466444959174]),
    ('ffj', 77.5, True): ([605.3325383194699, 437.4415079289162, 196.49026068962664, 76.43190292352048, 1.1464703171302608], [19.262426485453457, 17.411210092373352, 11.808300605200676, 7.959723678379058, 1.982466444959174]),
}

RAW_SHA256 = {
    "pert2_fit.json": "ae9084c8c2244649e54d84bad27e585835ade068e00d3155ba5423966e1c08ba",
    "n_fit.json": "27f5170db2b189e5fd500c79b3e6338707bd9b5415bfcb390031a7c4e78ddba6",
    "ffj_23536374_ic.json": "6aa9aca64d3ab42c772a617b43e4943f7c7c86aaf28d51e190be5b25d9ef1e9d",
    "ffj_23536374_n.json": "c9aa701ae812a8a609a2763b9edbc235c8985af56a8cfed628a1cac55b042ec0",
    "ffj_23536374_extended_ic.json": "2c623763f354a795b4beab0741a1b3ec383a388ca908855c7e6c6bc661d88f35",
    "superox_13708690_extended_ic.json": "1509bc8f36c9f157e738405aed71309ee2f00041d792eb3f495f07413472d531",
}


def test_raw_fits_are_unchanged():
    """The raw fit files keep their bytes, and the raw constructors (default and explicit) give the old values."""
    for name, digest in RAW_SHA256.items():
        assert hashlib.sha256((DATA_DIR / "fits" / name).read_bytes()).hexdigest() == digest, name
    B = np.array([0.0, 0.05, 1.0, 5.0, 8.0])
    th = np.array([-90.0, -30.0, 0.0, 2.0, 60.0])
    for (f, T, ext), (ic, n) in PINNED.items():
        for kw in ({}, {"self_field": "raw"}):
            ft = getattr(senatore, f)(T, extended=ext, **kw)
            assert ft.kind == "raw"
            np.testing.assert_allclose(ft.ic(B, th), ic, rtol=1e-13, atol=0)
            np.testing.assert_allclose(ft.n_value(B, 90 - np.abs(th)), n, rtol=1e-13, atol=0)


def test_bridge_fixed_point_is_the_slow_ramp_limit_of_model2d():
    """The steady state at Ec (K = Kc everywhere) against Model2D.run ramping the current past Ic in 1000 s,
    Ic read where the circuit voltage crosses Ec: 3e-4 measured (a faster ramp sits lower: 2.7e-3 at 100 s).
    Bound 1e-3. Also: 60 elements within 1e-3 of 200."""
    from rebco_ai.em2d import Model2D, Sheet

    fit = senatore.ffj(20.0, extrapolate=True)
    kc = kc_of(fit)
    w = 0.5e-3
    br = Bridge(w, ne=60)
    br200 = Bridge(w, ne=200)
    for B, ang in [(0.0, 0.0), (2.0, 90.0)]:
        ic_fp = br.ic(kc, [B], [ang])[0]
        assert ic_fp == pytest.approx(br200.ic(kc, [B], [ang])[0], rel=1e-3)
        m = Model2D([Sheet((-w / 2, 0.0), (w / 2, 0.0), sheet.PowerLaw(kc, 30.0), group=0, ne=60, grade=0.7)],
                    [dict(circuit=0, weight=1.0)])  # fmt: skip
        a = np.radians(ang)
        m.Bext = lambda t: (B * np.sin(a), -B * np.cos(a))
        tr = 1000.0
        rate = 1.1 * ic_fp / tr
        rec = m.run(lambda t: np.array([rate * t]), t_end=tr, record=list(np.linspace(0.9, 1.1, 21) * tr / 1.1),
                    dI_max=ic_fp / 400, dt_max=tr / 50)  # fmt: skip
        I = np.array([r["I"][0] for r in rec])
        u = np.abs([r["u"][0] for r in rec])
        k = np.searchsorted(u, sheet.EC)
        ic_run = np.exp(np.interp(np.log(sheet.EC), np.log(u[k - 1 : k + 1]), np.log(I[k - 1 : k + 1])))
        assert ic_run == pytest.approx(ic_fp, rel=1e-3)


def test_bridge_sees_the_double_counting():
    """The raw FFJ fit in its own 0.5 mm bridge at 20 K: 0.93 of itself at zero field, perpendicular (step 1 of
    KC_SELF_FIELD.md: 0.931), and back to 1 at 2 T perpendicular; the edge field at Ic is 1.1 T."""
    fit = senatore.ffj(20.0, extrapolate=True)
    br = Bridge(0.5e-3, ne=200)
    ic = br.ic(kc_of(fit), [0.0, 2.0], [0.0, 0.0])
    applied = 100 * 0.5e-3 * fit.ic(np.array([0.0, 2.0]), np.array([-90.0, -90.0]))
    np.testing.assert_allclose(ic / applied, [0.931, 1.0], atol=2e-3)
    K = br.solve(kc_of(fit), [0.0], [0.0])
    assert np.max(np.abs(K @ br._Sn.T)) == pytest.approx(1.09, abs=0.02)


@pytest.mark.parametrize("fn, args", [(fitting.fit_ic, {}), (fitting.fit_n, {"Tc": 88.2}), (fitting.fit_fleiter, {}),
                                      (fitting.fit_pracht, {})])  # fmt: skip
def test_fitters_refuse_to_choose_silently(fn, args):
    data = np.zeros((3, 8))
    with pytest.raises(TypeError, match="D26"):
        fn(data, **args)
    with pytest.raises(TypeError, match="SelfFieldCorrection"):
        fn(data, self_field="corrected", **args)


def test_a_correction_is_tied_to_its_dataset():
    raw = np.ones((4, 8))
    c = fitting.SelfFieldCorrection(raw, np.full(4, 1.1), np.full(4, 1.05), dict(note="test"))
    assert c.data[0, 3] == pytest.approx(1.1) and c.data[0, 4] == pytest.approx(1 / 1.05)
    with pytest.raises(ValueError, match="different dataset"):
        fitting._self_field_data(np.zeros((4, 8)), c, "fit_ic")
    d, kind = fitting._self_field_data(raw.copy(), c, "fit_ic")
    assert kind["kind"] == "self_field_corrected" and d is c.data


@pytest.fixture(scope="module")
def datasets():
    return {ds: rri.load(ds) for ds in ("13708690", "23536374")}


@pytest.mark.parametrize("make, ds", [(senatore.superox, "13708690"), (senatore.ffj, "23536374")])
def test_corrected_fit_round_trip_in_the_bridge(make, ds, datasets):
    """The contract of the correction: the corrected law in the measured bridge reproduces the MEASURED Ic about
    as well as the raw law at the applied field reproduces it. On every 7th point of the fitted range up to
    70 K (T >= 75 K the fits' residual is 8-10 % and dominates). Bounds: the round trip of the full correction
    recorded in the file, and at most the raw fit's own residual on the same points plus 0.5 % (median)."""
    data = datasets[ds]
    w = rri.BRIDGES[ds]["width"]
    br = Bridge(w)
    rows = np.nonzero(fitting._selected_rows(data, [T for T in fitting.temperatures(data) if T <= 70.0]))[0][::7]
    err_c, err_r = [], []
    for T in np.unique(data[rows, 0]):
        r = rows[data[rows, 0] == T]
        d = data[r]
        meas = d[:, 3] * 100 * w
        cor = make(float(T), self_field="corrected", extrapolate=True)
        raw = make(float(T), extrapolate=True)
        err_c.append(np.abs(br.ic(kc_of(cor), d[:, 1], d[:, 2]) / meas - 1))
        err_r.append(np.abs(raw.ic(d[:, 1], d[:, 2] - 90) / d[:, 3] - 1))
    err_c, err_r = np.concatenate(err_c), np.concatenate(err_r)
    assert np.median(err_c) < np.median(err_r) + 0.005
    assert np.percentile(err_c, 95) < np.percentile(err_r, 95) + 0.01
    rt = make(20.0, self_field="corrected").correction["round_trip"]
    assert rt["median"] < 0.03 and rt["p95"] < 0.15


@pytest.mark.parametrize("make", [senatore.superox, senatore.ffj])
def test_corrected_and_raw_agree_where_the_applied_normal_field_dominates(make):
    """Where the applied field's NORMAL component is at least 1 T (above the bridges' edge self field, 0.7-1.1 T
    at 20 K), at 20-70 K, corrected and raw differ by less than twice the raw fit's residual (rms in ln Ic at that
    temperature): two fits to data that agree there, each with that residual, differ by up to about that much
    (measured: 0.1-1.6 %).
    |B| alone is not the measure: at 20 K and 1 T applied 15 deg from the tape plane the normal component is 0.26 T
    and the SuperOx correction is +15 %, measured and fitted alike. The ab peak: see the next test."""
    B = np.array([2.0, 4.0, 8.0])[:, None]
    th = np.array([-90.0, -60.0, -30.0, 30.0, 60.0, 90.0])[None, :]
    Bg, thg = B + 0 * th, th + 0 * B
    sel = Bg * np.abs(np.sin(np.radians(thg))) >= 1.0
    for T in (20.0, 40.0, 70.0):
        raw, cor = make(T), make(T, self_field="corrected")
        rms = np.interp(T, raw._Tg, json.loads(raw_file(make).read_text())["rms"])
        ratio = cor.ic(Bg[sel], thg[sel]) / raw.ic(Bg[sel], thg[sel])
        assert np.max(np.abs(np.log(ratio))) < 2 * rms, (T, ratio)


@pytest.mark.parametrize("make, ds", [(senatore.superox, "13708690"), (senatore.ffj, "23536374")])
def test_the_ab_peak_is_fitted_no_worse_when_corrected(make, ds, datasets):
    """In the ab peak (+-4 deg, >= 2 T, <= 70 K) the correction does not vanish at high field (the self field tilts
    the local field out of a peak 2-3 deg wide), and it is where every fit is weakest: rms in ln Ic 5.9 / 5.0 %
    raw (SuperOx / FFJ), worst points 16-20 %. The corrected fit against the corrected data must do no worse than
    the raw fit against the measured data (measured: 5.5 / 4.6 %), bound 1.1 x the raw rms."""
    data = datasets[ds]
    corr = fitting.load_self_field_correction(ds, data)
    er, ec = [], []
    for T in [t for t in fitting.temperatures(data) if t <= 70.0]:
        raw, cor = make(T), make(T, self_field="corrected")
        m = (data[:, 0] == T) & (data[:, 1] >= 2.0) & (np.abs(data[:, 2] - 90.0) <= 4.0)
        er.append(np.log(raw.ic(data[m, 1], data[m, 2] - 90.0) / data[m, 3]))
        ec.append(np.log(cor.ic(data[m, 1], data[m, 2] - 90.0) / corr.data[m, 3]))
    rms_r, rms_c = (np.sqrt(np.mean(np.concatenate(e) ** 2)) for e in (er, ec))
    assert rms_c < 1.1 * rms_r and rms_r < 0.07


def raw_file(make):
    return DATA_DIR / "fits" / ("pert2_fit.json" if make is senatore.superox else "ffj_23536374_ic.json")


def test_fit_files_and_info_say_what_they_are():
    for make in (senatore.superox, senatore.ffj):
        raw, cor = make(30.0), make(30.0, self_field="corrected")
        assert raw.info()["self_field"]["kind"] == "raw" and raw.params()["kind"] == "raw"
        info = cor.info()["self_field"]
        assert info["kind"] == "self_field_corrected" and info["bridge"]["width_m"] in (1e-3, 0.5e-3)
        assert "SELF-FIELD CORRECTED" in cor.info()["source"]["notes"]
    with pytest.raises(ValueError, match="EXTENDED"):
        senatore.ffj(20.0, extended=True, self_field="corrected")
    with pytest.raises(ValueError, match="self_field must be"):
        senatore.superox(20.0, self_field=True)
    with pytest.raises(ValueError, match="matching pair"):
        senatore.SenatoreFit(20.0, fit_file=DATA_DIR / "fits" / "ffj_23536374_sf_ic.json")


def test_mismatch_check():
    raw = sheet.PowerLawFitN(senatore.ffj(20.0))
    cor = sheet.KcFromFit(senatore.ffj(20.0, self_field="corrected"))
    assert sheet.fit_kind(raw) == "raw" and sheet.fit_kind(cor) == "self_field_corrected"
    assert sheet.fit_kind(sheet.PowerLaw(lambda Bt, Bn, T=None: np.ones_like(Bt))) is None
    assert "counted twice" in sheet.self_field_check(raw, True) and sheet.self_field_check(raw, False) is None
    assert "missing" in sheet.self_field_check(cor, False) and sheet.self_field_check(cor, True) is None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sheet.warn_self_field(raw, True)
    assert len(w) == 1 and issubclass(w[0].category, SelfFieldMismatchWarning)


def test_models_warn_where_fit_and_self_field_do_not_match():
    """``Model2D`` and ``Model3D`` say so at construction (D26): a RAW fit in a model that adds the sheets' own
    field to Kc counts the self field twice; a SELF-FIELD-CORRECTED fit in a model without the self field misses
    it. A matching pair is silent, and so is a law that is not built on a measured fit. One warning per law."""
    from rebco_ai.em2d import Model2D, Sheet
    from rebco_ai.em3d import Model3D, rect_mesh
    from rebco_ai.materials.critical_current import KcKim

    raw = lambda: sheet.PowerLaw(sheet.KcFromFit(senatore.ffj(20.0)), n=25.0)
    cor = lambda: sheet.PowerLaw(sheet.KcFromFit(senatore.ffj(20.0, self_field="corrected")), n=25.0)
    kim = lambda: sheet.PowerLaw(KcKim(2.5e4, 0.05), n=25.0)
    two = lambda law, **kw: Model2D([Sheet((-2e-3, 0.0), (2e-3, 0.0), law, group=0, ne=6), Sheet((-2e-3, 1e-4), (2e-3, 1e-4), law, group=0, ne=6)],
                                    [dict(circuit=0, weight=1.0)], **kw)  # fmt: skip
    three = lambda law, **kw: Model3D(rect_mesh(np.linspace(-2e-3, 2e-3, 5), np.linspace(-4e-3, 4e-3, 7)), law, **kw)

    def caught(make):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            make()
        return [str(x.message) for x in w if issubclass(x.category, SelfFieldMismatchWarning)]

    for make, on, off in ((two, dict(), dict(field_ops=False)), (three, dict(), dict(self_field=False))):
        twice = caught(lambda make=make, on=on: make(raw(), **on))
        assert len(twice) == 1 and "counted twice" in twice[0]
        missing = caught(lambda make=make, off=off: make(cor(), **off))
        assert len(missing) == 1 and "missing" in missing[0]
        assert caught(lambda make=make, on=on: make(cor(), **on)) == []
        assert caught(lambda make=make, off=off: make(raw(), **off)) == []
        assert caught(lambda make=make, on=on: make(kim(), **on)) == []
