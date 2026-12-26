"""The Pracht form (``materials.pracht``) against an independent scalar implementation of slide 17's formula,
and the shipped fits against their data."""

import json
import math

import numpy as np
import pytest

from rebco_ai.conductors import sheet
from rebco_ai.materials import fitting, pracht, rri, senatore


def _slide17_scalar(P, T, B, th):
    """The formula of slide 17 written out once more, point by point, with the module's stated choices for what
    the slide does not give (sigmoid map, Lorentzian kernels, skew x exp(a tanh(x/w)/2))."""
    t = T / P["Tc"]
    if t >= 1.0:
        return 0.0
    x = (th - P["theta_ab"] + 90.0) % 180.0 - 90.0
    xs = x * math.exp(0.5 * P["skew"] * math.tanh(x / P["w"]))
    kab = 1.0 / (1.0 + (xs / P["w"]) ** 2)
    xc = (th - P["theta_ab"] - 90.0 + 90.0) % 180.0 - 90.0
    kc = 1.0 / (1.0 + (xc / P["w_c"]) ** 2)
    c2 = math.cos(2.0 * math.radians(th))
    total = 0.0
    for i in (1, 2):
        X = {}
        for name in pracht.COEFS:
            z = P[f"{name}{i}_1"] + P[f"{name}{i}_cos2"] * c2
            if (i, name) not in pracht.NO_KERNEL:
                z += P[f"{name}{i}_Kab"] * kab + P[f"{name}{i}_Kc"] * kc
            lo, hi = pracht.RANGES[name]
            X[name] = lo + (hi - lo) / (1.0 + math.exp(-z))
        ic0 = 10.0 ** X["A"] * (1.0 - t ** X["a"]) ** X["g"]
        B0 = X["Bfl"] + X["Bb"] * (1.0 - t ** X["m"]) ** X["s"]
        alpha = X["aH"] + (X["aL"] - X["aH"]) / (1.0 + math.exp((t - X["tA"]) / X["wA"]))
        total += ic0 * (1.0 + B / B0) ** (-alpha)
    eps = math.sqrt(math.cos(math.radians(th)) ** 2 + math.sin(math.radians(th)) ** 2 / P["gamma"] ** 2)
    b = B * eps / (P["Birr0"] * (1.0 - t) ** P["s_irr"])
    q = P["q_lo"] + P["dq"] / (1.0 + math.exp(-(t - P["t_q"]) / P["w_q"]))
    return total * max(1.0 - b, 0.0) ** q


def test_form_matches_an_independent_scalar_implementation():
    """Vectorised module against the scalar loop, at the slide's start vector and at a perturbed one, over
    4-95 K, 0-20 T and all angles. Same arithmetic in another order: 1e-12."""
    rng = np.random.default_rng(3)
    p0 = pracht.start_from_slide()
    for p in (p0, p0 + rng.normal(0, 0.3, len(p0)) * (np.arange(len(p0)) < len(pracht.weight_names()))):
        P = pracht.unpack(p)
        T = rng.uniform(4.0, 95.0, 300)
        B = rng.uniform(0.0, 20.0, 300)
        th = rng.uniform(-30.0, 250.0, 300)
        vec = pracht.ic_per_width(P, T, B, th)
        ref = np.array([_slide17_scalar(P, *v) for v in zip(T, B, th)])
        np.testing.assert_allclose(vec, ref, rtol=1e-12, atol=1e-300)
        assert np.all(vec[T >= P["Tc"]] == 0.0) and np.any(vec > 0)


def test_parameter_count_is_the_slides():
    assert len(pracht.weight_names()) + len(pracht.ANGULAR) == 88


@pytest.mark.parametrize("make, ds", [(pracht.ffj, "23536374"), (pracht.superox, "13708690")])
@pytest.mark.parametrize("kind", ["raw", "corrected"])
def test_shipped_fits_follow_their_data(make, ds, kind):
    """The talk's measures on the data each fit was made from. Raw: against the measured points. Corrected:
    against the corrected points. Bounds are the shipped fits' own values plus 10 % (relative), so a change of
    the fit or the form shows."""
    data = rri.load(ds)
    sf = "raw" if kind == "raw" else fitting.load_self_field_correction(ds, data)
    d = data if kind == "raw" else sf.data
    m = fitting._selected_rows(d, fitting.temperatures(d))
    fit = make(40.0, self_field=kind)
    P = fit._P
    rel = np.abs(pracht.ic_per_width(P, d[m, 0], d[m, 1], d[m, 2]) / d[m, 3] - 1.0)
    rec = json.loads(fit_file_of(make, kind).read_text())
    assert np.median(rel) == pytest.approx(rec["median"], rel=1e-6)
    assert np.percentile(rel, 95) == pytest.approx(rec["p95"], rel=1e-6)
    assert rec["median"] < 0.05 and rec["p95"] < 0.35
    assert fit.info()["self_field"]["kind"] == ("raw" if kind == "raw" else "self_field_corrected")


def fit_file_of(make, kind):
    from rebco_ai.materials import DATA_DIR

    stem = "ffj_23536374" if make is pracht.ffj else "superox_13708690"
    return DATA_DIR / "fits" / f"{stem}_pracht{'' if kind == 'raw' else '_sf'}.json"


def test_pracht_fit_works_through_the_sheet_adapter_and_guards_its_range():
    fit = pracht.ffj(20.0)
    law = sheet.KcFromFit(fit, signed=True)
    Bt, Bn = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    np.testing.assert_allclose(law(Bt, Bn), 100.0 * fit.ic(np.array([1.0, 1.0]), np.array([0.0, 90.0])), rtol=1e-12)
    assert np.all(fit.n_value(np.array([1.0]), np.array([0.0])) > 1.0)
    with pytest.raises(ValueError, match="above the fitted range"):
        fit.ic(np.array([12.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="outside the fitted range"):
        pracht.ffj(4.2)
    assert pracht.ffj(4.2, extrapolate=True).ic(np.array([12.0]), np.array([0.0]))[0] > 0
    with pytest.raises(ValueError, match="self_field"):
        pracht.ffj(20.0, self_field="yes")


@pytest.mark.parametrize("make, T_low", [(senatore.ffj, 20.0), (senatore.superox, 15.0), (pracht.ffj, 20.0), (pracht.superox, 15.0)])
def test_held_n_temperature_is_recorded(make, T_low):
    """Below the data the n model's temperature terms are held at the lowest data temperature (KNOWN_ISSUES
    0.57.0): the n there is the same as at that temperature for the same Kc, and params/info say so."""
    cold, edge, inside = make(4.2, extrapolate=True), make(T_low), make(40.0)
    kc = np.array([1e5, 3e5])
    np.testing.assert_allclose(cold.n_from_sigma(kc), edge.n_from_sigma(kc), rtol=1e-12)
    assert cold.params()["n_T_held"] == pytest.approx(T_low)
    assert cold.info()["parameters"]["n_T_held"] == pytest.approx(T_low)
    assert edge.params()["n_T_held"] is None and inside.params()["n_T_held"] is None
