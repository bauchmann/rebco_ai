"""Copper and thermal laws against the old code's values (see test_materials_ic.py for the reference file and
the tolerance), plus checks that do not depend on the old code."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.materials import MaterialRangeWarning, copper, thermal

REF = json.loads((Path(__file__).parent / "data" / "materials_reference.json").read_text())
T = np.array(REF["T"])
close = lambda a, b, rtol=1e-10: np.testing.assert_allclose(a, b, rtol=rtol)

OLD_CU = dict(k="NIST-RATIONAL", cv="NIST-CLAMPED")  # the old code's copper: the sheets' default k until 0.122.31 (D73) and cv until 0.122.35 (D74)
LAWS = dict(
    Const=lambda: thermal.Const(k=3.0, cv=2.0e3),
    Debye3=lambda: thermal.Debye3(a=0.7, k=1.5),
    Copper100=lambda: thermal.Copper(100.0, source=OLD_CU),
    Copper58=lambda: thermal.Copper(58.0, source=OLD_CU),
    Hastelloy=thermal.Hastelloy,
    G10_normal=lambda: thermal.G10("normal"),
    G10_warp=lambda: thermal.G10("warp"),
    SS316=thermal.SS316,
    Kapton=thermal.Kapton,
    Layup=lambda: thermal.Layup([(40e-6, thermal.Copper(58.0, source=OLD_CU)), (60e-6, thermal.Hastelloy()), (25e-6, thermal.Kapton())]),
)


def test_copper_functions_match_the_old_code():
    for key, v in REF["rho_cu"].items():
        R, B = map(float, key.split("_"))
        got, v = copper.rho_cu(T, R, B), np.asarray(v)
        inside = 1.553e-8 * B / copper.rho_cu(T, R, 0.0) >= 10.0**copper._KOHLER_AMIN  # where the Kohler fit is used as it is
        close(got[inside], v[inside])
        # below the fit's minimum the old code followed the polynomial up again; there this code is lower, by little here
        assert np.all(got[~inside] <= v[~inside] * (1 + 1e-12)) and np.all(got[~inside] > 0.99 * v[~inside])
        assert inside.any() or B == 0.0 or R < 60.0
    close(copper.cv_cu(T), REF["cv_cu"])
    for key, v in REF["k_cu_nist"].items():
        with warnings.catch_warnings():  # the reference has RRR 30 and 800, where the fit is held at 50 and 500 and warns since 0.122.31
            warnings.simplefilter("ignore", MaterialRangeWarning)
            close(copper.k_cu_nist(T, float(key)), v)
    close(thermal.cv_hastelloy(T), REF["cv_hast"])


@pytest.mark.parametrize("name", LAWS)
def test_thermal_laws_match_the_old_code(name):
    law, r = LAWS[name](), REF["thermal"][name]
    close(law.cv(T), r["cv"])
    close(law.h(T), r["h"])
    if name not in ("Hastelloy", "Layup"):  # Hastelloy k is now the measured one: test_hastelloy_k_is_the_measured_one
        close(law.k(T) * np.ones_like(T), r["k0"])
        close(law.k(T, 5.0) * np.ones_like(T), r["k5"])
        if "k_perp" in r:
            close(law.k_perp(T, 5.0), r["k_perp"])
    close(law.T_of_h(np.array(r["h"])), r["T_of_h"])
    if "rho5" in r:
        close(law.rho(T, 5.0), r["rho5"])


@pytest.mark.parametrize("name", LAWS)
def test_enthalpy_is_the_exact_integral_of_cv(name):
    """The property the enthalpy formulation relies on: dh/dT == cv to rounding, and T_of_h inverts h."""
    law = LAWS[name]()
    Tm = np.array([3.3, 11.0, 47.0, 180.0])
    d = 1e-6 * Tm
    close((law.h(Tm + d) - law.h(Tm - d)) / (2 * d), law.cv(Tm), rtol=1e-7)
    close(law.T_of_h(law.h(Tm)), Tm, rtol=1e-12)


def test_debye_law_against_its_analytic_enthalpy():
    law = thermal.Debye3(a=0.7)
    Tm = np.array([2.0, 20.0, 300.0])
    close(law.h(Tm), law.h_exact(Tm), rtol=1e-5)  # the table's interpolation error, as documented


def test_copper_against_textbook_values():
    """Independent of the old code. Room-temperature copper: 1.7e-8 Ohm m, ~400 W/mK, 3.45e6 J/m3K."""
    close(copper.rho_cu(293.0, 100.0), 1.7e-8, rtol=0.03)
    close(copper.k_cu_nist(293.0, 100.0), 400.0, rtol=0.03)
    close(copper.cv_cu(293.0), 3.45e6, rtol=0.02)
    close(copper.rho_cu(4.0, 100.0), 1.553e-8 / 100.0, rtol=0.01)  # residual resistivity
    assert copper.rho_cu(20.0, 100.0, 6.0) > 1.5 * copper.rho_cu(20.0, 100.0, 0.0)  # magnetoresistance


def test_wiedemann_franz_would_overestimate_copper_k():
    """Why k_cu is the NIST fit and thermal_transport.k_cu was not ported (old CLAUDE.md): at 30-50 K,
    L0 T / rho is 1.5-1.8x the measured conductivity."""
    for Tk in (30.0, 50.0):
        wf = 2.44e-8 * Tk / copper.rho_cu(Tk, 100.0)
        assert 1.4 < wf / copper.k_cu_nist(Tk, 100.0) < 1.9


def test_layup_series_and_parallel():
    a, b = thermal.Const(k=100.0, cv=1.0), thermal.Const(k=1.0, cv=3.0)
    lay = thermal.Layup([(1e-3, a), (1e-3, b)])
    close(lay.k(20.0), 50.5)
    close(lay.k_perp(20.0), 2.0 / (1 / 100.0 + 1 / 1.0))
    close(lay.cv(20.0), 2.0)


def test_every_thermal_law_documents_its_source():
    for name, make in LAWS.items():
        info = make().info()
        assert info["source"]["citation"] and info["source"]["validity"], name
        json.dumps(info)


def test_hastelloy_k_is_the_measured_one():
    """k of Hastelloy C-276 from fig. 6 of Lu, Choi, Zhou, J. Appl. Phys. 103, 064908 (2008), replacing the
    research code's unsourced ramp (still in the reference file as r["k0"]), which was low throughout."""
    k = thermal.Hastelloy().k
    for Tq, kq in ((4.0, 0.82), (10.0, 2.28), (20.0, 4.16), (40.0, 6.34), (77.4, 7.76), (199.2, 10.62)):
        np.testing.assert_allclose(k(Tq), kq, rtol=1e-12)
    Tm = np.linspace(2.0, 199.0, 400)
    assert np.all(np.diff(k(Tm)) > -0.02)  # rising, up to the scatter of the measured points near 80 K
    np.testing.assert_allclose(k(4.0 - 1e-9), k(4.0), rtol=1e-6)  # continuous into the T^1.2 law
    kg = lambda t: k(t) - 2.44e-8 * t / 1.228e-6
    assert 1.1 < np.log(kg(10.0) / kg(5.0)) / np.log(2.0) < 1.3  # the paper states T^1.2 below 10 K
    with pytest.warns(MaterialRangeWarning):
        assert k(300.0) == k(199.2) and thermal.Hastelloy.T_range == (4.0, 200.0)  # held above the data
    old = np.array(REF["thermal"]["Hastelloy"]["k0"])
    m = (T >= 20.0) & (T <= 200.0)
    ratio = old[m] / k(T[m])
    assert 0.45 < ratio.min() < 0.56 and ratio.max() < 0.75
    assert "064908" in thermal.Hastelloy().info()["source"]["citation"]


def test_laws_state_their_range_and_flag_what_lies_outside():
    """Thermal laws hold or continue outside their data instead of refusing; in_range() is what the run report
    uses to say so (DECISIONS D12)."""
    Tq = np.array([1.9, 4.0, 150.0, 250.0, 400.0])
    assert thermal.Copper(100.0).in_range(Tq).tolist() == [False, True, True, True, False]
    assert thermal.Hastelloy().in_range(Tq).tolist() == [False, True, True, False, False]
    assert thermal.Kapton().T_range == (4.0, 300.0)
    lay = thermal.Layup([(40e-6, thermal.Copper(58.0)), (60e-6, thermal.Hastelloy())])
    assert lay.T_range == (4.0, 200.0) and thermal.Const().in_range(Tq).all()


def test_copper_magnetoresistance_goes_to_zero_with_the_field():
    """Kohler's rule with NIST's polynomial, which has a minimum at x = 1.553e-8 B / rho = 0.59 and rises again
    below it: the research code followed it there and returned 100 times the resistivity at 1 mT, 80 K, and 2000
    times at 100 K. Now quadratic below the minimum: monotone in B, continuous, zero at zero field."""
    for Tk in (20.0, 80.0, 100.0, 300.0):
        B = np.concatenate([[0.0], np.geomspace(1e-7, 20.0, 400)])
        r = copper.rho_cu(Tk, 50.0, B)
        assert np.all(np.diff(r) >= 0.0) and r[1] / r[0] - 1 < 1e-9
        assert np.max(np.diff(r) / r[:-1]) < 0.05  # no jump between neighbouring fields
    assert copper.rho_cu(100.0, 50.0, 1e-3) / copper.rho_cu(100.0, 50.0, 0.0) - 1 < 1e-6
    x_min = 10.0**copper._KOHLER_AMIN
    Bm = x_min * copper.rho_cu(80.0, 50.0, 0.0) / 1.553e-8
    lo, hi = copper.rho_cu(80.0, 50.0, Bm * (1 - 1e-6)), copper.rho_cu(80.0, 50.0, Bm * (1 + 1e-6))
    assert hi / lo - 1 < 1e-7  # continuous where the two forms meet
    assert copper.rho_cu(80.0, 50.0, 0.5 * Bm) / copper.rho_cu(80.0, 50.0, 0.0) - 1 == pytest.approx(0.25 * (copper.rho_cu(80.0, 50.0, Bm) / copper.rho_cu(80.0, 50.0, 0.0) - 1), rel=1e-6)


def test_hastelloy_k_warns_above_200_K_and_holds_the_value():
    """DECISIONS D30: k above 200 K stays at the last measured value, and saying so is a warning; at and below
    200 K nothing is raised, and the warning does not change the value. Through a Layup it reaches the caller too."""
    k = thermal.Hastelloy().k
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k(np.array([4.0, 77.0, 199.2, 200.0]))
    with pytest.warns(MaterialRangeWarning, match="above 200 K") as rec:
        v = k(np.array([150.0, 250.0, 600.0]))
    assert len(rec) == 1
    np.testing.assert_allclose(v[1:], k(199.2), rtol=0)
    lay = thermal.Layup([(40e-6, thermal.Copper(58.0)), (60e-6, thermal.Hastelloy())])
    with pytest.warns(MaterialRangeWarning):
        lay.k(np.array([300.0]))


def test_one_mixture_law_with_the_layup_and_the_cable_as_its_constructors():
    """``Layup`` (layers by thickness, all conducting) and ``quench.strands.CableLaw`` (shares of a cross-section with
    void, the copper alone conducting) were two classes with the same two sums until 0.122.32; they are constructors
    of ``thermal.Mixture``. Each gives what its own formula gave, to round-off (1e-14: the same sums, with a division
    by 1 or a sum of one term added), and a mixture given the parts directly is the same medium."""
    from rebco_ai.materials import cryo
    from rebco_ai.quench.strands import CableLaw

    Tq, B = np.array([4.5, 10.0, 20.0, 77.0, 150.0, 290.0]), 3.0
    cu, ha, ka = thermal.Copper(58.0), thermal.Hastelloy(), thermal.Kapton()
    layers = [(40e-6, cu), (60e-6, ha), (25e-6, ka)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MaterialRangeWarning)  # Hastelloy's k above 200 K: passed on by the layup, as before
        lay = thermal.Layup(layers)
        t = sum(t for t, _ in layers)
        assert isinstance(lay, thermal.Mixture) and lay.t == t == lay.total
        np.testing.assert_allclose(lay._cv(Tq), sum(t_ * m.cv(Tq) for t_, m in layers) / t, rtol=1e-14)
        np.testing.assert_allclose(lay.k(Tq, B), sum(t_ * m.k(Tq, B) for t_, m in layers) / t, rtol=1e-14)
        np.testing.assert_allclose(lay.k_perp(Tq, B), t / sum(t_ / m.k(Tq, B) for t_, m in layers), rtol=1e-14)
        same = thermal.Mixture([(t_, m.cv) for t_, m in layers], [(t_, m.k) for t_, m in layers])
        np.testing.assert_allclose(same.k(Tq, B), lay.k(Tq, B), rtol=1e-14)
        np.testing.assert_allclose(same.h(Tq), lay.h(Tq), rtol=1e-14)
    assert lay.T_range == (4.0, 200.0) and lay.T_range_cv == (4.0, 300.0) and len(lay.info()["layers"]) == 3
    with pytest.warns(MaterialRangeWarning):
        lay.k(np.array([250.0]))

    # a cable: copper 0.45, superconductor 0.30 of the bare cross-section, the rest void; the copper conducts
    cv_cu, cv_sc, k_cu = cryo.fit("copper", "cv"), lambda T: cryo.cv_nbti_cudi(T, 0.0, superconducting=False), cryo.fit("copper", "k")
    cab = CableLaw([(cv_cu, 0.45), (cv_sc, 0.30)], 0.45, k_cu, 150.0)
    assert isinstance(cab, thermal.Mixture) and cab.total == 1.0 and cab.T_range == (0.0, np.inf)
    np.testing.assert_allclose(cab._cv(Tq), 0.45 * cv_cu(Tq) + 0.30 * cv_sc(Tq), rtol=1e-14)
    np.testing.assert_allclose(cab.k(Tq, B), 0.45 * k_cu(Tq, 150.0, B), rtol=1e-14)
    np.testing.assert_allclose(cab.k_metal(Tq, B), k_cu(Tq, 150.0, B), rtol=1e-14)
    # the void counts: the same parts filling the medium hold and conduct 1 / 0.75 as much per volume
    full = thermal.Mixture([(0.45, cv_cu), (0.30, cv_sc)], [(0.45, lambda T, B: k_cu(T, 150.0, B))])
    np.testing.assert_allclose(full._cv(Tq), cab._cv(Tq) / 0.75, rtol=1e-14)
    np.testing.assert_allclose(full.k(Tq, B), cab.k(Tq, B) / 0.75, rtol=1e-14)
    for bad in (dict(store=[(-0.1, cv_cu)], conduct=[]), dict(store=[], conduct=[])):
        with pytest.raises(ValueError, match="shares"):
            thermal.Mixture(**bad)
