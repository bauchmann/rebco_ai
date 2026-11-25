"""Copper and thermal laws against the old code's values (see test_materials_ic.py for the reference file and
the tolerance), plus checks that do not depend on the old code."""

import json
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.materials import copper, thermal

REF = json.loads((Path(__file__).parent / "data" / "materials_reference.json").read_text())
T = np.array(REF["T"])
close = lambda a, b, rtol=1e-10: np.testing.assert_allclose(a, b, rtol=rtol)

LAWS = dict(
    Const=lambda: thermal.Const(k=3.0, cv=2.0e3),
    Debye3=lambda: thermal.Debye3(a=0.7, k=1.5),
    Copper100=lambda: thermal.Copper(100.0),
    Copper58=lambda: thermal.Copper(58.0),
    Hastelloy=thermal.Hastelloy,
    G10_normal=lambda: thermal.G10("normal"),
    G10_warp=lambda: thermal.G10("warp"),
    SS316=thermal.SS316,
    Kapton=thermal.Kapton,
    Layup=lambda: thermal.Layup([(40e-6, thermal.Copper(58.0)), (60e-6, thermal.Hastelloy()), (25e-6, thermal.Kapton())]),
)


def test_copper_functions_match_the_old_code():
    for key, v in REF["rho_cu"].items():
        R, B = map(float, key.split("_"))
        close(copper.rho_cu(T, R, B), v)
    close(copper.cv_cu(T), REF["cv_cu"])
    for key, v in REF["k_cu_nist"].items():
        close(copper.k_cu_nist(T, float(key)), v)
    close(thermal.cv_hastelloy(T), REF["cv_hast"])


@pytest.mark.parametrize("name", LAWS)
def test_thermal_laws_match_the_old_code(name):
    law, r = LAWS[name](), REF["thermal"][name]
    close(law.cv(T), r["cv"])
    close(law.h(T), r["h"])
    close(law.k(T) * np.ones_like(T), r["k0"])
    close(law.k(T, 5.0) * np.ones_like(T), r["k5"])
    close(law.T_of_h(np.array(r["h"])), r["T_of_h"])
    if "k_perp" in r:
        close(law.k_perp(T, 5.0), r["k_perp"])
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
