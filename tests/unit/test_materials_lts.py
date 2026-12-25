"""The Nb-Ti and Nb3Sn critical surfaces (``materials.lts``) against their papers: the normalisation of every published
parameter set, the laws' own inverses, their ends, and a value worked out by hand."""

import numpy as np
import pytest

from rebco_ai.materials.lts import NBTI_SETS, Nb3Sn, NbTi


@pytest.mark.parametrize("name", NBTI_SETS)
def test_published_nbti_sets_are_normalised_at_5_T_and_4p2_K(name):
    """The fits are of Jc / Jc(5 T, 4.2 K): 1 there within the fit's standard deviation (5 % at most, table 2).
    A misread digit of the table would show here."""
    assert NbTi.published(name, 3e9).jc(5.0, 4.2) == pytest.approx(3e9, rel=0.05)


def test_nbti_by_hand():
    """t^1.7 = 1/4 and b = 1/2 by construction: Jc = Jref C0 / B 0.5^(a + b) 0.75^g."""
    law = NbTi(1e9, 27.04, 0.57, 0.9, 2.32, Bc20=14.5, Tc0=9.2)
    T, B = 9.2 * 0.25 ** (1 / 1.7), 0.5 * 14.5 * 0.75
    assert law.jc(B, T) == pytest.approx(1e9 * 27.04 / B * 0.5**1.47 * 0.75**2.32, rel=1e-12)


ITER = dict(C=16.4e9, Bc20max=32.0, Tc0max=16.0, p=0.6, q=2.0, Ca1=45.0, Ca2=4.0, eps0a=0.0025)  # made up, of the usual size


@pytest.mark.parametrize("law", [NbTi.published("lhc_outer", 3e9), Nb3Sn(**ITER), Nb3Sn(**ITER, strain=-0.003)])
def test_critical_surface_closes(law):
    """Bc2 and Tc are each other's inverse; Jc falls with B and T, is zero beyond the surface, and Tcs inverts it."""
    B = np.array([1.0, 5.0, 9.0])
    np.testing.assert_allclose(law.bc2(law.tc(B)), B, rtol=1e-12)
    assert np.all(law.jc(law.bc2(4.2) * np.array([1.0, 1.5]), 4.2) == 0.0) and law.jc(1.0, 30.0) == 0.0
    J = law.jc(B, 4.2)
    assert np.all(np.diff(J) < 0.0) and np.all(law.jc(B, 5.0) < J)
    np.testing.assert_allclose(law.tcs(B, J), 4.2, rtol=1e-9)
    assert np.isnan(law.tcs(5.0, 1.01 * law.jc(5.0, 0.0)))


def test_nb3sn_strain_function_has_its_maximum_one_at_zero_strain():
    """Properties the paper's equations (5) and (6) must have: s(0) = 1 and s'(0) = 0 (this is what esh is for)."""
    law = Nb3Sn(**ITER)
    assert law.strain_function(0.0) == pytest.approx(1.0, abs=1e-14)
    h = 1e-6
    assert abs(law.strain_function(h) - law.strain_function(-h)) / (2 * h) < 1e-6
    assert law.strain_function(-0.003) < 1.0 and law.strain_function(0.003) < 1.0
    assert Nb3Sn(**ITER, strain=0.002, eps_max=0.002).s == pytest.approx(1.0, abs=1e-14)


def test_refusals_and_provenance():
    law = NbTi.published("lhc_outer", 3e9)
    with pytest.raises(ValueError, match="Beps"):
        law.jc(0.0, 4.2)
    assert np.isfinite(NbTi.published("lhc_outer", 3e9, Beps=0.05).jc(0.0, 4.2))
    with pytest.raises(ValueError, match="-0.8 %"):
        Nb3Sn(**ITER, strain=-0.01)
    assert "Bottura" in law.info()["source"]["citation"] and law.info()["parameters"]["C0"] == 27.04
