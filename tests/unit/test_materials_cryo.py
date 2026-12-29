"""The quench material fits of ``rebco_ai.materials.cryo`` (ROXIE's database, CERN TE-MSC Internal Note 2011-24).

Three kinds of check, none of which needs ROXIE:

- values against numbers computed outside the module, either printed in the note (tables 3 and 5) or worked out
  from its formulas and tables with a separate script and typed in here;
- continuity at every break point of every piecewise fit: where the fit is itself discontinuous, the size of the
  jump is the thing tested, so that a wrong coefficient or sign cannot hide behind a loose bound;
- ranges, vectorisation, the registry and the comparison with the copper fits the toolkit already had.

Tolerances: ``EXACT`` = 1e-12 for a closed form typed twice (round-off only, ARM against x86_64 included);
looser ones are stated where they are used.
"""

import warnings

import numpy as np
import pytest

from rebco_ai.materials import copper, cryo, thermal

EXACT = 1e-12
EPS = 1e-9  # relative step either side of a break point: its effect on a smooth branch is ~1e-8, far below any jump


def close(a, b, rtol=EXACT):
    np.testing.assert_allclose(a, b, rtol=rtol)


def jump(f, Tb, **kw):
    """Relative jump f(Tb+) / f(Tb-) - 1."""
    return float(f(Tb * (1 + EPS), **kw) / f(Tb * (1 - EPS), **kw) - 1.0)


# ------------------------------------------------------------------------------------------------- values


def test_copper_matpro_against_the_notes_tables():
    """Tables 3 and 5 of the note, RRR 100: resistivity in nOhm m to three decimals, conductivity in W/(m K) to one.
    The printed rounding sets the tolerance: 6e-4 nOhm m and 0.06 W/(m K)."""
    T = np.array([4, 20, 50, 75, 100, 150, 200, 300.0])
    rho = {0: [0.153, 0.154, 0.585, 2.004, 3.987, 8.093, 11.579, 16.595], 3: [0.273, 0.274, 0.705, 2.125, 4.108, 8.213, 11.699, 16.716],
           12: [0.631, 0.631, 1.066, 2.487, 4.470, 8.575, 12.061, 17.078]}  # fmt: skip
    k = {0: [599.9, 2283.7, 1004.0, 552.9, 428.3, 394.5, 395.7, 397.5], 3: [332.3, 1415.6, 906.3, 531.8, 418.7, 389.0, 391.6, 394.7],
         12: [157.7, 728.4, 729.9, 485.9, 396.6, 376.0, 381.6, 387.9]}  # fmt: skip
    for B, rho_B in rho.items():
        np.testing.assert_allclose(cryo.rho_cu_matpro(T, 100.0, B) * 1e9, rho_B, atol=6e-4, rtol=0)
        np.testing.assert_allclose(cryo.k_cu_matpro(T, 100.0, B), k[B], atol=0.06, rtol=0)


def test_copper_values():
    """Worked out from the note's eqs. 7-23 and tables 2, 4, 6, 7 (table 7 with +0.0419 in its third row, as the
    program has it) by a separate script."""
    close(cryo.cv_cu_cudi(np.array([4, 20, 77, 200, 400, 700.0])), [830.8367, 69143.7, 1762378.7259, 3190500.0, 3555920.0, 3820866.6], 1e-9)
    close(cryo.cv_cu_nist(np.array([4, 20, 77, 300, 500.0])), [890.9904994227395, 67254.41322437557, 1755451.0418218682,
                                                               3489037.542113877, 3655680.0])  # fmt: skip
    # MATPRO: Debye formula at 4 K; table between 70 K (173) and 80 K (205), and its 300 K point (386 J/(kg K))
    close(cryo.cv_cu_matpro(np.array([4.0, 77.0, 300.0])), [8960 * (10.8e-3 * 4 + 30.6e3 * (4 / 344.5) ** 3), 8960 * 195.4, 8960 * 386.0])
    close(cryo.rho_cu_nist(np.array([4, 77, 300.0]), 100.0), [1.5530859204618862e-10, 2.0609136039607538e-09, 1.7457669276835583e-08])
    # in field ROXIE takes log10 x as 0.43429 ln x (off by 1e-6), which the polynomial in the exponent turns into
    # 4e-5 of the resistivity at 4 K and 5 T: hence 1e-4 here
    close(cryo.rho_cu_nist(np.array([4.0, 77.0]), 100.0, np.array([5.0, 8.0])), [3.4392486159536415e-10, 2.277713740459447e-09], 1e-4)
    close(cryo.rho_cu_cudi(np.array([4, 77, 300.0]), 100.0), [1.700043745244827e-10, 2.14273593953773e-09, 1.7445438669953307e-08])
    close(cryo.rho_cu_cudi(4.0, 100.0, 8.0), 5.700043745244827e-10)
    close(cryo.k_cu_nist_b0(np.array([4, 20, 77, 300.0]), 100.0), [630.4311553326953, 2412.0108710082923, 542.1782160813744,
                                                                   400.85977972294165])  # fmt: skip
    close(cryo.k_cu_nist_b0(20.0, 200.0), 3925.9460356064515)
    close(cryo.k_cu_nist(4.0, 100.0, 5.0), 284.68827366126277, 1e-4)
    close(cryo.k_cu_cudi(4.0, 100.0, 5.0), 255.1784237114759)


def test_copper_sanity():
    """Textbook magnitudes: RRR 100 copper is 1.55e-10 Ohm m at 4 K and about 1.7e-8 at room temperature; its heat
    capacity at 300 K is 3.4-3.5e6 J/(m^3 K) from every source; k at 300 K is about 400 W/(m K)."""
    for name, rho in cryo.FITS["copper", "rho"].items():
        assert 1.5e-10 <= rho(4.0, 100.0, 0.0) <= 1.75e-10, name
        assert 1.6e-8 <= rho(300.0, 100.0, 0.0) <= 1.8e-8, name
        assert rho(20.0, 100.0, 8.0) > rho(20.0, 100.0, 0.0), name
    for name, cv in cryo.FITS["copper", "cv"].items():
        assert 3.4e6 <= cv(300.0) <= 3.5e6, name
    for name, k in cryo.FITS["copper", "k"].items():
        assert 390.0 <= k(300.0, 100.0, 0.0) <= 405.0, name
        assert k(20.0, 100.0, 8.0) < k(20.0, 100.0, 0.0), name
    close(cryo.k_cu_cudi(30.0, 150.0, 0.0), cryo.k_cu_nist(30.0, 150.0, 0.0))  # the same zero-field fit


def test_superconductor_values():
    """From tables 8, 9, 10 and eqs. 24-28 of the note (beta = 1.241e-3 J/(kg K^4) and table 10 read from a7 down to
    a0, as the program has them), by a separate script and by hand."""
    T = np.array([20, 40, 100, 300, 600.0])
    close(cryo.cv_nbti_cudi(T, superconducting=False), [148480.0, 823126.2, 2103200.0, 2702830.0, 2930780.0], 1e-9)
    close(cryo.cv_nbti_cudi(4.0, 5.0, Tc0=9.2), 49.1 * 64 + 64 * 5 * 4)
    close(cryo.cv_nbti_matpro(4.0, 5.0, Tc0=9.2, Bc20=14.5), 3850.041307200001)
    # normal state: Debye-Sommerfeld form at 5 K; table between 70 K (242) and 80 K (270 J/(kg K))
    close(cryo.cv_nbti_matpro(np.array([5.0, 77.0]), superconducting=False), [7294.0, 5600 * 261.6])
    close(cryo.cv_nb3sn_cudi(np.array([10, 100, 250, 500.0]), superconducting=False), [22640.0, 1068043.0, 1400076.0, 1415377.0], 1e-9)
    close(cryo.cv_nb3sn_cudi(4.0, 10.0, Tc0=16.0), 3532.8157103619496)
    close(cryo.cv_nb3sn_matpro(np.array([10, 50, 100, 300, 500.0]), superconducting=False),
          [23457.95, 738529.9709862816, 1487494.7284973564, 2175222.5302079776, 2292453.0])  # fmt: skip
    close(cryo.cv_nb3sn_matpro(4.0, 10.0, Tc0=16.0, Bc20=28.0), 3401.5983714285717)


def test_nb3sn_matpro_follows_the_data_it_was_fitted_to():
    """Knapp, Bader and Fisk's specific heat as tabulated with the fit (J/(kg K)): the note quotes 5 % as the largest
    error of the fit. This is what fixes the order of table 10, which the note prints reversed."""
    T = np.array([20, 30, 50, 100, 200, 300, 400.0])
    data = np.array([12.681, 31.703, 82.226, 165.258, 226.550, 243.357, 251.107])
    np.testing.assert_allclose(cryo.cv_nb3sn_matpro(T, superconducting=False) / 8950.0, data, rtol=0.05)


def test_insulation_and_filler_values():
    """From tables 11-16 of the note by a separate script. The Rule-Smith-Sparks values use the note's eight-digit
    coefficients where the program keeps four or five: they agree to 1.5e-4, so 2e-4 here."""
    T = np.array([4, 77, 300.0])
    close(cryo.cv_kapton_nist(T), [1124.0212764746516, 480180.1736275651, 1071460.839554502])
    close(cryo.k_kapton_nist(np.array([2, 10, 77, 300.0])), [0.007, 0.023453626245486338, 0.12552190401115523, 0.19187175883370886])
    Tr = np.array([4.2, 77, 300.0])
    close(cryo.k_kapton_h_rule(Tr), [0.009294328417365806, 0.1256898620995358, 0.189118378221105], 2e-4)
    close(cryo.k_kapton_hn_rule(Tr), [0.011944917282773247, 0.1918360380433634, 0.376289984055741], 2e-4)
    close(cryo.cv_g10_nist(T), [3926.9509273203453, 466258.9884287814, 1945550.8130299496])
    close(cryo.cv_g10_fermi(T), [633.9861249288826, 601954.0446875391, 2010650.0611214484])
    Tk = np.array([20, 77, 300.0])
    close(cryo.k_g10_nist(Tk), [0.15642186966596913, 0.27996541317078194, 0.6079827547310506])
    close(cryo.k_g10_nist(Tk, "parallel"), [0.1981725739025871, 0.38582223255084036, 0.8636378417363256])
    # tables: a point, and a point between two entries, worked out by hand
    close(cryo.cv_helium(np.array([2.0, 4.6, 5.7])), [5244.4 * 147.34, 3176.0 * 152.74, 0.5 * (3595.2 + 3750.3) * 0.5 * (152.06 + 149.64)])
    close(cryo.cv_steel_fnal(np.array([77.0, 300.0])), [7930 * (121 + 7 / 30 * 95), 7930 * 447.0])
    close(cryo.cv_epoxy_matpro(np.array([77.0, 300.0])), [1200 * (280 + 27 / 30 * 140), 1200 * 1357.0])
    close(cryo.cv_resin_legacy(np.array([4.0, 300.0, 500.0])), [1948 * 0.96206, 1948 * 897.94887, 1948 * 897.94887])
    close(cryo.k_glass_legacy(np.array([4.0, 7.5, 300.0])), [0.06107, 0.096187, 0.59403])


def test_insulation_sanity():
    """Orders of magnitude and the relations the note states (sections 6 and 7)."""
    assert 0.9e6 < cryo.cv_kapton_nist(300.0) < 1.2e6
    assert 0.1 < cryo.k_kapton_nist(300.0) < 0.25
    assert cryo.k_kapton_hn_rule(300.0) > 1.5 * cryo.k_kapton_h_rule(300.0)
    close(cryo.k_kapton_h_rule(np.array([20, 100, 300.0])), cryo.k_kapton_nist(np.array([20, 100, 300.0])), 0.15)  # "practically the same"
    assert cryo.cv_g10_nist(4.0) > 3.0 * cryo.cv_g10_cryocomp(4.0)  # "at 4 K more than 3 times"
    assert 1.08 < cryo.cv_g10_fermi(100.0) / cryo.cv_g10_cryocomp(100.0) < 1.25  # "over 50 K about 10 % higher": 9-17 %
    for d in ("normal", "parallel"):
        assert cryo.k_g10_cryocomp(100.0, d) > cryo.k_g10_nist(100.0, d)
        assert cryo.k_g10_cryocomp(100.0, "parallel") > cryo.k_g10_cryocomp(100.0, "normal")
    assert 1.2e6 < cryo.cv_epoxy_cryocomp(300.0) < 2.0e6 and 1.2e6 < cryo.cv_epoxy_matpro(300.0) < 2.0e6
    assert 3.4e6 < cryo.cv_steel_fnal(300.0) < 3.7e6
    assert cryo.cv_helium(2.1631) > 1e7 > cryo.cv_helium(4.2) > 4e5  # the lambda peak, and liquid at 4.2 K
    close(cryo.density_helium(4.6), 152.74)


# --------------------------------------------------------------------------------------------- continuity


@pytest.mark.parametrize("f, kw, Tb, expected, atol", [
    # CUDI copper: five break points given to 4-5 digits, so the pieces meet to ~1e-4
    (cryo.cv_cu_cudi, {}, 9.441, -5.7e-5, 2e-6), (cryo.cv_cu_cudi, {}, 31.134, 9.8e-6, 2e-6),
    (cryo.cv_cu_cudi, {}, 123.34, 1.54e-4, 2e-6), (cryo.cv_cu_cudi, {}, 306.12, 4e-7, 2e-6),
    (cryo.cv_cu_cudi, {}, 498.15, 1.33e-5, 2e-6),
    # MATPRO copper: formula 0.8564 against the table's 0.86 J/(kg K)
    (cryo.cv_cu_matpro, {}, 10.0, 0.86 / 0.8564344123306601 - 1, 1e-7),
    # NIST copper: ROXIE's line above 300 K was made to meet the polynomial
    (cryo.cv_cu_nist, {}, 300.0, -3.9e-6, 2e-6),
    # CUDI Nb-Ti, normal state: the fit is discontinuous by up to 0.4 %
    (cryo.cv_nbti_cudi, {"superconducting": False}, 28.358, -2.2e-6, 2e-6),
    (cryo.cv_nbti_cudi, {"superconducting": False}, 50.99, 4.037e-3, 2e-6),
    (cryo.cv_nbti_cudi, {"superconducting": False}, 165.8, 1.095e-3, 2e-6),
    (cryo.cv_nbti_cudi, {"superconducting": False}, 496.54, -1.570e-3, 2e-6),
    # MATPRO Nb-Ti, normal state: 4.66 against the table's 4.68 J/(kg K)
    (cryo.cv_nbti_matpro, {"superconducting": False}, 10.0, 4.68 / 4.66 - 1, 1e-7),
    # CUDI Nb3Sn, normal state: continuous to 3e-7
    (cryo.cv_nb3sn_cudi, {"superconducting": False}, 26.113, 0.0, 2e-6),
    (cryo.cv_nb3sn_cudi, {"superconducting": False}, 169.416, 0.0, 2e-6),
    (cryo.cv_nb3sn_cudi, {"superconducting": False}, 300.0, 0.0, 2e-6),
    # MATPRO Nb3Sn: beta was chosen for a smooth join at 20 K; at 400 K the line 234.89 + 0.0425 T meets the fit,
    # which the constant 234.9325 of ROXIE's current source would miss by -6.7 %
    (cryo.cv_nb3sn_matpro, {"superconducting": False}, 20.0, 2.07e-4, 2e-6),
    (cryo.cv_nb3sn_matpro, {"superconducting": False}, 400.0, 4.14e-4, 2e-6),
    # Kapton: CUDI's line below 4.3 K ends at 0.010703, the NIST fit starts at 0.0107028
    (cryo.k_kapton_nist, {}, 4.3, -1.5e-5, 2e-6),
    # G-10: ROXIE's quartic below 10 K ends 0.23 % above the NIST fit; Fermilab's line above 300 K
    (cryo.k_g10_nist, {}, 10.0, -2.325e-3, 2e-6),
    (cryo.cv_g10_fermi, {}, 300.0, 1.34e-4, 2e-6),
])  # fmt: skip
def test_break_points(f, kw, Tb, expected, atol):
    """The relative jump at each break point is the one the coefficients imply (worked out beforehand with a
    separate script), to 2e-6: the finite step either side contributes ~1e-8 times the logarithmic slope."""
    assert jump(f, Tb, **kw) == pytest.approx(expected, abs=atol)


def test_tables_are_continuous_and_held_at_their_ends():
    """A linear table has no jumps: across every tabulated point the value changes by less than 1e-6 over a step of
    2e-9 (helium excepted at its lambda point, where the slope is 4e6 per kelvin: 1e-3). Outside the table the end
    value is held, where ROXIE extrapolates (helium below 1 K) or fails (above 1000 K)."""
    for f, T, tol in ((cryo.cv_cu_matpro, cryo._TH_CU_MATPRO[1:], 1e-6), (cryo.cv_epoxy_matpro, cryo._TH_EPOXY_MATPRO[1:], 1e-6),
                      (cryo.cv_steel_fnal, cryo._T_SS[1:], 1e-6), (cryo.cv_helium, cryo._T_HE, 1e-3),
                      (cryo.cv_resin_legacy, cryo._T_LEGACY[1:], 1e-6), (cryo.k_glass_legacy, cryo._T_LEGACY[1:], 1e-6)):  # fmt: skip
        assert np.max(np.abs(f(T * (1 + EPS)) / f(T * (1 - EPS)) - 1)) < tol, f.__name__
        close(f(5000.0), f(1000.0))
    close(cryo.cv_nbti_matpro(cryo._TH_NBTI_MATPRO[1:] * (1 + EPS), superconducting=False),
          cryo.cv_nbti_matpro(cryo._TH_NBTI_MATPRO[1:] * (1 - EPS), superconducting=False), 1e-6)  # fmt: skip
    close(cryo.cv_helium(0.5), cryo.cv_helium(1.0))


def test_rho_cu_nist_jumps_where_roxie_switches_the_magnetoresistance_on():
    """Below 0.1 T ROXIE has no magnetoresistance, at 0.1 T the Kohler polynomial: a jump of 1.3 % at 4 K and 0.8 %
    at 300 K for RRR 100 (worked out from eqs. 11-13), tested to 1e-4. ``copper.rho_cu`` has no such jump."""
    for T, expected in ((4.0, 0.01294), (20.0, 0.01197), (300.0, 0.00848)):
        j = cryo.rho_cu_nist(T, 100.0, 0.1) / cryo.rho_cu_nist(T, 100.0, 0.0999) - 1
        assert j == pytest.approx(expected, abs=1e-4)
        assert abs(copper.rho_cu(T, 100.0, 0.1) / copper.rho_cu(T, 100.0, 0.0999) - 1) < 1e-4
    close(cryo.rho_cu_nist(20.0, 100.0, -6.0), cryo.rho_cu_nist(20.0, 100.0, 6.0))


def test_superconducting_branch():
    """The superconducting form holds for a conductor that has not quenched and is below Tc0; a quenched one, or one
    above Tc0, takes the normal form. At Tc0 the heat capacity DROPS on warming (the specific-heat jump): by a
    factor 2.5 for the Nb3Sn model at zero field, which is (beta + 3 gamma/Tc0^2) Tc0^2 / (beta Tc0^2 + gamma)."""
    T = np.array([4.0, 8.0, 12.0])
    for f in (cryo.cv_nbti_cudi, cryo.cv_nbti_matpro):
        sc, nc = f(T, 3.0, Tc0=9.2), f(T, 3.0, Tc0=9.2, superconducting=False)
        assert np.all(sc[:2] != nc[:2])
        close(sc[2], nc[2])
        close(f(T, 3.0, Tc0=9.2, superconducting=np.array([True, False, True])), [sc[0], nc[1], nc[2]])
        assert np.all(f(4.0, np.array([0.0, 2.0, 5.0]), Tc0=9.2) == np.sort(f(4.0, np.array([0.0, 2.0, 5.0]), Tc0=9.2)))
    for f in (cryo.cv_nb3sn_cudi, cryo.cv_nb3sn_matpro):
        close(f(17.0, 5.0, Tc0=16.0), f(17.0, 5.0, Tc0=16.0, superconducting=False))
        assert f(10.0, 5.0, Tc0=16.0) != f(10.0, 5.0, Tc0=16.0, superconducting=False)
    Tc0, beta, gamma = 16.0, 1.241e-3, 0.138
    ratio = cryo.cv_nb3sn_matpro(Tc0 * (1 - EPS), 0.0, Tc0=Tc0) / cryo.cv_nb3sn_matpro(Tc0 * (1 + EPS), 0.0, Tc0=Tc0)
    close(ratio, (beta * Tc0**2 + 3 * gamma) / (beta * Tc0**2 + gamma), 1e-7)
    # Bc20 enters MATPRO's forms only, as B/Bc20
    close(cryo.cv_nbti_matpro(4.0, 5.0, Tc0=9.2, Bc20=14.5), cryo.cv_nbti_matpro(4.0, 10.0, Tc0=9.2, Bc20=29.0))
    close(cryo.cv_nb3sn_cudi(4.0, 5.0, Tc0=16.0, Bc20=1.0), cryo.cv_nb3sn_cudi(4.0, 5.0, Tc0=16.0, Bc20=99.0))


# ------------------------------------------------------------------------- against what the toolkit had


def test_against_the_toolkits_own_copper_and_nist_laws():
    """Same NIST polynomials where both exist; the copper transport fits are different fits and differ as stated."""
    T = np.linspace(5.0, 300.0, 200)  # from 5 K: at 4 K the tabulated laws have a kink (T^3 continuation below)
    close(cryo.cv_cu_nist(T), copper.cv_cu(T))  # one set of coefficients
    # resistivity at zero field: ROXIE has 4.48e-7 for P1 P3 = 4.498e-7, so it is up to 0.4 % HIGHER above 50 K
    d = copper.rho_cu(T, 100.0, 0.0) / cryo.rho_cu_nist(T, 100.0, 0.0) - 1
    assert -4.0e-3 < d.min() < -3.5e-3 and d.max() <= 1e-12
    close(copper.rho_cu(T[T < 25], 100.0, 0.0), cryo.rho_cu_nist(T[T < 25], 100.0, 0.0), 1e-6)
    # in field, where the Kohler polynomial is in range, the two agree to the same 0.4 %
    close(copper.rho_cu(T, 100.0, 8.0), cryo.rho_cu_nist(T, 100.0, 8.0), 4e-3)
    # conductivity: NIST's rational fit per RRR against the closed form of Monograph 177, within 3 % for RRR 50-300
    for RRR in (50.0, 100.0, 300.0):
        close(copper.k_cu_nist(T, RRR), cryo.k_cu_nist_b0(T, RRR), 0.03)
    # the tabulated laws of thermal.py interpolate the same polynomials (4000 points per three decades: 1e-5);
    # G-10 there assumes 1850 kg/m^3 against ROXIE's 1948
    close(thermal.Kapton().cv(T), cryo.cv_kapton_nist(T), 1e-5)
    close(thermal.G10().cv(T) * 1948.0 / 1850.0, cryo.cv_g10_nist(T), 1e-5)
    Tk = np.linspace(10.0, 300.0, 100)
    close(thermal.Kapton().k(Tk), cryo.k_kapton_nist(Tk))
    close(thermal.G10("normal").k(Tk), cryo.k_g10_nist(Tk))
    close(thermal.G10("warp").k(Tk), cryo.k_g10_nist(Tk, "parallel"))


# ------------------------------------------------------------------------------- vectorisation, registry


def _call(key, f, T):
    material, prop = key
    if material == "copper" and prop != "cv":
        return f(T, 100.0, 2.0)
    if material in ("nbti", "nb3sn"):
        return f(T, 2.0, Tc0=9.2 if material == "nbti" else 16.0, Bc20=20.0)
    return f(T)


def test_every_fit_is_vectorised_positive_and_documented():
    T = np.geomspace(1.5, 400.0, 60).reshape(3, 20)
    for key, sources in cryo.FITS.items():
        for name, f in sources.items():
            y = _call(key, f, T)
            assert y.shape == T.shape and np.all(np.isfinite(y)) and np.all(y > 0), (key, name)
            close(_call(key, f, T[1, 7]), y[1, 7])
            assert np.ndim(_call(key, f, 20.0)) == 0, (key, name)
            assert f.source.citation and f.source.validity and f.__doc__, (key, name)
    # field and RRR broadcast against temperature
    B = np.array([0.0, 2.0, 8.0])[:, None]
    assert cryo.rho_cu_nist(T[0], 100.0, B).shape == (3, 20)
    assert cryo.cv_nb3sn_cudi(T[0], B, Tc0=16.0).shape == (3, 20)


def test_heat_capacities_rise_with_temperature():
    """In the normal state every heat capacity is monotonic from 2 to 300 K, helium excepted (lambda peak). The
    discontinuous fits pass too: their jumps are upward or smaller than the rise over one step of the grid. One
    exception, a property of the fit: CUDI's two Nb3Sn parabolas peak before they end, at 19902 / (2 x 61.635) =
    161.45 K, 0.30 % above the value at the next break point (169.416 K), and at 4411 / (2 x 7.4636) = 295.5 K,
    1.1e-4 above the constant that follows from 300 K."""
    T = np.linspace(2.0, 300.0, 600)
    for key, sources in cryo.FITS.items():
        if key[1] != "cv" or key[0] == "helium":
            continue
        for name, f in sources.items():
            y = f(T, superconducting=False) if key[0] in ("nbti", "nb3sn") else f(T)
            falling = ((T[1:] > 161.45) & (T[1:] < 169.9)) | (T[1:] > 295.5) if f is cryo.cv_nb3sn_cudi else np.zeros(599, bool)
            assert np.all(np.diff(y)[~falling] > 0), (key, name)
    normal = lambda t: cryo.cv_nb3sn_cudi(t, superconducting=False)
    assert normal(161.45) / normal(169.416) - 1 == pytest.approx(3.015e-3, abs=2e-6)
    assert normal(295.5) / normal(300.0) - 1 == pytest.approx(1.07e-4, abs=2e-6)


def test_registry():
    assert set(cryo.DEFAULT) == set(cryo.FITS)
    for key, name in cryo.DEFAULT.items():
        assert cryo.fit(*key) is cryo.FITS[key][name]
        if "NIST" in cryo.FITS[key]:  # NIST wherever it has a fit; copper's k and rho: the NIST fits that hold at any RRR and field (D73)
            assert name == {("copper", "k"): "NIST-CLOSED-FORM", ("copper", "rho"): "NIST-CONTINUED"}.get(key, "NIST"), key
    assert cryo.DEFAULT["nbti", "cv"] == "CUDI" and cryo.DEFAULT["nb3sn", "cv"] == "MATPRO"
    assert cryo.fit("copper", "rho", "cudi") is cryo.rho_cu_cudi
    assert cryo.fit("Copper", "RHO") is copper.rho_cu and cryo.fit("Copper", "RHO", "nist") is cryo.rho_cu_nist
    assert cryo.fit("g10", "k", "CryoComp") is cryo.k_g10_cryocomp
    with pytest.raises(KeyError, match="available"):
        cryo.fit("copper", "rho", "CRYOCOMP")
    with pytest.raises(KeyError, match="available"):
        cryo.fit("niobium", "cv")
    with pytest.raises(ValueError, match="direction"):
        cryo.k_g10_nist(77.0, "radial")
    close(cryo.k_g10_cryocomp(77.0, 1), cryo.k_g10_cryocomp(77.0, "parallel"))
    for (material, source), d in cryo.DENSITY.items():
        assert source in cryo.FITS[material, "cv"] and 1000.0 < d < 9000.0


def test_roxie_options():
    """The integers of the QUENCH table of a .cadata file, as roxieQUENCH.f90 dispatches them."""
    for column, options in cryo.ROXIE_OPTIONS.items():
        assert sorted(options) == list(range(1, len(options) + 1)), column
        for sel in options.values():
            assert sel is None or sel[2] in cryo.FITS[sel[:2]], (column, sel)
    # the row "1 NB3SN 3 3 3 3 2 5 4 0 'NIST'" of ROXIE's own example
    row = dict(SCHeatCapa=3, CuHeatCapa=3, CuThermCond=3, CuElecRes=3, InsHeatCapa=2, InsThermCond=5, FillHeatCapa=4)
    got = {c: cryo.roxie_fit(c, o) for c, o in row.items()}
    assert got == dict(SCHeatCapa=cryo.cv_nb3sn_matpro, CuHeatCapa=cryo.cv_cu_nist, CuThermCond=cryo.k_cu_nist,
                       CuElecRes=cryo.rho_cu_nist, InsHeatCapa=cryo.cv_g10_nist, InsThermCond=cryo.k_g10_cryocomp,
                       FillHeatCapa=cryo.cv_epoxy_cryocomp)  # fmt: skip
    assert cryo.roxie_fit("FillHeatCapa", 1) is None
    assert cryo.roxie_fit("FillHeatCapa", 2) is cryo.cv_helium
    assert cryo.roxie_fit("SCHeatCapa", 2.0) is cryo.cv_nbti_cudi
    assert cryo.roxie_fit("HEATINS", 3) is cryo.k_kapton_hn_rule
    with pytest.raises(KeyError, match="no option"):
        cryo.roxie_fit("CuElecRes", 4)


def test_one_copper_for_a_tape_and_a_strand_that_name_none():
    """Until 0.122.31 a sheet's copper was ``copper.py`` and a strand's the registry's ``NIST`` (ROXIE's form): two
    fits both called ``k_cu_nist`` up to 3 % apart, rho 0.4 % apart above 77 K and different below 0.1 T. Since
    then both ask the registry, whose default is k from the closed form (any RRR) and rho continued to zero field
    (DECISIONS D73). The fits of ``copper.py`` stay sources of their own (0.122.30); ROXIE's choice is named."""
    from rebco_ai.conductors import sheet
    from rebco_ai.conductors.strand import Strand
    from rebco_ai.materials import MaterialRangeWarning

    T = np.array([1.5, 4.0, 4.2, 10.0, 20.0, 40.0, 77.0, 150.0, 300.0, 350.0])
    Tin = T[1:-1]
    assert cryo.DEFAULT["copper", "k"] == "NIST-CLOSED-FORM" and cryo.DEFAULT["copper", "rho"] == "NIST-CONTINUED"
    assert cryo.fit("copper", "rho") is copper.rho_cu and cryo.fit("copper", "k") is cryo.k_cu_closed

    # the default: what a sheet and a strand get are the same functions
    strand = Strand(lambda B, T: 2e9 + 0 * B, 0.825e-3, 1.95, rrr=100.0)
    for RRR in (20.0, 100.0, 300.0, 1000.0):
        cu = thermal.Copper(RRR)
        assert cu.sources == dict(cv="NIST", k="NIST-CLOSED-FORM", rho="NIST-CONTINUED") and cu.name == f"Cu RRR{RRR:g}"
        for B in (0.0, 0.05, 5.0, 12.0):
            np.testing.assert_allclose(cu.k(T, B), strand._fit("copper", "k")(T, RRR, B), rtol=1e-13)
            np.testing.assert_allclose(cu.rho(T, B), strand._fit("copper", "rho")(T, RRR, B), rtol=1e-13)
            np.testing.assert_allclose(cu.rho(T, B), copper.rho_cu(T, RRR, B), rtol=1e-13)  # the sheets' rho has not moved
        np.testing.assert_allclose(cu.k(T), cryo.k_cu_nist_b0(T, RRR), rtol=1e-13)
        # the closed form sits on Wiedemann-Franz with this resistivity at 4 K (residual resistance), at ANY RRR: 1 %
        np.testing.assert_allclose(cu.k(4.0), 2.44e-8 * 4.0 / cu.rho(4.0), rtol=0.01)
    # the heat capacity too, since 0.122.35 (D74), outside 4 to 300 K as well: 2e-4, a law's cv is read from its table
    cu, c_strand = thermal.Copper(100.0), strand._fit("copper", "cv")
    assert c_strand is cryo.cv_cu_nist and cu._fits["cv"] is c_strand
    np.testing.assert_allclose(cu.cv(T), c_strand(T), rtol=2e-4)
    # what moved for a sheet that names none: nothing from 4 to 300 K; below and above, the clamped one is off
    was = thermal.Copper(100.0, source=dict(cv="NIST-CLAMPED"))
    assert was.sources == dict(cv="NIST-CLAMPED", k="NIST-CLOSED-FORM", rho="NIST-CONTINUED")
    np.testing.assert_allclose(was.cv(Tin[1:]), cu.cv(Tin[1:]), rtol=1e-5)  # from 4.2 K: the clamped table has a kink at 4 K
    assert 1.8 < was.cv(1.9) / cu.cv(1.9) < 1.9 and 0.975 < was.cv(400.0) / cu.cv(400.0) < 0.979
    # the enthalpy from 4 K, which is what a hot spot integrates: 1.2e-3 lower at 350 K, 4e-3 at 400 K
    dh = lambda law, T1: float(law.h(T1) - law.h(4.0))
    assert abs(dh(was, 300.0) / dh(cu, 300.0) - 1.0) < 1e-6
    assert 0.9985 < dh(was, 350.0) / dh(cu, 350.0) < 0.9992 and 0.9955 < dh(was, 400.0) / dh(cu, 400.0) < 0.9965
    # in a field the conductivity falls with the magnetoresistance, and has no step at 0.1 T (ROXIE's form: 1.3 % at 4.2 K)
    k = cryo.fit("copper", "k")
    assert abs(k(4.2, 100.0, 0.1001) / k(4.2, 100.0, 0.0999) - 1.0) < 1e-4 < abs(cryo.k_cu_nist(4.2, 100.0, 0.1001) / cryo.k_cu_nist(4.2, 100.0, 0.0999) - 1.0)

    # the sheets' copper before 0.122.31, by name: NIST's rational fit, to round-off the function of copper.py
    old = thermal.Copper(100.0, source=dict(k="NIST-RATIONAL"))
    assert old.sources == dict(cv="NIST", k="NIST-RATIONAL", rho="NIST-CONTINUED") and "NIST-RATIONAL" in old.name
    np.testing.assert_allclose(old.k(T), copper.k_cu_nist(T, 100.0), rtol=1e-13)
    np.testing.assert_allclose(old.k(T, 5.0), copper.k_cu_nist(T, 100.0) * copper.rho_cu(T, 100.0, 0.0) / copper.rho_cu(T, 100.0, 5.0), rtol=1e-13)
    np.testing.assert_allclose(cryo.fit("copper", "cv", "nist-clamped")(T), copper.cv_cu(np.clip(T, 4.0, 300.0)) * np.where(T < 4.0, T / 4.0, 1.0), rtol=1e-13)
    # what moved for a sheet that names none: k by up to 3 % for RRR 50 to 500
    for RRR in (50.0, 100.0, 300.0, 500.0):
        d = thermal.Copper(RRR).k(Tin) / thermal.Copper(RRR, source=dict(k="NIST-RATIONAL")).k(Tin) - 1.0
        assert 0.002 < np.max(np.abs(d)) < 0.035, (RRR, d)
    # outside RRR 50 to 500 the rational fit is held at its border, and says so since 0.122.31: 2.5 times too high
    with pytest.warns(MaterialRangeWarning, match="RRR 50 to 500"):
        k20 = thermal.Copper(20.0, source=dict(k="NIST-RATIONAL")).k(4.0)
    assert 2.4 < k20 / thermal.Copper(20.0).k(4.0) < 2.6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copper.k_cu_nist(20.0, 50.0), copper.k_cu_nist(20.0, 500.0), thermal.Copper(20.0).k(4.0)

    # ROXIE's copper, by name, on either side
    rox = thermal.Copper(100.0, source="NIST")
    assert rox.sources == dict(cv="NIST", k="NIST", rho="NIST") and "Monograph 177" in rox.source.citation
    assert cryo.copper_sources(cryo.COPPER_ROXIE) == rox.sources
    np.testing.assert_allclose(rox.k(Tin, 5.0), cryo.k_cu_nist(Tin, 100.0, 5.0), rtol=1e-13)
    np.testing.assert_allclose(rox.rho(Tin, 5.0), cryo.rho_cu_nist(Tin, 100.0, 5.0), rtol=1e-13)
    s_rox = Strand(lambda B, T: 2e9 + 0 * B, 0.825e-3, 1.95, rrr=100.0, sources=cryo.COPPER_ROXIE)
    assert s_rox._fit("copper", "rho") is cryo.rho_cu_nist and s_rox._fit("copper", "k") is cryo.k_cu_nist
    # the enthalpy is the integral of the chosen cv (the table is built from it): 1e-3, the table's own accuracy
    dh = rox.h(np.array([50.0])) - rox.h(np.array([20.0]))
    Tq = np.linspace(20.0, 50.0, 3001)
    np.testing.assert_allclose(dh, np.sum(0.5 * (cryo.cv_cu_nist(Tq)[1:] + cryo.cv_cu_nist(Tq)[:-1]) * np.diff(Tq)), rtol=1e-3)

    # one property named: the others stay; a wrong name or property is refused
    assert thermal.Copper(100.0, source=dict(rho="CUDI")).sources == dict(cv="NIST", k="NIST-CLOSED-FORM", rho="CUDI")
    for bad in ("NIST-RATIONAL", dict(k="WIEDEMANN"), dict(density="NIST"), {("nbti", "cv"): "CUDI"}):
        with pytest.raises(KeyError):
            thermal.Copper(100.0, source=bad)

    # the sheet laws: the resistivity by source; with none it is copper.rho_cu, as it always was
    Bt, Bn, Te = np.array([0.0, 3.0]), np.array([0.0, 4.0]), np.array([20.0, 150.0])
    for src, f in ((None, copper.rho_cu), ("NIST", cryo.rho_cu_nist), ("CUDI", cryo.rho_cu_cudi)):
        ohm = sheet.OhmicT.copper(2e-5, 100.0, 20.0, source=src)
        np.testing.assert_allclose(ohm.aux(Bt, Bn, Te), f(Te, 100.0, np.hypot(Bt, Bn)) / 2e-5, rtol=1e-13)
        assert ohm.source is f.source
        stab = sheet.Stabilised(lambda Bt, Bn, T: np.ones(np.shape(Bt)), 30.0, 2e-5, 100.0, 20.0, source=src)
        np.testing.assert_allclose(stab.aux(Bt, Bn, Te), 2e-5 / f(Te, 100.0, np.hypot(Bt, Bn)), rtol=1e-13)
