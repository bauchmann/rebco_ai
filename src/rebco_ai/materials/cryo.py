"""Material fits for quench simulation of low-temperature superconducting magnets, by source.

The fits of ROXIE's material database (G. Manfreda, "Review of ROXIE's material properties database for quench
simulation", CERN TE-MSC Internal Note 2011-24, EDMS 1178007), re-implemented from the formulas of the program:
where the note and the program disagree the program is followed, since it corrected the note's misprints. Every
difference between the two, and between two versions of the program, is listed in ``docs/dev/CRYO_MATERIALS.md``.

Units: T in K, B in T (the magnitude is used), SI out. Heat capacities are VOLUMETRIC, J/(m^3 K), which is what
ROXIE returns: specific heat times the density that the source uses (``DENSITY``); the CUDI fits are volumetric
from the start and have no density. Thermal conductivity in W/(m K), resistivity in Ohm m. Arrays in, arrays out.

The community trusts different sources, so every source is kept and the user chooses: ``FITS[(material,
property)]`` maps the source name to the function, ``DEFAULT`` names the source used when none is asked for,
``fit(material, property, source)`` returns the function, and ``ROXIE_OPTIONS`` / ``roxie_fit`` translate the
integers of a ROXIE input.

Nothing is clamped unless the docstring says so: a fit evaluated outside the stated range returns what its formula
gives, as in ROXIE. The tables are held at their end values, where ROXIE extrapolates or fails.

Not the same as ``copper.py``: ``copper.rho_cu`` continues the magnetoresistance to zero field where ROXIE's
switches it off below 0.1 T, and ``copper.k_cu_nist`` is NIST's rational fit per RRR where ROXIE's is the
closed form of NIST Monograph 177. Both pairs are compared in ``tests/unit/test_materials_cryo.py``.

Since 0.122.30 the fits of ``copper.py`` are in the registry too, under names of their own: ``NIST-CONTINUED``
(rho), ``NIST-RATIONAL`` (k) and ``NIST-CLAMPED`` (cv). Until then two functions were both called ``k_cu_nist``
and differed by up to 3 %, and which one a conductor got depended on whether it was a tape or a strand.

**One copper for every conductor that names none, since 0.122.31 (DECISIONS D73):** ``DEFAULT`` for copper is
k ``NIST-CLOSED-FORM`` and rho ``NIST-CONTINUED``, and the sheet models (``thermal.Copper``,
``conductors.sheet.OhmicT.copper``, ``Stabilised``) and the strand models (``conductors.strand.Strand``,
``quench.strands``) both ask this registry. Why these two:

- k: the closed form of NIST Monograph 177 follows the RRR it is given. NIST's rational fit, the sheets' k until
  then, exists for RRR 50 to 500 and is held at the nearest outside: 320 W/(m K) at 4 K for RRR 20, where the
  closed form and L0 T / rho give 126. Inside RRR 50 to 500 the two agree to about 3 %.
- rho: ``copper.rho_cu`` continues the magnetoresistance to zero field, where ROXIE's form (``NIST``) switches it
  off below 0.1 T and steps there by 1.3 % at 4.2 K (RRR 100); and it has P1 P3 = 4.498e-7 where ROXIE has 4.48e-7.

ROXIE's NIST option is ``COPPER_ROXIE`` (``NIST`` for all three). A conductor read from a ROXIE cable database
carries the sources its QUENCH table selects, or ``COPPER_ROXIE`` (``io.roxie.read_cadata``), so a ROXIE input
keeps ROXIE's fits; by hand, ``Strand(sources=COPPER_ROXIE)``. The sheets' copper before 0.122.31 is
``thermal.Copper(RRR, source=dict(k="NIST-RATIONAL"))``.
"""

import numpy as np

from .copper import CP_CU_NIST, CV_CU_SOURCE, DENSITY_CU, K_CU_SOURCE, cv_cu, rho_cu
from .copper import k_cu_nist as _k_cu_rational_b0
from .provenance import Source
from .thermal import CP_G10_NIST, CP_KAPTON_NIST, K_G10_NIST, K_KAPTON_NIST, NIST_URL

NOTE = "CERN TE-MSC Internal Note 2011-24 (EDMS 1178007)"

DENSITY = {  # kg/m^3, the value each source multiplies its specific heat by
    ("copper", "MATPRO"): DENSITY_CU,
    ("copper", "NIST"): DENSITY_CU,  # NIST gives none; 8960 is the common room-temperature value
    ("nbti", "MATPRO"): 5600.0,
    ("nb3sn", "MATPRO"): 8950.0,
    ("kapton", "NIST"): 1420.0,
    ("g10", "NIST"): 1948.0,  # NIST gives none; the CryoComp and Fermilab value is used
    ("g10", "CRYOCOMP"): 1948.0,
    ("g10", "FERMI"): 1948.0,
    ("epoxy", "CRYOCOMP"): 1150.0,
    ("epoxy", "MATPRO"): 1200.0,
    ("steel", "FNAL"): 7930.0,
    ("resin", "LEGACY"): 1948.0,
}


def _documented(citation, validity, url="", notes=""):
    def wrap(f):
        f.source = Source(citation, validity, url=url, notes=notes)
        return f

    return wrap


def _poly(c, x):
    """sum c[n] x^n, lowest power first."""
    return np.polynomial.polynomial.polyval(x, np.asarray(c, float))


def _logpoly(c, T):
    """10^(sum c[n] (log10 T)^n): the NIST form, eq. 4 of the note."""
    return 10.0 ** _poly(c, np.log10(np.asarray(T, float)))


def _pieces(T, breaks, coefs):
    """Piecewise polynomial in T: coefs[i] below breaks[i], coefs[-1] above the last break."""
    T = np.asarray(T, float)
    return np.select([T < b for b in breaks], [_poly(c, T) for c in coefs[:-1]], default=_poly(coefs[-1], T))


# ---------------------------------------------------------------------------------------------------- copper

_CV_CU_CUDI_BREAKS = (9.441, 31.134, 123.34, 306.12, 498.15)
_CV_CU_CUDI = ((2.5631, 101.89, -2.1286, 7.229, -0.0308), (-8250.3, 3469.5, -455.61, 29.871, -0.3045),
               (178432.0, -31595.0, 1508.9, -14.024, 0.0419), (-1.2851e6, 60590.0, -325.52, 0.8419, -8.48e-4),
               (1.028e6, 20363.0, -64.12, 0.09173, -4.80e-5), (3.1823e6, 1003.84, -0.21486, 12e-5))  # fmt: skip


@_documented("CUDI manual (A. Verweij), version of November 2011, as reported in " + NOTE + ", table 7",
             "0-1000 K", notes="Volumetric from the start. Continuous at its five break points to 1.6e-4.")  # fmt: skip
def cv_cu_cudi(T):
    """Volumetric heat capacity of copper, J/(m^3 K): CUDI's piecewise polynomial in T (six ranges, 0-1000 K)."""
    return _pieces(T, _CV_CU_CUDI_BREAKS, _CV_CU_CUDI)


@_documented("CUDI manual (A. Verweij), after M. S. McAshan, 'MIITs integrals for copper and for Nb-46.5wt%Ti', SSC "
             "Laboratory (1988); " + NOTE + ", eq. 14",
             "not stated; RRR defined between 290 K and 4 K",
             notes="Residual term 1.7e-8/RRR (McAshan: 1.545e-8) and a magnetoresistance linear in B, 5e-11 Ohm m/T, "
             "independent of T and RRR. Above the NIST resistivity at low temperature, most of all in field.")  # fmt: skip
def rho_cu_cudi(T, RRR=100.0, B=0.0):
    """Electrical resistivity of copper, Ohm m: rho = 1e-8 (1.7/RRR + 1/(2.32547e9/T^5 + 9.57137e5/T^3 +
    1.62735e2/T) + 0.005 |B|)."""
    T = np.asarray(T, float)
    u = 1.0 / T
    ph = 1.0 / (((2.32547e9 * u * u + 9.57137e5) * u * u + 1.62735e2) * u)
    return 1e-8 * (1.7 / RRR + ph + 0.005 * np.abs(np.asarray(B, float)))


_TH_CU_MATPRO = np.array([10, 12, 15, 16, 18, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 220, 240,
                          260, 280, 300, 500, 1000.0])  # fmt: skip
_CP_CU_MATPRO = np.array([0.86, 1.42, 2.7, 3.4, 5.0, 7.7, 16, 27, 60, 99, 137, 173, 205, 232, 254, 288, 313, 332, 346, 356,
                          364, 371, 376, 381, 386, 408, 408.0])  # fmt: skip


@_documented("MATPRO (L. Rossi, M. Sorbi, CARE-NOTE-2005-018-HHH), from the Bubble chamber group data handbook "
             "(Jensen et al., BNL 1980), VIII-B; " + NOTE + ", eq. 23",
             "1-300 K; table continued to 500 K and held to 1000 K",
             notes="Jump of +0.4 % at 10 K, where the formula (0.8564 J/(kg K)) meets the table (0.86).")  # fmt: skip
def cv_cu_matpro(T):
    """Volumetric heat capacity of copper, J/(m^3 K): density 8960 kg/m^3 times cp = 10.8e-3 T + 30.6e3
    (T/344.5)^3 J/(kg K) up to 10 K (electronic plus Debye), and a table interpolated linearly above."""
    T = np.asarray(T, float)
    low = (10.8e-6 * T + 30.6 * (T / 344.5) ** 3) * 1e3
    return DENSITY_CU * np.where(T <= 10.0, low, np.interp(T, _TH_CU_MATPRO, _CP_CU_MATPRO))


@_documented("MATPRO; F. Broggi, thesis, Milan (1983), formula of Ametrano and Broggi (1996); " + NOTE + ", table 3",
             "1-300 K; RRR defined between 295 K and 4.2 K",
             notes="25-30 % low for RRR > 200 at zero field between 20 and 30 K; unreliable for RRR < 11.")  # fmt: skip
def rho_cu_matpro(T, RRR=100.0, B=0.0):
    """Electrical resistivity of copper, Ohm m: rho0 = 1.53e-8 (1/RRR + exp(0.8 (T - 273)/T)) at zero field, and
    rho = rho0 (1 + x / (a x + b rho0)) with x = 1.53e-8 |B|, a = 3.5136808e-3, b = 380.1501."""
    T = np.asarray(T, float)
    rho273, a, b = 1.53e-8, 0.35136808e-2, 380.1501
    rs0 = rho273 * (1.0 / RRR + np.exp(0.8 * (T - 273.0) / T))
    x = np.abs(np.asarray(B, float)) * rho273
    return rs0 * (x / (a * x + b * rs0) + 1.0)


@_documented("MATPRO; formula of Ametrano and Broggi (1996); " + NOTE + ", table 5", "1-300 K",
             notes="25-30 % low for RRR > 200, B > 10 T, between 15 and 40 K.")  # fmt: skip
def k_cu_matpro(T, RRR=100.0, B=0.0):
    """Thermal conductivity of copper, W/(m K): 1/k = (1 - exp(-T^2.5 / 41630)) / 401 + (0.666 / T) (3e-3
    |B|^0.9 + 1/RRR)."""
    T = np.asarray(T, float)
    a = (1.0 - np.exp(-(T**2.5) / 41630.0)) / 401.0
    b = 0.666 / T * (3.0e-3 * np.abs(np.asarray(B, float)) ** 0.9 + 1.0 / RRR)
    return 1.0 / (a + b)


@_documented("NIST Cryogenic Material Properties, OFHC copper, log-polynomial fit; " + NOTE + ", table 6",
             "4-300 K; above 300 K ROXIE's straight line through 408 J/(kg K) at 500 K", url=NIST_URL,
             notes="Same polynomial as copper.cv_cu, which clamps T to 4-300 K; here it is evaluated as it stands "
             "below 4 K (0.0121 J/(kg K) at 1 K, close to the measured value). The line meets the polynomial at "
             "300 K to 4e-6.")  # fmt: skip
def cv_cu_nist(T):
    """Volumetric heat capacity of copper, J/(m^3 K): density 8960 kg/m^3 times NIST's polynomial in log10 T up to
    300 K, and cp = 361.5 + 0.093 T J/(kg K) above."""
    T = np.asarray(T, float)
    return DENSITY_CU * np.where(T <= 300.0, _logpoly(CP_CU_NIST, np.minimum(T, 300.0)), 361.5 + 0.093 * T)


@_documented("E. S. Drexler, R. P. Reed, N. J. Simon, 'Properties of copper and copper alloys at cryogenic "
             "temperatures', NIST Monograph 177 (1992); " + NOTE + ", eqs. 16-19 and table 4",
             "closed form, range not stated in ROXIE; RRR defined between 273 K and 4 K",
             notes="Not copper.k_cu_nist, which is NIST's rational fit at five RRR values, 4-300 K: the two differ by "
             "up to 2.7 % between 4 and 300 K for RRR 50-300.")  # fmt: skip
def k_cu_nist_b0(T, RRR=100.0):
    """Thermal conductivity of copper at zero field, W/(m K): k = 1/(W0 + Wi + Wi0), W0 = beta/T with beta =
    0.634/RRR, Wi = P1 T^P2 / (1 + P1 P3 T^(P2+P4) exp(-(P5/T)^P6)), Wi0 = P7 Wi W0 / (Wi + W0)."""
    T = np.asarray(T, float)
    beta = 0.634 / RRR
    P1, P2, P3, P4, P5, P6 = 1.754e-8, 2.763, 1102.0, -0.165, 70.0, 1.756
    P7 = 0.838 / (beta / 0.0003) ** 0.1661
    w0 = beta / T
    wi = P1 * T**P2 / (1.0 + P1 * P3 * T ** (P2 + P4) * np.exp(-((P5 / T) ** P6)))
    return 1.0 / (w0 + wi + P7 * wi * w0 / (wi + w0))


@_documented("E. S. Drexler, R. P. Reed, N. J. Simon, NIST Monograph 177 (1992); " + NOTE + ", eqs. 7-13 and table 2",
             "closed form, range not stated in ROXIE; the magnetoresistance polynomial holds for 1.553e-8 |B| / rho "
             "above 0.59",
             notes="ROXIE's constant in the denominator is 4.48e-7 where P1 P3 = 1.171e-17 x 3.841e10 = 4.498e-7 "
             "(table 2 of the note, and copper.rho_cu): up to 0.4 % higher resistivity above 50 K. No "
             "magnetoresistance below 0.1 T, so the resistivity jumps there, by 0.2-1.3 % for RRR 100; above 0.1 T "
             "the polynomial is used below its minimum too, where it rises again (at 300 K below about 0.7 T). "
             "copper.rho_cu continues it quadratically to zero field instead.")  # fmt: skip
def rho_cu_nist(T, RRR=100.0, B=0.0):
    """Electrical resistivity of copper, Ohm m: rho(0) = rho0 + rhoi + rhoi0 with rho0 = 1.553e-8/RRR, rhoi =
    1.171e-17 T^4.49 / (1 + 4.48e-7 T^3.35 exp(-(50/T)^6.428)), rhoi0 = 0.4531 rho0 rhoi / (rho0 + rhoi); for
    |B| >= 0.1 T, rho = rho(0) (1 + 10^a(x)), a a quartic in log10 x, x = 1.553e-8 |B| / rho(0) (Kohler)."""
    T = np.asarray(T, float)
    b = np.abs(np.asarray(B, float))
    rho0 = 1.553e-8 / RRR
    rhoi = 1.171e-17 * T**4.49 / (1.0 + 4.48e-7 * T**3.35 * np.exp(-((50.0 / T) ** 6.428)))
    rho = rho0 + rhoi + 0.4531 * rho0 * rhoi / (rho0 + rhoi)
    lgs = 0.43429 * np.log(1.553e-8 * np.maximum(b, 0.1) / rho)
    corr = 10.0 ** (-2.662 + lgs * (0.3168 + lgs * (0.6229 + lgs * (-0.1839 + lgs * 0.01827))))
    return np.where(b < 0.1, rho, (1.0 + corr) * rho)


@_documented(k_cu_nist_b0.source.citation + ", eq. 21", "as k_cu_nist_b0 and rho_cu_nist")
def k_cu_nist(T, RRR=100.0, B=0.0):
    """Thermal conductivity of copper, W/(m K): k(B) = k(0) rho(0) / rho(B) with NIST's k(0) and resistivity, that
    is Wiedemann-Franz with the Lorenz number of the zero-field pair (the approach of CryoComp)."""
    return k_cu_nist_b0(T, RRR) * rho_cu_nist(T, RRR, 0.0) / rho_cu_nist(T, RRR, B)


@_documented("CUDI manual (A. Verweij); " + NOTE + ", eq. 22", "as k_cu_nist_b0 and rho_cu_cudi",
             notes="Equal to k_cu_nist at zero field.")  # fmt: skip
def k_cu_cudi(T, RRR=100.0, B=0.0):
    """Thermal conductivity of copper, W/(m K): k(B) = k_NIST(0) rho(0) / rho(B) with CUDI's resistivity."""
    return k_cu_nist_b0(T, RRR) * rho_cu_cudi(T, RRR, 0.0) / rho_cu_cudi(T, RRR, B)


# The three below are the copper of ``copper.py`` in the registry's signatures: what ``thermal.Copper`` evaluates
# when no source is named, to round-off (``tests/unit/test_materials_cryo.py``). ``rho`` needs no wrapper:
# ``copper.rho_cu`` has the signature already and is registered as it is.
@_documented(CV_CU_SOURCE.citation, "4-300 K; linear in T below 4 K, held at its 300 K value above",
             notes="The polynomial of cv_cu_nist. Different outside 4-300 K only: below 4 K this one is the 4 K value "
             "times T/4 (electronic), where cv_cu_nist evaluates the polynomial as it stands; above 300 K this one "
             "is constant, where cv_cu_nist follows ROXIE's straight line.")  # fmt: skip
def cv_cu_clamped(T):
    """Volumetric heat capacity of copper, J/(m^3 K), as the sheet models take it (``thermal.Copper``)."""
    T = np.asarray(T, float)
    return cv_cu(np.clip(T, 4.0, 300.0)) * np.where(T < 4.0, T / 4.0, 1.0)


@_documented(K_CU_SOURCE.citation + "; in a field k(B) = k(0) rho(0) / rho(B) with copper.rho_cu", K_CU_SOURCE.validity,
             url=K_CU_SOURCE.url,
             notes="Not k_cu_nist (ROXIE's closed form of NIST Monograph 177): 0.988 to 1.011 of it at RRR 100 "
             "between 4 and 300 K at zero field, 0.990 to 1.018 at RRR 300. The scaling with the magnetoresistance "
             "is exact where conduction is electronic (low T) and overstates the reduction above about 60 K, where "
             "the magnetoresistance is small anyway.")  # fmt: skip
def k_cu_rational(T, RRR=100.0, B=0.0):
    """Thermal conductivity of copper, W/(m K), as the sheet models take it (``thermal.Copper``): NIST's rational
    fit in sqrt(T) per RRR at zero field, scaled by the magnetoresistance of ``copper.rho_cu``."""
    T = np.asarray(T, float)
    k0 = _k_cu_rational_b0(T, RRR)
    B = np.abs(np.asarray(B, float))
    if np.all(B < 1e-6):
        return k0
    return k0 * rho_cu(T, RRR, 0.0) / rho_cu(T, RRR, B)


@_documented(k_cu_nist_b0.source.citation + "; in a field k(B) = k(0) rho(0) / rho(B) with copper.rho_cu",
             "as k_cu_nist_b0; any RRR",
             notes="k_cu_nist with the magnetoresistance of copper.rho_cu in place of rho_cu_nist's: equal to it at "
             "zero field, and without its step at 0.1 T. The default for copper since 0.122.31.")  # fmt: skip
def k_cu_closed(T, RRR=100.0, B=0.0):
    """Thermal conductivity of copper, W/(m K): the closed form of NIST Monograph 177 at zero field
    (``k_cu_nist_b0``, any RRR), scaled by the magnetoresistance of ``copper.rho_cu``, which goes to zero with the
    field."""
    k0 = k_cu_nist_b0(T, RRR)
    B = np.abs(np.asarray(B, float))
    if np.all(B < 1e-6):
        return k0
    return k0 * rho_cu(T, RRR, 0.0) / rho_cu(T, RRR, B)


# ------------------------------------------------------------------------------------------- superconductors
# In ROXIE the superconducting branch applies to a conductor that has NOT yet quenched and is below Tc0, the
# critical temperature at zero field of its critical-current fit, whatever the field: not below Tc(B). Hence the
# argument ``superconducting`` (True: not quenched), which may be an array.


def _sc(T, Tc0, superconducting):
    return np.asarray(superconducting, bool) & (np.asarray(T, float) < Tc0)


_CV_NBTI_CUDI_BREAKS = (28.358, 50.99, 165.8, 496.54)
_CV_NBTI_CUDI = ((0.0, 928.0, 0.0, 16.24), (41383.0, -7846.1, 553.71, 11.9838, -0.2177),
                 (-1.53e6, 83022.0, -716.3, 2.976, -0.00482), (1.24e6, 13706.0, -51.66, 0.09296, -6.29e-5),
                 (2.45e6, 955.5, -0.257))  # fmt: skip


@_documented("CUDI manual (A. Verweij), version of November 2011; " + NOTE + ", table 8", "0-1000 K",
             notes="Volumetric from the start (no density stated). Jumps at the break points of the normal branch: "
             "-2e-6 at 28.358 K, +0.40 % at 50.99 K, +0.11 % at 165.8 K, -0.16 % at 496.54 K.")  # fmt: skip
def cv_nbti_cudi(T, B=0.0, Tc0=9.2, Bc20=None, superconducting=True):
    """Volumetric heat capacity of Nb-Ti, J/(m^3 K). Superconducting (not quenched and T < Tc0): 49.1 T^3 + 64 |B|
    T. Normal: 16.24 T^3 + 928 T up to 28.358 K, then CUDI's piecewise polynomial to 1000 K. Bc20 is not used."""
    T = np.asarray(T, float)
    sc = 49.1 * T**3 + 64.0 * np.abs(np.asarray(B, float)) * T
    return np.where(_sc(T, Tc0, superconducting), sc, _pieces(T, _CV_NBTI_CUDI_BREAKS, _CV_NBTI_CUDI))


_TH_NBTI_MATPRO = np.array([10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300,
                            310, 500, 1000.0])  # fmt: skip
_CP_NBTI_MATPRO = np.array([4.68, 7.18, 10.4, 14.1, 18.4, 23.2, 37.9, 61.6, 89.9, 121, 167, 208, 242, 270, 297, 320, 362,
                            390, 407, 416, 429, 437, 439, 477, 477.0])  # fmt: skip


@_documented("MATPRO (Nb-Ti 51-49): Bubble chamber group data handbook VIII-O-2, and M. N. Wilson, Superconducting "
             "Magnets (1983), p. 72, for 4-20 K; " + NOTE + ", eq. 24",
             "0-300 K; table continued to 500 K and held to 1000 K",
             notes="Jump of +0.4 % at 10 K in the normal state (4.66 against 4.68 J/(kg K)). The superconducting "
             "coefficients carry a factor 6.05/5.6, presumably a fit at 6050 kg/m^3 rescaled to the 5600 used here.")  # fmt: skip
def cv_nbti_matpro(T, B=0.0, Tc0=9.2, Bc20=14.5, superconducting=True):
    """Volumetric heat capacity of Nb-Ti, J/(m^3 K): density 5600 kg/m^3 times cp in J/(kg K). Superconducting (not
    quenched and T < Tc0): cp = beta T^3 + gamma (|B|/Bc20) T with beta = 7.057851e-3 x 6.05/5.6 and gamma =
    0.1338843 x 6.05/5.6. Normal: 2.74e-3 T^3 + 0.192 T below 10 K, a table interpolated linearly above."""
    T = np.asarray(T, float)
    f = 6.05 / 5.6
    sc = 0.1338843 * f * T * np.abs(np.asarray(B, float)) / Bc20 + 7.057851e-3 * f * T**3
    normal = np.where(T < 10.0, 2.74e-3 * T**3 + 0.192 * T, np.interp(T, _TH_NBTI_MATPRO, _CP_NBTI_MATPRO))
    return DENSITY["nbti", "MATPRO"] * np.where(_sc(T, Tc0, superconducting), sc, normal)


_CV_NB3SN_CUDI_BREAKS = (26.113, 169.416, 300.0)
_CV_NB3SN_CUDI = ((0.0, 1522.0, 0.0, 7.42), (-305807.0, 19902.0, -61.635), (763801.0, 4411.0, -7.4636), (1415377.0,))


@_documented("CUDI manual (A. Verweij), version of November 2011; " + NOTE + ", eqs. 25-27 and table 9",
             "0-1000 K (constant above 300 K)",
             notes="Volumetric from the start. Continuous in the normal state to 3e-7, but not monotonic: the two "
             "parabolas peak at 161.45 K and 295.5 K and FALL to the next break point, by 0.30 % and 1.1e-4. More "
             "than 30 % below the MATPRO fit above 50 K.")  # fmt: skip
def cv_nb3sn_cudi(T, B=0.0, Tc0=16.0, Bc20=None, superconducting=True):
    """Volumetric heat capacity of Nb3Sn, J/(m^3 K). Superconducting (not quenched and T < Tc0): a3 T^3 + a2 T^2 +
    a1 T with a1 = 207 - 3.83 B + 2.86 B^2, a2 = -110 exp(-0.434 B), a3 = 38.8 - 1.8 B + 0.0634 B^2. Normal:
    7.42 T^3 + 1522 T up to 26.113 K, two parabolas to 300 K, 1415377 above. Bc20 is not used."""
    T = np.asarray(T, float)
    b = np.abs(np.asarray(B, float))
    sc = (38.8 - 1.8 * b + 0.0634 * b**2) * T**3 - 110.0 * np.exp(-0.434 * b) * T**2 + (207.0 - 3.83 * b + 2.86 * b**2) * T
    return np.where(_sc(T, Tc0, superconducting), sc, _pieces(T, _CV_NB3SN_CUDI_BREAKS, _CV_NB3SN_CUDI))


_CP_NB3SN_KNAPP = (79.78547, -247.44839, 305.01434, -186.90995, 57.48133, -6.3977, -0.6827738, 0.1662252)


@_documented("G. Manfreda, 'Nb3Sn specific heat fit function for quench simulation', CERN TE-MSC Internal Note 2011-22: "
             "fit to G. S. Knapp, S. D. Bader, Z. Fisk, Phys. Rev. B 13, 3783 (1976) above 20 K, L. Dresner, "
             "Stability of Superconductors (1995) below; " + NOTE + ", eq. 28 and table 10 ('alternative fit')",
             "0-400 K, 5 % on the data above 20 K; a straight line above 400 K",
             url="https://doi.org/10.1103/PhysRevB.13.3783",
             notes="Called MATPRO in ROXIE's input although it replaced MATPRO's own data. Continuous at 20 K to 2e-4 "
             "and at 400 K to 4e-4 with the line 234.89 + 0.0425 T; ROXIE's current source has lost the factor T there "
             "and jumps by -6.7 % at 400 K.")  # fmt: skip
def cv_nb3sn_matpro(T, B=0.0, Tc0=16.0, Bc20=28.0, superconducting=True):
    """Volumetric heat capacity of Nb3Sn, J/(m^3 K): density 8950 kg/m^3 times cp in J/(kg K), with gamma = 0.138
    J/(kg K^2) and beta = 1.241e-3 J/(kg K^4). Superconducting (not quenched and T < Tc0): cp = (beta + 3 gamma /
    Tc0^2) T^3 + gamma (|B|/Bc20) T. Normal: beta T^3 + gamma T below 20 K, a polynomial in log10 T to 400 K, and
    234.89 + 0.0425 T above."""
    T = np.asarray(T, float)
    beta, gamma = 1.241e-3, 0.138
    sc = (beta + 3.0 * gamma / Tc0**2) * T**3 + gamma * np.abs(np.asarray(B, float)) / Bc20 * T
    mid = _logpoly(_CP_NB3SN_KNAPP, np.clip(T, 20.0, 400.0))
    normal = np.select([T < 20.0, T < 400.0], [beta * T**3 + gamma * T, mid], default=234.89 + 0.0425 * T)
    return DENSITY["nb3sn", "MATPRO"] * np.where(_sc(T, Tc0, superconducting), sc, normal)


# ------------------------------------------------------------------------------------------------ insulation


@_documented("NIST Cryogenic Material Properties, polyimide (Kapton); " + NOTE + ", table 13", "4-300 K, 3 %", url=NIST_URL,
             notes="Density 1420 kg/m^3 (MATPRO, CryoComp). The polynomial is evaluated as it stands outside 4-300 K; "
             "thermal.Kapton() uses the same one, clamped and continued as T^3 below 4 K.")  # fmt: skip
def cv_kapton_nist(T):
    """Volumetric heat capacity of polyimide (Kapton), J/(m^3 K): 1420 kg/m^3 times NIST's polynomial in log10 T."""
    return DENSITY["kapton", "NIST"] * _logpoly(CP_KAPTON_NIST, T)


@_documented("NIST Cryogenic Material Properties, polyimide (Kapton), with CUDI's straight line below 4.3 K; " + NOTE
             + ", table 11 and eq. 29", "4-300 K, 2 %; line below 4.3 K", url=NIST_URL,
             notes="The NIST polynomial is unstable below 4 K, hence the line; the two meet at 4.3 K to 2e-5.")  # fmt: skip
def k_kapton_nist(T):
    """Thermal conductivity of polyimide (Kapton), W/(m K): NIST's polynomial in log10 T above 4.3 K, and
    0.00378 + 0.00161 T below."""
    T = np.asarray(T, float)
    return np.where(T > 4.3, _logpoly(K_KAPTON_NIST, np.maximum(T, 4.3)), 0.00161 * T + 0.00378)


def _rule(c, T):
    x = np.log(np.asarray(T, float) + 1.0)
    return x * _poly(c, x)


_RULE = "D. L. Rule, D. R. Smith, L. L. Sparks, 'Thermal conductivity of polypyromellitimide film with alumina filler "
_RULE += "particles from 4.2 to 300 K', Cryogenics 36, 283 (1996); " + NOTE + ", eq. 30 and table 12"
_RULE_NOTE = "Coefficients as ROXIE has them, cut to 4-5 digits; the note prints 8: the difference is below 1.5e-4."


@_documented(_RULE, "4.2-300 K", url="https://doi.org/10.1016/0011-2275(96)88788-1", notes=_RULE_NOTE)
def k_kapton_h_rule(T):
    """Thermal conductivity of Kapton H film, W/(m K): sum over n = 1..4 of a_n ln(T + 1)^n."""
    return _rule((15.549e-3, -17.417e-3, 82.69e-4, -81.952e-5), T)


@_documented(_RULE, "4.2-300 K", url="https://doi.org/10.1016/0011-2275(96)88788-1", notes=_RULE_NOTE)
def k_kapton_hn_rule(T):
    """Thermal conductivity of Kapton HN film, W/(m K): sum over n = 1..4 of a_n ln(T + 1)^n. About twice Kapton H
    at room temperature."""
    return _rule((30.792e-3, -32.061e-3, 12.444e-3, -10.070e-4), T)


_DIRECTIONS = {"normal": "normal", 0: "normal", "parallel": "warp", "warp": "warp", 1: "warp"}


def _direction(direction):
    try:
        return _DIRECTIONS[direction]
    except KeyError:
        raise ValueError(f"direction must be 'normal' or 'parallel' (ROXIE: 0 or 1), not {direction!r}") from None


@_documented("NIST Cryogenic Material Properties, G-10 CR; " + NOTE + ", table 15", "4-300 K, 2 %", url=NIST_URL,
             notes="Density 1948 kg/m^3 (CryoComp, Fermilab), where thermal.G10() assumes 1850. More than three times "
             "the CryoComp value at 4 K.")  # fmt: skip
def cv_g10_nist(T):
    """Volumetric heat capacity of G-10, J/(m^3 K): 1948 kg/m^3 times NIST's polynomial in log10 T."""
    return DENSITY["g10", "NIST"] * _logpoly(CP_G10_NIST, T)


_K_G10_NIST_LOW = (-4.0971e-4, 5.4983e-3, 5.3543e-3, -8.9704e-4, 4.1950e-5)


@_documented("NIST Cryogenic Material Properties, G-10 CR; " + NOTE + ", table 14",
             "normal 10-300 K, parallel 12-300 K, 5 %; below 10 K, normal direction, ROXIE's quartic towards MATPRO values",
             url=NIST_URL,
             notes="The quartic below 10 K is an extrapolation made for ROXIE, not data: it meets the fit at 10 K to "
             "0.23 % and is negative below 0.07 K. The parallel fit is evaluated as it stands below 10 K (ROXIE "
             "leaves it undefined there).")  # fmt: skip
def k_g10_nist(T, direction="normal"):
    """Thermal conductivity of G-10, W/(m K), normal to the cloth (the lower one, which ROXIE always uses) or
    parallel to it: NIST's polynomial in log10 T; in the normal direction a quartic in T below 10 K."""
    T = np.asarray(T, float)
    d = _direction(direction)
    if d == "warp":
        return _logpoly(K_G10_NIST["warp"], T)
    return np.where(T >= 10.0, _logpoly(K_G10_NIST["normal"], np.maximum(T, 10.0)), _poly(_K_G10_NIST_LOW, T))


@_documented("CryoComp 5.1 (Eckels Engineering, 2010), fitted in the NIST form; " + NOTE, "1-300 K, 5 % on the CryoComp values")
def cv_g10_cryocomp(T):
    """Volumetric heat capacity of G-10, J/(m^3 K): 1948 kg/m^3 times a polynomial in log10 T fitted to CryoComp."""
    c = (-2.0055424, 1.9740063, 2.7848507, -2.2447082, 0.2689770, 0.2314012, -0.0820723, 0.0075876)
    return DENSITY["g10", "CRYOCOMP"] * _logpoly(c, T)


_K_G10_CRYO = {"warp": (-1.90402, 2.57326, -5.63248, 9.25065, -8.49002, 4.28478, -1.10984, 0.11505),
               "normal": (-2.155573, 2.066279, -1.553223, 1.445279, -1.418565, 0.887266, -0.273315, 0.031803)}  # fmt: skip


@_documented("CryoComp 5.1 (Eckels Engineering, 2010), fitted in the NIST form; " + NOTE, "1-300 K, 2 % on the CryoComp values",
             notes="Normal direction: 20 % above NIST at 100 K, below it under about 10 K.")  # fmt: skip
def k_g10_cryocomp(T, direction="normal"):
    """Thermal conductivity of G-10, W/(m K), normal or parallel to the cloth: polynomial in log10 T fitted to
    CryoComp."""
    return _logpoly(_K_G10_CRYO[_direction(direction)], T)


@_documented("E. Marscin, R. Yamada, A. Lee, '2D/3D ANSYS quench simulation manual', Fermilab TD-02-031 (2002), fitted "
             "in the NIST form; " + NOTE + ", table 16", "1-300 K, 4 % on the Fermilab values; a straight line above 300 K",
             notes="The line 3.7245 T - 85.05 J/(kg K) meets the polynomial at 300 K to 1.3e-4.")  # fmt: skip
def cv_g10_fermi(T):
    """Volumetric heat capacity of G-10, J/(m^3 K): 1948 kg/m^3 times a polynomial in log10 T fitted to Fermilab's
    table up to 300 K, and cp = 3.7245 T - 85.05 J/(kg K) above."""
    T = np.asarray(T, float)
    c = (-2.22174, 4.12105, -8.92637, 21.26366, -22.41854, 11.76922, -3.07216, 0.31938)
    return DENSITY["g10", "FERMI"] * np.where(T <= 300.0, _logpoly(c, np.minimum(T, 300.0)), 3.7245 * T - 85.05)


# --------------------------------------------------------------------------------------------------- fillers


@_documented("CryoComp 5.1 (Eckels Engineering, 2010), fitted in the NIST form; " + NOTE + ", section 7.2",
             "1-300 K, 3 % on the CryoComp values",
             notes="Density 1150 kg/m^3 (CryoComp). Measured epoxies scatter widely around it and show transitions.")  # fmt: skip
def cv_epoxy_cryocomp(T):
    """Volumetric heat capacity of epoxy resin, J/(m^3 K): 1150 kg/m^3 times a polynomial in log10 T fitted to
    CryoComp."""
    c = (-1.523095, 1.666527, 3.713546, -3.086500, 0.088231, 0.714917, -0.274796, 0.031700)
    return DENSITY["epoxy", "CRYOCOMP"] * _logpoly(c, T)


_TH_EPOXY_MATPRO = np.array([0, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 40, 50, 80, 90, 100, 150, 200, 250, 300, 500, 1000.0])
_CP_EPOXY_MATPRO = np.array([0, 0.1, 0.19, 0.6, 1.58, 3.7, 6.72, 12.5, 16.9, 20.0, 23.6, 52.8, 87, 225, 280, 420, 456, 494,
                             679, 893, 1107, 1357, 2357, 2357.0])  # fmt: skip


@_documented("MATPRO: Bubble chamber group data handbook VIII-N-1 up to 100 K; I. E. Evseeva, S. A. Tanaeva, Cryogenics "
             "35, 277 (1995) above", "0-300 K; table continued to 500 K and held to 1000 K",
             notes="Density 1200 kg/m^3. A table, interpolated linearly.")  # fmt: skip
def cv_epoxy_matpro(T):
    """Volumetric heat capacity of epoxy resin, J/(m^3 K): 1200 kg/m^3 times MATPRO's table of cp."""
    return DENSITY["epoxy", "MATPRO"] * np.interp(np.asarray(T, float), _TH_EPOXY_MATPRO, _CP_EPOXY_MATPRO)


_T_HE = np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.1631, 2.2, 2.4, 2.6, 2.8, 3.6, 4.6, 5.2, 6.2, 7.2, 10, 14, 20, 28, 40, 50, 60,
                  75, 100, 150, 200, 250, 300, 1000.0])  # fmt: skip
_CP_HE = np.array([1.0470e2, 3.3939e2, 8.1729e2, 1.5643e3, 2.9516e3, 5.2444e3, 1.2391e5, 2.9081e3, 2.0259e3, 1.8966e3, 1.9665e3,
                   2.4854e3, 3.1760e3, 3.5952e3, 3.7503e3, 4.3904e3, 6.3283e3, 6.5043e3, 6.0439e3, 5.6715e3, 5.4346e3, 5.3466e3,
                   5.2974e3, 5.2578e3, 5.2254e3, 5.1975e3, 5.1948e3, 5.1936e3, 5.1936e3, 5.1936e3])  # fmt: skip
_RHO_HE = np.array([146.85, 146.74, 146.77, 146.86, 147.04, 147.34, 148.11, 148.53, 149.70, 150.48, 151.25, 152.73, 152.74,
                    152.06, 149.64, 140.68, 110.38, 73.835, 48.395, 33.512, 22.377, 18.660, 15.605, 12.604, 9.4802, 6.3762,
                    4.8060, 3.8568, 3.2208, 3.2208])  # fmt: skip


def density_helium(T):
    """Mass density of helium, kg/m^3, on the pressure path of ``cv_helium`` (table, held outside 1-1000 K)."""
    return np.interp(np.asarray(T, float), _T_HE, _RHO_HE)


@_documented("S. W. Van Sciver, Helium Cryogenics (1986), on an assumed pressure path, after N. Schwerg's thesis (TU "
             "Berlin, 2009); " + NOTE + ", section 7.1 and figs. 13-16", "1-300 K; held outside 1-1000 K",
             notes="Not a property of state: the pressure is ASSUMED to rise linearly from the lambda point to about "
             "20 bar at 6 K and to stay there. The lambda peak is one table point (2.1631 K, 1.24e5 J/(kg K)), so "
             "its integral depends on the neighbours' spacing. ROXIE multiplies the result by the helium fraction "
             "of the voids.")  # fmt: skip
def cv_helium(T):
    """Volumetric heat capacity of helium in the cable voids, J/(m^3 K): specific heat times density, each
    interpolated linearly in a 30-point table and then multiplied."""
    T = np.asarray(T, float)
    return np.interp(T, _T_HE, _CP_HE) * density_helium(T)


# ------------------------------------------------------------------------------------- heater steel and legacy

_T_SS = np.array([0, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50, 70, 100, 120, 150, 200, 250, 300, 400, 1000.0])
_CP_SS = np.array([0.3, 0.382, 0.615, 0.9, 1.24, 2.49, 4.5, 7.5, 12.4, 29, 55, 121, 216, 267, 325, 384, 422, 447, 480, 502.0])


@_documented("Fermilab (FNAL) table, as used for ROXIE's quench heaters; ROXIE states no further reference",
             "4-400 K; table continued to 1000 K and held above",
             notes="Density 7930 kg/m^3. The first point is 0.3 J/(kg K) at 0 K, not zero. Not in the note. "
             "thermal.SS316() is NIST's fit for 316 steel at 7990 kg/m^3.")  # fmt: skip
def cv_steel_fnal(T):
    """Volumetric heat capacity of stainless steel, J/(m^3 K): 7930 kg/m^3 times a table of cp. The only fit ROXIE
    uses for the heater strip."""
    return DENSITY["steel", "FNAL"] * np.interp(np.asarray(T, float), _T_SS, _CP_SS)


_T_LEGACY = np.array([0, 4, 5, 7.5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 125, 150, 175, 200, 250, 300.0])
_CP_RESIN = np.array([0, 0.96206, 2.0775, 7.58036, 13.16959, 28.68584, 49.83678, 108.55383, 188.59386, 289.46414, 410.06548,
                      471.7353, 525.88836, 586.25793, 640.69303, 690.64216, 737.04697, 821.65659, 897.94887])  # fmt: skip
_K_GLASS = np.array([0, 0.06107, 0.07458, 0.096187, 0.11468, 0.14379, 0.16491, 0.20117, 0.22158, 0.243638, 0.26427, 0.29528,
                     0.323818, 0.355776, 0.381777, 0.409095, 0.43939, 0.510481, 0.59403])  # fmt: skip


@_documented("ROXIE before 2012 (N. Schwerg), 'MATPRO values'", "0-300 K, held above",
             notes="Superseded in ROXIE by the epoxy fits and no longer selectable there; kept to reproduce old runs. "
             "Multiplied by 1948 kg/m^3, the density of G-10, so it is a filled resin rather than a neat one.")  # fmt: skip
def cv_resin_legacy(T):
    """Volumetric heat capacity of the void filler of ROXIE before 2012, J/(m^3 K): 1948 kg/m^3 times a table."""
    return DENSITY["resin", "LEGACY"] * np.interp(np.asarray(T, float), _T_LEGACY, _CP_RESIN)


@_documented("ROXIE before 2012 (N. Schwerg), 'MATPRO values', G-10 normal to the cloth", "0-300 K, held above",
             notes="Superseded in ROXIE by k_g10_nist and k_g10_cryocomp and no longer selectable there.")  # fmt: skip
def k_glass_legacy(T):
    """Thermal conductivity of glass-epoxy normal to the cloth, W/(m K), as ROXIE had it before 2012: a table."""
    return np.interp(np.asarray(T, float), _T_LEGACY, _K_GLASS)


# -------------------------------------------------------------------------------------------------- registry

FITS = {
    ("copper", "cv"): {"MATPRO": cv_cu_matpro, "CUDI": cv_cu_cudi, "NIST": cv_cu_nist, "NIST-CLAMPED": cv_cu_clamped},
    ("copper", "k"): {"MATPRO": k_cu_matpro, "CUDI": k_cu_cudi, "NIST": k_cu_nist, "NIST-RATIONAL": k_cu_rational, "NIST-CLOSED-FORM": k_cu_closed},
    ("copper", "rho"): {"MATPRO": rho_cu_matpro, "CUDI": rho_cu_cudi, "NIST": rho_cu_nist, "NIST-CONTINUED": rho_cu},
    ("nbti", "cv"): {"MATPRO": cv_nbti_matpro, "CUDI": cv_nbti_cudi},
    ("nb3sn", "cv"): {"MATPRO": cv_nb3sn_matpro, "CUDI": cv_nb3sn_cudi},
    ("kapton", "cv"): {"NIST": cv_kapton_nist},
    ("kapton", "k"): {"NIST": k_kapton_nist, "H-RULE": k_kapton_h_rule, "HN-RULE": k_kapton_hn_rule},
    ("g10", "cv"): {"NIST": cv_g10_nist, "CRYOCOMP": cv_g10_cryocomp, "FERMI": cv_g10_fermi},
    ("g10", "k"): {"NIST": k_g10_nist, "CRYOCOMP": k_g10_cryocomp},
    ("epoxy", "cv"): {"CRYOCOMP": cv_epoxy_cryocomp, "MATPRO": cv_epoxy_matpro},
    ("helium", "cv"): {"VANSCIVER": cv_helium},
    ("steel", "cv"): {"FNAL": cv_steel_fnal},
    ("resin", "cv"): {"LEGACY": cv_resin_legacy},
    ("glass", "k"): {"LEGACY": k_glass_legacy},
}
"""``FITS[(material, property)][source]`` is the function. Properties: "cv" (volumetric heat capacity, J/(m^3 K)),
"k" (thermal conductivity, W/(m K)), "rho" (electrical resistivity, Ohm m). Signatures: copper cv (T), k and rho
(T, RRR, B); superconductors (T, B, Tc0, Bc20, superconducting); G-10 k (T, direction); all others (T)."""

DEFAULT = {
    ("copper", "cv"): "NIST",
    ("copper", "k"): "NIST-CLOSED-FORM",
    ("copper", "rho"): "NIST-CONTINUED",
    ("nbti", "cv"): "CUDI",
    ("nb3sn", "cv"): "MATPRO",
    ("kapton", "cv"): "NIST",
    ("kapton", "k"): "NIST",
    ("g10", "cv"): "NIST",
    ("g10", "k"): "NIST",
    ("epoxy", "cv"): "CRYOCOMP",
    ("helium", "cv"): "VANSCIVER",
    ("steel", "cv"): "FNAL",
    ("resin", "cv"): "LEGACY",
    ("glass", "k"): "LEGACY",
}
"""The source ``fit`` returns when none is named: NIST wherever NIST has a fit; for copper's k and rho the two
NIST fits that hold at any RRR and down to zero field (the module's docstring; ROXIE's choice is ``COPPER_ROXIE``).
Where NIST has none:

- Nb-Ti: CUDI, the closed-form fit of the LHC cable code, valid to 1000 K, against a handbook table for MATPRO;
- Nb3Sn: MATPRO, the note's "alternative fit", which rests on published data with a stated density and error and
  takes Tc0 and Bc20 from the conductor; CUDI's is more than 30 % lower above 50 K with no density given;
- epoxy: CryoComp, the note's choice (a smooth fit to a complete data set);
- helium, heater steel and the two legacy tables have one source each.

The two superconductor defaults are a judgement, flagged OPEN in ``docs/dev/CRYO_MATERIALS.md``."""

COPPER_ROXIE = {("copper", "cv"): "NIST", ("copper", "k"): "NIST", ("copper", "rho"): "NIST"}
"""Copper as ROXIE's NIST option has it (and as the strand models had it by default until 0.122.31), in the form
``conductors.strand.Strand(sources=...)`` and ``quench.strands.StrandQuench(sources=...)`` take. What a conductor
read from a ROXIE file carries when its cable database selects nothing else."""

SHEET_CV = "NIST-CLAMPED"
"""The heat capacity ``thermal.Copper`` takes when none is named: the polynomial of ``DEFAULT``'s, and different
from it outside 4 to 300 K only (linear in T below, held above), which is outside that law's range."""


def copper_sources(source=None):
    """``{property: source name}`` for copper's "cv", "k" and "rho" from what a sheet-side conductor was given: None
    (``DEFAULT`` for k and rho, ``SHEET_CV`` for cv), one name for all three ("NIST", "CUDI", "MATPRO"), or a dict
    by property, also in the form of ``COPPER_ROXIE``; a property that is not named takes its default. Raises on a
    name the registry does not have."""
    out = dict(cv=SHEET_CV, k=DEFAULT["copper", "k"], rho=DEFAULT["copper", "rho"])
    if source is None:
        pass
    elif isinstance(source, str):
        out = dict.fromkeys(out, source)
    else:
        for key, s in dict(source).items():
            p = key[1] if isinstance(key, tuple) else key
            if p not in out or (isinstance(key, tuple) and key[0] != "copper"):
                raise KeyError(f"{key!r} is not a property of copper; properties: {sorted(out)}")
            out[p] = s
    for p, s in out.items():
        fit("copper", p, s)
    return {p: str(s).upper() for p, s in out.items()}


def fit(material, prop, source=None):
    """The fit function of a material ("copper", "nbti", "nb3sn", "kapton", "g10", "epoxy", "helium", "steel",
    "resin", "glass") and property ("cv", "k", "rho") from the named source (case does not matter), or from
    ``DEFAULT`` if none is named. Its ``.source`` states citation, validity and traps."""
    key = (str(material).lower(), str(prop).lower())
    if key not in FITS:
        raise KeyError(f"no fit for {key}; available: {sorted(FITS)}")
    name = DEFAULT[key] if source is None else str(source).upper()
    if name not in FITS[key]:
        raise KeyError(f"no source {source!r} for {key}; available: {sorted(FITS[key])}")
    return FITS[key][name]


_INS_K = {1: ("kapton", "k", "NIST"), 2: ("kapton", "k", "H-RULE"), 3: ("kapton", "k", "HN-RULE"), 4: ("g10", "k", "NIST"),
          5: ("g10", "k", "CRYOCOMP")}  # fmt: skip
_CU = lambda prop: {1: ("copper", prop, "MATPRO"), 2: ("copper", prop, "CUDI"), 3: ("copper", prop, "NIST")}

ROXIE_OPTIONS = {
    "SCHeatCapa": {1: ("nbti", "cv", "MATPRO"), 2: ("nbti", "cv", "CUDI"), 3: ("nb3sn", "cv", "MATPRO"), 4: ("nb3sn", "cv", "CUDI")},
    "CuHeatCapa": _CU("cv"),
    "CuThermCond": _CU("k"),
    "CuElecRes": _CU("rho"),
    "InsHeatCapa": {1: ("kapton", "cv", "NIST"), 2: ("g10", "cv", "NIST"), 3: ("g10", "cv", "CRYOCOMP"), 4: ("g10", "cv", "FERMI")},
    "InsThermCond": _INS_K,
    "FillHeatCapa": {1: None, 2: ("helium", "cv", "VANSCIVER"), 3: ("epoxy", "cv", "MATPRO"), 4: ("epoxy", "cv", "CRYOCOMP")},
    "HEATINS": _INS_K,
}
"""How a ROXIE input selects the fits: ``ROXIE_OPTIONS[column][integer] -> (material, property, source)``.

The first seven keys are the columns of the QUENCH table of the cable data file (.cadata), one row per quench
material set, which a CONDUCTOR row names: ``No Name SCHeatCapa CuHeatCapa CuThermCond CuElecRes InsHeatCapa
InsThermCond FillHeatCapa He% Comment``. ``FillHeatCapa`` 1 is an empty void (None: zero heat capacity) and 2 is
helium, whose heat capacity ROXIE multiplies by He%/100. G-10 conductivities are taken normal to the cloth. A
value outside the lists stops ROXIE. ``HEATINS`` is the quench-heater option of the .data file: its two integers
choose the insulation between heater and coil and between heater and bath, from the list of ``InsThermCond``. The
heater strip itself is always ``cv_steel_fnal`` and has no option."""


def roxie_fit(column, option):
    """The fit function a ROXIE input selects with the integer ``option`` in ``column`` of the QUENCH table of the
    cable data file (or "HEATINS" of the heater definition); None for an empty void."""
    try:
        sel = ROXIE_OPTIONS[column][int(option)]
    except KeyError:
        raise KeyError(f"ROXIE has no option {option!r} for {column!r}; see cryo.ROXIE_OPTIONS") from None
    return None if sel is None else fit(*sel)
