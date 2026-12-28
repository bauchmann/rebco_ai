"""Copper: electrical resistivity, heat capacity and thermal conductivity as plain functions.

Ported from ``striation/cu_props.py`` and ``striation/heatmat.py``; reproduces them to round-off
(``tests/unit/test_materials_thermal.py``), except the magnetoresistance at low field, which was wrong there
(``rho_cu``). The Wiedemann-Franz conductivity of the old
``thermal_transport.k_cu`` is deliberately NOT ported: with the Sommerfeld Lorenz number it overestimates k
by up to 1.8x between 30 and 80 K (RRR 100: 3287 against 2143 W/mK at 30 K). Use ``k_cu_nist``.
"""

import numpy as np

from .provenance import Source

RHO_CU_SOURCE = Source(
    "Matula-type fit as used in CUDI/STEAM (rho0 = 1.553e-8/RRR, phonon term, Matthiessen deviation) with the "
    "Kohler magnetoresistance of NIST (McDonald fit), continued quadratically below the fit's minimum at x = 0.59",
    "T >= 1 K (clamped below); B any",
)
CV_CU_SOURCE = Source("NIST cp(T) polynomial in log10 T for OFHC copper, density 8960 kg/m^3", "4-300 K, clamped outside")
K_CU_SOURCE = Source(
    "NIST OFHC copper k(T), rational fit in sqrt(T) at RRR 50, 100, 150, 300, 500; other RRR by linear "
    "interpolation of log k in log RRR",
    "4-300 K (clamped outside), RRR 50-500 (clamped outside), 1-2 %",
    url="https://trc.nist.gov/cryogenics/materials/materialproperties.htm",
)

DENSITY_CU = 8960.0  # kg/m^3


_KOHLER = (-2.662, 0.3168, 0.6229, -0.1839, 0.01827)  # log10 of the relative magnetoresistance against log10(x)
_KOHLER_AMIN = float(min(np.roots([4 * _KOHLER[4], 3 * _KOHLER[3], 2 * _KOHLER[2], _KOHLER[1]]).real, key=lambda a: abs(a + 0.23)))


def rho_cu(T, RRR=100.0, B=0.0):
    """Electrical resistivity of copper, Ohm m. T in K, B in T.

    Magnetoresistance by Kohler's rule: rho(B) = rho(0) (1 + m(x)), x = 1.553e-8 B / rho(0), with NIST's
    polynomial for log10 m in log10 x. That polynomial has its minimum at x = 0.59 (m = 0.2 %) and RISES again
    below it, to m = 100 at x = 0.006 and 10^8 at x = 0.001: outside its range. Below the minimum m is
    therefore continued as m_min (x / x_min)^2, the low-field form of the rule, which goes to zero with the
    field. The research code evaluated the polynomial down to x = 0.001 and returned a resistivity up to 2000
    times too high for 1 mT at 100 K (anywhere B < 0.03 rho / 1.553e-8: a few millitesla above 50 K), with a
    jump at B = 1e-6 T."""
    T = np.maximum(np.asarray(T, float), 1.0)
    rho0 = 1.553e-8 / RRR
    P1, P2, P3, P4, P5, P6, P7 = 1.171e-17, 4.49, 3.841e10, -1.14, 50.0, 6.428, 0.4531
    rhoi = P1 * T**P2 / (1 + P1 * P3 * T ** (P2 + P4) * np.exp(-((P5 / T) ** P6)))
    rhoi0 = P7 * rhoi * rho0 / (rhoi + rho0)
    rho = rho0 + rhoi + rhoi0
    x = 1.553e-8 * np.abs(np.asarray(B, float)) / rho
    x_min = 10.0**_KOHLER_AMIN
    a = np.log10(np.maximum(x, x_min))
    mr = 10 ** (_KOHLER[0] + _KOHLER[1] * a + _KOHLER[2] * a**2 + _KOHLER[3] * a**3 + _KOHLER[4] * a**4)
    return rho * (1 + mr * np.minimum(1.0, (x / x_min) ** 2))


CP_CU_NIST = (-1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797)  # log10 cp [J/(kg K)] in log10 T


def cv_cu(T):
    """Volumetric heat capacity of copper, J/(m^3 K)."""
    T = np.clip(np.asarray(T, float), 4.0, 300.0)
    lt = np.log10(T)
    return DENSITY_CU * 10 ** sum(ci * lt**i for i, ci in enumerate(CP_CU_NIST))


_CU_K = {50: [1.8743, -0.41538, -0.6018, 0.13294, 0.26426, -0.0219, -0.051276, 0.0014871, 0.003723],
         100: [2.2154, -0.47461, -0.88068, 0.13871, 0.29505, -0.02043, -0.04831, 0.001281, 0.003207],
         150: [2.3797, -0.4918, -0.98615, 0.13942, 0.30475, -0.019713, -0.046897, 0.0011969, 0.0029988],
         300: [1.357, 0.3981, 2.669, -0.1346, -0.6683, 0.01342, 0.05773, 0.0002147, 0.0],
         500: [2.8075, -0.54074, -1.2777, 0.15362, 0.36444, -0.02105, -0.051727, 0.0012226, 0.0030964]}  # fmt: skip


def k_cu_nist(T, RRR=100.0):
    """Thermal conductivity of OFHC copper at zero field, W/(m K). NIST's fit exists for RRR 50 to 500: outside,
    the value of the nearest is returned, with a ``MaterialRangeWarning`` (since 0.122.31; silently until then). It
    is then wrong by the ratio of the RRR at low temperature: 2.5 times too high at 4 K for RRR 20. The closed
    form of ``cryo.k_cu_nist_b0`` follows any RRR and is the package's default."""
    if not 50.0 <= float(RRR) <= 500.0:
        import warnings

        from . import MaterialRangeWarning

        warnings.warn(f"NIST's rational fit of copper's thermal conductivity exists for RRR 50 to 500 and was asked for RRR {float(RRR):g}: "
                      f"the value at RRR {float(np.clip(RRR, 50.0, 500.0)):g} is returned, which at low temperature is wrong by about the ratio of the "
                      "two. cryo.fit('copper', 'k'), the default, follows any RRR.", MaterialRangeWarning, stacklevel=2)  # fmt: skip
    T = np.clip(np.asarray(T, float), 4.0, 300.0)

    def one(R):
        a, b, c, d, e, f, g, h, i = _CU_K[R]
        s = np.sqrt(T)
        return 10.0 ** ((a + c * s + e * T + g * T * s + i * T * T) / (1 + b * s + d * T + f * T * s + h * T * T))

    Rs = np.array(sorted(_CU_K))
    R = float(np.clip(RRR, Rs[0], Rs[-1]))
    j = min(np.searchsorted(Rs, R, side="right") - 1, len(Rs) - 2)
    r0, r1 = Rs[j], Rs[j + 1]
    w = (np.log(R) - np.log(r0)) / (np.log(r1) - np.log(r0))
    return np.exp((1 - w) * np.log(one(r0)) + w * np.log(one(r1)))


rho_cu.source, cv_cu.source, k_cu_nist.source = RHO_CU_SOURCE, CV_CU_SOURCE, K_CU_SOURCE
