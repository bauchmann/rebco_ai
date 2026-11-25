"""Shanghai Superconductor (SST) REBCO tape: Ic(B, theta, T) / Ic(77 K, self field).

Source: R. Babouche, D. Zurmuehle, T. Okada, Y. Tsuchiya, S. Awaji, C. Senatore, 'Practical scaling parameters
for critical current anisotropy in commercial REBCO coated conductors for high field applications', Supercond.
Sci. Technol. 39 085021 (2026), open access. Tape SST YP-506 (EuBCO + BHO columns). The numbers below were read
off the paper's figures by the research code (``sc2d/sst.py``, commits 62f1f8c and 6b780cb); this module
reproduces that code to round-off (``tests/unit/test_materials_sst.py``).

What the paper gives, and what is used
  fig. 8   maximum-entropy-model (MEM) parameters at 5, 10, 20, 40, 55 K, from 1-10 T up to 12-24 T
           (microbridges, HFLSM Sendai): ``_MEM``. Lorentzians centred at 0 deg, Gaussians at 90 deg from the
           tape surface. They reproduce the paper's table 2 (20 K 19 T, 55 K 10 T) to 1-2 %. Table 2's L1
           amplitude at 55 K 10 T, 0.182, is a factor-10 typo: fig. 8 and the decomposition in fig. 6 give 0.018.
  fig. 1   full-width Ic (A) at 4.2, 20, 40 K, 0-19 T, five angles (UNIGE): ``_F1``. Used ONLY for the shape
           in B below each temperature's lowest MEM field (as a ratio at the same angle and temperature, so the
           full-width normalisation cancels): 5 K below 10 T, 10 K below 7 T, 20 K below 5 T, 40-55 K below 1 T.

The paper states no closed-form temperature law: it interpolates the fig. 8 parameters linearly in B and T.
Here the MEM is evaluated at the measured nodes only and the resulting curves (ln Ic) are interpolated, in
ln B within a temperature and linearly in T between temperatures, because the components change role between
nodes (at 40 K, G1 is a broad shoulder at 5 T and a 90-deg peak at 10 T), which makes parameter interpolation
unsafe.

Estimates, not data
  * 4.2 K: the 10 -> 5 K slope of ln Ic continued to 4.2 K (2-3 %). Below 4.2 K the 4.2 K value is held.
  * B -> 0: below the lowest fig.-1 field, Ic = A (B^2 + Bc^2)^(-alpha/2) through the self-field point (taken
    at B = 0) and the lowest two in-field points of the same angle; isotropic at B = 0.
  * above 55 K: ln Ic continues its 40 -> 55 K slope in ln(Tc - T), Tc = 93 K (EuBCO), with the exponent
    shifted so that the zero-field lift passes through 1 at 77 K. NO measured point lies between 55 K and that
    normalisation, and IN FIELD THIS ESTIMATE IS WRONG BY LARGE FACTORS: it has no irreversibility line. At
    77.5 K it gives Ic(1 T perpendicular) / Ic(s.f.) = 0.93 and 0.34 at 5 T, where the two measured tapes of
    ``senatore.py`` have 0.13-0.15 and 0.006-0.007. Use it above 55 K only at self field; ``SSTFit`` and
    ``kc_table`` warn. (The table interpolates linearly between 75 and 80 K, so the zero-field lift at 77 K is
    0.988, not 1; between 92 K and Tc the 92 K value is held and then drops to zero.)
  * 55 K below 1 T: fig. 1 has no 55 K curve, so the 40 K shape and self-field value are used. The field
    dependence at 55 K below 1 T is therefore weaker than at 40 K, the reverse of the real trend.
  * above 24 T: the 24 T value is held (above the highest node of a temperature: its last ln-ln slope).

Accuracy
  * Node curves against the paper's measured angular data (fig. 3, independent re-digitisation 2026-10-28):
    -2 ... +5 % at >= 50 deg from the surface, the paper's own +-5 %. Fig. 8 is at its 1-pixel ~ 5 % limit.
  * The MEM (microbridge) lies ABOVE the full-width tape of fig. 1 (164 A at 77 K). At 4.2 K and 10-19 T: by
    4-10 % at 80 deg, 16-24 % at 90 deg, 14-23 % at 7.5-15 deg and 12-31 % at 0 deg; 15 % at zero field. At
    20 K from 5 T: 7-19 % at 90 deg but 29-38 % at 80 deg. Part of it is sample to sample (each angle of
    fig. 1 is a separate sample). The paper's fig. 2 shows the same. These numbers are pinned in
    ``tests/unit/test_materials_sst.py``. A conductor characterised at full width should be scaled
    accordingly (``s_T``), not only by its Ic(77 K, s.f.).
  * The law is symmetric in the angle (components centred at exactly 0 and 90 deg), so the orientation of
    the REBCO side does not matter, unlike the RRI fits in ``senatore.py``.
  * The paper gives no n-value: use a constant n.

theta is the angle between B and the tape SURFACE in ``lift`` and ``SSTFit.ic``, and the angle from the tape
NORMAL in ``SSTFit.sigma_c``, as in ``senatore.SenatoreFit``.
"""

import warnings
from functools import lru_cache

import numpy as np

from .critical_current import KcTable
from .provenance import Documented, Source

BABOUCHE_2026 = Source(
    "R. Babouche, D. Zurmuehle, T. Okada, Y. Tsuchiya, S. Awaji, C. Senatore, 'Practical scaling parameters for "
    "critical current anisotropy in commercial REBCO coated conductors for high field applications', Supercond. "
    "Sci. Technol. 39 085021 (2026); figs. 1 and 8 digitised, tape SST YP-506",
    "data: 5-55 K, from 1-10 T up to 12-24 T (MEM, all angles); 4.2-40 K, 2-19 T at five angles (shape in B "
    "below the MEM fields). Estimated: 4.2 K, B < 2 T, everything above 55 K (to Tc = 93 K), B > 24 T held.",
    notes="Lift factor relative to Ic(77 K, self field), which the user supplies. Microbridge level: 15-20 % "
    "above the paper's full-width tape at 4.2 K. Symmetric in angle. No n-value. ABOVE 55 K THE IN-FIELD "
    "VALUES ARE AN ESTIMATE WITHOUT AN IRREVERSIBILITY LINE, too high by a factor ~6 at 77 K and 1 T.",
)

# fmt: off
TC = 93.0
# fig. 8, SST YP-506: {T: {component: [(B, I0*, Gamma), ...]}}
_MEM = {
    5: {"L1": [(10, 4.419, 0.156), (12, 3.522, 0.132), (16, 3.328, 0.132), (19, 2.971, 0.104), (24, 2.807, 0.132)],
        "L2": [(10, 7.80, 0.85), (12, 7.50, 0.80), (16, 6.20, 0.85), (19, 5.90, 0.87), (24, 4.50, 0.92)],
        "G1": [(10, 0.285, 0.292), (12, 0.285, 0.295), (16, 0.240, 0.340), (19, 0.0280, 0.200), (24, 0.0280, 0.200)]},
    10: {"L1": [(7, 3.728, 0.150), (10, 2.778, 0.119), (12, 2.388, 0.101), (15, 1.892, 0.075), (19, 1.795, 0.081),
                (24, 1.548, 0.082)],
         "L2": [(7, 8.77, 0.80), (10, 7.40, 0.82), (12, 6.50, 0.81), (15, 5.75, 0.71), (19, 5.00, 0.72),
                (24, 4.07, 0.75)],
         "G1": [(7, 0.278, 0.2965), (10, 0.143, 0.316), (12, 0.169, 0.302), (15, 0.248, 0.350), (19, 0.193, 0.333),
                (24, 0.1405, 0.333)]},
    20: {"L1": [(5, 1.709, 0.0997), (10, 1.412, 0.0982), (12, 0.916, 0.0502), (16, 0.7565, 0.0447), (19, 0.820, 0.0432),
                (24, 0.6865, 0.0597)],
         "L2": [(5, 7.453, 0.86), (10, 5.058, 0.85), (12, 4.655, 0.84), (16, 3.792, 0.80), (19, 3.305, 0.75),
                (24, 2.60, 0.74)],
         "G1": [(5, 0.126, 0.246), (10, 0.0971, 0.245), (12, 0.0902, 0.246), (16, 0.0902, 0.248), (19, 0.0549, 0.246),
                (24, 0.0550, 0.248)]},
    40: {"L1": [(1, 0.544, 0.133), (5, 0.157, 0.0367), (10, 0.0748, 0.0252), (12, 0.0655, 0.0374), (16, 0.0628, 0.0243),
                (19, 0.0841, 0.0350)],
         "L2": [(1, 7.30, 1.0), (5, 3.25, 1.0), (10, 2.00, 0.99), (12, 1.77, 0.94), (16, 1.35, 0.77),
                (19, 1.09, 0.72)],
         "G1": [(1, 0.1405, 0.346), (5, 0.157, 1.292), (10, 0.00555, 0.100), (12, 0.01367, 0.150), (16, 0.01671, 0.170),
                (19, 0.005607, 0.150)],
         "G2": [(5, 0.135, 0.35), (10, 0.200, 1.339), (12, 0.138, 1.597), (16, 0.169, 1.392), (19, 0.170, 1.377)],
         "G3": [(10, 0.075, 3.305), (12, 0.061, 3.342), (16, 0.056, 2.60), (19, 0.056, 2.705)]},
    55: {"L1": [(1, 0.1139, 0.0701), (5, 0.0345, 0.0611), (10, 0.0181, 0.0175), (12, 0.0055, 0.00985)],
         "L2": [(1, 3.068, 1.0), (5, 1.310, 1.0), (10, 0.903, 0.866), (12, 0.759, 0.78)],
         "G1": [(1, 0.3787, 0.486), (5, 0.1402, 0.484), (10, 0.005518, 0.0994), (12, 0.005482, 0.198)],
         "G2": [(1, 0.1255, 2.963), (5, 0.0815, 2.993), (10, 0.0551, 2.479), (12, 0.0264, 3.077)],
         "G3": [(1, 0.3264, 1.339), (5, 0.2647, 1.287), (10, 0.0713, 1.486), (12, 0.0696, 1.671)]},
}


def _seq(B0, vals):
    return [(B0 + i, v) for i, v in enumerate(vals)]


# fig. 1, SST YP-506 full width, Ic (A); 'sf' = self field (B = 0). Hidden markers read by hand.
_F1 = {
    4.2: {"sf": 1924.0,
          0.0: _seq(8, [1812, 1812.6, 1751, 1692, 1658, 1624, 1575, 1517, 1514, 1467, 1466, 1456]),
          7.5: [(4, 1660)] + _seq(6, [1480, 1387, 1300, 1242, 1188, 1135, 1089, 1044.5, 1017, 998, 950, 934, 895, 864]),
          15.0: [(2, 1459), (4, 1134.5)] + _seq(5, [1033.5, 954, 889, 828, 784, 738.5, 704.5, 665, 638, 610, 586, 563,
                                                    542, 523, 505]),
          80.0: [(2, 1000), (4, 739.5)] + _seq(6, [588.7, 541, 499, 466, 436, 414, 391, 374, 355, 341, 327, 316, 305,
                                                   293]),
          90.0: [(2, 941), (4, 651)] + _seq(6, [523, 476, 443, 415, 390.5, 367, 352, 332, 319, 302.5, 290.5, 283, 275,
                                                262])},
    20.0: {"sf": 1067.0,
           0.0: [(2, 1360), (4, 1278)] + _seq(6, [1227, 1202, 1178, 1147, 1108, 1093, 1063, 1028, 1020, 988, 986.5, 946,
                                                  921.5, 891]),
           7.5: [(2, 1077), (4, 822)] + _seq(6, [682, 634, 585, 546, 513, 488, 458, 439, 424, 408, 387, 372, 365, 353.5]),
           15.0: [(2, 855), (4, 601)] + _seq(6, [479, 437, 403, 374, 353, 328, 313, 297, 284, 273, 262, 252.5, 242, 236]),
           80.0: [(2, 445), (4, 324)] + _seq(6, [261, 238, 222, 205, 189.5, 177.5, 167, 157, 147, 138, 131, 123.5, 117,
                                                 112]),
           90.0: [(2, 529), (4, 366)] + _seq(6, [293, 267, 249, 232, 217.5, 205.6, 194, 184, 174, 165, 156.5, 150, 142,
                                                 136.5])},
    40.0: {"sf": 805.0,
           0.0: [(2, 495), (4, 414)] + _seq(6, [369, 344, 326, 309, 296, 286, 267.5, 258.5, 247, 240, 232, 222.5, 215,
                                                215]),
           7.5: [(2, 332), (4, 226)] + _seq(6, [167, 152, 143, 134, 128, 122, 117, 113, 110, 106, 103, 99, 97, 98]),
           15.0: [(2, 325), (4, 220)] + _seq(6, [162, 148, 139, 130, 124.6, 119, 114, 110, 107, 103, 100, 96, 94, 90]),
           80.0: [(2, 288), (4, 205)] + _seq(6, [159, 125, 110, 97, 88, 80, 73, 66, 61, 56, 50, 45, 41, 36.5]),
           90.0: [(2, 256), (4, 178)] + _seq(6, [140.5, 127, 118, 108, 98.5, 89.5, 81.5, 74.4, 69.4, 64.4, 58.7, 54,
                                                 50.4, 45.2])},
}

# fmt: on

IC77_F1 = 164.0  # A, mean Ic(77 K, s.f.) of the fig.-1 samples (table 1's spool value is 171 A)
F1_ANG = np.array([0.0, 7.5, 15.0, 80.0, 90.0])

# table grids: theta from the surface (deg), |B| (T), T (K)
TH = np.unique(np.concatenate([np.linspace(0, 1, 11), np.linspace(1, 3, 9), np.linspace(3, 10, 15), np.arange(11, 21),
                               np.arange(22, 91, 2), [89.0]]))  # fmt: skip
BG = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8,
               9, 10, 11, 12, 14, 16, 19, 24])  # fmt: skip
T_DATA = (5, 10, 20, 40, 55)
TG = np.array([4.2, 5, 10, 20, 40, 55, 60, 65, 70, 75, 80, 85, 88, 90, 92])
FLOOR = -30.0  # ln-lift floor (lift ~ 1e-13) approaching Tc
T_MEASURED = 55.0  # K, the highest temperature with data


def _check_T(T):
    if T > T_MEASURED:
        warnings.warn(
            f"SST law at T = {T:g} K: above {T_MEASURED:g} K there is no data and the in-field estimate is too high "
            "by large factors (no irreversibility line); trust it at self field only. See rebco_ai.materials.sst.",
            stacklevel=3,
        )


def _lor(x, I0, G):
    return I0 / (np.pi * G) / (np.cos(x) ** 2 + np.sin(x) ** 2 / G**2)


def _gau(x, I0, G):
    c2 = np.maximum(np.cos(x) ** 2, 1e-300)
    return I0 / (np.sqrt(2 * np.pi) * G) / c2 * np.exp(-np.minimum(np.tan(x) ** 2 / (2 * G**2), 700.0))


def mem_node(T, B, th_deg):
    """The paper's MEM curve, Ic / Ic(77 K, s.f.), at a measured node of fig. 8: T one of 5, 10, 20, 40, 55 K
    and B one of that temperature's fields (``node_fields``). th_deg from the tape surface."""
    x = np.radians(np.asarray(th_deg, float))
    out = np.zeros_like(x)
    for c, rows in _MEM[T].items():
        for Bn, I0, G in rows:
            if abs(Bn - B) < 1e-9:
                out = out + (_lor(x, I0, G) if c[0] == "L" else _gau(x - np.pi / 2, I0, G))
    return out


def node_fields(T):
    """Fields (T) at which fig. 8 gives MEM parameters at temperature T."""
    return np.array(sorted({r[0] for rows in _MEM[T].values() for r in rows}), float)


def _f1_logI(Tf, ang, B):
    """ln Ic (A) of fig. 1 at one temperature and angle: ln-ln through the data, and below the lowest field
    A (B^2 + Bc^2)^(-alpha/2) through the self-field point (B = 0) and two in-field points >= 2 T apart (if
    that form cannot pass through them, ln Ic linear in B from the self-field point)."""
    d = np.array(_F1[Tf][ang], float)
    Bd, lI = d[:, 0], np.log(d[:, 1])
    lsf = np.log(_F1[Tf]["sf"])
    B = np.asarray(B, float)
    out = np.interp(np.log(np.maximum(B, Bd[0])), np.log(Bd), lI)
    hi = B > Bd[-1]
    if np.any(hi):
        s = (lI[-1] - lI[-2]) / np.log(Bd[-1] / Bd[-2])
        out = np.where(hi, lI[-1] + s * np.log(np.maximum(B, Bd[-1]) / Bd[-1]), out)
    B1, l1 = Bd[0], lI[0]
    j = np.flatnonzero(Bd >= B1 + 2.0)[0]
    B2, l2 = Bd[j], lI[j]
    r = (lsf - l1) / max(l1 - l2, 1e-12)

    def g(c):
        return (np.log(B1**2 + c**2) - 2 * np.log(c)) / (np.log(B2**2 + c**2) - np.log(B1**2 + c**2)) - r

    lo = B < B1
    if np.any(lo):
        if l1 > l2 and g(1e-3) > 0 > g(B1):
            a, b = 1e-3, B1
            for _ in range(80):
                m = 0.5 * (a + b)
                a, b = (m, b) if g(m) > 0 else (a, m)
            Bc = 0.5 * (a + b)
            al = 2 * (l1 - l2) / (np.log(B2**2 + Bc**2) - np.log(B1**2 + Bc**2))
            low = l1 - 0.5 * al * (np.log(B**2 + Bc**2) - np.log(B1**2 + Bc**2))
        else:
            low = lsf + (l1 - lsf) * B / B1
        out = np.where(lo, low, out)
    return out


def _f1_blend(T, a, B):
    """ln Ic of fig. 1 at angle a for a fig.-8 temperature T (ln-linear between 4.2 and 20 K, the 40 K curve
    above); a = 'sf' gives the self-field value."""
    if T <= 20:
        w = (T - 4.2) / (20.0 - 4.2)
        pair = ((4.2, 1 - w), (20.0, w))
    else:
        pair = ((40.0, 1.0),)
    if a == "sf":
        return sum(f * np.log(_F1[Tf]["sf"]) for Tf, f in pair)
    return sum(f * _f1_logI(Tf, a, B) for Tf, f in pair)


def _row(T):
    """ln lift on (BG, TH) at a fig.-8 temperature. Above that temperature's lowest MEM field Blo: the MEM node
    curves, interpolated in ln B. Below Blo: ln L = ln L(Blo, th) + s (ln L_sf - ln L(Blo, th)), where s(B) in
    [0, 1] is fig. 1's normalised B-shape at the same angle (0 at Blo, 1 at B = 0) and L_sf is isotropic: the
    self-field Ic of fig. 1 times the geometric-mean MEM / full-width level at Blo, so the law stays on the
    MEM's level and the anisotropy collapses at zero field."""
    Bn = node_fields(T)
    L = np.log(np.array([mem_node(T, b, TH) for b in Bn]))  # [node, angle]
    out = np.empty((len(BG), len(TH)))
    for k, B in enumerate(BG):
        if B >= Bn[0]:
            i = min(np.searchsorted(Bn, B, side="right") - 1, len(Bn) - 2) if B <= Bn[-1] else len(Bn) - 2
            w = np.log(B / Bn[i]) / np.log(Bn[i + 1] / Bn[i])
            out[k] = (1 - w) * L[i] + w * L[i + 1]
    low = BG < Bn[0]
    if np.any(low):
        Blo = Bn[0]
        lsf = _f1_blend(T, "sf", None)
        flo = np.array([_f1_blend(T, a, Blo) for a in F1_ANG])
        Llo_a = np.log(mem_node(T, Blo, F1_ANG))
        Lsf = lsf + np.mean(Llo_a - flo)
        S = np.array([np.clip((_f1_blend(T, a, BG[low]) - fl) / (lsf - fl), 0.0, 1.0) for a, fl in zip(F1_ANG, flo)])
        s = np.array([[np.interp(t, F1_ANG, S[:, j]) for t in TH] for j in range(S.shape[1])])  # [low field, angle]
        out[low] = L[0][None, :] + s * (Lsf - L[0][None, :])
    return out


@lru_cache(maxsize=1)
def table():
    """ln lift on (TG, BG, TH). Built on first use (about 10 ms) and cached."""
    rows = {T: _row(T) for T in T_DATA}
    tab = np.empty((len(TG), len(BG), len(TH)))
    s = (rows[5] - rows[10]) / 5.0
    tab[0] = rows[5] + 0.8 * np.maximum(s, 0.0)
    for T in T_DATA:
        tab[list(TG).index(T)] = rows[T]
    x55 = np.log((TC - 55.0) / (TC - 40.0))
    x77 = np.log((TC - 77.0) / (TC - 55.0))
    p = (rows[55] - rows[40]) / x55  # 40 -> 55 K slope in ln(Tc - T) ...
    p = p + (-rows[55][0] / x77 - p[0])[None, :]  # ... shifted so that lift(0, th, 77 K) = 1
    p = np.maximum(p, 0.5)
    for i, T in enumerate(TG):
        if T > 55:
            tab[i] = np.maximum(rows[55] + p * np.log((TC - T) / (TC - 55.0)), FLOOR)
    tab.setflags(write=False)
    return tab


def _idx(grid, v):
    i = np.clip(np.searchsorted(grid, v, side="right") - 1, 0, len(grid) - 2)
    w = np.clip((v - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, w


def lift(B, th_deg, T=20.0):
    """Ic(B, theta, T) / Ic(77 K, s.f.). th_deg from the tape surface; B (T), th_deg and T (K) broadcast.
    Trilinear in ln lift on the table; held below 4.2 K and above 24 T; zero from Tc = 93 K."""
    B, th, T = np.broadcast_arrays(np.abs(np.asarray(B, float)), np.asarray(th_deg, float), np.asarray(T, float))
    a = np.mod(np.abs(th), 180.0)
    a = np.where(a > 90.0, 180.0 - a, a)
    tab = table()
    it, wt = _idx(TG, T)
    ib, wb = _idx(BG, np.minimum(B, BG[-1]))
    ia, wa = _idx(TH, a)
    out = 0.0
    for dt, ft in ((0, 1 - wt), (1, wt)):
        for db, fb in ((0, 1 - wb), (1, wb)):
            for da, fa in ((0, 1 - wa), (1, wa)):
                out = out + ft * fb * fa * tab[it + dt, ib + db, ia + da]
    return np.where(T >= TC, 0.0, np.exp(out))


class SSTFit(Documented):
    """The SST law at one temperature, scaled to a conductor, with the interface of ``senatore.SenatoreFit``.

    T         temperature (K)
    kc77      the conductor's Ic(77 K, self field) per unit width, in A/m (e.g. 171 A / 4 mm = 42750 A/m)
    s_T       further scale factor (e.g. microbridge level to a full-width characterisation)
    n_layers  REBCO layers one sheet stands for

    Above 55 K a warning is raised: the in-field values there are not usable (module docstring).
    There is no n model: use ``sheet.PowerLaw(sheet.KcFromFit(fit), n=...)`` with a constant n.
    """

    source = BABOUCHE_2026

    def __init__(self, T, kc77, s_T=1.0, n_layers=1):
        self.T, self.kc77, self.s_T, self.nl = float(T), float(kc77), s_T, n_layers
        _check_T(self.T)

    def params(self):
        return dict(T=self.T, kc77_A_per_m=self.kc77, s_T=self.s_T, n_layers=self.nl, Tc=TC)

    def ic(self, B, th_surf_deg):
        """Ic/w in A/cm at |B| (T) and the angle with the tape surface (deg)."""
        return 0.01 * self.s_T * self.kc77 * lift(B, th_surf_deg, self.T)

    def sigma_c(self, B, theta_deg):
        """Sheet Kc (A/m) at |B| (T) and the angle from the tape NORMAL (deg)."""
        return self.nl * self.s_T * self.kc77 * lift(B, 90.0 - np.asarray(theta_deg, float), self.T)

    def sigma_c_signed(self, Bv, n, w):
        """Sheet Kc (A/m) for field vectors Bv (N, 3), tape normals n and width directions w. The law is
        symmetric, so the sign carries no information; provided for interface compatibility."""
        Bv = np.atleast_2d(Bv)
        ts = np.degrees(np.arctan2(np.einsum("ij,ij->i", Bv, n), np.einsum("ij,ij->i", Bv, w)))
        return self.nl * self.s_T * self.kc77 * lift(np.linalg.norm(Bv, axis=1), ts, self.T)


def kc_table(kc77, T=20.0, Bmax=14.0, layers=1.0, s_T=1.0):
    """The law at one temperature as a ``KcTable`` on |B| in [0, Bmax] and the angle from the sheet normal:
    the fastest form for a 2D solve (``KcSST`` of the research code). Above Bmax the table holds its end value."""
    _check_T(T)
    Bs = np.concatenate([np.linspace(0.0, 1.0, 11), np.linspace(1.25, 5.0, 16), np.linspace(5.5, Bmax, 18)])
    th_n = np.unique(np.concatenate([np.linspace(0.0, 70.0, 36), np.linspace(70.0, 86.0, 33), np.linspace(86.0, 90.0, 41)]))
    tab = lift(Bs[:, None], 90.0 - th_n[None, :], T)
    return KcTable(Bs, th_n, kc77 * tab, layers=layers, s_T=s_T, source=BABOUCHE_2026)
