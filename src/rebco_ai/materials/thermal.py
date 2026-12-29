"""Thermal material laws: k(T, B), cv(T) and the enthalpy h(T), all volumetric.

cv in J/(m^3 K), h in J/m^3, k in W/(m K). Arrays in, arrays out.

A heat solver in enthalpy form needs h(T) = int cv dT and its derivative to agree exactly, or Newton
converges to a state whose energy is not the energy that went in. So cv is tabulated once on a fine grid
(log-spaced, 1-1000 K, 4000 points) and interpolated linearly, and h is the exact integral of that
interpolant: dh/dT == cv(T) to rounding. Outside the table cv is held constant. Book thermal energy from
h(T), never from a sum of cv dT.

Ported from ``striation/heatmat.py`` and ``striation/rebco_thermal.py``; reproduces them to round-off
(``tests/unit/test_materials_thermal.py``).
"""

import numpy as np

from .provenance import Documented, Source

T_TAB = np.geomspace(1.0, 1000.0, 4000)


def _logpoly(c, T):
    x = np.log10(np.maximum(np.asarray(T, float), 1e-3))
    return 10.0 ** np.polyval(c[::-1], x)


class Law(Documented):
    """Base class. Subclasses define ``_cv(T)`` (volumetric) and ``k(T, B)``, and call ``_setup()``."""

    name = "law"
    T_range = (0.0, np.inf)  # K: where k and cv rest on their source; outside they are held or continued

    T_range_cv = None  # K: range of cv alone, where it is wider than that of k (None: same as T_range)

    def in_range(self, T, what="all"):
        """True where T lies inside the law's range: ``what`` = "all" (``T_range``) or "cv" (heat capacity
        and enthalpy only, for an adiabatic balance). k() and cv() do not refuse outside it (a Newton iterate
        that overshoots must not kill a run): a solver calls this on its converged temperatures and the run
        report flags any that fall outside (DECISIONS D12)."""
        T = np.asarray(T, float)
        lo, hi = (self.T_range_cv or self.T_range) if what == "cv" else self.T_range
        return (T >= lo) & (T <= hi)

    def _setup(self):
        T = T_TAB
        self._T = T
        self._c = np.asarray(self._cv(T), float) * np.ones_like(T)
        self._dT = np.diff(T)
        self._h = np.concatenate([[0.0], np.cumsum(0.5 * (self._c[1:] + self._c[:-1]) * self._dT)])

    def cv(self, T):
        return np.interp(np.asarray(T, float), self._T, self._c)

    def h(self, T):
        """Enthalpy relative to 1 K, J/m^3: the exact integral of cv()."""
        T = np.asarray(T, float)
        Tc = np.clip(T, self._T[0], self._T[-1])
        j = np.clip(np.searchsorted(self._T, Tc, side="right") - 1, 0, len(self._T) - 2)
        s = Tc - self._T[j]
        c0 = self._c[j]
        c1 = self._c[j + 1]
        out = self._h[j] + c0 * s + 0.5 * (c1 - c0) * s * s / self._dT[j]
        out = out + np.where(T < self._T[0], (T - self._T[0]) * self._c[0], 0.0)
        out = out + np.where(T > self._T[-1], (T - self._T[-1]) * self._c[-1], 0.0)
        return out

    def T_of_h(self, h):
        """Inverse of h()."""
        h = np.asarray(h, float)
        T = np.interp(h, self._h, self._T)
        for _ in range(3):
            T = T - (self.h(T) - h) / np.maximum(self.cv(T), 1e-30)
        return T

    def params(self):
        return {**super().params(), "name": self.name}


class Const(Law):
    source = Source("constant, user input", "any")

    def __init__(self, k=1.0, cv=1.0, name="const"):
        self.k0, self.c0, self.name = float(k), float(cv), name
        self._setup()

    def _cv(self, T):
        return self.c0 + 0 * T

    def k(self, T, B=0.0):
        return self.k0 + 0 * np.asarray(T, float)


class Debye3(Law):
    """cv = a T^3 with constant k: a test law whose enthalpy is known, h = a (T^4 - 1) / 4."""

    source = Source("analytic test law", "any")

    def __init__(self, a=1.0, k=1.0, name="debye3"):
        self.a, self.k0, self.name = float(a), float(k), name
        self._setup()

    def _cv(self, T):
        return self.a * T**3

    def h_exact(self, T):
        return self.a * (np.asarray(T, float) ** 4 - 1.0) / 4.0

    def k(self, T, B=0.0):
        return self.k0 + 0 * np.asarray(T, float)


class Copper(Law):
    """Copper, from the registry of ``materials.cryo``: k(T, B), rho(T, B) at the RRR given, cv(T).

    ``source``: None for the package's copper, which a strand gets too (``cryo.DEFAULT``: k from the closed form
    of NIST Monograph 177, at any RRR; rho with the magnetoresistance continued to zero field; cv from NIST's
    polynomial to 300 K and cp = 361.5 + 0.093 T J/(kg K) above). **Until 0.122.35 the heat capacity was linear in T
    below 4 K and held above 300 K** (``source=dict(cv="NIST-CLAMPED")``): 1.85 times higher at 1.9 K, 2.3 % lower
    at 400 K, the same in between. A name of the registry for all three properties ("NIST": ROXIE's choice;
    "CUDI", "MATPRO"), or a dict by property. **Until 0.122.31 the conductivity was NIST's rational fit**, which is
    held at RRR 50 and 500 outside that range (2.5 times too high at 4 K for RRR 20) and differs from the closed
    form by up to 3 % inside it: ``source=dict(k="NIST-RATIONAL")`` is that copper.

    In a field k(T, B) = k(T, 0) rho(T, 0) / rho(T, B): the magnetoresistance is carried over to the thermal
    conductivity. Exact where conduction is electronic (low T); above ~60 K it overstates the reduction, where
    the magnetoresistance is small anyway. ``T_range`` is 4 to 300 K whatever the source."""

    T_range = (4.0, 300.0)

    def __init__(self, RRR=100.0, name=None, source=None):
        from . import cryo  # here: cryo imports this module's tables

        self.RRR = float(RRR)
        self.sources = cryo.copper_sources(source)
        self._fits = {p: cryo.fit("copper", p, s) for p, s in self.sources.items()}
        self.source = Source(
            "; ".join(f"{p} ({self.sources[p]}): {f.source.citation}" for p, f in sorted(self._fits.items())),
            "; ".join(f"{p}: {f.source.validity}" for p, f in sorted(self._fits.items())),
            url=self._fits["k"].source.url,  # of the conductivity in use (empty for a fit without a page)
            notes="Do not use Wiedemann-Franz with L0 for bulk copper: up to 1.8x too high at 30-80 K.",
        )
        self.name = name or (f"Cu RRR{RRR:g}" + ("" if source is None else " (" + ", ".join(f"{p} {s}" for p, s in sorted(self.sources.items())) + ")"))
        self._setup()

    def _cv(self, T):
        return self._fits["cv"](T)

    def k(self, T, B=0.0):
        return self._fits["k"](T, self.RRR, B)

    def rho(self, T, B=0.0):
        return self._fits["rho"](T, self.RRR, B)


# ---------------------------------------------------------------- Hastelloy C-276
# Lu, Choi, Zhou, J. Appl. Phys. 103, 064908 (2008): Cp = gamma T + A T^3 between 15 and 40 K, with an upturn
# of Cp/T below ~10 K (their fig. 5b, digitised below 17 K). Above 17 K: gamma T + Debye(371 K).
DENSITY_HASTELLOY = 8890.0
_T_LU = np.array([2, 3, 4, 5, 7, 10, 12, 14, 17.0])
_CT_LU = np.array([0.38, 0.32, 0.30, 0.28, 0.265, 0.25, 0.255, 0.26, 0.283])  # Cp/T, J/(kg K^2)
_G, _A, _TH = 0.133, 5.99e-4, 371.0  # J/(kg K^2), J/(kg K^4), K
_3NK = 3 * _A * _TH**3 * 5 / (12 * np.pi**4)


def _debye(T):
    T = np.atleast_1d(np.asarray(T, float))
    out = np.zeros_like(T)
    x = np.linspace(1e-6, 1.0, 400)
    for i, t in enumerate(T):
        xx = x * (_TH / t)
        with np.errstate(over="ignore", invalid="ignore"):
            f = np.nan_to_num(xx**4 * np.exp(xx) / np.expm1(xx) ** 2)
        out[i] = _3NK * 3 * (t / _TH) ** 3 * np.trapezoid(f, xx)
    return out


_TT = np.concatenate([np.linspace(1.0, 17.0, 33), np.linspace(17.5, 400, 200)])
_CP_H = np.where(_TT <= 17, _TT * np.interp(_TT, _T_LU, _CT_LU), _G * _TT + _debye(_TT))


def cv_hastelloy(T):
    """Volumetric heat capacity of Hastelloy C-276, J/(m^3 K). Tabulated 1-400 K, held outside."""
    return DENSITY_HASTELLOY * np.interp(T, _TT, _CP_H)


# Thermal conductivity of Hastelloy C-276, W/(m K): total kappa of fig. 6 of Lu, Choi, Zhou (2008), read off the
# figure on 2026-11-25 (marker centres above 40 K; below, the upper envelope of the overlapping markers corrected
# for the marker radius). Reading error ~2 %; the authors estimate their measurement error at 20 %.
_T_K_LU = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 48.8, 52.8, 57.8, 63.4,
                    69.8, 77.4, 85.7, 95.0, 105.3, 117.2, 130.8, 144.3, 158.0, 171.7, 185.5, 199.2])  # fmt: skip
_K_LU = np.array([0.82, 1.02, 1.27, 1.81, 2.28, 2.75, 3.31, 4.16, 4.84, 5.55, 5.91, 6.34, 6.63, 6.93, 7.03, 7.20, 7.42,
                  7.84, 7.76, 7.76, 8.21, 8.42, 8.60, 8.92, 9.24, 9.56, 9.81, 10.23, 10.62])  # fmt: skip
_L0, _RHO_HAST_LOW_T = 2.44e-8, 1.228e-6  # W Ohm / K^2; Ohm m at 4-20 K (their fig. 4)


def k_hastelloy(T):
    """Thermal conductivity of Hastelloy C-276, W/(m K). Measured 4-200 K (table above, linear interpolation).

    Below 4 K: the paper's own description, electronic part L0 T / rho plus a phonon part ~ T^1.2, matched to
    the table at 4 K (the table itself gives the exponent 1.16 between 5 and 10 K). Above 200 K there is no
    measurement (radiation losses in their setup): the 200 K value is HELD, which is low by an unknown amount,
    since both the paper's electronic part and its total are still rising at 200 K. Held, not continued, by the
    owner's decision (DECISIONS D30: conservative for a hot spot, as less heat is carried away), and evaluating it
    above 200 K gives a ``MaterialRangeWarning``.
    """
    T = np.asarray(T, float)
    if np.any(T > 200.0):
        import warnings

        from . import MaterialRangeWarning

        warnings.warn(f"Hastelloy C-276 thermal conductivity evaluated above 200 K, where it has no data: the value "
                      f"of the last measured point ({_K_LU[-1]:.3g} W/(m K) at {_T_K_LU[-1]:g} K) is held, low by an unknown amount "
                      "(DECISIONS D30)", MaterialRangeWarning, stacklevel=2)  # fmt: skip
    ke = lambda t: _L0 * t / _RHO_HAST_LOW_T
    low = ke(T) + (_K_LU[0] - ke(_T_K_LU[0])) * (np.maximum(T, 1e-6) / _T_K_LU[0]) ** 1.2
    return np.where(T < _T_K_LU[0], low, np.interp(T, _T_K_LU, _K_LU))


class Hastelloy(Law):
    name = "Hastelloy C-276"
    source = Source(
        "J. Lu, E. S. Choi, H. D. Zhou, 'Physical properties of Hastelloy C-276 at cryogenic temperatures', "
        "J. Appl. Phys. 103, 064908 (2008): cv from their specific heat, k from their fig. 6 (digitised), "
        "density 8890 kg/m^3",
        "cv 2-400 K. k measured 4-200 K, +-20 % (authors' estimate); below 4 K the paper's T^1.2 phonon law; "
        "above 200 K the 200 K value is held (no data)",
        url="https://doi.org/10.1063/1.2899058",
        notes="The research code used k = 0.1 T below 30 K and a ramp to 10 W/mK at 300 K, with no source: half "
        "the measured value at 20 K and 30-45 % low from 30 to 200 K.",
    )
    T_range = (4.0, 200.0)  # set by k
    T_range_cv = (2.0, 400.0)

    def __init__(self):
        self._setup()

    def _cv(self, T):
        return cv_hastelloy(np.clip(T, 2.0, 400.0))

    def k(self, T, B=0.0):
        return k_hastelloy(T)


class NistPoly(Law):
    """A NIST cryogenic-material fit: log10 k and log10 cp as polynomials in log10 T, 4-300 K. k is clamped
    to that range; cp is continued as T^3 below 4 K."""

    T_range = (4.0, 300.0)

    def __init__(self, name, k_coef, cp_coef, density, cp_coef_hi=None, T_split=None, source=None):
        self.name, self._kc, self._cc, self.density = name, np.array(k_coef), np.array(cp_coef), float(density)
        self._cc_hi, self.T_split = (None if cp_coef_hi is None else np.array(cp_coef_hi)), T_split
        self.source = source
        self._setup()

    def _cv(self, T):
        Tc = np.clip(T, 4.0, 300.0)
        cp = _logpoly(self._cc, Tc)
        if self._cc_hi is not None:
            cp = np.where(Tc < self.T_split, cp, _logpoly(self._cc_hi, Tc))
        cp = cp * np.where(T < 4.0, (np.maximum(T, 1e-3) / 4.0) ** 3, 1.0)
        return self.density * cp

    def k(self, T, B=0.0):
        return _logpoly(self._kc, np.clip(np.asarray(T, float), 4.0, 300.0))


_NIST = "NIST Cryogenic Material Properties, log-polynomial fits"
NIST_URL = "https://trc.nist.gov/cryogenics/materials/materialproperties.htm"
# Coefficients of log10 k [W/(m K)] and log10 cp [J/(kg K)] in powers of log10 T, lowest first (also used by cryo.py).
K_G10_NIST = {"normal": [-4.1236, 13.788, -26.068, 26.272, -14.663, 4.4954, -0.6905, 0.0397, 0],
              "warp": [-2.64827, 8.80228, -24.8998, 41.1625, -39.8754, 23.1778, -7.95635, 1.48806, -0.11701]}  # fmt: skip
CP_G10_NIST = [-2.4083, 7.6006, -8.2982, 7.3301, -4.2386, 1.4294, -0.24396, 0.015236, 0]
K_KAPTON_NIST = [5.73101, -39.5199, 79.9313, -83.8572, 50.9157, -17.9835, 3.42413, -0.27133, 0]
CP_KAPTON_NIST = [-1.3684, 0.65892, 2.8719, 0.42651, -3.0088, 1.9558, -0.51998, 0.051574, 0]


def G10(direction="normal"):
    """G-10 CR glass-epoxy; k normal to the cloth or along the warp."""
    return NistPoly(
        f"G-10 CR {direction}", K_G10_NIST[direction], CP_G10_NIST, 1850.0,
        source=Source(f"{_NIST}: G-10 CR", "4-300 K, 2-5 %; k quoted from 10 K (normal) / 12 K (warp), extrapolated below",
                      url=NIST_URL,
                      notes="Density 1850 kg/m^3 is assumed, not from NIST."),
    )  # fmt: skip


def SS316():
    return NistPoly(
        "316 stainless", [-1.4087, 1.3982, 0.2543, -0.6260, 0.2334, 0.4256, -0.4658, 0.1650, -0.0199],
        [12.2486, -80.6422, 218.743, -308.854, 239.5296, -89.9982, 3.15315, 8.44996, -1.91368], 7990.0,
        cp_coef_hi=[-1879.464, 3643.198, 76.70125, -6176.028, 7437.6247, -4305.7217, 1382.4627, -237.22704, 17.05262],
        T_split=50.0,
        source=Source(f"{_NIST}: 316 stainless steel", "4-300 K, 2-5 %",
                      url=NIST_URL,
                      notes="Density 7990 kg/m^3 is assumed, not from NIST."),
    )  # fmt: skip


def Kapton():
    return NistPoly(
        "polyimide (Kapton)", K_KAPTON_NIST, CP_KAPTON_NIST, 1420.0,
        source=Source(f"{_NIST}: polyimide (Kapton)", "4-300 K, 2-5 %",
                      url=NIST_URL,
                      notes="Density 1420 kg/m^3 is assumed, not from NIST."),
    )  # fmt: skip


class Mixture(Law):
    """Several materials side by side as one medium, along the direction in which they lie in parallel.

    store:   [(share, cv)]: what holds heat. cv: a callable of T, J/(m^3 K) of that material.
    conduct: [(share, k)]: what conducts along the medium. k: a callable of (T, B), W/(m K) of that material. Not
             every part that stores heat conducts: in a cable the copper does, the superconductor and the void do
             not count.
    total:   what the shares are shares of. None: the sum of the shares of ``store`` (layers by thickness fill
             the medium). A number: the medium is larger than its parts, the rest being void (shares of a cable's
             bare cross-section with ``total=1``).

    cv = sum(share cv) / total and k = sum(share k) / total. The two mixtures of the package are constructors of
    this one (until 0.122.32 they were two classes with the same two sums): ``Layup`` (layers by thickness, all
    conducting, with the through-thickness conductivity that layers in series have) and ``quench.strands.CableLaw``
    (parts by share of a cross-section, the copper alone conducting). A further conductor (a cable of tapes on a
    copper former with solder, a rope) is a list of parts given to this class. Built so, from callables, it has no
    range of its own (``T_range`` is 0 to infinity and ``in_range`` flags nothing): set ``T_range`` by hand where the
    parts have limits. ``Layup`` takes the intersection of its layers' ranges."""

    def __init__(self, store, conduct, total=None, name="mixture", source=None):
        self._store = [(float(f), cv) for f, cv in store]
        self._conduct = [(float(f), k) for f, k in conduct]
        self.total = float(sum(f for f, _ in self._store) if total is None else total)
        if self.total <= 0.0 or min([f for f, _ in self._store + self._conduct], default=0.0) < 0.0:
            raise ValueError("a mixture needs shares that are not negative and a positive total")
        self.name = name
        self.source = source or Source("mixture of its parts by share", "that of the parts")
        self._setup()

    def _cv(self, T):
        return sum(f * np.asarray(cv(T), float) for f, cv in self._store) / self.total

    def k(self, T, B=0.0):
        return sum(f * k(T, B) for f, k in self._conduct) / self.total


class Layup(Mixture):
    """A thin multilayer (tape, cable, co-wind) as one medium. layers = [(thickness in m, Law), ...].

    k() is the in-plane value (layers in parallel), k_perp() the through-thickness one (in series), cv the
    thickness average. B is passed to every layer. The range is the intersection of the layers' ranges.
    """

    def __init__(self, layers, name="layup"):
        self.layers = [(float(t), m) for t, m in layers]
        self.t = sum(t for t, _ in self.layers)
        self.T_range = (max(m.T_range[0] for _, m in self.layers), min(m.T_range[1] for _, m in self.layers))
        cvr = [m.T_range_cv or m.T_range for _, m in self.layers]
        self.T_range_cv = (max(r[0] for r in cvr), min(r[1] for r in cvr))
        super().__init__([(t, m.cv) for t, m in self.layers], [(t, m.k) for t, m in self.layers], total=self.t, name=name,
                         source=Source("thickness-weighted mixture of the layer laws", "the intersection of the layers' ranges"))  # fmt: skip

    def k_perp(self, T, B=0.0):
        return self.t / sum(t / np.maximum(m.k(T, B), 1e-30) for t, m in self.layers)

    def info(self):
        d = super().info()
        d["layers"] = [dict(thickness_m=t, **m.info()) for t, m in self.layers]
        return d


def contact_conductance_wf(rho_ct):
    """Thermal conductance per unit area (W/m^2 K) of a metallic contact with the areal electrical resistivity
    rho_ct (Ohm m^2), by Wiedemann-Franz: h = L0 T / rho_ct with L0 = 2.44e-8 W Ohm / K^2. Returns a callable of
    T, which ``thermal.Interface(h=...)`` and ``thermal.Robin(h=...)`` accept: a measured contact resistivity
    gives the thermal contact directly.

    An estimate good to a factor, not to a percent. The objection to Wiedemann-Franz for BULK copper (up to
    1.8 times too high at 30-80 K, phonon-limited scattering in a thick conductor) does not carry over: a
    contact is a constriction and an interface layer, for which this is the standard estimate and there is no
    fit to put in its place. It makes the contact more conductive at higher temperature, which for a quench is
    the unfavourable direction to be wrong in."""
    rho_ct = float(rho_ct)
    return lambda T: _L0 * np.asarray(T, float) / rho_ct
