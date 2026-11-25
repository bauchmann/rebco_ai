"""Constitutive laws of sheet elements: sheet current density K (A/m) -> electric field E (V/m).

Each law provides
    kc(Bt, Bn, T)      critical sheet current density per element (A/m), see ``critical_current``
    E(K, kc, aux=None) (E, dE/dK) per element

Ported from ``sc2d/materials.py`` and ``striation/mdi_jcn.py``; reproduces them to round-off
(``tests/unit/test_materials_ic.py``).
"""

import numpy as np

from .provenance import Documented, Source

EC = 1e-4  # V/m, the electric-field criterion


class PowerLaw(Documented):
    """E = Ec (|K|/Kc)^n sign K with a constant n.

    Above ``xmax`` Kc the law is continued linearly. That only protects Newton iterates that overshoot: a
    converged solution should stay below it. Default xmax = min(3, 10^(12/n)), so that xmax^n <= 1e12.

    n and the effective thickness do different jobs: n sets the creep rate (plateau drift) and moves the
    loss by only ~5 % between 25 and 45. Use the TAPE n for field drift, never the cable n (5-15), which
    is depressed by inhomogeneity and current transfer.
    """

    field_dependent = True
    source = Source("power law E-J, n from the user", "sub-critical to moderately over-critical; not a flux-flow model")

    def __init__(self, kc_model, n=30.0, Ec=EC, xmax=None):
        self.kc_model, self.n, self.Ec = kc_model, float(n), Ec
        self.xmax = xmax if xmax is not None else min(3.0, 10.0 ** (12.0 / float(n)))

    def kc(self, Bt, Bn, T=None):
        return self.kc_model(Bt, Bn, T)

    def E(self, K, kc, aux=None):
        n, xm = self.n, self.xmax
        x = np.abs(K) / kc
        xc = np.minimum(x, xm)
        f = np.where(x <= xm, xc**n, xm**n * (1.0 + n * (x - xm) / xm))
        df = n * xc ** (n - 1)
        return self.Ec * np.sign(K) * f, self.Ec * df / kc

    def info(self):
        d = super().info()
        d["kc_model"] = self.kc_model.info()
        return d


class PowerLawCu(PowerLaw):
    """REBCO power law in parallel with a linear sheet conductance g_cu (S), e.g. the copper of a stack:
    |K| = Kc e^(1/n) + g_cu Ec e, solved for e = |E|/Ec per element. ``aux`` overrides g_cu per element."""

    def __init__(self, kc_model, n=30.0, g_cu=0.0, Ec=EC):
        super().__init__(kc_model, n, Ec)
        self.g_cu = g_cu

    def E(self, K, kc, aux=None):
        n = self.n
        s = (self.g_cu if aux is None else aux) * self.Ec
        a = np.maximum(np.abs(K), 1e-300)
        e = np.minimum((a / kc) ** n, a / np.maximum(s, 1e-300))
        le = np.log(np.maximum(e, 1e-300))
        for _ in range(40):
            ee = np.exp(le)
            f = kc * ee ** (1 / n) + s * ee - a
            df = np.maximum(kc / n * ee ** (1 / n) + s * ee, 1e-300)
            st = np.clip(f / df, -5, 5)
            le -= st
            if np.max(np.abs(st)) < 1e-12:
                break
        ee = np.exp(le)
        with np.errstate(over="ignore", divide="ignore"):  # K = 0: e -> 0 and the superconductor's slope is infinite, dE -> 0
            return self.Ec * np.sign(K) * ee, self.Ec / (kc / n * ee ** (1 / n - 1) + s)


class Ohmic(Documented):
    """E = rho_sheet K, with rho_sheet = resistivity / thickness (Ohm). ``aux`` overrides it per element."""

    field_dependent = False
    source = Source("linear resistor, user input", "any")

    def __init__(self, rho_sheet):
        self.rho = float(rho_sheet)

    def kc(self, Bt, Bn, T=None):
        return np.ones(np.shape(Bt))

    def E(self, K, kc, aux=None):
        r = self.rho if aux is None else aux
        return r * K, np.broadcast_to(r, np.shape(K)).astype(float)


def field_angle(Bt, Bn):
    """|B| (T) and the angle from the sheet normal (deg, 0..90) of a field given by its sheet components."""
    Bt = np.asarray(Bt, float)
    Bn = np.asarray(Bn, float)
    return np.hypot(Bt, Bn), np.degrees(np.arctan2(np.abs(Bt), np.abs(Bn) + 1e-12))


class KcFromFit(Documented):
    """Adapter: a fit with ``sigma_c(B, theta_from_normal_deg)`` as a Kc(Bt, Bn) model. |B| is floored at
    ``Bfloor`` because measured-data fits rise steeply towards zero field."""

    field_dependent = True

    def __init__(self, fit, Bfloor=1e-3):
        self.fit = fit
        self.Bfloor = float(Bfloor)
        self.source = getattr(fit, "source", None)

    def __call__(self, Bt, Bn, T=None):
        Bm, th = field_angle(Bt, Bn)
        return self.fit.sigma_c(np.maximum(Bm, self.Bfloor), th)

    def info(self):
        return dict(law=type(self).__name__, parameters=dict(Bfloor=self.Bfloor), fit=self.fit.info())


class PowerLawFitN(PowerLaw):
    """Power law with BOTH Kc and n taken per element from a measured fit: E = Ec (|K|/Kc(B,th))^n(B,th).

    The fit must provide ``sigma_c(B, theta)`` and ``n_from_sigma(sigma_c)``. n is clipped to
    [nmin, nmax]; ``n_clipped`` / ``n_seen`` count how often, and a run where the clip binds widely has its
    creep set by the clip, not by the data. n is cached in ``kc()`` and used in ``E()``, so both must be
    called on the same elements, ``kc()`` first; ``E()`` raises otherwise.
    """

    def __init__(self, fit, Ec=EC, nmin=3.0, nmax=60.0):
        self.fit = fit
        self.kc_model = KcFromFit(fit)
        self.Ec = float(Ec)
        self.nmin, self.nmax = float(nmin), float(nmax)
        self._n = None
        self._xmax = None
        self.n_clipped = 0
        self.n_seen = 0
        self.source = getattr(fit, "source", None)

    def kc(self, Bt, Bn, T=None):
        sig = self.kc_model(Bt, Bn)
        nraw = np.asarray(self.fit.n_from_sigma(sig), float)
        self.n_seen += nraw.size
        self.n_clipped += int(((nraw < self.nmin) | (nraw > self.nmax)).sum())
        self._n = np.clip(nraw, self.nmin, self.nmax)
        self._xmax = np.minimum(3.0, 10.0 ** (12.0 / self._n))
        return sig

    def E(self, K, kc, aux=None):
        K = np.asarray(K, float)
        if self._n is None or np.shape(self._n) != np.shape(K):
            raise RuntimeError(
                f"PowerLawFitN: n cached for {np.shape(self._n)} but E() called with {np.shape(K)}. The law must "
                "be used by one element group whose kc() is refreshed before E()."
            )
        n, xm = self._n, self._xmax
        x = np.abs(K) / kc
        xc = np.minimum(x, xm)
        f = np.where(x <= xm, xc**n, xm**n * (1.0 + n * (x - xm) / xm))
        df = n * xc ** (n - 1)
        return self.Ec * np.sign(K) * f, self.Ec * df / kc

    def params(self):
        return dict(Ec=self.Ec, nmin=self.nmin, nmax=self.nmax, n_clipped=self.n_clipped, n_seen=self.n_seen)
