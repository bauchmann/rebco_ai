"""Ic(B, theta, T) of a REBCO tape by the closed-form scaling law of D. Pracht et al., re-implemented from the
publication and fitted by us (DECISIONS D6, D26).

Source of the form: D. Pracht, M. Wozniak, J. Dular, E. Schnaubelt, C. Halvarsson, A. Verweij, "Data-driven
modelling of temperature-, field- and angle-dependent critical current density in REBCO coated conductors",
Applied Superconductivity Conference 2026, Pittsburgh, presentation 2MOr2B-07, appendix slide 17 ("analytic
scaling law"). Nothing is copied from the STEAM libraries; their network correction (slide 18) is not part of this.

    Ic/w = [I1 + I2] (1 - b)_+^q(t),   t = T/Tc,   b = B eps(theta) / Birr(T),   eps = sqrt(cos^2 + sin^2/gamma^2)
    I_i  = Ic0_i (1 + B/B0_i)^(-alpha_i)
    Ic0_i = 10^A_i (1 - t^a_i)^g_i,        B0_i = Bfl_i + Bb_i (1 - t^m_i)^s_i
    alpha_i = aH_i + (aL_i - aH_i) / (1 + exp((t - tA_i)/wA_i))
    q(t) = q_lo + dq / (1 + exp(-(t - t_q)/w_q)),    Birr(T) = Birr0 (1 - t)^s_irr

Each of the 11 coefficients X of component i depends on theta, the angle between B and the tape NORMAL (c-axis):

    X = lo_X + (hi_X - lo_X) sigmoid(c1 + c2 cos 2 theta + c3 K_ab(theta) + c4 K_c(theta))

with the ranges [lo, hi] of slide 17. Component 1's Bfl and Bb take no kernel terms (slide 17). 84 weights, plus
the kernels' w, skew a, theta_ab and w_c: 88, as on the slide; Tc and gamma are fitted too here.

OUR choices, which the slide does not give (the shipped fits are ours, not the talk's):
  * the map onto [lo, hi] is a logistic sigmoid;
  * K_ab(theta) = 1 / (1 + (x_s / w)^2), x = theta - theta_ab wrapped to [-90, 90) deg, skewed as
    x_s = x exp(a tanh(x / w) / 2); K_c the same Lorentzian, unskewed, about theta_ab + 90 deg with width w_c;
  * Ic/w in A/cm instead of Jc: A is log10 of Ic/w, its range the slide's shifted by -log10(52) (the scale that
    puts the slide's weights near ours; it stands for a REBCO layer of 1.9 um and has no other role);
  * Birr0, s_irr, q_lo, dq, t_q, w_q are held at the slide's values (literature: Branch 2020, Dew-Hughes 1974,
    Kramer 1973, Succi 2024, as cited there); Tc (85-95 K) and gamma (1-10) are fitted.
The slide's own 88 numbers do NOT reproduce the data with these choices (KC_SELF_FIELD.md: median 7 %, 95th
percentile 63 %); they need STEAM's definitions of the kernels and the map, and are not shipped.
"""

import json
from pathlib import Path

import numpy as np

from . import DATA_DIR
from .provenance import Documented, Source
from .senatore import n_model, self_field_summary

COEFS = ["A", "a", "g", "Bfl", "Bb", "m", "s", "aL", "aH", "tA", "wA"]
RANGES = dict(A=(3.0 - np.log10(52.0), 7.5 - np.log10(52.0)), a=(0.05, 8.0), g=(0.05, 8.0), Bfl=(1e-4, 5.0),
              Bb=(1e-3, 30.0), m=(0.05, 8.0), s=(0.0, 12.0), aL=(0.0, 6.0), aH=(0.0, 6.0), tA=(0.15, 0.95),
              wA=(0.02, 0.4))  # fmt: skip
BASIS = ["1", "cos2", "Kab", "Kc"]
NO_KERNEL = {(1, "Bfl"), (1, "Bb")}  # slide 17: no kernel terms for these
ANGULAR = ["w", "skew", "theta_ab", "w_c"]
FREE_GLOBAL = ["Tc", "gamma"]
FROZEN = dict(Birr0=90.5, s_irr=1.292, q_lo=1.2, dq=2.88596, t_q=0.95, w_q=0.0443394)


def weight_names():
    """Names of the 84 weights, in the order of a parameter vector: component, coefficient, basis function."""
    out = []
    for i in (1, 2):
        for X in COEFS:
            for b in BASIS:
                if (i, X) in NO_KERNEL and b in ("Kab", "Kc"):
                    continue
                out.append(f"{X}{i}_{b}")
    return out


NAMES = weight_names() + ANGULAR + FREE_GLOBAL


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _wrap(x):
    return (x + 90.0) % 180.0 - 90.0


def kernels(theta_deg, w, skew, theta_ab, w_c):
    """K_ab and K_c at the angle from the normal (deg): our Lorentzians, see the module docstring."""
    x = _wrap(theta_deg - theta_ab)
    xs = x * np.exp(0.5 * skew * np.tanh(x / w))
    xc = _wrap(theta_deg - theta_ab - 90.0)
    return 1.0 / (1.0 + (xs / w) ** 2), 1.0 / (1.0 + (xc / w_c) ** 2)


def ic_per_width(P, T, B, theta_deg):
    """Ic/w (A/cm) at T (K), |B| (T), angle from the tape normal (deg); all broadcast. P: dict keyed by NAMES."""
    T, B, th = np.broadcast_arrays(np.asarray(T, float), np.asarray(B, float), np.asarray(theta_deg, float))
    t = T / P["Tc"]
    tt = np.clip(t, 0.0, 1.0 - 1e-12)
    kab, kc = kernels(th, P["w"], P["skew"], P["theta_ab"], P["w_c"])
    c2 = np.cos(2.0 * np.radians(th))
    basis = dict(zip(BASIS, (1.0, c2, kab, kc)))
    J = 0.0
    for i in (1, 2):
        X = {}
        for name in COEFS:
            z = sum(P[f"{name}{i}_{b}"] * basis[b] for b in BASIS if f"{name}{i}_{b}" in P)
            lo, hi = RANGES[name]
            X[name] = lo + (hi - lo) * _sigmoid(z)
        Ic0 = 10.0 ** X["A"] * (1.0 - tt ** X["a"]) ** X["g"]
        B0 = X["Bfl"] + X["Bb"] * (1.0 - tt ** X["m"]) ** X["s"]
        al = X["aH"] + (X["aL"] - X["aH"]) / (1.0 + np.exp((tt - X["tA"]) / X["wA"]))
        J = J + Ic0 * (1.0 + B / B0) ** (-al)
    th_r = np.radians(th)
    eps = np.sqrt(np.cos(th_r) ** 2 + np.sin(th_r) ** 2 / P["gamma"] ** 2)
    Birr = P["Birr0"] * (1.0 - tt) ** P["s_irr"]
    b = B * eps / Birr
    q = P["q_lo"] + P["dq"] / (1.0 + np.exp(-(tt - P["t_q"]) / P["w_q"]))
    return np.where(t < 1.0, J * np.clip(1.0 - b, 0.0, None) ** q, 0.0)


def start_from_slide():
    """A start vector for the fit: the weights and angular numbers of slide 17 (our forms differ, so this is a
    start, not their fit), Tc 88.64 K, gamma 2.548."""
    W = dict(
        A=((0.4747, -0.02923, 0.04903, 0.1865), (0.5685, -0.2552, -0.2057, 0.167)),
        a=((-2.497, 0.202, 0.3528, -0.8629), (-2.77, 0.6082, -0.188, -0.1911)),
        g=((-1.775, 0.02257, 0.4269, -0.08649), (-1.339, 0.1043, -0.4321, -0.04741)),
        Bfl=((-59.99, 9.628), (-3.24, 9.537, 1.066, -7.123)),
        Bb=((45.97, 45.8), (-0.09266, 3.214, 0.5929, -9.814)),
        m=((-4.458, -0.5874, -0.8226, -0.5137), (-6.619, -8.164, -3.277, -26.32)),
        s=((-2.081, -0.1052, -0.8888, 0.09016), (-7.932, -5.509, -0.00402, -2.368)),
        aL=((9.363, 9.864, -2.547, -15.23), (-2.319, 1.093, 0.7428, -1.398)),
        aH=((-0.4025, -0.1311, -0.7216, -0.3125), (2.481, 4.043, -1.986, -6.196)),
        tA=((-31.34, -34.4, 1.385, -28.08), (3.139, -4.006, 8.069, 5.858)),
        wA=((0.6908, 0.9045, -1.277, -1.241), (-2.533, -0.3609, 1.467, 0.612)),
    )
    P = {}
    for X, (c1, c2) in W.items():
        for i, cs in ((1, c1), (2, c2)):
            for b, v in zip(BASIS, cs):
                P[f"{X}{i}_{b}"] = v
    P.update(w=9.56008, skew=-0.727278, theta_ab=94.3174, w_c=25.0, Tc=88.6433, gamma=2.548)
    return np.array([P[n] for n in NAMES])


def unpack(p):
    return {**dict(zip(NAMES, np.asarray(p, float))), **FROZEN}


PRACHT_FORM = (
    "Functional form: D. Pracht, M. Wozniak, J. Dular, E. Schnaubelt, C. Halvarsson, A. Verweij, 'Data-driven "
    "modelling of temperature-, field- and angle-dependent critical current density in REBCO coated conductors', "
    "ASC 2026, 2MOr2B-07, slide 17 (re-implemented; kernels, map and units are rebco_ai's choices)"
)


class PrachtFit(Documented):
    """Ic/w, sheet Kc and n at one temperature from a fit of the Pracht form (``fitting.fit_pracht``).

    The interface of ``senatore.SenatoreFit``, so that ``sheet.KcFromFit`` and ``PowerLawFitN`` take it:
    ``ic(B, th_surf_deg)`` (A/cm), ``sigma_c``, ``sigma_c_surface``, ``sigma_c_signed``, ``n_from_sigma``.
    The law is closed in T: no interpolation between temperature nodes. n comes from our n fit of the same kind
    (``n_file``), as the form has none.

    T          temperature (K); outside the fitted range raises unless ``extrapolate=True``
    fit_file   the fit (path or dict); n_file the n fit (path or dict) of the same kind
    s_T, n_layers, f2f   as for SenatoreFit
    extrapolate  False: |B| above the fitted range, or T outside it, raise. True: the form's own continuation,
               which is NOT validated (see docs/dev/IC_CHAIN.md). n is NOT continued: outside the fitted
               temperatures the n fit is evaluated at the nearest end; ``params()["n_T_held"]`` is that
               temperature, None inside
    """

    def __init__(self, T, fit_file, n_file, s_T=1.0, n_layers=1, f2f=False, extrapolate=False, source=None):
        d = fit_file if isinstance(fit_file, dict) else json.loads(Path(fit_file).read_text())
        dn = n_file if isinstance(n_file, dict) else json.loads(Path(n_file).read_text())
        if d.get("law") != "Pracht":
            raise ValueError("PrachtFit needs a fit made by fitting.fit_pracht")
        self.kind, self.correction = d.get("kind", "raw"), d.get("correction")
        if dn.get("kind", "raw") != self.kind:
            raise ValueError(f"the Ic fit is {self.kind!r} and the n fit {dn.get('kind', 'raw')!r}: use a matching pair")
        self._P = unpack(d["p"])
        self._pn, self.Tc_n = np.array(dn["p"]), float(dn["Tc"])
        self.T_range, self.Bmax = tuple(d["T_range"]), float(d["B_range"][1])
        self.T, self.s_T, self.nl, self.f2f, self.extrapolate = float(T), s_T, n_layers, f2f, bool(extrapolate)
        if not self.extrapolate and not (self.T_range[0] - 1e-9 <= self.T <= self.T_range[1] + 1e-9):
            raise ValueError(f"T = {self.T:g} K is outside the fitted range {self.T_range[0]:g}-{self.T_range[1]:g} K; "
                             "extrapolate=True uses the form's continuation, which is not validated")  # fmt: skip
        prov = d.get("provenance", {})
        self.source = source or Source(
            f"{PRACHT_FORM}. Parameters: fit by rebco_ai.materials.fitting.fit_pracht to {prov.get('dataset') or 'a dataset'}"
            f", {prov.get('fitted', '')}",
            f"{self.T_range[0]:g}-{self.T_range[1]:g} K, 0-{self.Bmax:g} T; median relative error "
            f"{100 * d.get('median', np.nan):.2f} %, 95th percentile {100 * d.get('p95', np.nan):.2f} %",
        )
        self._Tn = min(max(self.T, self.T_range[0]), self.T_range[1])

    def params(self):
        return dict(T=self.T, s_T=self.s_T, n_layers=self.nl, f2f=self.f2f, extrapolate=self.extrapolate, kind=self.kind,
                    T_fit_range=f"{self.T_range[0]:g}-{self.T_range[1]:g} K", Bmax=self.Bmax, Tc=float(self._P["Tc"]),
                    n_T_held=self._Tn if self._Tn != self.T else None)  # fmt: skip

    def info(self):
        d = super().info()
        d["self_field"] = self_field_summary(self.kind, self.correction)
        return d

    def ic(self, B, th_surf_deg):
        """Ic/w in A/cm at |B| (T) and the signed angle with the tape surface (deg)."""
        B = np.asarray(B, float)
        if not self.extrapolate and np.any(B > self.Bmax * (1 + 1e-9)):
            raise ValueError(f"|B| = {B.max():g} T is above the fitted range (0-{self.Bmax:g} T); extrapolate=True "
                             "uses the form's continuation, which is not validated")  # fmt: skip
        th = np.broadcast_to(np.asarray(th_surf_deg, float), B.shape)
        return ic_per_width(self._P, self.T, B, th + 90.0)

    def sigma_c(self, B, theta_deg):
        """Sheet Kc (A/m) at |B| (T) and the unsigned angle from the tape NORMAL (deg)."""
        B = np.asarray(B, float)
        ts = 90.0 - np.abs(np.asarray(theta_deg, float)) % 180.0
        ts = np.where(ts < -90, ts + 180, ts)
        v = 0.5 * (self.ic(B, ts) + self.ic(B, -ts)) if self.f2f else self.ic(B, ts)
        return self.nl * self.s_T * 100.0 * v

    def sigma_c_surface(self, B, th_surf_deg):
        """Sheet Kc (A/m) of a single tape at the SIGNED angle with the tape surface (deg)."""
        ts = (np.asarray(th_surf_deg, float) + 90.0) % 180.0 - 90.0
        return self.nl * self.s_T * 100.0 * self.ic(np.asarray(B, float), ts)

    def sigma_c_signed(self, Bv, n, w):
        Bv = np.atleast_2d(Bv)
        ts = np.degrees(np.arctan2(np.einsum("ij,ij->i", Bv, n), np.einsum("ij,ij->i", Bv, w)))
        return self.sigma_c_surface(np.linalg.norm(Bv, axis=1), ts)

    def n_from_sigma(self, sigma_c):
        ic_per_w = np.asarray(sigma_c, float) / (self.nl * self.s_T * 100.0)
        return n_model(self._pn, self._Tn, ic_per_w, self.Tc_n)

    def n_value(self, B, theta_deg):
        return self.n_from_sigma(self.sigma_c(B, theta_deg))


def _make(name, dataset, T, self_field, kw):
    if self_field not in ("raw", "corrected"):
        raise ValueError(f"{name}: self_field must be 'raw' or 'corrected', not {self_field!r} (DECISIONS D26)")
    sf = self_field == "corrected"
    stem = {"13708690": "superox_13708690", "23536374": "ffj_23536374"}[dataset]
    n_raw = "n_fit.json" if dataset == "13708690" else "ffj_23536374_n.json"
    kw.setdefault("fit_file", DATA_DIR / "fits" / f"{stem}_pracht{'_sf' if sf else ''}.json")
    kw.setdefault("n_file", DATA_DIR / "fits" / (f"{stem}_sf_n.json" if sf else n_raw))
    return PrachtFit(T, **kw)


def superox(T, self_field="raw", **kw):
    """PrachtFit of RRI dataset 13708690 (SuperOx), fitted by us. self_field "raw" or "corrected": ASK the user."""
    return _make("pracht.superox", "13708690", T, self_field, kw)


def ffj(T, self_field="raw", **kw):
    """PrachtFit of RRI dataset 23536374 (Faraday Factory Japan), fitted by us. self_field: as for ``superox``."""
    return _make("pracht.ffj", "23536374", T, self_field, kw)
