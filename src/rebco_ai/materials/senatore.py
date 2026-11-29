"""Ic(B, theta, T) and n of a REBCO tape from a Senatore-type angular decomposition fitted to measured data.

Model (per temperature; theta = angle between B and the tape SURFACE, signed, in radians):

    Ic/w = L(I1, G1; th - th_ab) + L(I2, G2; th - th_ab - d2) + C(I3, G3; th - th_ab - 90 deg - dc)
    L(I, G; x) = I / (pi G) / (cos^2 x + sin^2 x / G^2)                       (Lorentzian in tan x)
    I_k = A_k (1 + Beff/B0_k)^(-alpha_k) (1 - B/Birr_k)_+^q,   Beff = sqrt(B^2 + Bsf^2)
    G_k = Gmin_k + (Gmax_k - Gmin_k) sigmoid(s0_k + s1_k ln Beff)
    th_ab = th_inf + dth / (1 + Beff/Bth)

The first two components are the sharp and the broad ab-plane peaks. The c-axis component C is a
Lorentzian (``c_kind="L"``, the shipped fit) or Senatore's Gaussian (``"G"``). The decomposition follows
C. Senatore et al. (HiTAT 2025) and Babouche et al., Supercond. Sci. Technol. 39 085021 (2026); the closed
form in B and the fit are ours.

n-value, tied to Ic:  n - 1 = exp(n0 + n1 t + n2 t^2) (Ic / Iref)^(b0 + b1 t + b2 t^2),
                      Iref = 1000 A/cm (1 - t)^1.35,  t = T / Tc_n.

Ported from ``striation/jc_fit.py``, ``fit_pert.py`` and ``fit_n.py``; reproduces them to round-off
(``tests/unit/test_materials_ic.py``). Two deliberate differences from the old code:
  * the width ranges and the c-axis kind are per-fit data, not module globals mutated on load;
  * above the highest fitted temperature (85 K) the old code silently held Ic at its last value, non-zero at
    Tc, and its n diverged, then turned complex. Here Ic goes to zero at Tc by a power law pinned to the
    dataset's own self-field points (``t_high="tc"``, see SenatoreFit); ``"hold"`` gives the old behaviour.
"""

import json
from pathlib import Path

import numpy as np

from . import DATA_DIR
from .provenance import Documented, Source

D2R = np.pi / 180
_TN = ["lBsf", "th_inf", "dth", "lBth", "d2", "dc", "q"]
_KN = ["lA", "lB0", "alpha", "lBirr", "s0", "s1"]
NAMES = _TN + [f"{n}{k}" for k in (1, 2, 3) for n in _KN]


def self_field_summary(kind, correction):
    """What a fit says about the self field, for ``info()`` and the run report."""
    if kind == "raw":
        return dict(kind="raw", meaning="fit of the measured Ic against the APPLIED field. A model with the self "
                    "field on counts it twice at low field (DECISIONS D26, docs/dev/KC_SELF_FIELD.md)")  # fmt: skip
    c = correction or {}
    return dict(kind=kind, meaning="local sheet law: the measured bridge, modelled with the self field on, "
                "reproduces the measured Ic. For models WITH the self field", bridge=c.get("bridge"),
                factor_range=c.get("factor_range"), round_trip=c.get("round_trip"))  # fmt: skip


def lorentzian(x, I0, G):
    return I0 / (np.pi * G) / (np.cos(x) ** 2 + np.sin(x) ** 2 / G**2)


def gaussian(x, I0, G):
    c2 = np.maximum(np.cos(x) ** 2, 1e-12)
    return I0 / (np.sqrt(2 * np.pi) * G) / c2 * np.exp(-np.minimum(np.tan(x) ** 2 / (2 * G**2), 700))


def _sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def components(P, B, th, width_ranges, c_kind="L"):
    """The three components of Ic/w (A/cm) at |B| (T) and surface angle th (rad). P: dict keyed by NAMES."""
    Beff = np.sqrt(B**2 + np.exp(P["lBsf"]) ** 2)
    thab = P["th_inf"] + P["dth"] / (1 + Beff / np.exp(P["lBth"]))
    out = []
    for k, ctr in zip((1, 2, 3), (0.0, P["d2"], 90 * D2R + P["dc"])):
        I = (
            np.exp(P[f"lA{k}"])
            * (1 + Beff / np.exp(P[f"lB0{k}"])) ** (-P[f"alpha{k}"])
            * np.clip(1 - B / np.exp(P[f"lBirr{k}"]), 0, None) ** P["q"]
        )
        g0, g1 = width_ranges[k - 1]
        G = g0 + (g1 - g0) * _sigmoid(P[f"s0{k}"] + P[f"s1{k}"] * np.log(Beff))
        x = th - thab - ctr
        out.append(lorentzian(x, I, G) if (k < 3 or c_kind == "L") else gaussian(x, I, G))
    return out


def n_model(p, T, Ic, Tc):
    """n(T, Ic/w in A/cm). Valid for T < Tc only: Iref -> 0 at Tc."""
    t = T / Tc
    return 1 + np.exp(p[0] + p[1] * t + p[2] * t**2) * (Ic / (1000 * (1 - t) ** 1.35)) ** (p[3] + p[4] * t + p[5] * t**2)


SUPEROX_13708690 = Source(
    "Our fit (fit_pert2, 25 coefficients per temperature) to: S. Wimbush, N. Strickland, A. Pantoja (2021), "
    "'Critical current characterisation of SuperOx YBCO 2G HTS superconducting wire', Robinson Research "
    "Institute, figshare dataset",
    "data: 15-85 K, 0-8 T, all angles; Ic/w and n. Extrapolated: B > 8 T by a power law in B, T < 15 K by the "
    "15-20 K log-rate, 85 K to Tc = 88.2 K by a power law through the measured self-field points.",
    url="https://doi.org/10.6084/m9.figshare.13708690.v1",
    notes="Fit residual (rms in ln Ic): 1.4-4.2 % at 15-70 K, 8-10 % at 75-85 K. One sample (SOX021, 1 mm bridge). Scale to the actual conductor with s_T (calibrate_sT). The fitted "
    "ab peak stays flat in B at 15-30 K; the high-field extrapolation imposes a minimum slope.",
)


class SenatoreFit(Documented):
    """Ic/w, sheet Kc and n at one temperature, from a fit file.

    T          temperature (K)
    s_T        scale factor from the database tape to the actual conductor
    n_layers   REBCO layers one sheet stands for
    f2f        True: average of the two mirror orientations (face-to-face tape pairs)
    extrapolate  False (default): the fit covers its data only. A temperature below the lowest fitted one, or
               a field above Bmax, raises ValueError. True: use the continuations below; ``info()`` then
               reports it. Measured on the data by hiding nodes and predicting them: over 10 K downwards
               +4 % on average (+7 % in the ab plane, single points +20 to +26 %), over 15 K +7 to +8 %
               (+12 to +14 % in the ab plane), always too HIGH; from 3 T to 8 T (the same ratio as 8 T to
               21 T) -17 to -22 % in perpendicular field at 20-40 K and +25 to +39 % at 65 K.
    t_extrap   below the lowest fitted T: "rate" continues the log-slope of the two lowest nodes, "clamp" holds
    t_high     above the highest fitted T (T_fit = 85 K for the shipped fit):
               "tc" (default): Ic(B, th, T) = Ic(B, th, T_fit) ((Tc - T) / (Tc - T_fit))^p_tc, zero from Tc up.
                    Tc = 88.2 K and p_tc = 1.64 put the curve through the dataset's self-field points at 85 K
                    (111 A/cm) and 87.5 K (9.2 A/cm); Ic is at the measurement floor from 90 K. In field the
                    same factor is an ASSUMPTION, of little weight: at 85 K Ic is already below 1 A/cm at 1 T.
                    n is held at its T_fit value up to Tc and is 1 (ohmic) from Tc up.
               "hold": the old code's behaviour, Ic stays at its T_fit value and does NOT go to zero at Tc.
               "raise": refuse T > T_fit.
    Tc, p_tc   override the two numbers above (Tc defaults to the n fit's Tc)
    Bmax       upper end of the fitted field range (T); default 8 T, or what an extended fit file states for
               this temperature. Above it (with extrapolate=True) Ic = Ic(Bmax) (B/Bmax)^-m(theta)

    n outside the temperatures of the n data is NOT continued: the n model's temperature terms are evaluated at
    the nearest end (n still follows Ic). ``params()["n_T_held"]`` is that temperature, None when T is inside.
    """

    def __init__(self, T=77.5, s_T=1.0, n_layers=1, f2f=False, fit_file=None, n_file=None, t_extrap="rate",
                 t_high="tc", Tc=None, p_tc=1.64, Bmax=None, source=SUPEROX_13708690, extrapolate=False):  # fmt: skip
        d = fit_file if isinstance(fit_file, dict) else json.loads(Path(fit_file or DATA_DIR / "fits" / "pert2_fit.json").read_text())
        dn = n_file if isinstance(n_file, dict) else json.loads(Path(n_file or DATA_DIR / "fits" / "n_fit.json").read_text())
        # what the fit is of: the measured Ic against the APPLIED field ("raw"; every file written before the
        # self-field correction existed is raw and says nothing), or the local sheet law ("self_field_corrected")
        self.kind = d.get("kind", "raw")
        self.correction = d.get("correction")
        if dn.get("kind", "raw") != self.kind:
            raise ValueError(f"the Ic fit is {self.kind!r} and the n fit {dn.get('kind', 'raw')!r}: use a matching pair")
        self._GR = [tuple(g) for g in d["GR"]]
        self.c_kind = d.get("c_kind", "L")
        self._Tg = np.array(d["T"])
        self._P = [dict(zip(NAMES, np.array(p))) for p in d["p"]]
        self._pn = np.array(dn["p"])
        self.Tc_n = float(dn["Tc"])
        if Bmax is None:  # a fit extended with borrowed ratios reaches higher fields at its lower temperatures
            Bmax = next((b for t, b in d.get("Bmax_by_T", []) if T <= t), 8.0)
        self.T, self.s_T, self.nl, self.f2f, self.Bmax = float(T), s_T, n_layers, f2f, float(Bmax)
        self.constraint = d.get("constraint")
        self.T_data_min = float(d.get("T_data_min", self._Tg[0]))
        self.t_extrap, self.t_high, self.extrapolate = t_extrap, t_high, bool(extrapolate)
        if T < self._Tg[0] and not self.extrapolate:
            raise ValueError(
                f"T = {T:g} K is below the fitted range ({self._Tg[0]:g}-{self._Tg[-1]:g} K). There is no data "
                "there. extrapolate=True continues the fit downwards (too high by ~4 % over 10 K and ~8 % over "
                "15 K on average, more in the ab plane); see SenatoreFit."
            )
        self.source = source
        self._warned_B, self.B_max_requested = False, 0.0
        if T < self._Tg[0]:  # permitted, never silent (DECISIONS D36)
            self._range_warning(
                f"T = {T:g} K is below its fitted range ({self._Tg[0]:g}-{self._Tg[-1]:g} K): Ic is continued downwards "
                f"(t_extrap={t_extrap!r}), not data. Measured by hiding nodes: too high by about 4 % over 10 K and 8 % over "
                "15 K on average, more in the ab plane."
            )
        self.Tc = float(self.Tc_n if Tc is None else Tc)
        self.p_tc = float(p_tc)
        T_fit = float(self._Tg[-1])
        if t_high not in ("tc", "hold", "raise"):
            raise ValueError(f"t_high must be 'tc', 'hold' or 'raise', not {t_high!r}")
        if T > T_fit and t_high == "raise":
            raise ValueError(f"T = {T} K is above the fitted range ({T_fit:g} K) and t_high='raise'")
        # factor on Ic above the fitted range: 1 inside it, and for "hold"
        self._f_high = 1.0
        if T > T_fit and t_high == "tc":
            if self.Tc <= T_fit:
                raise ValueError(f"Tc = {self.Tc} K must lie above the fitted range ({T_fit:g} K)")
            self._f_high = max((self.Tc - T) / (self.Tc - T_fit), 0.0) ** self.p_tc
        self._dT_low = max(self._Tg[0] - T, 0.0) if t_extrap == "rate" else 0.0
        Tc = min(max(T, self._Tg[0]), self._Tg[-1])
        i = min(np.searchsorted(self._Tg, Tc, side="right") - 1, len(self._Tg) - 2)
        self._i, self._w = i, (Tc - self._Tg[i]) / (self._Tg[i + 1] - self._Tg[i])
        # the n model is used inside the range of the n DATA only: below it, its temperature terms are held
        self._Tn = min(max(self.T, self.T_data_min), self._Tg[-1])

    def _range_warning(self, text):
        """A ``MaterialRangeWarning`` that names the fit. Given with a registry of its own, so that Python does not
        swallow it as a repetition when a second run in the same process meets the same text: every run's report
        must have it (the report records the warnings raised while it is open)."""
        import warnings

        from . import MaterialRangeWarning

        title = (self.source.url or self.source.citation[:80]) if self.source is not None else "no source stated"
        warnings.warn_explicit(f"SenatoreFit ({title}; {self.kind}) is used OUTSIDE its data. {text}", MaterialRangeWarning, __file__, 0, registry={})

    def params(self):
        return dict(T=self.T, s_T=self.s_T, n_layers=self.nl, f2f=self.f2f, extrapolate=self.extrapolate,
                    extrapolated_in_T=bool(self.T < self._Tg[0]), extrapolated_in_B=bool(self.B_max_requested > self.Bmax),
                    B_max_requested=self.B_max_requested if self.B_max_requested > self.Bmax else None, t_extrap=self.t_extrap,
                    borrowed_below_K=self.T_data_min if self.constraint else None,
                    borrowed_above_T=float(self.constraint["B_ref"]) if self.constraint else None,
                    t_high=self.t_high, Tc=self.Tc, p_tc=self.p_tc, Bmax=self.Bmax, c_kind=self.c_kind,
                    T_fit_range=f"{self._Tg[0]:g}-{self._Tg[-1]:g} K", kind=self.kind,
                    n_T_held=self._Tn if self._Tn != self.T else None)  # fmt: skip

    def info(self):
        d = super().info()
        d["self_field"] = self_field_summary(self.kind, self.correction)
        return d

    def _lnic(self, B, th):
        f = lambda P: np.log(sum(components(P, B, th, self._GR, self.c_kind)))
        if self._w == 0.0:
            v = f(self._P[self._i])
        else:
            v = (1 - self._w) * f(self._P[self._i]) + self._w * f(self._P[self._i + 1])
        if self._dT_low > 0:
            v = v + self._dT_low * (f(self._P[0]) - f(self._P[1])) / (self._Tg[1] - self._Tg[0])
        return v

    def ic(self, B, th_surf_deg):
        """Ic/w in A/cm at |B| (T) and the signed angle with the tape surface (deg)."""
        B = np.asarray(B, float)
        thd = np.broadcast_to(np.asarray(th_surf_deg, float), B.shape)
        th = np.radians(thd)
        if self._f_high != 1.0:
            return self._f_high * self._ic_fit(B, thd, th)
        return self._ic_fit(B, thd, th)

    def _ic_fit(self, B, thd, th):
        hi = B > self.Bmax
        if not hi.any():
            return np.exp(self._lnic(B, th))
        if not self.extrapolate:
            raise ValueError(
                f"|B| = {B.max():g} T is above the fitted range (0-{self.Bmax:g} T). There is no data there. "
                "extrapolate=True continues the fit by a power law in B (errors of 20-40 % over a factor 2.7 "
                "in field); see SenatoreFit."
            )
        self.B_max_requested = max(self.B_max_requested, float(B.max()))
        if not self._warned_B:  # permitted, never silent (DECISIONS D36): once per fit object
            self._warned_B = True
            self._range_warning(
                f"|B| = {B.max():g} T is above its fitted range (0-{self.Bmax:g} T) at T = {self.T:g} K: Ic is continued by "
                "a power law in B, not data (errors of 20-40 % over a factor 2.7 in field, measured by hiding data). Said "
                "once per fit; params()['B_max_requested'] has the largest field asked for."
            )
        v = self._lnic(np.minimum(B, self.Bmax), th)
        v1 = self._lnic(np.full(B.shape, 0.9 * self.Bmax), th)
        m_loc = -(v - v1) / np.log(1 / 0.9)
        ts = (thd + 90.0) % 180.0 - 90.0
        m_floor = 0.75 - 0.5 / (1 + (ts / 10.0) ** 2)
        m = np.maximum(m_loc, m_floor)
        return np.exp(np.where(hi, v - m * np.log(np.maximum(B, 1e-9) / self.Bmax), v))

    def sigma_c(self, B, theta_deg):
        """Sheet Kc (A/m) at |B| (T) and the unsigned angle from the tape NORMAL (deg)."""
        B = np.asarray(B, float)
        ts = 90.0 - np.abs(np.asarray(theta_deg, float)) % 180.0
        ts = np.where(ts < -90, ts + 180, ts)
        v = 0.5 * (self.ic(B, ts) + self.ic(B, -ts)) if self.f2f else self.ic(B, ts)
        return self.nl * self.s_T * 100.0 * v

    def sigma_c_surface(self, B, th_surf_deg):
        """Sheet Kc (A/m) of a single tape at |B| (T) and the SIGNED angle with the tape surface (deg): the
        angle of ``ic``. A single tape is not mirror symmetric (its ab peak is tilted), so +angle and -angle
        differ; which is which for a given tape is a matter of which face carries the REBCO and which way its
        width points (``em2d.Sheet(face=...)``)."""
        ts = (np.asarray(th_surf_deg, float) + 90.0) % 180.0 - 90.0
        return self.nl * self.s_T * 100.0 * self.ic(np.asarray(B, float), ts)

    def sigma_c_signed(self, Bv, n, w):
        """Sheet Kc (A/m) of single tapes: field vectors Bv (N, 3), REBCO-side normals n and width directions w."""
        Bv = np.atleast_2d(Bv)
        Bm = np.linalg.norm(Bv, axis=1)
        ts = np.degrees(np.arctan2(np.einsum("ij,ij->i", Bv, n), np.einsum("ij,ij->i", Bv, w)))
        ts = (ts + 90.0) % 180.0 - 90.0
        return self.nl * self.s_T * 100.0 * self.ic(Bm, ts)

    def n_from_sigma(self, sigma_c):
        """n from a sheet Kc already evaluated with this fit (avoids evaluating Ic twice)."""
        sigma_c = np.asarray(sigma_c, float)
        if self._f_high == 0.0:  # at or above Tc: normal state
            return np.ones_like(sigma_c)
        ic_per_w = sigma_c / (self.nl * self.s_T * 100.0 * self._f_high)  # n is held at its T_fit value
        return n_model(self._pn, self._Tn, ic_per_w, self.Tc_n)

    def n_value(self, B, theta_deg):
        """n at |B| (T) and the angle from the tape normal (deg)."""
        return self.n_from_sigma(self.sigma_c(B, theta_deg))


FFJ_23536374 = Source(
    "Our fit (rebco_ai.materials.fitting, 25 coefficients per temperature) to: A. Pantoja, S. Wimbush, "
    "N. Strickland (2023), 'Critical current characterisation of Faraday Factory Japan YBCO 2G HTS "
    "superconducting wire', Robinson Research Institute, figshare dataset",
    "data: 20-85 K, 0-8 T, all angles; Ic/w and n. Extrapolated: B > 8 T by a power law in B, T < 20 K by the "
    "20-25 K log-rate, 85 K to Tc = 88.2 K by a power law through the measured self-field points.",
    url="https://doi.org/10.6084/m9.figshare.23536374.v4",
    notes="Fit residual (rms in ln Ic): 1.2-4.8 % at 20-70 K, 8-10 % at 75-85 K. One sample (FDY003, 0.5 mm "
    "bridge), described by the database as a 'best ever' tape: scale to the actual conductor with s_T. "
    "4.2 K is an extrapolation over 16 K.",
)


_BORROWED = (
    " EXTENDED beyond the dataset with field and temperature RATIOS of another tape of the same family (FFJ/SuperOx "
    "#3155, full width, five angles; R. Babouche et al., Supercond. Sci. Technol. 39 085021 (2026), "
    "doi:10.1088/1361-6668/ae940e, fig. 1, digitised)"
)
_BORROWED_VALIDITY = (
    " Borrowed, not measured on this tape: 4.2 K to the lowest dataset temperature, and 8-19 T up to 40 K. "
    "Error measured by hiding dataset nodes and rebuilding them the same way (tests/reference/"
    "test_ic_constrained_fit.py): in temperature, over a 20 K step, 5-7 % rms with a bias within 6 % at all "
    "fields, worst single points 18 %; in field, from 4 to 8 T, 6-11 % rms with a bias down to -9 %, worst 24 %."
)
_BORROWED_NOTES = (
    " The other tape's LEVEL and ANISOTROPY do not transfer and were not used. At 4.2 K the angular shape between "
    "15 and 80 degrees and everything below 2-7 T rest on the lowest measured temperature of the dataset. n below "
    "the dataset's lowest temperature: the n model's temperature terms are held there."
)


def _extended(src):
    return Source(src.citation + "." + _BORROWED, src.validity + _BORROWED_VALIDITY, url=src.url, notes=src.notes + _BORROWED_NOTES)


_SF_NOTE = (
    " SELF-FIELD CORRECTED (DECISIONS D26): refitted so that the measured bridge, modelled with its self field "
    "(rebco_ai.materials.bridge, em2d thin sheet), reproduces the measured Ic. A local sheet law for models with "
    "the self field ON. Below about 0.5 T it rests on the law's form: the data do not fix Kc at zero LOCAL field."
)


def _corrected(src):
    return Source(src.citation + ". Self-field corrected by rebco_ai (docs/dev/KC_SELF_FIELD.md)", src.validity,
                  url=src.url, notes=src.notes + _SF_NOTE)  # fmt: skip


def _choose(name, self_field, extended):
    if self_field not in ("raw", "corrected"):
        raise ValueError(f"{name}: self_field must be 'raw' (Ic against the applied field: for models without the "
                         f"self field) or 'corrected' (local law: for models with it), not {self_field!r}")  # fmt: skip
    if self_field == "corrected" and extended:
        raise ValueError(f"{name}: no self-field-corrected EXTENDED fit is shipped. The extension is borrowed above "
                         "2 T, where the correction is small outside the ab peak; use extended=True with 'raw', or "
                         "build one with fitting.constrain_with_ratios on the corrected fit")  # fmt: skip


def superox(T, extended=False, self_field="raw", **kw):
    """SenatoreFit of RRI dataset 13708690 (SuperOx YBCO 2G): the general-purpose fit of the research code.

    self_field  "raw" (the default, unchanged since the research code): Ic/w against the APPLIED field.
                "corrected": the local sheet law of the same data, for models with the self field on (DECISIONS
                D26). ASK the user which one; ``info()`` says which it is.
    extended=True: the raw fit extended to 4.2 K and, up to 40 K, to 19 T with ratios borrowed from another
    tape (``fitting.constrain_with_ratios``, DECISIONS D12). Read its ``info()`` before quoting a number.
    """
    _choose("superox", self_field, extended)
    if self_field == "corrected":
        kw.setdefault("fit_file", DATA_DIR / "fits" / "superox_13708690_sf_ic.json")
        kw.setdefault("n_file", DATA_DIR / "fits" / "superox_13708690_sf_n.json")
        kw.setdefault("source", _corrected(SUPEROX_13708690))
    if extended:
        kw.setdefault("fit_file", DATA_DIR / "fits" / "superox_13708690_extended_ic.json")
        kw.setdefault("source", _extended(SUPEROX_13708690))
    return SenatoreFit(T=T, **kw)


def ffj(T, extended=False, self_field="raw", **kw):
    """SenatoreFit of RRI dataset 23536374 (Faraday Factory Japan YBCO 2G).

    self_field: as for ``superox``.
    Approach to Tc: self-field Ic/w is 118.6 A/cm at 85 K, 5.7 at 87.5 K and 0.1 at 90 K. With Tc = 88.2 K
    (not determined independently: two points fix one of Tc and the exponent) the exponent is 2.0.
    extended=True: as for ``superox``. The tape the ratios come from is much further from this one in level
    and anisotropy (0.32-0.67 of its lift factor) than from the SuperOx tape.
    """
    _choose("ffj", self_field, extended)
    sf = self_field == "corrected"
    name = "ffj_23536374_extended_ic.json" if extended else ("ffj_23536374_sf_ic.json" if sf else "ffj_23536374_ic.json")
    kw.setdefault("fit_file", DATA_DIR / "fits" / name)
    kw.setdefault("n_file", DATA_DIR / "fits" / ("ffj_23536374_sf_n.json" if sf else "ffj_23536374_n.json"))
    kw.setdefault("p_tc", 2.0)
    kw.setdefault("source", _extended(FFJ_23536374) if extended else (_corrected(FFJ_23536374) if sf else FFJ_23536374))
    return SenatoreFit(T=T, **kw)


def calibrate_sT(fit, Ic_target, width, B, theta_deg):
    """s_T that puts the fit's Ic at (B, theta from normal) onto Ic_target (A) for a tape of ``width`` (m).
    Ic is linear in s_T, so this is a division. Returns (s_T, Kc before, Kc target)."""
    kc0 = float(np.atleast_1d(fit.sigma_c(np.atleast_1d(B), np.atleast_1d(theta_deg)))[0])
    kc_t = float(Ic_target) / float(width)
    return fit.s_T * kc_t / kc0, kc0, kc_t
