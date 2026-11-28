"""Critical sheet current density models: ``kc(Bt, Bn, T) -> A/m``.

A sheet element carries a current density K (A/m of width). ``Bt`` is the field component in the sheet plane
(perpendicular to the current) and ``Bn`` the component normal to the sheet, i.e. along the c-axis, both in
tesla. Every model includes ``layers``, the number of REBCO layers one sheet stands for.

Ported from ``sc2d/materials.py`` of the research code; reproduces it to round-off
(``tests/unit/test_materials_ic.py``).
"""

import warnings

import numpy as np

from .provenance import Documented, Source


class KcConst(Documented):
    """Field-independent Kc."""

    field_dependent = False  # lets a solver skip the dKc/dB Newton term
    source = Source("constant, user input", "any")

    def __init__(self, kc0):
        self.kc0 = float(kc0)

    def __call__(self, Bt, Bn, T=None):
        return np.full(np.shape(Bt), self.kc0)


class KcKim(Documented):
    """Kim-like law, Jc = Jc0 / (1 + sqrt((k B_par)^2 + B_perp^2 + Beps^2) / B0)^alpha; Kc = Jc delta layers."""

    field_dependent = True
    source = Source(
        "PSI, 'FEM modelling benchmark of ReBCO cables for HTS HFM', 25 July 2024",
        "self field of a 5-tape stack at the benchmark temperature; no temperature dependence",
        notes="Benchmark law, not a conductor characterisation.",
    )

    def __init__(self, Jc0=3e11, B0=42.65e-3, alpha=0.7, k=0.29515, delta=2e-6, Beps=2e-3, layers=1.0):
        self.Jc0, self.B0, self.alpha, self.k, self.delta, self.Beps, self.layers = Jc0, B0, alpha, k, delta, Beps, layers

    def __call__(self, Bt, Bn, T=None):
        Bm = np.sqrt((self.k * Bt) ** 2 + Bn**2 + self.Beps**2)
        return self.Jc0 / (1.0 + Bm / self.B0) ** self.alpha * self.delta * self.layers


# Parameter sets of the Fleiter-Ballarino law. alpha in A T/m^2 (1 MA T/mm^2 = 1e12), fields in T, Tc0 in K.
# The note's own fit (its table 2), to a Fujikura tape, for a REBCO layer taken as 2 um thick:
FLEITER_FUJIKURA_2014 = dict(Tc0=93.0, n=1.0, n1=1.4, n2=4.45, pab=1.0, qab=5.0, Bi0ab=250.0, a=0.1, gab=1.63,
                             aab=68.3e12, pc=0.5, qc=2.5, Bi0c=140.0, gc=2.44, ac=1.86e12, g0=0.03, g1=0.25, g2=0.06,
                             g3=0.058, nu=1.85)  # fmt: skip
# The HTS14 block-coil benchmark's refit AT 20 K ONLY to RRI dataset 23536374 (used with delta = 1.9 um):
FLEITER_HTS14_20K = dict(Tc0=93.0, n=1.0, n1=1.4, n2=4.45, pab=1.0, qab=3.0, Bi0ab=250.0, a=0.1, gab=1.63, aab=1.6e14,
                         pc=0.5, qc=2.5, Bi0c=140.0, gc=2.44, ac=7.2e12, g0=0.1, g1=0.25, g2=0.06, g3=0.058, nu=1.85)  # fmt: skip
FLEITER = FLEITER_HTS14_20K  # the name used by the research code

_NOTE = (
    "J. Fleiter, A. Ballarino, 'Parameterization of the critical surface of REBCO conductors from Fujikura', "
    "CERN TE-MSC Internal Note 2014-24, EDMS 1426239 (2014)"
)
FLEITER_SOURCES = {
    "fujikura_2014": Source(
        f"{_NOTE}: functional form and parameters (table 2)",
        "Fujikura tape (manufacturer data): 0.5-17 T, 4.2-77 K, all angles. Typical error 5 %, up to 20-30 % at "
        "50-77 K (the note's table 3)",
        notes="Symmetric about the perpendicular and parallel directions. Diverges as 1/B towards zero field: "
        "the note excluded B < 0.5 T. Jc refers to a 2 um REBCO layer.",
    ),
    "hts14_20K": Source(
        f"Functional form: {_NOTE}. PARAMETERS: NOT the note's. Those of the HTS14 block-coil benchmark (GetDP "
        "model coil_ta.pro), refitted at 20 K to Robinson Research Institute dataset 23536374, with the "
        "benchmark's low-field treatment (Beps, cap)",
        "20 K ONLY, 0-8 T: within 8 % of dataset 23536374 there. At other temperatures the law does NOT follow "
        "that dataset (+56 % at 40 K, up to a factor 3 at 77.5 K)",
        notes="Differs from the note's table 2 in g0 (0.1, note 0.03), qab (3, note 5), ac (7.2e12, note 1.86e12 "
        "A T/m^2), aab (1.6e14, note 6.83e13) and delta (1.9 um, note 2 um). delta is the effective REBCO "
        "thickness: it sets the loss amplitude strongly (1.35 -> 2.7 um nearly halves it).",
    ),
    "user": Source(f"Functional form: {_NOTE}. Parameters supplied by the user", "as stated by the user"),
}


def fleiter_jc(p, Bm, th_c, T, cap=False):
    """The Fleiter-Ballarino formula: Jc (A/m^2) at field Bm (T), angle th_c from the c-axis (rad, 0..pi/2) and
    temperature T (K); all broadcast. ``p`` is a parameter dict like ``FLEITER_FUJIKURA_2014``."""
    t = T / p["Tc0"]
    Bic = p["Bi0c"] * (1 - t ** p["n"])
    fab = (1 - t ** p["n1"]) ** p["n2"] + p["a"] * (1 - t ** p["n"])
    Biab = p["Bi0ab"] * fab
    bc = np.minimum(Bm / Bic, 0.999999)
    bab = np.minimum(Bm / Biab, 0.999999)
    Jcc = p["ac"] / Bm * bc ** p["pc"] * (1 - bc) ** p["qc"] * (1 - t ** p["n"]) ** p["gc"]
    Jcab = p["aab"] / Bm * bab ** p["pab"] * (1 - bab) ** p["qab"] * fab ** p["gab"]
    g = p["g0"] + p["g1"] * np.exp(-p["g2"] * np.exp(p["g3"] * T) * Bm)
    J = Jcc + (Jcab - Jcc) / (1 + np.abs((th_c - np.pi / 2) / g) ** p["nu"])
    return np.minimum(J, Jcab) if cap else J


class KcFleiter(Documented):
    """Fleiter-Ballarino law Jc(B, theta, T); Kc = Jc delta layers. The temperature is fixed at construction.

        Jc = Jc,c + (Jc,ab - Jc,c) / (1 + |(theta - pi/2) / g|^nu),   theta from the c-axis
        Jc,c  = ac / B  b_c^pc  (1 - b_c)^qc  (1 - t^n)^gc,                      b_c  = B / (Bi0c (1 - t^n))
        Jc,ab = aab / B b_ab^pab (1 - b_ab)^qab f^gab,  f = (1 - t^n1)^n2 + a (1 - t^n),  b_ab = B / (Bi0ab f)
        g = g0 + g1 exp(-g2 exp(g3 T) B),   t = T / Tc0

    Three ways to get one:
        KcFleiter.fujikura_2014(T)    the original note's fit to a Fujikura tape, 4.2-77 K, 0.5-17 T
        KcFleiter.hts14(T=20)         the HTS14 benchmark's parameters: a fit to 20 K data ONLY, warns elsewhere
        KcFleiter.from_fit(fit, T)    your own parameters from ``fitting.fit_fleiter`` on your own dataset
    ``KcFleiter(T, ...)`` with no ``p`` is the benchmark set, as in the research code.

    Low field: the c-axis term goes as 1/B; unrepaired, the benchmark set is 2.4 times the data at 0.1 T.
    ``Beps`` > 0 evaluates the law at |B|_eff = sqrt(B^2 + Beps^2) and ``cap`` limits Jc to the ab-plane value.
    Both are additions of the benchmark, NOT part of the note. With Beps = 0 the law refuses fields below
    ``B_min`` (0.5 T, the note's lower limit) instead of returning a diverging value.
    """

    field_dependent = True

    def __init__(self, T=20.0, delta=1.9e-6, Beps=0.6, layers=1.0, p=None, cap=True, origin=None, B_min=0.5,
                 source=None, T_fit=None, kind="raw"):  # fmt: skip
        # "raw": fitted to measured Ic against the applied field (every preset set is); "self_field_corrected":
        # fitted to self-field-corrected data (DECISIONS D26)
        self.kind = kind
        if p is None:
            p, origin, T_fit = FLEITER_HTS14_20K, "hts14_20K", (20.0, 20.0)
        self.T, self.delta, self.Beps, self.layers, self.p, self.cap = float(T), delta, Beps, layers, dict(p), cap
        self.origin = origin or ("hts14_20K" if self.p == FLEITER_HTS14_20K else "user")
        if self.origin == "hts14_20K":
            T_fit = (20.0, 20.0)
        self.B_min = float(B_min)
        self.source = source or FLEITER_SOURCES[self.origin]
        self.T_fit = T_fit
        if T_fit is not None and not (T_fit[0] - 1e-9 <= self.T <= T_fit[1] + 1e-9):
            rng = f"{T_fit[0]:g} K only" if T_fit[0] == T_fit[1] else f"{T_fit[0]:g}-{T_fit[1]:g} K"
            warnings.warn(
                f"KcFleiter ({self.origin}) at T = {self.T:g} K: these parameters are a fit to data at {rng}. "
                "Outside that the law's temperature terms are unchecked"
                + (" (HTS14 set: +56 % at 40 K, a factor 3 at 77.5 K against its dataset)." if self.origin == "hts14_20K" else "."),
                stacklevel=3,
            )

    @classmethod
    def hts14(cls, T=20.0, delta=1.9e-6, Beps=0.6, layers=1.0, cap=True):
        """The HTS14 benchmark law. Its parameters are a fit to 20 K data only: any other T warns."""
        return cls(T, delta, Beps, layers, FLEITER_HTS14_20K, cap, origin="hts14_20K")

    @classmethod
    def fujikura_2014(cls, T, layers=1.0, Beps=0.0, cap=False, delta=2e-6):
        """The note's own fit (table 2) for a Fujikura tape. As published: no low-field repair, so it refuses
        B < 0.5 T unless Beps > 0 is set (a modification the note does not contain). Fitted on 4.2-77 K."""
        return cls(T, delta, Beps, layers, FLEITER_FUJIKURA_2014, cap, origin="fujikura_2014", T_fit=(4.2, 77.0))

    @classmethod
    def from_fit(cls, fit, T, layers=1.0, Beps=None, cap=None):
        """From the result of ``fitting.fit_fleiter`` (a dict, or the path of its saved JSON)."""
        if not isinstance(fit, dict):
            import json
            from pathlib import Path

            fit = json.loads(Path(fit).read_text())
        prov = fit.get("provenance", {})
        src = Source(
            f"Functional form: {_NOTE}. Parameters: fit by rebco_ai.materials.fitting.fit_fleiter to dataset "
            f"{prov.get('dataset') or '(not named)'}, {prov.get('fitted', '')}",
            f"{fit['T_range'][0]:g}-{fit['T_range'][1]:g} K, {fit['B_range'][0]:g}-{fit['B_range'][1]:g} T; rms residual "
            f"{100 * fit['rms']:.1f} % in ln Ic",
        )
        return cls(T, fit["delta"], fit["Beps"] if Beps is None else Beps, layers, fit["p"],
                   fit["cap"] if cap is None else cap, origin="user", B_min=fit["B_range"][0], source=src,
                   T_fit=tuple(fit["T_range"]), kind=fit.get("kind", "raw"))  # fmt: skip

    def params(self):
        return dict(T=self.T, delta=self.delta, Beps=self.Beps, layers=self.layers, cap=self.cap, origin=self.origin,
                    kind=self.kind, **{f"p_{k}": v for k, v in self.p.items()})  # fmt: skip

    def jc(self, Bm, th_c):
        """Jc in A/m^2 at |B|_eff = Bm (T) and angle th_c (rad) between B and the c-axis."""
        return fleiter_jc(self.p, Bm, th_c, self.T, self.cap)

    def __call__(self, Bt, Bn, T=None):
        if self.Beps == 0.0 and np.any(Bt**2 + Bn**2 < self.B_min**2 * (1 - 1e-9)):
            raise ValueError(
                f"KcFleiter with Beps = 0 evaluated below {self.B_min:g} T: the law diverges as 1/B and was not "
                "fitted there. Set Beps > 0 (and cap=True) to use the benchmark's low-field repair."
            )
        Bm = np.sqrt(Bt**2 + Bn**2 + self.Beps**2)
        th_c = np.arctan2(np.abs(Bt), np.abs(Bn) + 1e-12)
        return self.jc(Bm, th_c) * self.delta * self.layers

    def ic(self, B, th_surf_deg):
        """Ic/w in A/cm per layer-group at |B| (T) and the angle with the tape surface (deg): the convention of
        ``senatore.SenatoreFit.ic``, for cross-checks."""
        B = np.asarray(B, float)
        th = np.radians(np.asarray(th_surf_deg, float))
        return 0.01 * self(B * np.cos(th), B * np.sin(th))


class KcTable(Documented):
    """Bilinear table of Kc per layer (A/m) against |B| (T) and the angle from the sheet normal (deg, 0..90).

    The angle is folded to [0, 90], which is exact for face-to-face tape pairs and an average otherwise.
    Outside the table's field range the end values are held. Result is scaled by ``layers * s_T``.
    """

    field_dependent = True

    def __init__(self, Bs, ths, tab, layers=1.0, s_T=1.0, source=None):
        self.B = np.asarray(Bs, float)
        self.th = np.asarray(ths, float)
        self.tab = np.asarray(tab, float)
        self.layers, self.s_T = layers, s_T
        self.source = source or Source("user-supplied table", f"|B| {self.B[0]:g}-{self.B[-1]:g} T, held outside")

    def __call__(self, Bt, Bn, T=None):
        Bm = np.hypot(Bt, Bn)
        cos = np.abs(Bn) / np.maximum(Bm, 1e-12)
        th = np.degrees(np.arccos(np.clip(cos, 0, 1)))
        Bc = np.clip(Bm, self.B[0], self.B[-1])
        i = np.clip(np.searchsorted(self.B, Bc) - 1, 0, len(self.B) - 2)
        wB = (Bc - self.B[i]) / (self.B[i + 1] - self.B[i])
        j = np.clip(np.searchsorted(self.th, th) - 1, 0, len(self.th) - 2)
        wt = (th - self.th[j]) / (self.th[j + 1] - self.th[j])
        v = (1 - wB) * ((1 - wt) * self.tab[i, j] + wt * self.tab[i, j + 1]) + wB * (
            (1 - wt) * self.tab[i + 1, j] + wt * self.tab[i + 1, j + 1]
        )
        return self.layers * self.s_T * v


# ------------------------------------------------------------------------- temperature dependence for quench
class KcLinearT(Documented):
    """Kc(B, T) = Kc(B) (Tc - T) / (Tc - T0) between T0 and Tc: the linear approximation of the critical
    current against temperature at fixed field, from which the current-sharing temperature
    T_cs = T0 + (Tc - T0) (1 - I / Ic) follows. Held at Kc(B) below T0, and at ``floor`` times Kc(B) from Tc on
    (not zero: a power law divides by Kc; above Tc the current must have a parallel normal path, as in
    ``sheet.Stabilised``).

    A textbook approximation, not a fit: it is exact at T0 and at Tc and nowhere else, and REBCO's Ic(T) is
    concave below it at high field. For numbers that matter take the temperature dependence from data (``KcOfT``).
    ``Tc`` is the temperature at which Ic vanishes AT THE FIELD of interest, not the zero-field Tc."""

    field_dependent = True
    source = Source("linear interpolation of Ic between the reference temperature and Tc (textbook approximation)",
                    "T0 to Tc; exact only at the two ends")  # fmt: skip

    def __init__(self, kc_model, T0, Tc, floor=1e-4):
        if not Tc > T0:
            raise ValueError("Tc must lie above T0")
        self.kc_model, self.T0, self.Tc, self.floor = kc_model, float(T0), float(Tc), float(floor)
        self.field_dependent = getattr(kc_model, "field_dependent", True)

    def ratio(self, T):
        return np.clip((self.Tc - np.asarray(T, float)) / (self.Tc - self.T0), self.floor, 1.0)

    def __call__(self, Bt, Bn, T=None):
        k = self.kc_model(Bt, Bn)
        return k if T is None else k * self.ratio(T)

    def info(self):
        d = super().info()
        d["kc_at_T0"] = self.kc_model.info() if hasattr(self.kc_model, "info") else type(self.kc_model).__name__
        return d


class KcOfT(Documented):
    """Kc(B, T) interpolated linearly in T between models given at several temperatures, {T: kc_model}: the way
    to carry a measured temperature dependence (for instance ``sheet.KcFromFit(senatore.superox(T))`` at a few
    T). Held at the first model below the lowest temperature and at the last above the highest; put a model
    that is (nearly) zero at the top if the conductor is to lose its critical current there."""

    field_dependent = True
    source = Source("linear interpolation in temperature between the models given", "the temperatures given; held outside")

    def __init__(self, models, T0=None):
        self.Ts = np.array(sorted(models), float)
        if len(self.Ts) < 2:
            raise ValueError("KcOfT needs models at two temperatures at least")
        self.models = [models[T] for T in sorted(models)]
        self.T0 = float(self.Ts[0] if T0 is None else T0)

    def __call__(self, Bt, Bn, T=None):
        Bt, Bn = np.asarray(Bt, float), np.asarray(Bn, float)
        T = np.clip(np.full(Bt.shape, self.T0) if T is None else np.asarray(T, float), self.Ts[0], self.Ts[-1])
        j = np.clip(np.searchsorted(self.Ts, T, side="right") - 1, 0, len(self.Ts) - 2)
        out = np.empty(Bt.shape)
        for i in np.unique(j):
            sel = j == i
            w = (T[sel] - self.Ts[i]) / (self.Ts[i + 1] - self.Ts[i])
            out[sel] = (1.0 - w) * self.models[i](Bt[sel], Bn[sel]) + w * self.models[i + 1](Bt[sel], Bn[sel])
        return out

    def info(self):
        d = super().info()
        d["temperatures_K"] = self.Ts.tolist()
        return d
