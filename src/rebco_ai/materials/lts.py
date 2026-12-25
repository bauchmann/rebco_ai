"""Critical current DENSITY of the low-temperature superconductors, Jc(B, T) in A/m^2 of superconductor (Nb-Ti)
or of whatever area the fit's constant refers to (Nb3Sn: usually the non-copper area).

These are laws of a round, isotropic strand: they take |B|. The sheet laws of ``critical_current`` (Kc in A/m,
field split into the parts along and across a tape) are for tapes; a strand model takes these.

    NbTi     L. Bottura's fit (2000), with the parameter sets of its table 2 and of its LHC strand
    Nb3Sn    the ITER-2008 law of L. Bottura and B. Bordini (2009); the paper gives no parameter set, so the
             user gives one

Both are written from the papers.

SELF FIELD OF THE STRAND. A strand carrying its critical current in a test adds its own field to the applied one. A fit is
"raw" (Ic against the applied field) or "self_field_corrected" (against a field that includes the strand's own, by
some rule: at the strand's surface, at the radius of the filament zone, or from a resolved model). ``kind`` says which, as
for tapes (DECISIONS D26), and ``correction`` by which rule. A model must put back what the correction took out, by the
same rule, and nothing if the fit is raw: ``check_self_field`` warns where the two do not match. The safest pair is raw
data and no self field of the strand in the model. Bottura's paper does not say which its data are, so the published sets
are "not stated": find out for the strand at hand.
"""

import warnings

import numpy as np

from . import SelfFieldMismatchWarning
from .provenance import Documented, Source

__all__ = ["KINDS", "NBTI_SETS", "Nb3Sn", "NbTi", "check_self_field"]

KINDS = ("raw", "self_field_corrected", "not stated")


def check_self_field(law, added):
    """Warn (``SelfFieldMismatchWarning``) if a model that adds the strand's self field by the rule ``added`` (a text;
    None: it adds none) does not match how the law's data were treated."""
    if law.kind == "not stated":
        msg = "the critical-current fit does not say whether its data are self-field corrected"
    elif law.kind == "raw" and added is not None:
        msg = f"a raw fit (Ic against the applied field) with the strand's self field added ({added}) counts it twice"
    elif law.kind == "self_field_corrected" and added is None:
        msg = "a self-field-corrected fit in a model without the strand's self field misses it: the margins are too large"
    elif law.kind == "self_field_corrected" and law.correction and law.correction != added:
        msg = f"the fit was corrected by the rule '{law.correction}' and the model adds the self field by '{added}'"
    else:
        return
    warnings.warn(msg, SelfFieldMismatchWarning, stacklevel=3)

_NBTI = "L. Bottura, 'A practical fit for the critical surface of NbTi', IEEE Trans. Appl. Supercond. 10 (2000) 1054"
_DOI_NBTI = "https://doi.org/10.1109/77.828413"

# C0 in T: the fits are of Jc / Jc(5 T, 4.2 K). range: field (T) and temperature (K) of the data
NBTI_SETS = {
    "lhc_outer": dict(Bc20=14.5, Tc0=9.2, C0=27.04, alpha=0.57, beta=0.90, gamma=2.32, label="strand of the LHC main "
                      "dipole's outer cable (Nb-47Ti), section IV", err="5 % standard deviation, 11 % at most (low field)",
                      rng="0-11 T (below 1.5 T from magnetisation), 1.9 and 4.2 K"),
    "spencer": dict(Bc20=14.5, Tc0=9.2, C0=23.8, alpha=0.57, beta=0.90, gamma=1.90, label="Nb-46.5Ti, Spencer 1979, table 2",
                    err="5 % standard deviation, 20 % at most (zero field)", rng="0-8 T, 4.2-9 K"),
    "somerkoski": dict(Bc20=14.2, Tc0=8.5, C0=28.6, alpha=0.76, beta=0.85, gamma=1.76, label="Nb-46.5Ti, Somerkoski 1987, table 2",
                       err="1.5 % standard deviation, 3.5 % at most", rng="2-9 T, 2.5 and 4.2 K"),
    "taylor": dict(Bc20=14.4, Tc0=8.9, C0=28.5, alpha=0.64, beta=0.75, gamma=2.30, label="Nb-44Ti, Taylor 1972, table 2",
                   err="2.3 % standard deviation, 4.1 % at most", rng="1-9 T, 1.9-5 K"),
    "morgan_ssc": dict(Bc20=14.4, Tc0=9.2, C0=37.7, alpha=0.89, beta=1.10, gamma=2.09, label="SSC wire, Morgan 1989, table 2",
                       err="1.2 % standard deviation, 1.5 % at most", rng="4-8 T, 2.5-7.5 K"),
    "hudson": dict(Bc20=14.25, Tc0=9.35, C0=28.4, alpha=0.80, beta=0.89, gamma=1.87, label="Nb-46.5Ti (IMI), Hudson 1981, table 2",
                   err="5 % standard deviation, 17 % at most (low field, above 8 K)", rng="0.5-9 T, 2.5-8.5 K"),
}  # fmt: skip


class _Surface(Documented):
    """What the two laws share: the pinning-force form Jc = F(b, t) / B, zero from the critical field on, and the
    current-sharing temperature."""

    kind = "not stated"
    correction = None
    field_dependent = True

    def treated(self, kind, correction=None):
        """Say how the data were treated: kind one of ``KINDS``, correction the rule by its name. Returns the law."""
        if kind not in KINDS:
            raise ValueError(f"kind is one of {KINDS}")
        self.kind, self.correction = kind, correction
        return self

    def _field(self, B):
        B = np.abs(np.asarray(B, float))
        if self.Beps > 0.0:
            return np.sqrt(B**2 + self.Beps**2)
        if np.any(B == 0.0):
            raise ValueError(f"{type(self).__name__}: Jc goes as B^-{1 - self._low:.2g} towards zero field and was asked "
                             "for B = 0. Set Beps > 0 (T) to evaluate at sqrt(B^2 + Beps^2)")  # fmt: skip
        return B

    def __call__(self, B, T):
        return self.jc(B, T)

    def tcs(self, B, J, iterations=60):
        """Current-sharing temperature (K): Jc(B, Tcs) = J, by bisection between 0 K and Tc(B). Where J exceeds
        the law's Jc at 0 K there is none: nan."""
        B, J = np.broadcast_arrays(np.asarray(B, float), np.asarray(J, float))
        lo, hi = np.zeros(B.shape), np.array(self.tc(B), float) * np.ones(B.shape)
        none = J > self.jc(B, lo)
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            above = self.jc(B, mid) > J
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        return np.where(none, np.nan, 0.5 * (lo + hi))


    def quench_field(self, B, J, T, iterations=60):
        """Where the load line meets the critical surface: the field Bq (T) with Jc(Bq, T) = J Bq / B, for a conductor
        at the field B with the current density J, the field taken as proportional to the current (no saturation). B / Bq is
        the fraction of the load line in use, above 1 beyond the surface."""
        B, J, T = np.broadcast_arrays(np.abs(np.asarray(B, float)), np.abs(np.asarray(J, float)), np.asarray(T, float))
        lo, hi = np.zeros(B.shape), np.array(self.bc2(T), float) * np.ones(B.shape)  # Jc falls with B, the line rises
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            below = self.jc(mid, T) * B > J * mid
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)


class NbTi(_Surface):
    """Bottura's law, with t = T / Tc0 and b = B / Bc2(T):

        Jc = Jc_ref C0 / B  b^alpha (1 - b)^beta (1 - t^1.7)^gamma,      Bc2 = Bc20 (1 - t^1.7)

    Jc_ref: Jc at 5 T and 4.2 K (A/m^2), the conductor's own. The published constants do not return exactly 1
    there, because they are a fit (0.977 for the LHC strand): Jc(5, 4.2) is Jc_ref within the fit's error.
    ``NbTi.published(name, Jc_ref)`` takes a set of ``NBTI_SETS``."""

    def __init__(self, Jc_ref, C0, alpha, beta, gamma, Bc20=14.5, Tc0=9.2, n=1.7, Beps=0.0, source=None):
        self.Jc_ref, self.C0, self.alpha, self.beta, self.gamma = float(Jc_ref), float(C0), float(alpha), float(beta), float(gamma)
        self.Bc20, self.Tc0, self.n, self.Beps = float(Bc20), float(Tc0), float(n), float(Beps)
        self._low = self.alpha
        self.source = source or Source(f"Functional form: {_NBTI}. Parameters supplied by the user", "as stated by the user", _DOI_NBTI)

    @classmethod
    def published(cls, name, Jc_ref, Beps=0.0):
        s = NBTI_SETS[name]
        src = Source(f"{_NBTI}; {s['label']}", s["rng"], _DOI_NBTI, f"Fit error: {s['err']}. Jc(5 T, 4.2 K) is the user's")
        return cls(Jc_ref, s["C0"], s["alpha"], s["beta"], s["gamma"], s["Bc20"], s["Tc0"], Beps=Beps, source=src)

    def bc2(self, T):
        """Upper critical field (T)."""
        return self.Bc20 * np.maximum(1.0 - (np.asarray(T, float) / self.Tc0) ** self.n, 0.0)

    def tc(self, B):
        """Critical temperature at the field B (K)."""
        return self.Tc0 * np.maximum(1.0 - np.abs(np.asarray(B, float)) / self.Bc20, 0.0) ** (1.0 / self.n)

    def jc(self, B, T):
        """A/m^2; zero at and above Bc2(T)."""
        B = self._field(B)
        h = np.maximum(1.0 - (np.asarray(T, float) / self.Tc0) ** self.n, 0.0)
        b = np.minimum(B / np.maximum(self.Bc20 * h, 1e-300), 1.0)
        return self.Jc_ref * self.C0 / B * b**self.alpha * (1.0 - b) ** self.beta * h**self.gamma


class Nb3Sn(_Surface):
    """The ITER-2008 law, eps the intrinsic strain (applied strain minus the strain ``eps_max`` at the maximum):

        Jc   = C / B  s(eps) (1 - t^1.52) (1 - t^2) b^p (1 - b)^q
        b    = B / Bc2(T, eps),  Bc2 = Bc20max s(eps) (1 - t^1.52)
        t    = T / Tc(0, eps),   Tc(B, eps) = Tc0max s^(1/3) (1 - B / Bc2(0, eps))^(1/1.52)
        s    = 1 + [Ca1 (sqrt(esh^2 + e0a^2) - sqrt((eps - esh)^2 + e0a^2)) - Ca2 eps] / (1 - Ca1 e0a)
        esh  = Ca2 e0a / sqrt(Ca1^2 - Ca2^2)

    C in A T/m^2 gives Jc on the area C refers to. Strain is fixed at construction (``strain``, applied). The
    paper gives no parameters, so there is no default. Its authors restrict the strain function to eps above
    -0.8 %: below it the law refuses."""

    def __init__(self, C, Bc20max, Tc0max, p=0.5, q=2.0, Ca1=0.0, Ca2=0.0, eps0a=0.0, eps_max=0.0, strain=0.0, Beps=0.0, source=None):
        self.C, self.Bc20max, self.Tc0max, self.p, self.q = float(C), float(Bc20max), float(Tc0max), float(p), float(q)
        self.Ca1, self.Ca2, self.eps0a, self.eps_max, self.strain = float(Ca1), float(Ca2), float(eps0a), float(eps_max), float(strain)
        self.Beps = float(Beps)
        self._low = self.p
        eps = self.strain - self.eps_max
        if self.Ca1 == 0.0 and self.Ca2 == 0.0:
            self.s = 1.0  # no strain dependence given
        else:
            if not self.Ca1 > abs(self.Ca2):
                raise ValueError("the strain function needs Ca1 > |Ca2|")
            if eps < -0.008:
                raise ValueError(f"intrinsic strain {100 * eps:.2f} %: the law's strain function holds above -0.8 % only")
            self.s = float(self.strain_function(eps))
            if self.s <= 0.0:
                raise ValueError(f"the strain function is {self.s:.3g} at intrinsic strain {100 * eps:.2f} %: outside its range")
        self.source = source or Source(
            "Functional form: L. Bottura, B. Bordini, 'Jc(B,T,eps) parameterization for the ITER Nb3Sn production', "
            "IEEE Trans. Appl. Supercond. 19 (2009) 1521. Parameters supplied by the user",
            "parameters: as stated by the user; the form was tested on 0.5-19 T, 2.35-16 K, intrinsic strain above -0.8 %",
            "https://doi.org/10.1109/TASC.2009.2018278",
        )

    def strain_function(self, eps):
        esh = self.Ca2 * self.eps0a / np.sqrt(self.Ca1**2 - self.Ca2**2)
        r = lambda e: np.sqrt(e**2 + self.eps0a**2)
        eps = np.asarray(eps, float)
        return 1.0 + (self.Ca1 * (r(esh) - r(eps - esh)) - self.Ca2 * eps) / (1.0 - self.Ca1 * self.eps0a)

    def _t(self, T):
        return np.minimum(np.asarray(T, float) / (self.Tc0max * self.s ** (1.0 / 3.0)), 1.0)

    def bc2(self, T):
        """Upper critical field at the law's strain (T)."""
        return self.Bc20max * self.s * (1.0 - self._t(T) ** 1.52)

    def tc(self, B):
        """Critical temperature at the field B and the law's strain (K)."""
        return self.Tc0max * self.s ** (1.0 / 3.0) * np.maximum(1.0 - np.abs(np.asarray(B, float)) / (self.Bc20max * self.s), 0.0) ** (1.0 / 1.52)

    def jc(self, B, T):
        """A/m^2 of the area C refers to; zero at and above Bc2(T)."""
        B, t = self._field(B), self._t(T)
        b = np.minimum(B / np.maximum(self.bc2(T), 1e-300), 1.0)
        return self.C / B * self.s * (1.0 - t**1.52) * (1.0 - t**2) * b**self.p * (1.0 - b) ** self.q
