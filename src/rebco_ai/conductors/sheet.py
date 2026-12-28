"""Constitutive laws of sheet elements: sheet current density K (A/m) -> electric field E (V/m).

Each law provides
    kc(Bt, Bn, T)      critical sheet current density per element (A/m), see ``critical_current``
    E(K, kc, aux=None) (E, dE/dK) per element

Ported from ``sc2d/materials.py`` and the variable-n module of ``striation/``; reproduces them to round-off
(``tests/unit/test_materials_ic.py``).
"""

import numpy as np

from ..materials.provenance import Documented, Source
from .parallel import parallel_law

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
        E, dE, _ = parallel_law(K, kc, self.g_cu if aux is None else aux, self.n, self.Ec)
        return E, dE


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
    ``Bfloor`` because measured-data fits rise steeply towards zero field.

    signed=False: the field angle is folded to 0..90 degrees from the normal. A single tape is not mirror
    symmetric, so this is one orientation used for every sheet, or with a fit made with ``f2f=True`` the mean
    of the two, which is right for a sheet that stands for a face-to-face pair.
    signed=True: the fit is evaluated at the signed angle with the sheet's surface, atan2(Bn, Bt) in the
    sheet's own frame (t from p1 to p2, n to its left), times the sheet's ``face``: for models in which every
    tape is a sheet and neighbours face each other (``em2d.Sheet(face=+1)`` and ``face=-1`` alternating). The
    fit must have ``sigma_c_surface(B, signed_angle_deg)`` and must not itself average (``f2f=False``)."""

    field_dependent = True

    def __init__(self, fit, Bfloor=1e-3, signed=False):
        self.fit = fit
        self.Bfloor = float(Bfloor)
        self.signed = bool(signed)
        if self.signed:
            if not hasattr(fit, "sigma_c_surface"):
                raise ValueError("signed=True needs a fit with sigma_c_surface(B, signed angle with the surface in degrees)")
            if getattr(fit, "f2f", False):
                raise ValueError("signed=True with a fit that averages the two orientations (f2f=True): choose one")
        self.source = getattr(fit, "source", None)

    def __call__(self, Bt, Bn, T=None):
        if self.signed:
            Bt, Bn = np.asarray(Bt, float), np.asarray(Bn, float)
            return self.fit.sigma_c_surface(np.maximum(np.hypot(Bt, Bn), self.Bfloor), np.degrees(np.arctan2(Bn, Bt)))
        Bm, th = field_angle(Bt, Bn)
        return self.fit.sigma_c(np.maximum(Bm, self.Bfloor), th)

    def info(self):
        return dict(law=type(self).__name__, parameters=dict(Bfloor=self.Bfloor, signed_field_angle=self.signed), fit=self.fit.info())


class PowerLawFitN(PowerLaw):
    """Power law with BOTH Kc and n taken per element from a measured fit: E = Ec (|K|/Kc(B,th))^n(B,th).

    The fit must provide ``sigma_c(B, theta)`` and ``n_from_sigma(sigma_c)``. n is clipped to
    [nmin, nmax]; ``n_clipped`` / ``n_seen`` count how often, and a run where the clip binds widely has its
    creep set by the clip, not by the data. n is cached in ``kc()`` and used in ``E()``, so both must be
    called on the same elements, ``kc()`` first; ``E()`` raises otherwise.
    """

    def __init__(self, fit, Ec=EC, nmin=3.0, nmax=60.0, signed=False):
        self.fit = fit
        self.kc_model = KcFromFit(fit, signed=signed)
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


# ------------------------------------------------------------------------- laws that follow the temperature
# ``Model2D.T`` holds a temperature per element when a thermal model is coupled (``quench.sheets2d``); these laws
# use it. Without a temperature they evaluate at their reference temperature T0.
class OhmicT(Documented):
    """Normal-conducting sheet whose resistivity follows temperature and field: E = rho(T, |B|) / thickness K.
    ``rho``: a callable (T, B) -> Ohm m; ``copper(thickness, RRR, T0)`` builds one for copper, from
    ``materials.copper.rho_cu`` or, with ``source=``, from that source of ``materials.cryo``'s registry ("NIST" is
    the strand models' default; 0.4 % apart above 77 K, and different below 0.1 T in a field)."""

    field_dependent = True  # through the magnetoresistance
    source = Source("linear resistor with the resistivity function given by the user", "that of the function")

    def __init__(self, thickness, rho, T0, name="normal sheet"):
        self.thickness, self.rho_of, self.T0, self.name = float(thickness), rho, float(T0), name

    @classmethod
    def copper(cls, thickness, RRR, T0, source=None):
        rho_cu = _rho_cu(source)
        obj = cls(thickness, lambda T, B: rho_cu(T, RRR, B), T0, name=f"copper sheet, RRR {RRR:g}" + (f", rho {source}" if source else ""))
        obj.source, obj.RRR = rho_cu.source, float(RRR)
        return obj

    def kc(self, Bt, Bn, T=None):
        return np.ones(np.shape(Bt))

    def aux(self, Bt, Bn, T=None):
        T = np.full(np.shape(Bt), self.T0) if T is None else T
        return self.rho_of(T, np.hypot(Bt, Bn)) / self.thickness

    def E(self, K, kc, aux=None):
        r = self.rho_of(self.T0, 0.0) / self.thickness if aux is None else aux
        return r * K, np.broadcast_to(r, np.shape(K)).astype(float)


class Stabilised(PowerLawCu):
    """REBCO power law in parallel with its copper, both following the temperature: the critical current
    through ``kc_model(Bt, Bn, T)`` (``critical_current.KcLinearT``, ``KcOfT``), the copper's sheet conductance
    as t_cu / rho_cu(T, RRR, |B|). What a tape does when it quenches: the current moves into the copper as Kc
    falls, and the copper heats.
    ``t_cu``: total copper thickness of the sheet (m); for a line standing for several tapes, of all of them.
    ``source``: None for ``materials.copper.rho_cu``; a source of copper's resistivity in ``materials.cryo``'s
    registry otherwise (as ``OhmicT.copper``)."""

    def __init__(self, kc_model, n, t_cu, RRR, T0, Ec=EC, source=None):
        super().__init__(kc_model, n, 0.0, Ec)
        self.t_cu, self.RRR, self.T0 = float(t_cu), float(RRR), float(T0)
        self.rho_cu = _rho_cu(source)

    def kc(self, Bt, Bn, T=None):
        return self.kc_model(Bt, Bn, T)

    def aux(self, Bt, Bn, T=None):
        T = np.full(np.shape(Bt), self.T0) if T is None else T
        return self.t_cu / self.rho_cu(T, self.RRR, np.hypot(Bt, Bn))


def _rho_cu(source):
    """Copper's resistivity (T, RRR, B) -> Ohm m: ``materials.copper.rho_cu`` when no source is named, the named
    source of ``materials.cryo``'s registry otherwise."""
    if source is None:
        from ..materials.copper import rho_cu

        return rho_cu
    from ..materials import cryo

    return cryo.fit("copper", "rho", source)


# ------------------------------------------------------------------- what a model asks of a law it did not write
# The first of the type questions that the conductor interface takes out of the models (DECISIONS D70,
# ``docs/dev/CONDUCTOR_INTERFACE.md`` section 1): each was answered inline, and not in the same way, by ``Model2D``
# and ``Model3D``.
def depends_on_field(law):
    """Whether the law's critical current or resistance depends on the field, so that the model has to evaluate the
    field of its own currents. A law says so with ``field_dependent``; a power law's dependence is its Kc model's.
    A law that says nothing is taken to depend on it: until 0.122.13 ``Model2D`` did that and ``Model3D`` took the
    opposite, so that the same user-written law had its self field in 2D and silently not in 3D. Assuming the
    dependence costs a field evaluation; assuming none gives a wrong Kc without a word."""
    if not getattr(law, "field_dependent", True):
        return False
    km = getattr(law, "kc_model", None)
    return True if km is None else bool(getattr(km, "field_dependent", True))


def parallel_conductance(law, aux=None):
    """The conductance of the metal in parallel with the law's superconductor, in S (per element where ``aux`` is):
    what ``law.aux(Bt, Bn, T)`` gave for a law that has one (``Stabilised``), the law's own ``g_cu`` otherwise
    (``PowerLawCu``), 0 for a law without a superconductor or without a parallel path. (``OhmicT`` has an ``aux``
    too, and it is a RESISTANCE: the one name for two quantities is why this is asked here and not in a model.)"""
    if not isinstance(law, PowerLaw):
        return 0.0
    return aux if hasattr(law, "aux") else getattr(law, "g_cu", 0.0)


def is_power_law(law):
    """Whether the law is a power law E = Ec (K / Kc)^n, so that a model may treat its elements as stiff: cap a Newton
    update by Kc and linearise through the inverse law. True for ``PowerLaw`` and its subclasses, and for a law of the
    user's own that has ``n`` and ``Ec`` (the two numbers the inverse law needs). Until 0.122.22 ``Model2D`` asked
    for ``n`` alone or the class, ``Model3D`` for the class alone: a user's own power law was stiff in 2D and not
    in 3D. For every law of this module the three tests agree."""
    return isinstance(law, PowerLaw) or (hasattr(law, "n") and hasattr(law, "Ec"))


def is_shunted(law):
    """A power law with a metal in parallel whose conductance is given per element (``aux``: it follows field and
    temperature, ``Stabilised``): the elements whose share of the current the Newton cuts have to ask for."""
    return is_power_law(law) and hasattr(law, "aux")


# ------------------------------------------------------------------------- the self field and a fit's kind (D26)
def fit_kind(law):
    """The kind of the critical-current fit behind a sheet law: "raw", "self_field_corrected", or None when the
    law is not built on a measured fit (a Kim law, a table, a constant)."""
    for obj in (law, getattr(law, "kc_model", None), getattr(law, "fit", None), getattr(getattr(law, "kc_model", None), "fit", None)):
        k = getattr(obj, "kind", None)
        if isinstance(k, str):
            return k
    return None


def self_field_check(law, self_field_on):
    """The mismatch message for a law in a model with (``self_field_on=True``) or without the self field, or None.

    For the solvers: ``Model2D`` has the self field in Kc unless built with ``field_ops=False``; ``Model3D`` when
    ``self.self_field``. A raw fit with the self field on counts it twice (5-8 % of Ic at zero field, 3-12 % in the
    ab peak up to 8 T at 20-40 K on the RRI tapes); a corrected fit with it off misses it."""
    k = fit_kind(law)
    if k == "raw" and self_field_on:
        return ("a RAW critical-current fit (Ic against the applied field) in a model with the self field ON: the self "
                "field is counted twice at low field. Use the self-field-corrected fit (e.g. senatore.ffj(T, "
                "self_field='corrected')) or confirm that raw is intended (DECISIONS D26)")  # fmt: skip
    if k == "self_field_corrected" and not self_field_on:
        return ("a SELF-FIELD-CORRECTED critical-current fit in a model with the self field OFF: the self field the "
                "measurement contained is missing. Use the raw fit or switch the self field on (DECISIONS D26)")  # fmt: skip
    return None


def warn_self_field(law, self_field_on, stacklevel=3):
    """``self_field_check`` as a warning (``materials.SelfFieldMismatchWarning``); returns the message or None."""
    import warnings

    from ..materials import SelfFieldMismatchWarning

    msg = self_field_check(law, self_field_on)
    if msg is not None:
        warnings.warn(msg, SelfFieldMismatchWarning, stacklevel=stacklevel)
    return msg
