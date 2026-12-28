"""Persistent currents in the filaments of a strand: magnetisation with the full history of the field.

The model is the one ROXIE runs as its standard (C. Voellinger, M. Aleksa, S. Russenschuck, "Calculation of persistent
currents in superconducting magnets", Phys. Rev. ST Accel. Beams 3 (2000) 122402; the layer integral as printed in B.
Auchmann, R. de Maria, S. Kurz, S. Russenschuck, "2-D electromagnetic model of fast-ramping superconducting magnets",
Proc. ICAP 2006, WEA4IS03), written here from its assumptions. The closed forms below are derived in this file, none
is taken from ROXIE's source; one and two layers agree with ROXIE's own closed form to 1e-10 (checked when written):

  * a round filament of radius r in a field of modulus B along a direction that the magnetisation follows (1D);
  * shielding currents +-Jc in layers between concentric circles of radius (1 - q) r, q the relative depth, the two
    halves of a layer carrying opposite currents: a full disc of radius rho has the moment (4/3) Jc rho^3 per length;
  * within the filament Jc = F / sqrt(B), with F = Jc(B, T) sqrt(B) from the critical surface at the field now. The
    field then falls into the filament as B^(3/2) = B_s^(3/2) -+ (3/2) mu0 F x, x the depth, and the relative depth
    is q = x / D with D = 2 r (1 + ln 1/2), the depth of a slab that is penetrated at the same field as the filament;
  * every reversal of the field starts a new layer from the surface and freezes the profile underneath. The state is
    the stack of the fields at which the reversals happened; a layer that reaches the one before wipes both out
    (return-point memory). A filament that was never fully penetrated has a field-free core (virgin).

So a layer whose surface field was B_k, of sense s (-1 shielding a rising field, +1 a falling one), between the
relative depths a and b contributes

    mu0 M = s mu0 F r (4 / pi) int_a^b (1 - q)^2 u(q)^(-1/3) dq,   u = B_k^(3/2) + s c q,   c = (3/2) mu0 F D

which is elementary: with w = B_k^(3/2) + s c the integrand is (w - u)^2 u^(-1/3) / c^2 and

    int = [ (3/2) w^2 u^(2/3) - (6/5) w u^(5/3) + (3/8) u^(8/3) ] / (s c^3)   between u(a) and u(b).

Where c is small against B_k^(3/2), which is every filament above a fraction of a tesla, the three terms cancel to
1 / c^3 of their size: the integral is then taken by an 8-point Gauss rule, exact to rounding for an integrand that
varies by a few per cent. (ROXIE evaluates the closed form everywhere; its magnetisation carries that noise, 1e-8
relative for a 6 um filament at 2 T, harmless in a relaxation and fatal to a derivative.)

Differences from ROXIE's implementation, on purpose: a reversal layer that penetrates the whole of a virgin filament
ends the virgin state (ROXIE keeps the core field-free); and the history lives in the accepted states only, a trial
field of a Newton iteration never changes it.
What the model does not have, as ROXIE's: the transport current's share of the filament, and a field that turns
without changing its modulus (it carries the magnetisation round with it, without loss).
"""

import numba as nb
import numpy as np

from .parallel import parallel_law

MU0 = 4e-7 * np.pi
DEPTH = 2.0 * (1.0 + np.log(0.5))  # D / r
B_FLOOR = 1e-4  # T: F is taken at this field below it (Jc sqrt(B) of the fits is finite at zero, the fits are not)
LMAX = 64  # reversals remembered per strand

_GX, _GW = np.polynomial.legendre.leggauss(8)

__all__ = ["FilamentMagnetisation", "Strand"]


@nb.njit(cache=True)
def _sort_in(h, L, xi, virgin, b, c):
    """The stack h[:L] (last entry: the field now), the sense xi of the outermost layer and the virgin flag after the
    field has moved to b. c = (3/2) mu0 F D: a layer between the fields x and y is |x^1.5 - y^1.5| / (2 c) deep."""
    if L == 0:
        if b > 0.0:
            h[0] = b
            return 1, -1.0, True
        return 0, 0.0, True
    while True:
        top = h[L - 1]
        if b == top:
            return L, xi, virgin
        d = -1.0 if b > top else 1.0
        if L == 1:
            if d == xi:
                h[0] = b
                return 1, xi, virgin
            if abs(top**1.5 - b**1.5) >= 2.0 * c:  # the new layer takes the whole filament
                h[0] = b
                return 1, d, False
            h[1] = b
            return 2, d, virgin
        if d == xi:  # the outermost layer, begun at h[L - 2], grows
            if L == 2:
                if abs(h[0] ** 1.5 - b**1.5) >= 2.0 * c:
                    h[0] = b
                    return 1, xi, False
                h[1] = b
                return 2, xi, virgin
            lim = h[L - 3]
            if (b < lim) if d < 0 else (b > lim):
                h[L - 1] = b
                return L, xi, virgin
            L -= 2  # it has reached the layer before: both are gone, the one underneath continues
            continue
        lim = h[L - 2]  # a reversal: back towards the last turning point
        if (b > lim) if d > 0 else (b < lim):
            if L == LMAX:  # forget the oldest pair: the innermost layers, which carry the least moment
                for k in range(2, L):
                    h[k - 2] = h[k]
                L -= 2
                virgin = False
            h[L] = b
            return L + 1, d, virgin
        L -= 1  # past it: the outermost layer is wiped out and the one before grows
        xi = d


@nb.njit(cache=True)
def _prim(u, w):
    u = max(u, 0.0)
    t = u ** (1.0 / 3.0)
    return 1.5 * w * w * t * t - 1.2 * w * t**5 + 0.375 * t**8


@nb.njit(cache=True)
def _mu0M(h, L, xi, virgin, c, F, r, qmax):
    """mu0 M (T) of the filament along the field, and whether the virgin core is gone."""
    if L == 0:
        return 0.0, virgin
    tot, a, s = 0.0, 0.0, xi
    for k in range(L - 1, -1, -1):
        if k > 0:
            b = abs(h[k] ** 1.5 - h[k - 1] ** 1.5) / (2.0 * c)
        elif virgin:
            b = h[0] ** 1.5 / c
            if b >= qmax:
                virgin = False
        else:
            b = qmax
        b = min(b, qmax)
        if b > a:
            u0 = h[k] ** 1.5
            if c < 0.05 * u0:  # the field hardly varies across the filament: the closed form would lose 1 / c^3 of its digits
                q = 0.0
                for j in range(8):
                    x = a + 0.5 * (b - a) * (1.0 + _GX[j])
                    q += _GW[j] * (1.0 - x) ** 2 * (u0 + s * c * x) ** (-1.0 / 3.0)
                q *= 0.5 * (b - a)
            else:
                w = u0 + s * c
                q = (_prim(u0 + s * c * b, w) - _prim(u0 + s * c * a, w)) / (s * c**3)
            tot += s * MU0 * F * r * (4.0 / np.pi) * q
            a = b
        s = -s
    return tot, virgin


@nb.njit(cache=True, parallel=True)
def _evaluate(H, Ls, Xi, Vir, B, F, r, qmax, commit):
    """mu0 M per strand at the field moduli B, from the stacks; commit: write the stacks back."""
    out = np.zeros(len(B))
    for i in nb.prange(len(B)):
        c = 1.5 * MU0 * F[i] * DEPTH * r[i]
        if not c > 0.0:  # beyond the critical surface: no magnetisation, and no memory of any
            if commit:
                Ls[i], Xi[i], Vir[i] = 0, 0.0, False
            continue
        h = H[i] if commit else H[i].copy()
        L, xi, v = _sort_in(h, Ls[i], Xi[i], Vir[i], B[i], c)
        out[i], v = _mu0M(h, L, xi, v, c, F[i], r[i], qmax[i])
        if commit:
            Ls[i], Xi[i], Vir[i] = L, xi, v
    return out


class FilamentMagnetisation:
    """The persistent-current moment of N strands, for ``em2d.strands.StrandDynamics(pc=...)``.

    jc         callable(B (N,), T) -> Jc (A/m^2) in the superconductor: a law of ``materials.lts``, or any other
    T          K, one value or (N,). It may be set anew between steps (``law.T = ...``): the layers of the history keep
               their reversal fields and are evaluated with the critical current of the present temperature, which is
               an approximation while the temperature moves; above the critical temperature there is no moment
    radius     filament radius (m), (N,) or one value; inner: the radius of a hollow filament's core (0: solid)
    sc_area    m^2 of superconductor per strand, (N,) or one value: m = M_filament x sc_area
    Whether ``jc`` is a fit to magnetisation or to transport measurements is the user's choice and changes the
    result: ROXIE keeps a separate fit for this."""

    def __init__(self, jc, T, radius, sc_area, inner=0.0):
        self.jc, self.T = jc, np.asarray(T, float)  # one value, or (N,): it may be changed between steps (a quench)
        self.radius, self.sc_area, self.inner = radius, sc_area, inner

    def start(self, N):
        """The state of filaments that have never seen a field."""
        self._r = np.broadcast_to(np.asarray(self.radius, float), N).copy()
        self._qmax = 1.0 - np.broadcast_to(np.asarray(self.inner, float), N) / self._r
        self._area = np.broadcast_to(np.asarray(self.sc_area, float), N).copy()
        return dict(H=np.zeros((N, LMAX)), L=np.zeros(N, np.int64), xi=np.zeros(N), virgin=np.ones(N, np.bool_))

    def _F(self, Bm, T=None):
        b = np.maximum(Bm, B_FLOOR)
        return np.maximum(np.asarray(self.jc(b, self.T if T is None else T), float), 1.0) * np.sqrt(b)  # 1 A/m^2: no superconductor left, no moment

    def _M(self, Bm, st, commit=False, T=None):
        return _evaluate(st["H"], st["L"], st["xi"], st["virgin"], np.ascontiguousarray(Bm), self._F(Bm, T), self._r, self._qmax, commit) / MU0

    def magnetisation(self, Bmod, state, T=None):
        """M (A/m) of the filaments along the field, at the field moduli Bmod, the history that of ``state``.
        T (here and in ``moment`` and ``commit``): the temperature (K, one value or (N,)) as an argument (0.122.19,
        DECISIONS D70 question 3); None is the law's own ``T``, which a quench model had to overwrite until then."""
        return self._M(np.asarray(Bmod, float), state, T=T)

    def moment(self, B, state, T=None):
        """m (N, 2) in A m and dm/dB (N, 2, 2) at the fields B (N, 2) in T, the history that of ``state`` (unchanged)."""
        Bm = np.hypot(B[:, 0], B[:, 1])
        e = B / np.maximum(Bm, 1e-300)[:, None]
        h = 1e-6 * np.maximum(Bm, 1e-2)
        lo = np.maximum(Bm - h, 0.0)
        M0, Mp, Mm = self._M(Bm, state, T=T), self._M(Bm + h, state, T=T), self._M(lo, state, T=T)
        # M(|B|) has a kink at the field of the last accepted state, where a reversal would begin: a difference across it
        # is the slope of neither side and lets Newton cycle. Each side gets its own slope.
        top = np.where(state["L"] > 0, state["H"][np.arange(len(Bm)), np.maximum(state["L"] - 1, 0)], 0.0)
        fwd, bwd = (Mp - M0) / h, (M0 - Mm) / np.maximum(Bm - lo, 1e-300)
        dM = np.where(Bm >= top, fwd, bwd)
        ee = e[:, :, None] * e[:, None, :]
        turn = np.where(Bm > 1e-9, M0 / np.maximum(Bm, 1e-9), 0.0)  # a field that turns carries M with it
        D = self._area[:, None, None] * (dM[:, None, None] * ee + turn[:, None, None] * (np.eye(2)[None] - ee))
        return (self._area * M0)[:, None] * e, D

    def commit(self, B, state, T=None):
        """The state after the field B (N, 2) has been accepted."""
        new = dict(H=state["H"].copy(), L=state["L"].copy(), xi=state["xi"].copy(), virgin=state["virgin"].copy())
        self._M(np.hypot(B[:, 0], B[:, 1]), new, commit=True, T=T)
        return new


# ------------------------------------------------------------------------------------------------------------------
class Strand:
    """A round composite strand as one object: the second conductor type of the conductor interface
    (``docs/dev/CONDUCTOR_INTERFACE.md``, DECISIONS D70), beside ``conductors.tape.Tape``. It answers the same
    questions from what the package already has, and holds no new physics: the critical surface is a law of
    ``materials.lts``, the electric field is ``conductors.parallel.parallel_law``, the filaments' magnetisation is
    ``FilamentMagnetisation`` above, the interfilament time constant is the formula ``coils.coil`` builds as a closure,
    the heat law is the mixture ``quench.strands.CableLaw`` over the strand's own cross-section.

    Units are the strand's own measure: the current I in A, the critical current likewise, the conductance of the
    matrix per metre of strand in S m. Only the size of the field matters to a round strand (``B``, T). ``T`` is an
    argument, an array per point or None for the strand's operating temperature, and never an attribute that a
    model overwrites.

    jc: a law of ``materials.lts`` (jc(B, T) in A/m^2 of superconductor), or None for a strand without superconductor.
    diameter (m), cu_sc (copper to superconductor), filament_diameter (m), filament_twist (the filaments' twist
    pitch in m, for the interfilament time constant), rrr of the matrix, n (the exponent of the power law in
    parallel with the matrix; None: the superconductor carries up to Ic without a field and the matrix the rest,
    ROXIE's and LEDET's current sharing), Ec (V/m, the criterion of the fit's Ic: 1e-5 for the strand fits, D70
    question 2), T (K, the operating temperature), superconductor ("nbti", "nb3sn": whose heat capacity),
    fill (the factor of the interfilament formula, 0.5 as in ``Coil.dynamics``), sources ({(material, property):
    source} for the fits of ``materials.cryo`` that are not to be its defaults)."""

    def __init__(self, jc, diameter, cu_sc, filament_diameter=0.0, filament_twist=None, rrr=100.0, n=None, Ec=1e-5, T=1.9, superconductor="nbti", fill=0.5, name="strand", sources=None):  # fmt: skip
        self.jc, self.diameter, self.cu_sc, self.filament_diameter = jc, float(diameter), float(cu_sc), float(filament_diameter)
        self.filament_twist, self.rrr, self.n, self.Ec, self.T = filament_twist, float(rrr), n, float(Ec), float(T)
        self.superconductor, self.fill, self.name = superconductor, float(fill), name
        self.sources = dict(sources or {})  # {(material, property): source} of ``materials.cryo.fit``, where not its default

    @classmethod
    def of(cls, conductor, rrr=100.0, **kw):
        """The strand of a ``conductors.rutherford.Conductor`` (one row of ROXIE's conductor table), with the
        material fits the conductor names (``conductor.sources``: ROXIE's, for one read from a ROXIE file) unless
        ``sources=`` is given here."""
        if kw.get("sources") is None:
            kw["sources"] = getattr(conductor, "sources", None)
        return cls(conductor.jc, conductor.strand_diameter, conductor.cu_sc, conductor.filament_diameter, rrr=conductor.rrr or rrr, T=conductor.T, name=conductor.name, **kw)

    @property
    def normal(self):
        """No superconductor in it (a copper wire)."""
        return self.jc is None or not np.isfinite(self.cu_sc)

    @property
    def area(self):
        return 0.25 * np.pi * self.diameter**2

    @property
    def area_sc(self):
        return 0.0 if self.normal else self.area / (1.0 + self.cu_sc)

    @property
    def area_cu(self):
        return self.area - self.area_sc

    def _fit(self, material, prop):
        from ..materials import cryo

        return cryo.fit(material, prop, self.sources.get((material, prop)))

    def _T(self, T, like):
        return np.full(np.shape(like), self.T) if T is None else np.asarray(T, float)

    # 1. the critical current
    def critical(self, B, T=None):
        """Ic (A) at the field's size B (T) and the temperature. The fits diverge at zero field: B is floored at 1 mT,
        as the quench models do."""
        B = np.asarray(B, float)
        if self.normal:
            return np.zeros(B.shape)
        return np.maximum(self.jc(np.maximum(np.abs(B), 1e-3), self._T(T, B)), 0.0) * self.area_sc

    # 2. the electric field
    def matrix_conductance(self, B, T=None):
        """Copper area over its resistivity (S m): the conductance per metre of the matrix alone."""
        B = np.asarray(B, float)
        return self.area_cu / self._fit("copper", "rho")(self._T(T, B), self.rrr, np.abs(B))

    def electric_field(self, I, B, T=None):
        """(E, dE/dI, share): the field along the strand (V/m, with the sign of I), its slope and the share of I
        in the superconductor."""
        I, B = np.broadcast_arrays(np.asarray(I, float), np.asarray(B, float))
        Ic, g = self.critical(B, T), self.matrix_conductance(B, T)
        if self.n is None:  # the sharp law
            a = np.abs(I)
            return np.sign(I) * np.maximum(a - Ic, 0.0) / g, np.where(a > Ic, 1.0 / g, 0.0), np.minimum(Ic, a) / np.maximum(a, 1e-300)
        return parallel_law(I, Ic, g, self.n, self.Ec)

    # 3. magnetisation
    def magnetisation(self):
        """The filaments' hysteresis law (``FilamentMagnetisation``: start, moment, commit), or None for a strand
        without superconductor or without a filament size."""
        if self.normal or self.filament_diameter <= 0.0:
            return None
        return FilamentMagnetisation(self.jc, self.T, 0.5 * self.filament_diameter, self.area_sc)

    def coupling_time(self, B, T=None):
        """The interfilament time constant (s): fill mu0 (l / 2 pi)^2 / (2 rho_Cu(T, RRR, B)), ROXIE's formula with the
        matrix's resistivity following field and temperature. None without a twist pitch."""
        if self.filament_twist is None or self.normal:
            return None
        B = np.asarray(B, float)
        return (4e-7 * np.pi) * self.fill * (self.filament_twist / (2 * np.pi)) ** 2 / 2.0 / self._fit("copper", "rho")(self._T(T, B), self.rrr, np.abs(B))

    # 4. heat
    def heat(self):
        """The strand as one medium for the heat model: copper and superconductor by their shares of its
        cross-section, conduction by the copper (``quench.strands.CableLaw``)."""
        from ..quench.strands import CableLaw

        return CableLaw(self.heat_parts(1.0 - self.area_sc / self.area, self.area_sc / self.area), 1.0 - self.area_sc / self.area, self._fit("copper", "k"), self.rrr, name=self.name)

    def heat_parts(self, f_cu, f_sc):
        """[(cv(T), share)] of copper and of this strand's superconductor (normal state) for a mixture in which they
        fill the shares f_cu and f_sc: of the strand itself (``heat``), or of a cable's bare cross-section."""
        cv_sc = self._fit(self.superconductor, "cv")
        return [(self._fit("copper", "cv"), f_cu)] + ([(lambda T: cv_sc(T, 0.0, superconducting=False), f_sc)] if f_sc > 0 else [])

    def info(self):
        return dict(type="Strand", name=self.name, diameter=self.diameter, cu_sc=self.cu_sc, filament_diameter=self.filament_diameter, filament_twist=self.filament_twist,
                    rrr=self.rrr, n=self.n, Ec=self.Ec, T=self.T, superconductor=self.superconductor)  # fmt: skip
