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

MU0 = 4e-7 * np.pi
DEPTH = 2.0 * (1.0 + np.log(0.5))  # D / r
B_FLOOR = 1e-4  # T: F is taken at this field below it (Jc sqrt(B) of the fits is finite at zero, the fits are not)
LMAX = 64  # reversals remembered per strand

_GX, _GW = np.polynomial.legendre.leggauss(8)

__all__ = ["FilamentMagnetisation"]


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

    def _F(self, Bm):
        b = np.maximum(Bm, B_FLOOR)
        return np.maximum(np.asarray(self.jc(b, self.T), float), 1.0) * np.sqrt(b)  # 1 A/m^2: no superconductor left, no moment

    def _M(self, Bm, st, commit=False):
        return _evaluate(st["H"], st["L"], st["xi"], st["virgin"], np.ascontiguousarray(Bm), self._F(Bm), self._r, self._qmax, commit) / MU0

    def magnetisation(self, Bmod, state):
        """M (A/m) of the filaments along the field, at the field moduli Bmod, the history that of ``state``."""
        return self._M(np.asarray(Bmod, float), state)

    def moment(self, B, state):
        """m (N, 2) in A m and dm/dB (N, 2, 2) at the fields B (N, 2) in T, the history that of ``state`` (unchanged)."""
        Bm = np.hypot(B[:, 0], B[:, 1])
        e = B / np.maximum(Bm, 1e-300)[:, None]
        h = 1e-6 * np.maximum(Bm, 1e-2)
        lo = np.maximum(Bm - h, 0.0)
        M0, Mp, Mm = self._M(Bm, state), self._M(Bm + h, state), self._M(lo, state)
        # M(|B|) has a kink at the field of the last accepted state, where a reversal would begin: a difference across it
        # is the slope of neither side and lets Newton cycle. Each side gets its own slope.
        top = np.where(state["L"] > 0, state["H"][np.arange(len(Bm)), np.maximum(state["L"] - 1, 0)], 0.0)
        fwd, bwd = (Mp - M0) / h, (M0 - Mm) / np.maximum(Bm - lo, 1e-300)
        dM = np.where(Bm >= top, fwd, bwd)
        ee = e[:, :, None] * e[:, None, :]
        turn = np.where(Bm > 1e-9, M0 / np.maximum(Bm, 1e-9), 0.0)  # a field that turns carries M with it
        D = self._area[:, None, None] * (dM[:, None, None] * ee + turn[:, None, None] * (np.eye(2)[None] - ee))
        return (self._area * M0)[:, None] * e, D

    def commit(self, B, state):
        """The state after the field B (N, 2) has been accepted."""
        new = dict(H=state["H"].copy(), L=state["L"].copy(), xi=state["xi"].copy(), virgin=state["virgin"].copy())
        self._M(np.hypot(B[:, 0], B[:, 1]), new, commit=True)
        return new
