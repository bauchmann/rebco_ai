"""B-H curves of iron for the FEM-BEM solvers: the reluctivity nu = H / B as a function of |B|^2.

No iron table is shipped: a B-H curve belongs to a steel grade and a heat treatment, and this package has no
table with a source it can stand behind (DECISIONS D11). Give your own points, with their source, and they go
into the run report.

Ported from ``sc2d/iron.py`` (``BHCurve``) of the research code.
"""

import numpy as np

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0


class BHCurve:
    """nu(|B|^2), piecewise linear in |B|^2 through the given (B, H) points (the same interpolation as GetDP's
    InterpolationLinear on nu(b^2)). Below the first point with B > 0 nu is constant (the initial
    permeability); above the last point the curve continues through two points, at 10 and 50 T, that lie on the
    slope of free space (dB/dH = mu0) from the last given point.
    ``w_of`` is the energy density int H dB, exact for this interpolant.

    The points must describe a single-valued, monotone curve: no hysteresis, no remanence.
    ``source``: where the points come from (free text, for the run report).
    ``pack`` < 1: the points are those of the SOLID steel and the curve is that of a laminated stack. For flux in
    the lamination plane iron and interlaminar gaps are in PARALLEL, so at a given H the average induction is
    pack B_iron(H) + (1 - pack) mu0 H (ROXIE's convention; its default packing factor is 0.985). ``points`` keeps
    the stack's curve, ``pack`` goes into the run report.
    """

    def __init__(self, B, H, source="not stated", name="iron", pack=1.0):
        B, H = np.asarray(B, float), np.asarray(H, float)
        if B.shape != H.shape or B.ndim != 1 or len(B) < 2:
            raise ValueError("BHCurve needs matching 1D arrays of at least two (B, H) points")
        pack = float(pack)
        if not 0.0 < pack <= 1.0:
            raise ValueError(f"BHCurve packing factor must lie in (0, 1], got {pack}")
        if pack != 1.0:
            B = pack * B + (1.0 - pack) * MU0 * H
        if np.any(np.diff(B) <= 0.0) or np.any(np.diff(H) <= 0.0):
            raise ValueError("BHCurve points must increase strictly in both B and H")
        m = B > 0
        nu = H[m] / B[m]
        b2 = np.concatenate([[0.0], B[m] ** 2])
        nu = np.concatenate([[nu[0]], nu])
        b_ext = np.array([10.0, 50.0])
        b_ext = b_ext[b_ext > B[-1]]
        h_ext = H[-1] + (b_ext - B[-1]) * NU0
        self.b2 = np.concatenate([b2, b_ext**2])
        self.nu = np.concatenate([nu, h_ext / b_ext])
        self._finish()
        self.points = (B.copy(), H.copy())
        self.source, self.name, self.pack = source, name, pack
        self.linear_mu_r = None
        self.mixing = None

    def _finish(self):
        self.slope = np.diff(self.nu) / np.diff(self.b2)
        # energy density w(b2) = 1/2 int_0^b2 nu(s) ds, exact for piecewise-linear nu
        self.wcum = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(self.b2) * 0.5 * (self.nu[1:] + self.nu[:-1]))])

    @classmethod
    def from_file(cls, fname, pack=1.0, source=None, name="iron"):
        """Two columns, B (T) and H (A/m), of the solid steel. ``pack`` as in the constructor."""
        B, H = np.loadtxt(fname).T
        return cls(B, H, source=source or f"file {fname}", name=name, pack=pack)

    @classmethod
    def linear(cls, mu_r, name="linear iron"):
        """Constant relative permeability."""
        nu = NU0 / float(mu_r)
        obj = cls.__new__(cls)
        obj.b2 = np.array([0.0, 1e6])
        obj.nu = np.array([nu, nu])
        obj._finish()
        obj.points, obj.source, obj.name, obj.pack, obj.linear_mu_r = None, "constant permeability, user input", name, 1.0, float(mu_r)
        obj.mixing = None
        return obj

    @property
    def is_linear(self):
        return bool(np.all(self.slope == 0.0))

    def _idx(self, b2):
        return np.clip(np.searchsorted(self.b2, b2) - 1, 0, len(self.b2) - 2)

    def nu_of(self, b2):
        """nu and d nu / d(b2) at b2 = |B|^2."""
        i = self._idx(b2)
        return self.nu[i] + self.slope[i] * (b2 - self.b2[i]), self.slope[i]

    def w_of(self, b2):
        """Energy density int_0^B H dB (J/m^3)."""
        i = self._idx(b2)
        nub = self.nu[i] + self.slope[i] * (b2 - self.b2[i])
        return self.wcum[i] + 0.25 * (b2 - self.b2[i]) * (self.nu[i] + nub)

    def H_of_B(self, B):
        B = np.asarray(B, float)
        return self.nu_of(B * B)[0] * B

    def mu_of_H(self, H):
        """mu = B / H and d mu / dH at |H| (A/m), for the formulations with a scalar potential (3D): the SAME
        curve as ``nu_of``, inverted (nu(B^2) B = H is monotone; within a segment it is a cubic in B, solved by
        Newton from the segment's lower end). At H = 0 the initial permeability and zero slope."""
        H = np.maximum(np.abs(np.asarray(H, float)), 1e-300)
        Hk = self.nu * np.sqrt(self.b2)  # H at the breakpoints: increasing
        i = np.clip(np.searchsorted(Hk, H) - 1, 0, len(self.b2) - 2)
        nu0, sl, b20 = self.nu[i], self.slope[i], self.b2[i]
        B = np.maximum(np.sqrt(b20), H / np.maximum(self.nu[i + 1], nu0))  # a start inside the segment
        for _ in range(60):
            nu = nu0 + sl * (B * B - b20)
            f, df = nu * B - H, nu + 2.0 * sl * B * B
            dB = f / df
            B = np.maximum(B - dB, 0.5 * B)
            if np.max(np.abs(dB) / np.maximum(B, 1e-300), initial=0.0) < 1e-14:
                break
        nu = nu0 + sl * (B * B - b20)
        mu = 1.0 / nu
        dBdH = 1.0 / (nu + 2.0 * sl * B * B)
        return mu, (dBdH - mu) / H

    def info(self):
        d = dict(law="BHCurve", name=self.name, packing_factor=self.pack,
                 interpolation="nu piecewise linear in B^2; constant below the first point; above the last through points at 10 and 50 T on the slope of free space")  # fmt: skip
        if self.linear_mu_r is not None:
            d.update(mu_r=self.linear_mu_r, source=dict(citation=self.source, validity="any field: no saturation"))
        else:
            B, H = self.points
            d.update(points=len(B), B_max_T=float(B[-1]), H_max_A_per_m=float(H[-1]), mu_r_initial=float(B[B > 0][0] / H[B > 0][0] / MU0),
                     source=dict(citation=self.source, validity=f"the given points, up to {B[-1]:g} T; continued above"))  # fmt: skip
        if self.mixing is not None:
            d["mixing"] = self.mixing
        return d


class PermanentMagnet:
    """A hard magnet on its recoil line: B = mu0 mu_r H + Br, i.e. H = nu (B - Br) with nu = 1 / (mu0 mu_r).

    Br: the remanence vector (T) in the model's coordinates, (Bx, By) in a Cartesian model and (Bz, Br) in an
    axisymmetric one: a pair of numbers for a uniformly magnetised piece, or a callable (x, y) -> array (n, 2)
    for a direction that varies over the piece (a Halbach cylinder with continuously turning magnetisation).
    mu_r: recoil permeability (1.0 to 1.1 for sintered rare-earth magnets).

    What this is NOT: a demagnetisation curve. The recoil line holds as long as the field inside the magnet
    stays above the knee of its B-H curve; below the knee a real magnet loses magnetisation for good, and
    this law does not notice. ``Iron.magnet_working_point`` returns the field in the magnet along its easy
    axis, for comparison with the knee field of the grade at its temperature.

    No remanence values are shipped (DECISIONS D11): Br and mu_r belong to a grade, a temperature and a
    supplier's data sheet. ``source`` says where yours come from, for the run report."""

    is_linear = True
    points = None

    def __init__(self, Br, mu_r=1.0, source="not stated", name="permanent magnet"):
        self.Br = Br if callable(Br) else np.asarray(Br, float).reshape(2)
        self.mu_r = float(mu_r)
        if self.mu_r <= 0.0:
            raise ValueError("the recoil permeability must be positive")
        self._nu = NU0 / self.mu_r
        self.source, self.name = source, name

    def remanence(self, x, y):
        """Br (n, 2) at the points (x, y)."""
        x = np.asarray(x, float)
        if callable(self.Br):
            v = np.asarray(self.Br(x, np.asarray(y, float)), float)
            if v.shape != (len(x), 2):
                raise ValueError(f"a remanence function must return an array ({len(x)}, 2), got {v.shape}")
            return v
        return np.broadcast_to(self.Br, (len(x), 2)).copy()

    def nu_of(self, b2):
        b2 = np.asarray(b2, float)
        return np.full(b2.shape, self._nu), np.zeros(b2.shape)

    def w_of(self, b2):
        return 0.5 * self._nu * np.asarray(b2, float)

    def info(self):
        br = "a function of position" if callable(self.Br) else [float(v) for v in self.Br]
        return dict(law="PermanentMagnet", name=self.name, remanence_T=br, mu_r=self.mu_r,
                    model="recoil line B = mu0 mu_r H + Br; no knee, no demagnetisation",
                    source=dict(citation=self.source, validity="fields inside the magnet above the knee of its demagnetisation curve"))  # fmt: skip


# ------------------------------------------------------------------------------------------------- mixtures
def _solid(curve, what):
    if not isinstance(curve, BHCurve) or curve.pack != 1.0 or getattr(curve, "mixing", None) is not None:
        raise ValueError(f"{what} needs the BHCurve of the SOLID iron (no packing factor, not itself a mixture)")
    return curve


def _check_fill(f):
    f = float(f)
    if not 0.0 < f <= 1.0:
        raise ValueError(f"the iron's volume fraction must lie in (0, 1], got {f}")
    return f


def parallel(curve, f, name=None):
    """Iron of volume fraction f and something non-magnetic side by side ALONG the flux (in the plane of
    laminations, along rods): both see the same H, B = f B_Fe(H) + (1 - f) mu0 H. Exact for flux along straight
    plates or rods. ``curve``: the solid iron's ``BHCurve``. The same as ``BHCurve(B, H, pack=f)``."""
    curve, f = _solid(curve, "parallel"), _check_fill(f)
    if curve.linear_mu_r is not None:
        out = BHCurve.linear(f * curve.linear_mu_r + 1.0 - f, name=name or f"{curve.name}, parallel, f = {f:g}")
        out.pack = f
    else:
        out = BHCurve(*curve.points, source=curve.source, name=name or f"{curve.name}, parallel, f = {f:g}", pack=f)
    out.mixing = dict(rule="parallel: B = f B_Fe(H) + (1 - f) mu0 H", iron_fraction=f, solid=curve.name)
    return out


def series(curve, f, name=None):
    """Iron of volume fraction f and gaps in SERIES (flux across a stack of plates): both carry the same B,
    H = f H_Fe(B) + (1 - f) B / mu0. Exact for flux at right angles to plane plates and no field in their plane;
    with both, the iron's own state is |B_Fe|^2 = B_n^2 + B_t,Fe^2, which this curve does not know (see
    ``AnisotropicBH``). ``curve``: the solid iron's ``BHCurve``."""
    curve, f = _solid(curve, "series"), _check_fill(f)
    nm = name or f"{curve.name}, series, f = {f:g}"
    if curve.linear_mu_r is not None:
        out = BHCurve.linear(1.0 / (f / curve.linear_mu_r + 1.0 - f), name=nm)
    else:
        B, H = curve.points
        out = BHCurve(B, f * H + (1.0 - f) * NU0 * B, source=curve.source, name=nm)
    out.mixing = dict(rule="series: H = f H_Fe(B) + (1 - f) B / mu0", iron_fraction=f, solid=curve.name)
    return out


def rods_across(f, mu_r=np.inf, name=None):
    """The permeability ACROSS parallel round rods of volume fraction f and relative permeability mu_r in a
    non-magnetic matrix, a constant: mu / mu0 = ((1 + f) mu_r + 1 - f) / ((1 - f) mu_r + 1 + f), which is
    (1 + f) / (1 - f) for mu_r -> infinity (the default). This is the Maxwell-Garnett mixture in two dimensions
    and the Hashin-Shtrikman lower bound: exact for the coated-cylinder assemblage and for a dilute array, low
    for rods that nearly touch (f above about 0.6 in a square array, where the gaps between neighbours carry
    the flux). Linear: rods that saturate lose permeability and the mixture with them, towards mu0, so a
    constant taken at mu_r -> infinity is an upper limit of this formula at high field."""
    f = _check_fill(f)
    mu_r = float(mu_r)
    m = (1.0 + f) / (1.0 - f) if np.isinf(mu_r) else ((1.0 + f) * mu_r + 1.0 - f) / ((1.0 - f) * mu_r + 1.0 + f)
    out = BHCurve.linear(m, name=name or f"across rods, f = {f:g}")
    out.mixing = dict(rule="across round rods (Maxwell-Garnett in 2D, Hashin-Shtrikman lower bound), linear", iron_fraction=f,
                      rod_mu_r="infinite" if np.isinf(mu_r) else mu_r)  # fmt: skip
    return out


class AnisotropicBH:
    """Iron mixed with something non-magnetic and organised along a direction (a stack of plates, a bundle of
    rods), homogenised: one curve ALONG the unit axis e(x), another ACROSS it, and no coupling between the two,

        w(B) = W_along(B . e) + W_across(|B_perp|),      B_perp = B - (B . e) e
        H = dw/dB = h_along(B . e) e + nu_across(|B_perp|) B_perp

    and the same law in H through the co-energy (the Legendre transform of a separable energy is separable):
    B = b_along(H . e) e + mu_across(|H_perp|) H_perp, with the same two curves. Because H is the gradient of an
    energy, dH/dB is symmetric, and positive definite for monotone curves: the 3D solver's Cholesky
    factorisation and the 2D solver's Newton iteration take it as they take an isotropic curve.

    along, across: ``BHCurve`` of the homogenised material in each direction (``parallel``, ``series``,
    ``rods_across``, or measured). Across the axis the law is isotropic in the plane normal to e.
    axis: where e points. A vector (constant); a callable X (n, d) -> (n, d) (it is normalised); or
    {"from_point": x0}: e = (x - x0) / |x - x0| (towers that point at x0). It is evaluated at the elements'
    centroids, in the model's coordinates: (x, y, z) in 3D, (x, y) in a Cartesian 2D model, (z, r) in an
    axisymmetric one. In 2D the axis lies in the model plane; iron organised along the direction out of the
    plane is isotropic in the plane and is a plain ``BHCurve`` (the across curve).

    Use ``AnisotropicBH.laminated`` and ``AnisotropicBH.rods`` rather than choosing the two curves by hand.

    What the separable law leaves out: the two directions share the iron. In a stack of plates with flux both
    across and along them, each plate saturates on |B_Fe|^2 = B_n^2 + B_t,Fe^2; here the along curve sees B . e
    only and the across curve |B_perp| only. The error is second order where one of the two directions is far
    from saturating the iron (rods across, plates with gaps across: the non-magnetic part then sets the
    permeability), and it is largest where both components are near the knee at once
    (``docs/dev/ANISOTROPIC_IRON.md`` has the measured size on a resolved stack)."""

    points = None

    def __init__(self, along, across, axis, source=None, name="anisotropic iron", structure=None):
        for c in (along, across):
            if not isinstance(c, BHCurve):
                raise TypeError("AnisotropicBH: along and across are BHCurve objects (BHCurve.linear(mu_r) for a constant)")
        self.along, self.across, self.name = along, across, name
        self.source = source or f"along: {along.source}; across: {across.source}"
        self.structure = structure
        if callable(axis):
            self._axis, self.axis_info = axis, "a function of position"
        elif isinstance(axis, dict):
            if set(axis) != {"from_point"}:
                raise ValueError('AnisotropicBH: a dict axis is {"from_point": x0}')
            self._axis = np.asarray(axis["from_point"], float).ravel()
            self.axis_info = dict(from_point=[float(v) for v in self._axis])
        else:
            v = np.asarray(axis, float).ravel()
            if len(v) not in (2, 3) or not np.linalg.norm(v) > 0.0:
                raise ValueError("AnisotropicBH: the axis is a non-zero vector of 2 or 3 components")
            self._axis = v / np.linalg.norm(v)
            self.axis_info = dict(constant=[float(c) for c in self._axis])
        self._kind = "function" if callable(axis) else "point" if isinstance(axis, dict) else "constant"

    @classmethod
    def laminated(cls, solid, f, normal, name=None, coupled=True):
        """A stack of plane iron plates of volume fraction f with the unit normal ``normal`` (given as ``axis``
        is). solid: the iron's own ``BHCurve``. coupled=True (default): ``LaminatedBH``, the stack's exact
        homogenised law, in which the two directions share the iron's saturation. coupled=False: the separable
        law, ``series`` along the normal and ``parallel`` in the plates' plane; the two agree where the iron
        is far from saturation or the flux runs purely along or across the plates."""
        if coupled:
            return LaminatedBH(solid, f, normal, name=name)
        return cls(series(solid, f), parallel(solid, f), normal, source=solid.source, name=name or f"laminated {solid.name}, f = {float(f):g}",
                   structure=dict(kind="plates: series along the axis (their normal), parallel in their plane", iron_fraction=float(f)))  # fmt: skip

    @classmethod
    def rods(cls, solid, f, axis, mu_r_across=np.inf, name=None):
        """Parallel round iron rods (or tubes: f is then the iron's fraction) of volume fraction f along
        ``axis``: ``parallel`` along the rods, ``rods_across`` (a constant, with the rods' relative
        permeability ``mu_r_across``, infinite by default) across them. solid: the iron's own ``BHCurve``."""
        return cls(parallel(solid, f), rods_across(f, mu_r_across), axis, source=solid.source, name=name or f"rods of {solid.name}, f = {float(f):g}",
                   structure=dict(kind="rods: parallel along the axis, Maxwell-Garnett (linear) across", iron_fraction=float(f)))  # fmt: skip

    @property
    def is_linear(self):
        return self.along.is_linear and self.across.is_linear

    def axes(self, X):
        """The unit axis at the points X (n, d), d = 2 or 3."""
        X = np.asarray(X, float)
        n, d = X.shape
        if self._kind == "function":
            e = np.asarray(self._axis(X), float)
            if e.shape != (n, d):
                raise ValueError(f"AnisotropicBH: the axis function must return an array ({n}, {d}), got {e.shape}")
        elif self._kind == "point":
            if len(self._axis) != d:
                raise ValueError(f"AnisotropicBH: from_point has {len(self._axis)} coordinates, the model {d}")
            e = X - self._axis
        else:
            if len(self._axis) != d:
                raise ValueError(f"AnisotropicBH: the axis has {len(self._axis)} components, the model {d}"
                                 + (": in a 2D model the axis lies in the model plane, (x, y) or (z, r)" if d == 2 else ""))  # fmt: skip
            e = np.broadcast_to(self._axis, (n, d))
        nrm = np.linalg.norm(e, axis=1)
        if np.any(nrm < 1e-14 * max(1.0, float(np.abs(X).max(initial=0.0)))) or not np.all(np.isfinite(nrm)):
            raise ValueError("AnisotropicBH: the axis vanishes at an element (an element's centroid at from_point?)")
        return e / nrm[:, None]

    @staticmethod
    def _tensors(e, a_sec, a_tan, c_sec, c_fac, perp):
        d = e.shape[1]
        ee = e[:, :, None] * e[:, None, :]
        P = np.eye(d)[None] - ee
        S = a_sec[:, None, None] * ee + c_sec[:, None, None] * P
        return S, a_tan[:, None, None] * ee + c_sec[:, None, None] * P + c_fac[:, None, None] * (perp[:, :, None] * perp[:, None, :])

    def H_of_B(self, B, e):
        """H (n, d), the secant tensor S (H = S B) and the tangent dH/dB, both (n, d, d), for B (n, d) and the
        unit axes e (n, d)."""
        Ba = np.einsum("ni,ni->n", B, e)
        Bp = B - Ba[:, None] * e
        na, dna = self.along.nu_of(Ba * Ba)
        nc, dnc = self.across.nu_of(np.einsum("ni,ni->n", Bp, Bp))
        S, D = self._tensors(e, na, na + 2.0 * dna * Ba * Ba, nc, 2.0 * dnc, Bp)
        return (na * Ba)[:, None] * e + nc[:, None] * Bp, S, D

    def B_of_H(self, H, e):
        """B (n, d) and the tangent dB/dH (n, d, d) for H (n, d) and the unit axes e: the same law, inverted."""
        Ha = np.einsum("ni,ni->n", H, e)
        Hp = H - Ha[:, None] * e
        hp = np.linalg.norm(Hp, axis=1)
        ma, dma = self.along.mu_of_H(np.abs(Ha))
        mc, dmc = self.across.mu_of_H(hp)
        _, D = self._tensors(e, ma, ma + dma * np.abs(Ha), mc, np.where(hp > 1e-12, dmc / np.maximum(hp, 1e-12), 0.0), Hp)
        return (ma * Ha)[:, None] * e + mc[:, None] * Hp, D

    def w_of(self, B, e):
        """Energy density int H dB (J/m^3) at B (n, d)."""
        Ba = np.einsum("ni,ni->n", B, e)
        Bp = B - Ba[:, None] * e
        return self.along.w_of(Ba * Ba) + self.across.w_of(np.einsum("ni,ni->n", Bp, Bp))

    def info(self):
        return dict(law="AnisotropicBH", name=self.name, axis=self.axis_info, structure=self.structure, along=self.along.info(), across=self.across.info(),
                    model="separable: H = h_along(B.e) e + nu_across(|B_perp|) B_perp; no coupling of the two directions through saturation",
                    source=dict(citation=self.source, validity="one of the two directions far from saturating the iron; see the model"))  # fmt: skip


def _monotone_root(g, hi, n=200):
    """The root in [0, hi] of g, increasing with g(0) <= 0 <= g(hi), per entry: Newton steps kept inside the
    bracket, a bisection where one leaves it. g(x) returns (value, derivative)."""
    lo, x = np.zeros_like(hi), 0.5 * hi
    for _ in range(n):
        v, dv = g(x)
        lo, hi = np.where(v < 0.0, x, lo), np.where(v >= 0.0, x, hi)
        xn = x - v / np.where(dv > 0.0, dv, 1.0)
        xn = np.where((xn > lo) & (xn < hi) & (dv > 0.0), xn, 0.5 * (lo + hi))
        done = np.abs(xn - x) <= 4e-16 * np.maximum(np.abs(xn), 1e-300)
        x = xn
        if np.all(done | (hi <= lo)):
            break
    return x


class LaminatedBH(AnisotropicBH):
    """A stack of plane iron plates of volume fraction f, unit normal e(x) (``normal``, given as
    ``AnisotropicBH``'s axis), homogenised exactly for plates that are thin against the distance over which the
    field varies. In every plate and every gap the field is uniform; across their faces the normal B and the
    tangential H are continuous, so with the iron's own isotropic curve H_Fe = nu(|B_Fe|^2) B_Fe

        B_n the same in iron and gap,   H_t the same in iron and gap,
        H_n = f nu B_n + (1 - f) B_n / mu0,      B_t = f B_t,Fe + (1 - f) mu0 H_t,     H_t = nu B_t,Fe,
        nu = nu(B_n^2 + |B_t,Fe|^2):  the iron saturates on its OWN field, both components together.

    One scalar per element is solved for (the iron's tangential induction for given B, its normal H for given
    H; a monotone equation). The law is the gradient of the energy
    w(B) = min over B_t,Fe of [f w_Fe + (1 - f) |B_gap|^2 / (2 mu0)], which is convex: dH/dB is symmetric and
    positive definite, as for ``AnisotropicBH``. For flux purely along or purely across the plates it is the
    ``parallel`` and the ``series`` curve (``along`` = series, ``across`` = parallel hold those, for the
    report); in between it differs from the separable law by what the shared saturation takes.

    What it leaves out: the plates' edges (a plate's end in air, a gap that the flux jumps at a corner), over
    a distance of about the pitch, and eddy currents. solid: the iron's own ``BHCurve`` (no packing factor)."""

    def __init__(self, solid, f, normal, source=None, name=None):
        solid, f = _solid(solid, "LaminatedBH"), _check_fill(f)
        super().__init__(series(solid, f), parallel(solid, f), normal, source=source or solid.source, name=name or f"laminated {solid.name}, f = {f:g}",
                         structure=dict(kind="plates, homogenised exactly: normal B and tangential H continuous, the iron saturating on its own field",
                                        iron_fraction=f))  # fmt: skip
        self.solid, self.f = solid, f

    @property
    def is_linear(self):
        return self.solid.is_linear

    def _iron_bt(self, Bn, bt):
        """|B_t,Fe| for the stack's normal and tangential induction: f b + (1 - f) mu0 nu(Bn^2 + b^2) b = bt."""
        f, c = self.f, (1.0 - self.f) * MU0

        def g(b):
            nu, dnu = self.solid.nu_of(Bn * Bn + b * b)
            return f * b + c * nu * b - bt, f + c * (nu + 2.0 * dnu * b * b)

        return _monotone_root(g, bt / f)

    def H_of_B(self, B, e):
        f, c = self.f, (1.0 - self.f) * MU0
        Bn = np.einsum("ni,ni->n", B, e)
        Bt = B - Bn[:, None] * e
        bt = np.linalg.norm(Bt, axis=1)
        b = self._iron_bt(Bn, bt)
        nu, dnu = self.solid.nu_of(Bn * Bn + b * b)
        G, T, X = f + c * (nu + 2.0 * dnu * b * b), nu + 2.0 * dnu * b * b, 2.0 * dnu * Bn * b
        sn, st = f * nu + (1.0 - f) * NU0, nu / (f + c * nu)  # H_n / B_n and H_t / B_t (nu b / bt)
        t = Bt / np.maximum(bt, 1e-300)[:, None]
        d = e.shape[1]
        nn, tt = e[:, :, None] * e[:, None, :], t[:, :, None] * t[:, None, :]
        nt = e[:, :, None] * t[:, None, :]
        rest = np.eye(d)[None] - nn
        S = sn[:, None, None] * nn + st[:, None, None] * rest
        D = ((f * (nu + 2.0 * dnu * Bn * Bn) + (1.0 - f) * NU0 - f * c * X * X / G)[:, None, None] * nn + (f * X / G)[:, None, None] * (nt + nt.transpose(0, 2, 1))
             + (T / G)[:, None, None] * tt + st[:, None, None] * (rest - tt))  # fmt: skip
        return (sn * Bn)[:, None] * e + st[:, None] * Bt, S, D

    def B_of_H(self, H, e):
        f, c2 = self.f, (1.0 - self.f) * NU0
        Hn = np.einsum("ni,ni->n", H, e)
        Ht = H - Hn[:, None] * e
        ht, an = np.linalg.norm(Ht, axis=1), np.abs(Hn)

        def g(h):
            m = np.sqrt(h * h + ht * ht)
            mu, dmu = self.solid.mu_of_H(m)
            return f * h + c2 * mu * h - an, f + c2 * (mu + dmu * h * h / np.maximum(m, 1e-300))

        h = _monotone_root(g, an / f)
        m = np.sqrt(h * h + ht * ht)
        mu, dmu = self.solid.mu_of_H(m)
        dm = dmu / np.maximum(m, 1e-300)
        T, Y = mu + dm * h * h, dm * h * ht
        G = f + c2 * T
        mt = f * mu + (1.0 - f) * MU0
        t = Ht / np.maximum(ht, 1e-300)[:, None]
        sg = np.sign(Hn)  # the mixed term is odd in H_n (h was solved for |H_n|)
        d = e.shape[1]
        nn, tt = e[:, :, None] * e[:, None, :], t[:, :, None] * t[:, None, :]
        nt = e[:, :, None] * t[:, None, :]
        rest = np.eye(d)[None] - nn
        D = ((T / G)[:, None, None] * nn + (sg * f * Y / G)[:, None, None] * (nt + nt.transpose(0, 2, 1))
             + (mt + f * dm * ht * ht - f * c2 * Y * Y / G)[:, None, None] * tt + mt[:, None, None] * (rest - tt))  # fmt: skip
        return (sg * mu * h)[:, None] * e + mt[:, None] * Ht, D

    def w_of(self, B, e):
        Bn = np.einsum("ni,ni->n", B, e)
        Bt = B - Bn[:, None] * e
        b = self._iron_bt(Bn, np.linalg.norm(Bt, axis=1))
        u = Bn * Bn + b * b
        nu = self.solid.nu_of(u)[0]
        return self.f * self.solid.w_of(u) + (1.0 - self.f) * 0.5 * NU0 * (Bn * Bn + (MU0 * nu * b) ** 2)

    def info(self):
        d = super().info()
        d.update(law="LaminatedBH", solid=self.solid.info(), iron_fraction=self.f,
                 model="exact homogenisation of thin plane plates: normal B and tangential H continuous, the iron on its own isotropic curve",
                 source=dict(citation=self.source, validity="plates thin against the field's variation; not within about a pitch of the plates' edges"))  # fmt: skip
        return d
