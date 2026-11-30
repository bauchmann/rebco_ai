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
