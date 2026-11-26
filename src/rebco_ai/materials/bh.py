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
    """

    def __init__(self, B, H, source="not stated", name="iron"):
        B, H = np.asarray(B, float), np.asarray(H, float)
        if B.shape != H.shape or B.ndim != 1 or len(B) < 2:
            raise ValueError("BHCurve needs matching 1D arrays of at least two (B, H) points")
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
        self.source, self.name, self.pack = source, name, 1.0
        self.linear_mu_r = None

    def _finish(self):
        self.slope = np.diff(self.nu) / np.diff(self.b2)
        # energy density w(b2) = 1/2 int_0^b2 nu(s) ds, exact for piecewise-linear nu
        self.wcum = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(self.b2) * 0.5 * (self.nu[1:] + self.nu[:-1]))])

    @classmethod
    def from_file(cls, fname, pack=1.0, source=None, name="iron"):
        """Two columns, B (T) and H (A/m). ``pack`` < 1 is a laminated stack: for flux in the lamination plane
        iron and interlaminar gaps are in PARALLEL, so at a given H the average induction is
        pack B_iron(H) + (1 - pack) mu0 H (ROXIE's convention; its default packing factor is 0.985)."""
        B, H = np.loadtxt(fname).T
        if pack != 1.0:
            B = pack * B + (1.0 - pack) * MU0 * H
        obj = cls(B, H, source=source or f"file {fname}", name=name)
        obj.pack = float(pack)
        return obj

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
