"""The critical current of a measured bridge, as our thin-sheet solvers see it: the forward model of the self-field
correction (DECISIONS D26, ``docs/dev/KC_SELF_FIELD.md``).

A transport measurement gives Ic of a bridge of width w in an APPLIED field. The bridge's own current adds a field
that is not small at low applied field (1.1 T at the edge of the 0.5 mm FFJ bridge at 20 K). Our solvers
(``em2d.Model2D``, ``em3d.Model3D`` with ``self_field``) add that field before they evaluate Kc, so a law fitted to
Ic(applied field) counts it twice. ``Bridge`` computes the Ic that a sheet law gives in the bridge with the self
field on, which is what the correction inverts.

The model: one flat sheet across the bridge's width in ``em2d.Model2D``, its self field from the model's own
operators (the mean of the two faces, as in both solvers). In steady state at the criterion E = Ec the electric
field is uniform across the bridge, so every element carries exactly its critical sheet current:

    K(x) = Kc(B_applied + B_self[K](x), angle(x))         (independent of n)

solved by damped fixed-point iteration for many (B, angle) at once. ``Model2D.run`` on a slow current ramp gives
the same Ic to 3e-4 (``tests/unit/test_materials_self_field.py``). Assumed: a thin sheet, uniform across its width
(no edge damage), long (2D), only the REBCO carrying current at the criterion, a non-magnetic substrate. The field
turns in the plane normal to the current (as in the RRI measurements). The angle is measured from the tape NORMAL,
as in the RRI data: Bt = B sin(angle), Bn = -B cos(angle), which is the surface angle ``angle - 90 deg`` of
``SenatoreFit``.
"""

import numpy as np

from ..conductors.sheet import EC, KcFromFit


class Bridge:
    """A bridge of ``width`` (m) as one sheet of ``ne`` elements graded towards its edges.

    ne = 60 gives Ic to 1e-3 of the converged value on the RRI bridges (200: 1e-4); the default is 60."""

    def __init__(self, width, ne=60, grade=0.7, Ec=EC):
        from ..conductors.sheet import PowerLaw
        from ..em2d import Model2D, Sheet

        self.width, self.ne, self.grade, self.Ec = float(width), int(ne), float(grade), float(Ec)
        law = PowerLaw(lambda Bt, Bn, T=None: np.ones(np.shape(Bt)), 30.0)  # placeholder: only the operators are used
        m = Model2D([Sheet((-width / 2, 0.0), (width / 2, 0.0), law, group=0, ne=ne, grade=grade)], [dict(circuit=0, weight=1.0)])
        self.h = np.asarray(m.h, float)
        self.xc = np.asarray(m.xc, float)
        tx, ty = m.t[0]
        nx, ny = m.n[0]
        # self field per unit K, in the sheet's own frame (tangential, normal)
        Bx, By = np.asarray(m.Bxo), np.asarray(m.Byo)
        self._St = Bx * tx + By * ty
        self._Sn = Bx * nx + By * ny

    def info(self):
        return dict(model="rebco_ai.materials.bridge.Bridge: em2d thin sheet, self field = mean of the two faces, "
                    "steady state at E = Ec (K = Kc everywhere)", width_m=self.width, elements=self.ne, grade=self.grade,
                    Ec_V_per_m=self.Ec)  # fmt: skip

    def solve(self, kc, B, angle_deg, sign=1.0, K0=None, tol=1e-10, maxit=400):
        """Sheet current K (n_points, ne) at the criterion. kc(Bt, Bn) -> A/m, arrays of shape (n_points, ne),
        Bn signed in the sheet's frame (face +1). B (T) and angle from the tape normal (deg): arrays of n_points.
        sign: direction of the transport current (the self field changes sign with it)."""
        B = np.atleast_1d(np.asarray(B, float))
        a = np.radians(np.atleast_1d(np.asarray(angle_deg, float)))
        Bt0 = (B * np.sin(a))[:, None] + np.zeros((1, self.ne))
        Bn0 = (-B * np.cos(a))[:, None] + np.zeros((1, self.ne))
        K = np.asarray(kc(Bt0, Bn0), float) if K0 is None else np.array(K0, float)
        d = np.inf
        for it in range(maxit):
            Kn = np.asarray(kc(Bt0 + sign * K @ self._St.T, Bn0 + sign * K @ self._Sn.T), float)
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.nanmax(np.abs(Kn - K) / np.maximum(np.abs(Kn), 1e-300))
            K = 0.5 * (K + Kn)
            if d < tol:
                break
        self.iterations, self.change = it + 1, float(d)
        return K

    def ic(self, kc, B, angle_deg, **kw):
        """Ic (A) of the bridge at each (B, angle): the integral of K over the width."""
        return self.solve(kc, B, angle_deg, **kw) @ self.h

    def n_ratio(self, kc, B, angle_deg, **kw):
        """n of the bridge over a uniform local n, at the criterion. Independent of n (the law is scale free):
        evaluated from Ic at E = Ec (1 +- 10 %) with n = 30."""
        n = 30.0
        I = [self.ic(lambda Bt, Bn, f=e ** (1 / n): f * kc(Bt, Bn), B, angle_deg, **kw) for e in (0.9, 1.1)]
        return np.log(1.1 / 0.9) / np.log(I[1] / I[0]) / n


def kc_of(fit):
    """The bridge's kc(Bt, Bn) for a fit with ``sigma_c_surface`` (signed angle, face +1)."""
    return KcFromFit(fit, signed=True)
