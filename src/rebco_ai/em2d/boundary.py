# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) CERN
"""An applied field from data on a closed curve round a cross-section (0.122.52): the 2D form of
``em3d.boundary.BoundaryField3D``.

Inside a closed curve without sources A_z is harmonic and fixed by its values on the curve, which the normal flux
density gives up to a constant (dA/ds = B . n along the curve, the inside on the left). ``BoundaryField2D`` finds the
line currents on the curve, one constant density per segment, whose potential has those values at the segments'
midpoints, and evaluates their potential and field in closed form. Cartesian only."""

import numpy as np

MU0 = 4e-7 * np.pi
__all__ = ["BoundaryField2D", "circle_curve"]


def circle_curve(center, radius, n):
    """(n, 2): the corners of a regular polygon of n sides on a circle, counter-clockwise."""
    th = 2.0 * np.pi * np.arange(int(n)) / int(n)
    return np.asarray(center, float) + float(radius) * np.column_stack([np.cos(th), np.sin(th)])


class BoundaryField2D:
    """A source field for ``Model2D(..., aext=)`` and ``em2d.strands.applied_field`` from a field given on a closed
    curve round the conductors.

    points (n, 2): the corners of the curve, a closed polygon (either sense), in metres.
    B: a function (x, y) -> (Bx, By) in T per unit scale (called on eight points of every segment; only its normal
       component is used), or A: a function (x, y) -> A_z in T m per unit scale, taken at the midpoints. One of the two.
    scale: a function of the time, the factor on the field (default 1: a static field induces nothing).
    ``net_flux``: the flux out of the curve over the flux through it; more than ``max_net_flux`` (1e-2) is refused.
    ``edge``: the longest segment. The field is that of the discrete currents: keep the conductors two segments inside
    the curve. Outside it the field is not the prescribed one, and a point there is refused.
    With iron in the model the curve goes round the iron, and the field is the one WITHOUT that iron, which answers it.
    The model calls ``field(t, x, y)`` for the potential and ``field.B(t, x, y)`` for the flux density."""

    metric = "cart"

    def __init__(self, points, B=None, A=None, scale=None, name="boundary field", max_net_flux=1e-2):
        if (B is None) == (A is None):
            raise ValueError("a boundary field needs B or A, one of the two")
        P = np.asarray(points, float).reshape(-1, 2)
        if len(P) < 8:
            raise ValueError("a boundary curve needs at least 8 corners")
        if 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])) < 0.0:
            P = P[::-1].copy()
        self.name, self.scale = name, (lambda t: 1.0) if scale is None else scale
        self.a, b = P, np.roll(P, -1, axis=0)
        d = b - P
        self.L = np.linalg.norm(d, axis=1)
        self.tng = d / self.L[:, None]
        self.edge, n = float(self.L.max()), len(P)
        mid = 0.5 * (P + b)
        self.net_flux = 0.0
        if A is not None:
            Am = np.asarray(A(mid[:, 0], mid[:, 1]), float).reshape(n)
            self.given = "A"
        else:
            # the flux through each half segment: A at the corners, and at the midpoints
            g, w = np.polynomial.legendre.leggauss(4)
            nout = np.column_stack([self.tng[:, 1], -self.tng[:, 0]])
            half = np.zeros((2, n))
            for h in range(2):
                for gk, wk in zip(g, w, strict=True):
                    q = P + (0.5 * h + 0.25 * (gk + 1.0))[..., None] * d
                    bx, by = B(q[:, 0], q[:, 1])
                    half[h] += 0.25 * wk * self.L * (np.asarray(bx, float) * nout[:, 0] + np.asarray(by, float) * nout[:, 1])
            self.net_flux = float(half.sum()) / max(float(np.abs(half).sum()), 1e-300)
            if abs(self.net_flux) > max_net_flux:
                raise ValueError(f"boundary field '{name}': the flux out of the curve is {self.net_flux:.2g} of the flux through it: not a field "
                                 "without sources inside (check the components)")  # fmt: skip
            Am = np.concatenate([[0.0], np.cumsum(half.sum(axis=0))[:-1]]) + half[0]
            self.given = "B"
        S = np.zeros((n + 1, n + 1))
        S[:n, :n] = self._pot(mid, on=True)[0]
        S[:n, n], S[n, :n] = 1.0, self.L
        sol = np.linalg.solve(S, np.concatenate([Am, [0.0]]))
        self.sigma, self.const = sol[:n], float(sol[n])

    def _pot(self, X, on=False, grad=False):
        """The potential per unit density of every segment at the points X (k, n), the angle each segment subtends
        (k, n), and with grad the derivatives of the potential along x and y."""
        r = X[:, None, :] - self.a[None, :, :]
        xi = r[..., 0] * self.tng[None, :, 0] + r[..., 1] * self.tng[None, :, 1]
        eta = -r[..., 0] * self.tng[None, :, 1] + r[..., 1] * self.tng[None, :, 0]
        if on:  # collocation at the midpoints: a point on its own segment has eta = 0 exactly
            eta[np.arange(len(X)), np.arange(len(X))] = 0.0
        u1, u2 = -xi, self.L[None, :] - xi
        with np.errstate(divide="ignore", invalid="ignore"):
            F = lambda u: 0.5 * u * np.where(u * u + eta * eta > 0.0, np.log(u * u + eta * eta), 0.0) - u
            ang = np.arctan2(u2, eta) - np.arctan2(u1, eta)
            I = F(u2) - F(u1) + eta * np.where(eta != 0.0, np.arctan(u2 / eta) - np.arctan(u1 / eta), 0.0)
        G = -MU0 / (2.0 * np.pi) * I
        if not grad:
            return G, ang
        with np.errstate(divide="ignore", invalid="ignore"):
            dxi = -0.5 * (np.log(u2 * u2 + eta * eta) - np.log(u1 * u1 + eta * eta))
            deta = np.arctan(u2 / eta) - np.arctan(u1 / eta)
        c = -MU0 / (2.0 * np.pi)
        return G, ang, c * (dxi * self.tng[None, :, 0] - deta * self.tng[None, :, 1]), c * (dxi * self.tng[None, :, 1] + deta * self.tng[None, :, 0])

    def _at(self, u, v, grad):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        X = np.column_stack([u.ravel(), v.ravel()])
        out = self._pot(X, grad=grad)
        # the segments of a closed curve subtend 2 pi from inside and 0 from outside (eta > 0 inside: +pi each way round)
        wind = np.abs(out[1].sum(axis=1)) / (2.0 * np.pi)
        if np.any(wind < 0.5):
            raise ValueError(f"boundary field '{self.name}': {int((wind < 0.5).sum())} of {len(X)} points are outside its curve, where its field is "
                             "not the prescribed one. Make the curve larger than the model (with iron: than the iron)")  # fmt: skip
        return u.shape, out

    def __call__(self, t, u, v):
        shape, out = self._at(u, v, False)
        return float(self.scale(t)) * (out[0] @ self.sigma + self.const).reshape(shape)

    def B(self, t, u, v):
        """(Bx, By) at the time t: Bx = dA/dy, By = -dA/dx."""
        shape, out = self._at(u, v, True)
        s = float(self.scale(t))
        return s * (out[3] @ self.sigma).reshape(shape), -s * (out[2] @ self.sigma).reshape(shape)

    def info(self):
        return dict(name=self.name, kind="line currents on a closed curve with the prescribed normal flux density", metric="cart", given=self.given,
                    segments=len(self.L), longest_segment_m=self.edge, net_flux_over_flux=self.net_flux,
                    bounds_m=[self.a.min(axis=0).tolist(), self.a.max(axis=0).tolist()])  # fmt: skip
