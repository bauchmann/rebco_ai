# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) CERN
"""An applied field from data on a closed curve round a cross-section (0.122.52): the 2D form of
``em3d.boundary.BoundaryField3D``.

Inside a closed curve without sources A_z is harmonic and fixed by its values on the curve, which the normal flux
density gives up to a constant (dA/ds = B . n along the curve, the inside on the left). ``BoundaryField2D`` finds the
line currents on the curve, one constant density per segment, whose potential has those values at the segments'
midpoints, and evaluates their potential and field in closed form.

``BoundaryFieldAxi`` is the axisymmetric form: ring currents on a curve of the (z, r) half plane, of constant
density per conical band, whose flux function psi = r A_theta has the prescribed values at the bands' midpoints (the
ring kernels of ``kernels.ring``). What differs from the Cartesian form is what the data determine. Along the curve
d(psi)/ds = r B . n, so B gives psi up to a constant, and psi = 0 on the axis: a curve that reaches the axis (and is
closed by it) has no free constant. A closed curve that does not reach the axis goes round a hole, and the flux
through the hole is not in B on the curve: it takes A_theta."""

import numpy as np

from ..kernels import ring

MU0 = 4e-7 * np.pi
__all__ = ["BoundaryField2D", "BoundaryFieldAxi", "circle_curve", "half_circle_curve"]


def circle_curve(center, radius, n):
    """(n, 2): the corners of a regular polygon of n sides on a circle, counter-clockwise."""
    th = 2.0 * np.pi * np.arange(int(n)) / int(n)
    return np.asarray(center, float) + float(radius) * np.column_stack([np.cos(th), np.sin(th)])


def half_circle_curve(z0, radius, n):
    """(n + 1, 2): the corners (z, r) of n equal segments on a half circle about (z0, 0), from the axis to the axis:
    with the axis, the section of a sphere."""
    th = np.pi * np.arange(int(n) + 1) / int(n)
    P = np.column_stack([float(z0) + float(radius) * np.cos(th), float(radius) * np.sin(th)])
    P[[0, -1], 1] = 0.0
    return P


class BoundaryField2D:
    """A source field for ``Model2D(..., aext=)`` and ``em2d.strands.applied_field`` from a field given on a closed
    curve round the conductors.

    points (n, 2): the corners of the curve, a closed polygon (either sense), in metres.
    B: a function (x, y) -> (Bx, By) in T per unit scale (called on eight points of every segment; only its normal
       component is used), or A: a function (x, y) -> A_z in T m per unit scale, taken at the midpoints. One of the two.
    scale: a function of the time, the factor on the field (default 1: a static field induces nothing).
    zero_at (x, y): a point inside where A_z = 0. From B the potential is fixed up to a constant (zero at the curve's
       first corner unless this is given). Closed currents do not see the constant; the flux linked with a circuit that
       closes through IMAGES does (a coil and its return as an odd image: A_z = 0 on the symmetry line), and so does
       a terminal voltage: put ``zero_at`` on the symmetry line there, or give A.
    ``net_flux``: the flux out of the curve over the flux through it; more than ``max_net_flux`` (1e-2) is refused.
    ``edge``: the longest segment. The field is that of the discrete currents: keep the conductors two segments inside
    the curve. Outside it the field is not the prescribed one, and a point there is refused.
    With iron in the model the curve goes round the iron, and the field is the one WITHOUT that iron, which answers it.
    The model calls ``field(t, x, y)`` for the potential and ``field.B(t, x, y)`` for the flux density."""

    metric = "cart"

    def __init__(self, points, B=None, A=None, scale=None, name="boundary field", max_net_flux=1e-2, zero_at=None):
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
        self.zero_at = None if zero_at is None else (float(zero_at[0]), float(zero_at[1]))
        if self.zero_at is not None:  # the constant that B leaves free (or a given A's): A_z = 0 at this point inside
            self.const -= float(self._at(self.zero_at[0], self.zero_at[1], False)[1][0][0] @ self.sigma + self.const)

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


def _winding(X, a, b):
    """The number of turns of the closed polygon with the segments a -> b round every point of X (k,)."""
    ra, rb = a[None, :, :] - X[:, None, :], b[None, :, :] - X[:, None, :]
    return np.arctan2(ra[..., 0] * rb[..., 1] - ra[..., 1] * rb[..., 0], ra[..., 0] * rb[..., 0] + ra[..., 1] * rb[..., 1]).sum(axis=1) / (2.0 * np.pi)


class BoundaryFieldAxi:
    """A source field for ``Model2D(..., metric="axi", aext=)`` from a field given on a curve round the conductors
    in the half plane (z, r): the axisymmetric form of ``BoundaryField2D``.

    points (n, 2): the corners (z, r) of the curve in metres, r >= 0, either sense. Two kinds of curve:
      - from the axis to the axis: the corners on the axis (r = 0) are the two ends of the list, or neighbours in a
        closed polygon (a rectangle from the axis), or a single corner. The axis closes the curve and carries nothing.
      - a closed polygon with every corner at r > 0 (the section of a torus).
    B: a function (z, r) -> (Bz, Br) in T per unit scale (called on eight points of every segment; only its normal
       component is used), or A: a function (z, r) -> A_theta in T m per unit scale, taken at the midpoints. One of
       the two. B is taken on a curve from the axis only (psi = 0 there); on a curve that does not reach the axis it
       is refused, because the flux through the hole inside the curve's smallest radius is not in it: give A_theta.
    scale: a function of the time, the factor on the field (default 1: a static field induces nothing).
    ``net_flux``: with B, the flux through the curve from one end to the other (zero for a field without sources
    inside) over the flux that crosses it; more than ``max_net_flux`` (1e-2) is refused.
    ``edge``: the longest segment. The field is that of the discrete currents: keep the conductors two segments inside
    the curve (the axis is not a boundary: points on it and near it are good). Outside the curve, and in the hole of
    a curve that does not reach the axis, the field is not the prescribed one, and a point there is refused.
    With iron in the model the curve goes round the iron, and the field is the one WITHOUT that iron, which answers it.
    The model calls ``field(t, z, r)`` for A_theta and ``field.B(t, z, r)`` for (Bz, Br). The currents' potential and
    field per unit density at a set of points are kept for the last ``keep`` sets (the model asks at the same points
    in every step, and every value is an elliptic integral)."""

    metric = "axi"

    def __init__(self, points, B=None, A=None, scale=None, name="boundary field", max_net_flux=1e-2, order=8, keep=4):
        if (B is None) == (A is None):
            raise ValueError("a boundary field needs B or A, one of the two")
        P = np.asarray(points, float).reshape(-1, 2)
        if np.any(P[:, 1] < 0.0):
            raise ValueError(f"boundary field '{name}': the corners are (z, r) with r >= 0")
        on = P[:, 1] == 0.0
        if np.any(on):  # from the axis to the axis: from the last corner of the run on the axis round to its first one
            first = np.flatnonzero(on & ~np.roll(on, 1))
            if len(first) != 1:
                raise ValueError(f"boundary field '{name}': " + ("every corner is on the axis" if np.all(on) else f"the curve reaches the axis {len(first)} "
                                 "times. One curve goes from the axis to the axis once"))  # fmt: skip
            last = int(np.flatnonzero(on & ~np.roll(on, -1))[0])
            idx = (last + np.arange(((int(first[0]) - last) % len(P) or len(P)) + 1)) % len(P)  # one corner on the axis: all the way round
            a, b = P[idx[:-1]], P[idx[1:]]
        else:
            a, b = P, np.roll(P, -1, axis=0)
        self.axis = bool(np.any(on))
        if len(a) < 8:
            raise ValueError("a boundary curve needs at least 8 segments off the axis")
        if not self.axis and B is not None:
            raise ValueError(f"boundary field '{name}': B on a curve that does not reach the axis (r from {P[:, 1].min():g} m) does not hold the flux "
                             "inside its smallest radius: give A_theta, or a curve from the axis to the axis")  # fmt: skip
        self.name, self.scale, self.order = name, (lambda t: 1.0) if scale is None else scale, int(order)
        self.a, self.b, d = a, b, b - a
        self.F = np.column_stack([a, b])
        self.L = np.linalg.norm(d, axis=1)
        self.edge, n = float(self.L.max()), len(a)
        mid = 0.5 * (a + b)
        self.net_flux = 0.0
        if A is not None:
            psi = mid[:, 1] * np.asarray(A(mid[:, 0], mid[:, 1]), float).reshape(n)
            self.given = "A"
        else:
            # d(psi) = r (Bz dr - Br dz) over each half segment: psi at the corners from the axis, and at the midpoints
            g, w = np.polynomial.legendre.leggauss(4)
            half = np.zeros((2, n))
            for h in range(2):
                for gk, wk in zip(g, w, strict=True):
                    q = a + (0.5 * h + 0.25 * (gk + 1.0))[..., None] * d
                    bz, br = B(q[:, 0], q[:, 1])
                    half[h] += 0.25 * wk * q[:, 1] * (np.asarray(bz, float) * d[:, 1] - np.asarray(br, float) * d[:, 0])
            self.net_flux = float(half.sum()) / max(float(np.abs(half).sum()), 1e-300)
            if abs(self.net_flux) > max_net_flux:
                raise ValueError(f"boundary field '{name}': the flux through the curve from the axis to the axis is {self.net_flux:.2g} of the flux that "
                                 "crosses it: not a field without sources inside (check the components: (Bz, Br) at (z, r))")  # fmt: skip
            psi = np.concatenate([[0.0], np.cumsum(half.sum(axis=0))[:-1]]) + half[0]
            self.given = "B"
        self.sigma = np.linalg.solve(MU0 * ring.psi_points_axi(mid[:, 0], mid[:, 1], self.F, order=self.order), psi)
        # the inside: the curve and its image in the axis are one closed polygon; a torus section is one by itself
        m = np.array([1.0, -1.0])
        self._wa, self._wb = (np.concatenate([a, b[::-1] * m]), np.concatenate([b, a[::-1] * m])) if self.axis else (a, b)
        self._kept, self._keep = {}, int(keep)

    def _unit(self, u, v):
        """The shape of the points, and psi, Bz and Br there per unit density of every segment (k, n), SI."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        key = (u.shape, u.tobytes(), v.tobytes())
        if key not in self._kept:
            z, r = u.ravel(), v.ravel()
            X = np.column_stack([z, r])
            wind = np.abs(_winding(X, self._wa, self._wb)) if len(X) else np.zeros(0)
            out = (wind < 0.5) | (r < 0.0)
            if np.any(out):
                raise ValueError(f"boundary field '{self.name}': {int(out.sum())} of {len(X)} points are outside its curve, where its field is "
                                 "not the prescribed one. Make the curve larger than the model (with iron: than the iron)")  # fmt: skip
            bz, br = ring.field_matrix_axi(z, r, self.F, order=self.order)
            while len(self._kept) >= self._keep:
                self._kept.pop(next(iter(self._kept)))
            self._kept[key] = (MU0 * ring.psi_points_axi(z, r, self.F, order=self.order) @ self.sigma, MU0 * bz @ self.sigma, MU0 * br @ self.sigma)
        return u.shape, v.ravel(), self._kept[key]

    def psi(self, t, u, v):
        """The flux function psi = r A_theta at the time t (2 pi psi is the flux through the circle of radius r)."""
        shape, _, f = self._unit(u, v)
        return float(self.scale(t)) * f[0].reshape(shape)

    def __call__(self, t, u, v):
        shape, r, f = self._unit(u, v)
        return float(self.scale(t)) * (f[0] / np.where(r > 0.0, r, 1.0)).reshape(shape)  # psi = 0 on the axis, and A_theta with it

    def B(self, t, u, v):
        """(Bz, Br) at the time t."""
        shape, _, f = self._unit(u, v)
        s = float(self.scale(t))
        return s * f[1].reshape(shape), s * f[2].reshape(shape)

    def info(self):
        return dict(name=self.name, kind="ring currents on a curve with the prescribed normal flux density", metric="axi", given=self.given,
                    closed_by="the axis" if self.axis else "itself (it does not reach the axis)", segments=len(self.L), longest_segment_m=self.edge,
                    net_flux_over_flux=self.net_flux, bounds_m=[self.a.min(axis=0).tolist(), self.a.max(axis=0).tolist()])  # fmt: skip
