"""A tape as a developable strip along a base curve: no bending in its own plane (no hard-way bend).

The thin-strip model, also called the constant-perimeter geometry (Nes, de Rijk, Kario, ten Kate, "Differential
geometry method for minimum hard-way bending 3-D design of coils with ReBCO tape conductor", Supercond. Sci.
Technol. 2022, CC BY 3.0; Russenschuck, "Field Computation for Accelerator Magnets", 2010). Along a base curve
r(u) with unit tangent T, curvature kappa, torsion tau and binormal B, the strip is the surface swept by the
generators through r along the Darboux vector tau T + kappa B: the rectifying developable of the curve. It can be
rolled out flat without stretching, and the base curve is a straight line in it, so a tape laid in it is bent the
easy way (kappa) and twisted (tau) and nothing else.

    strip_frame     T, the width direction B, the generators' skew tau / kappa and the curvatures, from the
                    derivatives of any base curve; with an extra twist angle about the curve if asked
    BezierStrip     a strip on a Bezier spline: the path of a ``coils.Winding`` and of a cable laid along it
    bezier_between  the control points that join two given ends, straight and flat at both (Project-Rat's rule)

The generator through the point w across the tape is r + w (B + skew T): B is perpendicular to the curve, and the
point is w from the base line whatever the skew. Where the generators of neighbouring stations cross inside the
tape the strip cannot be made (the edge of regression): ``regression(width)`` is |d skew / ds| width / 2, below 1
where the tape can be wound.

``strip_frame`` is adapted from Project-Rat, rat-models, ``src/darboux.cpp`` (analytic frame) and
``bezier_between`` from ``PathBezier::create_control_points`` in ``src/pathbezier.cpp``: Copyright 2022 - 2026
Jeroen van Nugteren, MIT licence (``THIRD_PARTY.md``); written again in Python and modified here. What is not
Rat's: where the curve is straight (the binormal undefined) the generator is taken perpendicular to it (Rat: at
its smallest angle to the tangent, then overridden at the two ends), and a relative test for "straight"."""

import numpy as np

from .paths import Spline, _across, _unit

__all__ = ["BezierStrip", "bezier_between", "bezier_elevate", "strip_frame"]


def strip_frame(V, A, J, like=None, zeta=None, dzeta=None, min_ruling_angle=0.035, straight=1e-9):
    """The frame of a developable strip along a curve r(u) from its derivatives V = r', A = r'', J = r''' by the
    curve's parameter, (n, 3) each, at n stations in their order along the curve.

    Returns a dict of ``t`` (unit tangent), ``b`` (the unit vector across the strip, perpendicular to t: the
    binormal, with one sign along the whole curve), ``skew`` (the generator is along b + skew t: tau / kappa),
    ``curvature`` (1/m, what the strip is bent by, the easy way; signed, negative where the curve bends away from
    b x t), ``torsion`` (rad/m, its twist), ``speed`` (|V|)
    and ``defined`` (False where the curve is straight to round-off and b is the nearest defined station's).

    like: a vector that ``b`` at the first curved station points along rather than against (default: the
    binormal's own sign there), or one vector per station, (N, 3): ``b`` then points along it at the station where
    the two are closest to parallel. Give the second where the two can be perpendicular at the first station (a
    canted winding's midplane crossing): round-off would choose the side there. zeta, dzeta: an extra twist angle (rad) of the strip about the curve at every station, and its
    derivative by the LENGTH along the curve (rad/m); the strip is then no longer free of hard-way bending
    (kappa sin(zeta) of it), its easy-way curvature is kappa cos(zeta) and its twist tau + dzeta.
    min_ruling_angle: the smallest angle (rad) a generator makes with the curve; the skew is held to it.
    straight: the curve counts as straight at a station where |V x A| < straight |V| max|A|, the largest second
    derivative of all the stations given; larger for derivatives that are not exact (differences)."""
    V, A, J = (np.asarray(x, float).reshape(-1, 3) for x in (V, A, J))
    speed = np.linalg.norm(V, axis=1)
    if not np.all(speed > 0.0):
        raise ValueError("strip_frame: the curve stands still at a station (its first derivative is zero)")
    t = V / speed[:, None]
    Bv = np.cross(V, A)
    nb = np.linalg.norm(Bv, axis=1)
    defined = nb > straight * speed * np.linalg.norm(A, axis=1).max() + 1e-300  # against the largest second derivative of all stations: at a point of inflection the station's own vanishes too  # straight to round-off: no binormal
    safe = np.where(defined, nb, 1.0)
    kappa = np.where(defined, nb / speed**3, 0.0)
    tau = np.where(defined, np.sum(Bv * J, axis=1) / safe**2, 0.0)
    b = Bv / safe[:, None]
    if not defined.any():  # a straight line: any direction across it
        seed = np.eye(3)[np.argmin(np.abs(t[0]))] if like is None else np.asarray(like, float).reshape(-1, 3)[0]
        b = _across(t, np.tile(seed, (len(t), 1)), "strip_frame")
    else:  # the binormal turns over where the curvature changes sign: one sign along the curve, then fill the gaps
        idx = np.flatnonzero(defined)
        first = b[idx[0]]
        per_station = like is not None and np.ndim(like) == 2  # a direction for every station: the sign is taken where it is clearest
        sign = 1.0 if like is None or per_station or np.dot(first, np.asarray(like, float).reshape(3)) >= 0.0 else -1.0
        prev = sign * first
        for i in idx:  # with b turned over the curvature counts negative: the generator b + (tau / kappa) t is the same line
            if np.dot(prev, b[i]) < 0.0:
                b[i], kappa[i] = -b[i], -kappa[i]
            prev = b[i]
        if per_station:  # at the first station the two can be perpendicular, and round-off would then choose the side
            along = np.sum(b[idx] * np.asarray(like, float)[idx], axis=1)
            if along[np.argmax(np.abs(along))] < 0.0:
                b[idx], kappa[idx] = -b[idx], -kappa[idx]
        every = np.arange(len(t))  # the nearest defined station of each, without a table of all pairs
        hi = np.clip(np.searchsorted(idx, every), 0, len(idx) - 1)
        lo = np.clip(hi - 1, 0, len(idx) - 1)
        near = np.where(np.abs(idx[hi] - every) < np.abs(every - idx[lo]), idx[hi], idx[lo])
        b = np.where(defined[:, None], b, _across(t, b[near], "strip_frame"))
    if zeta is not None:
        zeta = np.broadcast_to(np.asarray(zeta, float), speed.shape)
        n = np.cross(b, t)  # b = t x n: the principal normal where b is the binormal
        tau = tau + (0.0 if dzeta is None else np.broadcast_to(np.asarray(dzeta, float), speed.shape))
        b = np.cos(zeta)[:, None] * b - np.sin(zeta)[:, None] * n
        kappa = kappa * np.cos(zeta)
    smax = 1.0 / np.tan(min_ruling_angle) if min_ruling_angle > 0.0 else np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = np.where(defined & (kappa != 0.0), tau / np.where(kappa != 0.0, kappa, 1.0), 0.0)
    return dict(t=t, b=b, skew=np.clip(skew, -smax, smax), curvature=kappa, torsion=tau, speed=speed, defined=defined)


def bezier_elevate(points, times=1):
    """The control points of the SAME Bezier curve with ``times`` more of them (degree elevation): (n, d) ->
    (n + times, d). Control points that lie on a line from the start stay as many; what it buys is further
    points in the middle, to which a coordinate can be given that begins later than the others (the lift of a
    ``CylinderCurve``)."""
    P = np.asarray(points, float)
    if P.ndim != 2 or len(P) < 2 or int(times) < 0:
        raise ValueError("bezier_elevate: control points (n, d) with n >= 2, and times >= 0")
    for _ in range(int(times)):
        n = len(P) - 1
        i = np.arange(1, n + 1)[:, None]
        P = np.vstack([P[:1], i / (n + 1) * P[:-1] + (1.0 - i / (n + 1)) * P[1:], P[-1:]])
    return P


def bezier_between(start, end, uv_start, uv_end):
    """Control points of one Bezier curve from one end of a cable to another.

    start, end: (point, direction, normal) each, the direction that of travel at both ends, the normal a
    direction perpendicular to it. uv_start, uv_end: (k, 2) or (k, 3) each, the control points belonging to that
    end as (u along the direction of travel INTO the curve, v along the normal, and w along normal x direction):
    from the start they lie at point + u direction + v normal, from the end at point - u direction + v normal.
    The first is usually (0, 0), the end itself. Returns (k1 + k2, 3), the end's own points in reverse order.

    With the first three points of an end on its line (v = 0) the curve has no curvature there, and with the
    first six in the plane of direction and normal (no w) no torsion and no skew: the strip then leaves a
    straight, flat cable without a kink in its bending (Nes et al., section 5)."""
    out = []
    for (p, d, n), uv, sense in ((start, uv_start, 1.0), (end, uv_end, -1.0)):
        p, d, n = (np.asarray(x, float).reshape(3) for x in (p, d, n))
        uv = np.asarray(uv, float)
        if uv.ndim != 2 or uv.shape[1] not in (2, 3) or len(uv) < 1:
            raise ValueError("bezier_between: the control points of an end are (k, 2) or (k, 3): u, v and w")
        d = _unit(d)
        n = _across(d, n, "bezier_between")
        pts = p + sense * uv[:, :1] * d + uv[:, 1:2] * n
        if uv.shape[1] == 3:
            pts = pts + uv[:, 2:3] * np.cross(n, d)
        out.append(pts if sense > 0.0 else pts[::-1])
    return np.vstack(out)


class BezierStrip(Spline):
    """A tape on a Bezier spline as a developable strip: bent the easy way and twisted, never bent in its own plane.

    points: as ``Spline``, the control points of one Bezier curve, (n, 3), or a list of such segments, each
    starting where and in the direction the one before ends. For a strip the segments should also join with the
    same curvature and binormal, or the tape has a fold at the joint; one curve of high degree
    (``bezier_between``) has none.
    across: a vector that the tape's width points along rather than against at the start; it only chooses the
    sign (the width direction itself is the curve's binormal, which the curve alone decides). Where the curve is
    straight, the width is the nearest curved station's, made perpendicular.
    twist: an extra twist angle of the tape about the curve (rad), a function of the share of the length u in
    0 .. 1 -> angle, given with its derivative by u as a second function, ``twist=(angle, dangle)``. It buys a
    different lay at the price of hard-way bending, curvature x sin(angle); ``bending()`` reports it.
    min_ruling_angle: the smallest angle (rad) between a generator and the curve (Rat's default, 2 degrees).

    The sheet's mesh lines across the tape are the strip's generators, so every triangle lies in the developable
    surface. ``frame(L)`` gives the position, the tangent and the width direction perpendicular to the curve;
    ``strip(L)`` all of ``strip_frame`` at those lengths; ``regression(width)`` whether a tape that wide can be
    wound (below 1 everywhere)."""

    def __init__(self, points, across=None, terminal=None, twist=None, min_ruling_angle=0.035):
        super().__init__(points, across=(0.0, 0.0, 1.0), terminal=terminal)
        self.across = None if across is None else np.asarray(across, float).reshape(3)
        if twist is not None and not (isinstance(twist, (tuple, list)) and len(twist) == 2 and callable(twist[0]) and callable(twist[1])):
            raise ValueError("BezierStrip: twist is (angle, its derivative), two functions of the share of the length")
        self.twist, self.min_ruling_angle = twist, float(min_ruling_angle)
        if not self.strip([0.0, self.length])["defined"].any() and not self.strip(np.linspace(0.0, self.length, 33))["defined"].any() and across is None:
            raise ValueError("BezierStrip: the curve is a straight line, so across has to say where the tape's width points")

    def strip(self, L):
        """``strip_frame`` at the lengths L (m) along the curve, in any order, and ``r``, the positions. The sign
        of the width direction and the stations where the curve is straight are settled on a table of ``_FINE``
        equal steps per segment together with the lengths asked for, so they do not depend on what is asked.
        Beyond the ends the line goes straight on with the end's frame."""
        L = np.asarray(L, float).reshape(-1)
        on = np.clip(L, 0.0, self.length)
        grid = np.union1d(np.linspace(0.0, self.length, self._FINE * len(self.segments) + 1), on)
        k, u = self._param(grid)
        zeta = dzeta = None
        if self.twist is not None:
            zeta, dzeta = np.asarray(self.twist[0](grid / self.length), float), np.asarray(self.twist[1](grid / self.length), float) / self.length
        g = strip_frame(self._derivative(k, u, 1), self._derivative(k, u, 2), self._derivative(k, u, 3), like=self.across, zeta=zeta, dzeta=dzeta, min_ruling_angle=self.min_ruling_angle)
        at = np.searchsorted(grid, on)
        g = {key: v[at] for key, v in g.items()}
        g["r"] = self._derivative(k[at], u[at], 0) + (L - on)[:, None] * g["t"]
        return g

    def _line(self, n_along):
        q = np.linspace(0.0, 1.0, int(n_along) + 1)
        g = self.strip(q * self.length)
        return q, g["r"], g["t"], g["b"], g["skew"]

    def frame(self, L):
        """(r, t, b) at the lengths L (m) along the curve, in any order: position, unit tangent and the unit
        vector across the tape (perpendicular to the curve; the generator is along b + skew t, ``strip``)."""
        g = self.strip(L)
        return g["r"], g["t"], g["b"]

    def regression(self, width, n_along=400):
        """|d skew / d length| width / 2 at the middle of ``n_along`` elements: the generators of neighbouring
        stations cross inside a tape of that width where this reaches 1 (Nes et al., eq. 3.6)."""
        L = np.linspace(0.0, self.length, int(n_along) + 1)
        return np.abs(np.diff(self.strip(L)["skew"])) / np.diff(L) * 0.5 * float(width)

    def info(self):
        return dict(type="BezierStrip", segments=[p.tolist() for p in self.segments], orientation="developable strip" + (" with an extra twist" if self.twist else ""),
                    min_ruling_angle_rad=self.min_ruling_angle, length_m=self.length, terminal_m=self.terminal)  # fmt: skip
