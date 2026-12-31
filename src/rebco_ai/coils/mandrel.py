"""Coils on a cylinder from curves drawn in its developed surface: Bezier coil ends, uni-layer and serpentine coils.

    CylinderCurve   a Bezier spline in the developed cylinder (u along the circumference, z along the axis),
                    wrapped onto the cylinder; the conductor as a developable strip, on edge, or flat
    u_turn          the control points of a coil end between two axial lines: a Bezier end of a cos-theta coil
    uni_layer       one layer wound in one pass and without a layer jump: axial lines joined alternately at the
                    two ends, the path going once round the bore with every turn (Rudeiros Fernandez, Ferracin,
                    "Uni-layer magnets", arXiv 2212.07640); with the plain round ends it is a serpentine coil

Wrapping the developed plane onto the cylinder keeps lengths, so the curve lies ON the mandrel (no lift-off) and
is as long as it is drawn. Where the drawn curve is straight along z and its curvature starts from zero (three
control points on the line) the developable strip of the wrapped curve stands along the radius: the conductor
leaves a straight part perpendicular to the mandrel, as in a constant-perimeter coil end. ROXIE's own cos-theta
end (``coils.cos_theta``) is the same idea with a hyperellipse as the drawn curve and a twist law on top; the end
here is the alternative with a Bezier curve and no twist added (Nes et al., SuST 2022, section 5, whose own base
curve is a Bezier curve in space with about 0.1 mm of lift-off; here it is drawn in the developed surface instead).

A uni-layer's lines are given by their azimuths in the order the conductor passes them: down the first, across
the far end to the second, up the second, across the near end to the third, and so on. The azimuths have to go
one way round (all steps of one sign), each step less than a full turn. What field they make is the 2D question
of the lines' positions. ``uni_layer_angles`` gives positions for a pure multipole without a search: the lines
where the turns of a canted winding cross one plane ARE a uni-layer's cross-section, in the conductor's own order
(the owner's observation), good to tens of units; a few Newton steps on the azimuths remove the rest."""

import numpy as np

from .joined import Joined
from .paths import Spline, _across
from .strip import bezier_elevate, strip_frame

__all__ = ["CylinderCurve", "optimise_end", "strain_measure", "u_turn", "uni_layer", "uni_layer_angles"]


class CylinderCurve(Spline):
    """A Bezier spline drawn in the developed surface of a cylinder of ``radius`` about z and wrapped onto it.

    points: (n, 2) control points (u, z) of one Bezier curve, u the length along the circumference (the azimuth is
    u / radius) and z along the axis, or a list of such segments, each starting where and in the direction the one
    before ends. Or (n, 3), (u, z, lift): the line then lies ``lift`` (m) off the cylinder, outwards, at the
    azimuth u / radius; lengths are the lifted line's own. A lift has to BEGIN LATER than the bend, or the
    conductor does not leave the straight part along the radius: with the first control point off the line u = 0
    at index k, the first with a lift at index k + 4 or later, and the like from the far end
    (``bezier_elevate`` gives the points for it). With the lift beginning where the bend does, the strip's
    width leans at the very start (12.9 degrees for 0.5 mm of lift on the example end) and its generators turn
    without bound there.
    lay: "strip" (the developable strip of the wrapped curve: no bending in the conductor's plane; its width is
    along the radius where the drawn curve is straight along z), "edge" (the width along the radius everywhere)
    or "flat" (the tape on the cylinder, its normal along the radius).
    outward: whether the width (or, flat, the normal) points away from the axis rather than towards it.
    lean: the angle (rad) by which the conductor is turned about the line from where the lay puts it, positive
    right-handed about the line's direction (the width towards t x b, as a positive twist), for the lays "edge"
    and "flat": a cable that leans in the end, as in ROXIE's. A number, or the Bernstein coefficients of the
    angle over the share of the length, or two such lists, one for each semi-arc: from the start to the apex
    (``apex``, the length at which the drawn curve is highest in z) and from the apex to the end; the first has
    to end with the value the second begins with. Two equal coefficients at an end of a list make the lean
    begin there without twist. A strip's width is the curve's own to say, so the lay "strip" takes no lean.
    terminal: as ``Straight``.

    ``frame(L)``, ``strip(L)`` and ``regression(width)`` as ``coils.BezierStrip``; ``azimuth(L)`` and ``height(L)``
    are the drawn curve's u / radius and z at the lengths L."""

    def __init__(self, radius, points, lay="strip", outward=True, terminal=None, min_ruling_angle=0.035, lean=None):
        self.radius, self.lay, self.outward = float(radius), lay, bool(outward)
        if not self.radius > 0.0:
            raise ValueError("CylinderCurve: radius > 0")
        if lay not in ("strip", "edge", "flat"):
            raise ValueError('CylinderCurve: lay is "strip", "edge" or "flat"')
        pts = np.asarray(points, float) if np.ndim(points[0][0]) == 0 else None
        segs = [pts] if pts is not None else [np.asarray(p, float) for p in points]
        if any(p.ndim != 2 or p.shape[1] not in (2, 3) or len(p) < 2 for p in segs):
            raise ValueError("CylinderCurve: a segment is its control points (u, z) in the developed surface, or (u, z, lift), (n, 2) or (n, 3) with n >= 2")
        if any(np.any(self.radius + p[:, 2] <= 0.0) for p in segs if p.shape[1] == 3):
            raise ValueError("CylinderCurve: the lift keeps the line off the axis (radius + lift > 0)")
        super().__init__([p if p.shape[1] == 3 else np.column_stack([p, np.zeros(len(p))]) for p in segs], across=(0.0, 0.0, 1.0), terminal=terminal)
        self.min_ruling_angle = float(min_ruling_angle)
        self.lean, self.apex = None, None
        if lean is not None:
            one = not hasattr(lean, "__len__") or all(not hasattr(c, "__len__") for c in lean)
            pieces = [np.atleast_1d(np.asarray(lean, float))] if one else [np.asarray(c, float) for c in lean]
            if len(pieces) not in (1, 2) or any(c.ndim != 1 or len(c) < 1 or not np.all(np.isfinite(c)) for c in pieces):
                raise ValueError("CylinderCurve: lean is an angle, the Bernstein coefficients of one, or two lists of them (to the apex, from the apex)")
            if lay == "strip" and any(np.any(c != 0.0) for c in pieces):
                raise ValueError('CylinderCurve: the lay "strip" takes no lean (the strip\'s width is where the curve puts it); "edge" or "flat"')
            if len(pieces) == 2:
                self.apex = self._highest()
                if abs(pieces[0][-1] - pieces[1][0]) > 1e-12:
                    raise ValueError("CylinderCurve: the two lists of the lean meet at the apex, the first ending with the value the second begins with")
            self.lean = pieces

    def _highest(self):
        """The length at which the drawn curve is highest in z, which has to be between the ends."""
        from scipy.optimize import minimize_scalar

        L = np.linspace(0.0, self.length, 2001)
        z = self.height(L)
        k = int(np.argmax(z))
        if k in (0, len(L) - 1):
            raise ValueError("CylinderCurve: a lean in two lists needs an apex, and the drawn curve is highest in z at one of its ends")
        return float(minimize_scalar(lambda x: -self.height(np.array([x]))[0], bounds=(L[k - 1], L[k + 1]), method="bounded", options=dict(xatol=1e-12 * self.length)).x)

    def lean_angle(self, L):
        """The lean (rad) at the lengths L along the curve; beyond the ends that of the end."""
        on = np.clip(np.asarray(L, float).reshape(-1), 0.0, self.length)
        if self.lean is None:
            return np.zeros(len(on))
        if len(self.lean) == 1:
            return _bernstein(self.lean[0], on / self.length)
        first = on <= self.apex
        return np.where(first, _bernstein(self.lean[0], np.clip(on / self.apex, 0.0, 1.0)), _bernstein(self.lean[1], np.clip((on - self.apex) / (self.length - self.apex), 0.0, 1.0)))

    def _speed(self, p, u):
        """The wrapped curve's own speed: off the cylinder the circumference counts (radius + lift) / radius."""
        c, c1 = self._bezier(p, u, 0), self._bezier(p, u, 1)
        return np.sqrt(((self.radius + c[:, 2]) / self.radius * c1[:, 0]) ** 2 + c1[:, 1] ** 2 + c1[:, 2] ** 2)

    def lift(self, L):
        """How far the line is off the cylinder (m, outwards) at the lengths L."""
        return self._drawn(np.asarray(L, float).reshape(-1))[0][:, 2]

    def _drawn(self, L):
        """The drawn curve and its first three derivatives by the segment's parameter at the lengths L."""
        k, u = self._param(L)
        return [self._derivative(k, u, d) for d in range(4)]

    def azimuth(self, L):
        return self._drawn(np.asarray(L, float).reshape(-1))[0][:, 0] / self.radius

    def height(self, L):
        return self._drawn(np.asarray(L, float).reshape(-1))[0][:, 1]

    def strip(self, L):
        """dict of ``r``, ``t``, ``b`` and ``skew`` at the lengths L (m) along the curve, in any order (for the lays
        "edge" and "flat" the skew is zero), with the strip's ``curvature``, ``torsion`` and ``defined``. Beyond
        the ends the line goes straight on with the end's frame."""
        L = np.asarray(L, float).reshape(-1)
        on = np.clip(L, 0.0, self.length)
        grid = np.union1d(np.linspace(0.0, self.length, self._FINE * len(self.segments) + 1), on)
        c, c1, c2, c3 = self._drawn(grid)
        R = self.radius
        th = c[:, 0] / R
        co, si = np.cos(th), np.sin(th)
        a1, a2, a3 = c1[:, 0] / R, c2[:, 0] / R, c3[:, 0] / R  # the azimuth's derivatives
        rho, p1, p2, p3 = R + c[:, 2], c1[:, 2], c2[:, 2], c3[:, 2]  # the distance from the axis and its derivatives
        E = co + 1j * si  # x + i y = rho E, by the product rule
        E1, E2, E3 = 1j * a1 * E, (1j * a2 - a1**2) * E, (1j * a3 - 3.0 * a1 * a2 - 1j * a1**3) * E
        xy = [rho * E, p1 * E + rho * E1, p2 * E + 2.0 * p1 * E1 + rho * E2, p3 * E + 3.0 * p2 * E1 + 3.0 * p1 * E2 + rho * E3]
        r, V, A, J = (np.column_stack([w.real, w.imag, zz[:, 1]]) for w, zz in zip(xy, (c, c1, c2, c3), strict=True))
        radial = np.column_stack([co, si, np.zeros(len(th))]) * (1.0 if self.outward else -1.0)
        g = strip_frame(V, A, J, like=radial, min_ruling_angle=self.min_ruling_angle)
        if not g["defined"].any():  # a straight line along the axis: the width along the radius
            g["b"] = radial
        if self.lay != "strip":
            g["b"] = _across(g["t"], radial, "CylinderCurve") if self.lay == "edge" else np.cross(_across(g["t"], radial, "CylinderCurve"), g["t"])
            g["skew"] = np.zeros(len(th))
        if self.lean is not None:
            psi = self.lean_angle(grid)[:, None]
            g["b"] = np.cos(psi) * g["b"] + np.sin(psi) * np.cross(g["t"], g["b"])
        g["r"] = r
        at = np.searchsorted(grid, on)
        g = {key: v[at] for key, v in g.items()}
        g["r"] = g["r"] + (L - on)[:, None] * g["t"]
        return g

    def frame(self, L):
        g = self.strip(L)
        return g["r"], g["t"], g["b"]

    def _line(self, n_along):
        q = np.linspace(0.0, 1.0, int(n_along) + 1)
        g = self.strip(q * self.length)
        return q, g["r"], g["t"], g["b"], g["skew"]

    def regression(self, width, n_along=400):
        """|d skew / d length| width / 2 at the middle of ``n_along`` elements (``coils.BezierStrip``)."""
        L = np.linspace(0.0, self.length, int(n_along) + 1)
        return np.abs(np.diff(self.strip(L)["skew"])) / np.diff(L) * 0.5 * float(width)

    def info(self):
        return dict(type="CylinderCurve", radius=self.radius, lay=self.lay, outward=self.outward, segments=[(p if np.any(p[:, 2] != 0.0) else p[:, :2]).tolist() for p in self.segments], lean=None if self.lean is None else [c.tolist() for c in self.lean], length_m=self.length, terminal_m=self.terminal)


def _bernstein(c, x):
    """The polynomial with the Bernstein coefficients c at x in 0..1."""
    from scipy.special import comb

    n = len(c) - 1
    return sum(c[i] * comb(n, i) * x**i * (1.0 - x) ** (n - i) for i in range(n + 1))


def strain_measure(curve, n_along=400):
    """The three integrals a conductor's strain energy is made of, over the line of ``curve`` (1/m): dict of
    ``hard`` (the curvature in the conductor's plane, squared), ``twist`` (rad/m, squared) and ``easy`` (the
    curvature about its width, squared), each integrated along the length, from ``curve.bending(n_along)``.
    The energy is half the sum of each times its rigidity."""
    bd = curve.bending(n_along)
    ds = np.gradient(bd["length"])
    return {key: float(np.sum(bd[key] ** 2 * ds)) for key in ("hard", "twist", "easy")}


def optimise_end(curve, hard=1.0, twist=0.0, easy=0.0, max_lift=0.25e-3, shape=True, elevate=8, onset=None, n_along=400, lean=None, lean_free=3):
    """The coil end that costs a conductor the least strain energy, from a ``CylinderCurve`` of one segment between
    two axial lines: (the new curve, info).

    What is made small is hard x (integral of the hard-way curvature squared) + twist x (of the twist squared) +
    easy x (of the easy-way curvature squared) along the line: the strain energy with the three weights in the
    place of the rigidities, which differ from one Rutherford cable to the next (a winding test says which of
    the three a cable does not take). The default, 1, 0 and 0, is the owner's: no hard-way bend, the twist and
    the easy way free, which is what every tape and most Rutherford cables take; they are to be set for the
    cable in hand. A tape is the lay "strip", which has no hard-way bending whatever the curve: with the default
    weights there is nothing to make smaller and the curve comes back as given (gain 0); a weight on the twist
    or on the easy way then chooses between the two.

    What may change:
    max_lift (m): the lift off the cylinder, between 0 and it, outwards (a conductor cannot enter the mandrel);
        0.25 mm by default, 0 for none.
    shape: the control points between the two lines may move in the developed surface, inside the box of the
        curve as given (between the two lines, and no higher than its highest control point): the end keeps its
        room. False: only the lift.
    elevate: so many control points are added first (the same curve), each one more to choose.
    onset: the first control point that may be LIFTED is this many after the first one off the straight line,
        and the like from the far end; default 4 for the lay "strip" (``CylinderCurve``: earlier, the strip
        cannot leave the straight part along the radius) and 1 otherwise. n_along: elements of the measure.
    lean: three angles (rad), the conductor's lean at the start, at the apex and at the end
        (``CylinderCurve``: about the line, from where the lay puts it; for the lays "edge" and "flat"). The
        three are held, as is no twist at the three places, and the lean between them is free: ``lean_free``
        Bernstein coefficients on each semi-arc, each between -pi/2 and pi/2 (or as far as the angles given).
        This is the end between two blocks of different inclination (a cross-over): with the lean at the apex
        held, and with the shape and the lift held too (shape=False, max_lift=0), the semi-arc from the source
        block and the one from the target block do not see one another and each has its own least strain.
        Default None: the curve's own lean, as given, is kept.

    info: ``before`` and ``after`` (``strain_measure`` of the two curves, with ``objective``), ``gain`` (the
    share of the objective removed), ``lift_max`` (m, the largest on the line), ``points`` (the new control
    points (u, z, lift)), ``lean`` (the new curve's, None or the two lists) and ``evaluations``. With a lean
    asked for, ``before`` is the curve with the lean going straight from one given angle to the next. The search is bounded quasi-Newton (L-BFGS-B) from the curve as
    given, with differences: a local minimum near it, not the best end there is."""
    from scipy.optimize import minimize

    if not isinstance(curve, CylinderCurve) or len(curve.segments) != 1:
        raise ValueError("optimise_end: a CylinderCurve of one segment")
    wts = np.array([float(hard), float(twist), float(easy)])
    if np.any(wts < 0.0) or not wts.sum() > 0.0 or float(max_lift) < 0.0 or int(elevate) < 0 or not (shape or float(max_lift) > 0.0 or lean is not None):
        raise ValueError("optimise_end: weights >= 0 and not all zero, max_lift >= 0, elevate >= 0, and something to change (shape, a lift or a lean)")
    n_lean = 0
    if lean is not None:
        ends = np.asarray(lean, float).reshape(-1)
        n_lean = int(lean_free)
        if len(ends) != 3 or not np.all(np.isfinite(ends)) or n_lean < 1 or curve.lay == "strip":
            raise ValueError('optimise_end: lean is three angles (start, apex, end), lean_free >= 1, and the lay "edge" or "flat"')
        lean_lo, lean_hi = min(-0.5 * np.pi, ends.min()), max(0.5 * np.pi, ends.max())
    P = bezier_elevate(curve.segments[0], int(elevate))
    step = (4 if curve.lay == "strip" else 1) if onset is None else int(onset)
    off_start = np.flatnonzero(np.abs(P[:, 0] - P[0, 0]) > 1e-12 * curve.length)
    off_end = np.flatnonzero(np.abs(P[:, 0] - P[-1, 0]) > 1e-12 * curve.length)
    if not len(off_start) or step < 1:
        raise ValueError("optimise_end: the curve does not leave its first line, or onset < 1")
    moved = np.arange(off_start[0], off_end[-1] + 1) if shape else np.arange(0)
    lifted = np.arange(off_start[0] + step, off_end[-1] - step + 1) if float(max_lift) > 0.0 else np.arange(0)
    if len(moved) + len(lifted) + n_lean < 1:
        raise ValueError(f"optimise_end: no control point is left to change; elevate by more than {int(elevate)}")
    lo = np.array([min(P[0, 0], P[-1, 0]), min(P[0, 1], P[-1, 1])])
    hi = np.array([max(P[0, 0], P[-1, 0]), P[:, 1].max()])
    start = np.concatenate([((P[moved, :2] - lo) / (hi - lo)).ravel(), np.zeros(len(lifted))])
    n_geo = len(start)
    if n_lean:  # the lean going straight from one given angle to the next
        share = np.arange(2, n_lean + 2) / (n_lean + 3.0)
        start = np.concatenate([start, *(((a + share * (b - a)) - lean_lo) / (lean_hi - lean_lo) for a, b in ((ends[0], ends[1]), (ends[1], ends[2])))])

    def build(x):
        Q = P.copy()
        Q[moved, :2] = lo + x[: 2 * len(moved)].reshape(-1, 2) * (hi - lo)
        Q[lifted, 2] = P[lifted, 2] + float(max_lift) * x[2 * len(moved) : n_geo]
        own = curve.lean
        if n_lean:  # two equal coefficients at the start, the apex and the end: no twist there
            c = lean_lo + x[n_geo:].reshape(2, n_lean) * (lean_hi - lean_lo)
            own = [np.concatenate([[ends[k]] * 2, c[k], [ends[k + 1]] * 2]) for k in (0, 1)]
        return CylinderCurve(curve.radius, Q, lay=curve.lay, outward=curve.outward, terminal=min(curve.terminal, 0.4 * curve.length), min_ruling_angle=curve.min_ruling_angle, lean=own)

    def measure(c):
        st = strain_measure(c, n_along)
        return dict(st, objective=float(wts @ [st["hard"], st["twist"], st["easy"]]))

    before = measure(build(start))
    if before["objective"] <= 1e-6 * (before["hard"] + before["twist"] + before["easy"]):  # nothing to make smaller: a strip and a weight on the hard way alone
        out = build(start)
        return out, dict(before=before, after=before, gain=0.0, lift_max=float(out.lift(np.linspace(0.0, out.length, 801)).max()), points=out.segments[0].copy(), lean=None if out.lean is None else [c.copy() for c in out.lean], evaluations=1)
    ref = before["objective"]
    found = minimize(lambda x: measure(build(x))["objective"] / ref, start, method="L-BFGS-B", bounds=[(0.0, 1.0)] * len(start), options=dict(eps=1e-5, maxiter=300, ftol=1e-11))
    out = build(found.x if found.fun < 1.0 else start)
    after = measure(out)
    L = np.linspace(0.0, out.length, 801)
    return out, dict(before=before, after=after, gain=1.0 - after["objective"] / ref, lift_max=float(out.lift(L).max()), points=out.segments[0].copy(), lean=None if out.lean is None else [c.copy() for c in out.lean], evaluations=int(found.nfev))


def u_turn(width, height, head="smooth"):
    """Control points (u, z) of a coil end in the developed cylinder: from (0, 0), leaving along +z, round to
    (width, 0), arriving along -z. width: the distance along the circumference between the two lines (m), of
    either sign (the side the end turns to). height: how far the end reaches along z (m, > 0).

    head "smooth": one Bezier curve of ten control points, four on each line (at 0, 1/3, 2/3 and 1 of ``height``)
    and two above (at 1/4 and 3/4 of the width, 4/3 of the height): curvature and its derivative vanish at both
    ends, the curve reaches 1.090 of ``height`` (its own top, at the middle).
    head "round": the plain end, a half ellipse with the half axes |width| / 2 and ``height``, as two cubic
    quarters (a half circle if height = |width| / 2, to 2.7e-4 of its radius). Its curvature jumps where it meets
    the lines. Returns (10, 2), or a list of two (4, 2)."""
    w, h = float(width), float(height)
    if w == 0.0 or not h > 0.0:
        raise ValueError("u_turn: width is not zero and height > 0")
    if head == "smooth":
        return np.array([[0, 0], [0, h / 3], [0, 2 * h / 3], [0, h], [w / 4, 4 * h / 3], [3 * w / 4, 4 * h / 3], [w, h], [w, 2 * h / 3], [w, h / 3], [w, 0]], float)
    if head == "round":
        k, a = 4.0 / 3.0 * (np.sqrt(2.0) - 1.0), 0.5 * w
        return [np.array([[0, 0], [0, k * h], [a - k * a, h], [a, h]], float), np.array([[a, h], [a + k * a, h], [w, k * h], [w, 0]], float)]
    raise ValueError('u_turn: head is "smooth" or "round"')


def uni_layer(radius, angles, length, height, head="smooth", lay="strip", outward=True, terminal=None):
    """One uni-layer: a ``Joined`` path on a cylinder of ``radius`` about z.

    angles: the azimuths (rad) of the axial lines in the order the conductor passes them; they go one way round,
    by less than a full turn from one to the next. The first line is passed towards -z, the next towards +z, and
    so on; the straight part is ``length`` long, from z = +length / 2 to -length / 2.
    height: how far each end reaches beyond the straight part: one number for all, one per end (len(angles) - 1),
    or a function of the end's width along the circumference (m, > 0) -> height; ends that lie inside one another
    need heights that grow with their width so as not to cross (``clearance`` of the result says by how much they
    miss: the smallest distance between two different pieces' lines).
    head: "smooth" or "round" (``u_turn``); with "round" ends the layer is a serpentine coil.
    lay, outward: as ``CylinderCurve``, for the ends; on the lines the width is along the radius ("strip",
    "edge") or the tape lies on the cylinder ("flat").

    The result has ``angles``, ``clearance`` and ``lines`` (the lengths along the path at which each axial line
    starts), and closes nowhere: it is one conductor from the first line's start to the last line's end."""
    angles = np.asarray(angles, float).reshape(-1)
    steps = np.diff(angles)
    if len(angles) < 2 or not (np.all(steps > 0.0) or np.all(steps < 0.0)) or np.any(np.abs(steps) >= 2.0 * np.pi):
        raise ValueError("uni_layer: at least two azimuths, going one way round, each step less than a full turn")
    if not (radius > 0.0 and length > 0.0):
        raise ValueError("uni_layer: radius > 0 and length > 0")
    widths = radius * np.abs(steps)
    heights = np.array([height(w) for w in widths], float) if callable(height) else np.asarray(height, float) * np.ones(widths.shape if np.ndim(height) == 0 else np.shape(height))
    if heights.shape != widths.shape or not np.all(heights > 0.0):
        raise ValueError("uni_layer: height is one number > 0, one per end, or a function of the end's width")
    pieces, lines, at = [], [], 0.0
    for j in range(len(angles)):
        lines.append(at)
        pieces.append(("straight", float(length)))
        at += float(length)
        if j < len(steps):
            # the end is drawn leaving along +z; joined after a line passed towards -z it is turned over, and with
            # it the side it turns to: so the drawn width has the step's sign after an upward line and the
            # other after a downward one
            sign = np.sign(steps[j]) * (1.0 if j % 2 else -1.0)
            end = CylinderCurve(radius, u_turn(sign * widths[j], heights[j], head), lay=lay, outward=outward)
            pieces.append(end)
            at += end.length
    a0 = angles[0]
    er = np.array([np.cos(a0), np.sin(a0), 0.0])
    width0 = (er if outward else -er) if lay != "flat" else np.cross(er if outward else -er, [0.0, 0.0, -1.0])
    path = Joined(pieces, start=radius * er + [0.0, 0.0, 0.5 * length], direction=(0.0, 0.0, -1.0), across=width0, terminal=terminal)
    path.angles, path.lines = angles, np.array(lines)
    # how near two different pieces' lines come: the ends at one end of the layer lie inside one another
    L = np.linspace(0.0, path.length, 40 * len(pieces) + 1)
    r = path.strip(L)["r"]
    k = np.clip(np.searchsorted(path._L0, L, side="right") - 1, 0, len(pieces) - 1)
    d = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
    d[np.abs(k[:, None] - k[None, :]) < 2] = np.inf  # a piece and its neighbours join
    path.clearance = float(d.min())
    return path


def uni_layer_angles(order, spacings, cut=0.25, null=None, iterations=20):
    """Azimuths (rad) of a uni-layer's lines for the normal multipole ``order``, in the order the conductor passes
    them (for ``uni_layer``), with what they make: (angles, info).

    The start: where a canted line z / pitch = (spacings / 2) sin(order theta) + theta / (2 pi) crosses the plane
    z / pitch = cut, theta running over all turns. Followed along the conductor these crossings alternate in
    direction and go one way round: a uni-layer. spacings: the modulation's full height in pitches, the number
    of lines of one direction per pole (about 2 order spacings lines in all). cut: where the plane lies in a
    pitch, 0 .. 1; it decides which lines there are (their number changes by two where a line appears).
    Every line carries the same current, as the conductor through the plane does whatever its tilt. Frozen in
    one plane the unwanted harmonics do not average out along z as they do in the canted winding: the harmonic m
    is about 4 m J_(m-1)(pi spacings) / (pi spacings) of the main one for a dipole.

    A combined-function layer: ``order`` and ``spacings`` as sequences of the same length, the canted line then
    the sum of the modulations. The first order is the main one. The harmonic of order m at the lines' radius is
    to the main one as m spacings_m is to order spacings (a negative spacings: the opposite sign), since the
    lines' density round the bore is the derivative of the modulation.

    null: the unwanted harmonics up to this order (normal and skew, and the skew part of the wanted ones) are
    then removed by Newton steps on the azimuths, each the smallest change that does it (least squares), and the
    wanted ones are set in the ratio above; at most about as many conditions as there are lines. None: the start
    is returned as it is.

    info: ``signs`` (+1 for a line passed in the direction of the first), ``harmonics`` (complex, orders 1 to
    max(null, 2 largest order) + 4: sum of sign exp(-i m theta), normalised to the main one's size; multiply by
    (reference radius / lines' radius)^(m - order) and 1e4 for units), ``start`` (the same before the Newton
    steps), ``moved`` (rad, the largest change of an azimuth), ``gap`` (rad, the smallest distance between two
    lines round the bore) and ``ratios`` (the wanted harmonics to the main one, as asked for). A gap that the
    conductor's width does not fit asks for fewer lines or a lower ``null``."""
    ns = np.atleast_1d(np.asarray(order)).astype(int)
    Ns = np.atleast_1d(np.asarray(spacings, dtype=float))
    if ns.ndim != 1 or ns.shape != Ns.shape or len(set(ns.tolist())) != len(ns):
        raise ValueError("uni_layer_angles: order and spacings of the same length, every order once")
    if ns.min() < 1 or not abs(Ns[0]) >= 2.0 or not np.all(np.isfinite(Ns)) or not 0.0 <= cut <= 1.0:
        raise ValueError("uni_layer_angles: order >= 1, spacings >= 2 for the main order and 0 <= cut <= 1")
    n = int(ns[0])
    ratios = ns * Ns / (ns[0] * Ns[0])
    F = lambda th: 0.5 * (Ns[:, None] * np.sin(ns[:, None] * np.atleast_1d(th))).sum(axis=0) + np.atleast_1d(th) / (2.0 * np.pi) - cut
    total = float(np.abs(Ns).sum())
    span = 2.0 * np.pi * (0.5 * total + 2.0)  # beyond it the pitch term alone has passed the plane
    th = np.linspace(-span, span, int(4000 * (total + 4) * ns.max()) + 1) + 1e-7  # off any symmetric root
    v = F(th)
    i = np.flatnonzero(v[:-1] * v[1:] < 0.0)
    a, b = th[i], th[i + 1]
    for _ in range(60):  # bisection: the brackets are disjoint and F is smooth
        m = 0.5 * (a + b)
        left = F(a) * F(m) <= 0.0
        a, b = np.where(left, a, m), np.where(left, m, b)
    angles = 0.5 * (a + b)
    signs = np.where(np.arange(len(angles)) % 2 == 0, 1.0, -1.0)
    top = max(int(null or 0), 2 * int(ns.max())) + 4
    orders = np.arange(1, top + 1)

    def harmonics(t):
        C = (signs * np.exp(-1j * orders[:, None] * t)).sum(axis=1)
        return C / abs(C[n - 1])

    start, t = harmonics(angles), angles.copy()
    if null is not None:
        want = np.array([m for m in range(1, int(null) + 1) if m not in ns], dtype=float)
        if 2 * len(want) + 2 * len(ns) - 1 > len(angles):
            raise ValueError(f"uni_layer_angles: {len(angles)} lines cannot meet {2 * len(want) + 2 * len(ns) - 1} conditions on the harmonics")
        for _ in range(int(iterations)):
            E = signs * np.exp(-1j * want[:, None] * t)  # d/dt of each term is -i m times it
            W = signs * np.exp(-1j * ns[:, None] * t)  # the wanted ones: no skew part, and the ratio to the main one
            res = [E.sum(axis=1).real, E.sum(axis=1).imag, W.sum(axis=1).imag, W[1:].sum(axis=1).real - ratios[1:] * W[0].sum().real]
            dW = ns[:, None] * W
            J = [(want[:, None] * E).imag, -(want[:, None] * E).real, -dW.real, dW[1:].imag - ratios[1:, None] * dW[0].imag]
            step, *_ = np.linalg.lstsq(np.vstack(J), -np.concatenate(res), rcond=None)
            t = t + step
            if np.abs(step).max() < 1e-14:
                break
        if not np.all(np.diff(t) > 0.0):
            raise ValueError("uni_layer_angles: the correction put two lines in the wrong order; ask for fewer harmonics or more lines")
    wrapped = np.sort(np.mod(t, 2.0 * np.pi))
    gap = float(np.diff(np.concatenate([wrapped, [wrapped[0] + 2.0 * np.pi]])).min())
    return t, dict(signs=signs, harmonics=harmonics(t), start=start, moved=float(np.abs(t - angles).max()), gap=gap, orders=orders, ratios=ratios)
