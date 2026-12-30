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
of the lines' positions (``coils.line_harmonics``); finding positions that give a pure multipole is the paper's
optimisation and is not done here."""

import numpy as np

from .joined import Joined
from .paths import Spline, _across
from .strip import strip_frame

__all__ = ["CylinderCurve", "u_turn", "uni_layer"]


class CylinderCurve(Spline):
    """A Bezier spline drawn in the developed surface of a cylinder of ``radius`` about z and wrapped onto it.

    points: (n, 2) control points (u, z) of one Bezier curve, u the length along the circumference (the azimuth is
    u / radius) and z along the axis, or a list of such segments, each starting where and in the direction the one
    before ends.
    lay: "strip" (the developable strip of the wrapped curve: no bending in the conductor's plane; its width is
    along the radius where the drawn curve is straight along z), "edge" (the width along the radius everywhere)
    or "flat" (the tape on the cylinder, its normal along the radius).
    outward: whether the width (or, flat, the normal) points away from the axis rather than towards it.
    terminal: as ``Straight``.

    ``frame(L)``, ``strip(L)`` and ``regression(width)`` as ``coils.BezierStrip``; ``azimuth(L)`` and ``height(L)``
    are the drawn curve's u / radius and z at the lengths L."""

    def __init__(self, radius, points, lay="strip", outward=True, terminal=None, min_ruling_angle=0.035):
        self.radius, self.lay, self.outward = float(radius), lay, bool(outward)
        if not self.radius > 0.0:
            raise ValueError("CylinderCurve: radius > 0")
        if lay not in ("strip", "edge", "flat"):
            raise ValueError('CylinderCurve: lay is "strip", "edge" or "flat"')
        pts = np.asarray(points, float) if np.ndim(points[0][0]) == 0 else None
        segs = [pts] if pts is not None else [np.asarray(p, float) for p in points]
        if any(p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 for p in segs):
            raise ValueError("CylinderCurve: a segment is its control points (u, z) in the developed surface, (n, 2) with n >= 2")
        super().__init__([np.column_stack([p, np.zeros(len(p))]) for p in segs], across=(0.0, 0.0, 1.0), terminal=terminal)
        self.min_ruling_angle = float(min_ruling_angle)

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
        u1, u2, u3 = c1[:, 0], c2[:, 0], c3[:, 0]
        r = np.column_stack([R * co, R * si, c[:, 1]])
        V = np.column_stack([-si * u1, co * u1, c1[:, 1]])
        A = np.column_stack([-co * u1**2 / R - si * u2, -si * u1**2 / R + co * u2, c2[:, 1]])
        J = np.column_stack([si * u1**3 / R**2 - 3.0 * co * u1 * u2 / R - si * u3, -co * u1**3 / R**2 - 3.0 * si * u1 * u2 / R + co * u3, c3[:, 1]])
        radial = np.column_stack([co, si, np.zeros(len(th))]) * (1.0 if self.outward else -1.0)
        g = strip_frame(V, A, J, like=radial[0], min_ruling_angle=self.min_ruling_angle)
        if not g["defined"].any():  # a straight line along the axis: the width along the radius
            g["b"] = radial
        if self.lay != "strip":
            g["b"] = _across(g["t"], radial, "CylinderCurve") if self.lay == "edge" else np.cross(_across(g["t"], radial, "CylinderCurve"), g["t"])
            g["skew"] = np.zeros(len(th))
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
        return dict(type="CylinderCurve", radius=self.radius, lay=self.lay, outward=self.outward, segments=[p[:, :2].tolist() for p in self.segments], length_m=self.length, terminal_m=self.terminal)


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
