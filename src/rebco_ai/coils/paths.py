"""Further paths of a ``coils.Winding``: where a tape goes that is not wound as a pancake.

    Straight          a straight cable from one point to another
    Spline            a cable on a Bezier spline, the tape's orientation carried along without twist
    Route             straight pieces, bends the hard way, bends the easy way and twists, one after the other
    FlaredRacetrack   a racetrack whose ends are bent out of the winding plane
    CantedCosTheta    one layer of a canted winding on a cylinder

NONE OF THESE DEFINITIONS IS TAKEN FROM ROXIE, except ``Route``'s (below). The owner asks that the 3D windings follow ROXIE's own geometry.
Where ROXIE has a definition of its own (racetrack and flared ends, the cable's orientation along a path in space)
the choices below are marked "not ROXIE's, to be confirmed". The end of a cos-theta coil IS ROXIE's: it is
``coils.cos_theta``, not here.

The first, the second and the last are a centre line with a frame: at every station the position r, the unit
tangent t and the unit vector b ACROSS the tape (along its width), b perpendicular to t. The sheet is
r + w b, -height / 2 <= w <= height / 2: the path is the middle of the tape (a ``Pancake``'s z0 is its lower edge).
The sheet's normal is b x t, and a tape of a cable of several lies ``offset`` along t x b, the side the normal
does not point to (as on a pancake wound counter-clockwise, whose normal points inwards).

What a ``Winding`` asks of a path: ``sheet()``, ``pitch``, ``turns``, ``info()``, ``section()``, and two things
that the pancakes answer by default: ``wraps`` (does a turn lie against the next, so that the winding's
``contact`` has faces: False here except on the flared racetrack) and ``terminal_turns`` (how much of the turn
coordinate lies under a terminal at each end: 1, a whole turn, on a pancake). An open path has turns = 1, its turn
coordinate the share of its length, the "inner" end its start. ``Straight`` and ``Spline`` answer one thing more,
``frame(lengths) -> (r, t, b)`` at any lengths along their line: what a cable whose tapes change places is laid
along (``coils.cable_path``). ``Route`` answers it too.

``Route``'s bends and its twist are the motions of ROXIE's block types "hardway bend", "softway bend" and "twist"
with a circular bend: a rigid turn of the cable's section about a fixed axis, or about the cable's own line. They
are tested against those closed forms. ROXIE's elliptic bend (two half axes) and its twist about a corner of the
block are not built."""

from itertools import pairwise
from math import comb

import numpy as np

from ..em3d.mesh import rect_mesh
from .winding import Racetrack
from .windings import racetrack_winding

__all__ = ["CantedCosTheta", "FlaredRacetrack", "Route", "Spline", "Straight"]


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _across(t, ref, what):
    """ref made perpendicular to the unit tangent(s) t and of unit length."""
    b = ref - np.sum(ref * t, axis=-1, keepdims=True) * t
    if np.any(np.linalg.norm(b, axis=-1) < 1e-9 * np.linalg.norm(ref, axis=-1)):
        raise ValueError(f"{what}: across is along the path, so it does not say where the tape's width points")
    return _unit(b)


class _Curve:
    """A path that is a centre line with a frame. A subclass gives ``_line(n_along)`` -> (q, r, t, b): the turn
    coordinate of the stations along the tape, and there the position, the unit tangent and the unit vector
    across the tape. It may give a fifth array, the skew: the mesh lines across the tape then run along b + skew t
    (the generators of a developable strip, ``coils.strip``), the point at w across still w from the line."""

    wraps = False  # no turn lies against the next: a winding's turn-to-turn contact has no faces here

    def sheet(self, height, n_along, n_across, region=None, cells="tri", offset=0.0):
        """(mesh, info) of the tape's mid-surface: n_along elements along the path (per turn where it has turns),
        n_across over the tape's width, which is ``height``. region: a function of the turn coordinate of each
        cell and of its place across the tape (0 .. 1) -> region number. cells: "tri" or "quad" (``rect_mesh``).
        offset: the sheet this far (m) from the path's line along t x b, with the same stations: one tape of a
        cable of several. info: the turn coordinate of every node (``s``) and triangle (``s_tri``), the length
        along the path's line at every triangle (``length_tri``, m) and in all (``length``)."""
        q, r, t, b, *skew = self._line(n_along)
        w = np.linspace(-0.5 * height, 0.5 * height, n_across + 1)
        out, nx = np.cross(t, b), n_across + 1
        gen = b + skew[0][:, None] * t if skew else b  # the mesh line across the tape, per unit of w

        def place(pq):  # ``rect_mesh`` numbers its nodes j * nx + i, j along and i across
            j = np.repeat(np.arange(len(q)), nx)
            return r[j] + offset * out[j] + pq[:, :1] * gen[j]

        reg = None
        if region is not None:
            sc, uc = 0.5 * (q[:-1] + q[1:]), (0.5 * (w[:-1] + w[1:]) + 0.5 * height) / height
            reg = np.array([[int(region(s_, u_)) for u_ in uc] for s_ in sc])
        mesh = rect_mesh(w, q, transform=place, region=reg, cells=cells)
        centre = lambda v: np.concatenate([v, v[mesh.tied_corners].mean(axis=1)])  # a quad's centre node: its corners' mean
        L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))])
        s, Ln = centre(np.repeat(q, nx)), centre(np.repeat(L, nx))
        return mesh, dict(s=s, s_tri=s[mesh.t].mean(axis=1), length_tri=Ln[mesh.t].mean(axis=1), length=float(L[-1]), pitch=self.pitch, turns=self.turns, height=height,
                          elements_along=len(q) - 1)  # fmt: skip

    def bending(self, n_along=400):
        """How the tape is bent along the path, from ``n_along`` elements (per turn): dict of ``length`` (m, at the
        middle of every element), ``easy`` (1/m: the curvature about the tape's width, which a tape takes),
        ``hard`` (1/m: the curvature in the tape's own plane, about its normal, which it does not) and ``twist``
        (rad/m about the path). Signs: easy > 0 where the path turns towards the sheet's normal n = b x t, hard > 0
        where it turns towards the width b, twist > 0 where the width turns right-handed about the direction
        (towards t x b). By differences of the frame between stations, so to second order in their distance."""
        _, r, t, b, *_ = self._line(n_along)
        n = np.cross(b, t)
        ds = np.linalg.norm(np.diff(r, axis=0), axis=1)[:, None]
        k, bm, nm = np.diff(t, axis=0) / ds, 0.5 * (b[:-1] + b[1:]), 0.5 * (n[:-1] + n[1:])
        L = np.concatenate([[0.0], np.cumsum(ds[:, 0])])
        return dict(length=0.5 * (L[:-1] + L[1:]), easy=np.sum(k * nm, axis=1), hard=np.sum(k * bm, axis=1), twist=-np.sum(np.diff(b, axis=0) / ds * nm, axis=1))

    def section(self, height, group, thickness=None):
        raise NotImplementedError(f"a {type(self).__name__} has no cross-section: it defines no plane in which its turns are lines side by side")


class _Open(_Curve):
    """A path from a start to an end, passed once: turns = 1, the turn coordinate the share of the length."""

    turns, pitch = 1, np.inf  # no next turn: a cable of any number of tapes fits

    def _terminal(self, terminal):
        self.terminal = 0.1 * self.length if terminal is None else float(terminal)
        if not 0.0 < self.terminal <= 0.5 * self.length:
            raise ValueError(f"{type(self).__name__}: terminal is the length under an electrode at each end, between 0 and half of the path's {self.length:g} m")
        self.terminal_turns = self.terminal / self.length


class Straight(_Open):
    """A straight cable from ``start`` to ``end`` (m, three numbers each). across: where the tape's width points;
    its part perpendicular to the cable is taken. terminal: the length (m) at each end that lies under a
    winding's terminal there, "inner" (or "start") the start and "outer" (or "end") the end; default a tenth of
    the length."""

    def __init__(self, start, end, across=(0.0, 0.0, 1.0), terminal=None):
        self.start, self.end = np.asarray(start, float).reshape(3), np.asarray(end, float).reshape(3)
        self.length = float(np.linalg.norm(self.end - self.start))
        if not self.length > 0.0:
            raise ValueError("Straight: start and end are one point")
        self.t = (self.end - self.start) / self.length
        self.b = _across(self.t, np.asarray(across, float).reshape(3), "Straight")
        self._terminal(terminal)

    def _line(self, n_along):
        q = np.linspace(0.0, 1.0, int(n_along) + 1)
        return q, self.start + q[:, None] * (self.end - self.start), np.tile(self.t, (len(q), 1)), np.tile(self.b, (len(q), 1))

    def frame(self, L):
        """(r, t, b) at the lengths L (m) along the cable: position, unit tangent, unit vector across the tape.
        Beyond the ends the line goes straight on."""
        L = np.asarray(L, float).reshape(-1)
        return self.start + L[:, None] * self.t, np.tile(self.t, (len(L), 1)), np.tile(self.b, (len(L), 1))

    def info(self):
        return dict(type="Straight", start=self.start.tolist(), end=self.end.tolist(), across=self.b.tolist(), length_m=self.length, terminal_m=self.terminal)


class Spline(_Open):
    """A cable on a Bezier spline. points: the control points of one Bezier curve, (n, 3) for the degree n - 1 (two
    points a line, four a cubic), or a list of such arrays, the segments of a spline: each starts where the one
    before ends, and with the same direction (a tape has no kink; refused otherwise). The stations lie at equal
    distances along the curve.

    The tape's orientation (not ROXIE's, to be confirmed). across: where the tape's width points at the START; its
    part perpendicular to the curve is taken, and from there it is carried along the curve WITHOUT TWIST (parallel
    transport, the rotation-minimising frame: the tape turns only as the curve's bending makes it). On a plane
    curve with ``across`` out of the plane the width stays out of the plane and the tape bends the easy way only.
    On a curve in space this rule costs bending in the tape's own plane; ``bending()`` says how much. The other
    rule a tape may want, the width along the curve's binormal (no hard-way bending, but twist, and undefined
    where the curve is straight), is not built: give it as a function, across(u) -> (len(u), 3) for the shares u
    of the length, whose part perpendicular to the curve is taken at every station.
    terminal: as ``Straight``."""

    _FINE = 1024  # intervals per segment of the table of length against parameter, and at least so many steps of the transport

    def __init__(self, points, across=(0.0, 0.0, 1.0), terminal=None):
        segs = [np.asarray(points, float)] if np.ndim(points[0][0]) == 0 else [np.asarray(p, float) for p in points]
        if any(p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 for p in segs):
            raise ValueError("Spline: a segment is its Bezier control points, (n, 3) with n >= 2")
        self.segments, self.across = segs, across if callable(across) else np.asarray(across, float).reshape(3)
        # length against parameter, segment by segment: 4-point Gauss on each of _FINE intervals of the speed
        g, wg = np.polynomial.legendre.leggauss(4)
        u = np.linspace(0.0, 1.0, self._FINE + 1)
        ug = (u[:-1, None] + 0.5 * (g + 1.0) * (u[1] - u[0])).ravel()
        self._len = []
        for p in segs:
            v = self._speed(p, ug).reshape(-1, 4)
            self._len.append(np.concatenate([[0.0], np.cumsum(v @ wg * 0.5 * (u[1] - u[0]))]))
        self._u, self._L0 = u, np.concatenate([[0.0], np.cumsum([L[-1] for L in self._len])])
        self.length = float(self._L0[-1])
        if not self.length > 0.0:
            raise ValueError("Spline: the control points are one point")
        for a, c in pairwise(segs):
            ta, tc = _unit(self._bezier(a, np.array([1.0]), 1))[0], _unit(self._bezier(c, np.array([0.0]), 1))[0]
            if np.linalg.norm(a[-1] - c[0]) > 1e-9 * self.length or np.linalg.norm(ta - tc) > 1e-6:
                raise ValueError("Spline: a segment starts where the one before ends, and in its direction (the last two control points of one and the first two of the next on a line)")
        self._terminal(terminal)

    def _speed(self, p, u):
        """|d position / d parameter| of the segment with the control points p: what the lengths are measured with."""
        return np.linalg.norm(self._bezier(p, u, 1), axis=1)

    @staticmethod
    def _bezier(p, u, d=0):
        """The Bezier curve of the control points p at the parameters u (d = 0), or its d-th derivative by u."""
        for _ in range(d):
            if len(p) == 1:
                return np.zeros((len(u), p.shape[1]))
            p = (len(p) - 1) * np.diff(p, axis=0)
        n = len(p) - 1
        B = np.stack([comb(n, k) * u**k * (1.0 - u) ** (n - k) for k in range(n + 1)], axis=1)
        return B @ p

    def _param(self, L):
        """(segment, parameter in it) at the lengths L along the spline."""
        k = np.clip(np.searchsorted(self._L0, L, side="right") - 1, 0, len(self.segments) - 1)
        u = np.empty(len(L))
        for j, p in enumerate(self.segments):
            on = k == j
            if on.any():
                uj = np.interp(L[on] - self._L0[j], self._len[j], self._u)
                for _ in range(2):  # Newton on the table's interpolation: the distances equal to the table's second order
                    S = np.interp(uj, self._u, self._len[j])
                    v = np.linalg.norm(self._bezier(p, uj, 1), axis=1)
                    uj = np.clip(uj - (S - (L[on] - self._L0[j])) / np.where(v > 0.0, v, 1.0), 0.0, 1.0)
                u[on] = uj
        return k, u

    def _derivative(self, k, u, d):
        """The d-th derivative by the segment's parameter at (segment, parameter)."""
        out = np.empty((len(u), 3))
        for j, p in enumerate(self.segments):
            on = k == j
            if on.any():
                out[on] = self._bezier(p, u[on], d)
        return out

    def _at(self, L):
        """Position and unit tangent at the lengths L along the spline."""
        k, u = self._param(L)
        return self._derivative(k, u, 0), _unit(self._derivative(k, u, 1))

    def _line(self, n_along):
        n = int(n_along)
        sub = max(1, -(-self._FINE // n))  # the transport steps finer than the stations: the frame does not depend on the mesh
        L = np.linspace(0.0, self.length, n * sub + 1)
        r, t = self._at(L)
        b = self._oriented(L, r, t)
        return np.linspace(0.0, 1.0, n + 1), r[::sub], t[::sub], b[::sub]

    def _oriented(self, L, r, t):
        """The unit vector across the tape at the stations L (increasing, from 0) with positions r and tangents t."""
        if callable(self.across):
            return _across(t, np.asarray(self.across(L / self.length), float).reshape(len(L), 3), "Spline")
        b = np.empty_like(t)
        b[0] = _across(t[0], self.across, "Spline")
        for i in range(len(L) - 1):  # double reflection (Wang, Juettler, Zheng, Liu 2008): fourth order in the step
            v1 = r[i + 1] - r[i]
            bl = b[i] - 2.0 * (v1 @ b[i]) / (v1 @ v1) * v1
            tl = t[i] - 2.0 * (v1 @ t[i]) / (v1 @ v1) * v1
            v2 = t[i + 1] - tl
            c2 = v2 @ v2
            b[i + 1] = bl - 2.0 * (v2 @ bl) / c2 * v2 if c2 > 0.0 else bl
        return _across(t, b, "Spline")  # round-off only

    def frame(self, L):
        """(r, t, b) at the lengths L (m) along the spline, in any order: position, unit tangent and the unit
        vector across the tape, transported from the start over those lengths and ``_FINE`` equal steps per
        segment between them. Beyond the ends the line goes straight on with the end's frame."""
        L = np.asarray(L, float).reshape(-1)
        on = np.clip(L, 0.0, self.length)
        grid = np.union1d(np.linspace(0.0, self.length, self._FINE * len(self.segments) + 1), on)
        grid = grid[np.concatenate([[True], np.diff(grid) > 1e-12 * self.length])]  # a length that is a step's end to round-off is that step's end
        r, t = self._at(grid)
        b = self._oriented(grid, r, t)
        k = np.clip(np.searchsorted(grid, on), 1, len(grid) - 1)
        k = np.where(on - grid[k - 1] < grid[k] - on, k - 1, k)
        return r[k] + (L - grid[k])[:, None] * t[k], t[k], b[k]

    def info(self):
        return dict(type="Spline", segments=[p.tolist() for p in self.segments], across="a function" if callable(self.across) else self.across.tolist(), orientation="given" if callable(self.across) else "transported without twist",
                    length_m=self.length, terminal_m=self.terminal)  # fmt: skip


class Route(_Open):
    """A cable that goes straight, bends and twists, piece after piece: a layer jump, a lead, an interconnect.

    start: where the cable's line begins (m). direction: where it goes from there. across: where the tape's (or the
    cable's) width points at the start; its part perpendicular to ``direction`` is taken. sections: the pieces in
    their order, each starting where and as the one before ends:

        ("straight", length)       straight on, the section unchanged
        ("hard", radius, angle)    a circular bend IN the plane of the wide face, about the sheet's normal n = b x t.
                                   Positive angle: the cable turns towards its width b (and b turns back, to -t)
        ("easy", radius, angle)    a circular bend about the width b, which stays. Positive angle: the cable turns
                                   towards the normal n
        ("twist", length, angle)   straight on while the section turns about the cable's line, evenly with the
                                   length. Positive angle: right-handed about the direction (b turns towards t x b)

    Lengths and radii in m (radius of the cable's line, > 0), angles in rad, of either sign, not zero. A tape
    takes an easy bend and a twist; a hard bend strains it over its width by width / (2 radius), and
    ``bending()`` reports each. A cable of several tapes lies beside the line (``sheet(offset=)``) and is carried
    rigidly: in an easy bend its tapes are concentric arcs, in a hard bend they are equal arcs side by side, in a
    twist they wind about the line.

    The stations: the elements along are shared out among the pieces by their lengths, every piece at least one,
    and every joint of two pieces is a station (so ``n_along`` >= the number of pieces). terminal: as
    ``Straight``."""

    _KINDS = (("straight", 2), ("hard", 3), ("easy", 3), ("twist", 3))  # the kinds of piece and how many entries each takes

    def __init__(self, start, direction, across, sections, terminal=None):
        r = np.asarray(start, float).reshape(3)
        d = np.asarray(direction, float).reshape(3)
        if not np.linalg.norm(d) > 0.0:
            raise ValueError("Route: direction is where the cable goes from start, not zero")
        t = _unit(d)
        b = _across(t, np.asarray(across, float).reshape(3), "Route")
        self.start, self.sections, self._pieces, lengths = r.copy(), [], [], []
        if len(sections) == 0:
            raise ValueError("Route: no sections")
        for sec in sections:
            kind = sec[0] if len(sec) else None
            if len(sec) != dict(self._KINDS).get(kind):
                raise ValueError(f"Route: a section is ('straight', length), ('hard', radius, angle), ('easy', radius, angle) or ('twist', length, angle), not {sec!r}")
            a, ang = float(sec[1]), float(sec[2]) if len(sec) == 3 else 0.0
            if not a > 0.0 or (len(sec) == 3 and ang == 0.0):
                raise ValueError(f"Route: lengths and radii are > 0 and angles are not zero, in {sec!r}")
            L = a * abs(ang) if kind in ("hard", "easy") else a
            self._pieces.append((kind, a, ang, L, r, t, b))
            self.sections.append((kind, a) if kind == "straight" else (kind, a, ang))
            lengths.append(L)
            (r,), (t,), (b,) = self._piece(self._pieces[-1], np.array([L]))
        self._L0 = np.concatenate([[0.0], np.cumsum(lengths)])
        self.length = float(self._L0[-1])
        self.end, self.end_direction, self.end_across = r, t, b
        self._terminal(terminal)

    @staticmethod
    def _piece(piece, s):
        """(r, t, b) at the lengths s from the start of one piece."""
        kind, a, ang, L, r0, t0, b0 = piece
        s = np.asarray(s, float)[:, None]
        if kind == "straight":
            return r0 + s * t0, np.tile(t0, (len(s), 1)), np.tile(b0, (len(s), 1))
        if kind == "twist":
            th = ang * s / L
            return r0 + s * t0, np.tile(t0, (len(s), 1)), np.cos(th) * b0 + np.sin(th) * np.cross(t0, b0)
        side = b0 if kind == "hard" else np.cross(b0, t0)  # the cable turns towards this, by the angle's sign
        side, ph = np.sign(ang) * side, s / a
        r = r0 + a * (np.sin(ph) * t0 + (1.0 - np.cos(ph)) * side)
        t = np.cos(ph) * t0 + np.sin(ph) * side
        b = np.sign(ang) * (np.cos(ph) * side - np.sin(ph) * t0) if kind == "hard" else np.tile(b0, (len(s), 1))
        return r, t, b

    def frame(self, L):
        """(r, t, b) at the lengths L (m) along the cable's line, in any order: position, unit tangent, unit vector
        across. Closed forms, piece by piece. Beyond the ends the line goes straight on with the end's frame."""
        L = np.asarray(L, float).reshape(-1)
        k = np.clip(np.searchsorted(self._L0, L, side="right") - 1, 0, len(self._pieces) - 1)
        r, t, b = np.empty((len(L), 3)), np.empty((len(L), 3)), np.empty((len(L), 3))
        for j, piece in enumerate(self._pieces):
            on = k == j
            if on.any():
                s = L[on] - self._L0[j]
                r[on], t[on], b[on] = self._piece(piece, np.clip(s, 0.0, piece[3]))
                r[on] += (s - np.clip(s, 0.0, piece[3]))[:, None] * t[on]
        return r, t, b

    def _line(self, n_along):
        n, m = int(n_along), len(self._pieces)
        if n < m:
            raise ValueError(f"Route: n_along = {n} elements for {m} sections; every section takes at least one")
        share = np.diff(self._L0) / self.length * (n - m)  # one each, the rest by length, largest remainders first
        ne = 1 + np.floor(share).astype(int)
        ne[np.argsort(-(share - np.floor(share)), kind="stable")[: n - ne.sum()]] += 1
        L = np.concatenate([self._L0[j] + (self._L0[j + 1] - self._L0[j]) * np.arange(ne[j]) / ne[j] for j in range(m)] + [[self.length]])
        return (L / self.length, *self.frame(L))

    def info(self):
        return dict(type="Route", start=self.start.tolist(), direction=self._pieces[0][5].tolist(), across=self._pieces[0][6].tolist(), sections=[list(sec) for sec in self.sections],
                    end=self.end.tolist(), length_m=self.length, terminal_m=self.terminal)  # fmt: skip


class CantedCosTheta(_Curve):
    """One layer of a canted winding (CCT) on a cylinder of ``radius`` about z: with the winding angle phi from 0 to
    2 pi turns and the azimuth theta = theta0 +- phi (ccw: +),

        r(phi) = (radius cos theta, radius sin theta, z0 + radius / (order tan(tilt)) sin(order theta) + pitch phi / (2 pi)).

    pitch: the advance along z per turn. tilt: the angle (rad) between the turns and the axis at the modulation's
    zero crossings, 0 < |tilt| < pi / 2; pi / 2 would be a solenoid. order: 1 a dipole, 2 a quadrupole. Far from
    its ends a layer of many turns makes inside itself the transverse multipole of the axial sheet current
    (I / (pitch tan(tilt))) cos(order theta), for order 1 the field (0, -mu0 I / (2 pitch tan(tilt)), 0) at
    theta0 = 0, and the solenoid field mu0 I / pitch along z (both for ccw, the current towards growing phi). The
    second layer of a pair has the other sign of ``tilt`` and of ``ccw``: the transverse fields add and the
    solenoid fields cancel.

    lay: how the tape lies (not ROXIE's, to be confirmed). "edge": its width along the radius, as a conductor in
    the groove of a former; the path is at the middle of the width. "flat": the tape lies on the cylinder, its
    normal along the radius (inwards). Either way a tape on this path is bent in its own plane (``bending()``: on
    edge by radius / (radius^2 + (dz / dphi)^2) everywhere); the path says where the tape is, not that a tape can
    be wound so.
    n_along of ``sheet`` is per turn, equal in phi. terminal: the share of a turn at each end under a winding's
    terminal. The turns do not lie against each other (ribs are between them, and their distance changes round the
    turn): a winding's turn-to-turn ``contact`` is refused."""

    def __init__(self, radius, pitch, turns, tilt, order=1, z0=0.0, ccw=True, theta0=0.0, lay="edge", terminal=1.0):
        self.radius, self.pitch, self.turns, self.tilt, self.order = float(radius), float(pitch), turns, float(tilt), int(order)
        self.z0, self.ccw, self.theta0, self.lay, self.terminal_turns = float(z0), bool(ccw), float(theta0), lay, float(terminal)
        if not (0.0 < abs(self.tilt) < 0.5 * np.pi and self.order >= 1 and self.radius > 0.0 and self.pitch > 0.0):
            raise ValueError("CantedCosTheta: radius > 0, pitch > 0, 0 < |tilt| < pi / 2 (rad) and order >= 1")
        if lay not in ("edge", "flat"):
            raise ValueError('CantedCosTheta: lay is "edge" (the width along the radius) or "flat" (the tape on the cylinder)')
        if not 0.0 < self.terminal_turns <= 0.5 * turns:
            raise ValueError("CantedCosTheta: terminal is the share of a turn under an electrode at each end, at most half the turns")
        self.amplitude = self.radius / (self.order * np.tan(self.tilt))

    def centre_line(self, phi):
        """Position (m) and derivative by phi of the path at the winding angles phi."""
        phi = np.asarray(phi, float)
        sgn, n, R = (1.0 if self.ccw else -1.0), self.order, self.radius
        th = self.theta0 + sgn * phi
        r = np.column_stack([R * np.cos(th), R * np.sin(th), self.z0 + self.amplitude * np.sin(n * th) + self.pitch * phi / (2.0 * np.pi)])
        d = np.column_stack([-sgn * R * np.sin(th), sgn * R * np.cos(th), sgn * n * self.amplitude * np.cos(n * th) + self.pitch / (2.0 * np.pi)])
        return r, d

    def _line(self, n_along):
        q = np.linspace(0.0, self.turns, round(self.turns * int(n_along)) + 1)
        r, d = self.centre_line(2.0 * np.pi * q)
        t = _unit(d)
        er = np.column_stack([r[:, 0], r[:, 1], np.zeros(len(q))]) / self.radius
        return q, r, t, er if self.lay == "edge" else np.cross(er, t)

    def info(self):
        return dict(type="CantedCosTheta", radius=self.radius, pitch=self.pitch, turns=self.turns, tilt_rad=self.tilt, order=self.order, z0=self.z0, ccw=self.ccw, theta0=self.theta0, lay=self.lay)


class FlaredRacetrack(Racetrack):
    """A racetrack whose ends are bent out of the winding plane, so that they clear what lies along the straights.

    The definition (not ROXIE's, to be confirmed): the flat racetrack of ``Racetrack`` (straights along x, the
    tape's width along z), with each straight continued at both ends by the developed length of a bend, and the
    whole bent about the y axis beyond x = +- straight / 2: first a circular arc of radius ``r_flare`` through the
    angle ``flare`` (rad; positive towards +z), then ``ramp`` (m) straight on at that angle, then the half circle of
    the end, which lies in the plane tilted by ``flare``. Between -straight / 2 and straight / 2 nothing changes.
    The bend is in the plane of the tape (about the tape's normal, the hard way: what the flared ends of block
    coils are for a flat cable on edge), with r_flare the radius of the tape's middle line, on which lengths are
    kept; every turn has the same shape in x and z, so a turn lies one pitch from the next all the way round, as
    on the flat racetrack.
    flare: one angle for both ends, or (the end at +x, the end at -x). flare = 0 is ``Racetrack``.
    n_along = (elements per half circle, elements per straight with its two bends and ramps, equally spaced:
    refine= of ``racetrack_winding`` puts more on the bends)."""

    wraps = True

    def __init__(self, r_in, straight, pitch, turns, flare, r_flare, ramp=0.0, z0=0.0, ccw=True):
        super().__init__(r_in, straight, pitch, turns, z0=z0, ccw=ccw)
        self.flare = tuple(float(a) for a in np.broadcast_to(np.asarray(flare, float), (2,)))
        self.r_flare, self.ramp = float(r_flare), float(ramp)
        if not (self.r_flare > 0.0 and self.ramp >= 0.0 and max(abs(a) for a in self.flare) < np.pi):
            raise ValueError("FlaredRacetrack: r_flare > 0, ramp >= 0 and |flare| < pi (rad)")
        self.added = tuple(self.r_flare * abs(a) + (self.ramp if a != 0.0 else 0.0) for a in self.flare)  # what each end adds to a straight
        self.developed = self.straight + sum(self.added)

    def _bend(self, height):
        Ls, R, zc, shift = self.straight, self.r_flare, self.z0 + 0.5 * height, 0.5 * (self.added[0] - self.added[1])

        def bend(p):
            x, zeta = p[:, 0] + shift, p[:, 2] - zc
            a = np.where(x >= 0.0, self.flare[0], self.flare[1])
            sg, al = np.sign(a), np.abs(a)
            xi = np.abs(x) - 0.5 * Ls
            th = np.clip(xi / R, 0.0, al)  # the angle turned so far
            on = np.maximum(xi - R * al, 0.0)  # the length beyond the arc
            rad = R - sg * zeta
            X = np.sign(x) * (0.5 * Ls + np.minimum(xi, 0.0) + rad * np.sin(th) + on * np.cos(al))
            Z = zc + sg * (R - rad * np.cos(th)) + np.where(sg == 0.0, zeta, 0.0) + on * sg * np.sin(al)
            return np.column_stack([X, p[:, 1], Z])

        return bend

    def sheet(self, height, n_along, n_across, **kw):
        """As ``Racetrack.sheet``; the lengths and the turn coordinate are those of the tape's middle line."""
        if not any(self.flare):
            return super().sheet(height, n_along, n_across, **kw)
        if not self.r_flare > 0.5 * height:
            raise ValueError(f"FlaredRacetrack: r_flare = {self.r_flare:g} m is the radius of the tape's middle line and has to exceed half its width, {0.5 * height:g} m")
        n_arc, n_straight = n_along
        mesh, info = racetrack_winding(self.r_in, self.developed, self.pitch, self.turns, height, n_arc, n_straight, n_across, z0=self.z0, ccw=self.ccw, bend=self._bend(height), **kw)
        return mesh, dict(info, straight=self.straight, developed=self.developed)

    def section(self, height, group, thickness=None):
        """As ``Racetrack.section``: the plane through the middle of the straights, where the flare changes nothing
        but the turns' lengths, 2 (straight + the bends and ramps) + 2 pi rho."""
        turns, metric, symmetry, lengths = super().section(height, group, thickness)
        return turns, metric, symmetry, [v + 2.0 * sum(self.added) for v in lengths]

    def info(self):
        return dict(super().info(), type="FlaredRacetrack", flare_rad=list(self.flare), r_flare=self.r_flare, ramp=self.ramp)
