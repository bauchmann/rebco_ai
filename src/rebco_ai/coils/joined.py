"""Paths made of paths: pieces joined end to end, a piece run backwards or mirrored, and the cloverleaf coil.

    Joined      open paths one after the other, each moved rigidly so that it starts where and as the one before
                ends (Project-Rat's path group)
    Reversed    a path run from its end to its start, mirrored in a plane if asked
    cloverleaf  one turn of a coil whose ends are lifted out of the winding plane over the aperture on Bezier
                strips: Project-Rat's cloverleaf

A piece is any open path with ``frame(lengths) -> (r, t, b)`` and ``length`` (``Straight``, ``Spline``, ``Route``,
``BezierStrip``, another ``Joined``); one that has ``strip(lengths)`` keeps its generators' skew. The pieces keep
their own shape: joining moves them, it does not bend them, so a joint is as smooth as the two ends are (straight
ends of straight or strip pieces join without a kink).

``cloverleaf`` is adapted from Project-Rat, rat-models, ``PathClover::create_frame`` in ``src/pathclover.cpp``
(Copyright 2022 - 2026 Jeroen van Nugteren, MIT licence, ``THIRD_PARTY.md``): its sequence of pieces, its control
points and its default strengths. Not taken over: the bent long sides (``bending_radius``), the angled bridge
(``bridge_angle``), the planar winding option and the run-out sections, which are plain straight pieces here
because the strip's ends are already straight and flat."""

import numpy as np

from .paths import Route, _across, _Open, _unit
from .strip import BezierStrip, bezier_between

__all__ = ["Joined", "Reversed", "cloverleaf"]


def _stations(path, L):
    """(r, t, b, skew) of an open path at the lengths L."""
    if hasattr(path, "strip"):
        g = path.strip(L)
        return g["r"], g["t"], g["b"], g["skew"]
    r, t, b = path.frame(L)
    return r, t, b, np.zeros(len(r))


class Reversed(_Open):
    """``path`` run from its end to its start. mirror: None, or the normal of a plane through ``point`` in which
    the path is mirrored first (Project-Rat's reflection followed by a reversal).

    The tape keeps the side its normal b x t points to: reversed alone, the width direction is turned over with
    the direction of travel; mirrored and reversed, the width direction is the mirror image and the normal with
    it."""

    def __init__(self, path, mirror=None, point=(0.0, 0.0, 0.0), terminal=None):
        if not hasattr(path, "frame") or getattr(path, "turns", None) != 1:
            raise ValueError("Reversed: an open path that gives its frame at every length")
        self.path, self.length = path, float(path.length)
        self.mirror = None if mirror is None else _unit(np.asarray(mirror, float).reshape(3))
        self.point = np.asarray(point, float).reshape(3)
        self._terminal(terminal)

    def strip(self, L):
        """dict of ``r``, ``t``, ``b`` and ``skew`` at the lengths L (m) from this path's start."""
        L = np.asarray(L, float).reshape(-1)
        r, t, b, skew = _stations(self.path, self.length - L)
        if self.mirror is None:
            return dict(r=r, t=-t, b=-b, skew=skew)
        m = lambda v: v - 2.0 * (v @ self.mirror)[:, None] * self.mirror
        return dict(r=self.point + m(r - self.point), t=-m(t), b=m(b), skew=-skew)

    def frame(self, L):
        g = self.strip(L)
        return g["r"], g["t"], g["b"]

    def _line(self, n_along):
        q = np.linspace(0.0, 1.0, int(n_along) + 1)
        g = self.strip(q * self.length)
        return q, g["r"], g["t"], g["b"], g["skew"]

    def info(self):
        return dict(type="Reversed", of=self.path.info(), mirror=None if self.mirror is None else self.mirror.tolist(), length_m=self.length, terminal_m=self.terminal)


class Joined(_Open):
    """Open paths one after the other. start, direction, across: where the first piece begins, where it goes and
    where the tape's width points there (its part perpendicular to ``direction``); None for all three leaves the
    first piece where it is. pieces: open paths, or ``Route``'s sections for the simple ones, ("straight",
    length), ("hard", radius, angle), ("easy", radius, angle), ("twist", length, angle). Each piece is moved
    rigidly, by a rotation and a shift, so that its own start (position, direction, width) falls on the end of
    the piece before.

    ``closure``: (distance, angle) between the end of the last piece and the start of the first, for a path meant
    to close: metres, and the larger of the angles between the two directions and between the two widths.
    The stations: shared out among the pieces by their lengths, every piece at least one, every joint a station.
    terminal: as ``Straight``. A path of this kind is passed once (turns = 1), also when it closes: it is then
    one turn, cut where it starts."""

    def __init__(self, pieces, start=None, direction=None, across=None, terminal=None):
        if len(pieces) == 0:
            raise ValueError("Joined: no pieces")
        given = [x is not None for x in (start, direction, across)]
        if any(given) and not all(given):
            raise ValueError("Joined: start, direction and across go together (all three or none)")
        self.pieces, self._place, lengths = [], [], []
        frame = None
        if all(given):
            t = _unit(np.asarray(direction, float).reshape(3))
            frame = (np.asarray(start, float).reshape(3), t, _across(t, np.asarray(across, float).reshape(3), "Joined"))
        for piece in pieces:
            if isinstance(piece, tuple) and isinstance(piece[0], str):
                piece = Route((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), [piece])
            if not hasattr(piece, "frame") or getattr(piece, "turns", None) != 1:
                raise ValueError(f"Joined: a piece is an open path that gives its frame at every length, or one of Route's sections, not {piece!r}")
            r0, t0, b0, _ = (v[0] for v in _stations(piece, np.array([0.0])))
            if frame is None:  # the first piece stays where it is
                Q, shift = np.eye(3), np.zeros(3)
            else:
                rs, ts, bs = frame
                Q = np.column_stack([ts, bs, np.cross(bs, ts)]) @ np.column_stack([t0, b0, np.cross(b0, t0)]).T
                shift = rs - Q @ r0
            self.pieces.append(piece)
            self._place.append((Q, shift))
            lengths.append(float(piece.length))
            r1, t1, b1, _ = (v[0] for v in _stations(piece, np.array([piece.length])))
            frame = (Q @ r1 + shift, Q @ t1, Q @ b1)
        self._L0 = np.concatenate([[0.0], np.cumsum(lengths)])
        self.length = float(self._L0[-1])
        self.end, self.end_direction, self.end_across = frame
        g = self.strip(np.array([0.0]))
        self.start = g["r"][0]
        angle = lambda a, c: float(np.arccos(np.clip(a @ c, -1.0, 1.0)))
        self.closure = (float(np.linalg.norm(self.end - self.start)), max(angle(self.end_direction, g["t"][0]), angle(self.end_across, g["b"][0])))
        self._terminal(terminal)

    def strip(self, L):
        """dict of ``r``, ``t``, ``b`` and ``skew`` at the lengths L (m) along the joined path, in any order.
        Beyond the ends the line goes on as the first and the last piece do."""
        L = np.asarray(L, float).reshape(-1)
        k = np.clip(np.searchsorted(self._L0, L, side="right") - 1, 0, len(self.pieces) - 1)
        r, t, b, skew = np.empty((len(L), 3)), np.empty((len(L), 3)), np.empty((len(L), 3)), np.empty(len(L))
        for j, (piece, (Q, shift)) in enumerate(zip(self.pieces, self._place, strict=True)):
            on = k == j
            if on.any():
                rj, tj, bj, skew[on] = _stations(piece, L[on] - self._L0[j])
                r[on], t[on], b[on] = rj @ Q.T + shift, tj @ Q.T, bj @ Q.T
        return dict(r=r, t=t, b=b, skew=skew)

    def frame(self, L):
        g = self.strip(L)
        return g["r"], g["t"], g["b"]

    def _line(self, n_along):
        n, m = int(n_along), len(self.pieces)
        if n < m:
            raise ValueError(f"Joined: n_along = {n} elements for {m} pieces; every piece takes at least one")
        share = np.diff(self._L0) / self.length * (n - m)  # one each, the rest by length, largest remainders first
        ne = 1 + np.floor(share).astype(int)
        ne[np.argsort(-(share - np.floor(share)), kind="stable")[: n - ne.sum()]] += 1
        L = np.concatenate([self._L0[j] + (self._L0[j + 1] - self._L0[j]) * np.arange(ne[j]) / ne[j] for j in range(m)] + [[self.length]])
        g = self.strip(L)
        return L / self.length, g["r"], g["t"], g["b"], g["skew"]

    def info(self):
        return dict(type="Joined", pieces=[p.info() for p in self.pieces], start=self.start.tolist(), end=self.end.tolist(), closure_m=self.closure[0], closure_rad=self.closure[1],
                    length_m=self.length, terminal_m=self.terminal)  # fmt: skip


def cloverleaf(straight, bridge, height, pack=0.0, strength=(0.01295, 0.00518), terminal=None, parts=False):
    """One turn of a cloverleaf coil: two long sides in the plane z = 0, along y, and at each end a bridge across
    the aperture, along x, lifted by ``height`` (m, of either sign, not zero). Each long side goes over into its
    bridge on an "ear", a Bezier strip of sixteen control points that turns by a right angle while it climbs, so
    the tape is bent the easy way and twisted and never bent in its plane.

    straight: the length of a long side between the two bridges' lines (m), on the aperture's side. bridge: the
    distance between the two long sides, on the aperture's side. pack: how far the path lies outside those two
    dimensions (the thickness of the winding between the aperture and this turn). strength: (s1, s3), the two
    lengths that scale an ear's control points. Seen from either of its ends the ear's points are at
    (u, v) = (0, 0), (s1, 0), (2 s1, 0), (3 s1, 0), (4 s1, s3), (5 s1, 2 s3), (6 s1, 4 s3), (6 s1, 10 s3) along
    the end's direction and normal (Project-Rat's rule and default strengths): four on the end's line and all
    eight in its plane, so curvature, torsion and skew vanish where the ear meets a straight piece.

    The turn starts in the middle of the long side at x = bridge / 2 + pack, goes along +y, and its width (the
    tape's) is along z there: the tape stands on edge in the winding plane, its normal towards the aperture.
    Returns a ``Joined`` path that closes (``closure``); with ``parts=True`` also the ear, a ``BezierStrip`` in
    its own coordinates. The two straight parts next to an ear are bridge / 2 and straight / 2 long, so both have
    to be positive: the ears take no length from them (their own extent is beyond the corner)."""
    s1, s3 = (float(x) for x in strength)
    if not (straight > 0.0 and bridge > 0.0 and pack >= 0.0 and s1 > 0.0 and s3 > 0.0):
        raise ValueError("cloverleaf: straight > 0, bridge > 0, pack >= 0 and two strengths > 0")
    if height == 0.0:
        raise ValueError("cloverleaf: height is not zero (the bridge would lie in the long sides' plane and cross them)")
    ex, ey, ez = np.eye(3)
    uv = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 1], [5, 2], [6, 4], [6, 10]], float) * [s1, s3]
    # the ear in its own coordinates: it leaves along y from (pack, 0, 0) with its normal along x and arrives along -x
    # at (0, pack, height) with its normal along y; the tape's width b = normal x direction is z at both ends
    ear = BezierStrip(bezier_between((pack * ex, ey, ex), (pack * ey + height * ez, -ex, ey), uv, uv), across=ez)
    back = Reversed(ear, mirror=ex)  # Rat's reflection in the yz plane and reversal: from the bridge down to a long side
    half_side, half_bridge = ("straight", 0.5 * straight), ("straight", 0.5 * bridge)
    pieces = [half_side, ear, half_bridge, half_bridge, back, half_side, half_side, ear, half_bridge, half_bridge, back, half_side]
    turn = Joined(pieces, start=(0.5 * bridge + pack, 0.0, 0.0), direction=ey, across=ez, terminal=terminal)
    return (turn, ear) if parts else turn
