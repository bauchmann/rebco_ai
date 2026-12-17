"""Coil cross-sections: a cable envelope placed turn by turn. What is inside the envelope is a separate choice.

A coil generator places ``CableEnvelope`` objects (a keystoned or rectangular cable with its insulation); the
content is layers parallel to the broad faces, each a line across the cable's width:

    a Rutherford cable     2 layers of strands        ``turn.layers(2)``, ``turn.points(2, strands / 2)``
    a stack of N tapes     N layers                   ``turn.layers(N)``
    a Roebel cable         its levels, two columns    from the turn's frame, ``turn.to_global(u, v)``

``sheets_of(turns, layers)`` makes the layers ``em2d.model.Sheet`` objects, so that field, harmonics, field maps
and the nonlinear iron are those of ``Model2D`` (``source_only=True`` for a given current): there is no second field
solver here. A layer of strands as a sheet carries the cable's current per unit width, evenly: the current
DENSITY is then higher at the thin edge of a keystoned cable, as it is in the cable.

The turn's frame: u along the cable's mid-plane from the inner narrow edge (u = 0, bare) to the outer one
(u = width), v across it, towards the next turn. All lengths in m, angles in rad.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["CableEnvelope", "Turn", "cos_theta_block", "sheets_of"]


@dataclass(frozen=True)
class CableEnvelope:
    """The cable's cross-section: an isosceles trapezoid.
    width: along the broad faces' mid-plane; t_inner, t_outer: bare thickness at the two narrow edges;
    ins_width: insulation on each narrow edge; ins_thick: insulation on each broad face (measured normal to it)."""

    width: float
    t_inner: float
    t_outer: float
    ins_width: float = 0.0
    ins_thick: float = 0.0

    def __post_init__(self):
        if min(self.width, self.t_inner, self.t_outer) <= 0.0 or min(self.ins_width, self.ins_thick) < 0.0:
            raise ValueError("a cable needs a positive width and thicknesses, and insulation that is not negative")
        if self.half(-self.ins_width, True) <= 0.0 or self.half(self.width + self.ins_width, True) <= 0.0:
            raise ValueError("the insulated cable has no thickness at one of its edges")

    @property
    def keystone(self):
        """The angle between the two broad faces (rad), positive if the outer edge is the thicker."""
        return 2.0 * np.arctan2(0.5 * (self.t_outer - self.t_inner), self.width)

    def half(self, u, insulated=False):
        """Half the thickness at u."""
        h = 0.5 * (self.t_inner + (self.t_outer - self.t_inner) * np.asarray(u, float) / self.width)
        return h + self.ins_thick / np.cos(0.5 * self.keystone) if insulated else h


@dataclass(frozen=True)
class Turn:
    """One placed cable: the point (x, y) of u = v = 0 (middle of the bare inner edge), the angle of the mid-plane
    to the x axis, the group (circuit branch) it belongs to and the sign of its current."""

    cable: CableEnvelope
    x: float
    y: float
    angle: float
    group: int = 0
    sign: float = 1.0

    def to_global(self, u, v):
        """(..., 2) from the turn's frame."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.stack([self.x + c * u - s * v, self.y + s * u + c * v], axis=-1)

    def corners(self, insulated=False):
        """(4, 2): inner edge on the side of the previous turn, outer edge there, outer edge on the side of the next
        turn, inner edge there. Counter-clockwise."""
        e = self.cable.ins_width if insulated else 0.0
        u0, u1 = -e, self.cable.width + e
        h0, h1 = self.cable.half(u0, insulated), self.cable.half(u1, insulated)
        return self.to_global(np.array([u0, u1, u1, u0]), np.array([-h0, -h1, h1, h0]))

    def layers(self, n):
        """(n, 2, 2): the mid-lines of n equally thick layers from the inner to the outer edge (bare), in rising v."""
        f = (2.0 * np.arange(n) + 1.0) / n - 1.0
        h0, h1 = self.cable.half(0.0), self.cable.half(self.cable.width)
        return np.stack([self.to_global(np.zeros(n), f * h0), self.to_global(np.full(n, self.cable.width), f * h1)], axis=1)

    def points(self, n_layers, n_across):
        """(n_layers, n_across, 2): the centres of equal cells, n_across of them along each layer: the strands of
        a Rutherford cable for n_layers = 2."""
        s = (np.arange(n_across) + 0.5) / n_across
        L = self.layers(n_layers)
        return L[:, None, 0] + s[None, :, None] * (L[:, None, 1] - L[:, None, 0])


def cos_theta_block(cable, turns, radius, phi, alpha, group=0, sign=1.0):
    """A block of ``turns`` cables on a circular mandrel of ``radius`` about the origin, wound counter-clockwise.

    phi: polar angle of the first turn's insulated inner corner on the side of the midplane, which lies ON the
    mandrel; alpha: angle of that turn's insulated first broad face to the x axis.
    Every further turn lies with its first broad face flat on the last face of the turn before, moved along it
    until its own inner corner on that side is on the mandrel. A keystone that is not the turn's angular pitch
    therefore makes the turns lean more and more: that is what the wedges between blocks correct.

    Written from this definition, which is the usual one. That ROXIE's cos-theta block is the same (in particular
    WHICH inner corner is held on the mandrel) has to be checked against ROXIE before inputs of it are read."""
    if turns < 1:
        raise ValueError("a block needs at least one turn")
    u0 = -cable.ins_width
    h0, ks = cable.half(u0, True), cable.keystone
    corner = radius * np.array([np.cos(phi), np.sin(phi)])
    face = float(alpha)
    out = []
    for k in range(int(turns)):
        ang = face + 0.5 * ks  # the mid-plane; the first face is turned back from it by half the keystone
        c, s = np.cos(ang), np.sin(ang)
        x = corner[0] - (c * u0 + s * h0)
        y = corner[1] - (s * u0 - c * h0)
        out.append(Turn(cable, float(x), float(y), float(ang), group, sign))
        if k + 1 == turns:
            break
        q = out[-1].corners(True)[3]
        face += ks
        d = np.array([np.cos(face), np.sin(face)])
        qd = q @ d
        disc = qd * qd - q @ q + radius * radius
        if disc < 0.0:
            raise ValueError(f"turn {k + 2} of the block does not reach the mandrel: the block leans too far")
        corner = q + (-qd + np.sqrt(disc)) * d
    return out


def sheets_of(turns, n_layers, ne=20, law=None, grade=0.0):
    """The layers of the turns as ``em2d.model.Sheet`` (``tag`` = (turn, layer)) for ``Model2D``, and the groups: one per turn
    in the circuit ``turn.group`` with the weight ``turn.sign``, so that every turn carries its circuit's current.
    The layers of a turn share its current as the model decides: evenly in ``uniform_state``."""
    from ..em2d.model import Sheet

    sheets, groups = [], []
    for k, t in enumerate(turns):
        groups.append(dict(circuit=t.group, weight=t.sign))
        sheets += [Sheet(a, b, law, k, ne=ne, grade=grade, tag=(k, j)) for j, (a, b) in enumerate(t.layers(n_layers))]
    return sheets, groups
