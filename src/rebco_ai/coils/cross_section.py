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

from dataclasses import dataclass, replace

import numba as nb
import numpy as np

__all__ = ["CableEnvelope", "Turn", "arc_layer", "cos_theta_block", "line_field", "line_harmonics", "sheets_of"]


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

    def mapped(self, m):
        """The turn under (a, b, c, d, sign) of ``kernels.log2d.Images.maps``, a rotation or a mirror: (x, y) goes to
        (a x + b y, c x + d y) and the current takes the sign. The cable is symmetric about its mid-plane, so a
        mirrored turn is a turn; its v axis, and with it the order of its layers, is then reversed."""
        a, b, c, d, sg = m
        co, si = np.cos(self.angle), np.sin(self.angle)
        return replace(self, x=a * self.x + b * self.y, y=c * self.x + d * self.y,
                       angle=float(np.arctan2(c * co + d * si, a * co + b * si)), sign=self.sign * sg)  # fmt: skip

    def shifted(self, dx, dy):
        return replace(self, x=self.x + dx, y=self.y + dy)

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

    def cells(self, n_layers, n_across):
        """(n_layers, n_across, 4, 2): the quadrilaterals of the bare cable that ``points`` are the centres of, corners
        counter-clockwise."""
        ue = np.arange(n_across + 1) / n_across * self.cable.width
        f = 2.0 * np.arange(n_layers + 1) / n_layers - 1.0
        g = self.to_global(ue[None, :], f[:, None] * self.cable.half(ue)[None, :])  # (n_layers + 1, n_across + 1, 2)
        return np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], axis=2)


def _touch(p, d, e1, e2, t, radius):
    """How far (s) an edge of length t moves along d until it lies against the circle from outside: its first end at
    p + s d, the edge along e2, the cable towards e1 (unit vectors, e1 at right angles to e2)."""

    def end_on_circle(q):
        qd = q @ d
        disc = qd * qd - q @ q + radius * radius
        if disc < 0.0:
            raise ValueError("the block does not reach the mandrel: it leans too far")
        return -qd + np.sqrt(disc)

    s = (radius - p @ e1) / (d @ e1)  # the edge's line tangent to the circle
    foot = -(p + s * d) @ e2  # where along the edge it touches
    if foot <= 0.0:
        return end_on_circle(p)
    if foot >= t:
        return end_on_circle(p + t * e2)
    return s


def arc_layer(cable, radius, phi0, phi1, turns=None, group=0, sign=1.0):
    """A single layer of wires side by side on a cylinder: the insulated inner edges on the radius ``radius`` (m), the
    wires' mid-planes radial, from the angle phi0 to phi1 (rad, phi1 > phi0), touching at the inner radius.
    turns: how many (default: as many as fit); they start at phi0. ``cable.width`` is the wire's radial size and its
    thickness the azimuthal one. The turns come in rising angle, each one's "next" face towards the following."""
    r = radius + cable.ins_width
    pitch = 2.0 * np.arcsin(0.5 * (cable.t_inner + 2.0 * cable.ins_thick) / radius)
    n = int(np.floor((phi1 - phi0) / pitch + 1e-9)) if turns is None else int(turns)
    if n < 1 or n * pitch > phi1 - phi0 + 1e-9:
        raise ValueError(f"{n} wires of pitch {np.degrees(pitch):.3f} deg do not fit between the angles given")
    phi = phi0 + (np.arange(n) + 0.5) * pitch
    return [Turn(cable, float(r * np.cos(f)), float(r * np.sin(f)), float(f), group, sign) for f in phi]


def cos_theta_block(cable, turns, radius, phi, alpha, group=0, sign=1.0):
    """A block of ``turns`` cables on a circular mandrel of ``radius`` about the origin, wound counter-clockwise.

    phi, alpha: the line on which the first turn's insulated first broad face lies: through the mandrel's point at
    the polar angle phi, at the angle alpha to the x axis. Every further turn lies with its first face flat on the
    last face of the turn before. Along that line each turn is moved until its insulated inner edge, a straight chord,
    lies AGAINST the mandrel without entering it: touching between its corners, or with the nearer corner if the
    turn leans. A keystone that is not the turn's angular pitch makes the turns lean more and more: that is what the
    wedges between blocks correct.

    These are the rules of ROXIE's cos-theta block: the strand positions are ROXIE's to its printed digits
    (``tests/unit/test_coils_cross_section.py``)."""
    if turns < 1:
        raise ValueError("a block needs at least one turn")
    u0 = -cable.ins_width
    h0, ks = float(cable.half(u0, True)), cable.keystone
    p, face = radius * np.array([np.cos(phi), np.sin(phi)]), float(alpha)
    out = []
    for _ in range(int(turns)):
        ang = face + 0.5 * ks  # the mid-plane; the first face is turned back from it by half the keystone
        d = np.array([np.cos(face), np.sin(face)])
        e1, e2 = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        corner = p + _touch(p, d, e1, e2, 2.0 * h0, radius) * d
        x, y = corner + h0 * e2 - u0 * e1
        out.append(Turn(cable, float(x), float(y), float(ang), group, sign))
        p, face = corner + 2.0 * h0 * e2, face + ks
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


def line_harmonics(points, currents, R_ref, images=None, nmax=15):
    """B_n + i A_n (T) at R_ref about the origin, n = 1 .. nmax, of line currents (A) at ``points`` (k, 2) and their
    images: the convention of ``Model2D.harmonics``, by the closed form -mu0 I R^(n-1) / (2 pi z^n). No iron.

    Strands as lines and layers as sheets (``sheets_of``) are two pictures of the same cable. In an LHC-like dipole
    they differ by 0.1 units in b3 and less above; ROXIE's harmonics are those of lines."""
    from ..kernels.log2d import Images

    p = np.asarray(points, float).reshape(-1, 2)
    cur = np.broadcast_to(np.asarray(currents, float), len(p))
    n = np.arange(1, nmax + 1)
    out = np.zeros(nmax, complex)
    for a, b, c, d, sg in (images or Images()).maps:
        z = a * p[:, 0] + b * p[:, 1] + 1j * (c * p[:, 0] + d * p[:, 1])
        out += -2e-7 * sg / R_ref * ((R_ref / z[:, None]) ** n * cur[:, None]).sum(axis=0)
    return out


@nb.njit(parallel=True, cache=True)
def _line_field(px, py, qx, qy, cur, eps2):
    Bx, By = np.zeros(len(px)), np.zeros(len(px))
    for i in nb.prange(len(px)):
        sx = sy = 0.0
        for j in range(len(qx)):
            dx, dy = px[i] - qx[j], py[i] - qy[j]
            r2 = dx * dx + dy * dy
            if r2 > eps2:
                w = cur[j] / r2
                sx -= w * dy
                sy += w * dx
        Bx[i], By[i] = 2e-7 * sx, 2e-7 * sy
    return Bx, By


def line_field(at, points, currents, images=None, own=1e-8):
    """(Bx, By) in T at the points ``at`` (k, 2) of line currents (A) at ``points`` and their images, a direct sum. A
    source closer than ``own`` (m) is left out: at a strand this is the field of all OTHER strands, which is also the
    mean over a round strand's own cross-section of the total field, its own field averaging to zero."""
    from ..kernels.log2d import Images

    at = np.asarray(at, float).reshape(-1, 2)
    p = np.asarray(points, float).reshape(-1, 2)
    cur = np.broadcast_to(np.asarray(currents, float), len(p))
    maps = (images or Images()).maps
    q = np.concatenate([p @ np.array([[a, c], [b, d]]) for a, b, c, d, _ in maps])
    return _line_field(at[:, 0].copy(), at[:, 1].copy(), q[:, 0].copy(), q[:, 1].copy(), np.concatenate([sg * cur for *_, sg in maps]), own * own)
