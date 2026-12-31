"""The canted winding in general: any multipoles, normal and skew, a geometry that varies along the axis, and the
ways a cable or a tape can lie on it.

    CCT                    one layer: the base line of Koratzinos, Kirby, van Nugteren, Bielert (arXiv 1709.08444,
                           eq. 1) with every quantity a number or a function of the winding angle; or on an
                           elliptic bore, with the modulation that makes CIRCULAR harmonics in it (Brouwer,
                           Phys. Rev. Accel. Beams 27, 022402, 2024, CC BY 4.0)
    elliptic_amplitudes    that modulation, and elliptic_transfer, the harmonic it makes per ampere
    perpendicular_radius   the radius as a function of the azimuth that lets a TAPE stand perpendicular to the
                           former where the turns cross the midplanes, for a quadrupole or higher (van Nugteren,
                           Koratzinos, "Geometry for Perpendicular Frenet-Serret CCT's")

With the winding angle phi from 0 to 2 pi turns and the azimuth theta = theta0 +- phi (ccw: +),

    x = rho(phi) cos(theta),   y = rho(phi) sin(theta),
    z = z0 + sum_n a_n(phi) sin(n theta) + sum_n c_n(phi) cos(n theta) + integral of pitch(phi) dphi / (2 pi).

a_n are the NORMAL amplitudes (m) and c_n the SKEW ones; the paper writes a_n = rho / (n tan(alpha_n)) with an
angle alpha_n per multipole, which is what ``tilt`` gives for one order. Far from its ends a layer of constant
geometry carries the axial sheet current (I / pitch) (n a_n / rho) cos(n theta) and the like for the skew terms,
and makes inside itself the multipoles of that sheet and a solenoid field mu0 I / pitch.

How the conductor lies (``lay``), at every station a unit vector b across it, perpendicular to the line:

    "edge"    the width along the radius: a cable in the groove of a former. Bent in its plane everywhere, most
              where the turn reverses (the apex), by cos^2(psi) / rho with psi the turn's angle to the azimuth
    "flat"    the tape on the former's surface, its normal along the radius
    "strip"   the developable strip of the base line (``coils.strip``): no bending in the plane at all. On a round
              former the tape then lies nearly flat where the turns cross the midplane; ``perpendicular_radius``
              is the former on which it stands up there

and ``relief``, between the first and the last: the width turned from the radial position towards the strip's by a
share that varies round the turn, by default sin^2(order theta), all of it at the apex and none on the midplane.
That is the cable turned away from the radial position where it cannot be bent, and left radial where the turns
have to be packed (Auchmann et al., MT-25: "we were able to modify the cable position above the baseline in such a
way as to reduce the perimeter difference by a factor ten"). The share's shape is this package's choice, not the
paper's optimum; any function can be given.

An elliptic bore (``radius=(A, B)``, the half axes along x and y): the line is x = A cos(theta), y = B sin(theta)
with theta the ellipse's own angle (not the polar angle of the point), on the elliptic cylinder of Brouwer's paper
with focal distance a = sqrt(A^2 - B^2) and e^eta0 = (A + B) / a. A sheet current cos(n theta) on an ellipse makes
an ELLIPTIC harmonic; the circular harmonic of order n >= 3, which is what a beam asks for, needs the order n - 2
with it. The paper's table III, with B = a sinh(eta0) and k = e^(-2 eta0) = (A - B) / (A + B):

    order 1   z = B / tan(tilt) sin(theta)                           order 2   z = B / tan(tilt) sin(2 theta) / 2
    order 3   z = B / tan(tilt) (k sin(theta) + sin(3 theta) / 3)      order 4   z = B / tan(tilt) (k sin(2 theta) + sin(4 theta) / 4)

and the harmonic B_n = -2^(n-1) mu0 I B / (pitch tan(tilt) (A + B)^n), in T / m^(n-1), the field being
B_y + i B_x = B_n (x + i y)^(n-1). For A = B it is the round layer's. The "edge" lay's width is along the
ellipse's normal.

The derivatives of the line are taken by differences (seventh-order stencils in phi), because every quantity may be
a function: the frame is accurate to about 1e-9 of the curvature, not to round-off.

``perpendicular_radius`` follows the construction of the paper named above and of Project-Rat's ``DriveRCCT``
(rat-models, Copyright 2022 - 2026 Jeroen van Nugteren, MIT, ``THIRD_PARTY.md``); it is written from the paper's
equations, with the derivatives by differences where Rat has closed forms."""

import numpy as np

from .paths import _across, _Curve, _unit
from .strip import strip_frame

__all__ = ["CCT", "elliptic_amplitudes", "elliptic_transfer", "perpendicular_radius"]

# central differences on seven points: coefficients of f(x + k h), k = -3 .. 3, for the first three derivatives
_D1 = np.array([-1.0, 9.0, -45.0, 0.0, 45.0, -9.0, 1.0]) / 60.0
_D2 = np.array([2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0]) / 180.0
_D3 = np.array([1.0, -8.0, 13.0, 0.0, -13.0, 8.0, -1.0]) / 8.0


def _function(x, what):
    """A number or a function of the winding angle as a function of an array of winding angles."""
    if callable(x):
        return lambda phi: np.broadcast_to(np.asarray(x(phi), float), np.shape(phi)).astype(float)
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"CCT: {what} is a number or a function of the winding angle (rad)") from None
    return lambda phi: np.full(np.shape(phi), v)


def _shifted(amplitude, by):
    """An amplitude (a number or a function of the winding angle) plus a number."""
    f = _function(amplitude, "an amplitude")
    return lambda phi: f(phi) + by


def _axes(semi_axes, what):
    try:
        A, B = (float(x) for x in semi_axes)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: the half axes are two numbers (A, B), along x and y") from None
    if not (A > 0.0 and B > 0.0):
        raise ValueError(f"{what}: the half axes are > 0")
    return A, B


def elliptic_amplitudes(order, semi_axes, tilt):
    """The normal amplitudes {order: m} of a canted line on an elliptic cylinder with the half axes (A, B) that
    make the CIRCULAR harmonic of ``order`` (1 to 4) in the bore; tilt (rad) as ``CCT``'s, the angle between the
    turns and the axis where they cross the x axis. Brouwer's table III. For several harmonics at once add the
    dicts of each, weighted as their fields are wanted (``elliptic_transfer`` gives each one's field)."""
    A, B = _axes(semi_axes, "elliptic_amplitudes")
    n, k, amp = int(order), (A - B) / (A + B), B / np.tan(float(tilt))
    if n not in (1, 2, 3, 4):
        raise ValueError("elliptic_amplitudes: orders 1 to 4 are built (the paper's table III); higher ones need its matrices (eq. 18 to 20)")
    if not 0.0 < abs(float(tilt)) < 0.5 * np.pi:
        raise ValueError("elliptic_amplitudes: 0 < |tilt| < pi / 2 (rad)")
    return {1: {1: amp}, 2: {2: amp / 2.0}, 3: {1: k * amp, 3: amp / 3.0}, 4: {2: k * amp, 4: amp / 4.0}}[n]


def elliptic_transfer(order, semi_axes, pitch, tilt):
    """The circular harmonic B_n per ampere (T / m^(order - 1) / A) that one layer with ``elliptic_amplitudes``
    makes far from its ends, B_y + i B_x = B_n (x + i y)^(order - 1), for ccw and theta0 = 0:
    -2^(n-1) mu0 B / (pitch tan(tilt) (A + B)^n). The paper assumes the pitch small against the focal distance."""
    A, B = _axes(semi_axes, "elliptic_transfer")
    n = int(order)
    return -(2.0 ** (n - 1)) * 4e-7 * np.pi * B / (float(pitch) * np.tan(float(tilt)) * (A + B) ** n)


def cct_amplitudes(radius, pitch, reference_radius, normal=None, skew=None, current=None, tilt=None):
    """The amplitudes (m) of a round canted layer that makes given multipoles, in tesla at a reference radius.

    normal, skew: {order: B_n} and {order: A_n} in tesla at ``reference_radius`` (m), the field far from the ends
    being B_y + i B_x = sum_n (B_n + i A_n) ((x + i y) / reference_radius)^(n - 1), for a layer with ccw and
    theta0 = 0 and the current counted positive along the line as the winding angle grows. radius: of the line
    (m). pitch: the advance per turn (m).

    One of ``current`` and ``tilt``:
    current (A): the amplitudes that make those fields with it,
        a_n = -2 pitch radius B_n (radius / reference_radius)^(n - 1) / (mu0 current n), and c_n with A_n.
    tilt (rad): the STRONGEST multipole at the line's own radius gets the amplitude radius / (n tan(tilt)), the
        others theirs in proportion, and the current that then makes the fields is returned. Its sign is that
        of the strongest multipole turned over (a positive current makes a negative normal field).

    Returns a dict: ``normal`` and ``skew`` ({order: amplitude in m}, for ``CCT(normal=, skew=)``), ``current``
    (A), ``weights_normal`` and ``weights_skew`` ({order: n amplitude tan(tilt) / radius}: the multipoles at the
    line's radius in units of the strongest one, 1 for a single multipole; with ``current`` given, ``tilt`` is
    that of the strongest multipole) and ``tilt`` (rad). The layer also makes the solenoid field
    mu0 current / pitch along the axis, which a second layer of opposite cant takes away."""
    R, w, R0 = float(radius), float(pitch), float(reference_radius)
    fields = {("normal", int(n)): float(b) for n, b in (normal or {}).items()}
    fields.update({("skew", int(n)): float(b) for n, b in (skew or {}).items()})
    if not (R > 0.0 and w > 0.0 and R0 > 0.0) or not fields or any(n < 1 for _, n in fields) or not all(np.isfinite(list(fields.values()))):
        raise ValueError("cct_amplitudes: radius, pitch and reference_radius > 0, and fields {order >= 1: tesla}")
    if (current is None) == (tilt is None):
        raise ValueError("cct_amplitudes: give the current (A) or the tilt (rad), one of them")
    at_line = {k: b * (R / R0) ** (k[1] - 1) for k, b in fields.items()}  # tesla at the line's own radius
    main = max(at_line, key=lambda k: abs(at_line[k]))
    if at_line[main] == 0.0:
        raise ValueError("cct_amplitudes: every field is zero")
    mu0 = 4e-7 * np.pi
    if tilt is not None:
        if not 0.0 < abs(float(tilt)) < 0.5 * np.pi:
            raise ValueError("cct_amplitudes: 0 < |tilt| < pi / 2 (rad)")
        current = -2.0 * w * np.tan(float(tilt)) * at_line[main] / mu0
    elif float(current) == 0.0:
        raise ValueError("cct_amplitudes: no field without a current")
    amp = {k: -2.0 * w * R * b / (mu0 * float(current) * k[1]) for k, b in at_line.items()}
    tilt = float(np.arctan(R / (main[1] * amp[main])))
    weight = {k: k[1] * a * np.tan(tilt) / R for k, a in amp.items()}
    pick = lambda d, kind: {n: v for (k, n), v in sorted(d.items()) if k == kind}
    return dict(normal=pick(amp, "normal"), skew=pick(amp, "skew"), current=float(current), tilt=tilt, weights_normal=pick(weight, "normal"), weights_skew=pick(weight, "skew"))


class CCT(_Curve):
    """One layer of a canted winding.

    radius: of the former under the line (m), a number or a function of the winding angle phi (rad, 0 to
    2 pi turns): constant, tapered along the magnet, or varying round the turn (``perpendicular_radius``); or
    the half axes (A, B) of an elliptic bore, and ``tilt`` and ``order`` (1 to 4) then give the modulation that
    makes the circular harmonic of that order in it (``elliptic_amplitudes``). pitch: the advance along z per turn (m), a number or a function of phi.
    turns: how many. tilt, order: the shorthand for one normal multipole, the amplitude radius / (order tan(tilt))
    with tilt (rad) the angle between the turns and the axis where they cross the midplane; tilt may be a function
    of phi too. normal, skew: further amplitudes, dicts {order: amplitude in m, a number or a function of phi};
    they add to the shorthand's.
    lay: "edge", "flat" or "strip" (the module's text). relief: for lay "edge", the share (0 .. 1) by which the
    width is turned from the radius towards the strip's width: a number, a function of phi, or True for
    sin^2(order theta). twist: a further angle (rad, a function of phi) by which the width is turned about the
    line, right-handed about the direction of travel.
    z0, ccw, theta0: where the line starts and which way round it goes. terminal: the share of a turn at each
    end under a winding's terminal. step: the step in phi (rad) of the differences that give the derivatives.

    ``natural_twist(phi)`` is the angle from the radial width to the strip's: what ``relief`` takes its share of.
    ``bending()`` reports what a lay costs. The turns do not lie against each other: a winding's turn-to-turn
    ``contact`` is refused. n_along of ``sheet`` is per turn, equal in phi."""

    wraps = False

    def __init__(self, radius, pitch, turns, tilt=None, order=1, normal=None, skew=None, lay="edge", relief=None, twist=None, z0=0.0, ccw=True, theta0=0.0, terminal=1.0, step=5e-3):
        self.turns, self.order, self.z0, self.ccw, self.theta0 = turns, int(order), float(z0), bool(ccw), float(theta0)
        self.lay, self.terminal_turns, self.step = lay, float(terminal), float(step)
        if lay not in ("edge", "flat", "strip"):
            raise ValueError('CCT: lay is "edge" (the width along the radius), "flat" (the tape on the former) or "strip" (the developable strip of the line)')
        if relief is not None and lay != "edge":
            raise ValueError('CCT: relief turns the radial width towards the strip\'s; it goes with lay "edge"')
        if not (turns > 0 and self.order >= 1 and self.step > 0.0):
            raise ValueError("CCT: turns > 0, order >= 1 and step > 0")
        if not 0.0 < self.terminal_turns <= 0.5 * turns:
            raise ValueError("CCT: terminal is the share of a turn under an electrode at each end, at most half the turns")
        self._ellipse = None
        if isinstance(radius, (tuple, list, np.ndarray)):
            self._ellipse = _axes(radius, "CCT")
            if tilt is not None:  # the shorthand on an elliptic bore: the circular harmonic's own modulation
                if callable(tilt):
                    raise ValueError("CCT: on an elliptic bore tilt is a number; give functions as normal amplitudes")
                own, given = elliptic_amplitudes(order, self._ellipse, tilt), dict(normal or {})
                normal = {n: _shifted(given[n], own.get(n, 0.0)) if n in given else own[n] for n in sorted({*own, *given})}
                self._ellipse_tilt, tilt = float(tilt), None
            radius = 0.5 * (self._ellipse[0] + self._ellipse[1])  # what the checks below ask of a radius
        self._pieces = radius if hasattr(radius, "piece") else None  # a radius of the azimuth made of smooth pieces (``perpendicular_radius``)
        self._rho = (lambda phi: radius(self._theta(phi))) if self._pieces is not None else _function(radius, "radius")
        self._pitch = _function(pitch, "pitch")
        self._normal = {int(n): _function(a, "an amplitude") for n, a in (normal or {}).items()}
        self._skew = {int(n): _function(a, "an amplitude") for n, a in (skew or {}).items()}
        if any(n < 1 for n in (*self._normal, *self._skew)):
            raise ValueError("CCT: the orders of normal and skew amplitudes are 1 (dipole), 2, ...")
        self._tilt = None
        if tilt is not None:
            self._tilt = _function(tilt, "tilt")
            probe = self._tilt(np.linspace(0.0, 2.0 * np.pi * turns, 33))
            if not np.all((np.abs(probe) > 0.0) & (np.abs(probe) < 0.5 * np.pi)):
                raise ValueError("CCT: 0 < |tilt| < pi / 2 (rad); pi / 2 would be a solenoid")
        elif not self._normal and not self._skew:
            raise ValueError("CCT: no multipole: give tilt, or normal or skew amplitudes")
        probe = np.linspace(0.0, 2.0 * np.pi * turns, 257)
        if not (np.all(self._rho(probe) > 0.0) and np.all(self._pitch(probe) > 0.0)):
            raise ValueError("CCT: radius > 0 and pitch > 0 at every winding angle")
        self.pitch = float(self._pitch(probe).min())  # what a winding asks: the room between two turns
        self._relief = (lambda phi: np.sin(self.order * self._theta(phi)) ** 2) if relief is True else None if relief is None else _function(relief, "relief")
        if twist is not None and not callable(twist):
            raise ValueError("CCT: twist is a function of the winding angle -> angle (rad)")
        self._twist = twist
        # the advance: the integral of pitch / (2 pi), on a table (Gauss, 4 points on each of 64 intervals per turn)
        m = max(64, round(64 * turns))
        edges = np.linspace(0.0, 2.0 * np.pi * turns, m + 1)
        g, wg = np.polynomial.legendre.leggauss(4)
        h = edges[1] - edges[0]
        mid = edges[:-1, None] + 0.5 * h * (g + 1.0)
        self._adv_phi = edges
        self._adv = np.concatenate([[0.0], np.cumsum(self._pitch(mid) @ wg * 0.5 * h)]) / (2.0 * np.pi)

    def _theta(self, phi):
        return self.theta0 + (1.0 if self.ccw else -1.0) * np.asarray(phi, float)

    def _advance(self, phi):
        """The integral of pitch dphi / (2 pi) from 0 to phi; beyond the table with the end's pitch."""
        phi = np.asarray(phi, float)
        inside = np.clip(phi, 0.0, self._adv_phi[-1])
        k = np.clip(np.searchsorted(self._adv_phi, inside, side="right") - 1, 0, len(self._adv_phi) - 2)
        a, e = self._adv_phi[k], self._adv_phi[k + 1]
        # within an interval: Simpson on the pitch (exact for the cubics the table's rule integrates)
        mid = 0.5 * (a + inside)
        part = (inside - a) / 6.0 * (self._pitch(a) + 4.0 * self._pitch(mid) + self._pitch(inside)) / (2.0 * np.pi)
        out = self._adv[k] + part
        ends = np.array([0.0, self._adv_phi[-1]])
        p_end = self._pitch(ends) / (2.0 * np.pi)
        return out + np.where(phi < 0.0, phi * p_end[0], 0.0) + np.where(phi > ends[1], (phi - ends[1]) * p_end[1], 0.0) + 0.0 * e

    def position(self, phi, piece=None):
        """The line's points (m) at the winding angles phi (rad). piece: for a radius made of pieces, the piece
        whose own smooth continuation is used at every phi (default: the piece each phi lies in)."""
        phi = np.asarray(phi, float)
        th = self._theta(phi)
        rho = self._rho(phi) if piece is None or self._pieces is None else self._pieces(th, piece=piece)
        if self._ellipse is not None:
            z = self.z0 + self._advance(phi)
            for n, a in self._normal.items():
                z = z + a(phi) * np.sin(n * th)
            for n, c in self._skew.items():
                z = z + c(phi) * np.cos(n * th)
            return np.stack([self._ellipse[0] * np.cos(th), self._ellipse[1] * np.sin(th), z], axis=-1)
        z = self.z0 + self._advance(phi)
        if self._tilt is not None:
            z = z + rho / (self.order * np.tan(self._tilt(phi))) * np.sin(self.order * th)
        for n, a in self._normal.items():
            z = z + a(phi) * np.sin(n * th)
        for n, c in self._skew.items():
            z = z + c(phi) * np.cos(n * th)
        return np.stack([rho * np.cos(th), rho * np.sin(th), z], axis=-1)

    def derivatives(self, phi):
        """(r, r', r'', r''') by the winding angle at phi, the derivatives by seven-point differences."""
        phi = np.asarray(phi, float).reshape(-1)
        piece = None if self._pieces is None else np.broadcast_to(self._pieces.piece(self._theta(phi)), (7, len(phi)))
        P = self.position(phi[None, :] + self.step * np.arange(-3, 4)[:, None], piece=piece)  # (7, n, 3)
        d = lambda c, k: np.tensordot(c, P, axes=(0, 0)) / self.step**k
        return P[3], d(_D1, 1), d(_D2, 2), d(_D3, 3)

    def _frames(self, phi):
        """(r, t, the radial width, the strip's frame) at phi."""
        r, V, A, J = self.derivatives(phi)
        t = _unit(V)
        out = r * [1.0, 1.0, 0.0] if self._ellipse is None else r * [self._ellipse[1] / self._ellipse[0], self._ellipse[0] / self._ellipse[1], 0.0]  # the ellipse's normal
        radial = _across(t, out, "CCT")
        return r, t, radial, strip_frame(V, A, J, like=radial, straight=1e-6)  # the derivatives are differences, good to about 1e-9

    def natural_twist(self, phi):
        """The angle (rad) by which the radial width has to be turned about the line, right-handed about the
        direction of travel, to become the strip's width: with that twist there is no bending in the plane."""
        _, t, radial, g = self._frames(phi)
        return np.arctan2(np.sum(g["b"] * np.cross(t, radial), axis=1), np.sum(g["b"] * radial, axis=1))

    def regression(self, width, n_along=360):
        """For the lay "strip": |d skew / d length| width / 2 at the middle of ``n_along`` elements per turn. Where
        it reaches 1 the generators of neighbouring stations cross inside a tape of that width and it cannot be
        wound (``coils.strip``)."""
        q = np.linspace(0.0, self.turns, round(self.turns * int(n_along)) + 1)
        r, _, _, g = self._frames(2.0 * np.pi * q)
        return np.abs(np.diff(g["skew"])) / np.linalg.norm(np.diff(r, axis=0), axis=1) * 0.5 * float(width)

    def _line(self, n_along):
        q = np.linspace(0.0, self.turns, round(self.turns * int(n_along)) + 1)
        phi = 2.0 * np.pi * q
        r, t, radial, g = self._frames(phi)
        turn = lambda b, ang: np.cos(ang)[:, None] * b + np.sin(ang)[:, None] * np.cross(t, b)
        extra = None if self._twist is None else np.broadcast_to(np.asarray(self._twist(phi), float), phi.shape)
        if self.lay == "strip":
            if extra is None:
                return q, r, t, g["b"], g["skew"]
            return q, r, t, turn(g["b"], extra)
        b = radial if self.lay == "edge" else np.cross(radial, t)
        if self._relief is not None:
            nat = np.arctan2(np.sum(g["b"] * np.cross(t, radial), axis=1), np.sum(g["b"] * radial, axis=1))
            b = turn(b, self._relief(phi) * nat)
        return q, r, t, b if extra is None else turn(b, extra)

    def info(self):
        probe = np.array([0.0, 2.0 * np.pi * self.turns])
        return dict(type="CCT", semi_axes_m=None if self._ellipse is None else list(self._ellipse), turns=self.turns, order=self.order, lay=self.lay, relief=self._relief is not None, twist=self._twist is not None, ccw=self.ccw, theta0=self.theta0, z0=self.z0,
                    radius_m=self._rho(probe).tolist(), pitch_m=self._pitch(probe).tolist(), tilt_rad=None if self._tilt is None else self._tilt(probe).tolist(),
                    normal_orders=sorted(self._normal), skew_orders=sorted(self._skew), length_along_z_m=float(self._adv[-1]))  # fmt: skip


def perpendicular_radius(order, radius, tilt):
    """The former's radius as a function of the azimuth theta (rad) on which the developable strip of a canted
    line of ``order`` >= 2 stands perpendicular to the cylinder of ``radius`` where the turns cross the midplanes
    (the roots of the modulation, theta = i pi / order): rho(theta) for ``CCT(radius=lambda phi: rho(theta0 +- phi))``.

    The construction (van Nugteren, Koratzinos): at two neighbouring roots the line's direction L_i and the
    radius D_i there span the plane the tape is to lie in; the two lines through the roots along L_i and L_i+1
    meet in a point, the tip of a cone that has both as generators and whose axis is perpendicular to the two
    tapes' normals N_i = L_i x D_i. On a cone the strip's generators are the cone's. The former between the two
    roots is that cone: rho(theta) is where the ray from the axis point (0, 0, z(theta)) along the radius meets
    it, with z(theta) = radius / (order tan(tilt)) sin(order theta) the modulation.

    For order 1 the two lines are parallel and the cone is the cylinder: refused, use the plain radius.
    Returns rho, to be given to ``CCT`` as its ``radius``: rho(theta) -> radii (m) at an array of azimuths, equal
    to ``radius`` at the roots. It is made of 2 order smooth pieces, one cone between each pair of roots, and its
    second derivative jumps at the roots (the tape's bending has a step there, as at the end of any constant-
    perimeter coil end). ``rho.piece(theta)`` is the piece an azimuth lies in and ``rho(theta, piece=k)`` the
    continuation of piece k beyond its roots, which ``CCT`` uses so that its differences do not straddle a root."""
    n, R, alpha = int(order), float(radius), float(tilt)
    if n < 2:
        raise ValueError("perpendicular_radius: order >= 2 (for a dipole the lines at the two roots are parallel and the former is the cylinder)")
    if not (R > 0.0 and 0.0 < abs(alpha) < 0.5 * np.pi):
        raise ValueError("perpendicular_radius: radius > 0 and 0 < |tilt| < pi / 2 (rad)")
    amp = R / (n * np.tan(alpha))

    def cone(i):
        """Tip, unit axis (from the tip towards the base) and cos^2 of the half angle of the cone between the
        roots i and i + 1."""
        th = np.array([i, i + 1]) * np.pi / n
        root = np.column_stack([R * np.cos(th), R * np.sin(th), amp * np.sin(n * th)])  # the modulation vanishes: z = 0
        L = _unit(np.column_stack([-R * np.sin(th), R * np.cos(th), n * amp * np.cos(n * th)]))
        D = np.column_stack([np.cos(th), np.sin(th), np.zeros(2)])
        N = np.cross(L, D)
        # where the two lines meet: root0 + s L0 = root1 + u L1 (they do, by the symmetry of two neighbouring roots)
        (s0, u1), *_ = np.linalg.lstsq(np.column_stack([L[0], -L[1]]), root[1] - root[0], rcond=None)
        tip = root[0] + s0 * L[0]
        if np.linalg.norm(root[1] + u1 * L[1] - tip) > 1e-9 * R:
            raise ValueError("perpendicular_radius: the lines of two neighbouring roots do not meet")
        axis = _unit(np.cross(N[0], N[1]))
        if axis @ (root[0] - tip) < 0.0:
            axis = -axis
        f = float(axis @ _unit(root[0] - tip)) ** 2
        return tip, axis, f

    cones = [cone(i) for i in range(2 * n)]

    def piece_of(theta):
        return np.minimum((np.mod(np.asarray(theta, float), 2.0 * np.pi) / (np.pi / n)).astype(int), 2 * n - 1)

    def rho(theta, piece=None):
        theta = np.asarray(theta, float)
        flat = theta.reshape(-1)
        k = piece_of(flat) if piece is None else np.broadcast_to(np.asarray(piece), theta.shape).reshape(-1)
        out = np.empty(len(flat))
        for i, (tip, axis, f) in enumerate(cones):
            on = k == i
            if not on.any():
                continue
            th = flat[on]
            P = np.column_stack([np.zeros(on.sum()), np.zeros(on.sum()), amp * np.sin(n * th)])
            Vr = np.column_stack([np.cos(th), np.sin(th), np.zeros(on.sum())])
            delta = P - tip
            c2 = (Vr @ axis) ** 2 - f
            c1 = (Vr @ axis) * (delta @ axis) - f * np.sum(Vr * delta, axis=1)
            c0 = (delta @ axis) ** 2 - f * np.sum(delta * delta, axis=1)
            disc = np.sqrt(np.clip(c1**2 - c0 * c2, 0.0, None))
            with np.errstate(divide="ignore", invalid="ignore"):
                roots = np.stack([(-c1 - disc) / c2, (-c1 + disc) / c2])
            flat_cone = np.abs(c2) < 1e-14 * np.maximum(1.0, np.abs(c1))
            roots = np.where(flat_cone, -0.5 * c0 / np.where(c1 != 0.0, c1, 1.0), roots)
            ok = np.stack([(P + t_[:, None] * Vr - tip) @ axis > 0.0 for t_ in roots]) & np.isfinite(roots) & (roots > 0.0)
            best = np.where(ok, roots, -np.inf).max(axis=0)  # of the valid ones the largest, as the paper
            if not np.all(np.isfinite(best)):
                raise ValueError("perpendicular_radius: the radial ray misses the cone at some azimuth (tilt too small for this order)")
            out[on] = best
        return out.reshape(theta.shape)

    rho.piece = piece_of
    return rho
