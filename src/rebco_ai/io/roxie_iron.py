"""ROXIE's description of an iron yoke, the ``.iron`` file, as outlines and from there as an ``IronMesh``.

The language (ROXIE's manual, chapter 7): scalars, keypoints ``kp``, lines ``ln``, areas ``ar`` with a material ``BH``, holes,
the number of elements on a line, mirrors, conditions, design variables ``dv``, and files included with ``include(name)``.

    kpa = [RADIUS*mm @ Pi/4];                      a point, Cartesian [x, y] or polar [r @ angle]
    ln1 = HyperLine(kpa, kpb, "Arc", r);           Line, Arc, EllipticArc, Interpolation, Circle, CornerIn, CornerOut, Bar,
                                                   Notch
    ar1 = HyperArea(ln1, ln2, ln3, BHiron2);       closed by its lines, counter-clockwise; BH_air and BHair: air
    HyperHoleOf(arhole, ar1);   Lmesh(ln1, 12);   MirrorX;

What is not known raises ``RoxieNotSupported`` with the line it is on. Written from the manual's text and the behaviour of
ROXIE's own mesher, with which the outlines agree point by point; the mesh is gmsh's, not ROXIE's.

Two differences to ROXIE, both on purpose: mirrored lines are mirrored geometrically, where ROXIE rewrites their
arguments; and air that is meshed (BHair) is left out, because the boundary elements hold it exactly.
"""

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..coils.coil import NotSupported as RoxieNotSupported
from ..materials.bh import BHCurve

__all__ = ["IronGeometry", "read_bhdata", "read_iron"]

AIR = ("BH_air", "BHair")
MAX_TURN = np.pi / 18.0  # of a curve per edge of its polygon


# ------------------------------------------------------------------------------------------------ curves
def _graded(n, at_half):
    """n + 1 parameters in [0, 1], graded so that half of the elements lie below ``at_half`` (kept in 0.25 .. 0.75)."""
    s, c = np.linspace(0.0, 1.0, n + 1), min(max(at_half, 0.25), 0.75)
    return s * ((4.0 * c - 1.0) + (2.0 - 4.0 * c) * s)


class _Straight:
    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.length, self.turn = float(np.hypot(*(self.b - self.a))), 0.0

    def at(self, s):
        return self.a + np.asarray(s)[:, None] * (self.b - self.a)


class _Ellipse:
    """An arc of an ellipse (half axes a, b, its first axis at ``tilt``) from the parameter t0 over dt."""

    def __init__(self, c, a, b, tilt, t0, dt):
        self.c, self.ax, self.tilt, self.t0, self.dt = np.asarray(c, float), (abs(a), abs(b)), tilt, t0, dt
        q = self.at(np.linspace(0.0, 1.0, 65))
        self.length, self.turn = float(np.hypot(*np.diff(q, axis=0).T).sum()), abs(dt) * max(self.ax) / min(self.ax)

    def at(self, s):
        t = self.t0 + np.asarray(s) * self.dt
        x, y = self.ax[0] * np.cos(t), self.ax[1] * np.sin(t)
        ct, st = np.cos(self.tilt), np.sin(self.tilt)
        return np.column_stack([self.c[0] + ct * x - st * y, self.c[1] + st * x + ct * y])


class _Quadratic:
    """The parabola through a, m, b at the parameters 0, 1/2, 1."""

    def __init__(self, a, m, b):
        self.q = [np.asarray(v, float) for v in (a, m, b)]
        d = np.diff(self.at(np.linspace(0.0, 1.0, 65)), axis=0)
        ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        self.length, self.turn = float(np.hypot(*d.T).sum()), float(np.abs(np.diff(ang)).sum())

    def at(self, s):
        s, (a, m, b) = np.asarray(s)[:, None], self.q
        return a * (1 - s) * (1 - 2 * s) + 4 * m * s * (1 - s) + b * s * (2 * s - 1)


def _elliptic(p, q, a, b, tilt, major=False):
    """The arc from p to q of an ellipse with given half axes, its centre to the RIGHT of the way from p to q, so that
    the shorter arc runs clockwise; major: the longer one."""
    ct, st = np.cos(tilt), np.sin(tilt)
    R = np.array([[ct, st], [-st, ct]])
    u, v = (R @ p) / (a, b), (R @ q) / (a, b)  # the ellipse as a unit circle
    d = v - u
    L = float(np.hypot(*d))
    if L == 0.0 or L > 2.0 * (1.0 + 1e-3):
        raise ValueError("no arc with these half axes goes through both points")
    c = 0.5 * (u + v) + np.sqrt(max(1.0 - 0.25 * L * L, 0.0)) * np.array([d[1], -d[0]]) / L
    t0, t1 = np.arctan2(*(u - c)[::-1]), np.arctan2(*(v - c)[::-1])
    dt = -((t0 - t1) % (2.0 * np.pi))
    if major:
        dt += 2.0 * np.pi
    return _Ellipse(R.T @ (c * (a, b)), a, b, tilt, t0, dt)


def _through(p, m, q):
    """The circular arc from p through m to q; straight if they are in line."""
    A = 2.0 * np.array([m - p, q - p])
    if abs(np.linalg.det(A)) < 1e-12 * max(np.hypot(*(q - p)), 1e-300) ** 2:
        return _Straight(p, q)
    c = np.linalg.solve(A, [m @ m - p @ p, q @ q - p @ p])
    t = [np.arctan2(*(v - c)[::-1]) for v in (p, m, q)]
    dt, dm = (t[2] - t[0]) % (2 * np.pi), (t[1] - t[0]) % (2 * np.pi)
    return _Ellipse(c, np.hypot(*(p - c)), np.hypot(*(p - c)), 0.0, t[0], dt if dm < dt else dt - 2 * np.pi)


@dataclass
class _Line:
    kind: str
    p: np.ndarray
    q: np.ndarray
    args: list  # numbers and points
    where: str
    n: int = 0  # elements along it (Lmesh); 0: not given
    mirrors: tuple = ()  # (sx, sy) applied to the finished curve
    sense: float = 0.0  # +1: the first area that uses it runs from p to q; 0: none does
    side: float = 0.0  # a half circle: +1 bulges out of its area, -1 into it (times the area's sense), 0: as ROXIE
    unit: float = 1.0  # of the file, in m
    warned: bool = False
    closed = property(lambda self: self.kind == "Circle")

    @property
    def half_circle(self):
        """An Arc given by a radius whose two points lie on a diameter: the radius does not say which half."""
        if self.kind != "Arc" or not self.args or isinstance(self.args[0], np.ndarray):
            return False
        return float(np.hypot(*(self.q - self.p))) > 2.0 * abs(self.args[0]) * (1.0 - 1e-5)  # ROXIE's own rounding

    def pieces(self):
        """The line as curves from p to q, before mirroring, and the grading of a single one."""
        p, q, num = self.p, self.q, [a for a in self.args if not isinstance(a, np.ndarray)]
        pts = [a for a in self.args if isinstance(a, np.ndarray)]
        arg = lambda i, default: num[i] if len(num) > i else default
        k = self.kind
        if k == "Line":
            return [_Straight(p, q)], arg(0, 0.5)
        if k == "Arc":
            if pts:
                return [_through(p, pts[0], q)], arg(0, 0.5)
            if not num or num[0] == 0.0:
                raise ValueError("an Arc needs a radius or a third keypoint")
            r = num[0]
            half = -np.sign(r)  # the ordinary rule: clockwise from p to q for r > 0
            if self.half_circle:
                along = (self.sense or 1.0) * np.prod([v for m in self.mirrors for v in m])  # counter-clockwise along the outline
                if self.side:
                    half = self.side * along
                else:
                    # ROXIE's programs hand points on as text of six significant digits and radii with six decimals. If the points
                    # are then further apart than the diameter it goes by the AREA, counter-clockwise along its outline for
                    # r > 0; if closer, by the ordinary rule; and if neither, within 1e-6, it refuses (26.1)
                    six = lambda v: np.array([float(f"{c / self.unit:.6g}") for c in v])
                    over = np.hypot(*(six(q) - six(p))) / (2.0 * round(abs(r) / self.unit, 6)) - 1.0
                    say = "Say which: half_circles='in' or 'out' (of the area that uses the line), or a third keypoint in the file instead of the radius."
                    if abs(over) < 1e-6:
                        raise ValueError(f"the keypoints of this Arc lie on a diameter: its radius does not say which half circle is meant, and ROXIE refuses it. {say}")
                    if over > 0.0:
                        half = np.sign(r) * along
                    if not self.warned:
                        self.warned = True
                        warnings.warn(
                            f"{self.where}: the keypoints of this Arc lie on a diameter. Which half circle ROXIE draws hangs on the rounding of their "
                            f"coordinates (a contraction can flip it); drawn here as ROXIE does. {say}", stacklevel=2)  # fmt: skip
                c = 0.5 * (p + q)
                if np.hypot(*(p - q)) > 2.0 * abs(r) * (1.0 + 1e-3):
                    raise ValueError("no arc with this radius goes through both points")
                return [_Ellipse(c, np.hypot(*(p - c)), np.hypot(*(p - c)), 0.0, np.arctan2(*(p - c)[::-1]), half * np.pi)], arg(1, 0.5)
            return [_elliptic(p, q, abs(r), abs(r), 0.0, major=r < 0.0)], arg(1, 0.5)
        if k == "EllipticArc":
            if not num:
                raise ValueError("an EllipticArc needs its half axes")
            return [_elliptic(p, q, num[0], arg(1, num[0]), arg(3, 0.0))], arg(2, 0.5)
        if k == "Interpolation":
            if not pts:
                raise ValueError("an Interpolation needs a third keypoint")
            return [_Quadratic(p, pts[0], q)], arg(0, 0.5)
        if k == "Circle":
            r = 0.5 * np.hypot(*(q - p))
            return [_Ellipse(0.5 * (p + q), r, r, 0.0, np.arctan2(*(p - q)[::-1]), 2.0 * np.pi)], 0.5
        if k in ("CornerIn", "CornerOut"):
            if min(abs(p - q)) < 1e-12:
                return [_Straight(p, q)], 0.5
            far, near = (p, q) if abs(p[1]) > abs(q[1]) else (q, p)  # from the x axis
            c = np.array([near[0], far[1]] if k == "CornerOut" else [far[0], near[1]])
            return [_Straight(p, c), _Straight(c, q)], 0.5
        if k == "Notch":
            al, be = arg(0, 0.0), arg(1, 0.5 * np.pi)
            A = np.array([[np.cos(al), -np.cos(be)], [np.sin(al), -np.sin(be)]])
            if abs(np.linalg.det(A)) < 1e-12:
                raise ValueError("a Notch needs two different angles")
            c = p + np.linalg.solve(A, q - p)[0] * A[:, 0]
            if min(np.hypot(*(c - p)), np.hypot(*(c - q))) < 1e-9 * np.hypot(*(q - p)):
                return [_Straight(p, q)], 0.5
            return [_Straight(p, c), _Straight(c, q)], 0.5
        if k == "Bar":
            d = q - p
            off = np.array([-d[1], d[0]]) / np.hypot(*d) * arg(0, np.hypot(*d))
            return [_Straight(p, p + off), _Straight(p + off, q + off), _Straight(q + off, q)], 0.5
        raise RoxieNotSupported(f"{self.where}: HyperLine of type '{k}'")

    def ends(self):
        s = np.prod([m for m in self.mirrors] or [(1.0, 1.0)], axis=0)
        return self.p * s, self.q * s

    def points(self, h, per_element, max_turn):
        """The line as a polygon from p to q: ``per_element`` edges per element where the file gives their number, edges of
        at most h otherwise, and never more than max_turn (rad) per edge of a curve."""
        try:
            pieces, half = self.pieces()
        except ValueError as e:
            raise ValueError(f"{self.where}: {e}") from None
        total = sum(c.length for c in pieces)
        out = []
        for c in pieces:
            n = per_element * self.n * c.length / total if self.n else c.length / h
            n = max(int(np.ceil(n - 1e-9)), int(np.ceil(c.turn / max_turn - 1e-9)), 1)
            out.append(c.at(_graded(n, half if len(pieces) == 1 else 0.5))[:-1])
        out.append(pieces[-1].at([1.0]))
        return np.vstack(out) * np.prod([m for m in self.mirrors] or [(1.0, 1.0)], axis=0)


# --------------------------------------------------------------------------------------------- the language
_TOKEN = re.compile(r"""(?P<skip>[ \t\r\f]+|--[^\n]*|\#[^\n]*) | (?P<nl>\n) | (?P<num>\d+\.\d+|\d+\.(?![xy]\b)|\d+|\.\d+)
                        | (?P<coord>\.[xy]\b) | (?P<id>[A-Za-z][A-Za-z0-9_]*) | (?P<str>"[^"\n]*") | (?P<eq>==) | (?P<op>.)""", re.VERBOSE)  # fmt: skip
_INCLUDE = re.compile(r"\binclude\(\s*([^)\s]+)\s*\)")
_M4 = re.compile(r"\b(define|undefine|ifdef|ifelse|dnl|eval|sinclude|changequote|divert|pushdef|popdef)\b\s*(\(|$)", re.MULTILINE)
_FUNC = dict(Sin=np.sin, Cos=np.cos, Tan=np.tan, Asin=np.arcsin, Acos=np.arccos, Atan=np.arctan, Sqrt=np.sqrt)


def _expand(path, seen=()):
    """The text with its includes, as (file, line number, text) per line. m4, which ROXIE runs first, leaves what follows
    a '#' alone and knows nothing of the comment sign '--': a file included behind '--' IS included, its first line only
    being part of the comment."""
    path = Path(path)
    if path.resolve() in seen:
        raise ValueError(f"{path} includes itself")
    if not path.is_file():
        raise FileNotFoundError(f"included file {path} does not exist")
    out = []
    for i, line in enumerate(path.read_text(errors="replace").split("\n"), 1):
        live = line.split("#", 1)[0]
        if _M4.search(live.split("--", 1)[0]):
            raise RoxieNotSupported(f"{path.name}:{i}: an m4 macro other than include(): run m4 on the file first")
        pos, parts = 0, [(path.name, i, "")]
        for m in _INCLUDE.finditer(live):
            parts[-1] = (*parts[-1][:2], parts[-1][2] + line[pos : m.start()])
            inner = _expand(path.parent / m.group(1), (*seen, path.resolve()))
            parts[-1] = (*parts[-1][:2], parts[-1][2] + inner[0][2])
            parts += inner[1:]
            pos = m.end()
        parts[-1] = (*parts[-1][:2], parts[-1][2] + line[pos:])
        out += parts
    return out


@dataclass
class IronGeometry:
    """What a .iron file describes, lengths in m: scalars, points, lines (by name), areas {name: (line names, material)},
    holes {area: [areas inside it]}."""

    name: str
    values: dict = field(default_factory=dict)
    points: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    areas: dict = field(default_factory=dict)
    holes: dict = field(default_factory=dict)

    @property
    def materials(self):
        """The magnetic ones, in the order of their region numbers (from 1)."""
        return sorted({m for _, m in self.areas.values() if m not in AIR})

    def outline(self, area, h, per_element=2, max_turn=MAX_TURN):
        """The closed polygon (n, 2) of an area, the last point not repeated."""
        chain = self._chain(area)
        if len(chain) == 1:
            return chain[0][0].points(h, per_element, max_turn)[:-1]
        pts = [(ln.points(h, per_element, max_turn), fwd) for ln, fwd in chain]
        return np.vstack([(q if fwd else q[::-1])[:-1] for q, fwd in pts])

    def _chain(self, area):
        """The lines of an area as (line, whether it runs from its first point to its second), in the order given."""
        names = self.areas[area][0]
        L = [self.lines[n] for n in names]
        if len(L) == 1:
            if not L[0].closed:
                raise ValueError(f"{L[0].where}: area {area} has one line, which is not closed")
            return [(L[0], True)]
        size = max(float(np.hypot(*(e[1] - e[0]))) for e in (ln.ends() for ln in L))
        near = lambda a, b: np.hypot(*(a - b)) < 1e-6 * size
        out, last = [], None
        for k, ln in enumerate(L):
            (p, q), (r, s) = ln.ends(), L[(k + 1) % len(L)].ends()
            fwd, back = near(q, r) or near(q, s), near(p, r) or near(p, s)
            if fwd and back:  # two lines between the same points: go on from where the last one ended
                fwd = last is None or near(p, last)
            elif not (fwd or back):
                raise ValueError(f"{ln.where}: the lines of area {area} do not close: line {names[k]} does not meet {names[(k + 1) % len(L)]}")
            last = q if fwd else p
            out.append((ln, fwd))
        return out

    def _set_half_circles(self, choice):
        """Which way every line is used first, and the side of the half circles (``read_iron``)."""
        first = {}
        for a, (names, _) in self.areas.items():
            for n, (ln, fwd) in zip(names, self._chain(a), strict=True):
                if not ln.sense:
                    ln.sense, first[n] = 1.0 if fwd else -1.0, a
        if choice == "roxie":
            return
        halves = [n for n, ln in self.lines.items() if ln.half_circle]
        table = {n: choice for n in halves if n in first} if isinstance(choice, str) else {}
        for n, c in ({} if isinstance(choice, str) else choice).items():
            hit = [m for m in halves if m == n or re.fullmatch(re.escape(n) + r"(_xxx|_yyy)+", m)]
            if not hit:
                raise KeyError(f"half_circles: '{n}' is not an Arc on a diameter (those are: {halves or 'none'})")
            table.update({m: c if isinstance(c, str) else (c[0], c[1] + m[len(n) :]) for m in hit if m not in choice or m == n})
        for n, c in table.items():
            side, area = (c, first.get(n)) if isinstance(c, str) else c
            if side not in ("in", "out"):
                raise ValueError(f"half_circles: '{side}' for {n}: 'in' (into the area that uses the line) or 'out'")
            if area not in self.areas or n not in self.areas[area][0]:
                raise KeyError(f"half_circles: line {n} is not one of area {area}")
            ln, poly = self.lines[n], []
            for other, fwd in self._chain(area):  # the area's sense, this line taken as its chord
                q = np.array(other.ends()) if other is ln or other.half_circle else other.points(np.inf, 1, np.pi / 4)
                poly.append((q if fwd else q[::-1])[:-1])
                if other is ln:
                    way = 1.0 if fwd else -1.0
            x, y = np.vstack(poly).T
            A = 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
            if abs(A) < 1e-9 * np.ptp(x) * np.ptp(y) or len(x) < 3:
                raise ValueError(f"half_circles: area {area} is nothing but the half circle {n} and its chord: both sides are outwards. Use a third keypoint")
            ln.side = (1.0 if side == "out" else -1.0) * np.sign(A) * way * ln.sense

    def mesh(self, h=None, per_element=2, mirror_x=0, mirror_y=0):
        """The iron as an ``IronMesh`` (needs gmsh), region k the k-th of ``materials``.
        h: the longest edge on lines without Lmesh and the longest triangle side (default a fortieth of the size);
        per_element: edges per element of a line with Lmesh: 2, because ROXIE's elements are quadratic and these linear.
        mirror_x, mirror_y: the parity of the potential on x = 0 and y = 0, as ``em2d.outline.mesh_outlines``."""
        from ..em2d.outline import mesh_outlines

        iron = [a for a, (_, m) in self.areas.items() if m not in AIR]
        if not iron:
            raise ValueError(f"{self.name} has no area of iron")
        ends = np.vstack([e for a in iron for n in self.areas[a][0] for e in self.lines[n].ends()])
        h = float(np.ptp(ends, axis=0).max()) / 40.0 if h is None else float(h)
        num = {m: k for k, m in enumerate(self.materials, 1)}
        out = lambda a: self.outline(a, h, per_element)
        return mesh_outlines([(out(a), [out(b) for b in self.holes.get(a, [])], num[self.areas[a][1]]) for a in iron], h, mirror_x, mirror_y)

    def laws(self, curves):
        """{region: law} for ``Iron``, from {material name: law} (``read_bhdata``)."""
        missing = [m for m in self.materials if m not in curves]
        if missing:
            raise KeyError(f"no B-H curve for {missing}")
        return {k: curves[m] for k, m in enumerate(self.materials, 1)}


class _Parser:
    def __init__(self, path, design, scale):
        self.g, self.design, self.scale = IronGeometry(Path(path).name), dict(design or {}), scale
        self.tok, self.i = [], 0
        for fname, no, text in _expand(path):
            for m in _TOKEN.finditer(text):
                if m.lastgroup not in ("skip", "nl"):
                    self.tok.append((m.lastgroup, m.group(), f"{fname}:{no}"))
        self.tok.append(("end", "", f"{Path(path).name}: end of file"))
        self.active = [True]

    # ---- tokens
    def peek(self, k=0):
        return self.tok[min(self.i + k, len(self.tok) - 1)]

    def take(self, want=None):
        t = self.tok[self.i]
        if want is not None and t[1] != want:
            raise SyntaxError(f"{t[2]}: '{want}' expected, '{t[1]}' found")
        self.i = min(self.i + 1, len(self.tok) - 1)
        return t

    def error(self, t, text):
        return SyntaxError(f"{t[2]}: {text}")

    # ---- expressions: a float or a point (2,)
    def expr(self):
        return self.binary(0)

    def binary(self, level):
        ops = (("+", "-"), ("*", "/"), ("^",))
        if level == 3:
            return self.unary()
        a = self.binary(level + 1)
        while self.peek()[1] in ops[level]:
            t = self.take()
            b = self.binary(level if t[1] == "^" else level + 1)
            pa, pb = isinstance(a, np.ndarray), isinstance(b, np.ndarray)
            if (t[1] in "+-" and pa != pb) or (t[1] == "*" and pa and pb) or (t[1] == "/" and pb) or (t[1] == "^" and (pa or pb)):
                raise self.error(t, f"'{t[1]}' between a number and a keypoint, or two keypoints, has no meaning")
            if not self.active[-1]:
                continue
            if t[1] == "/" and b == 0.0:
                raise self.error(t, "division by zero")
            a = a + b if t[1] == "+" else a - b if t[1] == "-" else a * b if t[1] == "*" else a / b if t[1] == "/" else float(a) ** b
        return a

    def unary(self):
        if self.peek()[1] == "-":  # binds tighter than '^' here: -2^2 is 4
            self.take()
            return -self.unary()
        if self.peek()[1] == "+":
            self.take()
            return self.unary()
        a = self.atom()
        while self.peek()[0] == "coord":
            t = self.take()
            if not isinstance(a, np.ndarray):
                raise self.error(t, f"'{t[1]}' of something that is not a keypoint")
            a = float(a["xy".index(t[1][1])])
        return a

    def atom(self):
        kind, s, _ = t = self.take()
        if kind == "num":
            return float(s)
        if s == "(":
            a = self.expr()
            self.take(")")
            return a
        if s == "[":
            a = self.expr()
            polar = self.take()[1]
            if polar not in (",", "@"):
                raise self.error(t, "a keypoint is [x, y] or [radius @ angle]")
            b = self.expr()
            self.take("]")
            return np.array([a, b]) if polar == "," else a * np.array([np.cos(b), np.sin(b)])
        if kind == "id":
            if s in _FUNC:
                self.take("(")
                a = self.expr()
                self.take(")")
                with np.errstate(invalid="ignore"):
                    v = float(_FUNC[s](a))
                if not np.isfinite(v) and self.active[-1]:
                    raise self.error(t, f"{s}({a:.6g}) has no value")
                return v
            if s == "Abs":  # of a keypoint: its distance from the origin
                self.take("(")
                a = self.expr()
                self.take(")")
                return float(np.hypot(*a)) if isinstance(a, np.ndarray) else abs(a)
            if s == "EllipKp":  # the point of an ellipse about the origin in the direction of an angle
                a, b, w = self.args(3)
                r = a * b / np.hypot(a * np.sin(w), b * np.cos(w))
                return r * np.array([np.cos(w), np.sin(w)])
            table = self.g.points if s.startswith("kp") else self.g.values
            if s in table:
                return table[s]
            if not self.active[-1]:
                return np.zeros(2) if s.startswith("kp") else 1.0
            raise self.error(t, f"'{s}' is not defined")
        raise self.error(t, f"'{s}' not understood")

    def args(self, n):
        self.take("(")
        out = [self.expr()]
        while self.peek()[1] == ",":
            self.take()
            out.append(self.expr())
        self.take(")")
        if len(out) != n:
            raise self.error(self.peek(), f"{n} arguments expected, {len(out)} found")
        return out

    def condition(self):
        a = self.conjunct()
        while self.peek()[1] in ("|", "&"):  # one level, from the left, as ROXIE reads them
            a = (a or self.conjunct()) if self.take()[1] == "|" else (self.conjunct() and a)
        return a

    def conjunct(self):
        s = self.peek()[1]
        if s == "!":
            self.take()
            return not self.conjunct()
        if s in ("TRUE", "FALSE"):
            return self.take()[1] == "TRUE"
        if s == "(":  # a condition in brackets, or an expression that starts with one
            at = self.i
            try:
                self.take()
                a = self.condition()
                self.take(")")
                if self.peek()[1] not in ("<", ">", "==", "+", "-", "*", "/", "^"):
                    return a
            except SyntaxError:
                pass
            self.i = at
        a, op, b = self.expr(), self.take(), self.expr()
        if op[1] not in ("<", ">", "=="):
            raise self.error(op, "a comparison (<, >, ==) expected")
        return a < b if op[1] == "<" else a > b if op[1] == ">" else a == b

    # ---- statements
    def run(self):
        while self.peek()[0] != "end":
            s = self.peek()[1]
            if s == ";":
                self.take()
            elif s in ("if", "else", "endif"):
                t = self.take()
                if s == "if":
                    outer = self.active[-1]
                    c = self.condition()
                    self.active.append(outer and c)
                elif len(self.active) == 1:
                    raise self.error(t, f"'{s}' without 'if'")
                elif s == "else":
                    self.active[-1] = self.active[-2] and not self.active[-1]
                else:
                    self.active.pop()
            else:
                self.statement()
                if self.peek()[0] != "end":
                    self.take(";")
        if len(self.active) > 1:
            raise self.error(self.peek(), "'if' without 'endif'")
        return self.g

    def statement(self):
        g, on, t = self.g, self.active[-1], self.take()
        s = t[1]
        if s in ("HyperMesh", "NoMesh"):
            return
        if s in ("MirrorX", "Mirrorx", "MirrorY", "Mirrory"):
            if on:
                self.mirror(*(("_yyy", (1.0, -1.0)) if s[-1] in "xX" else ("_xxx", (-1.0, 1.0))))
            return
        if s == "Lmesh":
            self.take("(")
            ln = self.known(g.lines, "line")
            self.take(",")
            n = self.expr()
            self.take(")")
            if on:
                g.lines[ln].n = int(n)
            return
        if s == "HyperHoleOf":
            self.take("(")
            a = self.known(g.areas, "area")
            self.take(",")
            b = self.known(g.areas, "area")
            self.take(")")
            if on:
                g.holes.setdefault(b, []).append(a)
            return
        dv = s == "dv"
        if dv:
            s = self.take()[1]
        if t[0] != "id" or self.peek()[1] != "=":
            raise RoxieNotSupported(f"{t[2]}: statement '{s}'")
        self.take("=")
        if s.startswith("ln"):
            self.line(s, t, on)
        elif s.startswith("ar"):
            self.area(s, t, on)
        else:
            v = self.expr()
            if s.startswith("kp") != isinstance(v, np.ndarray):
                raise self.error(t, f"'{s}' must be a {'keypoint' if s.startswith('kp') else 'number'} (names that start with kp are keypoints)")
            if on:
                (g.points if s.startswith("kp") else g.values)[s] = float(self.design[s]) if dv and s in self.design else v

    def known(self, table, what):
        t = self.take()
        if t[1] not in table and self.active[-1]:
            raise self.error(t, f"{what} '{t[1]}' is not defined")
        return t[1]

    def line(self, name, t, on):
        cmd = self.take()
        if cmd[1] not in ("HyperLine", "Line", "Arc", "Ellipse"):
            raise RoxieNotSupported(f"{cmd[2]}: line command '{cmd[1]}'")
        self.take("(")
        a = [self.expr()]
        self.take(",")
        a.append(self.expr())
        kind, rest = None, []
        while self.peek()[1] == ",":
            self.take()
            if self.peek()[0] == "str":
                kind = self.take()[1][1:-1]
            else:
                rest.append(self.expr())
        self.take(")")
        if not all(isinstance(v, np.ndarray) for v in a):
            raise self.error(cmd, "a line goes from keypoint to keypoint")
        if cmd[1] == "Ellipse":
            kind = "Interpolation"
        elif cmd[1] == "Line":
            kind = "Line"
        elif cmd[1] == "Arc":  # the old command bulges to the other side than HyperLine's, always the shorter way
            kind, a = "Arc", a[::-1]
        if kind is None:
            raise self.error(cmd, 'a HyperLine needs its type, "Line", "Arc", ...')
        if on:
            ln = _Line(kind, a[0] * self.scale, a[1] * self.scale, [v * self.scale if isinstance(v, np.ndarray) else v for v in rest], t[2], unit=self.scale)
            lengths = dict(Arc=1, EllipticArc=2, Bar=1).get(kind, 0)  # how many of the numbers are lengths
            if not any(isinstance(v, np.ndarray) for v in rest):
                ln.args = [v * self.scale if k < lengths else v for k, v in enumerate(rest)]
            self.g.lines[name] = ln

    def area(self, name, t, on):
        cmd = self.take()
        if cmd[1] not in ("HyperArea", "Area"):
            raise RoxieNotSupported(f"{cmd[2]}: area command '{cmd[1]}'")
        self.take("(")
        lines, mat = [], "BH_air"
        while True:
            s = self.peek()[1]
            if s.startswith("BH"):
                mat = self.take()[1]
            elif s.startswith("ln"):
                lines.append(self.known(self.g.lines, "line"))
            else:
                raise RoxieNotSupported(f"{self.peek()[2]}: '{s}' in an area (lines and a BH material expected)")
            if self.take()[1] != ",":
                break
        self.i -= 1
        self.take(")")
        if on:
            if not lines:
                raise self.error(t, f"area '{name}' has no lines")
            self.g.areas[name] = (lines, mat)

    def mirror(self, tail, m):
        """Everything there is, once more on the other side, under the name with ``tail``."""
        from copy import copy

        g = self.g
        for n, p in list(g.points.items()):
            g.points[n + tail] = p * m
        for n, ln in list(g.lines.items()):
            c = copy(ln)
            c.mirrors = (*ln.mirrors, m)
            g.lines[n + tail] = c
        for n, (lines, mat) in list(g.areas.items()):
            g.areas[n + tail] = ([x + tail for x in lines[::-1]], mat)
        for n, inner in list(g.holes.items()):
            g.holes[n + tail] = [x + tail for x in inner]


def read_iron(path, design=None, scale=1.0, half_circles="roxie"):
    """The geometry in a .iron file and the files it includes (looked for beside the file that names them).
    design: {name: value} for variables declared with ``dv``, which a .data file can set. scale: the file's unit of length
    in m (1e-3 where the .data file says that the iron is in mm).

    half_circles: an Arc given by its radius between two points ON A DIAMETER can be either half. "roxie" draws what ROXIE
    draws, which hangs on rounding, and warns, or raises where ROXIE refuses. "in": into the area that uses the line, a notch cut out of it; "out": a
    bulge added to it. For all such lines, or per line: {"ln1": "in", "ln2": "out"}; mirrored copies follow. The area is the
    first in the file that uses the line; where two areas share it, name the one that is meant: {"ln1": ("in", "ar2")}.
    In the file itself a third keypoint instead of the radius settles it, for ROXIE too."""
    g = _Parser(path, design, float(scale)).run()
    g._set_half_circles(half_circles)
    return g


def read_bhdata(path, names=None):
    """{name: BHCurve} of a ROXIE .bhdata file: per curve its name, the number of points and the filling factor, and the
    points B (T), H (A/m) of the solid steel (what follows on a line, or after the last point, is comment). names: only
    these; a curve asked for that is not there or is not a curve raises. Without names those are left out."""
    rows = [r.split() for r in Path(path).read_text(errors="replace").split("\n") if r.strip()]
    start = {r[0]: i for i, r in reversed(list(enumerate(rows))) if r[0].startswith("BH")}  # the first of a name counts
    out = {}
    for name in start if names is None else names:
        if name not in start:
            raise KeyError(f"no B-H curve '{name}' in {path}")
        i = start[name]
        try:
            n, pack = int(rows[i + 1][0]), float(rows[i + 1][1]) if len(rows[i + 1]) > 1 else 1.0
            B, H = np.array([[float(v) for v in r[:2]] for r in rows[i + 2 : i + 2 + n]]).T
            if len(B) != n:
                raise ValueError(f"{n} points announced, {len(B)} there")
            out[name] = BHCurve(B, H, source=f"ROXIE {Path(path).name}, {name}", name=name, pack=pack)
        except (ValueError, IndexError) as e:
            if names is not None:
                raise ValueError(f"{path}: curve '{name}': {e}") from None
    return out
