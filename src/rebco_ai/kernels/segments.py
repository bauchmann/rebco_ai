"""Vector potential and flux density of straight current segments, in closed form, and coils made of them.

    A(x) = mu0 I / (4 pi) u ln((R1 + R2 + L) / (R1 + R2 - L)),      u: unit vector of the segment, L its length
    B(x) = mu0 I / (4 pi) (l x r1) (R1 + R2) / (R1 R2 (R1 R2 + r1 . r2)),   r1, r2: from its ends to x

A thick winding is a bundle of filaments at Gauss-Legendre points of its cross-section, with the weights as
current fractions: spectral in the far field, and only there (a point inside or next to the winding sees the
filaments). ``Coil`` is what a 3D model takes as a source that is not a uniform field.

Ported from ``striation/coil.py`` of the research code (SI throughout; same arithmetic).
"""

import numba as nb
import numpy as np

__all__ = ["Coil", "circular_loop", "field_on_segments", "inductance_matrix", "mutual_inductance", "racetrack_rect", "segment_AB", "segment_B", "self_inductance"]


@nb.njit(parallel=True, cache=True, fastmath=True)
def segment_AB(S0, S1, I, X, want_B):
    """A (V s / m) and B (T) at the points X (n, 3) of the segments S0 -> S1 (m, 3) with currents I (m,) in A.
    B is zero if want_B is False."""
    n, m = len(X), len(S0)
    A = np.zeros((n, 3))
    B = np.zeros((n, 3))
    for q in nb.prange(n):
        ax = 0.0
        ay = 0.0
        az = 0.0
        bx = 0.0
        by = 0.0
        bz = 0.0
        for s in range(m):
            lx = S1[s, 0] - S0[s, 0]
            ly = S1[s, 1] - S0[s, 1]
            lz = S1[s, 2] - S0[s, 2]
            L = np.sqrt(lx * lx + ly * ly + lz * lz)
            r1x = X[q, 0] - S0[s, 0]
            r1y = X[q, 1] - S0[s, 1]
            r1z = X[q, 2] - S0[s, 2]
            r2x = X[q, 0] - S1[s, 0]
            r2y = X[q, 1] - S1[s, 1]
            r2z = X[q, 2] - S1[s, 2]
            R1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
            R2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
            g = I[s] * np.log((R1 + R2 + L) / (R1 + R2 - L + 1e-300)) / L
            ax += g * lx
            ay += g * ly
            az += g * lz
            if want_B:
                f = I[s] * (R1 + R2) / (R1 * R2 * (R1 * R2 + r1x * r2x + r1y * r2y + r1z * r2z) + 1e-300)
                bx += f * (ly * r1z - lz * r1y)
                by += f * (lz * r1x - lx * r1z)
                bz += f * (lx * r1y - ly * r1x)
        A[q, 0] = ax
        A[q, 1] = ay
        A[q, 2] = az
        B[q, 0] = bx
        B[q, 1] = by
        B[q, 2] = bz
    return A * 1e-7, B * 1e-7


@nb.njit(parallel=True, cache=True)
def segment_B(S0, S1, I, X, skip):
    """B (T) at the points X (n, 3) of the segments S0 -> S1 (m, 3) with currents I (m,) in A, the segment
    ``skip[q]`` left out at point q (-1: none). For points ON the conductor: a point on a segment's own axis has
    no field from it, and the closed form there is 0 / 0 (round-off decides what comes out), so the segment a
    point belongs to is named and not evaluated."""
    n, m = len(X), len(S0)
    B = np.zeros((n, 3))
    for q in nb.prange(n):
        bx = 0.0
        by = 0.0
        bz = 0.0
        own = skip[q]
        for s in range(m):
            if s == own:
                continue
            lx = S1[s, 0] - S0[s, 0]
            ly = S1[s, 1] - S0[s, 1]
            lz = S1[s, 2] - S0[s, 2]
            r1x = X[q, 0] - S0[s, 0]
            r1y = X[q, 1] - S0[s, 1]
            r1z = X[q, 2] - S0[s, 2]
            r2x = X[q, 0] - S1[s, 0]
            r2y = X[q, 1] - S1[s, 1]
            r2z = X[q, 2] - S1[s, 2]
            R1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
            R2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
            f = I[s] * (R1 + R2) / (R1 * R2 * (R1 * R2 + r1x * r2x + r1y * r2y + r1z * r2z) + 1e-300)
            bx += f * (ly * r1z - lz * r1y)
            by += f * (lz * r1x - lx * r1z)
            bz += f * (lx * r1y - ly * r1x)
        B[q, 0] = bx
        B[q, 1] = by
        B[q, 2] = bz
    return B * 1e-7


def field_on_segments(S0, S1, I, own=None):
    """(points, B): the field (T) ON the conductor of the segments S0 -> S1 (m, 3) with currents I (m,) in A, at
    the middle of each segment of ``own`` (indices; default all), from all segments but that one. For a peak
    field or a load line on a strand drawn as a line: the segment's own field is zero on its axis and is left
    out by its index, with no averaging over points beside the strand, and never at a corner between two
    segments, where the neighbours' fields do not cancel. The other segments of the same strand stay in: they
    are its curvature's field, which grows as the logarithm of 1 / (segment length) (KNOWN_ISSUES 0.122.62).
    Several coils: concatenate their segments. ``coils.WindingField`` does this for conductors on paths, with
    margins."""
    S0, S1 = np.ascontiguousarray(S0, float), np.ascontiguousarray(S1, float)
    I = np.ascontiguousarray(np.broadcast_to(np.asarray(I, float), (len(S0),)))
    own = np.arange(len(S0), dtype=np.int64) if own is None else np.ascontiguousarray(np.asarray(own, np.int64).reshape(-1))
    X = np.ascontiguousarray(0.5 * (S0[own] + S1[own]))
    return X, segment_B(S0, S1, I, X, own)


class Coil:
    """Segments S0 -> S1 (m, 3) in metres carrying the currents I (m,) when the coil's current is 1 A (for a
    winding of N turns in series modelled by one filament: N; for a bundle of filaments: N times the weights).
    ``A(X)``, ``B(X)``: per ampere of coil current, at points X (n, 3)."""

    def __init__(self, S0, S1, I, name="coil"):
        self.S0, self.S1 = np.ascontiguousarray(S0, float), np.ascontiguousarray(S1, float)
        self.I = np.ascontiguousarray(np.broadcast_to(np.asarray(I, float), (len(self.S0),)))
        self.name = name

    def A(self, X):
        return segment_AB(self.S0, self.S1, self.I, np.ascontiguousarray(X, float), False)[0]

    def B(self, X):
        """Per ampere, by the closed form of B alone (``segment_B``): half the cost of computing A with it."""
        X = np.ascontiguousarray(X, float)
        return segment_B(self.S0, self.S1, self.I, X, np.full(len(X), -1, np.int64))

    def info(self):
        return dict(name=self.name, segments=len(self.S0), filament_length_m=float(np.linalg.norm(self.S1 - self.S0, axis=1).sum()))


def mutual_inductance(a, b):
    """Mutual inductance (H) of two coils of segments: the flux of b through a, the line integral of b's vector
    potential along a's segments (midpoint rule on each segment: for coils that do not touch)."""
    Xm = 0.5 * (a.S0 + a.S1)
    return float(np.sum(b.A(Xm) * (a.S1 - a.S0) * a.I[:, None]))


def self_inductance(coil, gmr, nq=5):
    """Self-inductance (H) of a coil of segments in the thin-wire approximation: the flux of its own vector
    potential through the line displaced sideways by ``gmr``, the geometric mean radius of the wire's
    cross-section (0.7788 times the radius of a round wire with uniform current). The research code's
    ``volT_circuit.coil_inductance``."""
    xg, wg = np.polynomial.legendre.leggauss(nq)
    d = coil.S1 - coil.S0
    L = np.linalg.norm(d, axis=1)
    perp = np.where((np.abs(d[:, 2]) < 0.9 * L)[:, None], np.column_stack([-d[:, 1], d[:, 0], np.zeros(len(d))]), np.column_stack([np.zeros(len(d)), -d[:, 2], d[:, 1]]))
    perp /= np.linalg.norm(perp, axis=1)[:, None]
    out = 0.0
    for x_, w_ in zip(xg, wg, strict=True):
        X = coil.S0 + 0.5 * (x_ + 1.0) * d + gmr * perp
        out += 0.5 * w_ * float(np.sum(coil.A(X) * d * coil.I[:, None]))
    return out


def inductance_matrix(coils, gmr):
    """Inductance matrix (H) of coils of segments: ``self_inductance`` with the geometric mean radius gmr (a
    number or one per coil) on the diagonal, ``mutual_inductance`` off it."""
    n = len(coils)
    g = np.broadcast_to(np.asarray(gmr, float), (n,))
    Lm = np.zeros((n, n))
    for i in range(n):
        Lm[i, i] = self_inductance(coils[i], g[i])
        for j in range(i + 1, n):
            Lm[i, j] = Lm[j, i] = mutual_inductance(coils[i], coils[j])
    return Lm


def circular_loop(radius, center=(0.0, 0.0, 0.0), axis=2, turns=1.0, n=360, name="loop"):
    """A circle as a polygon of n segments whose area equals the circle's: the moment, and with it the far
    field, is exact, and the field on the axis is right to fourth order in 1 / n (2e-10 for n = 360,
    measured). The current runs counter-clockwise seen from the positive ``axis``."""
    th = np.linspace(0.0, 2.0 * np.pi, n + 1)
    r = radius * np.sqrt(2.0 * np.pi / (n * np.sin(2.0 * np.pi / n)))
    a, b = [(1, 2), (2, 0), (0, 1)][axis]
    P = np.zeros((n + 1, 3))
    P[:, a], P[:, b] = r * np.cos(th), r * np.sin(th)
    P += np.asarray(center, float)
    return Coil(P[:-1], P[1:], turns, name=name)


def racetrack_rect(center, Lx, Ly, r_out, width, z0, height, turns=1.0, nw=4, nh=10, darc_deg=2.0, name="racetrack"):
    """A winding with a rounded-rectangle outline in a plane z = const: outer extent Lx x Ly centred at
    ``center`` (x, y), outer corner radius r_out, radial width ``width``, from z0 to z0 + height; ``turns``
    ampere-turns per ampere, counter-clockwise seen from +z. Filaments at Gauss-Legendre points, nw across the
    width and nh over the height; arcs in steps of darc_deg degrees."""
    xg, wg = np.polynomial.legendre.leggauss(nw)
    xh, wh = np.polynomial.legendre.leggauss(nh)
    S0, S1, I = [], [], []
    cx, cy = center
    for a, wa in zip(xg, wg, strict=True):
        r = r_out - (a + 1.0) / 2.0 * width
        hx, hy = Lx / 2.0 - r_out, Ly / 2.0 - r_out
        pts = []
        for ccx, ccy, th0 in ((hx, -hy, -np.pi / 2), (hx, hy, 0.0), (-hx, hy, np.pi / 2), (-hx, -hy, np.pi)):
            k = max(2, int(np.ceil(90.0 / darc_deg)))
            th = th0 + np.linspace(0.0, np.pi / 2, k + 1)
            pts += list(zip(cx + ccx + r * np.cos(th), cy + ccy + r * np.sin(th), strict=True))
        P = np.array(pts)
        P = np.vstack([P, P[:1]])
        for b, wb in zip(xh, wh, strict=True):
            z = z0 + (b + 1.0) / 2.0 * height
            S0.append(np.column_stack([P[:-1], np.full(len(P) - 1, z)]))
            S1.append(np.column_stack([P[1:], np.full(len(P) - 1, z)]))
            I.append(np.full(len(P) - 1, turns * wa * wb / 4.0))
    S0, S1, I = np.vstack(S0), np.vstack(S1), np.concatenate(I)
    keep = np.linalg.norm(S1 - S0, axis=1) > 1e-12
    return Coil(S0[keep], S1[keep], I[keep], name=name)
