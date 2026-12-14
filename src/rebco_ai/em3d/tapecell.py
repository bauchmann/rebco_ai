# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 CERN
"""The filaments of one cross-section of a striated tape, solved together (docs/dev/ANISOTROPIC_SHEET.md,
"Transport current at low field", 2026-12-14).

EXPERIMENTAL, and NOT yet joined to ``StriatedSheet``: this is the kernel only, with its test against the 2D
solver. ``striated.FilamentCell`` holds one filament and takes its neighbours to be in its own state; with
transport current at low field they are not (an edge filament is saturated over most of its width, its neighbour
carries half of that with two small peaks), and the loss of the edge filaments is 19 % high. Here the nf
filaments of a tape carry their actual profiles and see each other through the exact kernel of straight parallel
strips, -(mu0 / 2 pi) ln|u|: no images, no mixing.

    TapeCell     nf filaments of width wf with grooves g: geometry and the kernel between all their elements
    RowStates    the profiles of ns such rows (the stations along a tape) and one implicit step of all of them

Per filament f the stream function theta_f(y) has K = d theta / dy, with theta_f = -+ a Km_f / 2 at its edges
(the filament carries the current of its period, a Km_f; the grooves carry none), and

    E(y) + dA/dt - (y - y_f) dBn_f/dt = E0_f        (uniform over filament f)

with A the potential of ALL filaments' currents and Bn_f a normal field given per filament (what is not the
row's own). The potential of a row with a net current has a constant that depends on the unit of length; it
drops out of the profiles and stays in E0, where the model that uses this has to take out its own share of it.
"""

import math

import numba as nb
import numpy as np

from .striated import MU0, _log_pairs

__all__ = ["RowStates", "TapeCell"]


class TapeCell:
    """wf, g: filament and groove width (m). nf: filaments. n: elements across a filament, graded to its edges.

    y (n + 1,), h, ym (n,): nodes, sizes and midpoints of one filament about its centre; centre (nf,): the
    filaments' centres across the tape, about the tape's; G (nf n, nf n): the mean vector potential on element
    e of filament f (row f n + e) per unit current density on element e' of filament f'."""

    def __init__(self, wf, g, nf, n=16):
        self.wf, self.g, self.a, self.nf, self.n = float(wf), float(g), float(wf + g), int(nf), int(n)
        self.y = 0.5 * self.wf * np.sin(0.5 * np.pi * np.linspace(-1.0, 1.0, self.n + 1))
        self.h, self.ym = np.diff(self.y), 0.5 * (self.y[1:] + self.y[:-1])
        self.centre = (np.arange(self.nf) - 0.5 * (self.nf - 1)) * self.a
        y0 = (self.centre[:, None] + self.y[None, :-1]).ravel()
        y1 = (self.centre[:, None] + self.y[None, 1:]).ravel()
        self.G = np.ascontiguousarray(-(MU0 / (2.0 * np.pi)) * _log_pairs(y0, y1) / (y1 - y0)[:, None])


@nb.njit(cache=True)
def _row_one(y, h, ym, G, a, th, Km, Ky, dBn, dt, Kc, Ec, nexp, A_old, out):
    """One row, one implicit Euler step. th (nf, n + 1): theta, in and out. Km, Ky, dBn (nf,): the macro current
    along the filaments, the crossing current and the change of the normal field, per filament. Kc (nf, n).
    A_old (nf, n): the potential at the start of the step, in and out. out (nf, 5): E0, the moment per period
    about the filament's centre, the dissipation per area, the filament's resistance to a crossing current,
    Newton iterations (negative: not converged)."""
    nf, n = th.shape[0], len(h)
    N, M = nf * n, nf * (n - 1)
    Kcm = Kc.max()
    for f in range(nf):  # start: the old profile plus the change of the linear part
        lin_old = (th[f, n] - th[f, 0]) / a
        for i in range(n + 1):
            th[f, i] += (Km[f] - lin_old) * y[i] * a / (y[n] - y[0])
        th[f, 0], th[f, n] = -0.5 * a * Km[f], 0.5 * a * Km[f]
    k, q, dE, A = np.empty(N), np.empty(N), np.empty(N), np.empty(N)
    J, r, step = np.empty((M, M)), np.empty(M), np.zeros(M)
    Qt = np.empty((N, nf * (n + 1)))
    its, ok, fprev, lam, scale = 0, False, 1e300, 1.0, 0.0
    for _ in range(300):
        for f in range(nf):
            for e in range(n):
                k[f * n + e] = (th[f, e + 1] - th[f, e]) / h[e]
        for u in range(N):
            v = 0.0
            for w in range(N):
                v += G[u, w] * k[w]
            A[u] = v
        for f in range(nf):
            for e in range(n):
                u = f * n + e
                s = math.sqrt(k[u] * k[u] + Ky[f] * Ky[f])
                if s > 0.0:
                    p = Ec / Kc[f, e] * (s / Kc[f, e]) ** (nexp - 1.0)
                    E = p * k[u]
                    dE[u] = p * (1.0 + (nexp - 1.0) * k[u] * k[u] / (s * s))
                else:
                    E, dE[u] = 0.0, 0.0
                q[u] = E + (A[u] - A_old[f, e]) / dt - dBn[f] / dt * ym[e]
        f0, scale = 0.0, 0.0
        for f in range(nf):
            for i in range(1, n):
                u = f * n + i
                r[f * (n - 1) + i - 1] = q[u - 1] - q[u]
                f0 += (q[u - 1] - q[u]) ** 2
                scale += q[u - 1] * q[u - 1] + q[u] * q[u]
            scale += (dBn[f] / dt * a) ** 2
        f0, scale = math.sqrt(f0), math.sqrt(scale) + Ec * 1e-12
        if its > 0 and f0 > fprev and lam > 1e-4:  # the step made it worse: go back half of it
            lam *= 0.5
            for f in range(nf):
                for i in range(1, n):
                    th[f, i] -= lam * step[f * (n - 1) + i - 1]
            continue
        if f0 < 1e-12 * scale or (its > 0 and f0 < 1e-9 * scale and f0 > 0.5 * fprev):
            ok = True
            break
        fprev = f0
        for u in range(N):  # dq_u / d theta of filament g, node j
            for g in range(nf):
                for j in range(n + 1):
                    v = 0.0
                    if j >= 1:
                        v += G[u, g * n + j - 1] / h[j - 1]
                    if j < n:
                        v -= G[u, g * n + j] / h[j]
                    Qt[u, g * (n + 1) + j] = v / dt
            f, e = u // n, u % n
            Qt[u, f * (n + 1) + e + 1] += dE[u] / h[e]
            Qt[u, f * (n + 1) + e] -= dE[u] / h[e]
        for f in range(nf):
            for i in range(1, n):
                u = f * n + i
                for g in range(nf):
                    for j in range(1, n):
                        c = g * (n + 1) + j
                        J[f * (n - 1) + i - 1, g * (n - 1) + j - 1] = Qt[u - 1, c] - Qt[u, c]
        step = np.linalg.solve(J, -r)
        lam = 1.0
        for f in range(nf):  # no element further than 2 Kc past where it stands in one iteration
            for e in range(n):
                lo = step[f * (n - 1) + e - 1] if e >= 1 else 0.0
                hi = step[f * (n - 1) + e] if e < n - 1 else 0.0
                dk = abs(hi - lo) / h[e]
                if dk * lam > 2.0 * Kcm:
                    lam = 2.0 * Kcm / dk
        for f in range(nf):
            for i in range(1, n):
                th[f, i] += lam * step[f * (n - 1) + i - 1]
        its += 1
    for f in range(nf):
        for e in range(n):
            k[f * n + e] = (th[f, e + 1] - th[f, e]) / h[e]
    for u in range(N):
        v = 0.0
        for w in range(N):
            v += G[u, w] * k[w]
        A[u] = v
    for f in range(nf):
        wsum, E0, Mc, P, Ry = 0.0, 0.0, 0.0, 0.0, 0.0
        for e in range(n):
            u = f * n + e
            s = math.sqrt(k[u] * k[u] + Ky[f] * Ky[f])
            p = Ec / Kc[f, e] * (s / Kc[f, e]) ** (nexp - 1.0) if s > 0.0 else 0.0
            E0 += h[e] * (p * k[u] + (A[u] - A_old[f, e]) / dt - dBn[f] / dt * ym[e])
            wsum += h[e]
            Mc += h[e] * 0.5 * (th[f, e] + th[f, e + 1])
            P += h[e] * p * (k[u] * k[u] + Ky[f] * Ky[f])
            Ry += h[e] * p
            A_old[f, e] = A[u]
        out[f, 0], out[f, 1], out[f, 2], out[f, 3], out[f, 4] = E0 / wsum, Mc / a, P / a, Ry / a, its if ok else -its


@nb.njit(parallel=True, cache=True)
def _rows(y, h, ym, G, a, th, Km, Ky, dBn, dt, Kc, Ec, nexp, A_old, out):
    for s in nb.prange(th.shape[0]):
        _row_one(y, h, ym, G, a, th[s], Km[s], Ky[s], dBn[s], dt, Kc[s], Ec, nexp, A_old[s], out[s])


class RowStates:
    """The rows of ns stations of a tape: profiles theta (ns, nf, n + 1) and potentials A (ns, nf, n)."""

    def __init__(self, cell, ns):
        self.cell, self.ns = cell, int(ns)
        self.theta, self.A = np.zeros((ns, cell.nf, cell.n + 1)), np.zeros((ns, cell.nf, cell.n))

    def step(self, Km, Ky, dBn, dt, Kc, Ec, nexp, commit=False):
        """One implicit step of every row from the stored state. Km, Ky, dBn: (ns, nf) or what broadcasts to it;
        Kc: a number, (ns, nf) or (ns, nf, n). Returns out (ns, nf, 5): E0, the moment per period, the dissipation
        per area, the resistance to a crossing current, iterations (negative: the row's Newton did not
        converge). commit=True stores the new state."""
        c = self.cell
        f = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), (self.ns, c.nf)))
        Kc = np.asarray(Kc, float)
        Kc3 = np.ascontiguousarray(np.broadcast_to(Kc if Kc.ndim == 3 else Kc.reshape(Kc.shape + (1,) * (3 - Kc.ndim)) if Kc.ndim else Kc, (self.ns, c.nf, c.n)))
        th, A = self.theta.copy(), self.A.copy()
        out = np.zeros((self.ns, c.nf, 5))
        _rows(c.y, c.h, c.ym, c.G, c.a, th, f(Km), f(Ky), f(dBn), float(dt), Kc3, float(Ec), float(nexp), A, out)
        if commit:
            self.theta, self.A = th, A
        return out

    def profile(self, s=0):
        """The current density along the filaments of station s, (nf, n), at the element midpoints."""
        return np.diff(self.theta[s], axis=1) / self.cell.h[None, :]
