# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 CERN
"""A striated tape as an anisotropic sheet with a filament cell (docs/dev/ANISOTROPIC_SHEET.md, DECISIONS D38).

EXPERIMENTAL: a first build, at a fixed step (implicit Euler or BDF2, 0.76.0); dense or on a compressed model. Kc a constant, or the model's Kc(B, angle) at
every point of every filament (0.74.0).
Its place is the verification of the formulation (cases A and B of that note), not a production run.

    FilamentCell     one filament of width wf in a row of period a = wf + g: geometry and the kernel of the row
    cell_step        one implicit step of every cell: the filament's current profile, driven by the macro
                     current along the filament, the current across it and the change of the macro normal field
    StriatedSheet    the macro problem on a ``Model3D``'s operators, with one cell per macro triangle
    cells_across     the cells of a macro mesh whose columns do not follow the filaments
    edge_columns     columns across a tape that are narrow at its edges, where the macro mesh needs them
    filament_groups  the triangles of such columns that stand for one filament, to be driven together
    filament_direction   the filaments' direction per triangle as the mesh has it (its lines along the tape)

Coordinates per macro triangle: s along the filaments, n the mesh normal, y = n x s across. The model writes the
sheet current as K = g x n (``Model3D.g``), so K_s = g . y and K_y = -g . s, and a field E enters the weak form as
E_s y - E_y s. In the cell the stream function theta(y) has K = d theta / d y, and

    E(y) + dA_cell/dt - y dBn/dt = E0        (uniform over the filament)

with A_cell the vector potential of the row of the cell's fluctuation K - Km (zero net current, the groove
included with -Km) and Bn the macro normal field, which enters as A = -Bn y.
"""

import math
import time

import numba as nb
import numpy as np

from ..linalg.factor import CholmodFactor, factorize, have_cholmod, splu, use_dense
from ..linalg.linesearch import backtrack
from ..linalg.precond import KeptPreconditioner
from ..linalg.stall import Stall
from ..linalg.stepctl import bdf2_as_euler

MU0 = 4e-7 * np.pi


def _F(u):
    """Second antiderivative of ln|u|."""
    u = np.asarray(u, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(u == 0.0, 0.0, 0.5 * u * u * np.log(np.abs(u)) - 0.75 * u * u)


def _log_pairs(y0, y1, shift=0.0):
    """int_e int_f ln|y - y' - shift| dy' dy for all pairs of the segments [y0, y1]."""
    a1, a2 = y0[:, None], y1[:, None]
    b1, b2 = y0[None, :] + shift, y1[None, :] + shift
    return -(_F(a2 - b2) - _F(a2 - b1) - _F(a1 - b2) + _F(a1 - b1))


class FilamentCell:
    """wf, g: filament and groove width (m). n: elements across the filament, graded towards its edges.
    kind: "periodic" (a row without end: the kernel -(mu0 / 2 pi) ln|2 sin(pi u / a)|, by its Fourier series) or
    "isolated" (no neighbours: -(mu0 / 2 pi) ln|u|). ``mix`` between 0 and 1 blends the two (1: periodic), for an
    edge filament, whose neighbours are on one side only: 0.5 is the row's interaction energy counted on one side.

    y (n + 1,) nodes, h, ym (n,) element sizes and midpoints; Mff (n, n): the mean vector potential on filament
    element e per unit current density on element f; c (n,): the same per unit macro current density Km (the
    fluctuation carries -Km everywhere, the two half grooves included). Bff (n, n), cB (n,): the same for the
    cell's own normal flux density, which Kc(B) takes beside the macro field."""

    def __init__(self, wf, g, n=16, kind="periodic", mix=None, terms=4000):
        self.wf, self.g, self.a, self.n = float(wf), float(g), float(wf + g), int(n)
        self.y = 0.5 * self.wf * np.sin(0.5 * np.pi * np.linspace(-1.0, 1.0, self.n + 1))
        self.h, self.ym = np.diff(self.y), 0.5 * (self.y[1:] + self.y[:-1])
        mix = (1.0 if kind == "periodic" else 0.0) if mix is None else float(mix)
        if kind not in ("periodic", "isolated") or not 0.0 <= mix <= 1.0:
            raise ValueError("kind is 'periodic' or 'isolated', mix between 0 and 1")
        self.kind, self.mix = kind, mix
        # all elements of one period: the left half groove, the filament, the right half groove
        y0 = np.concatenate([[-0.5 * self.a], self.y[:-1], [0.5 * self.wf]])
        y1 = np.concatenate([[-0.5 * self.wf], self.y[1:], [0.5 * self.a]])
        hh = y1 - y0
        ok = hh > 0.0
        iso = -(MU0 / (2.0 * np.pi)) * _log_pairs(y0, y1)
        m = np.arange(1, terms + 1)[:, None]
        q = 2.0 * np.pi * m / self.a
        cm = (np.exp(1j * q * y1[None, :]) - np.exp(1j * q * y0[None, :])) / (1j * q)  # (terms, ne)
        per = (MU0 / (2.0 * np.pi)) * np.einsum("me,mf->ef", cm / m, cm.conj()).real
        # the series' tail, sum over m > terms of |c_e c_f| / m, is below 4 / (q_1^2 terms^2): 1e-8 of a^2 at 4000
        Mk = (mix * per + (1.0 - mix) * iso) / np.where(ok, hh, 1.0)[:, None]
        Mk[~ok] = 0.0
        Mk[:, ~ok] = 0.0
        self.Mff = np.ascontiguousarray(Mk[1:-1, 1:-1])
        self.c = np.ascontiguousarray(-Mk[1:-1, :] @ np.ones(len(hh)))
        # the cell's own normal flux density, mean over a filament element: Bn = -dA/dy, from A at the nodes
        G = lambda u: np.where(u == 0.0, 0.0, u * np.log(np.abs(np.where(u == 0.0, 1.0, u))) - u)
        yi = self.y[:, None]
        An_iso = -(MU0 / (2.0 * np.pi)) * (G(yi - y0[None, :]) - G(yi - y1[None, :]))
        An_per = (MU0 / (2.0 * np.pi)) * np.einsum("mi,mf->if", np.exp(1j * q * self.y[None, :]) / m, cm.conj()).real
        An = mix * An_per + (1.0 - mix) * An_iso
        An[:, ~ok] = 0.0
        Bk = -(An[1:] - An[:-1]) / self.h[:, None]
        self.Bff = np.ascontiguousarray(Bk[:, 1:-1])
        self.cB = np.ascontiguousarray(-Bk @ np.ones(len(hh)))


@nb.njit(cache=True)
def _gauss(A, R):
    """Solve A X = R by elimination with partial pivoting; X is left in R (m, k), A is kept.

    Compiled loops and NOT np.linalg (0.117.2): this runs inside ``prange``, and LAPACK is the platform's threaded
    BLAS, which may start its own threads inside numba's. Jobs of the cable project with rows of 32 elements per
    filament and 8 BLAS threads crashed on two cluster nodes; with one BLAS thread the job ran through. Eight
    pivots at a time, their rows taken off the rest in one loop: at 75 unknowns (a row with 16 elements per filament)
    faster than LAPACK, at 155 (32 elements) up to 25 % slower on a Mac."""
    m, nr = A.shape[0], R.shape[1]
    w = m + nr
    W = np.empty((m, w))
    for i in range(m):
        for j in range(m):
            W[i, j] = A[i, j]
        for j in range(nr):
            W[i, m + j] = R[i, j]
    for k0 in range(0, m, 8):
        k1 = min(k0 + 8, m)
        for k in range(k0, k1):  # the panel's columns, whole rows exchanged
            p, big = k, abs(W[k, k])
            for i in range(k + 1, m):
                if abs(W[i, k]) > big:
                    p, big = i, abs(W[i, k])
            if not big > 0.0:  # zero, or not a number
                R[:] = np.nan
                return
            if p != k:
                for j in range(w):
                    W[k, j], W[p, j] = W[p, j], W[k, j]
            d = 1.0 / W[k, k]
            for i in range(k + 1, m):
                f = W[i, k] * d
                W[i, k] = f
                for j in range(k + 1, k1):
                    W[i, j] -= f * W[k, j]
        for k in range(k0, k1):  # the panel's rows to the right of it
            wk = W[k, k1:]
            for i in range(k + 1, k1):
                f, wi = W[i, k], W[i, k1:]
                for j in range(w - k1):
                    wi[j] -= f * wk[j]
        if k1 < m:  # then there are eight
            a0, a1, a2, a3, a4, a5, a6, a7 = W[k0, k1:], W[k0 + 1, k1:], W[k0 + 2, k1:], W[k0 + 3, k1:], W[k0 + 4, k1:], W[k0 + 5, k1:], W[k0 + 6, k1:], W[k0 + 7, k1:]
            for i in range(k1, m):
                wi = W[i, k1:]
                f0, f1, f2, f3, f4, f5, f6, f7 = W[i, k0], W[i, k0 + 1], W[i, k0 + 2], W[i, k0 + 3], W[i, k0 + 4], W[i, k0 + 5], W[i, k0 + 6], W[i, k0 + 7]
                for j in range(w - k1):
                    wi[j] -= f0 * a0[j] + f1 * a1[j] + f2 * a2[j] + f3 * a3[j] + f4 * a4[j] + f5 * a5[j] + f6 * a6[j] + f7 * a7[j]
    for k in range(m - 1, -1, -1):
        d = 1.0 / W[k, k]
        for j in range(nr):
            v = W[k, m + j] * d
            R[k, j] = v
            W[k, m + j] = v
        for i in range(k):
            f = W[i, k]
            for j in range(nr):
                W[i, m + j] -= f * W[k, m + j]


@nb.njit(cache=True)
def _row_tangent(G, h, dE, dt, nf, n, Qt, J):
    """Qt[u, c] = dq_u / d theta_c (c = g (n + 1) + j) and the Newton matrix J of the interior nodes."""
    N = nf * n
    for u in range(N):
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


@nb.njit(cache=True)
def _row_one(y, h, ym, G, cvec, a, th, Km, Ky, dBn, dt, Kc, Ec, nexp, A_old, out, sens):
    """THE Newton iteration across filaments (ALGORITHMS N7; one since 0.122.46, where a single cell had its own
    copy, ``_cell_one``: a cell is a row of one filament whose kernel is the periodic one).

    G (nf n, nf n): the mean potential on an element per unit current density on another: the free 2D kernel of
    a tape's row (``TapeCell.G``), or the kernel of an endless array of equal filaments (``FilamentCell.Mff``,
    with nf = 1). cvec (nf n,): the potential per unit of the filament's own mean current Km that the kernel
    does not hold (the periodic cell's; zero for a row).

    The rules, each kept from where it was found: no element is taken further than 2 Kc past where it stands in
    one iteration (the power law's Newton); where an update raised the residual, half of it is taken back, down
    to 1e-4; the iteration ends at 1e-12 of the size of its own terms, or at 1e-9 once the residual no longer
    halves (the rounding of its terms); 300 iterations at most (200 for a single cell until 0.122.46; none of the
    tests comes near either). The size of the terms is sqrt(sum q^2 + sum (dBn a / dt)^2) + 1e-12 Ec: until
    0.122.46 the single cell took sqrt(sum q^2) + |dBn a / dt|, up to sqrt(2) larger, so its test is by that
    much sharper now.

    One row, one implicit Euler step. th (nf, n + 1): theta, in and out. Km, Ky, dBn (nf,): the macro current
    along the filaments, the crossing current and the change of the normal field, per filament. Kc (nf, n).
    A_old (nf, n): the potential at the start of the step, in and out. out (nf, 5): E0, the moment per period
    about the filament's centre, the dissipation per area, the filament's resistance to a crossing current,
    Newton iterations (negative: not converged). sens (3, 3, nf, nf): sens[o, i, f, g] is the derivative of
    output o of filament f (0: E0, 1: the moment, 2: the resistance to a crossing current) with respect to input
    i of filament g (0: Km, 1: the normal field at the end of the step, 2: Ky)."""
    nf, n = th.shape[0], len(h)
    N, M = nf * n, nf * (n - 1)
    Kcm = Kc.max()
    for f in range(nf):  # start: the old profile plus the change of the linear part
        lin_old = (th[f, n] - th[f, 0]) / a
        for i in range(n + 1):
            th[f, i] += (Km[f] - lin_old) * y[i] * a / (y[n] - y[0])
        th[f, 0], th[f, n] = -0.5 * a * Km[f], 0.5 * a * Km[f]
    k, q, dE, A = np.empty(N), np.empty(N), np.empty(N), np.empty(N)
    J, r, step, rhs = np.empty((M, M)), np.empty(M), np.zeros(M), np.empty((M, 1))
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
            A[u] = v + cvec[u] * Km[u // n]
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
        _row_tangent(G, h, dE, dt, nf, n, Qt, J)
        for i in range(M):
            rhs[i, 0] = -r[i]
        _gauss(J, rhs)
        for i in range(M):
            step[i] = rhs[i, 0]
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
        A[u] = v + cvec[u] * Km[u // n]
    pk, py = np.empty(N), np.empty(N)
    wsum = 0.0
    for e in range(n):
        wsum += h[e]
    for f in range(nf):
        E0, Mc, P, Ry = 0.0, 0.0, 0.0, 0.0
        for e in range(n):
            u = f * n + e
            s = math.sqrt(k[u] * k[u] + Ky[f] * Ky[f])
            p = Ec / Kc[f, e] * (s / Kc[f, e]) ** (nexp - 1.0) if s > 0.0 else 0.0
            dE[u] = p * (1.0 + (nexp - 1.0) * k[u] * k[u] / (s * s)) if s > 0.0 else 0.0
            pk[u] = p * (nexp - 1.0) * k[u] / (s * s) if s > 0.0 else 0.0  # dp / dk and dp / dKy
            py[u] = p * (nexp - 1.0) * Ky[f] / (s * s) if s > 0.0 else 0.0
            E0 += h[e] * (p * k[u] + (A[u] - A_old[f, e]) / dt - dBn[f] / dt * ym[e])
            Mc += h[e] * 0.5 * (th[f, e] + th[f, e + 1])
            P += h[e] * p * (k[u] * k[u] + Ky[f] * Ky[f])
            Ry += h[e] * p
            A_old[f, e] = A[u]
        out[f, 0], out[f, 1], out[f, 2], out[f, 3], out[f, 4] = E0 / wsum, Mc / a, P / a, Ry / a, its if ok else -its
    # the answers of every filament to the three inputs of every filament, at the converged state
    _row_tangent(G, h, dE, dt, nf, n, Qt, J)
    dqs, sol, dth = np.empty((3, nf, N)), np.empty((M, 3 * nf)), np.empty(nf * (n + 1))
    for which in range(3):
        for g in range(nf):
            dq = dqs[which, g]
            for u in range(N):
                if which == 0:
                    dq[u] = 0.5 * a * (Qt[u, g * (n + 1) + n] - Qt[u, g * (n + 1)]) + (cvec[u] / dt if u // n == g else 0.0)
                elif u // n != g:
                    dq[u] = 0.0
                elif which == 1:
                    dq[u] = -ym[u % n] / dt
                else:
                    dq[u] = k[u] * py[u]
            for f in range(nf):
                for i in range(1, n):
                    sol[f * (n - 1) + i - 1, which * nf + g] = dq[f * n + i] - dq[f * n + i - 1]
    _gauss(J, sol)
    for which in range(3):
        for g in range(nf):
            dq = dqs[which, g]
            for f in range(nf):
                dth[f * (n + 1)], dth[f * (n + 1) + n] = 0.0, 0.0
                for i in range(1, n):
                    dth[f * (n + 1) + i] = sol[f * (n - 1) + i - 1, which * nf + g]
            if which == 0:
                dth[g * (n + 1)], dth[g * (n + 1) + n] = -0.5 * a, 0.5 * a
            for f in range(nf):
                dE0, dMc, dRy = 0.0, 0.0, 0.0
                for e in range(n):
                    u = f * n + e
                    v = dq[u]
                    for g2 in range(nf):
                        for j in range(1, n):
                            c = g2 * (n + 1) + j
                            v += Qt[u, c] * dth[c]
                    dE0 += h[e] * v
                    dMc += h[e] * 0.5 * (dth[f * (n + 1) + e] + dth[f * (n + 1) + e + 1])
                    dRy += pk[u] * (dth[f * (n + 1) + e + 1] - dth[f * (n + 1) + e]) + (h[e] * py[u] if (which == 2 and f == g) else 0.0)
                sens[0, which, f, g], sens[1, which, f, g], sens[2, which, f, g] = dE0 / wsum, dMc / a, dRy / a


@nb.njit(parallel=True, cache=True)
def _cells(y, h, ym, Mff, cvec, a, kindex, th, Km, Ky, dBn, dt, Kc, Ec, nexp, A_old, out, sens):
    """Every cell as a row of one filament (``_row_one``). sens (ne, 9): dE0/dKm, dMc/dKm, dE0/dBn, dMc/dBn,
    dE0/dKy, dMc/dKy, dRy/dKm, dRy/dBn, dRy/dKy."""
    for e in nb.prange(len(Km)):
        c = kindex[e]
        s4 = np.empty((3, 3, 1, 1))
        _row_one(y, h, ym, Mff[c], cvec[c], a, th[e : e + 1], Km[e : e + 1], Ky[e : e + 1], dBn[e : e + 1], dt, Kc[e : e + 1], Ec, nexp, A_old[e : e + 1], out[e : e + 1], s4)
        for which in range(3):
            sens[e, 2 * which], sens[e, 2 * which + 1], sens[e, 6 + which] = s4[0, which, 0, 0], s4[1, which, 0, 0], s4[2, which, 0, 0]


class CellStates:
    """The cells of ne macro triangles: their profiles theta (ne, n + 1) and vector potentials A (ne, n).
    cells: a ``FilamentCell`` or several of the same geometry (other kernels); index (ne,): which one a triangle has."""

    def __init__(self, cells, ne, index=None):
        self.cells = [cells] if isinstance(cells, FilamentCell) else list(cells)
        c0 = self.cells[0]
        if any((c.n, c.wf, c.g) != (c0.n, c0.wf, c0.g) for c in self.cells):
            raise ValueError("the cells of one tape have the same geometry")
        self.c0, self.ne = c0, int(ne)
        self.index = np.zeros(ne, np.int64) if index is None else np.ascontiguousarray(index, np.int64)
        self.Mff = np.ascontiguousarray(np.stack([c.Mff for c in self.cells]))
        self.Bff = np.stack([c.Bff for c in self.cells])
        self.cB = np.stack([c.cB for c in self.cells])
        self.cvec = np.ascontiguousarray(np.stack([c.c for c in self.cells]))
        self.theta, self.A = np.zeros((ne, c0.n + 1)), np.zeros((ne, c0.n))

    def step(self, Km, Ky, dBn, dt, Kc, Ec, nexp, commit=False):
        """One implicit step of every cell from the stored state. Returns out (ne, 5): E0, Mc, dissipation per
        area, the filament's resistance to a crossing current, iterations; sens (ne, 9): dE0/dKm, dMc/dKm,
        dE0/dBn, dMc/dBn, dE0/dKy, dMc/dKy, dRy/dKm, dRy/dBn, dRy/dKy (Ry: the resistance to a crossing current).
        Kc: a number, (ne,) or (ne, n) per element of every filament. commit=True stores the new
        state."""
        c = self.c0
        th, A = self.theta.copy(), self.A.copy()
        out, sens = np.zeros((self.ne, 5)), np.zeros((self.ne, 9))
        f = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), (self.ne,)))
        Kc = np.asarray(Kc, float)
        Kc2 = np.ascontiguousarray(np.broadcast_to(Kc if Kc.ndim == 2 else Kc.reshape(-1, 1), (self.ne, c.n)))
        _cells(c.y, c.h, c.ym, self.Mff, self.cvec, c.a, self.index, th, f(Km), f(Ky), f(dBn), float(dt), Kc2, float(Ec), float(nexp), A, out, sens)
        if commit:
            self.theta, self.A = th, A
        return out, sens

    def own_field(self):
        """The cells' own normal flux density (ne, n) at their elements, from the stored profiles: what Kc(B) takes
        beside the macro field (zero mean over a period of an endless row)."""
        c = self.c0
        k = np.diff(self.theta, axis=1) / c.h[None, :]
        Km = (self.theta[:, -1] - self.theta[:, 0]) / c.a
        return np.einsum("eif,ef->ei", self.Bff[self.index], k) + self.cB[self.index] * Km[:, None]

    def profile(self, e=0):
        """y at the element midpoints and the current density along the filament of cell e."""
        c = self.c0
        return c.ym, np.diff(self.theta[e]) / c.h


def filament_direction(mesh, direction, max_angle=0.3):
    """The filaments' direction per triangle as the MESH has it: the unit vector of the triangle's edge that lies
    nearest to ``direction`` (3,) or (Ne, 3), with its sense, where one lies within max_angle (rad); elsewhere,
    and everywhere with max_angle <= 0, ``direction`` projected into the triangle's plane.

    Why it matters. A macro current that depends only on the coordinate across the tape flows along the mesh
    lines that run along the tape: on a flat triangle, along that edge. On a helical ribbon the analytic tangent
    at the triangle's centroid is another direction, by 0.3 to 0.6 degrees with 24 elements per turn (measured:
    0.005 rad on average, 0.010 at most). Taken as the filaments' direction, it makes half a percent to one
    percent of every transport current a current ACROSS the filaments, which pays the grooves' resistance: small
    as a current and large as a loss, because the transport current is large. On two helical layers carrying
    0.6 Ic the loss was 650 times the resolved model's, and on the cable project's three layers the transport
    part ten times (0.80.0)."""
    d = np.broadcast_to(np.asarray(direction, float), (mesh.Ne, 3))
    d = d - np.sum(d * mesh.n, axis=1)[:, None] * mesh.n
    d = d / np.linalg.norm(d, axis=1)[:, None]
    P = mesh.p[mesh.t]
    if max_angle <= 0.0:  # no snapping
        return d
    best, cosb = d.copy(), np.full(mesh.Ne, math.cos(max_angle))
    call = np.zeros((mesh.Ne, 3))
    for k in range(3):
        e = P[:, (k + 1) % 3] - P[:, k]
        e = e / np.linalg.norm(e, axis=1)[:, None]
        c = np.sum(e * d, axis=1)
        call[:, k] = np.abs(c)
        take = np.abs(c) > cosb
        best[take] = np.sign(c[take])[:, None] * e[take]
        cosb[take] = np.abs(c[take])
    # A long, thin triangle has its diagonal within its width / length of the edge along the tape. Where the given
    # direction is off the mesh line by as much (a helix of few elements per turn: 3 degrees at 8 per turn), the
    # nearest edge can be the diagonal: 32 of 288 triangles on two helical tapes with columns of an eighth of a
    # filament, and the sheet's loss with transport current was 20 times too high (0.114.2).
    ang = np.sort(np.arccos(np.clip(call, 0.0, 1.0)), axis=1)
    close = (ang[:, 1] < max_angle) & (ang[:, 1] < 2.0 * ang[:, 0]) & (ang[:, 0] > 1e-3)
    if close.any():
        import warnings

        k = int(np.argmax(close))
        warnings.warn(f"filament_direction: on {int(close.sum())} of {mesh.Ne} triangles two edges lie about as near to the given direction "
                      f"({np.degrees(ang[k, 0]):.2g} and {np.degrees(ang[k, 1]):.2g} degrees on triangle {k}): the filaments may be taken along a "
                      "diagonal. Use more elements along the tape (shorter triangles) or give the mesh lines' own direction.", stacklevel=2)  # fmt: skip
    return best


def cells_across(across, width, tape_width, wf, g, n=16):
    """The cells of a macro mesh whose columns do not follow the filaments: per triangle the middle of its column
    across the tape (``across``, from -tape_width / 2 to tape_width / 2) and the column's width. A column that
    holds only inner filaments gets the periodic kernel; the two edge filaments have neighbours on one side, and a
    column gets the blend ``mix = 1 - share / 2`` with ``share`` the part of its width inside the outermost period
    on either side (an edge filament alone: 0.5). Returns (cells, index) for ``StriatedSheet``."""
    across, width = np.asarray(across, float), np.broadcast_to(np.asarray(width, float), np.shape(across))
    a, lo, hi = wf + g, across - 0.5 * width, across + 0.5 * width
    share = (np.clip(-0.5 * tape_width + a - lo, 0.0, width) + np.clip(hi - (0.5 * tape_width - a), 0.0, width)) / width
    mix = np.round(1.0 - 0.5 * share, 6)
    mixes = np.unique(mix)
    return [FilamentCell(wf, g, n=n, mix=float(v)) for v in mixes], np.searchsorted(mixes, mix)


def filament_groups(across, width, tape_width, wf, g, station, narrower_than=0.75):
    """Which macro triangles stand for ONE filament at one place along the tape, for a mesh whose columns are
    narrower than a filament (``edge_columns``): a number per triangle, equal for the triangles of one station
    (``helical_tapes``'s ``info["station"]``) whose columns are narrower than three quarters of the period
    a = wf + g and have their middle in the same filament. A triangle of a wider column (one column per filament,
    or more than one filament per column) is a group by itself, as without groups. Give the result to ``StriatedSheet(groups=...)``: the cells of a group are then driven by the
    group's mean macro current and field, not each by its own."""
    across, station = np.asarray(across, float), np.asarray(station, np.int64)
    width = np.broadcast_to(np.asarray(width, float), across.shape)
    a = wf + g
    nfil = max(1, round((tape_width + g) / a))
    fil = np.clip(np.floor((across + 0.5 * tape_width + 0.5 * g) / a).astype(np.int64), 0, nfil - 1)
    thin = width < narrower_than * a
    key = np.where(thin, station * nfil + fil, -1 - np.arange(len(across)))
    return np.unique(key, return_inverse=True)[1].astype(np.int64)


def edge_columns(tape_width, a, interior, first=0.125, ratio=2.0):
    """Boundaries of the columns of a macro mesh across a tape, from -tape_width / 2 to tape_width / 2, graded
    towards its two edges: a column of ``first`` periods a at each edge, the next ones wider by ``ratio`` until
    one would be wider than the ``interior`` equal columns that fill the middle.

    Why: near a tape's edge the currents that cross from filament to filament and the field of the filaments'
    magnetisation (for the macro field a current along the edge, falling like 1 / distance from it) both change
    over a filament or two. Equal columns converge there to first order only: on the SCSC cable the coupling loss
    between filaments is 14 % low with 5 equal columns, 7 % with 10 and 4 % with 20, against the resolved model
    with 16 elements per filament; 11 graded columns (interior=3) are 2.8 % low and 13 (interior=5) 2.1 %
    (docs/dev/ANISOTROPIC_SHEET.md, section 25). Give the result to ``cables.helical_tapes(columns=...)`` or
    ``helical_layers``, AND give ``StriatedSheet`` the groups of ``filament_groups``: columns narrower than a
    filament must be driven as one filament, or the run does not converge once the filaments carry transport
    current (0.106.0)."""
    W, w, rim = float(tape_width), float(first) * float(a), []
    if interior < 1 or not (first > 0.0 and ratio > 1.0):
        raise ValueError("edge_columns: at least one interior column, first > 0 and ratio > 1")
    while 2.0 * (sum(rim) + w) < W and w < (W - 2.0 * (sum(rim) + w)) / interior:
        rim.append(w)
        w *= ratio
    if not rim:  # the interior columns are already narrower than the first rim column
        return np.linspace(-0.5 * W, 0.5 * W, interior + 1)
    left = -0.5 * W + np.cumsum(rim)
    return np.concatenate([[-0.5 * W], left[:-1], np.linspace(left[-1], -left[-1], interior + 1), -left[:-1][::-1], [0.5 * W]])


def rim_columns(wf, wg, nf, first=0.05):
    """Boundaries of the macro columns across a tape of nf filaments of width wf with grooves wg for
    ``StriatedSheet(rows=...)``: one column per filament, and a narrow one of ``first`` wf at each of the tape's two
    rims (nf + 2 columns). For ``cables.helical_tapes(columns=...)`` or ``helical_layers``.

    Why (0.117.2): the filaments' moments are put on the macro mesh's nodes, zero at the rim, so that with equal
    columns the outermost filament's moment falls to zero over the whole filament. The rows do not need it for their
    own cross-section, but the tapes BESIDE it see too small a moment. One helical layer of six tapes 0.23 mm
    apart: 3.4 % low in loss with one column per filament, 1.2 % with these."""
    if nf < 1 or not 0.0 < first < 0.5:
        raise ValueError("rim_columns: at least one filament, first between 0 and 0.5")
    a, half = wf + wg, 0.5 * (nf * (wf + wg) - wg)
    lines = -half - 0.5 * wg + a * np.arange(1, nf)
    return np.concatenate([[-half, -half + first * wf], lines, [half - first * wf, half]])


class StriatedSheet:
    """The macro problem of ANISOTROPIC_SHEET.md on the operators of a ``Model3D``, dense or compressed (its mesh
    is the tape without grooves; its laws are used only with Kc=None). One cell per macro triangle.

    cells, index: as for ``CellStates``. s_dir (3,) or (Ne, 3): the filaments' direction. Kc (Ne,) or a number:
    the sheet critical current density of the filaments (A/m), with n and Ec of the power law; or Kc=None: the
    model's own law (one power law with a constant n), Kc(B, angle) at every element of every filament in the
    applied field, the field of all sheets and the cell's own normal field, held through a step and corrected
    in ``kc_passes`` passes (2: measured the same as 4).
    R_groove: sheet resistance of the grooves (ohm): a current crossing from filament to filament sees
    R_groove g / a, in series with the filament's own resistance from the cell.
    groups: a number per triangle (``filament_groups``), for a macro mesh with columns narrower than a filament:
    the cells of the triangles with one number are driven by the group's area-weighted mean of the macro current
    and of the normal field (and have the group's mean Kc profile), so that they are ONE filament. Without it
    every triangle's cell is driven by the triangle's own.
    rows (0.117.0, DECISIONS D57): dict(across=, width=, station=), per triangle as ``helical_tapes`` reports them,
    with cells=TapeCell(wf, g, nf): the nf filaments of every station are solved TOGETHER with their exact mutual
    kernel (``tapecell``), in place of one cell per triangle, and the macro model leaves out the 2D field and
    potential of the station's own cross-section, which the row holds. For transport current at low field,
    where the single cell is 3 to 20 % off (the edge filaments' neighbours are not in their state): within 1 %
    of the resolved tape there. The macro columns have to follow the filaments (one column per filament, or
    columns that divide a filament; a line anywhere inside a groove counts); Kc given or the model's law (0.117.1); groups= and
    index= are not used. Cost: a dense system of nf (n - 1) unknowns per station instead of nf of n - 1.

    ``step`` is implicit Euler. The state is x (the model's unknowns, then the terminal currents): the macro stream
    function Tm. The field sees x_eff = x + Pm Mc, with Mc the cells' moment densities put on the nodes."""

    def __init__(self, model, cells, s_dir, Kc=None, n=25.0, Ec=1e-4, R_groove=1e-4, index=None, kc_passes=2, kc_tol=1e-3, scheme="euler", snap=True, groups=None, rows=None):
        import scipy.sparse as sp

        if model.npsi or model.nvol:
            raise NotImplementedError("StriatedSheet: a Model3D of sheets without contacts or volume (first build)")
        if len(getattr(model, "sources", ())) or getattr(model, "iron", None) is not None:
            # their flux and their field would be left out without a word: the sheet's flux term is that of the uniform B
            raise NotImplementedError("StriatedSheet: a Model3D without sources= and without iron=; the applied field is the uniform B(t) of run()")
        # dense: the model has its inductance as a matrix, and the Newton systems are factorised. Otherwise
        # (``compress=``) everything is a product: the inductance, the field at the centroids, the cells' moments on
        # the nodes; the Newton systems go to flexible GMRES, preconditioned by a sparse LU of the near inductance
        # with the law's tangent for the macro unknowns and by the identity for the cells' normal field.
        self.dense = model.M is not None
        m = model.mesh
        self.model, self.Ne, self.N, self.Nd = model, m.Ne, model.N, model.N + model.nt
        # rows (0.117.0, DECISIONS D57): the filaments of a station solved together (``tapecell``), in place of
        # one cell per triangle. cells is then a ``TapeCell`` and rows the mesh's across, width and station.
        from .tapecell import TapeCell

        self.rows = None
        if isinstance(cells, TapeCell) != (rows is not None):
            raise ValueError("StriatedSheet: rows= goes with cells=TapeCell(...), and a TapeCell needs rows=dict(across=, width=, station=)")
        if rows is not None and (groups is not None or index is not None):
            raise NotImplementedError("StriatedSheet(rows=): without groups= and index=, which the rows replace")
        self.cs = CellStates(cells, m.Ne, index) if rows is None else None
        c = cells if rows is not None else self.cs.c0
        # snap=True (default since 0.86.0): the filaments run along the mesh lines nearest to s_dir, which is what
        # the mesh can carry (``filament_direction``); False: s_dir as given, projected into the triangles
        self.s = filament_direction(m, s_dir, 0.3 if snap else -1.0)
        self.y = np.cross(m.n, self.s)
        self.Gy = sum(sp.diags(self.y[:, k]) @ model.Gx[k] for k in range(3)).tocsr()
        self.Gs = sum(sp.diags(self.s[:, k]) @ model.Gx[k] for k in range(3)).tocsr()
        # groups (``filament_groups``): the triangles that stand for one filament are driven by the group's
        # area-weighted mean of the macro current along the filaments, of the crossing current and of the normal
        # field's change. Avg is that mean, put back on the triangles; it is self-adjoint in the area weight, so
        # the weak form's test with the triangles' own Gy is its adjoint and the power stays sum area E0 Km.
        self.Avg = None
        if rows is not None:
            from .tapecell import SheetRows

            self.rows = self.cs = SheetRows(cells, m, self.y, rows["across"], rows["width"], rows["station"])
            groups = self.rows.group
        if groups is not None:
            gr = np.asarray(groups, np.int64)
            if gr.shape != (m.Ne,):
                raise ValueError("StriatedSheet: groups has one number per triangle")
            S = sp.csr_matrix((np.ones(m.Ne), (gr, np.arange(m.Ne))), shape=(int(gr.max()) + 1, m.Ne))
            ag = S @ m.area
            self.Avg = (S.T @ sp.diags(1.0 / ag) @ S @ sp.diags(m.area)).tocsr()
            if self.Avg.nnz == m.Ne and rows is None:  # every triangle by itself
                self.Avg = None
            else:
                # Dev: what of a triangle's macro current along the filaments is NOT its group's uniform current
                # (``within``). "Uniform" as the mesh can carry it: r = Gy u with u the nodes' coordinate across
                # the tape (least squares: grad u = y on every triangle). On flat tapes r = 1 and Dev = 1 - Avg;
                # on a helix of few elements per turn the two triangles of a column differ by percents, and
                # holding them to one number would resist the transport current itself (8 per turn: the loss 20
                # times too high). Dev is a projector, orthogonal in the area weight.

                gyn = sum(sp.diags(self.y[:, k]) @ m.Gc[k] for k in range(3)).tocsr()
                gsn = sum(sp.diags(self.s[:, k]) @ m.Gc[k] for k in range(3)).tocsr()
                Am = sp.diags(m.area)
                H = (gyn.T @ Am @ gyn + gsn.T @ Am @ gsn).tocsc()
                u = splu((H + 1e-10 * H.diagonal().max() * sp.eye(m.N)).tocsc()).solve(gyn.T @ m.area)
                r = gyn @ u
                # Held per STATION LINE, not per group (0.116.1). A column's two triangles take their current along
                # the filaments from different lines across the tape (each from the line its edge across lies on),
                # and a group holds both triangles of every column: one number for the whole group tied the
                # filament's current on one line to that on the next, and so along the whole tape. The filament's
                # current could then not change along its length, which is the coupling current itself (SCSC
                # cable, linear regime: the coupling loss 34 % low and the time constant 18 % high, where the same
                # filaments meshed as one column each are 7 % low and 2 % high). The halves of a group are told
                # apart by the side of the triangle's centroid its edge across the tape lies on.
                pt = m.p[m.t]
                ed = pt[:, [1, 2, 0]] - pt
                mid = 0.5 * (pt[:, [1, 2, 0]] + pt)
                al = np.abs(np.einsum("ekc,ec->ek", ed, self.y)) / np.maximum(np.linalg.norm(ed, axis=2), 1e-300)
                k = np.argmax(al, axis=1)
                side = np.einsum("ec,ec->e", mid[np.arange(m.Ne), k] - pt.mean(axis=1), self.s) > 0.0
                _, half = np.unique(2 * gr + side, return_inverse=True)
                Sh = sp.csr_matrix((np.ones(m.Ne), (half, np.arange(m.Ne))), shape=(int(half.max()) + 1, m.Ne))
                self.Dev = (sp.eye(m.Ne) - sp.diags(r) @ Sh.T @ sp.diags(1.0 / (Sh @ (m.area * r * r))) @ Sh @ sp.diags(m.area * r)).tocsr()
        else:
            # without groups a column narrower than a filament drives a whole filament's cell with its own current
            # density. Until 0.112.1 such a model stopped in Newton under transport current; with the tangent
            # start (0.113.0) it converges. On a straight tape of five filaments the loss is then within 0.3 %
            # in a field of 5 mu0 Kc, with or without transport current, and 27 to 71 % high with transport
            # current and no field. (The "6.6 times too high" of 0.113.0 was a helix of 8 elements per turn on
            # which the filament direction had snapped to a diagonal: ``filament_direction``.)
            ext = np.ptp(np.einsum("ekc,ec->ek", m.p[m.t], self.y), axis=1)
            if float(ext.min()) < 0.75 * c.wf:
                import warnings

                warnings.warn(f"StriatedSheet: macro columns narrower than a filament ({ext.min():.3g} m against {c.wf:.3g} m) without groups=: each drives a whole filament's cell with its own current density: with transport current in a low field the loss is 27 to 71 % high on a straight tape. Pass groups=filament_groups(...).", stacklevel=2)
        # Kc=None: the model's own law, Kc(B, angle) at every element of every filament, in the macro field (the
        # applied one and that of x_eff) plus the cell's own normal field; n and Ec are then the law's. Kc is held
        # during a step and the step repeated kc_passes times with Kc at its end state (or until it moves by
        # less than kc_tol), which is the scheme of passes of Model3D before it had Kc inside Newton.
        self.kc_law = Kc is None
        if self.kc_law:
            laws = list(model.laws.values())
            if len(laws) != 1 or not hasattr(laws[0], "n") or hasattr(laws[0], "aux"):
                raise NotImplementedError("StriatedSheet(Kc=None): one power law with a constant n for the whole mesh (first build)")
            n, Ec = laws[0].n, laws[0].Ec
            self.Kc = np.zeros((m.Ne, c.n))
        else:
            self.Kc = np.broadcast_to(np.asarray(Kc, float), (m.Ne,)).copy()
        self.kc_passes, self.kc_tol = max(1, int(kc_passes)), float(kc_tol)
        self.nexp, self.Ec, self.rho_groove = float(n), float(Ec), float(R_groove) * c.g / c.a
        # the cells' moment densities on the nodes (area-weighted mean of the triangles around a node), then as
        # unknowns of the model: least squares against T = Q x, the rim staying at zero
        A3 = sp.csr_matrix((np.repeat(m.area / 3.0, 3), (m.t.ravel(), np.repeat(np.arange(m.Ne), 3))), shape=(m.N, m.Ne))
        avg = (sp.diags(1.0 / np.maximum(np.asarray(A3.sum(axis=1)).ravel(), 1e-300)) @ A3).tocsr()
        Qf = model.Q[:, : model.nT].tocsc()

        self._QtQ = splu((Qf.T @ Qf + 1e-14 * sp.eye(model.nT)).tocsc())
        self._QtA = (Qf.T @ avg).tocsr()
        self._area = m.area
        N_ = model.N
        if self.dense:
            self.Pm = np.zeros((self.Nd, m.Ne))
            self.Pm[: model.nT] = self._QtQ.solve(self._QtA.toarray())
            # the normal flux density at the centroids per unit of the state
            Sn = np.zeros((m.Ne, self.Nd))
            for j in range(self.Nd):
                e = np.zeros(self.Nd)
                e[j] = 1.0
                Sn[:, j] = np.sum(model.self_field_at_centroids(e) * m.n, axis=1)
            self.Sn = Sn
            self._Mj, self._Snj = model.M, Sn
            if self.rows is not None:  # what the rows hold exactly is taken out of the macro model
                self._Uw = (self.Gy[:, :N_].T @ sp.diags(m.area) @ self.rows.Uop @ self.Gy).tocsr()
                self._Mj = model.M - self._Uw[:, :N_].toarray()
                self._Snj = Sn - (self.rows.Dop @ self.Gy).toarray()
        elif self.rows is not None:
            self._Uw = (self.Gy[:, :N_].T @ sp.diags(m.area) @ self.rows.Uop @ self.Gy).tocsr()
        # theta: the opening of the field tree INSIDE the Krylov products (the Jacobian's action), where 1 % is
        # enough; the residual keeps the model's own (0.1). On a mock of a cable's sheet model the field at the
        # centroids takes 3.5 s at 0.1, 0.71 s at 0.2 (1e-3 off) and 0.21 s at 0.4 (9e-3), and one is needed per
        # GMRES iteration: 38 % of a step on the cable project's full cable (0.95.0).
        self.krylov = dict(eta=1e-7, m=200, theta=0.4, forcing=0.3, eta_max=1e-2)
        self._field_fast = None
        # within: with groups, the macro current along the filaments is held to its group's mean by a sheet
        # resistance of this many mu0 a / dt against its deviation from it (a the filaments' period). A group
        # stands for one filament, whose current distribution is the cell's; without this the macro columns
        # inside a filament carry a second one, which nothing resists (the cells answer the group's mean with one
        # E for all its columns): the filament is then screened by a perfect conductor and the loss is 7 to
        # 35 % low (0.114.2). 1e3 is far enough: the loss is the same to 1e-5 from 20 to 2e5. 0: as until 0.114.1.
        self.within = 1e3
        # normal_field: on the compressed path the cells' normal field is an H-matrix operator on the nodal stream
        # function (``normal_field.NormalField``, built at the first step with these options), for the residual
        # and for the Krylov products alike; None: the model's field tree, with ``krylov["theta"]`` in the products
        # (as until 0.113.0, and wherever the model has a second potential or a volume conductor)
        self.normal_field = dict(tol=1e-5, leaf=32)
        self._nf = None
        self._pc_share = 1.0
        # pc_potential (rows= only): how the preconditioner's matrix is kept positive definite where the rows are
        # inductive (``_krylov_step`` has the cause). "search" (the default, 0.119.1): less and less of the rows' 2D
        # potential taken out until the Cholesky factorisation goes through. A number: that share of the potential
        # taken out, always (1: all of it, the matrix as it is; 0: none). "clip" (EXPERIMENTAL): the matrix as it is
        # where it is positive definite, and where it is not the rows' tangent less the potential, station by
        # station, without its negative eigenvalues (``_rows_definite``). Measured against the search, GMRES per
        # system on a plateau: 48.4 against 54.9 on six helical layers (2339 unknowns), 43.8 against 51.3 on ten
        # (3899); single cells need 22.1 and 27.4. But on the ten layers the FIRST step of the run (every row
        # inductive, every station clipped) took 19 Newton iterations where the search took 3: at the same
        # residual tolerance its tangent start was worse (residual 0.50 against 0.14) and Newton backtracked.
        # That is why it is not the default.
        self.pc_potential = "search"
        # the kept preconditioner with this model's rule (``linalg.precond``): retired above 60 iterations AND 1.6 times
        # its count when new, at once; a step size that moved by 20 %; after a miss GMRES goes on from its iterate
        self._kept = KeptPreconditioner(refresh=60.0, drift=1.6, key_change=0.2, key_ratio="old/new", baseline="converged", base_floor=0, when="eager", on_fail="continue")
        self.x_eff = np.zeros(self.Nd)
        self.Bn = np.zeros(m.Ne)
        self.Q, self.t, self.stats = 0.0, 0.0, dict(steps=0, newton=0, cell_fail=0, kc_passes=0, gmres=0, gmres_failures=0, factorisations=0, seconds=dict(field=0.0, inductance=0.0, cells=0.0, kc=0.0, precond=0.0, factor=0.0))
        # twice in a row: the residual below 1e-6 and not brought under 0.7 of itself, or no step length found
        self._stall = Stall(below=1e-6, rate=0.7, patience=2, what="StriatedSheet", stats=self.stats)
        self._kc_ready = False
        self._smax = (0.0, 0.0)
        # trace: set it to a list and every Newton iteration appends (t, residual before, residual after, the
        # fraction of the correction taken, GMRES iterations so far): what a slow or failed step is read from
        self.trace = None
        # scheme: "euler" (implicit Euler; the loss booked as dt x the power at the end of the step) or "bdf2"
        # (second order at a fixed step, the first step Euler; the loss by the trapezoid rule). A BDF2 step is an
        # implicit Euler step of 2 dt / 3 from the state (4 old - older) / 3 of everything that is differentiated:
        # the flux of x_eff, the applied field, the cells' vector potential and their normal field.
        if scheme not in ("euler", "bdf2"):
            raise ValueError(f"scheme is 'euler' or 'bdf2', not {scheme!r}")
        self.scheme, self._hist, self._power = scheme, None, 0.0

    def _P(self, mc):
        """The cells' moment densities mc (Ne,) as a state of the model (Nd,): on the nodes, the rim at zero."""
        if self.dense:
            return self.Pm @ mc
        out = np.zeros(self.Nd)
        out[: self.model.nT] = self._QtQ.solve(self._QtA @ mc)
        return out

    def _timed(self, key, f, *a, **k):
        """f(*a, **k), its wall time added to ``stats["seconds"][key]``: field (the cells' normal field),
        inductance (the model's M v), cells (the filament cells), kc (the Kc passes with their field), precond
        (the preconditioner's solves) and factor (its factorisations). What is left of a step is sparse products
        and GMRES's own vectors."""
        t0 = time.perf_counter()
        out = f(*a, **k)
        self.stats["seconds"][key] += time.perf_counter() - t0
        return out

    def _field_n(self, v, fast=False):
        return self._timed("field", self._field_n_raw, v, fast)

    def _field_n_raw(self, v, fast=False):
        """The normal flux density at the centroids of the state v (Nd,). fast: with the coarser tree of
        ``krylov["theta"]``, for the Jacobian's action (the same near part: a shallow copy of the model's field
        evaluation with another opening)."""
        if self.dense:
            return self.Sn @ v
        model = self.model
        if self.normal_field is not None and self._nf is None:
            from . import normal_field

            self._nf = normal_field.NormalField(model, **self.normal_field) if normal_field.applicable(model) else False
            if self._nf:
                self.stats["normal_field_s"], self.stats["normal_field_mb"] = self._nf.t_setup, self._nf.megabytes()
        if self.normal_field is not None and self._nf:
            return self._nf(v)
        if not fast or not self.krylov.get("theta"):
            return np.sum(model.self_field_at_centroids(v) * model.mesh.n, axis=1)
        if self._field_fast is None or self._field_fast.theta != self.krylov["theta"]:
            import copy

            self._field_fast = copy.copy(model.field)
            self._field_fast.theta = float(self.krylov["theta"])
        return np.sum(self._field_fast.at_centroids(model.K(v)) * model.mesh.n, axis=1)

    def _field_o(self, v, fast=False):
        """The normal flux density the cells are driven by: that of the state v, and with rows= without the 2D
        field of the triangle's own station (as uniform strips), which the row has exactly."""
        b = self._field_n(v, fast)
        return b if self.rows is None else b - self.rows.Dop @ (self.Gy @ v)

    def _Mv(self, v):
        """The flux of the state v on the unknowns; with rows= without the 2D potential of the triangle's own
        station (as uniform strips)."""
        f = self._timed("inductance", self.model.Mv, v)[: self.N]
        return f if self.rows is None else f - self._Uw @ v

    def _rho_within(self, dt):
        return self.within * MU0 * self.cs.c0.a / dt

    def _mean(self, v):
        """v per triangle as the cells take it: the mean over the triangle's group (``groups=``), or v."""
        return v if self.Avg is None else self.Avg @ v

    def _drive(self, x):
        """The macro current along the filaments as the cells take it, and the crossing current of each triangle
        and as the cells take it."""
        g = self.model.g(x)
        Ky = -np.sum(g * self.s, axis=1)
        return self._mean(np.sum(g * self.y, axis=1)), Ky, self._mean(Ky)

    def _eval(self, x, dBn, dt):
        Km, Ky, Kyc = self._drive(x)
        out, sens = self._timed("cells", self.cs.step, Km, Kyc, self._mean(dBn), dt, self.Kc, self.Ec, self.nexp)
        return Km, Ky, out, sens

    def _residual(self, x, Bn, dt, rhs0, Bn_a):
        """The two residuals at (x, Bn): the macro equation on the unknowns, and Bn against the field of
        x + Pm Mc. Also what the Jacobian needs."""
        model, N = self.model, self.N
        _, Ky, out, sens = self._eval(x, Bn - self.Bn, dt)
        rho_y = self.rho_groove + out[:, 3]
        E0 = out[:, 0]
        if self.Avg is not None and self.within:
            gy = np.sum(model.g(x) * self.y, axis=1)
            E0 = E0 + self._rho_within(dt) * (self.Dev @ gy)
        Eg = E0[:, None] * self.y - (rho_y * Ky)[:, None] * self.s
        xe = x + self._P(out[:, 1])
        Mx, F = self._Mv(xe - self.x_eff) / dt, model._F(Eg)[:N]
        r1 = Mx + F + rhs0[:N]
        r2 = Bn - Bn_a - self._field_o(xe)
        # the residuals' scales, with a floor: on a plateau every term of them goes to zero and a purely relative
        # test asks for less than the rounding of the terms (1e-4 of the largest scale the run has had)
        s1 = np.linalg.norm(Mx) + np.linalg.norm(F) + np.linalg.norm(rhs0[:N]) + 1e-300
        s2 = np.linalg.norm(Bn - self.Bn) + 1e-9 * np.linalg.norm(Bn) + 1e-300
        self._smax = max(self._smax[0], s1), max(self._smax[1], s2)
        s1, s2 = max(s1, 1e-4 * self._smax[0]), max(s2, 1e-4 * self._smax[1])
        return r1, r2, s1, s2, out, sens, rho_y, Ky

    def _kc_at(self, B, x_eff, own):
        """Kc (Ne, n) from the model's law: the applied field B, the sheets' field of x_eff at the centroids and the
        cells' own normal field ``own`` (Ne, n) along the normal."""
        m, n = self.model.mesh, self.cs.c0.n
        Bs = self.model.self_field_at_centroids(x_eff)
        if self.rows is not None:  # ``own`` is the row's exact 2D field of the station: the macro strips' share goes
            Bs = Bs - (self.rows.Dop @ (self.Gy @ x_eff))[:, None] * m.n
        sf = np.repeat(Bs, n, axis=0) + own.reshape(-1)[:, None] * np.repeat(m.n, n, axis=0)
        kc = self.model.kc_on(np.repeat(np.arange(m.Ne), n), B, self_field=sf).reshape(m.Ne, n)
        return kc if self.Avg is None else self.Avg @ kc  # one filament, one Kc profile

    def step(self, x_old, B_old, B_new, dt, I_new=None, tol=1e-8, maxit=80):
        """One step from the stored cell states. Returns the new x. The cells and the loss are advanced.
        Newton on the macro unknowns and the normal flux density of the cells together (the cells' moments act
        back on the field they are driven by), with a halving of the step while the residual does not fall.
        With the model's law for Kc: Kc is held through the solve and the solve repeated with Kc at the state it
        found (``kc_passes``)."""
        if self.kc_law and not self._kc_ready:
            self.Kc = self._timed("kc", self._kc_at, np.asarray(B_old, float), self.x_eff, self.cs.own_field())
            self._kc_ready = True
        dt_full, B_old = dt, np.asarray(B_old, float)
        now = (self.x_eff.copy(), self.Bn.copy(), self.cs.A.copy(), B_old.copy(), dt)
        # BDF2 as an Euler step of dt / a0 from c1 old + c2 older, on the steps as they are (until 0.122.8 on equal
        # steps only, any change of step being an Euler step: `relax`, which doubles its step, was then first order
        # at every doubling). As in the other run loops, a step more than twice the one before is an Euler step.
        bdf2 = self.scheme == "bdf2" and self._hist is not None and dt <= 2.0 * self._hist[4] * (1.0 + 1e-9)
        if bdf2:
            h = self._hist
            c1, c2, a0 = bdf2_as_euler(dt, h[4])
            self.x_eff, self.Bn, self.cs.A = c1 * now[0] + c2 * h[0], c1 * now[1] + c2 * h[1], c1 * now[2] + c2 * h[2]
            B_old, dt = c1 * now[3] + c2 * h[3], dt / a0
        Kc_new, start = None, None
        for p in range(self.kc_passes if self.kc_law else 1):
            # a later pass starts from the state the pass before it found (until 0.112.1 from the old state again)
            x, Bn = start = self._solve(x_old, B_old, B_new, dt, I_new, tol, maxit, start)
            if not self.kc_law:
                break
            Km, Ky, Kyc = self._drive(x)
            keep = self.cs.theta, self.cs.A
            out, _ = self._timed("cells", self.cs.step, Km, Kyc, self._mean(Bn - self.Bn), dt, self.Kc, self.Ec, self.nexp, commit=True)
            Kc_new = self._timed("kc", self._kc_at, np.asarray(B_new, float), x + self._P(out[:, 1]), self.cs.own_field())
            self.cs.theta, self.cs.A = keep
            self.stats["kc_passes"] += 1
            # the last pass stands with the Kc it was solved with; so does one whose Kc hardly moves
            if p == self.kc_passes - 1 or float(np.max(np.abs(Kc_new - self.Kc) / self.Kc)) < self.kc_tol:
                break
            self.Kc = Kc_new
        m = self.model.mesh
        Km, Ky, Kyc = self._drive(x)
        out, _ = self._timed("cells", self.cs.step, Km, Kyc, self._mean(Bn - self.Bn), dt, self.Kc, self.Ec, self.nexp, commit=True)
        self.stats["cell_fail"] += int(np.sum(out[:, 4] < 0))
        self.P_cell, self.Mc = out[:, 2], out[:, 1]
        power = float(np.sum(m.area * (out[:, 2] + self.rho_groove * Ky * Ky)))
        self.Q += dt_full * (0.5 * (power + self._power) if self.scheme == "bdf2" else power)
        self._power, self._hist = power, now
        self.x_eff, self.Bn = x + self._P(out[:, 1]), Bn
        if self.kc_law:
            self.Kc = Kc_new
        self.t += dt_full
        self.stats["steps"] += 1
        return x

    def _solve(self, x_old, B_old, B_new, dt, I_new, tol, maxit, start=None):
        """The macro unknowns and the cells' normal field at the end of the step, Kc as it stands; nothing stored.
        start: (x, Bn) to start Newton from, in place of the old state and its tangent prediction."""
        model, m, N = self.model, self.model.mesh, self.N
        x = np.array(x_old, float)
        rhs0 = model.b_all @ (np.asarray(B_new, float) - np.asarray(B_old, float)) / dt
        Bn_a = m.n @ np.asarray(B_new, float)
        Bn = Bn_a + self._field_o(x + self.x_eff - np.asarray(x_old, float))
        Gy, Gs = self.Gy[:, :N], self.Gs[:, :N]
        Gyc = Gy if self.Avg is None else (self.Avg @ Gy).tocsr()  # what the cells are driven by
        Gsc = Gs if self.Avg is None else (self.Avg @ Gs).tocsr()  # (the crossing current is -Gsc x)
        if start is not None:
            x, Bn = np.array(start[0], float), np.array(start[1], float)
        r1, r2, s1, s2, _, sens, rho_y, Ky = self._residual(x, Bn, dt, rhs0, Bn_a)
        if start is None and I_new is not None and np.any(np.asarray(I_new, float) != x[N:]):
            # the start with the new terminal currents: the old state plus its TANGENT answer to their change.
            # Setting them alone (until 0.112.1) puts the whole change on the terminals' own paths, far above
            # the critical current there, and Newton with a power law comes down from an overshoot by 1/e per
            # iteration: 9 to 18 iterations a step on two helical layers, more than the 80 allowed on a cable
            # of 132 tapes with one terminal.
            v = np.zeros(self.Nd)
            v[N:] = np.asarray(I_new, float) - x[N:]
            c1, c2 = self._lin(v, np.zeros(self.Ne), dt, sens, rho_y, Ky)
            if self.dense:
                d = np.linalg.solve(self._jacobian(dt, sens, rho_y, Ky, Gy, Gs, Gyc, Gsc), -np.concatenate([r1 + c1, r2 + c2]))
            else:
                d = self._krylov_step(dt, r1 + c1, r2 + c2, s1, s2, sens, rho_y, Ky, eta=min(1e-3, self.krylov.get("eta_max", 1e-3)))
            self.stats["predictor"] = self.stats.get("predictor", 0) + 1
            xp, Bp = x + v, Bn + d[N:]
            xp[:N] += d[:N]
            x[N:] = I_new
            got = self._residual(xp, Bp, dt, rhs0, Bn_a)
            if np.all(np.isfinite(got[0])) and np.all(np.isfinite(got[1])):
                x, Bn = xp, Bp
                r1, r2, s1, s2, _, sens, rho_y, Ky = got
            else:
                r1, r2, s1, s2, _, sens, rho_y, Ky = self._residual(x, Bn, dt, rhs0, Bn_a)
        merit = lambda a, b, sa, sb: math.hypot(np.linalg.norm(a) / sa, np.linalg.norm(b) / sb)
        f0, ok = merit(r1, r2, s1, s2), False
        self._stall.start()
        tol = tol if self.dense else max(tol, 30.0 * self.krylov["eta"])  # the inexact corrections' own floor
        for it in range(maxit):
            if f0 < tol:
                ok = True
                break
            if self.dense:
                d = np.linalg.solve(self._jacobian(dt, sens, rho_y, Ky, Gy, Gs, Gyc, Gsc), -np.concatenate([r1, r2]))
            else:
                # the linear solve only as exact as this Newton iteration can use: to bring the residual f0 to
                # ``forcing`` times the tolerance, between eta and eta_max. Solving every correction to eta = 1e-7
                # (until 0.113.0) spent about half of the GMRES iterations on digits Newton's own error covers.
                fo = self.krylov.get("forcing", 0.0)
                eta = min(max(fo * tol / f0, self.krylov["eta"]), self.krylov.get("eta_max", self.krylov["eta"])) if fo else None
                d = self._krylov_step(dt, r1, r2, s1, s2, sens, rho_y, Ky, eta=eta)
            self.stats["newton"] += 1

            def trial(lam):
                xt, Bt = x.copy(), Bn + lam * d[N:]  # noqa: B023
                xt[:N] += lam * d[:N]  # noqa: B023
                t1, t2, u1, u2, _, sens_t, rho_t, Ky_t = self._residual(xt, Bt, dt, rhs0, Bn_a)
                # the trial against the iterate with the ITERATE's scales: the residuals' own scales move with
                # the state (the law's term as K^n), and a ratio of two moving numbers is no measure of descent
                return xt, Bt, t1, t2, u1, u2, sens_t, rho_t, Ky_t, merit(t1, t2, u1, u2), merit(t1, t2, s1, s2)  # noqa: B023

            lam, (xt, Bt, t1, t2, u1, u2, sens_t, rho_t, Ky_t, ft, _fc), _ = backtrack(trial, lambda lam, v: np.isfinite(v[10]) and v[10] < f0, 1.0, 64, 1e-4)  # noqa: B023
            if self.trace is not None:
                self.trace.append((self.t + dt, f0, ft, lam, self.stats["gmres"]))
            if self._stall.stalled(it, ft, f0, level=f0, forced=lam < 1e-4):
                # the residual is small and no longer falls: what is left is the rounding of the cells' own solves
                # in a macro residual whose large terms cancel (filaments near saturation on a plateau: the
                # resistive term is the same in every cell and only its differences count)
                x, Bn, ok = xt, Bt, True
                break
            x, Bn, r1, r2, s1, s2, sens, rho_y, Ky, f0 = xt, Bt, t1, t2, u1, u2, sens_t, rho_t, Ky_t, ft
        if not ok:
            raise RuntimeError(f"StriatedSheet.step: no convergence in {maxit} iterations at t = {self.t + dt:g} (residual {f0:.1e})")
        return x, Bn

    def _jacobian(self, dt, sens, rho_y, Ky, Gy, Gs, Gyc, Gsc):
        """The Jacobian of the two residuals (dense model), from the cells' nine sensitivities. The cells answer to
        the macro current along the filaments (Gyc x), to the crossing current (-Gsc x) and to the normal field,
        with E0, their moment Mc and their resistance Ry to the crossing current, which the residual multiplies
        by the triangle's own Ky. Until 0.112.1 the answers to the crossing current and those of Ry were left
        out: with transport current towards saturation Newton then converged linearly and, from about a third of
        Ic on two helical layers, not at all."""
        m, N, Ne = self.model.mesh, self.N, self.Ne
        Sn, PmN, A, M = self._Snj[:, :N], self.Pm[:N], m.area, self._Mj
        if self.rows is not None:  # the rows' blocks: every filament of a station answers to every other
            dE0_x, dMc_x, dRy_x = ((sens.matrix(o, 0) @ Gy - sens.matrix(o, 2) @ Gs).toarray() for o in range(3))
            dE0_b, dMc_b, dRy_b = (sens.matrix(o, 1).toarray() for o in range(3))
        else:
            col = lambda a, b: (Gyc.multiply(sens[:, a][:, None]) - Gsc.multiply(sens[:, b][:, None])).toarray()
            dE0_x, dMc_x, dRy_x = col(0, 4), col(1, 5), col(6, 8)
            # the cells' answers to the normal field, which they take as their group's mean
            blk = lambda a: np.diag(sens[:, a]) if self.Avg is None else self.Avg.multiply(sens[:, a][:, None]).toarray()
            dE0_b, dMc_b, dRy_b = blk(2), blk(3), blk(7)
        if self.Avg is not None and self.within:
            dE0_x = dE0_x + self._rho_within(dt) * (self.Dev @ Gy).toarray()
        AK = (A * Ky)[:, None]
        J = np.zeros((N + Ne, N + Ne))
        J[:N, :N] = M @ (np.eye(N) + PmN @ dMc_x) / dt + Gy.T @ (A[:, None] * dE0_x) + (Gs.T @ Gs.multiply((A * rho_y)[:, None])).toarray() - Gs.T @ (AK * dRy_x)
        J[:N, N:] = M @ (PmN @ dMc_b) / dt + Gy.T @ (A[:, None] * dE0_b) - Gs.T @ (AK * dRy_b)
        J[N:, :N] = -Sn - Sn @ PmN @ dMc_x
        J[N:, N:] = np.eye(Ne) - Sn @ PmN @ dMc_b
        return J

    def _lin(self, v, db, dt, sens, rho_y, Ky, fast=False):
        """The two residuals' tangent answer to a change v (Nd,) of the state, terminal currents included, and db
        of the cells' normal field: the Jacobian's action, and what the start of a step with new terminal
        currents is predicted with."""
        N, A = self.N, self._area
        gs = self.Gs @ v
        gyr = self.Gy @ v
        if self.rows is not None:
            dE0, dMc, dRy = sens.apply(gyr, db, -gs)
        else:
            gy, ky, dbc = self._mean(gyr), -self._mean(gs), self._mean(db)
            dE0 = sens[:, 0] * gy + sens[:, 2] * dbc + sens[:, 4] * ky
            dMc = sens[:, 1] * gy + sens[:, 3] * dbc + sens[:, 5] * ky
            dRy = sens[:, 6] * gy + sens[:, 7] * dbc + sens[:, 8] * ky
        if self.Avg is not None and self.within:
            dE0 = dE0 + self._rho_within(dt) * (self.Dev @ gyr)
        dxe = v + self._P(dMc)
        top = self._Mv(dxe) / dt + self.Gy[:, :N].T @ (A * dE0) + self.Gs[:, :N].T @ (A * (rho_y * gs - Ky * dRy))
        return top, db - self._field_o(dxe, fast=fast)

    def _rows_definite(self, sens, dt):
        """Per station, area x (dE0/dKm of the rows - their 2D potential / dt) between its triangles, symmetric
        part, with the negative eigenvalues set to zero: sparse (Ne, Ne), positive semidefinite."""
        import scipy.sparse as sp

        r = self.rows
        B = (sp.diags(self._area) @ (sens.matrix(0, 0) - r.Uop / dt)).tocoo()
        if getattr(self, "_st_local", None) is None:
            st = r.group // r.cell.nf
            order = np.argsort(st, kind="stable")
            start = np.searchsorted(st[order], np.arange(r.ns + 1))
            local = np.empty(self.Ne, np.int64)
            local[order] = np.arange(self.Ne) - start[st[order]]
            self._st_local = st, local, int(np.diff(start).max()), order, start
        st, local, k, order, start = self._st_local
        D = np.zeros((r.ns, k, k))
        np.add.at(D, (st[B.row], local[B.row], local[B.col]), B.data)
        w, V = np.linalg.eigh(0.5 * (D + D.transpose(0, 2, 1)))
        self.stats["pc_clipped"] = int(np.sum(w < 0.0))
        D = np.einsum("sik,sk,sjk->sij", V, np.maximum(w, 0.0), V)
        rows_, cols_, vals = [], [], []
        for s_ in range(r.ns):
            ix = order[start[s_] : start[s_ + 1]]
            n_ = len(ix)
            rows_.append(np.repeat(ix, n_))
            cols_.append(np.tile(ix, n_))
            vals.append(D[s_, :n_, :n_].ravel())
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows_), np.concatenate(cols_))), shape=(self.Ne, self.Ne))

    def _krylov_step(self, dt, r1, r2, s1, s2, sens, rho_y, Ky, eta=None):
        """The Newton correction (dx, dBn) by flexible GMRES on the products: the rows scaled by the residuals'
        own scales, preconditioned from the right by a sparse LU of M_near / dt + the law's tangent on the macro
        unknowns and by the identity on the cells' field. The LU is kept until GMRES needs more than 60
        iterations with it and 1.6 times what it needed when it was new; where GMRES runs out of its m iterations
        it goes on once for the residual that is left (0.119.1)."""
        import scipy.sparse as sp

        from ..linalg.gmres import fgmres

        model, N, A = self.model, self.N, self._area
        pad = np.zeros(self.Nd)
        Gy, Gs = self.Gy[:, :N], self.Gs[:, :N]
        Gyc, Gsc = (Gy, Gs) if self.Avg is None else ((self.Avg @ Gy).tocsr(), (self.Avg @ Gs).tocsr())

        def op(v):
            pad[:N] = v[:N]
            top, bot = self._lin(pad, v[N:], dt, sens, rho_y, Ky, fast=True)
            return np.concatenate([top / s1, bot / s2])

        def factor():
            # the symmetric part of the law's tangent: the cross terms between the two current directions are
            # left to GMRES, the crossing current's own (Ky dRy/dKy >= 0) is in
            if self.rows is not None:
                # the rows' tangent and the 2D potential taken out are symmetric to a few 1e-4 only (the rows'
                # blocks with the triangles' areas, the strips' mean potential): their symmetric part, so that
                # the matrix can go to CHOLMOD. Unsymmetric (until 0.119.1) it went to SuperLU every time, for
                # the same GMRES counts.
                Jr = Gy.T @ sp.diags(A) @ sens.matrix(0, 0) @ Gy - self._Uw[:, :N] / dt
                Jl = (0.5 * (Jr + Jr.T) + Gs.T @ sp.diags(A * rho_y) @ Gs + Gs.T @ sp.diags(A * Ky) @ sens.matrix(2, 2) @ Gs).tocsc()
            else:
                Jl = (Gy.T @ sp.diags(A * sens[:, 0]) @ Gyc + Gs.T @ sp.diags(A * rho_y) @ Gs + Gs.T @ sp.diags(A * Ky * sens[:, 8]) @ Gsc).tocsc()
            if self.Avg is not None and self.within:
                Jl = (Jl + Gy.T @ sp.diags(A * self._rho_within(dt)) @ self.Dev @ Gy).tocsc()
            A_ = (model.Mn / dt + Jl).tocsc()
            mode = self.pc_potential
            if self.rows is not None and mode != "search":
                # a choice in place of the search below (experimental): "clip", or a fixed share of the potential
                chol = lambda f: isinstance(f, CholmodFactor) or getattr(f, "kind", "") == "cholesky"
                if mode == "clip":
                    # the matrix as it is where it is positive definite (it is the better preconditioner there: on a
                    # ramp of ten helical layers clipping every station cost twice the iterations); where it is
                    # not, the rows' tangent less the potential without its negative eigenvalues, station by station
                    f = self._timed("factor", factorize, A_, lambda: None, spd=True, cholmod=True)
                    self.stats["pc_clipped"] = 0
                    if not chol(f):
                        At = (A_ - 0.5 * (Jr + Jr.T) + Gy.T @ self._rows_definite(sens, dt) @ Gy).tocsc()
                        f = self._timed("factor", factorize, At, lambda: splu(At), spd=True, cholmod=True)
                else:
                    U = self._Uw[:, :N]
                    At = A_ if float(mode) == 1.0 else (A_ + (1.0 - float(mode)) * (0.5 * (U + U.T) / dt)).tocsc()
                    f = self._timed("factor", factorize, At, lambda: splu(At), spd=True, cholmod=True)
            elif self.rows is not None and (have_cholmod() or use_dense(N, A_.nnz, 8)):
                # With rows= this matrix was NOT positive definite on a cable of 21 layers where the rows are
                # inductive (a plateau, BDF2 steps): it went to SuperLU and was a poor preconditioner, 290 to 500
                # GMRES a step where the definite one of the step before needed 130 (0.119.1, the cable project's
                # request 14). With less of the rows' 2D potential taken out it is definite again and good (180 to
                # 190): the Cholesky factorisation is tried with the share that held last time plus a fifth, then
                # a fifth less each time; with none that holds, the LU without the potential. (Without CHOLMOD on
                # the sparse route nothing can tell, and the matrix goes to SuperLU as it is.)
                # WHY it loses definiteness (found 2026-12-30; ``test_why_the_rows_preconditioner_loses_
                # definiteness``): this matrix is the Jacobian's block on the macro unknowns less ONE term. Where
                # the rows are inductive, their tangent less the potential is negative: the filaments' moments
                # screen the row's own currents, so the row's exact 2D inductance is below that of the uniform
                # strips the macro model gave up (per metre, in units of mu0 / 2 pi: -0.16 to -1.16 for five
                # filaments with grooves of 0.026 of their width). In the Jacobian the same moments carry their 3D
                # flux, (M - U) P dMc/dKm / dt, and that term is left out here because it is dense. The gain is
                # kept, what answers it is not, and the matrix goes below zero on the modes whose inductance is
                # smaller than the gain: currents that alternate between neighbouring tapes. On six helical
                # layers (2339 unknowns, a plateau step): 24 negative eigenvalues, -3.3e-11 to -1.4e-11, on which
                # M / dt is +1.1e-10, tangent less potential -1.3e-10 and the term left out +1.2e-10, so that the
                # Jacobian's own block is +9.0e-11 to +1.0e-10 there and its Schur complement +8e-11 to +1.2e-10.
                # NOT the cause: the truncation of the near field (the near and the whole inductance are both
                # positive definite, and the whole one in its place leaves 4.5e-11 below zero), the symmetric
                # part, the cells' identity block. A single endless tape has no such mode: its block is the
                # Jacobian's to 1.4e-4.
                # Tried and not better: the term left out on the near pattern (it is dense all the same, 31 % off
                # the whole one at pc_factor 0.5 and 10 % at 2, and the sum is still indefinite: 64 to 72 GMRES a
                # system against 55); fixed shares below 0.8 (57 to 61); see ``pc_potential`` for "clip".
                U = self._Uw[:, :N]
                U = (0.5 * (U + U.T) / dt).tocsc()
                share = min(1.0, round(self._pc_share + 0.2, 1))
                while True:
                    At = A_ if share == 1.0 else (A_ + (1.0 - share) * U).tocsc()
                    f = self._timed("factor", factorize, At, (lambda At=At: splu(At)) if share <= 0.0 else (lambda: None), spd=True, cholmod=True)
                    if isinstance(f, CholmodFactor) or getattr(f, "kind", "") == "cholesky" or share <= 0.0:
                        break
                    share = max(0.0, round(share - 0.2, 1))
                self._pc_share = self.stats["pc_potential_share"] = share
            else:
                f = self._timed("factor", factorize, A_, lambda: splu(A_), spd=True, cholmod=True)
            # dense LAPACK where the near field is dense enough; on the sparse route CHOLMOD where it is installed and
            # the matrix is symmetric positive definite (the near inductance over dt plus the law's tangent is
            # symmetric; where it is not definite, SuperLU as before). 0.95.0.
            self.stats["factor_kind"] = type(f).__name__
            self.stats["factorisations"] += 1
            return f, 0.0, 0.0

        rhs = -np.concatenate([r1 / s1, r2 / s2])
        eta = self.krylov["eta"] if eta is None else float(eta)
        nb = float(np.linalg.norm(rhs))
        atol = 1e-13 * nb + 1e-300

        def run(P, x0):
            pre = lambda v: np.concatenate([self._timed("precond", P.solve, s1 * v[:N]), s2 * v[N:]])
            y, its, ok, _ = fgmres(op, pre, rhs, eta, self.krylov["m"], atol=atol, x0=x0)
            return y, its, ok

        # The rule is ``linalg.precond.KeptPreconditioner``'s with this model's choices (set where it is made):
        # - retired when GMRES needs more than 60 iterations with it AND 1.6 times what it needed when it was new.
        #   Until 0.119.1 the rule was 60 alone: where a new factorisation itself needs more than 60 (rows= on a cable
        #   of 21 layers at the start of a plateau, the cable project's request 14), every Newton system paid a
        #   factorisation that could not help, 104 of them in 140 steps.
        # - after a miss GMRES goes on from where it stopped, for the residual that is left, with a new factorisation
        #   if the old one was not of this state. Until 0.119.1 it started again from zero after a factorisation: the m
        #   iterations already done were thrown away, also where the factorisation was new.
        kept = self._kept
        before = kept.continued
        y, its, ok = kept.solve(dt, factor, run, self.krylov["m"])
        self.stats["gmres"] += its
        if kept.continued > before:
            self.stats["gmres_restarts"] = self.stats.get("gmres_restarts", 0) + 1
        if not ok:
            self.stats["gmres_failures"] += 1
            import warnings

            warnings.warn(f"StriatedSheet: GMRES did not reach {eta:g} in 2 x {self.krylov['m']} iterations; the Newton correction is inexact.", stacklevel=3)
        return y

    def run(self, B, t_end, dt, currents=None):
        """Uniform steps of dt from the present state to t_end. B: t -> (3,). Returns the last x."""
        x = getattr(self, "x", np.zeros(self.Nd))
        nst = round((t_end - self.t) / dt)
        for _ in range(nst):
            t0 = self.t
            x = self.step(x, B(t0), B(t0 + dt), dt, None if currents is None else currents(t0 + dt))
        self.x = x
        return x

    def relax(self, B, t_end, dt0, per_doubling=8, currents=None, tol=1e-8):
        """From the present state to t_end on a plateau (or any stretch on which the state relaxes): steps that
        start at dt0 and double after every ``per_doubling`` equal steps. Returns the last x.

        Why not fewer: with a power law the dissipation is E K ~ K^(n + 1), so a state that lags by a fraction of
        a percent, as it does when the step doubles every second step, has n times that in the power at the
        step's end, and the loss book is made of those. Measured (six filaments, n = 30, a plateau of 1022 s from
        steps of 1 s, bdf2; against 32 per doubling): 2 per doubling +12.9 % in the loss with the moment's drift
        2.9 % low; 4: +3.4 %; 8: +0.8 %; 16: +0.16 %. The rectangle book of implicit Euler is 16 % LOW at 2.
        Those numbers are of the scheme until 0.122.8, in which the step at every doubling was an Euler step. With
        BDF2 through the change of step (0.122.9; a plateau of 254 s, against 32 per doubling): 1 per doubling
        -22.7 % (before +35.6 %), 2: -5.7 % (+12.1 %), 4: -1.3 % (+3.4 %), 8: -0.24 % (+0.76 %), 16: -0.04 %
        (+0.14 %); the drift of the moment +1.9 % at 2 and +0.09 % at 8, as before with the other sign. A third of
        the error at the same steps, and the reason for the rule unchanged: 8 stays the default."""
        if per_doubling < 1:
            raise ValueError("relax: per_doubling is at least 1")
        x = getattr(self, "x", np.zeros(self.Nd))
        dt = float(dt0)
        # the first step is an Euler step: a plateau begins at a corner of the excitation, and a BDF2 step across it
        # differentiates through the kink. Measured on the case of the docstring with the history kept: the
        # plateau's loss converges to a value 3.1 % low, whatever the steps per doubling.
        self._hist = None
        while self.t < t_end - 1e-12 * max(abs(t_end), 1.0):
            for _ in range(int(per_doubling)):
                h = min(dt, t_end - self.t)
                if h <= 1e-12 * max(abs(t_end), 1.0):
                    break
                t0 = self.t
                x = self.step(x, B(t0), B(t0 + h), h, None if currents is None else currents(t0 + h), tol=tol)
            dt *= 2.0
        self.x = x
        return x

    def moment(self, periodic_axis=None):
        """The magnetic moment (A m^2): that of the macro currents, plus the filaments' magnetisation, which is the
        cells' moment density times the area along the normal. (Not ``model.moment(x_eff)``: the nodal form of Mc
        that the field uses goes to zero at the rim and loses the edge filaments' share, 17 % of the moment on a
        tape of six filaments.)
        periodic_axis: for one period of an endless structure along that axis, the transverse moment per period
        with the macro part from ``model.moment_periodic``. **Compare it with the resolved model's
        ``moment_periodic``, never with its ``moment`` or its record "m":** those are 1/2 int r x K over the period,
        which counts an endless filament's magnetisation at half (the other half closes at infinity), while the
        cells' moment here is whole. On the cable project's three layers that mismatch read as "40 % high"."""
        m = self.model.mesh
        cell = np.sum((m.area * self.Mc)[:, None] * m.n, axis=0)
        if periodic_axis is None:
            return self.model.moment(self.x) + cell
        cell[periodic_axis] = 0.0
        return self.model.moment_periodic(self.x, axis=periodic_axis) + cell
