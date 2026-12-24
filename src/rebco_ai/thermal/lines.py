"""Heat on lines: many 1D fields T_i(z, t) on one interval, each on an h-p mesh of its own, coupled at equal z.

    d/dt H_i(T_i) - d/dz (kappa_i(T_i) dT_i/dz) + sum over the couplings of (G(T) T)_i = q_i(t, z, T_i)

H_i is the enthalpy per metre of line (J/m), kappa_i the conductance along it (W m / K), a coupling a small set of
lines with a conductance matrix per metre (W / (m K)) at every z, q_i a source (W/m). The ends are adiabatic, or
linked to another line's end through a conductance. This is the heat equation of a body that is extruded along z
when its cross-section is discretised first: a line per node of the cross-section (``docs/dev/QUENCH_PROPAGATION.md``).

**The space.** Each line has its own partition of the interval and its own degree per element: the two vertex
functions and the integrated Legendre (Lobatto) functions of degree 2 to p. In one dimension that needs no
constraint between neighbours. Terms of one line are integrated element by element, terms between lines on the
union of the lines' breakpoints.

**Time.** Rothe's method: the step is discretised in time first (implicit Euler, or BDF2 with variable steps, on
the enthalpy), and the space of each step is its own. The old solutions are functions, evaluated where the new
mesh integrates them, so nothing is projected between meshes; the step's equation tested with the constant
conserves the heat to the Newton tolerance and the quadrature's accuracy on any mesh.

**Adaptivity: a reference solution, and a competition of its projections.** After the step's Newton iteration a
reference solution is made: the step's equation on the space with every element cut in two and its degree raised
by one, solved for all its unknowns (one sparse solve, from the residual and the Jacobian assembled once on that
finer space). The error estimate, in kelvin, is what of the reference the present space cannot hold: its
distance from its own projection on that space. An element is refined where that exceeds the tolerance ``atol + rtol |T - T_ref|``. How, is decided by
projecting the reference on every candidate: the degree raised by one, or the element cut with any pair of
degrees for the halves that adds at least one unknown (lower degrees than the parent's included). The candidate
with the largest drop of the projection error per added unknown wins. This is Demkowicz's fully automatic h-p
scheme in its one-dimensional form, with the reference made element by element in place of a global fine solve.
A top function that carries less than ``coarsen`` times the tolerance is dropped, and two sibling elements that
their parent represents to that accuracy are merged. No property of the solution is assumed: no front, no
threshold of the physics. ``p_max = 1`` is the h-only scheme.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.polynomial.legendre import leggauss as _leggauss
from scipy.sparse.linalg import splu

from ..linalg.gmres import fgmres

leggauss = lru_cache(maxsize=None)(_leggauss)


@njit(cache=True)
def _line_blocks(wm, wk, wd, N, dN):
    """Per piece the element matrix sum_q wm N N^T + wk dN dN^T + wd dN N^T (weights (s, q), functions (s, q, m))."""
    s, nq, m = N.shape
    out = np.zeros((s, m, m))
    for i in range(s):
        for q in range(nq):
            a, b, c = wm[i, q], wk[i, q], wd[i, q]
            for u in range(m):
                nu, du = N[i, q, u], dN[i, q, u]
                for v in range(m):
                    out[i, u, v] += (a * nu + c * du) * N[i, q, v] + b * du * dN[i, q, v]
    return out


@njit(cache=True)
def _coupling_blocks(w, G, N):
    """Per piece the matrix sum_q w N_a G_ab N_b^T over the k lines of a coupling: (s, k m, k m)."""
    s, nq, k, m = N.shape
    out = np.zeros((s, k * m, k * m))
    for i in range(s):
        for q in range(nq):
            for a in range(k):
                for b in range(k):
                    g = w[i, q] * G[i, q, a, b]
                    if g != 0.0:
                        for u in range(m):
                            gu = g * N[i, q, a, u]
                            if gu != 0.0:
                                for v in range(m):
                                    out[i, a * m + u, b * m + v] += gu * N[i, q, b, v]
    return out

@njit(cache=True)
def _positions(rows, cols, indptr, indices):
    """Where each entry (row, col) lies in a CSC pattern with sorted indices (a search within its column)."""
    out = np.empty(len(rows), np.int64)
    for i in range(len(rows)):
        lo, hi, r = indptr[cols[i]], indptr[cols[i] + 1], rows[i]
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if indices[mid] <= r:
                lo = mid
            else:
                hi = mid
        out[i] = lo
    return out


@njit(cache=True)
def _limit_shift(s, z, lv, frac):
    """A shift per vertex made zero at the ends of every line and nowhere steeper than ``frac`` (in place).

    The ends are held: the sweeps limit every other vertex against its neighbours and never an end against its
    own. (Until 2026-12-20 the forward sweep limited the last vertex of a line against the one before it, which
    made it s - lim and not zero wherever the shift next to the end was larger than the limit: the frame then
    moved through the end of the line, the old solutions were read beyond it, and the last element's solution
    oscillated more with every degree it was given, until Newton failed at any step.)"""
    n = len(s)
    end = np.zeros(n, np.bool_)
    for i in range(n):
        if i == 0 or lv[i] != lv[i - 1] or i == n - 1 or lv[i + 1] != lv[i]:
            end[i] = True
            s[i] = 0.0
    for _ in range(4):  # one round is exact unless a sweep lifts a value; the rounds after it settle that
        moved = False
        for i in range(1, n):
            if lv[i] == lv[i - 1] and not end[i]:
                lim = frac * (z[i] - z[i - 1])
                v = min(max(s[i], s[i - 1] - lim), s[i - 1] + lim)
                moved, s[i] = moved or v != s[i], v
        for i in range(n - 2, -1, -1):
            if lv[i] == lv[i + 1] and not end[i]:
                lim = frac * (z[i + 1] - z[i])
                v = min(max(s[i], s[i + 1] - lim), s[i + 1] + lim)
                moved, s[i] = moved or v != s[i], v
        if not moved:
            break


def _factor_solve(A, b):
    """(LU, A^-1 b). The step's matrices have a symmetric pattern and a strong diagonal: minimum degree on A + A^T
    with the pivots kept on the diagonal (a third of COLAMD's fill here). Where that fails or is inaccurate, the
    default (COLAMD with partial pivoting)."""
    try:
        lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01, options=dict(SymmetricMode=True))
        x = lu.solve(b)
        if np.all(np.isfinite(x)) and np.abs(A @ x - b).max() <= 1e-8 * max(np.abs(b).max(), 1e-300):
            return lu, x
    except RuntimeError:
        pass
    lu = splu(A)
    return lu, lu.solve(b)


__all__ = ["LineMesh", "Lines", "from_heat_model", "shapes"]


def shapes(xi, P):
    """(N, dN/dxi), each (P + 1, ...): the vertex functions (1 -+ xi) / 2 and the Lobatto functions of degree 2 to P,
    l_k = (P_k - P_(k-2)) / sqrt(2 (2k - 1)), whose derivatives sqrt((2k - 1) / 2) P_(k-1) are orthonormal on (-1, 1)."""
    xi = np.asarray(xi, float)
    leg = [np.ones_like(xi), xi]
    for k in range(2, P + 1):
        leg.append(((2 * k - 1) * xi * leg[k - 1] - (k - 1) * leg[k - 2]) / k)
    N, dN = np.empty((P + 1, *xi.shape)), np.empty((P + 1, *xi.shape))
    N[0], N[1], dN[0], dN[1] = 0.5 * (1 - xi), 0.5 * (1 + xi), -0.5, 0.5
    for k in range(2, P + 1):
        N[k], dN[k] = (leg[k] - leg[k - 2]) / np.sqrt(2.0 * (2 * k - 1)), np.sqrt(0.5 * (2 * k - 1)) * leg[k - 1]
    return N, dN


_LMAX = np.r_[1.0, 1.0, [np.abs(shapes(np.linspace(-1, 1, 2001), 24)[0][k]).max() for k in range(2, 25)]]  # max |function| per degree


class LineMesh:
    """The partitions of all lines. line, a, b, p: per element its line, its ends and its degree; lev, pos: how often
    its base element was cut and where in it the element lies (siblings are 2m and 2m + 1 of one level).
    brk: per element, True where the field need not be continuous with the element before it on the line (two
    unknowns at that point): for a line that conducts nothing along z under a source that jumps there."""

    def __init__(self, line, a, b, p, lev, pos, n_lines, z0, z1, brk=None):
        o = np.lexsort((a, line))
        self.brk = np.zeros(len(o), bool) if brk is None else np.asarray(brk, bool)[o]
        self.line, self.a, self.b, self.p = np.asarray(line, int)[o], np.asarray(a, float)[o], np.asarray(b, float)[o], np.asarray(p, int)[o]
        self.lev, self.pos = np.asarray(lev, int)[o], np.asarray(pos, np.int64)[o]
        self.n_lines, self.z0, self.z1, self.S = int(n_lines), float(z0), float(z1), 2.0 * (float(z1) - float(z0))
        self.ne = len(self.a)
        self.first = np.searchsorted(self.line, np.arange(self.n_lines + 1))  # the first element of each line
        if np.any(np.diff(self.first) < 1):
            raise ValueError("a line without elements")
        new = self.brk.copy()
        new[self.first[:-1]] = True  # a line starts a piece, and so does a break
        self.v0 = np.arange(self.ne) + np.cumsum(new) - 1  # vertex unknowns: piece after piece, in the order of z
        self.nv = self.ne + int(new.sum())
        self.b0 = self.nv + np.r_[0, np.cumsum(self.p - 1)[:-1]]  # an element's first bubble
        self.ndof = self.nv + int((self.p - 1).sum())
        self.zv, self.lv = np.empty(self.nv), np.empty(self.nv, int)  # the vertices
        self.zv[self.v0 + 1], self.lv[self.v0 + 1] = self.b, self.line
        self.zv[self.v0], self.lv[self.v0] = self.a, self.line
        self.key = (self.zv - self.z0) + self.lv * self.S
        self.ekey = (self.a - self.z0) + self.line * self.S
        self.ve = np.empty(self.nv, int)  # the element a vertex is evaluated in
        self.ve[self.v0 + 1] = np.arange(self.ne)
        self.ve[self.v0] = np.arange(self.ne)

    @classmethod
    def uniform(cls, n_lines, z0, z1, n=1, p=1):
        """n elements of degree p on every line."""
        z = np.linspace(z0, z1, n + 1)
        ln = np.repeat(np.arange(n_lines), n)
        return cls(ln, np.tile(z[:-1], n_lines), np.tile(z[1:], n_lines), np.full(n * n_lines, p), np.zeros(n * n_lines, int), np.zeros(n * n_lines, np.int64), n_lines, z0, z1)

    def locate(self, line, z):
        """The element of each point (line, z)."""
        k = np.searchsorted(self.ekey, (np.asarray(z, float) - self.z0) + np.asarray(line) * self.S, side="right") - 1
        return np.clip(k, self.first[line], self.first[np.asarray(line) + 1] - 1)

    def basis(self, e, z, P=None):
        """(dofs, N, dN/dz), each (n, P + 1): the functions of element e[n] at z[n]. Above the element's degree the
        value is zero and the unknown is number 0."""
        P = int(self.p[e].max()) if P is None else P
        h = self.b[e] - self.a[e]
        N, dN = shapes((2.0 * z - self.a[e] - self.b[e]) / h, P)
        k = np.arange(P + 1)[:, None]
        on = k <= self.p[e][None, :]
        dofs = np.where(k < 2, self.v0[e][None, :] + k, self.b0[e][None, :] + k - 2)
        return np.where(on, dofs, 0).T, np.where(on, N, 0.0).T, np.where(on, dN * (2.0 / h), 0.0).T

    def eval(self, coef, line, z, deriv=False, inside=None):
        """The field (or its derivative along z) at the points (line, z). inside: points that say on which side of a
        breakpoint the value is taken (the element that holds them)."""
        line, z = np.broadcast_arrays(np.asarray(line, int), np.asarray(z, float))
        e = self.locate(line.ravel(), z.ravel() if inside is None else np.broadcast_to(inside, z.shape).ravel())
        d, N, dN = self.basis(e, z.ravel())
        return ((dN if deriv else N) * coef[d]).sum(axis=1).reshape(z.shape)

    def end(self, line, which):
        """The vertex unknown at the start (0) or the end (1) of a line (arrays)."""
        line, which = np.asarray(line), np.asarray(which)
        return np.where(which == 0, self.v0[self.first[line]], self.v0[self.first[line + 1] - 1] + 1)

    def at_vertices(self, coef, other):
        """This field at the vertices of the mesh ``other``, each taken on the side of the element that owns it there."""
        e = other.ve
        return self.eval(coef, other.lv, other.zv, inside=other.zv + 1e-6 * (0.5 * (other.a[e] + other.b[e]) - other.zv))

    def pieces(self, *others, keys=()):
        """(line, za, zb): every line cut at its own breakpoints, at those of the other meshes and at further points
        given as ``keys`` ((z - z0) + line S)."""
        u = np.unique(np.concatenate([self.key, *[m.key for m in others], *keys]))
        a, b = u[:-1], u[1:]
        ln = np.floor((a + 1e-9 * self.S) / self.S).astype(int)
        ok = (b - a > 1e-12 * self.S) & (b - ln * self.S <= 0.5 * self.S * (1 + 1e-9))
        return ln[ok], a[ok] - ln[ok] * self.S + self.z0, b[ok] - ln[ok] * self.S + self.z0

    def refined(self, cut=None, dp=None, merge=None, child_p=None):
        """A new mesh: elements ``cut`` in two (their degree kept, or ``child_p`` (n, 2) for the two halves), degrees
        changed by ``dp`` (per element), and the sibling pairs starting at ``merge`` united (the larger degree kept)."""
        keep = np.ones(self.ne, bool)
        p = self.p + (0 if dp is None else np.asarray(dp, int))
        a, b, lev, pos, line = self.a, self.b, self.lev, self.pos, self.line
        parts = []
        if merge is not None and len(merge):
            m = np.asarray(merge, int)
            keep[m], keep[m + 1] = False, False
            parts.append((line[m], a[m], b[m + 1], np.maximum(p[m], p[m + 1]), lev[m] - 1, pos[m] // 2, self.brk[m]))
        if cut is not None and len(cut):
            c = np.asarray(cut, int)
            pc = np.column_stack([p[c], p[c]]) if child_p is None else np.asarray(child_p, int).reshape(-1, 2)
            c, pc = c[keep[c]], pc[keep[c]]
            keep[c] = False
            mid = 0.5 * (a[c] + b[c])
            parts += [(line[c], a[c], mid, pc[:, 0], lev[c] + 1, 2 * pos[c], self.brk[c]), (line[c], mid, b[c], pc[:, 1], lev[c] + 1, 2 * pos[c] + 1, np.zeros(len(c), bool))]
        parts.append((line[keep], a[keep], b[keep], p[keep], lev[keep], pos[keep], self.brk[keep]))
        q = [np.concatenate([x[k] for x in parts]) for k in range(7)]
        return LineMesh(*q[:6], self.n_lines, self.z0, self.z1, brk=q[6])

    def siblings(self):
        """The first elements of the pairs that one cut made."""
        e = np.arange(self.ne - 1)
        ok = (self.line[e] == self.line[e + 1]) & ~self.brk[e + 1] & (self.lev[e] > 0) & (self.lev[e] == self.lev[e + 1]) & (self.pos[e] % 2 == 0) & (self.pos[e + 1] == self.pos[e] + 1)
        return e[ok & np.isclose(self.b[e], self.a[e + 1])]

    def transfer(self, coef, new):
        """The field on the mesh ``new``: its values at the new vertices and, per new element, the bubbles that fit its
        derivative best. Exact where the new space holds the field (a cut, a higher degree)."""
        out = np.zeros(new.ndof)
        out[: new.nv] = self.at_vertices(coef, new)
        if new.ndof > new.nv:
            ln, za, zb = new.pieces(self)
            e = new.locate(ln, 0.5 * (za + zb))
            P = int(max(self.p.max(), new.p.max()))
            m = new.p[e] > 1
            x, w = leggauss(P + 1)
            z = 0.5 * (za[m] + zb[m])[:, None] + 0.5 * (zb[m] - za[m])[:, None] * x
            du = self.eval(coef, ln[m][:, None], z, deriv=True)
            en = np.repeat(e[m], len(x))
            d, _, dN = new.basis(en, z.ravel(), int(new.p.max()))
            h = (new.b[en] - new.a[en])[:, None]
            c = (0.5 * (zb[m] - za[m])[:, None] * w).ravel()[:, None] * du.ravel()[:, None] * dN * (0.5 * h)  # int du/dz l_k'(xi) dz
            np.add.at(out, d[:, 2:], c[:, 2:])
        return out


class Lines:
    """The heat equation on coupled lines (module docstring).

    n_lines, z0, z1
    enthalpy   callable(T, line) -> (H, dH/dT): J/m and J/(m K), arrays like T
    conduct    callable(T, line) -> W m / K along the line (0 for a line that conducts nothing along z)
    couplings  list of (nodes (n, k) of line numbers, G) with G: callable(T (m, k), which (m,)) -> (m, k, k), the
               conductance matrices in W / (m K) of the couplings ``which`` at the temperatures T of their k lines;
               a third entry "mean" says that G depends on the mean of the k temperatures only (one evaluation for
               its slope in place of k)
    leap       further cuts of an element in one pass where its estimate is far over the tolerance (0: one cut per
               pass, and a pass per level; 2 saves passes where a front enters coarse elements, and over-refines a
               smooth field whose first estimate is large: 37 unknowns in place of 25 on the cosine of the tests)
    eager      when a pass refines at all, it refines every element whose estimate exceeds this fraction of the
               tolerance (1: only those over it). Lines that are coupled need refining one after the other, a
               pass each; below 1 saves passes for a few more unknowns
    redo       a step is solved again on the refined space only where its estimate exceeds this many tolerances;
               below, the step stands and the next one starts on the refined space (1: every step ends within
               the tolerance; 3 with ``space`` = 0.2 lets a step stand at 0.6 of the time step's tolerance and
               saves the second solve of nearly every step while a front runs)
    blocks     per line, the number of the block it belongs to: lines that are tightly coupled (the four of one
               cable) share one. Newton's linear systems are then solved by GMRES with the blocks solved exactly
               and the couplings between blocks left to the iteration, and no matrix of all lines is factorised
               (None: the whole matrix is). Each block is a narrow band along z, the blocks are independent of
               each other, and the cost grows in proportion to the unknowns
    moving     True: the time derivative is taken along the solution's own motion (``docs/dev/QUENCH_MOVING_FRAME.md``).
               Per line a shift d(z) is found from the velocity of the level sets over the last step; the old
               solutions are compared with the new one where they came from, and an advective term accounts for
               the shift. A profile that only slides then costs no time error, and the step is limited by what
               changes otherwise. Heat is conserved as without it. False: the fixed frame
    T_heat     None: the time step is controlled by the error of the temperature, atol + rtol |T - T_ref|. A
               temperature: by the error of the ENTHALPY instead, against rtol times the heat taken up so far
               plus the heat it takes to reach T_heat from T_ref; the temperature's error is then only kept
               within ``T_cap`` times its tolerance. Where the heat capacity is small (a cable at a few kelvin
               that runs away) a large error of the temperature is a small error of the heat, and it is the
               heat that decides what the temperature will be once the capacity has grown
    z_uniform  True: nothing in the laws and the source depends on z itself. A line that is uniform along z and
               coupled to uniform lines only then stays uniform, and the error estimate leaves it out
    source     callable(t, z, T, line) -> (q, dq/dT) in W/m, or None
    links      list of (line a, end a, line b, end b, g): arrays of equal length with ends 0 (start) or 1, and
               g: callable(Ta, Tb) -> W/K of each link (arrays), a conductance between the two line ends
    T_ref      the temperature the tolerance's relative part is measured from (the bath)
    atol, rtol the tolerance of a time step: atol + rtol |T - T_ref|, in kelvin
    space      the tolerance in space as a fraction of that. Below one, because the time step's error is estimated
               from solutions on different meshes and sees their differences: with equal tolerances every change
               of mesh looked like a time error of 3 to 5 tolerances and half the steps were rejected
    p_max      the highest degree (1: h only);  h_min: no element shorter than this;  coarsen: see the module
    nodal      True: on first-order elements every integral is taken at the elements' ends (the trapezoid rule: the
               capacity, the couplings and the sources are lumped at the nodes). For lines that share ONE FIXED mesh
               that is coarse against what happens on it: the consistent capacity lets a node beside a steep rise fall
               below its surroundings (from 1.9 K to below 0 K beside a heated section, on elements of 0.1 m), which
               this rule does not. A node then holds half of each element beside it, so a source that ends at a node
               also heats the half element behind the end: put a short element there. Not with ``moving``, and the
               steps must be taken with ``adapt=False``: between different meshes the rule does not conserve the heat
    T_floor    the laws are evaluated at max(T, T_floor): a first-order element may undershoot ahead of a steep rise.
               Below it the enthalpy goes on along its tangent and the other laws are constant, so that the
               residual and Newton's matrix belong together there (``_heat``)"""

    def __init__(self, n_lines, z0, z1, enthalpy, conduct, couplings=(), source=None, links=(), T_ref=0.0, atol=1e-2, rtol=1e-2, p_max=6, h_min=0.0,
                 coarsen=0.1, space=0.2, T_floor=-np.inf, newton_tol=1e-6, max_newton=12, max_passes=8, z_uniform=False, leap=0, eager=1.0, redo=1.0, blocks=None, moving=False, T_heat=None, T_cap=10.0, nodal=False):  # fmt: skip
        self.n_lines, self.z0, self.z1 = int(n_lines), float(z0), float(z1)
        self.enthalpy, self.conduct, self.source = enthalpy, conduct, source
        self.links = [(np.atleast_1d(np.asarray(la, int)), np.atleast_1d(np.asarray(ea, int)), np.atleast_1d(np.asarray(lb, int)), np.atleast_1d(np.asarray(eb, int)), g) for la, ea, lb, eb, g in links]
        self.couplings = [(np.asarray(c[0], int), c[1], len(c) > 2 and c[2] == "mean") for c in couplings]
        self.z_uniform, self.leap, self.eager, self.redo = bool(z_uniform), int(leap), float(eager), float(redo)
        self.T_ref, self.atol, self.rtol, self.p_max, self.h_min, self.coarsen, self.T_floor = T_ref, atol, rtol, int(p_max), float(h_min), coarsen, T_floor
        self.space = float(space)
        self.newton_tol, self.max_newton, self.max_passes = newton_tol, max_newton, max_passes
        self.stats = dict(steps=0, solves=0, newton=0, passes=0, rejected=0)
        self.gmres_rtol = 1e-9
        self.moving, self.nodal = bool(moving), bool(nodal)
        if self.nodal and self.moving:
            raise ValueError("nodal: a fixed mesh in the fixed frame only (moving=False)")
        self.T_heat, self.T_cap = T_heat, float(T_cap)
        self.blocks = None if blocks is None else np.asarray(blocks, int).copy()
        if self.blocks is not None and self.links:  # lines whose ends are linked are solved together: a link is as strong as the line
            from scipy.sparse.csgraph import connected_components

            nb = int(self.blocks.max()) + 1
            i = np.concatenate([self.blocks[la] for la, _, _, _, _ in self.links])
            j = np.concatenate([self.blocks[lb] for _, _, lb, _, _ in self.links])
            self.blocks = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(nb, nb)), directed=False)[1][self.blocks]

    # -- states
    def start(self, T, t=0.0, n=1, p=1, mesh=None):
        """The state at rest: T a number, per line, or callable(z, line). The mesh is ``mesh`` or n elements of
        degree p per line; a callable is interpolated at the vertices only, so give it a mesh that holds it, or
        call ``fit`` afterwards."""
        mesh = mesh if mesh is not None else LineMesh.uniform(self.n_lines, self.z0, self.z1, n, p)
        coef = np.zeros(mesh.ndof)
        coef[: mesh.nv] = T(mesh.zv, mesh.lv) if callable(T) else np.broadcast_to(np.asarray(T, float), (self.n_lines,))[mesh.lv]
        return dict(t=float(t), mesh=mesh, coef=coef, hist=[])

    def fit(self, st, T, passes=12):
        """The state with its mesh refined until it holds the function T(z, line) to the tolerance (by the same
        competition, on the L2 fit). For a start that is not uniform."""
        for _ in range(passes):
            mesh = st["mesh"]
            trial = mesh.refined(cut=np.arange(mesh.ne))
            trial = trial.refined(dp=np.where(trial.p < max(self.p_max, 1) + 1, 1, 0))
            c = np.zeros(trial.ndof)
            c[: trial.nv] = T(trial.zv, trial.lv)
            x = np.linspace(-0.98, 0.98, 9)
            z = 0.5 * (mesh.a + mesh.b)[:, None] + 0.5 * (mesh.b - mesh.a)[:, None] * x
            ln = np.broadcast_to(mesh.line[:, None], z.shape)
            exact = T(z, ln)
            err = np.abs(mesh.eval(st["coef"], ln, z) - exact).max(axis=1)
            bad = np.flatnonzero((err > self.atol + self.rtol * np.abs(exact - self.T_ref).max(axis=1)) & (mesh.b - mesh.a > 2 * self.h_min))
            if not len(bad):
                break
            new = mesh.refined(cut=bad)
            coef = np.zeros(new.ndof)
            coef[: new.nv] = T(new.zv, new.lv)
            st = dict(st, mesh=new, coef=coef)
        return st

    def heat(self, st):
        """J: the integral of the enthalpy over all lines."""
        return float(self.integrate(st, lambda z, T, ln: self._heat(T, ln)[0]).sum())

    def integrate(self, st, f, lines=None):
        """Per line: the integral over z of f(z, T, line) (arrays (pieces, points)); ``lines``: a mask of the lines wanted."""
        out = np.zeros(self.n_lines)
        for q in self._line_terms(st["mesh"], []):
            m = np.ones(len(q["line"]), bool) if lines is None else lines[q["line"]]
            if np.any(m):
                T = np.einsum("sqm,sm->sq", q["N"][m], st["coef"][q["d"][m]])
                ln = np.broadcast_to(q["line"][m][:, None], T.shape)
                np.add.at(out, q["line"][m], (q["w"][m] * f(q["z"][m], T, ln)).sum(axis=1))
        return out

    def points(self, st, lines=None):
        """(line, z, T, weight), flat: the quadrature points of the state's mesh, for integrals that are evaluated often."""
        ln, z, T, w = [], [], [], []
        for q in self._line_terms(st["mesh"], []):
            m = np.ones(len(q["line"]), bool) if lines is None else lines[q["line"]]
            if np.any(m):
                Tq = np.einsum("sqm,sm->sq", q["N"][m], st["coef"][q["d"][m]])
                ln.append(np.broadcast_to(q["line"][m][:, None], Tq.shape).ravel())
                z.append(q["z"][m].ravel())
                T.append(Tq.ravel())
                w.append(q["w"][m].ravel())
        return tuple(np.concatenate(x) for x in (ln, z, T, w))

    def unknowns(self, st):
        return st["mesh"].ndof

    def _clip(self, T):
        return np.maximum(T, self.T_floor)

    def _heat(self, T, ln):
        """(H, c) at any T: the law's down to the floor, along its tangent below. Held constant below the floor, with
        the capacity still in Newton's matrix, the enthalpy gave a node that undershot nothing to hold it and an
        iteration that gained 8 % a time: the step was cut until it stood at a microsecond."""
        Tc = self._clip(T)
        H, c = self.enthalpy(Tc, ln)
        return H + c * (T - Tc), c

    def _rule(self, p):
        """The points and weights on (-1, 1) for an element of degree p."""
        return (np.array([-1.0, 1.0]), np.array([1.0, 1.0])) if self.nodal and p == 1 else leggauss(int(p) + 2)

    # -- the moving frame: maps between an old solution's coordinate x and the present one
    @staticmethod
    def _fwd(chain, line, x):
        """Where the point x of an old solution is now: the shifts of the steps since, one after the other."""
        for m, sh in chain:
            x = x + m.eval(sh, line, x)
        return x

    @staticmethod
    def _inv(chain, line, y):
        """Where the point that is at y now was in the old solution (the shifts are piecewise linear and one-to-one)."""
        line = np.asarray(line)
        for m, sh in reversed(chain):
            y = np.interp((y - m.z0) + line * m.S, (m.zv + sh[: m.nv] - m.z0) + m.lv * m.S, m.zv)
        return y

    def _pulled(self, old, mesh):
        """An old solution at the vertices of ``mesh``, each taken where its point came from."""
        mo, co, chain = old
        if not chain:
            return mo.at_vertices(co, mesh)
        e = mesh.ve
        zin = mesh.zv + 1e-6 * (0.5 * (mesh.a[e] + mesh.b[e]) - mesh.zv)
        return mo.eval(co, mesh.lv, self._inv(chain, mesh.lv, mesh.zv), inside=self._inv(chain, mesh.lv, zin))

    def _old_force(self, mesh, olds, alpha, dt, lines=None):
        """The old solutions' part of the step's residual: sum_k alpha_k int H(T_k(x)) psi(Y_k(x)) dx / dt, integrated
        in each old solution's own coordinate x, with Y_k where x is now. Tested with the constant it is the old
        heat exactly, whatever the shifts: that is the conservation. Constant during Newton's iteration."""
        F = np.zeros(mesh.ndof)
        for a, (mo, co, chain) in zip(alpha[1:], olds, strict=False):
            keys = [((self._inv(chain, mesh.lv, mesh.zv) - mesh.z0) + mesh.lv * mesh.S)]
            for j in range(1, len(chain)):  # the knots of the later shifts, in this solution's coordinate
                mj = chain[j][0]
                keys.append((self._inv(chain[:j], mj.lv, mj.zv) - mesh.z0) + mj.lv * mesh.S)
            ln, xa, xb = mo.pieces(keys=keys)
            if lines is not None:
                k = lines[ln]
                ln, xa, xb = ln[k], xa[k], xb[k]
            if not len(ln):
                continue
            e = mesh.locate(ln, self._fwd(chain, ln, 0.5 * (xa + xb)))
            for p in np.unique(mesh.p[e]):
                sl = np.flatnonzero(mesh.p[e] == p)
                g, w = self._rule(max(p, mo.p.max()))
                x = 0.5 * (xa[sl] + xb[sl])[:, None] + 0.5 * (xb[sl] - xa[sl])[:, None] * g
                lb = np.broadcast_to(ln[sl][:, None], x.shape)
                H = self._heat(mo.eval(co, lb, x, inside=np.broadcast_to(0.5 * (xa[sl] + xb[sl])[:, None], x.shape)), lb)[0]
                d, N, _ = mesh.basis(np.repeat(e[sl], len(g)), self._fwd(chain, lb.ravel(), x.ravel()), int(p))
                np.add.at(F, d, ((0.5 * (xb[sl] - xa[sl])[:, None] * w * H).ravel() * (a / dt))[:, None] * N)
        return F

    def _terms(self, mesh, olds, alpha, dt, lines=None):
        """Everything of a step on one space that does not depend on the new solution."""
        return (self._line_terms(mesh, olds, lines, alpha, dt), self._coupling_terms(mesh, lines), dict(Fold=self._old_force(mesh, olds, alpha, dt, lines)))

    # -- quadrature: everything that does not depend on the solution, per mesh
    def _line_terms(self, mesh, olds, lines=None, alpha=None, dt=None):
        """Per degree: the points of every line element (of the lines in the mask ``lines``). With shifts, also the
        velocity of the frame at the points: the time derivative, by the step's formula, of where each point was."""
        ln, za, zb = mesh.pieces()
        if lines is not None:
            ln, za, zb = ln[lines[ln]], za[lines[ln]], zb[lines[ln]]
        e = mesh.locate(ln, 0.5 * (za + zb))
        moved = alpha is not None and any(chain for _, _, chain in olds)
        out = []
        for p in np.unique(mesh.p[e]):
            s = np.flatnonzero(mesh.p[e] == p)
            x, w = self._rule(p)
            z = 0.5 * (za[s] + zb[s])[:, None] + 0.5 * (zb[s] - za[s])[:, None] * x
            es = np.repeat(e[s], len(x))
            d, N, dN = mesh.basis(es, z.ravel(), int(p))
            sh = (len(s), len(x), int(p) + 1)
            if self.nodal and p == 1:  # the source is asked on the element's side of its ends: it may jump there
                z = z - 0.5e-6 * (zb[s] - za[s])[:, None] * x
            q = dict(line=ln[s], z=z, w=0.5 * (zb[s] - za[s])[:, None] * w, d=d.reshape(sh)[:, 0], N=N.reshape(sh), dN=dN.reshape(sh))
            if moved:
                lb = np.broadcast_to(ln[s][:, None], z.shape)
                q["wadv"] = (alpha[0] * z + sum(a * self._inv(chain, lb.ravel(), z.ravel()).reshape(z.shape) for a, (_, _, chain) in zip(alpha[1:], olds, strict=False))) / dt
            out.append(q)
        return out

    def _coupling_terms(self, mesh, lines=None):
        """Per coupling group and number of points: the points on the union of the breakpoints of each coupling's lines
        (the couplings that touch a line of the mask ``lines``)."""
        out = []
        for g, (nodes, _, _) in enumerate(self.couplings):
            which = np.arange(len(nodes)) if lines is None else np.flatnonzero(lines[nodes].any(axis=1))
            if not len(which):
                continue
            nodes = nodes[which]
            n, k = nodes.shape
            start = mesh.v0[mesh.first[nodes]].ravel()
            cnt = mesh.v0[mesh.first[nodes + 1] - 1].ravel() + 2 - start  # vertices of each (coupling, slot)
            idx = np.repeat(start - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
            j = np.repeat(np.repeat(np.arange(n), k), cnt)
            u = np.unique((mesh.zv[idx] - mesh.z0) + j * mesh.S)
            a, b = u[:-1], u[1:]
            jj = np.floor((a + 1e-9 * mesh.S) / mesh.S).astype(int)
            ok = (b - a > 1e-12 * mesh.S) & (b - jj * mesh.S <= 0.5 * mesh.S * (1 + 1e-9))
            jj, za, zb = jj[ok], a[ok] - jj[ok] * mesh.S + mesh.z0, b[ok] - jj[ok] * mesh.S + mesh.z0
            el = mesh.locate(nodes[jj], 0.5 * (za + zb)[:, None])  # (pieces, k)
            P = mesh.p[el].max(axis=1)
            for p in np.unique(P):
                s = np.flatnonzero(P == p)
                x, w = self._rule(p)
                z = 0.5 * (za[s] + zb[s])[:, None] + 0.5 * (zb[s] - za[s])[:, None] * x
                es = np.repeat(el[s][:, None, :], len(x), axis=1)  # (s, q, k)
                d, N, _ = mesh.basis(es.ravel(), np.repeat(z[:, :, None], k, axis=2).ravel(), int(p))
                sh = (len(s), len(x), k, int(p) + 1)
                out.append(dict(g=g, j=which[jj[s]], w=0.5 * (zb[s] - za[s])[:, None] * w, d=d.reshape(sh)[:, 0], N=N.reshape(sh)))
        return out

    # -- the step's equation
    def _assemble(self, mesh, coef, t, dt, alpha, terms, split=False):
        """(R, J) of the step: alpha[0] H(T) + sum alpha[k] H(T_old k), over dt, and the rest at the new time.
        split: also the capacity's part of J alone (alpha[0] C / dt)."""
        lines, coup = terms[:2]
        cache = terms[2] if len(terms) > 2 else {}
        R = cache["Fold"].copy() if "Fold" in cache else np.zeros(mesh.ndof)
        rows, cols, vals, mass = [], [], [], []
        for q in lines:
            cd = coef[q["d"]]
            T = np.einsum("sqm,sm->sq", q["N"], cd)
            dT = np.einsum("sqm,sm->sq", q["dN"], cd)
            ln = np.broadcast_to(q["line"][:, None], T.shape)
            Tc = self._clip(T)
            above = T >= Tc  # below the floor the laws other than the enthalpy are constant: no slope
            H, c = self._heat(T, ln)
            f = alpha[0] * H / dt  # the old solutions' part is the vector Fold of the terms
            m = alpha[0] * c / dt
            if self.source is not None:
                s, ds = self.source(t, q["z"], Tc, ln)
                ds = ds * above
                # For the reference (split) a source that GROWS with the temperature is left out of the operator. The
                # reference has the capacity over the solution's time scale, not the step's; where the source
                # outruns that capacity (a thermal runaway) the operator has no equilibrium to describe, turns
                # indefinite, and gave estimates of 160 tolerances that no refinement could bring down.
                f, m = f - s, m - (np.minimum(ds, 0.0) if split else ds)
            kap = self.conduct(Tc, ln)
            eps = 1e-6 * np.maximum(np.abs(Tc), 1.0)
            dkap = (self.conduct(Tc + eps, ln) - kap) / eps * above
            adv = q["w"] * q["wadv"] if "wadv" in q else 0.0  # the frame's motion: int w H dpsi/dz
            np.add.at(R, q["d"], np.einsum("sq,sqm->sm", q["w"] * f, q["N"]) + np.einsum("sq,sqm->sm", q["w"] * kap * dT + adv * H, q["dN"]))
            Je = _line_blocks(q["w"] * m, q["w"] * kap, q["w"] * dkap * dT + adv * c, q["N"], q["dN"])
            rows.append(np.repeat(q["d"][:, :, None], q["d"].shape[1], axis=2).ravel())
            cols.append(np.repeat(q["d"][:, None, :], q["d"].shape[1], axis=1).ravel())
            vals.append(Je.ravel())
            if split:
                mass.append(np.einsum("sq,sqm,sqn->smn", q["w"] * alpha[0] * c / dt, q["N"], q["N"]).ravel())
        for q in coup:
            G, by_mean = self.couplings[q["g"]][1:]
            s, nq, k, m = q["N"].shape
            Tn = np.einsum("sqkm,skm->sqk", q["N"], coef[q["d"]])
            Tc, jq = self._clip(Tn).reshape(-1, k), np.repeat(q["j"], nq)
            Gv = G(Tc, jq).reshape(s, nq, k, k)
            flux = np.einsum("sqab,sqb->sqa", Gv, Tn)
            dflux = np.empty((s, nq, k, k))  # d flux_a / d T_c, the conductances' own slope
            if by_mean:
                eps = 1e-6 * np.maximum(np.abs(Tc).max(axis=1), 1.0)
                dflux[:] = (np.einsum("sqab,sqb->sqa", G(Tc + eps[:, None], jq).reshape(s, nq, k, k) - Gv, Tn) / (k * eps.reshape(s, nq, 1)))[:, :, :, None]
            for c in range(0 if by_mean else k):
                eps = 1e-6 * np.maximum(np.abs(Tc[:, c]), 1.0)
                Tp = Tc.copy()
                Tp[:, c] += eps
                dflux[:, :, :, c] = np.einsum("sqab,sqb->sqa", G(Tp, jq).reshape(s, nq, k, k) - Gv, Tn) / eps.reshape(s, nq, 1)
            dflux *= (Tn >= Tc.reshape(s, nq, k))[:, :, None, :]
            np.add.at(R, q["d"], np.einsum("sq,sqa,sqam->sam", q["w"], flux, q["N"]))
            Je = _coupling_blocks(q["w"], Gv + dflux, q["N"])
            dd = q["d"].reshape(s, k * m)
            rows.append(np.repeat(dd[:, :, None], k * m, axis=2).ravel())
            cols.append(np.repeat(dd[:, None, :], k * m, axis=1).ravel())
            vals.append(Je.ravel())
        for la, ea, lb, eb, g in self.links:
            i, j = mesh.end(la, ea), mesh.end(lb, eb)
            Ti, Tj = np.maximum(coef[i], self.T_floor), np.maximum(coef[j], self.T_floor)
            gv = np.asarray(g(Ti, Tj), float)
            eps = 1e-6 * np.maximum(np.abs(Ti), 1.0)
            dgi = (np.asarray(g(Ti + eps, Tj), float) - gv) / eps * (coef[i] >= Ti)
            dgj = (np.asarray(g(Ti, Tj + eps), float) - gv) / eps * (coef[j] >= Tj)
            f = gv * (coef[i] - coef[j])
            np.add.at(R, i, f)
            np.add.at(R, j, -f)
            di, dj = gv + dgi * (coef[i] - coef[j]), -gv + dgj * (coef[i] - coef[j])  # d f / d T_i, d f / d T_j
            rows.append(np.concatenate([i, i, j, j]))
            cols.append(np.concatenate([i, j, i, j]))
            vals.append(np.concatenate([di, dj, -di, -dj]))
        n = mesh.ndof
        if split:  # the entries as they are: the caller builds what it needs of them, once
            return R, np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), np.concatenate(mass)
        if "pattern" not in cache:  # where each entry goes in the matrix: the same for every Newton iteration on these terms
            r, c = np.concatenate(rows), np.concatenate(cols)
            P = sp.coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)).tocsc()  # a counting sort, not a comparison sort
            P.sum_duplicates()
            P.sort_indices()
            cache["pattern"] = (P.indices, P.indptr, _positions(r, c, P.indptr, P.indices))
        indices, indptr, inv = cache["pattern"]
        J = sp.csc_matrix((np.bincount(inv, weights=np.concatenate(vals), minlength=len(indices)), indices, indptr), shape=(n, n))
        return R, J

    @staticmethod
    def _dof_line(mesh):
        """(line, z) of every unknown: a vertex's own place, a bubble's element's middle."""
        line, z = np.empty(mesh.ndof, int), np.empty(mesh.ndof)
        line[: mesh.nv], z[: mesh.nv] = mesh.lv, mesh.zv
        line[mesh.nv :], z[mesh.nv :] = np.repeat(mesh.line, mesh.p - 1), np.repeat(0.5 * (mesh.a + mesh.b), mesh.p - 1)
        return line, z

    def _block_solver(self, J, blk, z, cache):
        """The factorisation of J (CSC) without its entries between blocks (blk, z: the block and the place along z
        of every unknown): every block solved exactly, independently of the others. The unknowns are taken block
        after block and along z inside each, the lines of a block interleaved: each block is then a narrow band
        and the factorisation fills nothing in (line after line inside a block it was four times slower than
        factorising the whole matrix)."""
        if "intra" not in cache:
            col = np.repeat(np.arange(J.shape[0]), np.diff(J.indptr))
            keep = np.flatnonzero(blk[J.indices] == blk[col])
            order = np.lexsort((z, blk))  # a first order; the factorisation finds its own within the blocks
            cache["intra"] = (keep, J.indices[keep], np.r_[0, np.cumsum(np.bincount(col[keep], minlength=J.shape[0]))].astype(np.int32), order)
        keep, indices, indptr, order = cache["intra"]
        B = sp.csc_matrix((J.data[keep], indices, indptr), shape=J.shape)[order][:, order].tocsc()
        lu = splu(B, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01, options=dict(SymmetricMode=True))
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return lambda r: lu.solve(r[order])[inv]

    def _newton(self, mesh, coef, t, dt, alpha, terms):
        """Newton's iteration on one space. Without ``blocks`` the Jacobian is factorised once and the later
        iterations solve with the new Jacobian by GMRES with that factorisation as preconditioner (a new
        factorisation where GMRES does not get there). With ``blocks`` no Jacobian is factorised whole: GMRES with
        the blocks' own factorisation, made once per solve; the whole factorisation only where that fails.
        GMRES is the toolkit's flexible one (``linalg.gmres.fgmres``): it stops on the true residual, and its
        preconditioner may be inexact or in single precision, which is what a GPU route needs."""
        coef, lu, pre = coef.copy(), None, None
        cache = terms[2] if len(terms) > 2 else {}
        count = [0]
        for it in range(self.max_newton):
            R, J = self._assemble(mesh, coef, t, dt, alpha, terms)
            d = None
            atol = 1e-12 * max(1.0, float(np.abs(R).max()))
            if self.blocks is not None and lu is None:
                if pre is None:
                    ln, zd = self._dof_line(mesh)
                    pre = self._block_solver(J, self.blocks[ln], zd, cache)
                    self.stats["block_lu"] = self.stats.get("block_lu", 0) + 1
                d, its, ok, _ = fgmres(lambda v, J=J: J @ v, pre, -R, eta=self.gmres_rtol, m=120, atol=atol)
                count[0] += its
                if not ok or not np.all(np.isfinite(d)):
                    d = None  # the blocks do not carry it: the whole matrix, below
                    self.stats["block_fail"] = self.stats.get("block_fail", 0) + 1
            elif lu is not None:
                d, its, ok, _ = fgmres(lambda v, J=J: J @ v, lu.solve, -R, eta=self.gmres_rtol, m=25, atol=atol)
                count[0] += its
                self.stats["gmres"] = self.stats.get("gmres", 0) + 1
                if not ok or not np.all(np.isfinite(d)):
                    d = None  # the old factorisation no longer serves
            if d is None:
                lu, d = _factor_solve(J, -R)
                self.stats["lu"] = self.stats.get("lu", 0) + 1
            if not np.all(np.isfinite(d)):
                raise RuntimeError("the heat step's Newton iteration left the numbers")
            big = np.abs(d).max()
            coef += d if it < 4 or big < 50.0 else d * (50.0 / big)
            self.stats["newton"] += 1
            if big <= self.newton_tol * max(1.0, np.abs(coef).max()):
                self.stats["solves"] += 1
                self.stats["gmres_its"] = self.stats.get("gmres_its", 0) + count[0]
                return coef
        self.stats["gmres_its"] = self.stats.get("gmres_its", 0) + count[0]
        raise RuntimeError("the heat step's Newton iteration did not converge")

    # -- adaptivity
    def _tol(self, mesh, coef):
        """Per element, in kelvin."""
        v = np.abs(coef[: mesh.nv] - self.T_ref)
        return self.space * (self.atol + self.rtol * np.maximum(v[mesh.v0], v[mesh.v0 + 1]))

    def _active(self, mesh, coef, olds):
        """The lines the error estimate looks at: all, or with ``z_uniform`` those that are not uniform along z (now or
        in the old solutions) and the lines coupled or linked to them."""
        if not self.z_uniform:
            return np.ones(self.n_lines, bool)
        act = np.zeros(self.n_lines, bool)
        for m, c in [(mesh, coef), *[(o[0], o[1]) for o in olds]]:
            v = c[: m.nv]
            lo, hi = np.full(self.n_lines, np.inf), np.full(self.n_lines, -np.inf)
            np.minimum.at(lo, m.lv, v)
            np.maximum.at(hi, m.lv, v)
            act |= (hi - lo > 1e-9 * (1.0 + np.abs(hi))) | (np.diff(m.first) > 1)
            act[m.line[m.p > 1]] = True
        near = act.copy()
        for nodes, _, _ in self.couplings:
            near[nodes[act[nodes].any(axis=1)]] = True
        for la, ea, lb, eb, _ in self.links:
            d = np.abs(coef[mesh.end(la, ea)] - coef[mesh.end(lb, eb)]) > 1e-9 * (1.0 + np.abs(coef[mesh.end(la, ea)]))
            hot = d | act[la] | act[lb]
            near[la[hot]], near[lb[hot]] = True, True
        return near

    def _reference(self, mesh, coef, t, dt, alpha, olds):
        """Per element the local reference solution: the equation solved on the element cut in two with the degree
        raised by one, the element's end values kept. Returns the fine mesh, the reference's coefficients on it, per
        element the temperature the reference adds to the present solution (K), and its two children in the fine mesh.
        The residual is the step's. The operator is the step's with the capacity over the solution's own time scale
        in the element, tau = |T - T_ref| / |dT/dt| (at least the step), in place of the step: what the finer
        functions would hold had they been there while the solution became what it is. With the step itself the
        estimate is the error of one step's increment and falls with the step, so a feature that grows slowly was
        never refined for, however wrong the solution had become."""
        act = self._active(mesh, coef, olds)
        el = np.flatnonzero(act[mesh.line])
        kids = np.full((mesh.ne, 2), -1)
        amp = np.zeros(mesh.ne)
        if not len(el):
            return mesh, coef, amp, kids
        fine = mesh.refined(cut=el)
        h = mesh.b[el] - mesh.a[el]
        kids[el, 0], kids[el, 1] = fine.locate(mesh.line[el], mesh.a[el] + 0.25 * h), fine.locate(mesh.line[el], mesh.a[el] + 0.75 * h)
        dp = np.zeros(fine.ne, int)
        dp[kids[el].ravel()] = 1
        fine = fine.refined(dp=dp)  # the same elements in the same order
        cf = mesh.transfer(coef, fine)
        mask = act if self.z_uniform else None
        R, er, ec, ev, em = self._assemble(fine, cf, t, dt, alpha, self._terms(fine, olds, alpha, dt, mask), split=True)
        rate = np.abs(coef[: mesh.nv] - self._pulled(olds[0], mesh)) / dt
        rise = np.abs(coef[: mesh.nv] - self.T_ref)
        tau = np.maximum(rise[mesh.v0], rise[mesh.v0 + 1]) / np.maximum(np.maximum(rate[mesh.v0], rate[mesh.v0 + 1]), 1e-300)
        scale = dt / np.clip(tau, dt, 1e9 * dt) - 1.0  # J + scale Jm has the capacity over tau
        # The finer functions of all elements are solved for TOGETHER (the coarse unknowns kept). Element by element,
        # each line was corrected with its neighbours held: lines that are tightly coupled (the four of one cable,
        # through its copper) could then not move together, and a variation they share was estimated a hundred
        # times too small (the heated sections of a patterned heater went unseen by the cables under them).
        # The reference: the equation on the finer space of the estimated lines, solved for ALL their unknowns, the
        # present ones included. Two earlier forms were wrong. Element by element, lines that are tightly coupled
        # (the four of a cable) could not move together and a variation they share was estimated a hundredfold
        # too small. With the present unknowns kept and only the added functions free, a line that follows a
        # neighbour (insulation, which conducts nothing along z) showed the NEIGHBOUR's error as its own, however
        # fine it already was: its added functions reached for a correction its kept unknowns could not make.
        # Insulation lines at rest were cut to the shortest element over half a metre for a cable's 0.03 K.
        D = np.zeros(fine.ndof, bool)
        dscale = np.zeros(fine.ndof)
        for side in (0, 1):
            k = kids[el, side]
            for v in (fine.v0[k], fine.v0[k] + 1):
                D[v], dscale[v] = True, scale[el]
            nb = fine.p[k] - 1
            idx = np.repeat(fine.b0[k], nb) + (np.arange(nb.sum()) - np.repeat(np.cumsum(nb) - nb, nb))
            D[idx], dscale[idx] = True, np.repeat(scale[el], nb)
        F = np.flatnonzero(D)
        pos = np.full(fine.ndof, -1)
        pos[F] = np.arange(len(F))
        ev[: len(em)] += dscale[er[: len(em)]] * em  # the capacity's entries are the first len(em): over tau
        er, ec = pos[er], pos[ec]
        k = (er >= 0) & (ec >= 0)
        A = sp.coo_matrix((ev[k], (er[k], ec[k])), shape=(len(F), len(F))).tocsc()
        ref, c = cf.copy(), None
        if self.blocks is not None:  # as Newton's systems: the blocks solved, the rest iterated (the estimate needs four digits)
            A.sum_duplicates()
            A.sort_indices()
            ln, zd = self._dof_line(fine)
            pre = self._block_solver(A, self.blocks[ln[F]], zd[F], {})
            c, _, ok, _ = fgmres(lambda v: A @ v, pre, -R[F], eta=1e-5, m=120, atol=1e-12 * max(1.0, float(np.abs(R[F]).max())))
            if not ok or not np.all(np.isfinite(c)):
                c = None
                self.stats["block_fail"] = self.stats.get("block_fail", 0) + 1
        ref[F] += _factor_solve(A, -R[F])[1] if c is None else c
        # the estimate: what of the reference the present space cannot hold (its distance from its own projection)
        proj = fine.transfer(ref, mesh)
        x = np.array([-0.75, -0.5, -0.25, 0.25, 0.5, 0.75])
        z = 0.5 * (mesh.a[el] + mesh.b[el])[:, None] + 0.5 * (mesh.b[el] - mesh.a[el])[:, None] * x
        ln = np.broadcast_to(mesh.line[el][:, None], z.shape)
        amp[el] = np.abs(fine.eval(ref, ln, z) - mesh.eval(proj, ln, z)).max(axis=1)
        return fine, ref, amp, kids

    @staticmethod
    def _parent_map(p):
        """T[side][k, j]: the parent's Lobatto coefficient of degree k + 2 (k = 0 .. p - 1) of the child function j
        (two vertex functions, then the bubbles of degree 2 .. p + 1) on the left (0) or right (1) child."""
        x, w = leggauss(2 * p + 4)
        out = []
        for side in (0, 1):
            _, dpar = shapes(0.5 * x + (0.5 if side else -0.5), p + 1)
            _, dch = shapes(x, p + 1)
            out.append(np.einsum("kq,jq,q->kj", dpar[2:], dch, w))
        return out

    def _choose(self, mesh, fine, ref, need, kids):
        """For the elements ``need``: what to do, by the competition of projections of the reference solution (H1
        seminorm, end values kept). Candidates: the degree raised by one; the element cut with any degrees (pl, pr)
        of the children that add at least one unknown. The largest drop of the projection error per added unknown
        wins. Returns (cut, child degrees (n, 2), dp)."""
        dp = np.zeros(mesh.ne, int)
        cut, cp = [], []
        for p in np.unique(mesh.p[need]):
            e = need[mesh.p[need] == p]
            L, Rr = kids[e, 0], kids[e, 1]
            h = mesh.b[e] - mesh.a[e]
            uA, uM, uB = ref[fine.v0[L]], ref[fine.v0[L] + 1], ref[fine.v0[Rr] + 1]
            cL = ref[fine.b0[L][:, None] + np.arange(p)]  # degrees 2 .. p + 1
            cR = ref[fine.b0[Rr][:, None] + np.arange(p)]
            T0, T1 = self._parent_map(int(p))
            C = np.column_stack([uA, uM, cL]) @ T0.T + np.column_stack([uM, uB, cR]) @ T1.T  # the parent's coefficients, degrees 2 .. p + 1
            base = (uB - uA) ** 2 / h + (2.0 / h) * (C[:, : p - 1] ** 2).sum(axis=1)  # what the present space holds
            best, what = np.full(len(e), -np.inf), np.zeros((len(e), 2), int)  # what: (0, 0) raise the degree, else the children's
            if p < self.p_max:
                best = (2.0 / h) * C[:, p - 1] ** 2
            lin = ((uM - uA) ** 2 + (uB - uM) ** 2) / (0.5 * h)
            sL = np.column_stack([np.zeros(len(e)), np.cumsum(cL**2, axis=1)]) * (4.0 / h)[:, None]  # bubbles up to degree 1 .. p + 1
            sR = np.column_stack([np.zeros(len(e)), np.cumsum(cR**2, axis=1)]) * (4.0 / h)[:, None]
            can_h = h > 2.0 * self.h_min
            top = min(int(p) + 1, self.p_max)
            for pl in range(1, top + 1):
                for pr in range(1, top + 1):
                    if pl + pr <= p:
                        continue
                    rate = np.where(can_h, (lin + sL[:, pl - 1] + sR[:, pr - 1] - base) / (pl + pr - p), -np.inf)
                    better = rate > best
                    best[better], what[better] = rate[better], (pl, pr)
            up = (what[:, 0] == 0) & np.isfinite(best)
            dp[e[up]] = 1
            hh = what[:, 0] > 0
            cut.append(e[hh])
            cp.append(what[hh])
        return (np.concatenate(cut) if cut else np.zeros(0, int)), (np.concatenate(cp) if cp else np.zeros((0, 2), int)), dp

    def _adapt(self, mesh, coef, t, dt, alpha, olds, may_coarsen):
        """(new mesh or None, largest error estimate over its tolerance): one pass."""
        fine, ref, amp, kids = self._reference(mesh, coef, t, dt, alpha, olds)
        tol = self._tol(mesh, coef)
        able = (mesh.p < self.p_max) | ((mesh.b - mesh.a) > 2.0 * self.h_min)
        need = (amp > tol) & able
        if np.any(need):  # a pass that refines takes along what is close to needing it
            need = (amp > self.eager * tol) & able
        cut, cp, dp = self._choose(mesh, fine, ref, np.flatnonzero(need), kids)
        merge = np.zeros(0, int)
        if may_coarsen:
            # Coarsened is only where the reference itself says the element is finer than needed (it adds less than
            # ``coarsen`` of the tolerance), and the parent loses as little. By what the parent loses alone, a
            # step's first pass took out hundreds of unknowns that its next three passes put back.
            low = self.coarsen * tol
            calm = amp < low
            sib = mesh.siblings()
            sib = sib[calm[sib] & calm[sib + 1]]
            if len(sib):  # what the parent would lose
                par = mesh.refined(merge=sib)
                cpar = mesh.transfer(coef, par)
                x = np.linspace(-0.95, 0.95, 7)
                z = np.concatenate([0.5 * (mesh.a[s] + mesh.b[s])[:, None] + 0.5 * (mesh.b[s] - mesh.a[s])[:, None] * x for s in (sib, sib + 1)], axis=1)
                ln = np.broadcast_to(mesh.line[sib][:, None], z.shape)
                lost = np.abs(mesh.eval(coef, ln, z) - par.eval(cpar, ln, z)).max(axis=1)
                merge = sib[lost < np.minimum(low[sib], low[sib + 1])]
            top = np.zeros(mesh.ne)
            hi = mesh.p > 1
            top[hi] = np.abs(coef[mesh.b0[hi] + mesh.p[hi] - 2]) * _LMAX[mesh.p[hi]]
            drop = hi & calm & (top < low)
            drop[merge], drop[merge + 1] = False, False
            dp = dp - drop.astype(int)
        # the largest estimate among the elements that can still be refined: one at the shortest length and the highest
        # degree is as good as this space gets, and must not send the step round again
        worst = float(np.where(able, amp / tol, 0.0).max())
        self.stats["limit"] = max(self.stats.get("limit", 0.0), float(np.where(able, 0.0, amp / tol).max()))
        self._refines = bool(len(cut) or np.any(dp > 0))
        if not (len(cut) or np.any(dp) or len(merge)):
            return None, worst
        new = mesh.refined(cut=cut, child_p=cp, dp=dp, merge=merge)
        # Where the estimate is far over the tolerance one cut is not enough: with an error like h^(p + 1) it takes
        # log2(estimate / tolerance) / (p + 1) of them. With ``leap`` up to that many more are made now, in place of one per pass.
        more = np.clip(np.ceil(np.log2(np.maximum(amp[cut] / tol[cut], 1.0)) / (cp.max(axis=1) + 1)).astype(int) - 1, 0, self.leap) if len(cut) else np.zeros(0, int)
        ln, c, w = mesh.line[cut], 0.5 * (mesh.a[cut] + mesh.b[cut]), 0.25 * (mesh.b[cut] - mesh.a[cut])
        while np.any(more > 0):
            k = more > 0
            ln, c, w, more = np.repeat(ln[k], 2), (c[k][:, None] + w[k][:, None] * np.array([-1.0, 1.0])).ravel(), np.repeat(0.5 * w[k], 2), np.repeat(more[k] - 1, 2)
            e = new.locate(ln, c)
            e = e[(new.b[e] - new.a[e]) > 2.0 * self.h_min]
            if not len(e):
                break
            new = new.refined(cut=e)
        return new, worst

    # -- stepping
    def replay(self, st, states, order=2, record=None):
        """The steps of an earlier run from the state st again: at the same times, on the same spaces and with the
        same shifts, without the error estimate, Newton started from the earlier solutions. For a run that is
        repeated with laws or sources that have changed a little (the iteration between heat and fields)."""
        for s in states:
            st = self.step(st, s["t"], order, adapt=False, guess=(s["mesh"], s["coef"], s["hist"][0][3]))
            st["space"] = s["space"]
            if "mesh_next" in s:
                st["mesh_next"] = s["mesh_next"]
            self.stats["replayed"] = self.stats.get("replayed", 0) + 1
            if record is not None:
                record(st)
        return st

    def _shift(self, st, dt):
        """The shift of the coming step, per vertex of the state's mesh (None: no motion): the velocity of the level
        sets over the last step, w = -(dT/dt)(dT/dz) / ((dT/dz)^2 + eps^2), times dt. dT/dt at a fixed place is the
        change along the last step's frame less that frame's own velocity times the slope; eps is the tolerance
        over the element length, so that a slope within the tolerance moves nothing. Zero at the ends of a line
        and at its breaks, and nowhere steeper than a half (the map stays one-to-one)."""
        mesh, coef, hist = st["mesh"], st["coef"], st["hist"]
        if not hist:
            return None
        t0, m0, c0, s0 = hist[0]
        dtp = st["t"] - t0
        chain = [(m0, s0)] if s0 is not None else []
        T = coef[: mesh.nv]
        X = self._inv(chain, mesh.lv, mesh.zv)
        DtT = (T - self._pulled((m0, c0, chain), mesh)) / dtp
        h = mesh.b - mesh.a
        slope = (T[mesh.v0 + 1] - T[mesh.v0]) / h
        Tz, hv, cnt = np.zeros(mesh.nv), np.zeros(mesh.nv), np.zeros(mesh.nv)
        for v in (mesh.v0, mesh.v0 + 1):
            np.add.at(Tz, v, slope)
            np.add.at(hv, v, h)
            np.add.at(cnt, v, 1.0)
        Tz, hv = Tz / cnt, hv / cnt
        eps = 3.0 * (self.atol + self.rtol * np.abs(T - self.T_ref)) / hv
        # numerator and denominator are each smoothed along the line before they are divided (a least-squares
        # velocity over a few elements, as in optical flow): the steep part of a profile then sets the velocity
        # of its flat ends too. Point by point, the ratio of two small numbers in the tails gave wild shifts,
        # and at a tolerance of 1e-4 the mesh and the step collapsed (50 000 unknowns, steps of 1e-8).
        num, den = (mesh.zv - X) / dtp * Tz * Tz - DtT * Tz, Tz * Tz + eps * eps
        inner = np.ones(mesh.nv, bool)
        inner[[0, -1]] = False
        inner[1:] &= mesh.lv[1:] == mesh.lv[:-1]
        inner[:-1] &= mesh.lv[:-1] == mesh.lv[1:]
        k = np.flatnonzero(inner)
        for _ in range(6):
            for arr in (num, den):
                arr[k] = 0.25 * arr[k - 1] + 0.5 * arr[k] + 0.25 * arr[k + 1]
        sv = num / den * dt
        sv[mesh.v0[mesh.brk]] = 0.0
        sv[mesh.v0[mesh.brk] - 1] = 0.0
        _limit_shift(sv, mesh.zv, mesh.lv, 0.5)
        if np.abs(sv).max() < 1e-3 * h.min():
            return None
        out = np.zeros(mesh.ndof)
        out[: mesh.nv] = sv
        self.stats["shift"] = max(self.stats.get("shift", 0.0), float(np.abs(sv).max()))
        return out

    def _carried(self, new, old, sh, on):
        """``new`` refined where the fine elements of ``old`` arrive under the shift (given on the mesh ``on``): the
        mesh is to be fine where the profile will be, before the step's first solve."""
        chain = [(on, sh)]
        mid, ya, yb = 0.5 * (old.a + old.b), self._fwd(chain, old.line, old.a + 0.0), self._fwd(chain, old.line, old.b + 0.0)
        moved = np.flatnonzero(np.abs(self._fwd(chain, old.line, mid) - mid) > 0.25 * (old.b - old.a))
        if not len(moved):
            return new
        ym, hi = 0.5 * (ya + yb)[moved], (yb - ya)[moved]
        for _ in range(24):
            e = new.locate(old.line[moved], ym)
            cut = np.unique(e[((new.b - new.a)[e] > 1.5 * hi) & ((new.b - new.a)[e] > 2.0 * self.h_min)])
            if not len(cut):
                break
            new = new.refined(cut=cut)
        e = new.locate(old.line[moved], ym)
        want = new.p.copy()
        np.maximum.at(want, e, old.p[moved])
        return new.refined(dp=want - new.p) if np.any(want > new.p) else new

    def step(self, st, t1, order=2, adapt=True, guess=None):
        """The state at t1. order 2 is BDF2 once there is a step behind (else implicit Euler). With ``adapt`` the
        space is changed until no candidate exceeds the tolerance. The new state has ``lte``: the time
        discretisation's local error over the tolerance (nan until there are enough steps behind), and ``space``:
        the largest error estimate in space over its tolerance, of the last pass that estimated."""
        if self.nodal and adapt:
            raise ValueError("nodal: a fixed mesh only (adapt=False)")
        dt = float(t1) - st["t"]
        hist = st["hist"]
        sh = guess[2] if guess is not None else (self._shift(st, dt) if self.moving else None)
        now = [(st["mesh"], sh)] if sh is not None else []
        if order == 2 and hist:
            w = dt / (st["t"] - hist[0][0])
            before = [(hist[0][1], hist[0][3])] if hist[0][3] is not None else []
            alpha, olds = ((1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)), [(st["mesh"], st["coef"], now), (hist[0][1], hist[0][2], before + now)]
        else:
            alpha, olds = (1.0, -1.0), [(st["mesh"], st["coef"], now)]
        mesh, coef, worst, later = st.get("mesh_next", st["mesh"]), st["coef"], float("nan"), None
        if guess is not None:  # a space and a start that are given (``replay``)
            mesh, coef = guess[:2]
        else:
            if sh is not None:  # from the mesh the last step left (coarsened where it could be), not from the one it used:
                mesh = self._carried(mesh, mesh, sh, st["mesh"])  # else what was fine behind a front stays fine for ever
            # Newton starts from the old solution where it now is, and with a step behind from the straight line
            # through the last two, each where it now is
            start = self._project(olds[0], mesh)
            coef = start + dt / (st["t"] - hist[0][0]) * (start - self._project(olds[1] if len(olds) > 1 else (hist[0][1], hist[0][2], ([(hist[0][1], hist[0][3])] if hist[0][3] is not None else []) + now), mesh)) if hist else start
        for k in range(self.max_passes):
            terms = self._terms(mesh, olds, alpha, dt)
            coef = self._newton(mesh, coef, t1, dt, alpha, terms)
            self.stats["passes"] += 1
            if not adapt:
                break
            new, worst = self._adapt(mesh, coef, t1, dt, alpha, olds, may_coarsen=k == 0)
            if new is None:
                break
            if not self._refines or worst <= self.redo:
                # Nothing to add and something to drop, or the estimate is within ``redo`` tolerances: the solution
                # stands, and the next step starts on the new space.
                later = new
                break
            mesh, coef = new, mesh.transfer(coef, new)
        self.stats["steps"] += 1
        new = dict(t=float(t1), mesh=mesh, coef=coef, hist=[(st["t"], st["mesh"], st["coef"], sh), *hist[:2]])
        new["lte"], new["space"] = self._lte(new, alpha), worst  # both over their tolerance
        if later is not None:
            new["mesh_next"] = later
        return new

    def _project(self, old, mesh):
        """An old solution on ``mesh``, where it now is: the fixed frame's transfer, or with shifts its values at the
        vertices (the bubbles left out: a start for Newton, no more)."""
        mo, co, chain = old
        if not chain:
            return co if mo is mesh else mo.transfer(co, mesh)
        out = np.zeros(mesh.ndof)
        out[: mesh.nv] = self._pulled(old, mesh)
        return out

    def _lte(self, st, alpha):
        """The local error of the last step over the tolerance, from divided differences at the new vertices, each
        old solution taken where its point came from."""
        mesh, h = st["mesh"], st["hist"]
        need = 3 if len(alpha) == 3 else 2
        if len(h) < need:
            return float("nan")
        ts = np.array([st["t"]] + [x[0] for x in h[:need]])
        ys, chain = [st["coef"][: mesh.nv]], []
        for _, m, c, sh in h[:need]:
            chain = ([(m, sh)] if sh is not None else []) + chain
            ys.append(self._pulled((m, c, chain), mesh))
        dd = list(ys)
        for lvl in range(1, need + 1):
            dd = [(dd[i] - dd[i + 1]) / (ts[i] - ts[i + lvl]) for i in range(len(dd) - 1)]
        dt = ts[0] - ts[1]
        if need == 3:
            w = dt / (ts[1] - ts[2])
            err = dt**3 * (1 + w) ** 2 / (w * (1 + 2 * w)) * np.abs(dd[0])  # BDF2: the third derivative over 6 is the third divided difference
        else:
            err = dt * dt * np.abs(dd[0])  # Euler: y'' / 2 is the second
        ratio = err / (self.atol + self.rtol * np.abs(ys[0] - self.T_ref))
        if self.T_heat is None:
            return float(ratio.max())
        H, c = self._heat(ys[0], mesh.lv)
        H0 = self.enthalpy(np.full(mesh.nv, float(self.T_ref)), mesh.lv)[0]
        H1 = self.enthalpy(np.full(mesh.nv, float(self.T_heat)), mesh.lv)[0]
        heat = err * c / np.maximum(self.rtol * (np.abs(H - H0) + (H1 - H0)), 1e-300)
        return float(np.maximum(heat, ratio / self.T_cap).max())

    def run(self, st, t_end, dt, order=2, dt_max=np.inf, dt_min=0.0, adapt=True, record=None):
        """Steps to t_end with the step controlled by the local error (the first steps, which have no estimate, at dt).
        record: callable(state), after every accepted step. Returns the state."""
        k = 3 if order == 2 else 2
        while st["t"] < t_end - 1e-14 * max(abs(t_end), 1.0):
            dt = min(dt, dt_max, t_end - st["t"])
            try:
                new = self.step(st, st["t"] + dt, order, adapt)
            except RuntimeError:
                if dt <= max(dt_min, 1e-14):
                    raise
                dt, self.stats["rejected"] = 0.25 * dt, self.stats["rejected"] + 1
                continue
            e = new["lte"]
            if np.isfinite(e) and e > 1.5 and dt > dt_min:
                dt, self.stats["rejected"] = dt * max(0.2, 0.9 * e ** (-1.0 / k)), self.stats["rejected"] + 1
                continue
            st = new
            if record is not None:
                record(st)
            if np.isfinite(e):
                dt *= min(2.0, max(0.3, 0.9 * max(e, 1e-10) ** (-1.0 / k)))
        return st


def robin_lines(rows):
    """rows: [(area per line (m^2 per m of line), h: W/(m^2 K) or callable(T), T_ext)] -> callable(T, line) ->
    (Q, dQ/dT): W/m leaving each line to the outside, and its slope."""

    def robin(T, ln):
        Q, dQ = np.zeros(np.shape(T)), np.zeros(np.shape(T))
        for a, h, T_ext in rows:
            aa = a[ln]
            m = aa > 0
            if np.any(m):
                hv = h(T[m]) if callable(h) else np.full(m.sum(), float(h))
                dh = (h(T[m] + 1e-4) - h(T[m] - 1e-4)) / 2e-4 if callable(h) else 0.0
                Q[m] += aa[m] * hv * (T[m] - T_ext)
                dQ[m] += aa[m] * (hv + dh * (T[m] - T_ext))
        return Q, dQ

    return robin


def from_heat_model(heat, along=()):
    """A cross-section ``HeatModel`` (2D, per metre) as the arguments of ``Lines``: every node becomes a line along z.

    Returns dict(enthalpy, conduct, couplings, robin):
      enthalpy, conduct, couplings   as ``Lines`` takes them. The capacity is the model's lumped one (blocks and
                                     resolved layers); the blocks numbered in ``along`` conduct along z with their
                                     law's k(T, B) over their nodes' shares of the cross-section, the others do not;
                                     every element of a block, every pair of an interface and every link is a coupling.
      robin(T, line) -> (Q, dQ/dT)   W/m leaving a line through the model's Robin boundaries, to subtract from the source.
    The blocks' fields ``B`` are read when the functions are called, so an electromagnetic coupling may change them."""
    N = heat.N
    cap = []
    for b in heat.blocks:
        w = np.zeros(N)
        w[b.nodes] = b.lv
        cap.append((w, b.law))
    for f in heat.ifaces:
        if f.cap:
            w = np.zeros(N)
            w[f.cap_nodes] = f.cap_w
            cap.append((w, f.layer[1]))

    def enthalpy(T, ln):
        H, c = np.zeros(np.shape(T)), np.zeros(np.shape(T))
        for w, law in cap:
            ww = w[ln]
            m = ww > 0
            if np.any(m):
                H[m] += ww[m] * law.h(T[m])
                c[m] += ww[m] * law.cv(T[m])
        return H, c

    zb = [(heat.blocks[k], np.zeros(N)) for k in along]
    for b, w in zb:
        w[b.nodes] = b.lv
    cnt = [np.maximum(np.bincount(b.el.ravel(), minlength=N), 1) for b, _ in zb]

    def conduct(T, ln):
        kap = np.zeros(np.shape(T))
        for (b, w), n in zip(zb, cnt, strict=True):
            ww = w[ln]
            m = ww > 0
            if np.any(m):
                Bn = np.bincount(b.el.ravel(), weights=np.repeat(b.B, b.m), minlength=N) / n  # the nodes' field: their elements' mean
                kap[m] += ww[m] * b.law.k(T[m], Bn[ln[m]])
        return kap

    couplings = []
    for b in heat.blocks:
        if b.Sa is not None:
            raise ValueError("a block with an axis of anisotropy cannot be extruded yet")
        couplings.append((b.el, lambda Tn, j, b=b: b.law.k(Tn.mean(axis=1), b.B[j])[:, None, None] * b.S[j], "mean"))
    for f in heat.ifaces:
        for nd, M, tf, rf in f.groups:
            couplings.append((nd, lambda Tn, j, f=f, M=M, tf=tf, rf=rf: f._h(Tn.mean(axis=1), tf, rf)[:, None, None] * M[j], "mean"))
    pair = np.array([[1.0, -1.0], [-1.0, 1.0]])
    for lk in heat.links:
        if callable(lk.G):
            couplings.append((np.column_stack([lk.i, lk.j]), lambda Tn, j, lk=lk: np.asarray(lk.G(Tn.mean(axis=1)), float)[:, None, None] * pair, "mean"))
        else:
            couplings.append((np.column_stack([lk.i, lk.j]), lambda Tn, j, lk=lk: np.broadcast_to(lk.G, lk.i.shape)[j][:, None, None] * pair))
    rob = []
    for r in heat.robin:
        a = np.zeros(N)
        np.add.at(a, r.nodes, np.broadcast_to(r.area, r.nodes.shape))
        rob.append((a, r.h, r.T_ext))
    robin = robin_lines(rob)

    return dict(enthalpy=enthalpy, conduct=conduct, couplings=couplings, robin=robin)
