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

**Adaptivity: a local reference solution, and a competition of its projections.** After the step's Newton
iteration, every element gets a reference solution: the step's equation solved on that element alone, cut in two
and with the degree raised by one, its end values kept (a small dense solve per element, from the residual and
the Jacobian assembled once on that finer space). What the reference adds to the solution is the error estimate,
in kelvin. An element is refined where that exceeds the tolerance ``atol + rtol |T - T_ref|``. How, is decided by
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
from numpy.polynomial.legendre import leggauss as _leggauss
from scipy.sparse.linalg import splu

leggauss = lru_cache(maxsize=None)(_leggauss)

__all__ = ["LineMesh", "Lines", "shapes"]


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
    its base element was cut and where in it the element lies (siblings are 2m and 2m + 1 of one level)."""

    def __init__(self, line, a, b, p, lev, pos, n_lines, z0, z1):
        o = np.lexsort((a, line))
        self.line, self.a, self.b, self.p = np.asarray(line, int)[o], np.asarray(a, float)[o], np.asarray(b, float)[o], np.asarray(p, int)[o]
        self.lev, self.pos = np.asarray(lev, int)[o], np.asarray(pos, np.int64)[o]
        self.n_lines, self.z0, self.z1, self.S = int(n_lines), float(z0), float(z1), 2.0 * (float(z1) - float(z0))
        self.ne = len(self.a)
        self.first = np.searchsorted(self.line, np.arange(self.n_lines + 1))  # the first element of each line
        if np.any(np.diff(self.first) < 1):
            raise ValueError("a line without elements")
        self.v0 = np.arange(self.ne) + self.line  # vertex unknowns: line after line, in the order of z
        self.nv = self.ne + self.n_lines
        self.b0 = self.nv + np.r_[0, np.cumsum(self.p - 1)[:-1]]  # an element's first bubble
        self.ndof = self.nv + int((self.p - 1).sum())
        self.zv, self.lv = np.empty(self.nv), np.empty(self.nv, int)  # the vertices
        self.zv[self.v0 + 1], self.lv[self.v0 + 1] = self.b, self.line
        self.zv[self.v0], self.lv[self.v0] = self.a, self.line
        self.key = (self.zv - self.z0) + self.lv * self.S

    @classmethod
    def uniform(cls, n_lines, z0, z1, n=1, p=1):
        """n elements of degree p on every line."""
        z = np.linspace(z0, z1, n + 1)
        ln = np.repeat(np.arange(n_lines), n)
        return cls(ln, np.tile(z[:-1], n_lines), np.tile(z[1:], n_lines), np.full(n * n_lines, p), np.zeros(n * n_lines, int), np.zeros(n * n_lines, np.int64), n_lines, z0, z1)

    def locate(self, line, z):
        """The element of each point (line, z)."""
        k = np.searchsorted(self.key, (np.asarray(z, float) - self.z0) + np.asarray(line) * self.S, side="right") - 1
        return np.clip(k - line, self.first[line], self.first[np.asarray(line) + 1] - 1)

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

    def eval(self, coef, line, z, deriv=False):
        """The field (or its derivative along z) at the points (line, z)."""
        line, z = np.broadcast_arrays(np.asarray(line, int), np.asarray(z, float))
        e = self.locate(line.ravel(), z.ravel())
        d, N, dN = self.basis(e, z.ravel())
        return ((dN if deriv else N) * coef[d]).sum(axis=1).reshape(z.shape)

    def end(self, line, which):
        """The vertex unknown at the start (0) or the end (1) of a line."""
        return self.first[line] + line if which == 0 else self.first[line + 1] + line

    def pieces(self, *others):
        """(line, za, zb): every line cut at its own breakpoints and at those of the other meshes."""
        u = np.unique(np.concatenate([self.key, *[m.key for m in others]]))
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
            parts.append((line[m], a[m], b[m + 1], np.maximum(p[m], p[m + 1]), lev[m] - 1, pos[m] // 2))
        if cut is not None and len(cut):
            c = np.asarray(cut, int)
            pc = np.column_stack([p[c], p[c]]) if child_p is None else np.asarray(child_p, int).reshape(-1, 2)
            c, pc = c[keep[c]], pc[keep[c]]
            keep[c] = False
            mid = 0.5 * (a[c] + b[c])
            parts += [(line[c], a[c], mid, pc[:, 0], lev[c] + 1, 2 * pos[c]), (line[c], mid, b[c], pc[:, 1], lev[c] + 1, 2 * pos[c] + 1)]
        parts.append((line[keep], a[keep], b[keep], p[keep], lev[keep], pos[keep]))
        return LineMesh(*[np.concatenate([q[k] for q in parts]) for k in range(6)], self.n_lines, self.z0, self.z1)

    def siblings(self):
        """The first elements of the pairs that one cut made."""
        e = np.arange(self.ne - 1)
        ok = (self.line[e] == self.line[e + 1]) & (self.lev[e] > 0) & (self.lev[e] == self.lev[e + 1]) & (self.pos[e] % 2 == 0) & (self.pos[e + 1] == self.pos[e] + 1)
        return e[ok & np.isclose(self.b[e], self.a[e + 1])]

    def transfer(self, coef, new):
        """The field on the mesh ``new``: its values at the new vertices and, per new element, the bubbles that fit its
        derivative best. Exact where the new space holds the field (a cut, a higher degree)."""
        out = np.zeros(new.ndof)
        out[: new.nv] = self.eval(coef, new.lv, new.zv)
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
               conductance matrices in W / (m K) of the couplings ``which`` at the temperatures T of their k lines
    source     callable(t, z, T, line) -> (q, dq/dT) in W/m, or None
    links      list of (line a, end a, line b, end b, g) with ends 0 (start) or 1 and g: callable(Ta, Tb) -> W/K
    T_ref      the temperature the tolerance's relative part is measured from (the bath)
    atol, rtol the tolerance of a time step: atol + rtol |T - T_ref|, in kelvin
    space      the tolerance in space as a fraction of that. Below one, because the time step's error is estimated
               from solutions on different meshes and sees their differences: with equal tolerances every change
               of mesh looked like a time error of 3 to 5 tolerances and half the steps were rejected
    p_max      the highest degree (1: h only);  h_min: no element shorter than this;  coarsen: see the module
    T_floor    the laws are evaluated at max(T, T_floor): a first-order element may undershoot ahead of a steep rise"""

    def __init__(self, n_lines, z0, z1, enthalpy, conduct, couplings=(), source=None, links=(), T_ref=0.0, atol=1e-2, rtol=1e-2, p_max=6, h_min=0.0,
                 coarsen=0.1, space=0.2, T_floor=-np.inf, newton_tol=1e-8, max_newton=30, max_passes=8):  # fmt: skip
        self.n_lines, self.z0, self.z1 = int(n_lines), float(z0), float(z1)
        self.enthalpy, self.conduct, self.source, self.links = enthalpy, conduct, source, list(links)
        self.couplings = [(np.asarray(nd, int), G) for nd, G in couplings]
        self.T_ref, self.atol, self.rtol, self.p_max, self.h_min, self.coarsen, self.T_floor = T_ref, atol, rtol, int(p_max), float(h_min), coarsen, T_floor
        self.space = float(space)
        self.newton_tol, self.max_newton, self.max_passes = newton_tol, max_newton, max_passes
        self.stats = dict(steps=0, solves=0, newton=0, passes=0, rejected=0)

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
        g = self._line_terms(st["mesh"], [])
        return float(sum((q["w"] * self.enthalpy(self._clip(np.einsum("sqm,sm->sq", q["N"], st["coef"][q["d"]])), q["line"][:, None])[0]).sum() for q in g))

    def unknowns(self, st):
        return st["mesh"].ndof

    def _clip(self, T):
        return np.maximum(T, self.T_floor)

    # -- quadrature: everything that does not depend on the solution, per mesh
    def _line_terms(self, mesh, olds):
        """Per degree: the points of every line element, cut at the old meshes' breakpoints."""
        ln, za, zb = mesh.pieces(*[m for m, _ in olds])
        e = mesh.locate(ln, 0.5 * (za + zb))
        out = []
        for p in np.unique(mesh.p[e]):
            s = np.flatnonzero(mesh.p[e] == p)
            x, w = leggauss(int(p) + 2)
            z = 0.5 * (za[s] + zb[s])[:, None] + 0.5 * (zb[s] - za[s])[:, None] * x
            es = np.repeat(e[s], len(x))
            d, N, dN = mesh.basis(es, z.ravel(), int(p))
            sh = (len(s), len(x), int(p) + 1)
            out.append(dict(line=ln[s], z=z, w=0.5 * (zb[s] - za[s])[:, None] * w, d=d.reshape(sh)[:, 0], N=N.reshape(sh), dN=dN.reshape(sh),
                            old=[m.eval(c, ln[s][:, None], z) for m, c in olds]))  # fmt: skip
        return out

    def _coupling_terms(self, mesh):
        """Per coupling group and number of points: the points on the union of the breakpoints of each coupling's lines."""
        out = []
        for g, (nodes, _) in enumerate(self.couplings):
            n, k = nodes.shape
            cnt = (mesh.first[nodes + 1] - mesh.first[nodes] + 1).ravel()  # vertices of each (coupling, slot)
            start = (mesh.first[nodes] + nodes).ravel()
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
                x, w = leggauss(int(p) + 2)
                z = 0.5 * (za[s] + zb[s])[:, None] + 0.5 * (zb[s] - za[s])[:, None] * x
                es = np.repeat(el[s][:, None, :], len(x), axis=1)  # (s, q, k)
                d, N, _ = mesh.basis(es.ravel(), np.repeat(z[:, :, None], k, axis=2).ravel(), int(p))
                sh = (len(s), len(x), k, int(p) + 1)
                out.append(dict(g=g, j=jj[s], w=0.5 * (zb[s] - za[s])[:, None] * w, d=d.reshape(sh)[:, 0], N=N.reshape(sh)))
        return out

    # -- the step's equation
    def _assemble(self, mesh, coef, t, dt, alpha, terms):
        """(R, J) of the step: alpha[0] H(T) + sum alpha[k] H(T_old k), over dt, and the rest at the new time."""
        lines, coup = terms
        R = np.zeros(mesh.ndof)
        rows, cols, vals = [], [], []
        for q in lines:
            cd = coef[q["d"]]
            T = np.einsum("sqm,sm->sq", q["N"], cd)
            dT = np.einsum("sqm,sm->sq", q["dN"], cd)
            ln = np.broadcast_to(q["line"][:, None], T.shape)
            Tc = self._clip(T)
            H, c = self.enthalpy(Tc, ln)
            f = alpha[0] * H / dt
            for a, To in zip(alpha[1:], q["old"], strict=False):
                f = f + a * self.enthalpy(self._clip(To), ln)[0] / dt
            m = alpha[0] * c / dt
            if self.source is not None:
                s, ds = self.source(t, q["z"], Tc, ln)
                f, m = f - s, m - ds
            kap = self.conduct(Tc, ln)
            eps = 1e-6 * np.maximum(np.abs(Tc), 1.0)
            dkap = (self.conduct(Tc + eps, ln) - kap) / eps
            np.add.at(R, q["d"], np.einsum("sq,sqm->sm", q["w"] * f, q["N"]) + np.einsum("sq,sqm->sm", q["w"] * kap * dT, q["dN"]))
            Je = (np.einsum("sq,sqm,sqn->smn", q["w"] * m, q["N"], q["N"]) + np.einsum("sq,sqm,sqn->smn", q["w"] * kap, q["dN"], q["dN"])
                  + np.einsum("sq,sqm,sqn->smn", q["w"] * dkap * dT, q["dN"], q["N"]))  # fmt: skip
            rows.append(np.repeat(q["d"][:, :, None], q["d"].shape[1], axis=2).ravel())
            cols.append(np.repeat(q["d"][:, None, :], q["d"].shape[1], axis=1).ravel())
            vals.append(Je.ravel())
        for q in coup:
            G = self.couplings[q["g"]][1]
            s, nq, k, m = q["N"].shape
            Tn = np.einsum("sqkm,skm->sqk", q["N"], coef[q["d"]])
            Tc, jq = self._clip(Tn).reshape(-1, k), np.repeat(q["j"], nq)
            Gv = G(Tc, jq).reshape(s, nq, k, k)
            flux = np.einsum("sqab,sqb->sqa", Gv, Tn)
            dflux = np.empty((s, nq, k, k))  # d flux_a / d T_c, the conductances' own slope
            for c in range(k):
                eps = 1e-6 * np.maximum(np.abs(Tc[:, c]), 1.0)
                Tp = Tc.copy()
                Tp[:, c] += eps
                dflux[:, :, :, c] = np.einsum("sqab,sqb->sqa", G(Tp, jq).reshape(s, nq, k, k) - Gv, Tn) / eps.reshape(s, nq, 1)
            np.add.at(R, q["d"], np.einsum("sq,sqa,sqam->sam", q["w"], flux, q["N"]))
            Je = np.einsum("sq,sqab,sqam,sqbn->sambn", q["w"], Gv + dflux, q["N"], q["N"]).reshape(s, k * m, k * m)
            dd = q["d"].reshape(s, k * m)
            rows.append(np.repeat(dd[:, :, None], k * m, axis=2).ravel())
            cols.append(np.repeat(dd[:, None, :], k * m, axis=1).ravel())
            vals.append(Je.ravel())
        for la, ea, lb, eb, g in self.links:
            i, j = mesh.end(la, ea), mesh.end(lb, eb)
            gv = float(g(max(coef[i], self.T_floor), max(coef[j], self.T_floor)))
            R[i] += gv * (coef[i] - coef[j])
            R[j] += gv * (coef[j] - coef[i])
            rows.append(np.array([i, i, j, j]))
            cols.append(np.array([i, j, j, i]))
            vals.append(gv * np.array([1.0, -1.0, 1.0, -1.0]))
        J = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(mesh.ndof, mesh.ndof)).tocsc()
        return R, J

    def _newton(self, mesh, coef, t, dt, alpha, terms):
        coef = coef.copy()
        for it in range(self.max_newton):
            R, J = self._assemble(mesh, coef, t, dt, alpha, terms)
            d = splu(J).solve(-R)
            if not np.all(np.isfinite(d)):
                raise RuntimeError("the heat step's Newton iteration left the numbers")
            big = np.abs(d).max()
            coef += d if it < 4 or big < 50.0 else d * (50.0 / big)
            self.stats["newton"] += 1
            if big <= self.newton_tol * max(1.0, np.abs(coef).max()):
                self.stats["solves"] += 1
                return coef
        raise RuntimeError("the heat step's Newton iteration did not converge")

    # -- adaptivity
    def _tol(self, mesh, coef):
        """Per element, in kelvin."""
        v = np.abs(coef[: mesh.nv] - self.T_ref)
        return self.space * (self.atol + self.rtol * np.maximum(v[mesh.v0], v[mesh.v0 + 1]))

    def _reference(self, mesh, coef, t, dt, alpha, olds):
        """Per element the local reference solution: the step's equation solved on the element cut in two with the
        degree raised by one, the element's end values kept. Returns the fine mesh, the reference's coefficients on
        it, and per element the temperature the reference adds to the present solution (K)."""
        fine = mesh.refined(cut=np.arange(mesh.ne))
        fine = fine.refined(dp=np.ones(fine.ne, int))
        cf = mesh.transfer(coef, fine)
        R, J = self._assemble(fine, cf, t, dt, alpha, (self._line_terms(fine, olds), self._coupling_terms(fine)))
        J = J.tocsr()
        ref, amp = cf.copy(), np.zeros(mesh.ne)
        for p in np.unique(mesh.p):
            e = np.flatnonzero(mesh.p == p)
            left = 2 * e  # the children of element e are 2e and 2e + 1
            S = np.column_stack([fine.v0[left] + 1] + [fine.b0[left + s] + k for s in (0, 1) for k in range(p)])
            m = S.shape[1]
            A = np.asarray(J[np.repeat(S, m, axis=1).ravel(), np.tile(S, (1, m)).ravel()]).reshape(len(e), m, m)
            c = np.linalg.solve(A, -R[S][:, :, None])[:, :, 0]
            ref[S] += c
            amp[e] = (np.abs(c) * np.r_[1.0, np.tile(_LMAX[2 : p + 2], 2)]).max(axis=1)
        return fine, ref, amp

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

    def _choose(self, mesh, fine, ref, need):
        """For the elements ``need``: what to do, by the competition of projections of the reference solution (H1
        seminorm, end values kept). Candidates: the degree raised by one; the element cut with any degrees (pl, pr)
        of the children that add at least one unknown. The largest drop of the projection error per added unknown
        wins. Returns (cut, child degrees (n, 2), dp)."""
        dp = np.zeros(mesh.ne, int)
        cut, cp = [], []
        for p in np.unique(mesh.p[need]):
            e = need[mesh.p[need] == p]
            L, Rr = 2 * e, 2 * e + 1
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
        fine, ref, amp = self._reference(mesh, coef, t, dt, alpha, olds)
        tol = self._tol(mesh, coef)
        able = (mesh.p < self.p_max) | ((mesh.b - mesh.a) > 2.0 * self.h_min)
        need = (amp > tol) & able
        cut, cp, dp = self._choose(mesh, fine, ref, np.flatnonzero(need))
        merge = np.zeros(0, int)
        if may_coarsen:
            low = self.coarsen * tol
            sib = mesh.siblings()
            sib = sib[~need[sib] & ~need[sib + 1]]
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
            drop = hi & ~need & (top < low)
            drop[merge], drop[merge + 1] = False, False
            dp = dp - drop.astype(int)
        worst = float((amp / tol).max())
        if not (len(cut) or np.any(dp) or len(merge)):
            return None, worst
        return mesh.refined(cut=cut, child_p=cp, dp=dp, merge=merge), worst

    # -- stepping
    def step(self, st, t1, order=2, adapt=True):
        """The state at t1. order 2 is BDF2 once there is a step behind (else implicit Euler). With ``adapt`` the
        space is changed until no candidate exceeds the tolerance. The new state has ``lte``: the time
        discretisation's local error over the tolerance (nan until there are enough steps behind), and ``space``:
        the largest error estimate in space over its tolerance, of the last pass that estimated."""
        dt = float(t1) - st["t"]
        hist = st["hist"]
        if order == 2 and hist:
            w = dt / (st["t"] - hist[0][0])
            alpha, olds = ((1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)), [(st["mesh"], st["coef"]), (hist[0][1], hist[0][2])]
        else:
            alpha, olds = (1.0, -1.0), [(st["mesh"], st["coef"])]
        mesh, coef, worst = st["mesh"], st["coef"], float("nan")
        for k in range(self.max_passes):
            terms = (self._line_terms(mesh, olds), self._coupling_terms(mesh))
            coef = self._newton(mesh, coef, t1, dt, alpha, terms)
            self.stats["passes"] += 1
            if not adapt:
                break
            new, worst = self._adapt(mesh, coef, t1, dt, alpha, olds, may_coarsen=k == 0)
            if new is None:
                break
            mesh, coef = new, mesh.transfer(coef, new)
        self.stats["steps"] += 1
        new = dict(t=float(t1), mesh=mesh, coef=coef, hist=[(st["t"], st["mesh"], st["coef"]), *hist[:2]])
        new["lte"], new["space"] = self._lte(new, alpha), worst  # both over their tolerance
        return new

    def _lte(self, st, alpha):
        """The local error of the last step over the tolerance, from divided differences at the new vertices."""
        mesh, h = st["mesh"], st["hist"]
        need = 3 if len(alpha) == 3 else 2
        if len(h) < need:
            return float("nan")
        ts = np.array([st["t"]] + [x[0] for x in h[:need]])
        ys = [st["coef"][: mesh.nv]] + [m.eval(c, mesh.lv, mesh.zv) for _, m, c in h[:need]]
        dd = list(ys)
        for lvl in range(1, need + 1):
            dd = [(dd[i] - dd[i + 1]) / (ts[i] - ts[i + lvl]) for i in range(len(dd) - 1)]
        dt = ts[0] - ts[1]
        if need == 3:
            w = dt / (ts[1] - ts[2])
            err = dt**3 * (1 + w) ** 2 / (w * (1 + 2 * w)) * np.abs(dd[0])  # BDF2: y''' / 6 is the third divided difference
        else:
            err = dt * dt * np.abs(dd[0])  # Euler: y'' / 2 is the second
        return float((err / (self.atol + self.rtol * np.abs(ys[0] - self.T_ref))).max())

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
