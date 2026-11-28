"""Hybrid primal-dual Newton for a stiff power law E(K): the linearisation that does not crawl above Kc.

Primal Newton linearises E(K) = Ec (|K| / Kc)^n at the current iterate. Above Kc that tangent is so stiff that
an overshoot is undone only by a factor (1 - 1/n) per iteration: the residual falls by 1/e each time, for about
n ln(overshoot) iterations, before quadratic convergence starts. Here an element above Kc carries its field E as
a dual variable and is linearised at K(E), through the inverse law K = Kc (|E| / Ec)^(1/n), which is flat where
the power law is stiff:

    model:    E_e(K) = E*_e + D*_e (K - K*_e),      D* = dE/dK at K* = K(E*)
    after a step of length lam:   E*_new = E* + lam D* (dK + K - K*),   K*_new = K(E*_new)

The linear system keeps the primal pattern (so the same preconditioner serves); only the tangent and the
right-hand side change. Elements below the threshold stay primal. Rules for the linearisation point after a step:
  * the dual map is usable (|E*_new| above the threshold, same direction as before): K*_new = K(E*_new);
  * otherwise, if the primal point lies above the threshold (an overshoot the dual map cannot follow, such as a
    reversal): the primal point pulled back onto |K| = x_thr Kc;
  * otherwise primal.
At convergence K* = K in every element, so the solution is the primal one.

The problem object provides, for element fields g (n, d) (d = 1 for sheets in 2D, 3 for surfaces):
    law(g)         -> E (n, d), a, b, e   with the tangent dE/dg = a I + b e e^T  (e the unit vector of g)
    inverse(E)     -> g, a, b, e          the inverse law and the tangent of the forward law there
    kc (n,)        the critical sheet current density per element
    stiff (n,)     bool: elements whose law is a power law (the others are always primal)

Ported from ``striation/pdnewton.py`` of the research code (docs/PROFILE_3D.md section 4.8 there: Newton
iterations 38 -> 26 and 29 -> 18 on heavy steps of two magnets, unchanged where elements are only just above Kc).
"""

import numpy as np

__all__ = ["DualState", "dapply"]


def dapply(a, b, e, v):
    """(a I + b e e^T) v per element."""
    return a[:, None] * v + (b * np.sum(e * v, axis=1))[:, None] * e


class DualState:
    def __init__(self, prob, g0, x_thr=1.1, x_over=None):
        """From a converged element field g0. x_thr: elements are linearised through the dual map above
        |K| / Kc = x_thr; below, the primal tangent is used (elements only just above Kc converge with it).
        x_over (a number, or one per element; None: no such rule): an element that starts above x_over Kc is
        not at a converged state of this Kc (Kc was lowered under it). Its own E, (K / Kc)^n, is a source in the
        first linear system that no neighbour can answer; it starts at the pulled-back point |K| = x_thr Kc
        instead, as an overshoot does in ``update``. ``n_start`` counts them."""
        self.p, self.x_thr = prob, float(x_thr)
        self.stiff = np.asarray(prob.stiff, bool)
        self.E_thr = prob.law_magnitude(self.x_thr * prob.kc)  # |E| at the threshold, per element
        self.Es, self.a, self.b, self.e = prob.law(g0)
        self.dm = self.stiff & (np.linalg.norm(self.Es, axis=1) > self.E_thr)
        self.gs = g0.copy()
        self.n_dual = self.n_clip = self.n_start = 0
        if x_over is not None:
            sn = np.linalg.norm(g0, axis=1)
            over = self.stiff & (sn > np.asarray(x_over, float) * prob.kc)
            if over.any():
                gc = g0 * (self.x_thr * prob.kc / np.maximum(sn, 1e-300))[:, None]
                Ec_, ac, bc, ec = prob.law(gc)
                self.gs = np.where(over[:, None], gc, self.gs)
                self.Es = np.where(over[:, None], Ec_, self.Es)
                self.a, self.b = np.where(over, ac, self.a), np.where(over, bc, self.b)
                self.e = np.where(over[:, None], ec, self.e)
                self.n_start = int(over.sum())
        self.cons = 0.0
        self._prim = None

    def model(self, g):
        """The model field and its tangent at the element field g: E_model, a, b, e, and the true E(g)."""
        Et, at, bt, et = self.p.law(g)
        dm = self.dm
        Em = np.where(dm[:, None], self.Es + dapply(self.a, self.b, self.e, g - self.gs), Et)
        self._prim = (g, Et, at, bt, et)
        return Em, np.where(dm, self.a, at), np.where(dm, self.b, bt), np.where(dm[:, None], self.e, et), Et

    def update(self, dg, lam):
        """Move the linearisation points after a step lam * dx (dg its element field). Sets and returns
        ``cons``: max |K_new - K*| / Kc over the dual elements (0 when all are primal)."""
        p = self.p
        g, Et, at, bt, et = self._prim
        dm = self.dm
        gnew = g + lam * dg
        Elin = np.where(
            dm[:, None],
            self.Es + lam * dapply(self.a, self.b, self.e, dg + g - self.gs),
            Et + lam * dapply(at, bt, et, dg),
        )
        ref = np.where(dm[:, None], self.e, et)
        ok = self.stiff & (np.linalg.norm(Elin, axis=1) > self.E_thr) & (np.sum(Elin * ref, axis=1) > 0)
        sn = np.linalg.norm(gnew, axis=1)
        over = self.stiff & ~ok & (sn > self.x_thr * p.kc)
        if ok.any():
            gv, av, bv, ev = p.inverse(np.where(ok[:, None], Elin, ref * self.E_thr[:, None] * 2.0))
            self.gs = np.where(ok[:, None], gv, self.gs)
            self.Es = np.where(ok[:, None], Elin, self.Es)
            self.a, self.b = np.where(ok, av, self.a), np.where(ok, bv, self.b)
            self.e = np.where(ok[:, None], ev, self.e)
        if over.any():
            gc = gnew * (self.x_thr * p.kc / np.maximum(sn, 1e-300))[:, None]
            Ec_, ac, bc, ec = p.law(gc)
            self.gs = np.where(over[:, None], gc, self.gs)
            self.Es = np.where(over[:, None], Ec_, self.Es)
            self.a, self.b = np.where(over, ac, self.a), np.where(over, bc, self.b)
            self.e = np.where(over[:, None], ec, self.e)
        self.dm = ok | over
        self.n_dual += int(self.dm.sum())
        self.n_clip += int(over.sum())
        d = self.dm
        self.cons = float(np.max(np.linalg.norm(gnew[d] - self.gs[d], axis=1) / p.kc[d])) if d.any() else 0.0
        return self.cons
