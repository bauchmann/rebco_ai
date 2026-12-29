"""Heat conduction on mixed element blocks: nodal P1 finite elements, enthalpy form, implicit Euler, Newton.

One nodal temperature field over all blocks; a node shared by blocks has one temperature.

Block: simplices of one manifold dimension d (1 line, 2 triangle, 3 tetrahedron), one material law
(``materials.thermal``), and a WEIGHT that turns the simplex measure into a volume:

    2D cross-section, per unit length     triangles: weight = depth (1 m gives W/m and J/m)
                                          lines (a tape seen edge-on): weight = thickness x depth
    axisymmetric (``axisym=True``)        coordinates are (z, r), column 1 the radius; the circumference
                                          2 pi r is applied on top of the weight: triangles 1, lines the
                                          thickness. Results are totals (W, J).
    3D                                    tetrahedra 1, shells their thickness, lines their cross-section

Conductivity per element from the law at the element-mean temperature and the element field |B|:

    K_e = k(T_e, B_e) (S_e - S_e^a) + k_perp(T_e, B_e) S_e^a,    S_e = w |e| G G^T,   S_e^a = w |e| (G a)(G a)^T,

G the P1 gradients on the manifold, a an optional unit axis per element along which ``law.k_perp`` applies (the
stacking direction of a homogenised winding). Rows of every S sum to zero: conduction conserves energy exactly.

Capacity lumped to the nodes (diagonal: keeps the discrete maximum principle at steep fronts and makes the
enthalpy a function of the nodal temperature alone):

    H_i(T_i) = sum_blocks lv_{b,i} h_b(T_i),      lv = the element volumes shared out to the nodes.

Implicit Euler on the enthalpy,

    R(T) = H(T) - H(T_old) + dt (K(T) T + Q_robin(T) - F - q(T)) = 0,

solved by Newton-Krylov: the full Jacobian diag(dH/dT) + dt (K + dQ_robin/dT - dq/dT) + dt (dK/dT) T, the last
term applied matrix-free, the symmetric part factorised as preconditioner. Because h is the exact integral of the
tabulated cv, the energy that went in is the energy stored, to the Newton tolerance, however steeply cv varies.

Also: ``Links`` (lumped conductances between node pairs), ``Robin`` (convective cooling on lumped nodal areas),
Dirichlet nodes, and ``thermal.interface.Interface`` (thin layers between non-matching meshes).

Things that are expensive to rediscover (from the research code's notes):
  * A heating update with the heat capacity lagged is not energy-conserving: cv rises like T^3 at low
    temperature, so every step's temperature rise is too large. Book thermal energy from H(T), never from a sum
    of cv dT. This solver does.
  * In axisymmetry the nodal shares of an element's volume are not 1/m. The exact share is
    (r_i + m rbar) / (m (m + 1) rbar), and ``Block.load`` must use the same shares as the capacity. A mismatch
    still balances energy globally, so a balance check cannot catch it, but it manufactures an inward radial
    gradient out of a uniform power density, which is exactly where a quench front is looked for.
  * Picard iteration (k lagged inside the iteration) stalls where k varies as fast as copper's does at low
    temperature (k ~ T: contraction factor ~ T k'/k ~ 1). Hence the full Newton.
  * Copper's k from Wiedemann-Franz with L0 is up to 1.8 times too high between 30 and 80 K. Use
    ``materials.thermal.Copper`` (the NIST fit).

Ported from ``striation/heatfem.py`` of the research code. Differences: the Krylov solve's convergence flag is
checked (the research code discarded it) and has an absolute floor; when it fails, the exact Jacobian is
factorised instead; SuperLU only (no CHOLMOD); the run fills a run report.
"""

import time
import warnings

import numpy as np
import scipy.sparse as sp

from ..linalg.factor import factorize, splu
from ..linalg.gmres import fgmres
from ..linalg.linesearch import backtrack
from ..linalg.precond import KeptPreconditioner
from ..linalg.runloop import RunLoop, Stops
from ..linalg.stepctl import LTEController, bdf2_as_euler


def simplex_geometry(p, el):
    """P1 gradients on the manifold and measures. p (N, 2 or 3), el (ne, d+1) -> G (ne, d+1, 3), meas (ne)."""
    p = np.asarray(p, float)
    if p.shape[1] == 2:
        p = np.column_stack([p, np.zeros(len(p))])
    el = np.asarray(el, np.int64)
    ne, m = el.shape
    d = m - 1
    E = np.stack([p[el[:, j + 1]] - p[el[:, 0]] for j in range(d)], axis=2)  # (ne, 3, d)
    g = np.einsum("ecj,eck->ejk", E, E)
    det = np.linalg.det(g)
    if np.any(det <= 0):
        raise ValueError(f"{np.sum(det <= 0)} degenerate elements")
    meas = np.sqrt(det) / float(np.prod(np.arange(1, d + 1)))
    Gr = np.einsum("ecj,ejk->eck", E, np.linalg.inv(g))  # (ne, 3, d)
    G = np.zeros((ne, m, 3))
    G[:, 1:, :] = np.transpose(Gr, (0, 2, 1))
    G[:, 0, :] = -G[:, 1:, :].sum(axis=1)
    return G, meas


class Block:
    """el (ne, d+1): node indices into the model's node array; law: a thermal law; weight: scalar or (ne,)
    (see the module text); axis: None or (ne, 3) unit vectors (``law.k_perp`` along the axis, ``law.k`` across
    it); axisym: revolve about the machine axis, coordinates (z, r).
    coords: (ne, d+1, 2 or 3), the elements' own corner coordinates where they are not those of their nodes: an
    element across a periodic seam has a node that stands for its image one period away (the node's
    temperature is shared, the element is where it is). Default: the nodes' coordinates."""

    def __init__(self, el, law, weight=1.0, axis=None, name="", axisym=False, coords=None):
        self.el = np.asarray(el, np.int64)
        self.coords = None if coords is None else np.asarray(coords, float)
        if self.coords is not None and self.coords.shape[:2] != self.el.shape:
            raise ValueError("coords: one point per element corner, (ne, d + 1, 2 or 3)")
        self.ne, self.m = self.el.shape
        self.d = self.m - 1
        self.law, self.name = law, name or getattr(law, "name", "block")
        self.weight = np.broadcast_to(np.asarray(weight, float), (self.ne,)).copy()
        self.axis = None if axis is None else np.asarray(axis, float)
        if self.axis is not None and self.axis.shape[1] == 2:
            self.axis = np.column_stack([self.axis, np.zeros(self.ne)])
        self.axisym = bool(axisym)
        self.B = np.zeros(self.ne)  # |B| per element, set by an electromagnetic coupling

    def _nodal_weights(self, p):
        """(ne, m) shares, summing to 1 along m, of the element's volume that each node lumps.

        Cartesian: 1/m, the row sums of the P1 mass matrix, exact.
        Axisymmetric: the weight 2 pi r varies linearly over the element, and
            int phi_i r = meas (r_i + m rbar) / (m (m + 1)),
        so the exact share is (r_i + m rbar) / (m (m + 1) rbar). An equal split would conserve the total and
        misplace (r_i - rbar) / ((m + 1) rbar) of each node's share: 5.6e-4 for 1 mm elements at r = 0.3 m,
        17 % for an element as wide as its radius. The shares stay positive, so the maximum principle holds."""
        if not self.axisym:
            return np.full((self.ne, self.m), 1.0 / self.m)
        r = self.corners(p)[:, :, 1]
        rbar = r.mean(axis=1)
        if np.any(r < 0.0) or np.any(rbar <= 0.0):
            raise ValueError("axisymmetric elements must lie at r >= 0 with a positive mean radius (column 1 is r)")
        return (r + self.m * rbar[:, None]) / (self.m * (self.m + 1) * rbar[:, None])

    def corners(self, p):
        """(ne, d+1, 3): the elements' corner coordinates (their own if given, else their nodes')."""
        c = np.asarray(p, float)[self.el] if self.coords is None else self.coords
        return c if c.shape[2] == 3 else np.concatenate([c, np.zeros(c.shape[:2] + (1,))], axis=2)

    def _setup(self, p):
        if self.coords is None:
            G, meas = simplex_geometry(p, self.el)
        else:
            G, meas = simplex_geometry(self.corners(p).reshape(-1, 3), np.arange(self.el.size).reshape(self.el.shape))
        self.meas = meas
        self.vol = meas * self.weight
        if self.axisym:
            # 2 pi rbar is exact for the stiffness: P1 gradients are constant and int 2 pi r = 2 pi rbar meas
            self.vol = self.vol * (2.0 * np.pi * self.corners(p)[:, :, 1].mean(axis=1))
        self.S = self.vol[:, None, None] * np.einsum("eac,ebc->eab", G, G)
        if self.axis is not None:
            Ga = np.einsum("eac,ec->ea", G, self.axis)
            self.Sa = self.vol[:, None, None] * Ga[:, :, None] * Ga[:, None, :]
        else:
            self.Sa = None
        self.nw = self._nodal_weights(p)
        nodes, inv = np.unique(self.el, return_inverse=True)
        self.nodes = nodes
        self.lv = np.bincount(inv.ravel(), weights=(self.vol[:, None] * self.nw).ravel(), minlength=len(nodes))

    def T_elem(self, T):
        return T[self.el].mean(axis=1)

    def kvals(self, T):
        Te = self.T_elem(T)
        k = self.law.k(Te, self.B)
        if self.Sa is None:
            return (k[:, None, None] * self.S).ravel()
        kp = self.law.k_perp(Te, self.B)
        return (k[:, None, None] * (self.S - self.Sa) + kp[:, None, None] * self.Sa).ravel()

    def dK_terms(self, T):
        """g (ne, m): d(K_e(T_e) T)/dT_e restricted to the element, divided by m. The Jacobian of the
        temperature dependence of k is then J v = scatter(g * sum(v over the element's nodes))."""
        Te = self.T_elem(T)
        d = 1e-3 * np.maximum(Te, 1.0)
        dk = (self.law.k(Te + d, self.B) - self.law.k(Te - d, self.B)) / (2 * d)
        Tl = T[self.el]
        if self.Sa is None:
            g = dk[:, None] * np.einsum("eab,eb->ea", self.S, Tl)
        else:
            dkp = (self.law.k_perp(Te + d, self.B) - self.law.k_perp(Te - d, self.B)) / (2 * d)
            g = dk[:, None] * np.einsum("eab,eb->ea", self.S - self.Sa, Tl) + dkp[:, None] * np.einsum("eab,eb->ea", self.Sa, Tl)
        return g / self.m

    def load(self, P_e, N):
        """Element power (W, (ne,)) -> nodal load (N,), by the same shares as the capacity: the exact Galerkin
        load of a uniform power density over the element, which in axisymmetry is not an equal split."""
        return np.bincount(self.el.ravel(), weights=(np.asarray(P_e, float)[:, None] * self.nw).ravel(), minlength=N)


class Links:
    """Lumped conductances between node pairs. G: (nl,) W/K, or a callable of the mean temperature -> (nl,)."""

    def __init__(self, i, j, G, name="links"):
        self.i, self.j = np.asarray(i, np.int64), np.asarray(j, np.int64)
        self.G, self.name = G, name

    def gvals(self, T):
        G = self.G(0.5 * (T[self.i] + T[self.j])) if callable(self.G) else np.broadcast_to(self.G, self.i.shape)
        return np.concatenate([G, G, -G, -G])

    def dK_terms(self, T):
        if not callable(self.G):
            return None
        Tm = 0.5 * (T[self.i] + T[self.j])
        d = 1e-3 * np.maximum(Tm, 1.0)
        dG = (self.G(Tm + d) - self.G(Tm - d)) / (2 * d)
        dT = T[self.i] - T[self.j]
        return np.column_stack([dG * dT, -dG * dT]) / 2.0


class Robin:
    """Convective cooling on lumped nodal areas: Q_i = h(T_i) A_i (T_i - T_ext). h: W/(m^2 K), a number or a
    callable of T. The areas of boundary edges: ``thermal.mesh.edge_areas``."""

    def __init__(self, nodes, area, h, T_ext):
        self.nodes, self.area = np.asarray(nodes, np.int64), np.asarray(area, float)
        self.h, self.T_ext = h, T_ext

    def flux(self, T):
        Tn = T[self.nodes]
        if callable(self.h):
            h = self.h(Tn)
            dh = (self.h(Tn + 1e-4) - self.h(Tn - 1e-4)) / 2e-4
        else:
            h = np.full_like(Tn, self.h)
            dh = 0.0
        Q = h * self.area * (Tn - self.T_ext)
        return Q, (h + dh * (Tn - self.T_ext)) * self.area


class HeatModel:
    def __init__(self, p, blocks, links=(), robin=(), interfaces=(), verbose=False):
        """p: nodes (N, 2) or (N, 3); blocks: ``Block``s; links, robin, interfaces: see the classes."""
        p = np.asarray(p, float)
        self.dim = p.shape[1]
        self.p = p if p.shape[1] == 3 else np.column_stack([p, np.zeros(len(p))])
        self.N = len(self.p)
        self.blocks, self.links, self.robin = list(blocks), list(links), list(robin)
        self.ifaces = list(interfaces)
        self.verbose = verbose
        ax = {b.axisym for b in self.blocks}
        if len(ax) > 1:
            raise ValueError("blocks with and without axisym=True in one model: every block must agree")
        self.axisym = bool(ax.pop()) if ax else False
        # resolved thin layers: their internal nodes are numbered after the given ones (Interface.bind)
        self.N_given = self.N
        for f in self.ifaces:
            pe = f.bind(self.N, self.p)
            if len(pe):
                self.p = np.vstack([self.p, pe])
                self.N = len(self.p)
        rows, cols = [], []
        for b in self.blocks:
            b._setup(self.p)
            rows.append(np.repeat(b.el, b.m, axis=1).ravel())
            cols.append(np.tile(b.el, (1, b.m)).ravel())
        for L in self.links:
            rows.append(np.concatenate([L.i, L.j, L.i, L.j]))
            cols.append(np.concatenate([L.i, L.j, L.j, L.i]))
        for f in self.ifaces:
            r_, c_ = f.pattern()
            rows.append(r_)
            cols.append(c_)
        rows.append(np.arange(self.N))  # the full diagonal in the pattern
        cols.append(np.arange(self.N))
        key = np.concatenate(rows) * self.N + np.concatenate(cols)
        uk, self._inv = np.unique(key, return_inverse=True)
        self._indices = (uk % self.N).astype(np.int32)
        self._indptr = np.concatenate([[0], np.cumsum(np.bincount(uk // self.N, minlength=self.N))]).astype(np.int32)
        self._nnz = len(uk)
        used = np.zeros(self.N, bool)
        for b in self.blocks:
            used[b.nodes] = True
        for L in self.links:
            used[L.i] = True
            used[L.j] = True
        for f in self.ifaces:
            used[f.internal] = True
        if not used.all():
            raise ValueError(f"{np.sum(~used)} nodes belong to no block or link")
        self.energy = dict(stored=0.0, source=0.0, robin=0.0, dirichlet=0.0, residual=0.0)
        self.stats = dict(steps=0, rejected_steps=0, newton=0, factorisations=0, gmres=0, exact_factorisations=0, unconverged_steps=0)
        self._fac_key = None
        self._kept = KeptPreconditioner(refresh=25.0, drift=0.0, key_change=np.inf, baseline="converged", base_floor=0,
                                        when="lazy", on_fail="retry", judge_new=True)  # fmt: skip

    # ------------------------------------------------------------------ operators
    def K(self, T):
        vals = [b.kvals(T) for b in self.blocks] + [L.gvals(T) for L in self.links] + [f.kvals(T) for f in self.ifaces] + [np.zeros(self.N)]
        data = np.bincount(self._inv, weights=np.concatenate(vals), minlength=self._nnz)
        return sp.csr_matrix((data, self._indices, self._indptr), shape=(self.N, self.N))

    def H(self, T):
        """Enthalpy per node (J; J/m in a 2D model per unit length)."""
        H = np.zeros(self.N)
        for b in self.blocks:
            H[b.nodes] += b.lv * b.law.h(T[b.nodes])
        for f in self.ifaces:
            if f.cap:
                H[f.cap_nodes] += f.H(T)
        return H

    def C(self, T):
        """Lumped heat capacity dH/dT per node (J/K)."""
        C = np.zeros(self.N)
        for b in self.blocks:
            C[b.nodes] += b.lv * b.law.cv(T[b.nodes])
        for f in self.ifaces:
            if f.cap:
                C[f.cap_nodes] += f.C(T)
        return C

    def _dK_terms(self, T):
        terms = [(b.el, b.dK_terms(T)) for b in self.blocks]
        for L in self.links:
            g = L.dK_terms(T)
            if g is not None:
                terms.append((np.column_stack([L.i, L.j]), g))
        for f in self.ifaces:
            terms.extend(f.dK_terms(T))
        return terms

    def jac_extra(self, T):
        """The part of the Jacobian from the temperature dependence of the conductivities (blocks, links,
        interfaces), as a function v -> (dK/dT T) v. Not symmetric; applied matrix-free."""
        terms = self._dK_terms(T)
        N = self.N

        def mv(v):
            out = np.zeros(N)
            for el, g in terms:
                out += np.bincount(el.ravel(), weights=(g * v[el].sum(axis=1)[:, None]).ravel(), minlength=N)
            return out

        return mv

    def jac_extra_matrix(self, T):
        """The same term assembled as a sparse matrix (for the exact factorisation)."""
        r, c, v = [], [], []
        for el, g in self._dK_terms(T):
            m = el.shape[1]
            r.append(np.repeat(el, m, axis=1).ravel())
            c.append(np.tile(el, (1, m)).ravel())
            v.append(np.repeat(g, m, axis=1).ravel())
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(self.N, self.N))

    def volume(self):
        return sum(b.vol.sum() for b in self.blocks)

    def in_range(self, T):
        """{block name: fraction of its nodes whose temperature lies outside the law's range}, non-zero only."""
        out = {}
        for b in self.blocks:
            if hasattr(b.law, "in_range"):
                bad = 1.0 - float(np.mean(b.law.in_range(T[b.nodes])))
                if bad > 0.0:
                    out[b.name] = bad
        return out

    # ------------------------------------------------------------------ time step
    def step(self, T_old, dt, F=None, qfun=None, fixed=None, T_fixed=None, tol_T=1e-7, tol_R=1e-12, maxit=50,
             commit=True, reuse=True, newton="full", prev=None):  # fmt: skip
        """One implicit step: Euler, or with ``prev`` = (the temperatures one step before T_old, that step's length)
        the variable-step BDF2, second order. F: nodal load (W, at the new time); qfun(T) -> (q, dq/dT) nodal, a
        temperature-dependent source; fixed: Dirichlet node indices with values T_fixed at the new time.
        BDF2 is the Euler step with the old enthalpy replaced by ((1 + w)^2 H_old - w^2 H_older) / (1 + 2 w) and the
        step by dt (1 + w) / (1 + 2 w), w = dt / dt_prev: it is still a balance of enthalpies, so a heat capacity that
        varies steeply costs nothing. The energy book of a BDF2 step holds the rectangle values over the true step
        (stored = H(T) - H(T_old), source = dt x power at the new time): they balance to second order in the step,
        not exactly as Euler's do.
        newton: "full" (Newton-Krylov, the default) or "chord" (the factorised symmetric part alone: only for
        laws whose k hardly depends on T).
        Returns T and info (Newton iterations, the step's energy book, ``ok``)."""
        N = self.N
        F = np.zeros(N) if F is None else np.asarray(F, float)
        H_old = H_true = self.H(T_old)
        dt_true = dt
        if prev is not None:
            c1, c2, a0 = bdf2_as_euler(dt, float(prev[1]))
            H_old, dt = c1 * H_true + c2 * self.H(prev[0]), dt / a0
        T = T_old.copy()
        free = np.ones(N, bool)
        if fixed is not None and len(fixed):
            fixed = np.asarray(fixed, np.int64)
            T[fixed] = T_fixed
            free[fixed] = False
        fi = np.flatnonzero(free)
        Escale = max(np.abs(H_old).max() * 1e-6, dt * np.abs(F).sum(), 1e-300)

        def resid(T):
            K = self.K(T)
            R = self.H(T) - H_old + dt * (K @ T - F)
            Jd = self.C(T)
            Qr = 0.0
            for rb in self.robin:
                Q, dQ = rb.flux(T)
                np.add.at(R, rb.nodes, dt * Q)
                np.add.at(Jd, rb.nodes, dt * dQ)
                Qr = Qr + Q.sum()
            qs = 0.0
            if qfun is not None:
                q, dq = qfun(T)
                R -= dt * q
                Jd = Jd - dt * dq
                qs = q.sum()
            return R, K, Jd, Qr, qs

        R, K, Jd, Qr, qs = resid(T)
        st = self.stats
        # the factorisation of the symmetric part is kept from the previous iteration or step while dt and the
        # free set are unchanged and GMRES still converges quickly with it (``linalg.precond``: aged above 25
        # iterations, a new one before the next iteration; a kept one that fails is replaced and the solve repeated)
        key = (dt, len(fi))
        kept = self._kept
        if not (reuse and self._fac_key == key):
            kept.reset()
        # the verdict "aged" of a step's last iteration is not carried into the next step (0.11.0)
        kept.tired = False
        self._fac_key = key
        nfac = ngm = 0
        dT = r1 = 0.0
        ok = False
        it = 0
        atol = 0.01 * Escale * tol_R
        for it in range(1, maxit + 1):
            Jsym = (dt * K + sp.diags(Jd)).tocsr()[fi][:, fi]

            def build(Jsym=Jsym):
                nonlocal nfac
                nfac += 1
                return factorize(Jsym.tocsc(), lambda: splu(Jsym.tocsc()), spd=True, cholmod=True).solve, 0.0, 0.0

            if newton == "full":
                # Newton-Krylov: the true Jacobian (with dk/dT) applied matrix-free, the symmetric part
                # factorised as the preconditioner
                Jx = self.jac_extra(T)
                vfull = np.zeros(N)

                def Av(v, Jsym=Jsym, Jx=Jx, vfull=vfull):
                    vfull[:] = 0.0
                    vfull[fi] = v
                    return Jsym @ v + dt * Jx(vfull)[fi]

                def run(fac, x0, Av=Av, R=R):
                    nonlocal ngm
                    dx, its, conv, _ = fgmres(Av, fac, -R[fi], eta=1e-10, m=60, atol=atol)
                    ngm += its
                    return dx, its, conv

                dx, _, conv = kept.solve(1.0, build, run, 60)
                if not conv:  # the symmetric part is no preconditioner here: factorise the exact Jacobian
                    Jfull = (Jsym + dt * self.jac_extra_matrix(T)[fi][:, fi]).tocsc()
                    dx = splu(Jfull).solve(-R[fi])
                    st["exact_factorisations"] += 1
            elif newton == "chord":
                if kept.due(1.0):
                    kept.make(1.0, build)
                dx = kept.P(-R[fi])
            else:
                raise ValueError(f"newton must be 'full' or 'chord', not {newton!r}")
            r0 = np.abs(R[fi]).max() if len(fi) else 0.0

            def trial(lam):
                Tn = T.copy()  # noqa: B023
                Tn[fi] += lam * dx  # noqa: B023
                Tn[fi] = np.maximum(Tn[fi], 0.5 * T[fi])  # never a negative temperature  # noqa: B023
                return Tn, *resid(Tn)

            # not above the old residual, or below the tolerance; no length below 0.02
            lam, (Tn, Rn, Kn, Jdn, Qrn, qsn), _ = backtrack(trial, lambda lam, v: np.abs(v[1][fi]).max(initial=0.0) <= max(r0, Escale * tol_R), 1.0, 8, 0.02)  # noqa: B023
            dT = np.abs(Tn[fi] - T[fi]).max(initial=0.0)
            r1 = np.abs(Rn[fi]).max(initial=0.0)
            T, R, K, Jd, Qr, qs = Tn, Rn, Kn, Jdn, Qrn, qsn
            if dT < tol_T or r1 < Escale * tol_R:
                ok = True
                break
            if newton == "chord" and (r1 > 0.3 * r0 or lam < 1.0):
                kept.tired = True
        dH = self.H(T) - H_true
        book = dict(stored=dH.sum(), source=dt_true * (F.sum() + qs), robin=dt_true * Qr, dirichlet=R[~free].sum(), residual=R[fi].sum())
        st["newton"] += it
        st["factorisations"] += nfac
        st["gmres"] += ngm
        if commit:
            self.commit(book)
            st["steps"] += 1
            st["unconverged_steps"] += not ok
        return T, dict(newton=it, factorisations=nfac, gmres=ngm, dT_newton=dT, res=r1, book=book, ok=ok)

    def commit(self, book):
        for k_, v_ in book.items():
            self.energy[k_] += v_

    # ------------------------------------------------------------------ driver
    def run(self, T0, t_end, dt0, dt_max=np.inf, dT_max=1.0, F_of_t=None, qfun=None, fixed=None, T_fixed_of_t=None,
            record=None, dt_min=1e-12, grow=1.5, lte=None, t_start=0.0, report=None, order=1):  # fmt: skip
        """Adaptive implicit steps from t_start to t_end: Euler, or with order=2 the variable-step BDF2 (its first step
        is Euler; F_of_t must then give the load AT t1, not its mean over the step, or the order is lost). A step is redone at dt/2 if any node moves more than
        dT_max (K) or Newton does not converge; the step grows by ``grow`` when the largest move stays under
        dT_max/2. F_of_t(t0, t1) -> nodal load (W) averaged over the step; qfun(T) -> (q, dq/dT);
        T_fixed_of_t(t) -> values of the ``fixed`` nodes. record(t, T, info) is called after every accepted step.
        lte: error-driven steps instead of the growth rule (``linalg.stepctl``), a dict with rtol (default
        1e-3) and atol (K, default 1e-3); dT_max stays a cap on the largest nodal move.
        report: a ``rebco_ai.post.report.RunReport``; the model describes itself and adds the temperature extremes,
        the energy book and the final temperatures.
        Returns the temperatures at t_end; ``self.trace`` holds, per step, t, the temperature extremes, the
        energy book, the mean heat load and cooling power (W) and the mean held temperature."""
        tw = time.time()
        T = np.array(T0, float)
        t, dt = float(t_start), float(dt0)
        ctl = None
        if lte is not None:
            lte = dict(lte) if isinstance(lte, dict) else dict(rtol=float(lte))
            ctl = LTEController(rtol=lte.get("rtol", 1e-3), atol=dict(T=lte.get("atol", 1e-3)), dt_min=dt_min, dt_max=dt_max)
            ctl.start(dict(T=T))
        E0 = dict(self.energy)
        stats0 = dict(self.stats)
        trace = dict(t=[t], Tmax=[T.max()], Tmin=[T.min()], load=[0.0], cooling=[0.0], T_held=[np.nan], **{k: [0.0] for k in self.energy})
        if report is not None:
            self.report_setup(report, dict(t_start=t_start, t_end=t_end, dt0=dt0, dt_max=dt_max, dT_max=dT_max, dt_min=dt_min, grow=grow, lte=lte,
                                           dirichlet_nodes=0 if fixed is None else len(fixed)))  # fmt: skip
        span = t_end - t_start
        hist = None  # (the temperatures one step back, that step's length), for the second-order step
        snaps = [(t, T.copy())]  # for the report's temperature movie: thinned as they accumulate
        # The loop is ``linalg.runloop``'s, with two choices of this model's own: the step is cut to what is left
        # ("clip": no breakpoints here, and the coupled loops that call this run decide where it ends), and a step
        # that fails at dt_min is accepted and counted (0.122.28: measured and kept; the residual of its energy is
        # booked, and the warning below names the count).
        stops = Stops(t_start, t_end, rule="clip")
        stops.tol = 1e-12 * max(abs(span), abs(t_end))
        loop = RunLoop(stops, dt_min, "HeatModel.run", at_dt_min="accept")

        def attempt(t, t1, h, land):
            nonlocal dt
            dt = h
            F = F_of_t(t, t + dt) if F_of_t is not None else None
            Tf = T_fixed_of_t(t + dt) if T_fixed_of_t is not None else None
            Tn, info = self.step(T, dt, F=F, qfun=qfun, fixed=fixed, T_fixed=Tf, commit=False, prev=hist if order == 2 else None)
            move = np.abs(Tn - T).max()
            return not (move > dT_max or not info["ok"]), (Tn, info, move, Tf)

        def failed(t, t1, h, res):
            nonlocal dt
            self.stats["rejected_steps"] += 1
            dt *= 0.5

        def retry(h, ratio):
            nonlocal dt
            self.stats["rejected_steps"] += 1
            dt = ctl.retry_dt(dt, ratio)

        def commit(res, t0, t1, h, land, wanted, r):
            nonlocal t, T, hist, dt, snaps
            Tn, info, move, Tf = res
            self.commit(info["book"])
            self.stats["steps"] += 1
            self.stats["unconverged_steps"] += not info["ok"]
            t = t1
            hist, T = (T, dt), Tn
            trace["t"].append(t)
            trace["Tmax"].append(T.max())
            trace["Tmin"].append(T.min())
            for k in self.energy:
                trace[k].append(self.energy[k] - E0[k])
            trace["load"].append(info["book"]["source"] / dt)  # W, mean over the step
            trace["cooling"].append(info["book"]["robin"] / dt)
            trace["T_held"].append(np.nan if Tf is None else float(np.mean(Tf)))
            if record is not None:
                record(t, T, info)
            if report is not None:
                snaps.append((t, T.copy()))
                if len(snaps) > 400:
                    snaps = snaps[::2]
            if ctl is not None:
                ctl.accept(dict(T=T), dt)
                dt = ctl.next_dt(dt, r)
            elif move < 0.5 * dT_max:
                dt *= grow

        loop.run(t, lambda t_, tb: min(dt, dt_max), attempt, commit, failed=failed, judge=None if ctl is None else (lambda res, h: ctl.ratio(dict(T=res[0]), dt)), retry=retry)
        self.trace = {k: np.array(v) for k, v in trace.items()}
        if self.stats["unconverged_steps"] > stats0["unconverged_steps"]:
            warnings.warn(f"heat run: {self.stats['unconverged_steps'] - stats0['unconverged_steps']} steps were accepted at dt_min "
                          "without Newton convergence; their energy residual is in energy['residual']", stacklevel=2)  # fmt: skip
        if self.verbose:
            print(f"  heat run: {self.stats['steps'] - stats0['steps']} steps to t = {t:.4g} s in {time.time() - tw:.1f} s")
        if report is not None:
            self.report_results(report, T, stats0, snaps=[*snaps, (t, T)])
        return T

    # ------------------------------------------------------------------ run report
    def report_setup(self, rep, stepping=None):
        """Describe the model in a run report: mesh, material laws, boundary conditions, solver settings."""
        if self.dim == 2:
            sheets, polys = {}, {}
            for b in self.blocks:
                if b.d == 1:
                    sheets[b.name] = b.corners(self.p)[:, :, :2]
                elif b.d == 2:
                    polys[b.name] = list(b.corners(self.p)[:, :, :2])
            for f in self.ifaces:
                seg = np.stack([self.p[f.na].mean(axis=1)[:, :2], self.p[f.nb].mean(axis=1)[:, :2]], axis=1)
                sheets[f"{f.name} (pairs, centre to centre)"] = seg
            rep.add_geometry_2d(sheets or None, polys or None, title="Meridional section (x = z, y = r)" if self.axisym else "Cross-section",
                                params=dict(metric="axisymmetric" if self.axisym else "Cartesian, per unit of the weights' depth", nodes=self.N_given,
                                            internal_layer_nodes=self.N - self.N_given,
                                            blocks=[dict(name=b.name, elements=b.ne, dimension=b.d, law=getattr(b.law, "name", type(b.law).__name__),
                                                         weight_min=float(b.weight.min()), weight_max=float(b.weight.max()), anisotropic=b.axis is not None,
                                                         volume=float(b.vol.sum())) for b in self.blocks]))  # fmt: skip
        seen = set()
        for b in self.blocks:
            if id(b.law) not in seen:
                seen.add(id(b.law))
                rep.add_material(b.law, role=f"block {b.name}")
        for f in self.ifaces:
            if f.layer is not None and id(f.layer[1]) not in seen:
                seen.add(id(f.layer[1]))
                rep.add_material(f.layer[1], role=f"layer of interface {f.name} ({f.layer[0] * 1e6:g} um)")
        rep.add_solver_settings(dict(
            formulation="nodal P1 finite elements on lines, triangles and tetrahedra; lumped capacity; enthalpy form" + ("; axisymmetric (2 pi r weight, exact nodal shares)" if self.axisym else ""),
            nodes=self.N, elements=int(sum(b.ne for b in self.blocks)), time_integration="implicit Euler on the enthalpy",
            nonlinear="Newton-Krylov: exact Jacobian matrix-free in GMRES, symmetric part factorised (SuperLU) as preconditioner; exact Jacobian factorised where GMRES fails",
            tolerances=dict(dT_newton_K=1e-7, residual_of_energy_scale=1e-12, gmres_relative=1e-10),
            interfaces=[dict(name=f.name, pairs=int(f.np), area=float(np.sum(f.area)), sublayers=f.n_layer, layer_thickness=None if f.layer is None else f.layer[0],
                             capacity=f.cap) for f in self.ifaces],
            links=[dict(name=L.name, count=len(L.i)) for L in self.links],
            robin=[dict(nodes=len(rb.nodes), area=float(rb.area.sum()), T_ext=rb.T_ext, h="function of T" if callable(rb.h) else rb.h) for rb in self.robin],
            stepping=stepping or {}))  # fmt: skip

    def temperature_figure(self, snaps, frames=12):
        """A plotly figure (dict) of the nodal temperatures, to scale, with a slider through up to ``frames``
        of ``snaps`` = [(t, T)]. None for a model that is not 2D."""
        if self.dim != 2:
            return None
        if True:
            p = self.p[: self.N_given]
            snaps = [sn for i, sn in enumerate(snaps) if i == 0 or sn[0] != snaps[i - 1][0]]
            keep = np.unique(np.linspace(0, len(snaps) - 1, min(len(snaps), frames)).round().astype(int))
            Tmin, Tmax = min(float(snaps[i][1].min()) for i in keep), max(float(snaps[i][1].max()) for i in keep)
            size = float(np.clip(260.0 / np.sqrt(max(len(p), 1)), 3.0, 9.0))
            mk = lambda Tn: dict(type="scattergl", mode="markers", x=p[:, 0] * 1e3, y=p[:, 1] * 1e3, hovertemplate="%{x:.3f}, %{y:.3f} mm: %{marker.color:.3f} K<extra></extra>",
                                 marker=dict(size=size, color=np.round(np.asarray(Tn[: self.N_given]), 4), colorscale="Inferno", cmin=Tmin, cmax=Tmax, showscale=True,
                                             colorbar=dict(title="T (K)")))  # fmt: skip
            lay = dict(xaxis=dict(title="z (mm)" if self.axisym else "x (mm)", constrain="domain"), height=560, showlegend=False,
                       yaxis=dict(title="r (mm)" if self.axisym else "y (mm)", scaleanchor="x", scaleratio=1, constrain="domain"))  # fmt: skip
            fig = dict(data=[mk(snaps[keep[-1]][1])], layout=lay)
            if len(keep) > 1:
                labs = [f"{snaps[i][0]:.4g} s" for i in keep]
                fig["frames"] = [dict(name=lab, data=[mk(snaps[i][1])], traces=[0]) for lab, i in zip(labs, keep, strict=True)]
                step = lambda lab: dict(label=lab, method="animate", args=[[lab], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                lay["sliders"] = [dict(active=len(labs) - 1, steps=[step(lab) for lab in labs], currentvalue=dict(prefix="t = "), pad=dict(t=45))]
                lay["updatemenus"] = [dict(type="buttons", showactive=False, x=0.0, y=-0.14, xanchor="left", buttons=[
                    dict(label="play", method="animate", args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=False, transition=dict(duration=0))])])]  # fmt: skip
                lay["height"] = 650
            return fig

    def report_results(self, rep, T, stats0=None, snaps=None, frames=12):
        """Temperature extremes and the energy book against time, the temperatures at the nodes (to scale; a
        slider through up to ``frames`` times of ``snaps`` = [(t, T)]), the work counters."""
        tr = self.trace
        exc = {"heat load (W), mean over each step": tr["load"][1:]}
        if self.robin:
            exc["convective cooling (W)"] = tr["cooling"][1:]
        rep.add_excitation(tr["t"][1:], exc, title="Heat load" + (" and cooling" if self.robin else ""))
        if np.any(np.isfinite(tr["T_held"])):
            rep.add_excitation(tr["t"][1:], {"mean temperature of the held nodes (K)": tr["T_held"][1:]}, title="Held (Dirichlet) nodes")
        rep.add_result("Temperature extremes", tr["t"], {"T max (K)": tr["Tmax"], "T min (K)": tr["Tmin"]}, xlabel="t (s)", ylabel="K")
        unit = "J" if (self.axisym or self.dim == 3) else "J per unit of the weights' depth"
        rep.add_result("Energy book", tr["t"], {k: tr[k] for k in ("stored", "source", "robin", "dirichlet", "residual")}, xlabel="t (s)", ylabel=unit,
                       note="stored = source - robin + dirichlet + residual. 'dirichlet' is the heat the held nodes absorbed or supplied; "
                       "'residual' is what Newton left unconverged.")  # fmt: skip
        fig = self.temperature_figure(snaps or [(tr["t"][-1], T)], frames)
        if fig is not None:
            rep.add_figure("Temperature at the nodes, to scale" + (" (move the slider through the run)" if "frames" in fig else ""), fig,
                           note="One colour scale for all times. Internal nodes of resolved insulation layers are not drawn.")  # fmt: skip
        s0 = stats0 or dict.fromkeys(self.stats, 0)
        rep.rec["counters"] = {**rep.rec.get("counters", {}), **{f"heat_{k}": self.stats[k] - s0[k] for k in self.stats}}
        rep.add_scalar("[heat] highest temperature, last time", float(np.max(T)), "K")
        rep.add_scalar("[heat] energy book: stored - (source - robin + dirichlet)", float(tr["stored"][-1] - tr["source"][-1] + tr["robin"][-1] - tr["dirichlet"][-1]), unit)
        for name, frac in self.in_range(T).items():
            rep.note(f"Block {name}: {100 * frac:.1f} % of its nodes ended outside the temperature range of its material law (values held or continued there).")
