"""Model2D: thin superconducting or normal sheets in a 2D cross-section (current along z), integral method,
implicit Euler, Newton.

Unknowns
  x = [g at the interior nodes of all sheets, I_s (net current of every sheet)],  u_g (voltage per length of
  every parallel group, Lagrange multiplier). g is the stream function of a sheet: K = dg/ds.
Equations (per time step, implicit Euler)
  R(x) + C^T u = 0,      R = Dx^T [ (mu0 P Dx (x - x_old) + Aext(t) - Aext(t_old)) / dt + h E(Dx x) ]
  C x = I_group(t)
with Dx: element sheet current density K = dg/ds, P the Galerkin log-kernel matrix (images included), h the
element lengths and C the group-sum matrix (C[g, s] = 1 for sheet s in group g). The end row of sheet s returns
-u: u = dphi/dz (V/m), E_z = -dA/dt - u.

All quantities SI and per unit length. The model covers the fundamental domain; ``n_copies`` is the number of
images (full cross-section), and Q, W, Wsrc of a record are for the full cross-section.

Ported from ``sc2d/model.py`` of the research code: the Cartesian, dense, current-driven core. Results agree
with it to solver tolerance (``tests/unit/test_em2d_model.py``). Not yet ported: the axisymmetric metric,
iron, circuits with free currents, H-matrix compression (docs/dev/MIGRATION_MAP.md).

The Newton systems are not solved as in the research code (a dense solve per iteration) but by GMRES on the
exact Jacobian with a kept single-precision inverse as preconditioner: see ``_lin_solve``, and
docs/dev/PROFILE_2D.md for the measurements and for the failure that fixed the design. ``linear = "direct"``
is the dense cross-check.

Things that are expensive to rediscover (from the research code's notes):
  * A fine record grid pins the step size and undoes plateau growth. Record corners, not a dense grid.
  * dI_max is the cost invariant on a ramp, not dt.
  * The first traverse of a cycle dominates the loss: quote a cycle loss from a settled cycle.
  * Q is implicit Euler's own dissipation book (first order; it closes the energy identity with Dnum). With
    error-driven steps quote Qtr, the trapezoid book.
  * M is per unit length: x @ M @ x is not the inductance of a model whose length is lumped elsewhere.
"""

import time
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from ..kernels import log2d
from ..linalg.gmres import fgmres
from ..linalg.stepctl import LTEController
from ..materials import sheet as _sheet
from ._assemble import newton_matrix

MU0 = 4e-7 * np.pi


class Cartesian:
    """Sweep the cross-section along z. Every extensive quantity is per unit length."""

    axisym = False
    name = "cart"

    def weight(self, xc, yc):
        return np.ones_like(yc)

    def P(self, E, images):
        return log2d.potential_matrix(E, images=images)

    def B(self, px, py, E, images):
        return log2d.field_matrix(px, py, E, images=images)

    def A_uniform(self, B1, B2, xc, yc):
        return B1 * yc - B2 * xc  # A_z of the uniform field (Bx, By)


class Sheet:
    """Straight sheet p1 -> p2 (m) with ``ne`` elements. ``grade`` in [0, 1) refines towards both edges.
    ``law``: sheet constitutive law (``rebco_ai.materials.sheet``); ``group``: index of its parallel group."""

    def __init__(self, p1, p2, law, group, ne=40, grade=0.0, nodes=None, tag=None):
        self.p1 = np.asarray(p1, float)
        self.p2 = np.asarray(p2, float)
        self.law, self.group, self.ne, self.grade, self.tag = law, int(group), int(ne), float(grade), tag
        if nodes is None:
            s = np.linspace(-1.0, 1.0, self.ne + 1)
            u = (1.0 - self.grade) * s + self.grade * np.sin(0.5 * np.pi * s)
            nodes = 0.5 * (u + 1.0)
        self.s = np.asarray(nodes, float)  # node positions in [0, 1]
        self.ne = len(self.s) - 1


class Model2D:
    def __init__(self, sheets, groups, images=None, aperture=None, verbose=False, field_ops=True, aext=None):
        """groups: list of dicts {circuit: int, weight: float} -> I_group = weight * I_circuit(t).
        images: ``kernels.log2d.Images`` (mirror symmetry); default none.
        aperture: dict(x0, y0, R_ref, npts) for field harmonics.
        field_ops: False builds no self-field operators (Kc is then evaluated without the self field).
        aext: optional callable (t, xc, yc) -> applied potential A_z at the element centres, added to the
        uniform ``self.Bext`` contribution. This is how an external coil set enters."""
        tw = time.time()
        images = log2d.NO_IMAGES if images is None else images
        self.sheets, self.groups, self.images = sheets, groups, images
        self.metric = Cartesian()
        self.n_copies = len(images.terms)
        ns = len(sheets)
        self.ns = ns
        # ---------------------------------------------------------------- elements and unknown numbering
        E, h, ts, ns_, esheet = [], [], [], [], []
        rows, cols, vals = [], [], []
        n_int = sum(sh.ne - 1 for sh in sheets)
        self.n_int = n_int
        self.N = n_int + ns
        e0 = 0
        i0 = 0
        self.node_x = []  # per sheet: unknown index of its nodes (-1 = gauge node)
        for k, sh in enumerate(sheets):
            pts = sh.p1[None, :] + sh.s[:, None] * (sh.p2 - sh.p1)[None, :]
            L = np.linalg.norm(sh.p2 - sh.p1)
            hk = np.diff(sh.s) * L
            t = (sh.p2 - sh.p1) / L
            n = np.array([-t[1], t[0]])
            E.append(np.column_stack([pts[:-1], pts[1:]]))
            h.append(hk)
            ts.append(np.tile(t, (sh.ne, 1)))
            ns_.append(np.tile(n, (sh.ne, 1)))
            esheet.append(np.full(sh.ne, k))
            idx = np.full(sh.ne + 1, -1)
            idx[1:-1] = i0 + np.arange(sh.ne - 1)
            idx[-1] = n_int + k
            self.node_x.append(idx)
            for j in range(sh.ne):  # K_e = (g_{j+1} - g_j) / h_j
                for nd, sgn in ((j + 1, 1.0), (j, -1.0)):
                    if idx[nd] >= 0:
                        rows.append(e0 + j)
                        cols.append(idx[nd])
                        vals.append(sgn / hk[j])
            e0 += sh.ne
            i0 += sh.ne - 1
        self.E = np.vstack(E)
        self.h = np.concatenate(h)
        self.t = np.vstack(ts)
        self.n = np.vstack(ns_)
        self.esheet = np.concatenate(esheet)
        self.Ne = len(self.h)
        self.xc = 0.5 * (self.E[:, 0] + self.E[:, 2])
        self.yc = 0.5 * (self.E[:, 1] + self.E[:, 3])
        self.w = self.metric.weight(self.xc, self.yc)
        self.hw = self.h * self.w  # what multiplies E and Aext; == self.h when Cartesian
        self.Dx = sp.csr_matrix((vals, (rows, cols)), shape=(self.Ne, self.N))
        # ---------------------------------------------------------------- groups
        ng = len(groups)
        self.ng = ng
        self.C = sp.csr_matrix((np.ones(ns), ([sh.group for sh in sheets], n_int + np.arange(ns))), shape=(ng, self.N))
        self.gw = np.array([g.get("weight", 1.0) for g in groups])
        self.gc = np.array([g.get("circuit", 0) for g in groups])
        self.gell = np.array([g.get("ell", 1.0) for g in groups])  # length factor of the circuit voltage (m)
        self.nc = int(self.gc.max()) + 1 if ng else 0
        self.sheet_group = np.array([sh.group for sh in sheets])
        self.group_size = np.bincount(self.sheet_group, minlength=ng).astype(float)
        self.DxT = self.Dx.T.tocsr()
        ui, uj, uv = [], [], []
        for k, sh in enumerate(sheets):  # uniform-K profile of a unit current in sheet k
            idx = self.node_x[k]
            for nd in range(1, sh.ne + 1):
                ui.append(idx[nd])
                uj.append(k)
                uv.append(sh.s[nd])
        self.Uinc = sp.csr_matrix((uv, (ui, uj)), shape=(self.N, ns))
        # ---------------------------------------------------------------- operators
        P = self.metric.P(self.E, images)
        DP = np.asarray(self.Dx.T @ P)  # (N, Ne) = Dx^T P
        self.M = MU0 * np.asarray(self.Dx.T @ DP.T)  # Dx^T P Dx  (P symmetric)
        self.M = 0.5 * (self.M + self.M.T)
        del P, DP
        if field_ops:
            bx, by = self.metric.B(self.xc, self.yc, self.E, images)
            self.Bxo, self.Byo = MU0 * bx, MU0 * by
            del bx, by
        else:
            self.Bxo = self.Byo = sp.csr_matrix((self.Ne, self.Ne))
        if aperture is not None:
            th = 2 * np.pi * np.arange(aperture.get("npts", 128)) / aperture.get("npts", 128)
            px = aperture["x0"] + aperture["R_ref"] * np.cos(th)
            py = aperture["y0"] + aperture["R_ref"] * np.sin(th)
            ax, ay = log2d.field_matrix(px, py, self.E, images=images)
            self.ap = dict(aperture, px=px, py=py, Bx=MU0 * ax, By=MU0 * ay)
        else:
            self.ap = None
        # ---------------------------------------------------------------- materials
        self.law_elems = {}
        for k, sh in enumerate(sheets):
            self.law_elems.setdefault(id(sh.law), []).append(np.nonzero(self.esheet == k)[0])
        self.law_elems = {key: np.concatenate(v) for key, v in self.law_elems.items()}
        self.law_of = {id(sh.law): sh.law for sh in sheets}
        self.kc = np.ones(self.Ne)
        self.pl_mask = np.zeros(self.Ne, bool)  # power-law elements (Newton step cap |dK| <= 2 Kc)
        for k, sh in enumerate(sheets):
            if hasattr(sh.law, "n") or isinstance(sh.law, _sheet.PowerLaw):
                self.pl_mask[self.esheet == k] = True
        self.aux = np.zeros(self.Ne)  # second per-element material parameter (e.g. stack Cu conductance)
        self.Bext = None  # callable t -> (Bx, By) uniform applied field
        self.aext = aext
        # Newton systems: "krylov" = GMRES on the exact Jacobian, preconditioned by a single-precision inverse
        # that is kept until it has cost ``budget`` extra iterations; "direct" = a dense solve per iteration
        self.linear = "krylov"
        self.krylov = dict(eta=1e-6, m_max=40, k_ok=8, budget=50)
        self.jc_newton = True  # Kc(B(K)) in the Newton Jacobian; False: Kc lagged (the kappa_iters Picard loop)

        def _fd(law):
            if not getattr(law, "field_dependent", True):
                return False
            km = getattr(law, "kc_model", None)  # a power law's field dependence is its Kc's
            return True if km is None else getattr(km, "field_dependent", True)

        # only if some law depends on B, and only if the self-field operators exist: the Jacobian term
        # differentiates the self field only
        self.jc_field_dep = bool(field_ops) and any(_fd(self.law_of[k]) for k in self.law_elems)
        self.T = None  # optional temperature per element
        self.stats = dict(newton=0, linear_solves=0, gmres=0, factorisations=0, preconditioners=0, direct_solves=0,
                          poor_preconditioners=0, kc_jacobians=0)  # fmt: skip
        self._Cd = self.C.toarray()
        self._Dx2T = self.Dx.multiply(self.Dx).T.tocsr()  # (Dx^T diag(hd) Dx)_ii = (Dx2T hd)_i
        self._Mdiag = np.diag(self.M).copy()
        self._self_field = None  # (x, bx, by) of the last evaluation
        self._pc = None  # (P, d): single-precision inverse of the scaled Newton matrix it was built from, and the scaling
        self._pc_fresh, self._pc_extra, self._pc_its0 = False, 0, 0
        self._skip, self._backoff = 0, 1
        self.update_kc(np.zeros(self.N), 0.0)
        self.setup_s = time.time() - tw
        if verbose:
            print(f"Model2D: {ns} sheets, {self.Ne} elements, {self.N} unknowns, {ng} groups, setup {self.setup_s:.1f} s")

    # ------------------------------------------------------------------------------------------- fields
    def K(self, x):
        return self.Dx @ x

    def Aext_int(self, t):
        """Element integrals of the applied potential: h * A, with A = Bx y - By x plus the ``aext`` hook."""
        if self.Bext is None and self.aext is None:
            return np.zeros(self.Ne)
        A = np.zeros(self.Ne)
        if self.Bext is not None:
            B1, B2 = self.Bext(t)
            A = A + self.metric.A_uniform(B1, B2, self.xc, self.yc)
        if self.aext is not None:
            A = A + np.asarray(self.aext(t, self.xc, self.yc), float)
        return self.hw * A

    def fields(self, x, t):
        """(Bx, By) at the element centres: self field (average of both sides of the sheet) + uniform applied
        field. The field of ``aext`` is NOT included: a model driven through ``aext`` with a field-dependent
        Kc sees only its self field in Kc (as in the research code)."""
        c = self._self_field
        if c is not None and np.array_equal(c[0], x):  # the residual and the Kc Jacobian ask at the same x
            bx, by = c[1], c[2]
        else:
            K = self.Dx @ x
            bx = self.Bxo @ K
            by = self.Byo @ K
            self._self_field = (x.copy(), bx, by)
        if self.Bext is not None:
            Bx, By = self.Bext(t)
            return bx + Bx, by + By
        return bx.copy(), by.copy()  # never hand out the cached arrays

    def update_kc(self, x, t):
        bx, by = self.fields(x, t)
        Bt = bx * self.t[:, 0] + by * self.t[:, 1]
        Bn = bx * self.n[:, 0] + by * self.n[:, 1]
        kc_old = self.kc.copy()
        for key, el in self.law_elems.items():
            law = self.law_of[key]
            T = None if self.T is None else self.T[el]
            self.kc[el] = law.kc(Bt[el], Bn[el], T)
            if hasattr(law, "aux"):
                self.aux[el] = law.aux(Bt[el], Bn[el], T)
        return np.max(np.abs(self.kc - kc_old) / np.abs(kc_old))

    def Efield(self, K):
        E = np.empty(self.Ne)
        dE = np.empty(self.Ne)
        for key, el in self.law_elems.items():
            law = self.law_of[key]
            E[el], dE[el] = law.E(K[el], self.kc[el], self.aux[el] if hasattr(law, "aux") else None)
        return E, dE

    # ------------------------------------------------------------------------------------------- one step
    def residual(self, x, x_old, dt, t, t_old):
        K = self.Dx @ x
        E, dE = self.Efield(K)
        a = self.M @ (x - x_old) / dt + self.Dx.T @ (self.hw * E + (self.Aext_int(t) - self.Aext_int(t_old)) / dt)
        return a, dE

    def step(self, x_old, t_old, t, I_groups, kappa_iters=3, kappa_tol=1e-4, tol=1e-8, maxit=60, x_guess=None, u0=None):
        """Implicit Euler step t_old -> t with group currents I_groups(t); returns x, u, info.
        Newton with a backtracking line search on the residual norm; the start value satisfies the group
        currents exactly (current increments added as uniform K), so every Newton update keeps them."""
        dt = t - t_old
        x = self._project_currents((x_old if x_guess is None else x_guess).copy(), I_groups)
        Dx = self.Dx
        nN = 0
        ok = True
        u = np.zeros(self.ng) if u0 is None else u0.copy()
        scale = max(np.max(np.abs(I_groups)) if len(I_groups) else 0.0, float(np.max(self.kc * self.h)), 1e-3)
        jcn = self.jc_newton and self.jc_field_dep

        def res(xx, uu):
            if jcn:  # Kc consistent with the current iterate
                self.update_kc(xx, t)
            a, dE = self.residual(xx, x_old, dt, t, t_old)
            return a + self.C.T @ uu, dE

        for _kit in range(1 if jcn else max(1, kappa_iters)):
            r1, dE = res(x, u)
            f0 = np.linalg.norm(r1)
            for _it in range(maxit):
                R = self._kc_jacobian(x, t, dE) if jcn else None
                d = self._lin_solve(dt, dE, -np.concatenate([r1, self.C @ x - I_groups]), R)
                dx, du = d[: self.N], d[self.N :]
                if np.max(np.abs(dx)) < tol * scale:  # converged: take the (tiny) full step
                    x = x + dx
                    u = u + du
                    nN += 1
                    r1, dE = res(x, u)
                    break
                ratio = np.max(np.abs(Dx @ dx)[self.pl_mask] / self.kc[self.pl_mask], initial=0.0)
                lam = 1.0 if ratio < 2.0 else 2.0 / ratio
                for ls in range(12):
                    xt = x + lam * dx
                    ut = u + lam * du
                    r1t, dEt = res(xt, ut)
                    ft = np.linalg.norm(r1t)
                    if ft <= (1.0 - 1e-4 * lam) * f0 or ls == 11:
                        break
                    lam *= 0.5
                x, u, r1, dE, f0 = xt, ut, r1t, dEt, ft
                nN += 1
            else:
                ok = False
            if kappa_iters <= 1 or jcn:
                break
            ch = self.update_kc(x, t)
            if ch < kappa_tol:
                break
        self.stats["newton"] += nN
        return x, u, dict(newton=nN, ok=ok)

    def _kc_jacobian(self, x, t, dE):
        """Element-space term of the Jacobian from Kc(B(K)): R = diag(h dE/dkc) dkc/dB . dB/dK (self field; the
        applied field is not differentiated). E depends on K/kc only: dE/dkc = -(K/kc) dE/dK.
        Returns (cx, cy) with R = diag(cx) Bxo + diag(cy) Byo; the dense R is never formed."""
        bx, by = self.fields(x, t)
        Bt = bx * self.t[:, 0] + by * self.t[:, 1]
        Bn = bx * self.n[:, 0] + by * self.n[:, 1]
        dkt = np.zeros(self.Ne)
        dkn = np.zeros(self.Ne)
        for key, el in self.law_elems.items():
            law = self.law_of[key]
            if not getattr(law, "field_dependent", True):
                continue
            T = None if self.T is None else self.T[el]
            d = 1e-4 + 1e-4 * np.hypot(Bt[el], Bn[el])
            dkt[el] = (law.kc(Bt[el] + d, Bn[el], T) - law.kc(Bt[el] - d, Bn[el], T)) / (2 * d)
            dkn[el] = (law.kc(Bt[el], Bn[el] + d, T) - law.kc(Bt[el], Bn[el] - d, T)) / (2 * d)
        K = self.Dx @ x
        dEdkc = -(K / self.kc) * dE
        w = self.hw * dEdkc
        cx = w * (dkt * self.t[:, 0] + dkn * self.n[:, 0])
        cy = w * (dkt * self.t[:, 1] + dkn * self.n[:, 1])
        self.stats["kc_jacobians"] += 1
        return cx, cy

    def _scaling(self, dt, hd):
        """Symmetric scaling d of the Newton matrix: unit diagonal on the stream-function rows, largest entry 1
        on the group rows. The matrix mixes M/dt with power-law tangents many decades larger; unscaled, LAPACK
        reports rcond ~1e-17. Scaled, the condition number is ~1e3 at a converged state."""
        d = np.empty(self.N + self.ng)
        d[: self.N] = 1.0 / np.sqrt(self._Mdiag / dt + self._Dx2T @ hd)
        d[self.N :] = 1.0 / np.max(self._Cd * d[None, : self.N], axis=1)
        return d

    def _newton_matrix(self, dt, hd, R, d, dtype):
        """Dense d [J C^T; C 0] d in the given precision."""
        N, n = self.N, self.N + self.ng
        A = np.empty((n, n), dtype)
        if R is None:
            z1, z2 = np.zeros(1), np.zeros((1, 1))
            newton_matrix(A, self.M, 1.0 / dt, hd, d, self.Dx.indptr, self.Dx.indices, self.Dx.data, False, z1, z1, z2, z2, z1, z1)
        else:
            newton_matrix(A, self.M, 1.0 / dt, hd, d, self.Dx.indptr, self.Dx.indices, self.Dx.data, True, R[0], R[1],
                          self.Bxo, self.Byo, np.empty(self.Ne), np.empty(N))  # fmt: skip
        cs = d[N:, None] * self._Cd * d[None, :N]
        A[N:, :N] = cs
        A[:N, N:] = cs.T
        A[N:, N:] = 0.0
        return A

    def _lin_solve(self, dt, dE, rhs, R=None):
        """Newton system [J C^T; C 0] d = rhs, J = M/dt + Dx^T diag(h dE) Dx (+ the Kc(B) term, R = (cx, cy)).

        ``linear == "krylov"`` (default): flexible GMRES (``linalg.gmres``) on the exact Jacobian, applied
        matrix-free in double precision, to a relative TRUE residual ``eta`` in the scaled system. The
        preconditioner is the inverse of an earlier Newton matrix, computed and applied in single precision and
        kept across Newton iterations and time steps. It is rebuilt when it has cost ``budget`` more iterations
        than it needed when new, or when GMRES does not converge in ``m_max``. A new preconditioner that LAPACK
        flags as ill-conditioned, or that needs more than ``k_ok`` iterations, is not trusted: single precision
        cannot invert that matrix (condition number above ~1e5-1e7, which happens at Newton iterates far above
        Kc). That system is solved directly in double precision instead, and the next few as well (back-off
        1, 2, 4, ... 16 solves while it keeps happening).
        The update keeps the group currents to the residual, not exactly; the next iteration corrects it.
        ``linear == "direct"``: every system by a dense double-precision solve, as in the research code."""
        N = self.N
        hd = self.hw * dE
        st, kr = self.stats, self.krylov
        st["linear_solves"] += 1

        def direct():
            d = self._scaling(dt, hd)
            A = self._newton_matrix(dt, hd, R, d, np.float64)
            st["factorisations"] += 1
            st["direct_solves"] += 1
            try:
                return d * sla.solve(A, d * rhs, assume_a="gen", check_finite=False, overwrite_a=True)
            except (sla.LinAlgError, ValueError):  # singular or not finite: the step is rejected upstream
                return np.full(len(rhs), np.nan)

        if self.linear == "direct":
            return direct()
        if self.linear != "krylov":
            raise ValueError(f"Model2D.linear must be 'krylov' or 'direct', not {self.linear!r}")
        if not np.isfinite(hd.sum()):
            return np.full(len(rhs), np.nan)
        if self._skip > 0:
            self._skip -= 1
            return direct()

        def build():
            d = self._scaling(dt, hd)
            A = self._newton_matrix(dt, hd, R, d, np.float32)
            st["factorisations"] += 1
            st["preconditioners"] += 1
            self._pc_fresh, self._pc_extra = True, 0
            with warnings.catch_warnings():  # LAPACK's own verdict (condition number above ~1e7) counts as failure
                warnings.simplefilter("error", sla.LinAlgWarning)
                try:
                    self._pc = (sla.inv(A, check_finite=False, overwrite_a=True), d)
                except (sla.LinAlgError, sla.LinAlgWarning, ValueError):
                    self._pc = None

        Dx, DxT, C, CT, Mm = self.Dx, self.DxT, self.C, self.C.T, self.M
        inv_dt = 1.0 / dt

        def jac(v):
            vx = v[:N]
            Kv = Dx @ vx
            e = hd * Kv
            if R is not None:
                e += R[0] * (self.Bxo @ Kv) + R[1] * (self.Byo @ Kv)
            y = np.empty_like(v)
            y[:N] = Mm @ vx
            y[:N] *= inv_dt
            y[:N] += DxT @ e + CT @ v[N:]
            y[N:] = C @ vx
            return y

        if self._pc is None or self._pc_extra >= kr["budget"]:
            build()
        for _attempt in range(2):
            if self._pc is not None:
                P, d = self._pc
                y, its, ok, _ = fgmres(lambda v: d * jac(d * v), lambda v: P @ v.astype(np.float32), d * rhs, kr["eta"], kr["m_max"])  # noqa: B023
                st["gmres"] += its
            else:
                ok, its = False, 0
            if self._pc_fresh:
                if ok and its <= kr["k_ok"]:
                    self._pc_fresh, self._pc_its0, self._backoff = False, its, 1
                    return d * y
                self._pc = None
                self._skip, self._backoff = self._backoff, min(2 * self._backoff, 16)
                st["poor_preconditioners"] += 1
                return direct()
            if ok:
                self._pc_extra += max(0, its - self._pc_its0)
                return d * y
            build()  # the stale preconditioner did not converge in m_max: one attempt with a new one
        raise AssertionError("unreachable: a new preconditioner either converges or hands over to the direct solve")

    def _project_currents(self, x, I_groups):
        """Add the missing group currents as uniform current-density increments (equal share per sheet)."""
        dI = np.asarray(I_groups) - self.C @ x
        if np.any(dI != 0):
            per_sheet = dI[self.sheet_group] / self.group_size[self.sheet_group]
            x = x + self.Uinc @ per_sheet
        return x

    # ------------------------------------------------------------------------------------------- run
    def group_currents(self, Ic):
        return self.gw * np.asarray(Ic)[self.gc]

    def run(self, currents, t_end, t_start=0.0, breakpoints=(), dt_max=10.0, dI_max=None, dt_min=1e-9,
            dt_plateau=(1.0, 1.25), record=None, record_all=False, kappa_iters=3, x0=None, verbose=False,
            callback=None, on_record=None, progress_s=300.0, lte=None, report=None):  # fmt: skip
        """currents: t -> array of circuit currents (A). Steps land on ``breakpoints`` and ``record`` times.
        dI_max: largest change of any circuit current per step (A); on plateaus (no change) steps grow
        geometrically from dt_plateau[0] by dt_plateau[1] up to dt_max. on_record(r) is called with each record
        as it is made, so a driver can stream its output and a run that is killed still leaves what it had.
        lte: error-driven steps instead (``linalg.stepctl``), a dict with rtol (default 1e-3), atol (A, on the
        unknowns x; default 1e-4 of the largest circuit current at the breakpoints), dt_restart (after a
        breakpoint; default 1e-3 of the span to the next one). dI_max, if given, stays a cap; dt_plateau is
        ignored. Breakpoints reset the error history (the excitation's derivative jumps there); record times
        do not, and a step cut short to land on one does not shrink the next.
        report: a ``rebco_ai.report.RunReport``; the model describes itself, counts its work and adds the
        excitation and first results to it (``report_setup``, ``report_results``).
        Returns a list of records."""
        tw = time.time()
        bps = sorted(set([t_start, t_end] + [b for b in breakpoints if t_start < b < t_end]
                         + ([r for r in record if t_start < r < t_end] if record is not None else [])))  # fmt: skip
        rec_set = set(np.round(record, 9)) if record is not None else set()
        x = np.zeros(self.N) if x0 is None else x0.copy()
        t = t_start
        Ig = self.group_currents(currents(t))
        x = self._project_currents(x, Ig)
        self.update_kc(x, t)
        Q = 0.0
        Qel = np.zeros(self.Ne)
        Wsrc = 0.0
        Dnum = 0.0
        Wext = 0.0
        Qtr = 0.0  # trapezoid loss over the end-of-step powers (second order)
        _K0 = self.Dx @ x
        _E0, _ = self.Efield(_K0)
        P_prev = float((self.hw * _E0 * _K0).sum())
        out = []
        u = np.zeros(self.ng)
        trace = dict(t=[t], I=[np.asarray(currents(t), float).copy()], Q=[0.0], Qtr=[0.0], W=[self.energy(x)])
        stats0 = dict(self.stats)

        def rec():
            r = self.record(x, t, u, Q, Qel, Wsrc)
            r["Dnum"] = Dnum * self.n_copies
            r["Wext"] = Wext * self.n_copies
            r["Qtr"] = Qtr * self.n_copies
            out.append(r)
            if on_record is not None:
                on_record(r)

        if record is None or t_start in rec_set or record_all:
            rec()
        dt = dt_plateau[0]
        nsteps = 0
        nnewt = 0
        nrej = 0
        ctl = None
        if lte is not None:
            lte = dict(lte) if isinstance(lte, dict) else dict(rtol=float(lte))
            Iscale = max([float(np.max(np.abs(np.asarray(currents(b))))) for b in bps] + [1e-9])
            ctl = LTEController(rtol=lte.get("rtol", 1e-3), atol=dict(x=lte.get("atol", 1e-4 * Iscale)), dt_min=dt_min, dt_max=dt_max)
            corners = set(np.round([b for b in breakpoints if t_start < b < t_end], 9))
            restart = lambda t_, tb_: min(dt_max, lte.get("dt_restart", 1e-3 * (tb_ - t_)))
            ctl.start(dict(x=x))
            dt_lte = restart(t, bps[1])
            r_lte = None
        if report is not None:
            self.report_setup(report, dict(t_start=t_start, t_end=t_end, breakpoints=list(breakpoints), dt_max=dt_max, dI_max=dI_max,
                                           dt_min=dt_min, dt_plateau=list(dt_plateau), kappa_iters=kappa_iters, lte=lte,
                                           record=None if record is None else list(record), record_all=record_all))  # fmt: skip
        x_prev = None
        dt_prev = None
        dt_cap = np.inf  # lowered after a rejected step, relaxed afterwards
        t_last_print = time.time()
        t_last_ckpt = time.time()
        ib = 1
        while t < t_end - 1e-12 * max(1.0, abs(t_end)):
            tb = bps[ib]
            # proposed step
            I0 = np.asarray(currents(t))
            I1 = np.asarray(currents(tb))
            if ctl is not None:
                dt = min(dt_max, dt_lte)
                if dI_max is not None and np.max(np.abs(I1 - I0)) > 1e-9:
                    dt = min(dt, dI_max / (np.max(np.abs(I1 - I0)) / (tb - t)))
            elif dI_max is not None and np.max(np.abs(I1 - I0)) > 1e-9:
                rate = np.max(np.abs(I1 - I0)) / (tb - t)
                dt = min(dt_max, dI_max / rate)
            else:
                dt = min(dt_max, max(dt, dt_plateau[0]))
            dt = min(dt, dt_cap)
            dt_wanted = dt
            nrem = (tb - t) / dt
            land = False
            if nrem <= 1.0 + 1e-9:
                dt = tb - t
                land = True
            elif nrem < 2.0:
                dt = 0.5 * (tb - t)
            t1 = tb if land else t + dt
            Ig1 = self.group_currents(currents(t1))
            guess = None
            if x_prev is not None:
                guess = x + (x - x_prev) * min(dt / dt_prev, 2.0)
            kc_save = self.kc.copy()
            xn, un, info = self.step(x, t, t1, Ig1, kappa_iters=kappa_iters, x_guess=guess, u0=u)
            nnewt += info["newton"]
            if not info["ok"] and dt > dt_min:
                self.kc = kc_save
                nrej += 1
                dt_cap = 0.5 * dt
                dt = dt_cap
                if verbose:
                    print(f"  step {t:.6g} -> {t1:.6g} rejected ({info['newton']} Newton), dt -> {dt_cap:.3g}", flush=True)
                continue
            if ctl is not None:
                r_lte = ctl.ratio(dict(x=xn), t1 - t)
                if r_lte is not None and r_lte > 1.0 and t1 - t > dt_min:
                    self.kc = kc_save
                    nrej += 1
                    dt_lte = ctl.retry_dt(t1 - t, r_lte)
                    continue
            dt_cap = dt_cap * 2.0 if np.isfinite(dt_cap) else dt_cap
            # loss and source work (implicit Euler: end-of-step values)
            K = self.Dx @ xn
            E, _ = self.Efield(K)
            p = self.hw * E * K
            Q += dt * p.sum()
            Qel += dt * p
            Qtr += 0.5 * dt * (P_prev + p.sum())
            P_prev = p.sum()
            Wsrc += -dt * float(un @ Ig1)
            dxn = xn - x
            Dnum += 0.5 * float(dxn @ (self.M @ dxn))  # implicit-Euler numerical dissipation
            Wext += float(K @ (self.Aext_int(t1) - self.Aext_int(t)))
            x_prev, dt_prev = x, dt
            x, u, t = xn, un, t1
            nsteps += 1
            if land:
                ib += 1
            if ctl is not None:
                ctl.accept(dict(x=x), dt)
                if land and round(t, 9) in corners and ib < len(bps):
                    ctl.reset(dict(x=x))
                    dt_lte = restart(t, bps[ib])
                else:
                    dt_lte = ctl.next_dt(dt, r_lte, dt_wanted if dt < dt_wanted else None)
            if record_all or round(t, 9) in rec_set:
                rec()
            trace["t"].append(t)
            trace["I"].append(np.asarray(currents(t), float).copy())
            trace["Q"].append(Q * self.n_copies)
            trace["Qtr"].append(Qtr * self.n_copies)
            trace["W"].append(0.5 * float(x @ (self.M @ x)) * self.n_copies)
            if callback is not None:
                callback(self, x, t)
            if verbose and progress_s and time.time() - t_last_print > progress_s:
                t_last_print = time.time()
                print(f"  t = {t:.6g} s, I = {np.asarray(currents(t))}, {nsteps} steps, {nnewt} Newton, {time.time() - tw:.0f} s", flush=True)
            if report is not None and time.time() - t_last_ckpt > 120.0:  # a killed run leaves its report
                t_last_ckpt = time.time()
                self.report_results(report, trace, x, u, nsteps, nrej, stats0, partial=True)
                report.checkpoint()
            # plateau growth
            if ctl is None and (dI_max is None or np.max(np.abs(np.asarray(currents(min(t + 1e-6, t_end))) - np.asarray(currents(t)))) < 1e-12):
                dt = dt * dt_plateau[1]
        if verbose:
            print(f"  run {t_start:g} -> {t_end:g} s: {nsteps} steps, {nnewt} Newton, {nrej} rejected, {time.time() - tw:.1f} s"
                  + (" (error-driven steps)" if ctl is not None else ""), flush=True)  # fmt: skip
        self.nsteps, self.nrej = nsteps, nrej
        self.last = dict(x=x, t=t, u=u, Q=Q, Qel=Qel, Wsrc=Wsrc, Dnum=Dnum, Wext=Wext)
        self.trace = {k: np.array(v) for k, v in trace.items()}
        if report is not None:
            self.report_results(report, trace, x, u, nsteps, nrej, stats0)
        return out

    def record(self, x, t, u, Q, Qel, Wsrc):
        r = dict(t=t, x=x.copy(), u=u.copy(), I=x[self.n_int :].copy(), Q=Q * self.n_copies, Qel=Qel.copy(),
                 Wsrc=Wsrc * self.n_copies, W=self.energy(x))  # fmt: skip
        if self.ap is not None:
            r["C"] = self.harmonics(x)
        return r

    # ------------------------------------------------------------------------------------------- run report
    def report_setup(self, rep, stepping=None):
        """Describe the model in a run report: geometry, material laws, solver settings."""
        sheets = {}
        for k, sh in enumerate(self.sheets):
            el = np.nonzero(self.esheet == k)[0]
            key = f"group {sh.group}" + (f" ({type(sh.law).__name__})" if len(self.law_of) > 1 else "")
            sheets.setdefault(key, []).append(self.E[el].reshape(-1, 2, 2))
        sheets = {k: np.concatenate(v) for k, v in sheets.items()}
        rep.add_geometry_2d(sheets, title="Cross-section: fundamental domain", params=dict(
            sheets=[dict(tag=sh.tag, p1=sh.p1, p2=sh.p2, ne=sh.ne, grade=sh.grade, group=sh.group, law=type(sh.law).__name__) for sh in self.sheets[:400]],
            sheets_listed=min(len(self.sheets), 400), sheets_total=len(self.sheets), groups=self.groups,
            images=[list(tm) for tm in self.images.terms], aperture=None if self.ap is None else {k: self.ap[k] for k in ("x0", "y0", "R_ref")}))  # fmt: skip
        for law in self.law_of.values():
            n_el = len(self.law_elems[id(law)])
            rep.add_material(law, role=f"sheet law of {n_el} elements")
        rep.add_solver_settings(dict(
            formulation="thin sheets, stream function per sheet (K = dg/ds), Galerkin log-kernel integral equation, per unit length",
            unknowns=self.N, elements=self.Ne, sheets=self.ns, groups=self.ng, images=self.n_copies,
            time_integration="implicit Euler", nonlinear="Newton with backtracking line search, step capped at |dK| <= 2 Kc",
            critical_current_field_dependence=("in the Newton Jacobian (self field)" if self.jc_newton and self.jc_field_dep
                                               else "lagged, fixed-point iteration per step" if self.jc_field_dep else "none"),
            linear_solver="dense double-precision solve of the scaled Newton matrix, every iteration" if self.linear == "direct"
            else "flexible GMRES on the exact Jacobian (matrix-free, double precision) to a relative true residual eta, "
            "preconditioned by a single-precision inverse of an earlier Newton matrix; dense double-precision solve where "
            "single precision cannot invert the matrix (counters: direct_solves, poor_preconditioners)",
            linear_solver_settings=dict(self.krylov, linear=self.linear),
            newton_tolerance="max |dx| < 1e-8 of the current scale", stepping=stepping or {}, setup_time_s=round(self.setup_s, 3)))  # fmt: skip

    def report_results(self, rep, trace, x, u, nsteps, nrej, stats0, partial=False):
        """Excitation, loss and energy against time, the final current distribution, and the work counters."""
        t = np.array(trace["t"])
        Ic = np.array(trace["I"])
        rep.rec["excitation"] = []
        rep.rec["results"] = []
        rep.add_excitation(t, {f"circuit {c} (A)": Ic[:, c] for c in range(Ic.shape[1])}, title="Circuit currents")
        if self.Bext is not None:
            Bx, By = np.array([self.Bext(tt) for tt in t]).T
            rep.add_excitation(t, {"Bx (T)": Bx, "By (T)": By}, title="Uniform applied field")
        unit = "J/m, full cross-section"
        rep.add_result("Loss", t, {"Qtr: trapezoid book (quote this)": trace["Qtr"], "Q: implicit Euler's own book": trace["Q"]},
                       xlabel="t (s)", ylabel=unit, note="The two differ by the time-discretisation error of the loss.")  # fmt: skip
        rep.add_result("Magnetic energy of the sheet currents", t, {"W": trace["W"]}, xlabel="t (s)", ylabel=unit)
        K = self.Dx @ x
        s = np.concatenate([0.5 * (sh.s[:-1] + sh.s[1:]) for sh in self.sheets])
        series = {}
        for k, sh in enumerate(self.sheets[:40]):
            el = self.esheet == k
            series[sh.tag or f"sheet {k}"] = (s[el], (K / self.kc)[el])
        tr = [dict(type="scatter", mode="lines", x=v[0], y=v[1], name=name) for name, v in series.items()]
        rep.add_figure("Current density at the last time, K / Kc" + (" (first 40 sheets)" if len(self.sheets) > 40 else ""),
                       dict(data=tr, layout=dict(xaxis=dict(title="position along the sheet (0..1)"), yaxis=dict(title="K / Kc"), height=420)))  # fmt: skip
        rep.rec["counters"] = dict(steps=nsteps, rejected_steps=nrej, **{k: self.stats[k] - stats0[k] for k in self.stats})
        rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[model] ")]
        rep.add_scalar("[model] loss, trapezoid book" + (" (so far)" if partial else ""), float(trace["Qtr"][-1]), "J/m")
        rep.add_scalar("[model] time reached", float(t[-1]), "s")

    # ------------------------------------------------------------------------------------------- post
    def energy(self, x):
        """Magnetic energy per unit length of the full cross-section."""
        return 0.5 * float(x @ (self.M @ x)) * self.n_copies

    def shielded_state(self, I_groups):
        """Fully screened (E = 0) state carrying the group currents: [M C^T; C 0][x; u] = [0; I]."""
        A = np.zeros((self.N + self.ng, self.N + self.ng))
        A[: self.N, : self.N] = self.M
        A[: self.N, self.N :] = self.C.T.toarray()
        A[self.N :, : self.N] = self.C.toarray()
        rhs = np.concatenate([np.zeros(self.N), I_groups])
        return sla.solve(A, rhs, check_finite=False, overwrite_a=True)[: self.N]

    def inductance_uniform(self, chunk_bytes=2e8):
        """Energy-consistent circuit inductances (H/m, times the groups' ``ell``) of uniform sheet currents:
        L[c, c'] = sum_{s in c} ell_s w_s profile_s^T M x_c', x_c' = uniform profiles of the sheets of c'
        carrying w I_c' = 1 A. Fundamental domain only (multiply by ``n_copies`` for the full cross-section)."""
        sg = self.sheet_group
        w2 = self.gw[sg] / self.group_size[sg]
        w1 = (self.gw * self.gell)[sg] / self.group_size[sg]
        S = sp.csr_matrix((np.ones(len(sg)), (np.arange(len(sg)), self.gc[sg])), shape=(len(sg), self.nc))
        A1 = (self.Uinc @ sp.diags(w1) @ S).tocsc()
        A2 = (self.Uinc @ sp.diags(w2) @ S).tocsc()
        L = np.zeros((self.nc, self.nc))
        cb = max(1, int(chunk_bytes // (8 * max(1, self.N))))
        for c0 in range(0, self.nc, cb):
            MX = self.M @ A2[:, c0 : c0 + cb].toarray()
            L[:, c0 : c0 + cb] = np.asarray(A1.T @ MX)
        return L

    def harmonics(self, x, nmax=15):
        """B_n + i A_n (T) at R_ref, n = 1..nmax (European convention B_y + i B_x = sum (B_n + i A_n)
        (z/R)^(n-1)), of the sheet currents. The applied field is not included, and since a uniform applied
        field is an n = 1 term that rescales every normalised harmonic, the call is refused when one is set.

        Mirror images force terms to zero identically, whatever the conductor does, and which ones depends on
        the symmetry AND on where the aperture sits. Comparing a forced zero with a measurement is not a
        comparison. Verified in tests/unit/test_em2d_model.py (b = real part, a = imaginary part):
          half_odd_x, aperture on the mirror plane     b1, a2, b3, a4, ... survive; a1, b2, a3, b4, ... vanish
          half_even_x, aperture on the mirror plane    a1, b2, a3, b4, ... survive; b1, a2, b3, a4, ... vanish
          quarter_odd, aperture at the centre          only a2, a4, a6, ... survive
          quarter_odd, aperture on y = 0 off-centre    all a_n survive, every b_n vanishes"""
        if self.ap is None:
            raise ValueError("harmonics need an aperture: Model2D(..., aperture=dict(x0, y0, R_ref, npts))")
        if self.Bext is not None or self.aext is not None:
            raise NotImplementedError(
                "harmonics() does not include the applied field (Bext/aext), and a uniform applied field is an "
                "n = 1 term that rescales B1 and therefore every normalised harmonic. Compute the harmonics of "
                "the applied field separately and add the n = 1 coefficient, or clear model.Bext/aext first."
            )
        K = self.Dx @ x
        bx = self.ap["Bx"] @ K
        by = self.ap["By"] @ K
        c = np.fft.fft(by + 1j * bx) / len(bx)
        return c[:nmax]

    def moment(self, x):
        """Magnetic moment per unit length (A m) of the full cross-section: m = (int y J, -int x J)."""
        K = self.Dx @ x
        mx = 0.0
        my = 0.0
        for sx, sy, sg in self.images:
            mx += sg * np.sum(sy * self.yc * K * self.h)
            my += -sg * np.sum(sx * self.xc * K * self.h)
        return np.array([mx, my])
