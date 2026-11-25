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

Things that are expensive to rediscover (from the research code's notes):
  * A fine record grid pins the step size and undoes plateau growth. Record corners, not a dense grid.
  * dI_max is the cost invariant on a ramp, not dt.
  * The first traverse of a cycle dominates the loss: quote a cycle loss from a settled cycle.
  * Q is implicit Euler's own dissipation book (first order; it closes the energy identity with Dnum). With
    error-driven steps quote Qtr, the trapezoid book.
  * M is per unit length: x @ M @ x is not the inductance of a model whose length is lumped elsewhere.
"""

import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres

from ..kernels import log2d
from ..linalg.stepctl import LTEController
from ..materials import sheet as _sheet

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


def _equilibrate(A, iters=3):
    """Symmetric Ruiz scaling in place: A <- D A D with rows and columns of max-norm ~1; returns diag(D).
    The Newton matrices mix M/dt with power-law tangents up to ~1e13 larger; unscaled, LAPACK reports
    rcond ~1e-17 and the solution depends on the BLAS."""
    d = np.ones(A.shape[0])
    for _ in range(iters):
        r = np.sqrt(np.max(np.abs(A), axis=1))
        r[r == 0] = 1.0
        A /= r[:, None]
        A /= r[None, :]
        d /= r
    return d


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
        self.direct_max = 2000  # dense solve up to this size, stale LU + GMRES above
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
        self.stats = dict(newton=0, factorisations=0, gmres=0, linear_solves=0, kc_jacobians=0)
        self._lu = None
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
        K = self.Dx @ x
        bx = self.Bxo @ K
        by = self.Byo @ K
        if self.Bext is not None:
            Bx, By = self.Bext(t)
            bx = bx + Bx
            by = by + By
        return bx, by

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
        """Dense element-space term of the Jacobian from Kc(B(K)): R = diag(h dE/dkc) dkc/dB . dB/dK (self
        field; the applied field is not differentiated). E depends on K/kc only: dE/dkc = -(K/kc) dE/dK."""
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
        return cx[:, None] * self.Bxo + cy[:, None] * self.Byo

    def _lin_solve(self, dt, dE, rhs, R=None):
        """Newton system [J C^T; C 0] d = rhs, J = M/dt + Dx^T diag(h dE) Dx (+ the Kc(B) term).
        Up to ``direct_max`` unknowns: dense solve. Above: GMRES preconditioned by a stale LU of the same
        matrix, refactored when dt changed by more than 30 %, when GMRES does not converge (its ``info`` is
        never discarded) or when it needs more than 30 iterations."""
        N, n = self.N, self.N + self.ng
        hd = self.hw * dE
        self.stats["linear_solves"] += 1

        def dense():
            A = np.zeros((n, n))
            A[:N, :N] = self.M / dt + (self.DxT @ sp.diags(hd) @ self.Dx).toarray()
            if R is not None:
                A[:N, :N] += np.asarray(self.DxT @ np.asarray(self.DxT @ R.T).T)
            A[:N, N:] = self.C.T.toarray()
            A[N:, :N] = self.C.toarray()
            return A

        def refactor():
            A = dense()
            d = _equilibrate(A)
            self._lu = (*sla.lu_factor(A, overwrite_a=True, check_finite=False), dt, d)
            self.stats["factorisations"] += 1
            return d * sla.lu_solve(self._lu[:2], d * rhs, check_finite=False)

        if n <= self.direct_max:
            A = dense()
            d = _equilibrate(A)  # power-law tangents span ~1e13: scale before the LU
            self.stats["factorisations"] += 1
            return d * sla.solve(A, d * rhs, assume_a="gen", check_finite=False, overwrite_a=True)
        lu = self._lu
        if lu is None or lu[0].shape[0] != n or abs(dt / lu[2] - 1.0) > 0.3:
            return refactor()

        def mv(v):
            vx = v[:N]
            y = self.M @ vx / dt + self.DxT @ (hd * (self.Dx @ vx)) + self.C.T @ v[N:]
            if R is not None:
                y = y + self.DxT @ (R @ (self.Dx @ vx))
            return np.concatenate([y, self.C @ vx])

        A = LinearOperator((n, n), matvec=mv)
        Pm = LinearOperator((n, n), matvec=lambda v: lu[3] * sla.lu_solve(lu[:2], lu[3] * v, check_finite=False))
        its = [0]
        sol, info = gmres(A, rhs, rtol=1e-10, restart=40, maxiter=1, M=Pm, callback=lambda r: its.__setitem__(0, its[0] + 1),
                          callback_type="pr_norm")  # fmt: skip
        self.stats["gmres"] += its[0]
        if info != 0 or its[0] > 30:
            return refactor()
        return sol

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
            linear_solver="dense LU with symmetric equilibration" if self.N + self.ng <= self.direct_max
            else "GMRES preconditioned by a stale dense LU (refactored on a 30 % change of dt, on non-convergence, or above 30 iterations)",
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
