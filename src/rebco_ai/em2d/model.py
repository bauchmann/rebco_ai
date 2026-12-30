"""Model2D: thin superconducting or normal sheets in a 2D cross-section, integral method, implicit Euler,
Newton. Cartesian (current along z, everything per unit length) or axisymmetric (current along theta, the
cross-section revolved about the axis, totals); see ``Cartesian`` and ``Axisymmetric``.

Unknowns
  x = [g at the interior nodes of all sheets, I_s (net current of every sheet)],  u_g (voltage per length of
  every parallel group, Lagrange multiplier). g is the stream function of a sheet: K = dg/ds.
Equations (per time step, implicit Euler)
  R(x) + C^T u = 0,      R = Dx^T [ (mu0 P Dx (x - x_old) + Aext(t) - Aext(t_old)) / dt + h E(Dx x) ]
  C x = I_group(t)
with Dx: element sheet current density K = dg/ds, P the Galerkin log-kernel matrix (images included), h the
element lengths and C the group-sum matrix (C[g, s] = 1 for sheet s in group g). The end row of sheet s returns
-u: u = dphi/dz (V/m), E_z = -dA/dt - u.

All quantities SI; per unit length in the Cartesian metric, totals in the axisymmetric one (u in V instead of
V/m, M in H instead of H/m, energies in J instead of J/m). The model covers the fundamental domain;
``n_copies`` is the number of images (full cross-section), and Q, W, Wsrc of a record are for the full
cross-section.

Ported from ``sc2d/model.py`` of the research code: the dense core in both metrics, with prescribed circuit
currents (``run``) or free ones closed by a network (``step_net``, ``run_circuit``, ``circuits``), and
with nonlinear iron (``em2d.iron``). Results agree with it to solver tolerance (``tests/unit/test_em2d_model.py``,
``test_em2d_axi.py``, ``test_em2d_circuit.py``, ``test_em2d_iron.py``). Meshes too large for dense matrices:
``compress=`` (H-matrices, ``em2d.compressed``; ``test_em2d_compress.py``).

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

from ..conductors import sheet as _sheet
from ..conductors.tape import law_of
from ..kernels import cluster2d, log2d, pointsum2d, ring
from ..linalg import hodlr as _hodlr
from ..linalg.factor import EquilibratedLU, factorize, splu
from ..linalg.fixedpoint import alternate
from ..linalg.gmres import basis_size, fgmres
from ..linalg.linesearch import backtrack
from ..linalg.precond import KeptPreconditioner
from ..linalg.runloop import History, RunLoop, Stops
from ..linalg.stepctl import LTEController
from ._assemble import newton_matrix

MU0 = 4e-7 * np.pi


# From this many unknowns a model built with ``compress=`` takes the hierarchical factorisation as preconditioner
# unless told otherwise (``compress=dict(pc="near")``). Measured on the 14 T block coil (PERFORMANCE.md): slower at
# 4560 unknowns (the one-off compression), 1.8 to 4 times faster at 15 200, 19 times at 45 600. Decision D31.
PC_HLU_FROM = 10000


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

    def P_block(self, Ei, Fj):
        """A block of P between elements Ei and (already mirrored) elements Fj: what an H-matrix samples."""
        return log2d.potential_matrix(Ei, Fj)

    def B_block(self, px, py, Fj):
        return log2d.field_matrix(px, py, Fj)

    def B_sum(self, px, py, E, images, K, potential=False, tol=None):
        """(Bx, By, A_z) per unit mu0 at points, of the densities K ((Ne,) or (Ne, columns)): ``B(...) @ K``
        by the compiled parallel direct sum (``kernels.pointsum2d``), without the points x elements matrix.
        tol: with a tolerance and enough points, by clustering the points instead (``kernels.cluster2d``)."""
        if tol is not None and cluster2d.worth(np.size(px), len(E) * len(images)):
            return cluster2d.cart_field(px, py, E, K, images=images, potential=potential, tol=tol)
        return pointsum2d.cart_field(px, py, E, K, images=images, potential=potential)

    def A_uniform(self, B1, B2, xc, yc):
        return B1 * yc - B2 * xc  # A_z of the uniform field (Bx, By)

    def check_mesh(self, E, images):
        return None

    def bem_pot(self, A, yc):
        return A  # the iron's unknown is A_z


class Axisymmetric:
    """Revolve the cross-section about the x axis, read as the machine axis z, with y read as the radius r.
    A sheet is then a conical band carrying an azimuthal current; (Bx, By) reads (Bz, Br).

    The equations do not change. Faraday around a ring of radius r gives 2 pi r (E_theta + dA_theta/dt) = U, so
    what is constant along a sheet is 2 pi r (E + A-dot), not E + A-dot: the circumference goes on the test
    function, the unknown stays the stream function g (K = dg/ds, net current g(L) - g(0)). That is the entire
    difference, and it appears in exactly two places:

      the potential matrix     mu0 P (log kernel)   ->   mu0 P (ring kernel, ``kernels.ring``): H instead of H/m
      a per-element weight     1                    ->   2 pi r, on every voltage and flux the sheets
                               contribute: h E, Aext and the end-of-step power.

    Everything downstream converts itself: u in V, the residual in V, M in H, the energy book in J.

    Mirror symmetry: about z = 0 only (``log2d.Images.half_even_x()`` for a solenoid, ``half_odd_x()`` for a
    pair driven in opposition). The axis is the coordinate singularity, not a mirror plane.
    Field harmonics and the per-unit-length moment have no meaning here; use ``Model2D.bz_axis``, ``field_at``,
    ``psi_at``, ``moment_z``.

    ``order``: Gauss order of the ring-kernel element integrals of near pairs (8 already saturates; 12 as in the
    research code). ``graded``: distant pairs get the lower order they need (``ring.potential_matrix_axi``,
    ``field_matrix_axi``), which makes the setup six times cheaper and changes the entries by 1e-14 relative;
    False integrates every pair at ``order``, as the research code did."""

    axisym = True
    name = "axi"

    def __init__(self, order=12, graded=True):
        self.order, self.graded = int(order), bool(graded)

    def weight(self, xc, yc):
        if np.any(yc <= 0.0):
            raise ValueError("axisymmetric sheets must lie at r > 0 (y is the radius)")
        return 2.0 * np.pi * yc

    def P(self, E, images):
        return ring.potential_matrix_axi(E, order=self.order, images=images, graded=self.graded)

    def B(self, px, py, E, images):
        return ring.field_matrix_axi(px, py, E, order=min(self.order, 8), images=images, graded=self.graded)

    def P_block(self, Ei, Fj):
        return ring.potential_matrix_axi(Ei, Fj, order=self.order, graded=self.graded)

    def B_block(self, px, py, Fj):
        return ring.field_matrix_axi(px, py, Fj, order=min(self.order, 8), graded=self.graded)

    def B_sum(self, px, py, E, images, K, potential=False, tol=None):
        """(Bz, Br, psi) per unit mu0 at points, of the densities K ((Ne,) or (Ne, columns)): ``B(...) @ K`` and
        ``ring.psi_points_axi(...) @ K`` by the compiled parallel direct sum (``kernels.pointsum2d``), without
        the points x elements matrices. tol: with a tolerance and enough points, by clustering the points
        instead (``kernels.cluster2d``)."""
        if tol is not None and cluster2d.worth(np.size(px), len(E) * len(ring.axi_terms(images))):
            return cluster2d.axi_field(px, py, E, K, images=images, order=min(self.order, 8), graded=self.graded, psi=potential, tol=tol)
        return pointsum2d.axi_field(px, py, E, K, images=images, order=min(self.order, 8), graded=self.graded, psi=potential)

    def A_uniform(self, B1, B2, xc, yc):
        """A_theta of a uniform axial field B_z. A uniform B_r is not solenoidal in axisymmetry, so it is
        refused rather than dropped: for anything but a uniform axial field, pass ``aext``."""
        if np.any(np.asarray(B2) != 0.0):
            raise ValueError("a uniform radial field is not solenoidal in axisymmetry; use aext=")
        return 0.5 * B1 * yc

    def bem_pot(self, A, yc):
        return yc * A  # the iron's unknown is psi = r A_theta

    def check_mesh(self, E, images):
        """Sheets must lie at r >= 0. With a mirror about z = 0 the fundamental domain is z >= 0, and a band
        lying in the plane would be counted twice: a silent factor of two on its current and self inductance."""
        if np.any(E[:, [1, 3]] < 0.0):
            raise ValueError("axisymmetric sheets must lie at r >= 0 (y is the radius)")
        if len(ring.axi_terms(images)) == 1:
            return
        z = E[:, [0, 2]]
        if np.any(z < 0.0):
            raise ValueError("with a mirror about z = 0 every sheet must lie at z >= 0")
        if np.any(np.all(z == 0.0, axis=1)):
            raise ValueError("a sheet element lying in the mirror plane z = 0 would be counted twice; move it off the plane or drop the mirror")


_METRICS = {"cart": Cartesian, "axi": Axisymmetric}


class Sheet:
    """Straight sheet p1 -> p2 (m) with ``ne`` elements. ``grade`` in [0, 1) refines towards both edges.
    ``law``: sheet constitutive law (``rebco_ai.conductors.sheet``); ``group``: index of its parallel group.
    ``face``: +1 or -1, the orientation of the tape for laws that are not mirror symmetric in the field angle
    (a measured fit with a tilted ab peak, ``sheet.KcFromFit(fit, signed=True)``): the law receives the normal
    field component times ``face``. Two tapes that face each other have opposite ``face``. Turning a tape end
    for end (p1 and p2 swapped) does not change what it sees; turning it over does. Laws that take |Bt| and
    |Bn| (Fleiter, Kim, tables) do not notice."""

    def __init__(self, p1, p2, law, group, ne=40, grade=0.0, nodes=None, tag=None, face=1):
        self.p1 = np.asarray(p1, float)
        self.p2 = np.asarray(p2, float)
        # ``law``: a sheet law, or a conductor (``conductors.tape.Tape``), whose law the model computes with
        self.conductor, self.law, self.group, self.ne, self.grade, self.tag = law, law_of(law), int(group), int(ne), float(grade), tag
        if face not in (1, -1):
            raise ValueError("face must be +1 or -1")
        self.face = int(face)
        if nodes is None:
            s = np.linspace(-1.0, 1.0, self.ne + 1)
            u = (1.0 - self.grade) * s + self.grade * np.sin(0.5 * np.pi * s)
            nodes = 0.5 * (u + 1.0)
        self.s = np.asarray(nodes, float)  # node positions in [0, 1]
        self.ne = len(self.s) - 1


class Model2D:
    def __init__(self, sheets, groups, images=None, aperture=None, verbose=False, field_ops=True, aext=None, metric="cart", iron=None,
                 compress=None, source_only=False):  # fmt: skip
        """groups: list of dicts {circuit: int, weight: float} -> I_group = weight * I_circuit(t).
        images: ``kernels.log2d.Images`` (mirror symmetry); default none.
        iron: an ``em2d.iron.Iron`` (nonlinear FEM-BEM iron), which acts on the sheets through its reaction
        potential and field; it sees the sheet currents and the applied field (``Bext``, ``aext``).
        compress: None for dense matrices (up to roughly ten thousand unknowns: three (N, N) matrices in double
        and one in single precision), or a dict of H-matrix options (tol 1e-7, leaf 64, eta 1.5, kmax 96,
        sym True, threads ``linalg.threads.default_threads()`` (serial below ``linalg.hmat.PAR_MIN_ENTRIES``),
        far_dtype "float64"; {} for the defaults): M and the self-field operators are then held compressed and
        every Newton system is solved by GMRES with a preconditioner (``em2d.compressed``,
        ``_lin_solve_compressed``, settings in ``krylov_compressed``): pc "hlu", a hierarchical factorisation
        of the whole operator (the default from ``PC_HLU_FROM`` unknowns; pc_tol 1e-3, pc_leaf 128), or "near",
        a sparse LU of its near field (the default below). Slower than dense where dense fits.
        ``linear = "direct"`` and ``shielded_state`` are not available then.
        aperture: dict(x0, y0, R_ref, npts) for field harmonics (Cartesian only).
        field_ops: False builds no self-field operators (Kc is then evaluated without the self field).
        source_only: True for sheets that are only SOURCES with prescribed currents (a coil's field with or
        without iron, a field map, harmonics, field derivatives): no inductance matrix and no self-field operators
        are built, which in the axisymmetric metric were the whole of the set-up beyond the iron (0.97.0). The
        sheets need no conductor law (``Sheet(p1, p2, None, group)``). ``uniform_state(I)`` gives the state of
        uniform current density per sheet; ``iron_state``, ``field_at``, ``psi_at``, ``harmonics`` and
        ``field_derivatives`` work as on any model; everything that steps in time raises.
        aext: a ``kernels.tables.FieldTable2D`` (a source field from a table: its potential in the equations, its
        flux density in Kc(B)), or a
        callable (t, xc, yc) -> applied potential at the element centres (A_z, or A_theta in the
        axisymmetric metric, where the arguments read (t, z, r)), added to the uniform ``self.Bext``
        contribution. This is how an external coil set enters.
        metric: "cart" (per unit length, current along z), "axi" (revolved about x = z, with y = r), or an
        instance of ``Cartesian`` / ``Axisymmetric``; see ``Axisymmetric`` for what changes."""
        tw = time.time()
        images = log2d.NO_IMAGES if images is None else images
        self.sheets, self.groups, self.images, self.iron = sheets, groups, images, iron
        if isinstance(metric, str):
            if metric not in _METRICS:
                raise ValueError(f"metric must be 'cart' or 'axi', not {metric!r}")
            metric = _METRICS[metric]()
        self.metric = metric
        self.n_copies = len(images)
        if self.metric.axisym:
            ring.axi_terms(images)  # refuses a mirror in r
            if aperture is not None:
                raise ValueError("field harmonics have no meaning in axisymmetry; use bz_axis / field_at")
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
        self.face_e = np.array([getattr(sh, "face", 1) for sh in sheets], float)[self.esheet]  # the laws' sign of Bn
        self.Ne = len(self.h)
        self.xc = 0.5 * (self.E[:, 0] + self.E[:, 2])
        self.yc = 0.5 * (self.E[:, 1] + self.E[:, 3])
        self.metric.check_mesh(self.E, images)
        self.w = self.metric.weight(self.xc, self.yc)  # 1, or the circumference 2 pi r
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
        # circuits: I_group = Wgc I_circuit; circuit voltage V = Vu u + Llump dI/dt (see circuits)
        self.Wgc = np.zeros((ng, self.nc))
        self.Wgc[np.arange(ng), self.gc] = self.gw
        self.Vu = -(self.gell * self.gw)[None, :] * (self.gc[None, :] == np.arange(self.nc)[:, None])
        self.Llump = np.zeros((self.nc, self.nc))  # lumped circuit inductance (H): coil ends, leads, stray
        self.ell_e = self.gell[self.sheet_group][self.esheet]  # lumped length per element (1 unless set)
        self.ell_x = np.ones(self.N)  # ... and per unknown
        for k in range(ns):
            self.ell_x[self.node_x[k][1:]] = self.gell[self.sheet_group[k]]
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
        self.source_only = bool(source_only)
        self.post_tol = 1e-8  # tolerance of the clustered post-processing sums (field_at, psi_at, field maps); None: always direct
        if self.source_only:
            field_ops, compress = False, None
        self.compressed = compress is not None
        if self.source_only:
            self.M = None
        elif not self.compressed:
            P = self.metric.P(self.E, images)
            DP = np.asarray(self.Dx.T @ P)  # (N, Ne) = Dx^T P
            self.M = MU0 * np.asarray(self.Dx.T @ DP.T)  # Dx^T P Dx  (P symmetric)
            self.M = 0.5 * (self.M + self.M.T)
            del P, DP
        else:
            from . import compressed as _cmp

            self.M = _cmp.build_M(self, dict(compress), verbose)
        if field_ops and self.compressed:
            self.Bxo, self.Byo = _cmp.build_field(self, dict(compress), verbose)
        elif field_ops:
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
        self.pl_mask = np.zeros(self.Ne, bool)  # power-law elements (Newton step cap: ``_cap_ratio``)
        self.cut_rule = "share"  # or "carried", the 3D model's: ``_cap_ratio``
        for k, sh in enumerate(sheets):
            if _sheet.is_power_law(sh.law):
                self.pl_mask[self.esheet == k] = True
        self.aux = np.zeros(self.Ne)  # second per-element material parameter (e.g. stack Cu conductance)
        self.Bext = None  # callable t -> (Bx, By) uniform applied field; axisymmetric: (Bz, 0)
        self.aext = aext
        if getattr(aext, "metric", self.metric.name) != self.metric.name:
            # a field object says which plane it is of (0.122.54); until then a Cartesian table in an axisymmetric model,
            # or the reverse, was taken as it came: A_z read as A_theta
            raise ValueError(f"the applied field (aext) is of the metric {aext.metric!r} and the model of {self.metric.name!r}")
        # Newton systems: "krylov" = GMRES on the exact Jacobian, preconditioned by a single-precision inverse
        # that is kept until it has cost ``budget`` extra iterations; "direct" = a dense solve per iteration
        self.linear = "krylov"
        self.krylov = dict(eta=1e-6, eta_circuit=1e-10, m_max=40, k_ok=8, budget=50)
        # compressed path: Krylov basis by a memory budget (bytes), LU retired past ``refresh`` iterations or 1.6 x
        # those of a fresh one, absolute floor of the residual relative to the largest right-hand side of the run
        self.krylov_compressed = dict(basis_bytes=4e8, m_min=60, m_max=400, refresh=40, drift=1.6, dt_change=0.3, atol=1e-12,
                                      sheet_modes="auto", sheet_bytes=1.5e9, always=False)  # always: a new preconditioner for every system
        # the preconditioner of the compressed path: "hlu" (a hierarchical factorisation of the whole of M,
        # ``_hlu_preconditioner``) or "near" (held as None: the sparse LU of the near field, with the sheet currents' far
        # field where it fits). Not given: "hlu" from ``PC_HLU_FROM`` unknowns, "near" below (D31).
        self.pc = None if compress is None else compress.get("pc")
        if self.pc not in (None, "near", "hlu"):
            raise ValueError(f"compress['pc'] is 'near' or 'hlu' (default: 'hlu' from {PC_HLU_FROM} unknowns), not {self.pc!r}")
        if compress is not None and self.pc is None and self.N >= PC_HLU_FROM:
            self.pc = "hlu"
        self.pc = None if self.pc == "near" else self.pc
        self.pc_options = {} if compress is None else dict(tol=float(compress.get("pc_tol", 1e-3)), leaf=int(compress.get("pc_leaf", 128)))
        self._hodlr = self._Dxlu = None
        self._pc_threads = None if compress is None else compress.get("threads")  # pc="hlu" follows the H-matrices' setting (None: default_threads)
        self._Tsheet = None
        self._heat_prev = self._heat_last = None
        self._net_jump = False  # ``run_circuit``: the step after a breakpoint that is not an event
        self._rhs_scale = 0.0
        # the kept preconditioner of the compressed path with this model's rule (``linalg.precond``): the count of the
        # first CONVERGED solve as baseline, retired lazily, one that never converged is not factorised again
        self._kept = KeptPreconditioner(baseline="converged", when="lazy", on_fail="continue", retry_needs_good=True)
        self.jc_newton = True  # Kc(B(K)) in the Newton Jacobian; False: Kc lagged (the kappa_iters Picard loop)
        self.predictor_fractions = (1.0, 0.5, 0.25, 0.0)  # of the extrapolation, tried at the start of a step; () = all of it

        self.jc_field_dep = bool(field_ops) and any(_sheet.depends_on_field(self.law_of[k]) for k in self.law_elems)
        for lw in [] if self.source_only else self.law_of.values():
            # a raw fit with the self field on counts it twice, a corrected fit without it misses it (D26)
            _sheet.warn_self_field(lw, bool(field_ops))
        self.T = None  # optional temperature per element
        self.stats = dict(newton=0, linear_solves=0, gmres=0, factorisations=0, preconditioners=0, direct_solves=0,
                          poor_preconditioners=0, ill_conditioned=0, kc_jacobians=0, thermal_iterations=0, sparse_factorisations=0,
                          gmres_failures=0, hlu_factor_s=0.0)  # fmt: skip
        self._Cd = None if self.compressed else self.C.toarray()
        self._Dx2T = self.Dx.multiply(self.Dx).T.tocsr()  # (Dx^T diag(hd) Dx)_ii = (Dx2T hd)_i
        self._Mdiag = None if self.source_only else (self.M.near.diagonal() if self.compressed else np.diag(self.M).copy())  # the diagonal is always "near"
        self._self_field = None  # (x, bx, by) of the last evaluation
        # dense path: P = (single-precision inverse of the scaled Newton matrix it was built from, dr, dc), kept
        # until it has cost ``krylov["budget"]`` iterations more than when new; no rule on the step
        self._kept_dense = KeptPreconditioner(refresh=0.0, drift=0.0, key_change=np.inf, baseline="converged", base_floor=0,
                                              when="lazy", waste_rule=True, for_good=False, on_fail="retry", trust=8)  # fmt: skip
        self._skip, self._backoff = 0, 1
        self._iron_G = None  # (U, DU, WD, DU @ WD): the iron's low-rank Jacobian term, kept per linearization
        # what a run adds to its report beyond numbers: a map of |B| with field lines at up to ``frames`` records
        self.report_options = dict(field_map=True, frames=12, field_map_bounds=None)
        if iron is not None:
            iron.attach(self)
        if not self.source_only:  # sheets that are only sources need no law, and have no Kc
            self.update_kc(np.zeros(self.N), 0.0)
        self.setup_s = time.time() - tw
        if verbose:
            print(f"Model2D: {ns} sheets, {self.Ne} elements, {self.N} unknowns, {ng} groups, setup {self.setup_s:.1f} s")

    # ------------------------------------------------------------------------------------------- fields
    def K(self, x):
        return self.Dx @ x

    def Aext_int(self, t):
        """Weighted element integrals of the applied potential: hw * A, with A = Bx y - By x (Cartesian) or
        B_z r / 2 (axisymmetric), plus the ``aext`` hook."""
        if self.Bext is None and self.aext is None:
            return np.zeros(self.Ne)
        A = np.zeros(self.Ne)
        if self.Bext is not None:
            B1, B2 = self.Bext(t)
            A = A + self.metric.A_uniform(B1, B2, self.xc, self.yc)
        if self.aext is not None:
            A = A + np.asarray(self.aext(t, self.xc, self.yc), float)
        return self.hw * A

    def _iron_applied(self, t):
        """The applied potential at the iron's collocation points, in the iron's own unknown (A_z, or
        psi = r A_theta). Without it the iron would respond to the sheet currents only."""
        if self.iron is None or (self.Bext is None and self.aext is None):
            return None
        px, py = self.iron.xm[:, 0], self.iron.xm[:, 1]
        A = np.zeros(len(px))
        if self.Bext is not None:
            B1, B2 = self.Bext(t)
            A = A + self.metric.A_uniform(B1, B2, px, py)
        if self.aext is not None:
            A = A + np.asarray(self.aext(t, px, py), float)
        return self.metric.bem_pot(A, py)

    def iron_state(self, x, t=0.0, warm=None):
        """The iron's magnetostatic state for the sheet currents x and the applied field at time t. The iron
        has no memory, so this can be evaluated for any recorded x."""
        return self.iron.solve(self.Dx @ x, warm=warm, A_ext_coll=self._iron_applied(t), magnet=self.iron.magnet_factor(t))

    def fields(self, x, t, iron_state=None):
        """(Bx, By) at the element centres, (Bz, Br) in the axisymmetric metric: self field (average of both
        sides of the sheet) + the iron's reaction field (at ``iron_state``, default the state of the last
        accepted step) + uniform applied field + the field of ``aext`` where it has one (``aext.B(t, x, y)``:
        a ``kernels.tables.FieldTable2D``, 0.57.0). The field of an ``aext`` given as a plain function is NOT
        included: a model driven through it with a field-dependent Kc sees only its self field in Kc (as in the
        research code)."""
        c = self._self_field
        if c is not None and np.array_equal(c[0], x):  # the residual and the Kc Jacobian ask at the same x
            bx, by = c[1], c[2]
        else:
            K = self.Dx @ x
            bx = self.Bxo @ K
            by = self.Byo @ K
            self._self_field = (x.copy(), bx, by)
        bx, by = bx.copy(), by.copy()  # never hand out the cached arrays
        if self.iron is not None:
            st = iron_state if iron_state is not None else self.iron.state
            if st is not None:
                bxi, byi = self.iron.B_sheets(st)
                bx += bxi
                by += byi
        if self.Bext is not None:
            Bx, By = self.Bext(t)
            bx += Bx
            by += By
        if self.aext is not None and hasattr(self.aext, "B"):
            Bx, By = self.aext.B(t, self.xc, self.yc)
            bx += Bx
            by += By
        return bx, by

    def update_kc(self, x, t, iron_state=None):
        bx, by = self.fields(x, t, iron_state)
        Bt = bx * self.t[:, 0] + by * self.t[:, 1]
        Bn = (bx * self.n[:, 0] + by * self.n[:, 1]) * self.face_e
        kc_old = self.kc.copy()
        for key, el in self.law_elems.items():
            law = self.law_of[key]
            T = None if self.T is None else self.T[el]
            self.kc[el] = law.kc(Bt[el], Bn[el], T)
            if hasattr(law, "aux"):
                self.aux[el] = law.aux(Bt[el], Bn[el], T)
        return np.max(np.abs(self.kc - kc_old) / np.abs(kc_old))

    def _cap_ratio(self, dK, dE, K=None):
        """The largest change of a power-law element's SUPERCONDUCTOR current in a Newton update dK, in units of
        its Kc; the update is cut so that this is at most 2.

        The cut protects the power law: an element taken far beyond Kc has a field that is too large by many
        decades, and comes back in about n ln(K / Kc) iterations. On a law with a conductance g in parallel
        (``PowerLawCu``, ``Stabilised``) the update divides: with dE/dK the law's slope at the state the update
        starts from, the share g dE/dK goes into the conductor in parallel and 1 - g dE/dK into the
        superconductor. Only the second is measured. Until 0.119.2 the whole of dK was: a quenched tape, whose
        copper rightly carries thousands of Kc, then advanced by 2 Kc per iteration. Without a parallel
        conductance the share is 1 and nothing has changed.

        ``self.cut_rule``: "share" (this rule, the default here) or "carried" (the rule ``Model3D`` has had since
        0.37.0: the update against max(Kc, the current carried), without the elements whose Kc is below 1e-3 of the
        largest). Two rules for one problem, written at different times (ALGORITHMS dup. 5). Measured against each
        other in 0.122.10 on the 25 quench tests of both models, each model with each rule: the Newton iterations
        are the same in every test, to the last one (the case of this rule's own test: 77 in 36 steps either way;
        the normal zone along a tape in 3D: 159 in 159). Both let a quenched tape go; the tests do not tell them
        apart, so neither model's default was changed. This one needs no threshold and follows from the law;
        which of the two is kept is decided on a quench of production size. K: the currents of the iterate."""
        m = self.pl_mask
        if not m.any():
            return 0.0
        g = np.zeros(self.Ne)
        for key, el in self.law_elems.items():
            law = self.law_of[key]
            g[el] = _sheet.parallel_conductance(law, self.aux[el])
        if self.cut_rule == "carried" and K is not None:  # ``Model3D``'s rule (its ``_update_size`` has the text)
            par = g > 0.0
            scale = np.where(par, np.maximum(self.kc, np.abs(K)), self.kc)
            mm = m & ~(par & (self.kc < 1e-3 * float(self.kc[m].max())))
            return np.max((np.abs(dK) / scale)[mm], initial=0.0)
        share = np.ones(self.Ne)
        par = g > 0.0
        share[par] = np.clip(1.0 - g[par] * dE[par], 0.0, 1.0)
        return np.max((np.abs(dK) * share)[m] / self.kc[m], initial=0.0)

    def Efield(self, K):
        E = np.empty(self.Ne)
        dE = np.empty(self.Ne)
        for key, el in self.law_elems.items():
            law = self.law_of[key]
            E[el], dE[el] = law.E(K[el], self.kc[el], self.aux[el] if hasattr(law, "aux") else None)
        return E, dE

    # ------------------------------------------------------------------------------------------- one step
    def residual(self, x, x_old, dt, t, t_old, Ar_old=None, iron_state=None, Aext_old=None):
        K = self.Dx @ x
        E, dE = self.Efield(K)
        v = self.hw * E + (self.Aext_int(t) - (self.Aext_int(t_old) if Aext_old is None else Aext_old)) / dt
        if self.iron is not None:
            v += (self.iron.Ar_sheets(iron_state) - (0.0 if Ar_old is None else Ar_old)) / dt
        return self.M @ (x - x_old) / dt + self.Dx.T @ v, dE

    def _start(self, fres, make, have_last):
        """Where a Newton iteration starts: ``make(theta)`` is the state at the fraction theta of the
        extrapolation from the last state, ``fres(state)`` its residual (a tuple whose first entry is the
        field residual). The fractions ``predictor_fractions`` are tried in order while the residual falls,
        and the best is returned with its residual. The full extrapolation pushes the elements at a moving
        front above Kc, where E ~ (K / Kc)^n is far too large and Newton comes back by a factor 1/e in the
        residual per iteration only (docs/dev/PROFILE_2D.md, "Newton iterations per step"). Each trial costs
        a residual (a product with M, and a yoke solve where there is a yoke)."""
        fr = self.predictor_fractions if have_last else ()
        if not len(fr):
            st = make(1.0)
            return st, fres(st), True
        best = None
        for k, th in enumerate(fr):
            st = make(th)
            rs = fres(st)
            f = float(np.linalg.norm(rs[0]))
            if best is not None and not f < best[0]:
                return best[1], best[2], False  # the residual rises again: Kc is that of this last trial
            best = (f, st, rs)
            if k == len(fr) - 1:
                return st, rs, True

    def step(self, x_old, t_old, t, I_groups, kappa_iters=3, kappa_tol=1e-4, tol=1e-8, maxit=60, x_guess=None, u0=None, Ar_old=None,
             Aext_old=None, x_last=None):  # fmt: skip
        """Implicit Euler step t_old -> t with group currents I_groups(t); returns x, u, info.
        (A BDF2 step is this step from a combination of the last two states over a shortened interval, see
        ``linalg.stepctl.bdf2_as_euler``: then x_old, Ar_old and Aext_old, the applied potential's ``Aext_int`` in place of its value
        at t_old, are those combinations.)
        Newton with a backtracking line search on the residual norm (``_newton``, the loop that ``step_net``
        runs with a network's rows as a border); the start value satisfies the group
        currents exactly (current increments added as uniform K), so every Newton update keeps them.
        With iron: Ar_old is its reaction potential on the sheets at t_old (``iron.Ar_sheets``); the iron is
        solved at every residual evaluation and its linearization enters the Jacobian; info["iron"] is its
        state at the solution.
        Where Kc(B) is not in the Jacobian (``jc_newton`` off) the step is solved up to ``kappa_iters`` times,
        Kc updated in between, until it moves by less than ``kappa_tol``.
        x_guess: an extrapolated state; x_last: the last accepted state. With both, the iteration starts
        between them where the residual is smallest (``_start``); with x_guess alone, at x_guess."""
        self._no_source_only("step")
        scale = max(np.max(np.abs(I_groups)) if len(I_groups) else 0.0, float(np.max(self.kc * self.h)), 1e-3)
        x, u, _, _, info = self._newton(x_old, t_old, t, None, I_groups, None, None, None, scale, x_guess, u0, x_last, None, tol, maxit, Ar_old, Aext_old, kappa_iters, kappa_tol)
        del info["r3"]
        return x, u, info

    def _newton(self, x_old, t_old, t, net, I, I_old, z, z_old, scale, x_guess, u0, x_last, I_last, tol, maxit, Ar_old, Aext_old, passes, kappa_tol):
        """THE Newton loop of the model (ALGORITHMS dup. 4; one loop since 0.122.46, where ``step`` and ``step_net``
        each had their own): field equations and group voltages, and with ``net`` the circuit network's rows as
        a border (the free circuits' currents and the network's unknowns z are then unknowns too).

        net None: ``I`` holds the GROUP currents, which are prescribed. Otherwise ``I`` (nc,) holds the circuit
        currents, the free ones at their start value. Returns x, u, I, z, info (newton, ok, r3, iron).

        What differs between the two uses, and why it is an argument and not made one:
        - **The line search stays out while the circuit's constraints are open** (``lin_open``): it watches the
          field equations only, and a step that closes a constraint raises the field residual on purpose.
          Without a network the start value satisfies the group currents exactly and every update keeps them, so
          the search is always on.
        - **Passes over Kc** (``passes``): where Kc(B) is not in the Jacobian, ``step`` solves the step again
          with Kc updated until it moves by less than ``kappa_tol``; ``run_circuit`` lets Kc lag by a step
          instead (one pass), because every pass with a network costs the bordered solves again.
        - **The scale of the convergence test** is the caller's: the group currents, or the circuit currents
          and z, each with the sheets' largest critical current."""
        dt = t - t_old
        Dx, N, ng = self.Dx, self.N, self.ng
        bordered = net is not None
        u = np.zeros(ng) if u0 is None else u0.copy()
        jcn = self.jc_newton and self.jc_field_dep
        none = np.zeros(0)
        if bordered:
            fc = list(net.free)
            nfc = len(fc)
            A0 = np.zeros((ng, nfc + int(net.nz)))
            A0[:, :nfc] = -self.Wgc[:, fc]
        else:
            z = z_old = none

        iron_state = None

        def res(xx, uu, II, zz):
            st = self.iron_state(xx, t, warm=iron_state) if self.iron is not None else None
            if jcn:  # Kc consistent with the current iterate
                self.update_kc(xx, t, st)
            a, dE = self.residual(xx, x_old, dt, t, t_old, Ar_old, st, Aext_old)
            if not bordered:
                return a + self.C.T @ uu, self.C @ xx - II, none, None, dE, st
            r3, jV, jI, jz = net.rows(t, dt, self.circuit_voltage(uu, II, I_old, dt), II, zz, z_old)
            return a + self.C.T @ uu, self.C @ xx - self.Wgc @ II, r3, (jV, jI, jz), dE, st

        xg = x_old if x_guess is None else x_guess
        have_last = x_guess is not None and x_last is not None and bool(np.any(x_guess != x_last))
        I_full = I
        groups = (lambda II: self.Wgc @ II) if bordered else (lambda II: II)

        def make(th):  # the fraction th of the extrapolation, of the field and of the free currents alike
            if not have_last or th == 1.0:
                return self._project_currents(xg.copy(), groups(I_full)), I_full
            Ith = I_full
            if bordered:
                Ith = I_full.copy()
                if I_last is not None:
                    Ith[fc] = (np.asarray(I_last, float) + th * (I_full - I_last))[fc]
            return self._project_currents(x_last + th * (xg - x_last), groups(Ith)), Ith

        (x, I), first, current = self._start(lambda s_: res(s_[0], u, s_[1], z), make, have_last)
        if jcn and not current:
            self.update_kc(x, t, first[5])
        nN = 0
        ok = True
        for _kit in range(1 if jcn else max(1, passes)):
            r1, r2, r3, J3, dE, iron_state = res(x, u, I, z) if first is None else first
            first = None
            f0 = np.linalg.norm(r1)
            if bordered:
                # The linear constraints (group currents, circuit rows) are "open" until a full Newton step has closed
                # them; while they are, the step is taken as it is and the line search, which watches the field
                # equations only, stays out. Closed means to the accuracy of the linear solver.
                slack = 10.0 * min(self.krylov["eta"], self.krylov["eta_circuit"]) if self.linear == "krylov" else 0.0
                thr2 = max(1e-9, slack) * scale
                # A circuit row is in ITS unit (volts for a loop, whatever the network's element writes), so "closed" is
                # measured by what the row's residual means in current: below 1e-9 of the current scale through the row's
                # own slope, or at the linear solver's accuracy on the residual the step started from. Until 0.122.38 the
                # threshold was 1e-9 * scale, amperes compared with volts: with a loop of nano-ohms the rows counted as
                # closed while the current was still 1e-6 of its scale away, the search then judged the step on a field
                # residual at round-off (1e-23) and cut it at random, and a step failed or not by the last bit.
                thr3 = max(slack, 1e-12) * np.max(np.abs(r3), initial=0.0)
            for _it in range(maxit):
                UW = self.iron.linearization(iron_state) if self.iron is not None else None
                R = self._kc_jacobian(x, t, dE, iron_state) if jcn else None
                ext = None
                if bordered:
                    jV, jI, jz = J3
                    ext = (A0, jV @ self.Vu, np.hstack([jI[:, fc] + jV @ self.Llump[:, fc] / dt, jz]))
                d = self._lin_solve(dt, dE, -np.concatenate([r1, r2, r3]), R, ext, UW=UW)
                dx, du = d[:N], d[N : N + ng]
                dI, dz = none, none
                small = np.max(np.abs(dx))
                if bordered:
                    dI = np.zeros(self.nc)
                    dI[fc] = d[N + ng : N + ng + nfc]
                    dz = d[N + ng + nfc :]
                    small = max(small, np.max(np.abs(dI), initial=0.0), np.max(np.abs(dz), initial=0.0))
                if small < tol * scale:  # converged: take the (tiny) full step
                    x, u, z = x + dx, u + du, z + dz
                    I = I + dI if bordered else I
                    nN += 1
                    r1, r2, r3, J3, dE, iron_state = res(x, u, I, z)
                    break
                ratio = self._cap_ratio(Dx @ dx, dE, Dx @ x)
                lam = 1.0 if ratio < 2.0 else 2.0 / ratio
                lin_open = False
                if bordered:
                    row = 1e-9 * scale * np.max(np.abs(ext[2]), axis=1, initial=0.0)  # the row's residual for 1e-9 of the current scale
                    lin_open = np.max(np.abs(r2), initial=0.0) > thr2 or bool(np.any(np.abs(r3) > np.maximum(thr3, row)))

                def trial(lam):
                    xt, ut, It, zt = x + lam * dx, u + lam * du, (I + lam * dI if bordered else I), z + lam * dz  # noqa: B023
                    return xt, ut, It, zt, *res(xt, ut, It, zt)

                # sufficient decrease of the field residual; after 12 lengths the last one is taken whatever it gives.
                # The search stays out while the circuit's constraints are open
                lam, (x, u, I, z, r1, r2, r3, J3, dE, iron_state), _ = backtrack(trial, lambda lam, v: lin_open or np.linalg.norm(v[4]) <= (1.0 - 1e-4 * lam) * f0, lam, 12)  # noqa: B023
                f0 = np.linalg.norm(r1)
                nN += 1
            else:
                ok = False
            if passes <= 1 or jcn:
                break
            ch = self.update_kc(x, t, iron_state)
            if ch < kappa_tol:
                break
        # the iron's own Newton did not converge, or the state is not finite: the step is redone shorter
        ok = ok and bool(np.all(np.isfinite(x))) and (iron_state is None or iron_state["converged"])
        self.stats["newton"] += nN
        return x, u, I, z, dict(newton=nN, ok=ok, r3=float(np.max(np.abs(r3), initial=0.0)), iron=iron_state)

    # ------------------------------------------------------------------------- steps with free circuits
    def circuit_voltage(self, u, I, I_old, dt):
        """Terminal voltage (V) of every circuit, V_c = -sum_g ell_g w_g u_g + Llump (I - I_old) / dt.
        V_c I_c is the power into the field model."""
        return self.Vu @ u + self.Llump @ (np.asarray(I, float) - I_old) / dt

    def step_net(self, x_old, t_old, t, I_presc, net, I_old, z_old, x_guess=None, u0=None, I_guess=None,
                 z_guess=None, tol=1e-8, maxit=60, Ar_old=None, Aext_old=None, x_last=None, I_last=None, kappa_iters=1, kappa_tol=1e-4):  # fmt: skip
        """Implicit Euler step t_old -> t with a circuit network (``circuits``) closing the circuits in
        ``net.free``; the others carry ``I_presc`` (nc,), whose entries for the free circuits are ignored.
        ``net.nz`` extra network unknowns z; ``net.rows(t, dt, V, I, z, z_old)`` -> r (len(free) + nz,),
        dr/dV (., nc), dr/dI (., nc), dr/dz (., nz), which may be nonlinear (diodes). V are the circuit
        voltages (``circuit_voltage``). I_old (nc,), z_old (nz,): the values at t_old.

        One Newton system for the field, the group voltages, the free currents and z (``_newton``, the loop of
        ``step`` with the network's rows as its border). Kc(B) is in the Jacobian
        when ``jc_newton`` is set; otherwise Kc stays at its last ``update_kc`` (kappa_iters = 1: no fixed-point
        loop, ``run_circuit`` lets Kc lag by a step; more passes are ``step``'s rule, an option here).
        Returns x, u, I (nc,), z, V (nc,), info."""
        self._no_source_only("step_net")
        fc = list(net.free)
        nz = int(net.nz)
        I_old = np.asarray(I_old, float)
        I = np.array(I_presc, float)
        I[fc] = (I_old if I_guess is None else np.asarray(I_guess, float))[fc]
        if not np.all(np.isfinite(I)):
            raise ValueError("I_presc must be finite for every circuit that the network does not close")
        z_old = np.asarray(z_old, float).reshape(nz)
        z = np.array(z_old if z_guess is None else z_guess, float).reshape(nz)
        scale = max(np.max(np.abs(I), initial=0.0), np.max(np.abs(z), initial=0.0), float(np.max(self.kc * self.h)), 1e-3)
        x, u, I, z, info = self._newton(x_old, t_old, t, net, I, I_old, z, z_old, scale, x_guess, u0, x_last, I_last, tol, maxit, Ar_old, Aext_old, kappa_iters, kappa_tol)
        return x, u, I, z, self.circuit_voltage(u, I, I_old, t - t_old), info

    def step_circ(self, x_old, t_old, t, I_presc, free, I_old, x_guess=None, u0=None, I_guess=None, tol=1e-8, maxit=60, Ar_old=None):
        """``step_net`` for independent circuit rows: free = {c: (alpha, beta, gamma)} with
        alpha V_c + beta I_c + gamma = 0 (``circuit.Diagonal``). Returns x, u, I, V, info."""
        self._no_source_only("step_circ")
        from ..circuits import Diagonal

        x, u, I, _, V, info = self.step_net(x_old, t_old, t, I_presc, Diagonal(free, self.nc), I_old, np.zeros(0), x_guess=x_guess,
                                            u0=u0, I_guess=I_guess, tol=tol, maxit=maxit, Ar_old=Ar_old)  # fmt: skip
        return x, u, I, V, info

    def network_heat(self, net, t, I, z):
        """Element powers (W/m, or W in axisymmetry: the units of hw E K) of the Joule heat that a circuit
        network deposits in the conductor: ``net.heat(t, I, z)`` (W per circuit, one copy), spread uniformly
        over the surface of the circuit's sheets, sum_e p_e ell_e = the circuit's heat. None if the network
        has no ``heat`` or deposits nothing."""
        Pc = net.heat(t, I, z) if hasattr(net, "heat") else None
        if Pc is None:
            return None
        Pc = np.asarray(Pc, float)
        if Pc.shape != (self.nc,):
            raise ValueError(f"net.heat must return one power per circuit ({self.nc}), got the shape {Pc.shape}")
        ec = self.gc[self.sheet_group][self.esheet]
        area = np.bincount(ec, weights=self.hw * self.ell_e, minlength=self.nc)  # per circuit: surface (per unit depth) x length
        if np.any((area <= 0.0) & (Pc != 0.0)):
            raise ValueError("the network deposits heat in a circuit that has no sheets")
        return self.hw * (Pc / np.where(area > 0.0, area, 1.0))[ec]

    def circuit_temperatures(self, T=None):
        """Mean conductor temperature of every circuit (nc,), weighted with the sheets' surface; nan for a
        circuit without sheets. T: element temperatures (default ``self.T``)."""
        T = self.T if T is None else T
        ec = self.gc[self.sheet_group][self.esheet]
        w = self.hw * self.ell_e
        area = np.bincount(ec, weights=w, minlength=self.nc)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.bincount(ec, weights=w * T, minlength=self.nc) / area

    def _set_temperature(self, T):
        """Element temperatures for the sheet laws, and through them for a network whose elements follow the
        conductor's temperature (``net.set_temperature``: the contacts of a ``TurnLadder`` with R(T))."""
        self.T = T
        net = getattr(self, "_net", None)
        if net is not None and hasattr(net, "set_temperature"):
            net.set_temperature(self.circuit_temperatures(T))

    def _coupled(self, th, do_step, x, t, t1, heat=None, trapezoid=False):
        """An electromagnetic step with the thermal fixed point of ``quench.sheets2d``: do_step() is the step
        (its result's first entry the new x, its last the info). heat(result): further element powers from
        the step's result (a network's Joule heat), or None. trapezoid: the heat of the step is the mean of
        the powers at its two ends (``_heat_prev`` holds those of the last accepted state) instead of the
        power at its end: the source that belongs to a second-order step. Returns the step's result and
        whether the temperatures moved acceptably."""
        dt = t1 - t
        moved = [0.0]

        def one_pass(Ts):
            self._set_temperature(Ts)
            self.update_kc(x, t)  # Kc and the copper's conductance at the predicted temperatures
            res = do_step()
            if not res[-1]["ok"]:
                return res, None
            K = self.Dx @ res[0]
            E, _ = self.Efield(K)
            p_new = self.hw * E * K
            p_net = heat(res) if heat is not None else None
            self._heat_last = (p_new, p_net)
            if trapezoid and self._heat_prev is not None:
                p0, n0 = self._heat_prev
                p_new = 0.5 * (p0 + p_new)
                if (p_net is not None or n0 is not None) and not self._net_jump:
                    # not on the step after a breakpoint at which the network may have jumped (``run_circuit``): its
                    # heat is then taken at the step's end, as its loss book is (0.122.47, 0.122.48)
                    p_net = 0.5 * ((0.0 if n0 is None else n0) + (0.0 if p_net is None else p_net))
            Tn, moved[0] = th.try_step(t, dt, p_new + (0.0 if p_net is None else p_net), p_net)
            return res, Tn

        res, _, passes, state = alternate(th.predict(dt), one_pass, lambda Tn, Ts: float(np.max(np.abs(Tn - Ts))) < th.couple_tol, th.couple_it)
        self.stats["thermal_iterations"] += passes - (state == "failed")  # a pass whose field step failed was never counted
        if state == "failed":
            return res, False
        if state == "not agreed":  # accepted as it is, and counted (0.122.26: the 3D model counted them, this one did not)
            self.stats["thermal_unconverged"] = self.stats.get("thermal_unconverged", 0) + 1
        return res, moved[0] <= 2.0 * th.dT_max

    def _thermal_reject(self, th, x, t):
        self._set_temperature(th.T_elem.copy())
        self.update_kc(x, t)

    def _kc_jacobian(self, x, t, dE, iron_state=None):
        """Element-space term of the Jacobian from Kc(B(K)): R = diag(h dE/dkc) dkc/dB . dB/dK (self field; the
        iron's and the applied field are not differentiated). E depends on K/kc only: dE/dkc = -(K/kc) dE/dK.
        Returns (cx, cy) with R = diag(cx) Bxo + diag(cy) Byo; the dense R is never formed."""
        bx, by = self.fields(x, t, iron_state)
        Bt = bx * self.t[:, 0] + by * self.t[:, 1]
        Bn = (bx * self.n[:, 0] + by * self.n[:, 1]) * self.face_e  # as the laws see it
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
        dkn = dkn * self.face_e  # d/d(the field's own normal component)
        cx = w * (dkt * self.t[:, 0] + dkn * self.n[:, 0])
        cy = w * (dkt * self.t[:, 1] + dkn * self.n[:, 1])
        self.stats["kc_jacobians"] += 1
        return cx, cy

    def _scaling(self, dt, hd, ext=None):
        """Scaling (dr, dc) of the Newton matrix, rows and columns. On the field part it is symmetric (dr = dc):
        unit diagonal on the stream-function rows, largest entry 1 on the group rows. The matrix mixes M/dt with
        power-law tangents many decades larger; unscaled, LAPACK reports rcond ~1e-17. Scaled, the condition
        number is ~1e3 at a converged state.
        With a circuit border (``ext``) the extra rows (volts) and columns (amperes) are equilibrated
        separately, by a few Ruiz sweeps over the border blocks."""
        N, ng = self.N, self.ng
        nq = 0 if ext is None else ext[0].shape[1]
        d = np.empty(N + ng + nq)
        d[:N] = 1.0 / np.sqrt(self._Mdiag / dt + self._Dx2T @ hd)
        if self._Cd is not None:
            d[N : N + ng] = 1.0 / np.max(self._Cd * d[None, :N], axis=1)
        else:  # compressed: no dense group matrix
            d[N : N + ng] = 1.0 / (self.C @ sp.diags(d[:N])).max(axis=1).toarray().ravel()
        if not nq:
            return d, d
        dg = d[N : N + ng]
        top = np.abs(dg[:, None] * ext[0])  # group rows x extra columns
        low = np.abs(ext[1] * dg[None, :])  # extra rows x group columns
        D = np.abs(ext[2])
        cq, rq = np.ones(nq), np.ones(nq)
        for _ in range(4):
            cm = np.maximum((top * cq[None, :]).max(axis=0, initial=0.0), (rq[:, None] * D * cq[None, :]).max(axis=0, initial=0.0))
            cq /= np.sqrt(np.where(cm > 0.0, cm, 1.0))
            rm = np.maximum((rq[:, None] * low).max(axis=1, initial=0.0), (rq[:, None] * D * cq[None, :]).max(axis=1, initial=0.0))
            rq /= np.sqrt(np.where(rm > 0.0, rm, 1.0))
        dr, dc = d, d.copy()
        dr[N + ng :], dc[N + ng :] = rq, cq
        return dr, dc

    def _iron_term(self, UW):
        """(DU, WD, DU @ WD) of the iron's Jacobian term Dx^T U W Dx, kept while the linearization is the same."""
        c = self._iron_G
        if c is None or c[0] is not UW[0]:
            DU = np.asarray(self.DxT @ UW[0])
            WD = np.asarray(self.Dx.T @ UW[1].T).T
            c = self._iron_G = (UW[0], DU, WD, None if self.compressed else DU @ WD)  # (N, N): only where N^2 fits
        return c[1], c[2], c[3]

    def _newton_matrix(self, dt, hd, R, dr, dc, dtype, ext=None, G=None):
        """Dense dr [J C^T 0; C 0 A0; 0 B1 D] dc in the given precision; (A0, B1, D) = ``ext``, the circuit
        border, absent for prescribed currents; G: the iron's term Dx^T U W Dx (added to J as G / dt)."""
        N, ng = self.N, self.ng
        nf = N + ng
        n = nf + (0 if ext is None else ext[0].shape[1])
        d = dr[:nf]
        A = np.empty((n, n), dtype)
        if R is None:
            z1, z2 = np.zeros(1), np.zeros((1, 1))
            newton_matrix(A, self.M, 1.0 / dt, hd, d, self.Dx.indptr, self.Dx.indices, self.Dx.data, False, z1, z1, z2, z2, z1, z1)
        else:
            newton_matrix(A, self.M, 1.0 / dt, hd, d, self.Dx.indptr, self.Dx.indices, self.Dx.data, True, R[0], R[1],
                          self.Bxo, self.Byo, np.empty(self.Ne), np.empty(N))  # fmt: skip
        if G is not None:
            A[:N, :N] += (d[:N, None] / dt) * G * d[None, :N]
        cs = d[N:, None] * self._Cd * d[None, :N]
        A[N:nf, :N] = cs
        A[:N, N:nf] = cs.T
        A[N:nf, N:nf] = 0.0
        if n > nf:
            A[:N, nf:] = 0.0
            A[nf:, :N] = 0.0
            A[N:nf, nf:] = d[N:, None] * ext[0] * dc[None, nf:]
            A[nf:, N:nf] = dr[nf:, None] * ext[1] * d[None, N:]
            A[nf:, nf:] = dr[nf:, None] * ext[2] * dc[None, nf:]
        return A

    def _lin_solve(self, dt, dE, rhs, R=None, ext=None, UW=None):
        """Newton system [J C^T; C 0] d = rhs, J = M/dt + Dx^T diag(h dE) Dx (+ the Kc(B) term, R = (cx, cy);
        + the iron's Dx^T U W Dx / dt, UW = its linearization, of rank = number of interface edges).
        ``ext`` = (A0, B1, D) borders it with the free circuit currents and network unknowns q:
        [J C^T 0; C 0 A0; 0 B1 D] [dx; du; dq] = rhs (``step_net``).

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
        With a circuit border the tolerance is ``eta_circuit`` (1e-10) instead: the circuit rows are linear
        constraints that a Newton step must CLOSE, and with contact resistances of micro-ohms a row left open
        at 1e-6 of the residual is a current error above Newton's tolerance. Measured on a no-insulation
        pancake: at 1e-6 Newton stalls (60 iterations, steps rejected), at 1e-8 and below it takes the direct
        solve's 3.7 iterations per step.
        ``linear == "direct"``: every system by a dense double-precision solve, as in the research code.
        A model built with ``compress=`` has no dense matrices: ``_lin_solve_compressed``."""
        hd = self.hw * dE
        st, kr = self.stats, self.krylov
        eta = kr["eta"] if ext is None else min(kr["eta"], kr["eta_circuit"])
        st["linear_solves"] += 1
        DU, WD, G = self._iron_term(UW) if UW is not None else (None, None, None)

        def direct():
            dr, dc = self._scaling(dt, hd, ext)
            A = self._newton_matrix(dt, hd, R, dr, dc, np.float64, ext, G)
            st["factorisations"] += 1
            st["direct_solves"] += 1
            # LAPACK's warning of a matrix singular to working precision is counted, not printed: it happens at
            # Newton iterates far above Kc, and what protects the result is Newton's own convergence test.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", sla.LinAlgWarning)
                try:
                    y = dc * sla.solve(A, dr * rhs, assume_a="gen", check_finite=False, overwrite_a=True)
                except (sla.LinAlgError, ValueError):  # singular or not finite: the step is rejected upstream
                    y = np.full(len(rhs), np.nan)
            st["ill_conditioned"] += any(issubclass(w.category, sla.LinAlgWarning) for w in caught)
            return y

        if self.linear == "direct":
            if self.compressed:
                raise ValueError("linear = 'direct' needs the dense matrices; a model built with compress= has none")
            return direct()
        if self.linear != "krylov":
            raise ValueError(f"Model2D.linear must be 'krylov' or 'direct', not {self.linear!r}")
        if not np.isfinite(hd.sum()):
            return np.full(len(rhs), np.nan)
        if self.compressed:
            return self._lin_solve_compressed(dt, hd, rhs, R, ext, DU, WD, eta)
        if self._skip > 0:
            self._skip -= 1
            return direct()

        def build():
            dr, dc = self._scaling(dt, hd, ext)
            A = self._newton_matrix(dt, hd, R, dr, dc, np.float32, ext, G)
            st["factorisations"] += 1
            st["preconditioners"] += 1
            with warnings.catch_warnings():  # LAPACK's own verdict (condition number above ~1e7) counts as failure
                warnings.simplefilter("error", sla.LinAlgWarning)
                try:
                    P = (sla.inv(A, check_finite=False, overwrite_a=True), dr, dc)
                except (sla.LinAlgError, sla.LinAlgWarning, ValueError):
                    P = None
            return P, float(kr["budget"]), 1.0  # the rule's unit is one iteration: kept until it has cost ``budget``

        jac = self._jacobian(dt, hd, R, ext, DU, WD)

        def run(P, x0):
            if P is None:
                return None, 0, False
            inv, dr, dc = P
            y, its, ok, _ = fgmres(lambda v: dr * jac(dc * v), lambda v: inv @ v.astype(np.float32), dr * rhs, eta, kr["m_max"])
            st["gmres"] += its
            return dc * y, its, ok

        kept = self._kept_dense
        kept.trust, kept.always = kr["k_ok"], kr["budget"] <= 0
        if kept.P is not None:
            kept.cost = float(kr["budget"])
        resized = kept.P is not None and kept.P[0].shape[0] != len(rhs)  # the network changed its unknowns
        y, _, ok = kept.solve(1.0, build, run, kr["m_max"], force=resized)
        if ok:
            if kept.used == 1:  # a new inverse was accepted
                self._backoff = 1
            return y
        # the new inverse was not trusted: this system directly, and the next ``_backoff`` ones as well
        self._skip, self._backoff = self._backoff, min(2 * self._backoff, 16)
        st["poor_preconditioners"] += 1
        return direct()

    def _jacobian(self, dt, hd, R, ext, DU, WD):
        """v -> [J C^T 0; C 0 A0; 0 B1 D] v, matrix-free: M, the self-field operators and the iron's term enter
        through products only, so the same code serves dense and compressed operators."""
        N, nf = self.N, self.N + self.ng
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
            if DU is not None:
                y[:N] += DU @ (WD @ vx)
            y[:N] *= inv_dt
            y[:N] += DxT @ e + CT @ v[N:nf]
            y[N:nf] = C @ vx
            if ext is not None:
                y[N:nf] += ext[0] @ v[nf:]
                y[nf:] = ext[1] @ v[N:nf] + ext[2] @ v[nf:]
            return y

        return jac

    def _lin_solve_compressed(self, dt, hd, rhs, R, ext, DU, WD, eta):
        """The Newton system with compressed operators: flexible GMRES on the exact Jacobian (H-matrix
        products), preconditioned by the same system with M replaced by something that can be factorised:

            [[M~/dt + Dx^T diag(hd) Dx, C^T, 0], [C, 0, A0], [0, B1, D]],

        scaled as in the dense path. M~ is the near field of M (``_near_preconditioner``, a sparse LU), or the
        near field with the far field of the sheet currents restored (``_sheet_preconditioner``, the default
        where its memory fits). Left out because they are dense: the rest of the far field of M, the Kc(B)
        term, the iron's low-rank term. GMRES makes up for them in more iterations. Measured on the block-coil
        benchmark at 4560 unknowns with iron and Kc(B): 14 iterations per system with the sheet currents, 53
        with the near field alone, 135 with the near field as the research code truncated it
        (``em2d.compressed``), and 6 on the dense path.

        The rules, each learned the hard way in the research code:
          * no restart: the Krylov basis is sized by a memory budget (``krylov_compressed["basis_bytes"]``).
            Restarting throws away exactly the directions that converge slowly.
          * the LU is kept while dt stays within 30 % and it has not drifted: its iteration count when new is
            the baseline, and it is retired, lazily, once a solve needs more than ``drift`` (1.6) times that
            and more than ``refresh`` (40). The resistive term (hd) does NOT make it stale by itself.
            (``pc="hlu"``: the baseline is the same, and it is retired once the iterations beyond it have cost
            as much as a new factorisation, which is about one iteration's worth; see there.)
          * an absolute floor under the residual, relative to the largest right-hand side of the run: on a
            plateau the Newton residual collapses and a purely relative target falls below rounding.
          * a solve that does not converge with a LU that HAS converged before (so it has gone stale) gets a
            new one, once. A LU that is new, or has never converged, and does not converge is a failure:
            counted (``stats["gmres_failures"]``), warned about, and its inexact correction returned for
            Newton's line search to judge. Factorising the same matrix again could not help, and in the
            research code it was most of the cost of a run that was failing for another reason."""
        st, kc = self.stats, self.krylov_compressed
        n = len(rhs)
        jac = self._jacobian(dt, hd, R, ext, DU, WD)
        m = basis_size(n, 8, kc["basis_bytes"], kc["m_min"], kc["m_max"])  # 2 (m + 1) vectors are held
        m = min(m, n)
        hlu = self.pc == "hlu"
        kept = self._kept
        kept.refresh, kept.drift, kept.key_change, kept.always = kc["refresh"], kc["drift"], kc["dt_change"], kc["always"]
        # pc="hlu": a hierarchical factorisation costs about as much as an iteration: it is retired once the iterations
        # it has needed beyond its count when new have cost as much as a new one (counted work, not time). And if a
        # single system with a kept one has cost that much, keeping does not pay in this run at all: from then on every
        # system gets a new one (measured at 15 200 unknowns: 349 iterations and 20 s against 528 and 27 s with the lazy
        # rule alone). ``KeptPreconditioner(waste_rule=True)``.
        kept.waste_rule, kept.base_floor = hlu, 1 if hlu else 3

        def build():
            dr, dc = self._scaling(dt, hd, ext)
            if hlu:
                solve = self._hlu_preconditioner(dt, hd, ext, dr, dc)
            else:
                solve = self._sheet_preconditioner(dt, hd, ext, dr, dc) if self._sheet_modes() else self._near_preconditioner(dt, hd, ext, dr, dc)
            st["sparse_factorisations"] += 1
            cost, it_cost = self._hlu_cost if hlu else (0.0, 0.0)
            return dict(solve=solve, dr=dr, dc=dc, n=n), cost, it_cost

        last = [0]

        def run(P, x0):
            dr, dc = P["dr"], P["dc"]
            b = dr * rhs
            self._rhs_scale = max(self._rhs_scale, float(np.linalg.norm(b)))
            # x0 (a continuation) arrives as the correction itself; the iteration runs in P's scaling, which is another
            # one if P was replaced in between
            y, its, ok, _ = fgmres(lambda v: dr * jac(dc * v), P["solve"], b, eta, m, atol=kc["atol"] * self._rhs_scale, x0=None if x0 is None else x0 / dc)
            last[0] = its
            return dc * y, its, ok

        try:
            y, its, ok = kept.solve(dt, build, run, m, force=kept.P is not None and kept.P["n"] != n)
        except (RuntimeError, sla.LinAlgError, ValueError):  # exactly singular: the step is rejected upstream
            return np.full(n, np.nan)
        st["gmres"] += its
        if not ok:
            st["gmres_failures"] += 1
            warnings.warn(f"compressed Newton system: GMRES did not reach {eta:g} in {m} iterations and {last[0]} more from its iterate; the correction is "
                          "inexact. Raise krylov_compressed['basis_bytes'] or 'm_max', or widen the near field (larger leaf, smaller eta).", stacklevel=2)  # fmt: skip
        return y

    @property
    def _hlu_eager(self):
        """pc="hlu": one system with a kept factorisation has cost more than a new one, so every system gets a new one."""
        return self._kept.eager_for_good

    def _near_preconditioner(self, dt, hd, ext, dr, dc):
        """inv of dr [[M_near/dt + Dx^T diag(hd) Dx, C^T, 0], [C, 0, A0], [0, B1, D]] dc, by a sparse LU."""
        N, ng = self.N, self.ng
        J = (self.M.near / dt + self.DxT @ sp.diags(hd) @ self.Dx).tocsr()
        blocks = [[J, self.C.T], [self.C, sp.csr_matrix((ng, ng))]]
        if ext is not None:
            nq = ext[0].shape[1]
            blocks[0].append(sp.csr_matrix((N, nq)))
            blocks[1].append(sp.csr_matrix(np.asarray(ext[0])))
            blocks.append([sp.csr_matrix((nq, N)), sp.csr_matrix(np.asarray(ext[1])), sp.csr_matrix(np.asarray(ext[2]))])
        A = (sp.diags(dr) @ sp.bmat(blocks, format="csr") @ sp.diags(dc)).tocsc()
        return factorize(A, lambda: splu(A)).solve  # dense LAPACK where the near field is dense enough (``linalg.factor``)

    def _hlu_preconditioner(self, dt, hd, ext, dr, dc):
        """inv of dr [[M/dt + Dx^T diag(hd) Dx, C^T, 0], [C, 0, A0], [0, B1, D]] dc with ALL of M, by a hierarchical
        factorisation (``linalg.hodlr``, ``compress=dict(pc="hlu")``).

        J = M/dt + Dx^T diag(hd) Dx = Dx^T G Dx with G = mu0 P / dt + diag(hd) on the elements (Dx is square and
        invertible: ``em2d.compressed.build_hodlr``). P is compressed once per model, to ``pc_tol``; G is
        factorised here, for this dt and hd. The group rows and the circuit border are eliminated by a dense Schur
        complement: one solve with J per group, when the factorisation is made.
        Left out, as in the other preconditioners: the Kc(B) term and the iron's low-rank term."""
        N, ng = self.N, self.ng
        nq = 0 if ext is None else ext[0].shape[1]
        if self._hodlr is None:
            if self.Dx.shape[0] != self.Dx.shape[1]:
                raise ValueError("pc='hlu' needs as many elements as unknowns (Dx square)")
            from . import compressed as _cmp

            self._hodlr = _cmp.build_hodlr(self, threads=self._pc_threads, **self.pc_options)
            self._Dxlu = splu(self.Dx.tocsc())
        Dxlu = self._Dxlu
        Ginv = self._hodlr.factor(MU0 / dt, hd)
        self.stats["hlu_factor_s"] += Ginv.t_factor
        # (a new factorisation, an iteration with it), in multiply-adds: the Schur complement's solves belong to the first
        # (all groups at once: dense products, like the factorisation); an iteration is a product with M, with the field
        # operators if Kc depends on the field, and a solve
        ops = self.M.storage + (self.Bxo.storage + self.Byo.storage if self.jc_field_dep and self.jc_newton else 0)
        self._hlu_cost = (Ginv.factor_cost + ng * Ginv.solve_work / _hodlr.BLAS3, 2.0 * ops + Ginv.solve_work)

        def Jinv(v):  # inv(Dx) inv(G) inv(Dx^T)
            return Dxlu.solve(Ginv.solve(Dxlu.solve(v, trans="T")))

        nb = ng + nq
        W = Jinv(self.C.T.toarray()) if ng else np.zeros((N, 0))  # inv(J) C^T
        S = np.zeros((nb, nb))
        S[:ng, :ng] = -(self.C @ W)
        if nq:
            S[:ng, ng:], S[ng:, :ng], S[ng:, ng:] = ext[0], ext[1], ext[2]
        luS = EquilibratedLU(S)  # the border: volts, amperes and whatever the network has
        C = self.C

        def solve(v):
            r = v / dr
            y = Jinv(r[:N])
            out = np.empty_like(r)
            if nb:
                b2 = r[N:].copy()
                b2[:ng] -= C @ y
                yb = luS.solve(b2)
                y -= W @ yb[:ng]
                out[N:] = yb
            out[:N] = y
            return out / dc

        return solve

    def _sheet_modes(self):
        """Whether the preconditioner carries the sheet currents' far field: ``krylov_compressed["sheet_modes"]``
        True, False, or "auto": if its two (N - ns, ns) single-precision arrays fit ``sheet_bytes``."""
        kc = self.krylov_compressed
        if kc["sheet_modes"] == "auto":
            return 8.0 * (self.N - self.ns) * self.ns <= kc["sheet_bytes"]
        return bool(kc["sheet_modes"])

    def _sheet_preconditioner(self, dt, hd, ext, dr, dc):
        """The near-field preconditioner with the far field of the sheet currents restored.

        What the truncation of M loses that matters most is the long range of the net sheet currents (see
        ``em2d.compressed``). Change the basis of the stream-function unknowns to y, x = T y: the internal
        nodes of every sheet as they are (dipoles), and per sheet its uniform current distribution Z (the
        ramp of ``Uinc``) in place of its last node. In that basis the matrix that is inverted here is

            [[A11, A12], [A12^T, A22]]      1: internal unknowns, 2: sheet currents, group voltages, circuit rows
            A11 = (M_near/dt + R)_ii                              sparse
            A12 = (M Z)_i / dt + (R Z)_i                          EXACT in M: dense (N - ns, ns)
            A22 = [[Z^T (M/dt + R) Z, C^T, 0], [C, 0, A0], [0, B1, D]]     exact in M, dense and small

        by block elimination: a sparse LU of A11, W = inv(A11) A12 (ns sparse solves, kept in single
        precision), and a dense LU of the Schur complement A22 - A12^T W. R = Dx^T diag(hd) Dx.
        Memory: (M - M_near) Z and W, 4 (N - ns) ns bytes each. Returns the solve of the scaled system
        diag(dr) A diag(dc), like ``_near_preconditioner``."""
        N, ng, ns = self.N, self.ng, self.ns
        ni = N - ns
        nq = 0 if ext is None else ext[0].shape[1]
        Z = self.Uinc.tocsc()
        if self._Tsheet is None:
            if abs(Z[ni:] - sp.identity(ns)).max() > 1e-12:
                raise AssertionError("the uniform-current modes are expected to have a unit value at their own sheet unknown")
            self._Tsheet = sp.bmat([[sp.identity(ni), Z[:ni]], [None, sp.identity(ns)]], format="csc")
        T = self._Tsheet
        G = self.M.sheet_far(Z)  # (N, ns) float32, x basis: (M - M_near) Z
        Jy = (T.T @ (self.M.near / dt + self.DxT @ sp.diags(hd) @ self.Dx) @ T).tocsc()
        A11, A12s = Jy[:ni, :ni], Jy[:ni, ni:].tocsc()
        d1 = 1.0 / np.sqrt(np.abs(A11.diagonal()))
        A11s = (sp.diags(d1) @ A11 @ sp.diags(d1)).tocsc()
        lu11 = factorize(A11s, lambda: splu(A11s))  # dense LAPACK where dense enough; M_near is indefinite: LU
        W = np.empty((ni, ns), np.float32)
        Gi = G[:ni]
        inv_dt = np.float32(1.0 / dt)
        for c0 in range(0, ns, 64):
            c1 = min(c0 + 64, ns)
            rhs = A12s[:, c0:c1].toarray() + Gi[:, c0:c1] / dt
            W[:, c0:c1] = d1[:, None] * lu11.solve(d1[:, None] * rhs)
        n2 = ns + ng + nq
        S = np.zeros((n2, n2))
        Fz = Z[:ni].T @ Gi + G[ni:]  # Z^T (M - M_near) Z
        S[:ns, :ns] = Jy[ni:, ni:].toarray() + 0.5 * (Fz + Fz.T) / dt - (A12s.T @ W + (Gi.T @ W) / dt)
        Cz = self.C[:, ni:].toarray()
        S[:ns, ns : ns + ng], S[ns : ns + ng, :ns] = Cz.T, Cz
        if nq:
            S[ns : ns + ng, ns + ng :], S[ns + ng :, ns : ns + ng], S[ns + ng :, ns + ng :] = ext[0], ext[1], ext[2]
        luS = EquilibratedLU(S)  # the dense block: its rows are in volts, amperes and whatever the network has
        Zi, A12T = Z[:ni].tocsr(), A12s.T.tocsr()

        def solve(v):
            r = v / dr
            r1 = r[:ni]
            b2 = r[ni:].copy()
            b2[:ns] += Zi.T @ r1  # T^T
            t1 = d1 * lu11.solve(d1 * r1)
            b2[:ns] -= A12T @ t1 + (Gi.T @ t1.astype(np.float32)) * inv_dt
            y2 = luS.solve(b2)
            y1 = t1 - W @ y2[:ns].astype(np.float32)
            out = np.empty_like(r)
            out[:ni] = y1 + Zi @ y2[:ns]  # T
            out[ni:] = y2
            return out / dc

        return solve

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

    def uniform_state(self, Ic):
        """The state x of a uniform current density in every sheet, for the circuit currents Ic (A): a group's
        current, ``group_currents(Ic)``, shared equally among the sheets of the group. What a prescribed-current
        source is (``source_only=True``), and the starting point of ``benchmarks``' uniform states."""
        Ig = self.group_currents(np.atleast_1d(np.asarray(Ic, float)))
        return self.Uinc @ (Ig / self.group_size)[self.sheet_group]

    def _no_source_only(self, what):
        if self.source_only:
            raise RuntimeError(f"Model2D(source_only=True) has no inductance matrix: {what} needs a model built without source_only")

    def run(self, currents, t_end, t_start=0.0, breakpoints=(), dt_max=10.0, dI_max=None, dt_min=1e-9,
            dt_plateau=(1.0, 1.25), record=None, record_all=False, kappa_iters=3, x0=None, verbose=False,
            callback=None, on_record=None, progress_s=300.0, lte=None, report=None, thermal=None, scheme="bdf2", dt_corner=None):  # fmt: skip
        """currents: t -> array of circuit currents (A). Steps land on ``breakpoints`` and ``record`` times.
        scheme: "bdf2" (the default since 0.38.0: second order; an Euler step at the start, after every
        breakpoint and where a step is more than twice the one before) or "euler" (implicit Euler, first
        order: the scheme of the reference values up to 0.37.0). With "bdf2" the loss is
        the trapezoid book ``Qtr`` (the rectangle book ``Q`` of second-order states is worthless), a thermal
        model receives the trapezoid of the powers, and ``Dnum`` is not defined (nan).
        dI_max: largest change of any circuit current per step (A); on plateaus (no change) steps grow
        geometrically from dt_plateau[0] by dt_plateau[1] up to dt_max. NOTE: dt_plateau[0] is the first step of
        the RUN and a lower bound afterwards; a plateau that follows a ramp starts with the ramp's step, not with
        dt_plateau[0]. dt_corner: the step right after every breakpoint instead (it then grows by
        dt_plateau[1]); the relaxation behind a corner is fastest at its start and needs it. Where dI_max sets
        the step (on a ramp) dt_corner has no effect. None (the default): with "bdf2" a twentieth of the
        nominal step before the breakpoint (the ramp's step where dI_max set it, dt_max otherwise), growing back
        by dt_plateau[1] or 1.3 per step, whichever is larger, to the step it was cut from; with "euler" no
        short step (as up to 0.38.0). False: never a short step. on_record(r) is called with each record
        as it is made, so a driver can stream its output and a run that is killed still leaves what it had.
        lte: error-driven steps instead (``linalg.stepctl``), a dict with rtol (default 1e-3), atol (A, on the
        unknowns x; default 1e-4 of the largest circuit current at the breakpoints), dt_restart (after a
        breakpoint; default 1e-3 of the span to the next one). dI_max, if given, stays a cap; dt_plateau is
        ignored. Breakpoints reset the error history (the excitation's derivative jumps there); record times
        do not, and a step cut short to land on one does not shrink the next.
        Two more keys choose the controller's rule (0.122.12; the same in ``run_circuit`` and ``Model3D.run``):
        ``estimate="extrapolation"`` and ``scale="run"`` are the volume conductor's rule, the defaults ("lte",
        "state") the one of the research code. On four sheet cases the volume's rule gave the same or a much
        better loss for the steps taken (``linalg/stepctl.py`` has the numbers); the default is unchanged until
        it has been tried at production size.
        report: a ``rebco_ai.post.report.RunReport``; the model describes itself, counts its work and adds the
        excitation and first results to it (``report_setup``, ``report_results``).
        thermal: an ``quench.sheets2d.Adiabatic`` or ``Conduction``: the conductor's temperature is stepped with the
        currents and enters the sheet laws; records then carry the element temperatures ``T``.
        Returns a list of records, one dict per record time, the books counted from the start of the run and for
        the whole cross-section (``n_copies`` images included); per metre, in the axisymmetric metric totals:
          t, x      time (s) and the state: the argument of ``moment``, ``field_at``, ``harmonics``, ``energy``
          I, u      circuit currents (A) and the voltages of the groups
          Qtr, Q    loss (J/m; J): the trapezoid book, which is the one to quote, and the rectangle book
                    (dt x power at the end of the step), implicit Euler's own
          Qel       the rectangle book per element (of the modelled part)
          W         magnetic energy of the currents; with iron ``Wtot`` includes the iron
          Wsrctr, Wsrc  work of the current supply, trapezoid and rectangle books
          Wext      work of the applied field (``Bext``, ``aext``) on the currents, rectangle book
          Dnum      implicit Euler's numerical dissipation (nan with "bdf2")
          C         the harmonics, with ``aperture=``; T: the element temperatures, with ``thermal=``"""
        self._no_source_only("run")
        tw = time.time()
        if scheme not in ("euler", "bdf2"):
            raise ValueError("scheme must be 'euler' or 'bdf2'")
        bdf = scheme == "bdf2"
        self.scheme = scheme
        stops = Stops(t_start, t_end, breakpoints, record)
        bps = stops.times
        x = np.zeros(self.N) if x0 is None else x0.copy()
        t = t_start
        Ig = self.group_currents(currents(t))
        x = self._project_currents(x, Ig)
        self.thermal, self.stopped, self._net = thermal, None, None
        if thermal is not None:
            thermal.begin(self)
        Ar = None
        if self.iron is not None:
            self.iron.state = self.iron_state(x, t)
            Ar = self.iron.Ar_sheets(self.iron.state)
        self.update_kc(x, t, None if self.iron is None else self.iron.state)  # Kc(B) with the yoke's field: it matters when x is not zero
        Q = 0.0
        Qel = np.zeros(self.Ne)
        Wsrc = 0.0
        Dnum = 0.0
        Wext = 0.0
        Qtr = 0.0  # trapezoid loss over the end-of-step powers (second order)
        Wsrctr = 0.0  # trapezoid book of the supply's work
        src_prev = 0.0 if not np.any(Ig) else None  # its power at the start: zero without current, unknown otherwise
        _K0 = self.Dx @ x
        _E0, _ = self.Efield(_K0)
        P_prev = float((self.hw * _E0 * _K0).sum())
        self._heat_prev = (self.hw * _E0 * _K0, None)
        Ar_prev = None
        out = []
        u = np.zeros(self.ng)
        trace = dict(t=[t], I=[np.asarray(currents(t), float).copy()], Q=[0.0], Qtr=[0.0], W=[self.energy(x)])
        if thermal is not None:
            trace.update(Tmax=[float(thermal.T_elem.max())], Tmean=[float(np.average(thermal.T_elem, weights=self.hw))])
        stats0 = dict(self.stats)

        snaps = []  # (t, x) at the records: frames of the report's field map

        def rec():
            snaps.append((t, x.copy()))
            r = self.record(x, t, u, Q, Qel, Wsrc)
            r["Dnum"] = Dnum * self.n_copies
            r["Wext"] = Wext * self.n_copies
            r["Qtr"] = Qtr * self.n_copies
            r["Wsrctr"] = Wsrctr * self.n_copies
            out.append(r)
            if on_record is not None:
                on_record(r)

        if record is None or stops.is_record(t_start) or record_all:
            rec()
        dt = dt_plateau[0]
        nnewt = 0
        ctl = None
        if lte is not None:
            lte = dict(lte) if isinstance(lte, dict) else dict(rtol=float(lte))
            Iscale = max([float(np.max(np.abs(np.asarray(currents(b))))) for b in bps] + [1e-9])
            ctl = LTEController(rtol=lte.get("rtol", 1e-3), atol=dict(x=lte.get("atol", 1e-4 * Iscale)), dt_min=dt_min, dt_max=dt_max, order=2 if bdf else 1, estimate=lte.get("estimate", "lte"), scale=lte.get("scale", "state"))
            restart = lambda t_, tb_: min(dt_max, lte.get("dt_restart", 1e-3 * (tb_ - t_)))
            ctl.start(dict(x=x))
            dt_lte = restart(t, bps[1])
        if report is not None:
            self.report_setup(report, dict(scheme=scheme, t_start=t_start, t_end=t_end, breakpoints=list(breakpoints), dt_max=dt_max, dI_max=dI_max, dt_corner="a twentieth of the nominal step" if bdf and dt_corner is None else dt_corner,
                                           dt_min=dt_min, dt_plateau=list(dt_plateau), kappa_iters=kappa_iters, lte=lte,
                                           record=None if record is None else list(record), record_all=record_all))  # fmt: skip
        x_prev = None
        hist = History(bdf)  # the last step and whether two states of one smooth stretch are there
        dt_cap = np.inf  # lowered after a rejected step, relaxed afterwards
        explicit_corner = dt_corner is not None and dt_corner is not False
        dt_floor = min(dt_plateau[0], dt_corner) if explicit_corner else dt_plateau[0]  # lower bound of a plateau's step
        dt_nominal, dt_regrow = dt_max, None
        t_last_print = time.time()
        t_last_ckpt = time.time()
        loop = RunLoop(stops, dt_min, "Model2D.run")

        def propose(t, tb):
            nonlocal dt, dt_nominal
            I0 = np.asarray(currents(t))
            I1 = np.asarray(currents(tb))
            if ctl is not None:
                dt = min(dt_max, dt_lte)
                if dI_max is not None and np.max(np.abs(I1 - I0)) > 1e-9:
                    dt = min(dt, dI_max / (np.max(np.abs(I1 - I0)) / (tb - t)))
            elif dI_max is not None and np.max(np.abs(I1 - I0)) > 1e-9:
                rate = np.max(np.abs(I1 - I0)) / (tb - t)
                dt = min(dt_max, dI_max / rate)
                dt_nominal = dt
            else:
                dt = min(dt_max, max(dt, dt_floor))
                dt_nominal = dt_max
            dt = min(dt, dt_cap)
            return dt

        def attempt(t, t1, h, land):
            nonlocal dt, nnewt
            dt = h
            Ig1 = self.group_currents(currents(t1))
            f = hist.factor(dt)
            guess = None if f is None else x + (x - x_prev) * f
            kc_save = self.kc.copy()
            xo, to, Aro, Aeo = x, t, Ar, None
            c = hist.bdf2(dt)
            if c is not None:
                c1, c2, a0 = c
                xo, to = c1 * x + c2 * x_prev, t1 - dt / a0
                Aro = None if Ar is None else c1 * Ar + c2 * Ar_prev
                Aeo = c1 * self.Aext_int(t) + c2 * self.Aext_int(t - hist.dt)
            do_step = lambda: self.step(xo, to, t1, Ig1, kappa_iters=kappa_iters, x_guess=x if guess is None else guess, u0=u, Ar_old=Aro, Aext_old=Aeo, x_last=x)
            (xn, un, info), th_ok = (do_step(), True) if thermal is None else self._coupled(thermal, do_step, x, t, t1, trapezoid=bdf)
            nnewt += info["newton"]
            return bool(info["ok"] and th_ok), (xn, un, info, Ig1, kc_save)

        def undo(res):
            self.kc = res[4]
            if thermal is not None:
                self._thermal_reject(thermal, x, t)

        def failed(t, t1, h, res):
            nonlocal dt, dt_cap
            dt_cap = 0.5 * h
            dt = dt_cap
            if verbose:
                print(f"  step {t:.6g} -> {t1:.6g} rejected ({res[2]['newton']} Newton), dt -> {dt_cap:.3g}", flush=True)

        def retry(h, ratio):
            nonlocal dt_lte
            dt_lte = ctl.retry_dt(h, ratio)

        def commit(res, t0, t1, h, land, dt_wanted, r_lte):
            nonlocal x, u, t, x_prev, Ar, Ar_prev, dt, dt_cap, dt_lte, dt_regrow, dt_floor, src_prev, P_prev, Q, Qel, Qtr, Wsrc, Wsrctr, Dnum, Wext, t_last_print, t_last_ckpt
            xn, un, info, Ig1, _ = res
            dt_cap = dt_cap * 2.0 if np.isfinite(dt_cap) else dt_cap
            # loss and source work (implicit Euler: end-of-step values)
            K = self.Dx @ xn
            E, _ = self.Efield(K)
            p = self.hw * E * K
            Q += dt * p.sum()
            Qel += dt * p
            Qtr += 0.5 * dt * (P_prev + p.sum())
            P_prev = p.sum()
            src = -float(un @ Ig1)
            Wsrc += dt * src
            Wsrctr += dt * src if src_prev is None else 0.5 * dt * (src_prev + src)  # after a corner the voltage has jumped
            src_prev = src
            dxn = xn - x
            Dnum += 0.5 * float(dxn @ (self.M @ dxn))  # implicit-Euler numerical dissipation
            Wext += float(K @ (self.Aext_int(t1) - self.Aext_int(t)))
            if self.iron is not None:
                self.iron.state = info["iron"]
                Ar_new = self.iron.Ar_sheets(info["iron"])
                Dnum += 0.5 * float((self.Dx @ dxn) @ (Ar_new - Ar))  # the iron's share (exact for linear iron)
                Ar_prev, Ar = Ar, Ar_new
            if bdf:
                Dnum = float("nan")  # the identity it closes is implicit Euler's
            x_prev = x
            hist.accepted(dt)
            x, u, t = xn, un, t1
            at_corner = land and stops.is_corner(t)
            if at_corner:  # the excitation's derivative jumps: the next step starts afresh
                hist.corner()
                src_prev = None
            if thermal is not None:
                thermal.commit()
                self._heat_prev = self._heat_last
                self.T = thermal.T_elem.copy()
                trace["Tmax"].append(float(self.T.max()))
                trace["Tmean"].append(float(np.average(self.T, weights=self.hw)))
            nsteps = loop.nsteps
            if ctl is not None:
                ctl.accept(dict(x=x), dt)
                if at_corner and not stops.done:
                    ctl.reset(dict(x=x))
                    dt_lte = restart(t, stops.next)
                else:
                    dt_lte = ctl.next_dt(dt, r_lte, dt_wanted if dt < dt_wanted else None)
            if record_all or stops.is_record(t):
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
                self.report_results(report, trace, x, u, nsteps, loop.nrej, stats0, partial=True)
                report.checkpoint()
            if thermal is not None and thermal.T_stop is not None and trace["Tmax"][-1] >= thermal.T_stop:
                if not (record_all or stops.is_record(t)):
                    rec()
                return dict(t=t, reason=f"an element reached T_stop = {thermal.T_stop:g} K")
            # plateau growth
            if ctl is None and (dI_max is None or np.max(np.abs(np.asarray(currents(min(t + 1e-6, t_end))) - np.asarray(currents(t)))) < 1e-12):
                if dt_regrow is not None and dt < dt_regrow:
                    # back from a default corner step: by at least 1.3 per step, to the step it was cut from
                    dt = min(dt * max(dt_plateau[1], 1.3), dt_regrow)
                else:
                    dt_regrow = None
                    dt = dt * dt_plateau[1]
            if at_corner and ctl is None:
                if explicit_corner:
                    dt = float(dt_corner)
                elif bdf and dt_corner is None and np.isfinite(dt_nominal) and dt_nominal / 20.0 < dt:
                    # a twentieth of the nominal step (the ramp's where dI_max sets it, else dt_max), and never
                    # longer than the step that would follow anyway
                    dt_regrow = dt if dt_regrow is None else max(dt_regrow, dt)
                    dt = dt_nominal / 20.0
                    dt_floor = min(dt_floor, dt)
            return None

        # Until 0.122.8 a step that failed at dt_min was ACCEPTED here, without a count or a warning: a state that
        # Newton did not find went into the records as if it had. The loop raises, with the last good state.
        loop.run(t, propose, attempt, commit, undo=undo, failed=failed, judge=None if ctl is None else (lambda res, h: ctl.ratio(dict(x=res[0]), h)), retry=retry,
                 state=lambda: dict(t=t, x=x.copy()))  # fmt: skip
        self.stopped = loop.stopped
        nsteps, nrej = loop.nsteps, loop.nrej
        if verbose:
            print(f"  run {t_start:g} -> {t_end:g} s: {nsteps} steps, {nnewt} Newton, {nrej} rejected, {time.time() - tw:.1f} s"
                  + (" (error-driven steps)" if ctl is not None else ""), flush=True)  # fmt: skip
        self.nsteps, self.nrej = nsteps, nrej
        self.last = dict(x=x, t=t, u=u, I=np.asarray(currents(t), float).copy(), Q=Q, Qtr=Qtr, Qel=Qel, Wsrc=Wsrc, Wsrctr=Wsrctr, Dnum=Dnum, Wext=Wext)
        self.trace = {k: np.array(v) for k, v in trace.items()}
        if report is not None:
            self.report_results(report, trace, x, u, nsteps, nrej, stats0)
            self.report_field_map(report, [*snaps, (t, x)])
        return out

    def _report_thermal(self, rep, trace, partial=False):
        """The thermal coupling in the report: how it is set up, the conductor's temperature against time and
        along the sheets, the heat book against the loss book, and for the conduction variant the temperature
        field of the heat model as a movie."""
        th = getattr(self, "thermal", None)
        if th is None or "Tmax" not in trace:
            return
        t = np.array(trace["t"])
        rep.rec["inputs"]["thermal coupling"] = th.info()
        if not any(mt["role"].startswith("thermal:") for mt in rep.rec["materials"]):
            laws = list(th.laws.values()) if hasattr(th, "laws") else list({id(b.law): b.law for b in th.heat.blocks}.values())
            for law in laws:
                rep.add_material(law, role=f"thermal: {getattr(law, 'name', type(law).__name__)}", T=(float(np.min(trace["Tmax"])), max(float(np.max(trace["Tmax"])), 30.0)))
        rep.add_result("Temperature of the conductor", t, {"highest element (K)": trace["Tmax"], "mean over the conductor (K)": trace["Tmean"]}, xlabel="t (s)", ylabel="K")
        s_mid = np.concatenate([0.5 * (sh.s[:-1] + sh.s[1:]) for sh in self.sheets])
        hot = np.argsort([-float(np.max(self.T[self.esheet == k])) for k in range(self.ns)])[:12]
        rep.add_figure("Temperature along the hottest sheets at the last time", dict(
            data=[dict(type="scatter", mode="lines", x=s_mid[self.esheet == k], y=self.T[self.esheet == k], name=self.sheets[k].tag or f"sheet {k}") for k in hot],
            layout=dict(xaxis=dict(title="position along the sheet (0..1)"), yaxis=dict(title="T (K)"), height=380)))  # fmt: skip
        unit = "J" if self.metric.axisym else "J/m"
        rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[thermal] ")]
        rep.add_scalar("[thermal] highest temperature reached", float(np.max(trace["Tmax"])), "K")
        if getattr(self, "stopped", None):
            rep.note(f"The run ended at t = {self.stopped['t']:.6g} s: {self.stopped['reason']}.")
        rep.add_scalar("[thermal] heat put into the thermal model (fundamental domain)", float(th.energy["source"]), unit)
        rep.add_scalar("[thermal] heat stored", float(th.energy["stored"]), unit)
        rep.add_scalar("[thermal] dissipated in sheets without a thermal model", float(th.energy["unheated"]), unit)
        if th.energy.get("network", 0.0) != 0.0:
            rep.add_scalar("[thermal] Joule heat of the circuit network (contacts), part of the heat above", float(th.energy["network"]), unit)
        if not partial and hasattr(th, "heat") and th.snaps:
            fig = th.heat.temperature_figure(th.snaps, int(self.report_options.get("frames", 12)))
            if fig is not None:
                rep.add_figure("Temperature in the heat model, to scale (move the slider through the run)", fig,
                               note="One colour scale for all times. Internal nodes of resolved insulation layers are not drawn.")  # fmt: skip

    def report_field_map(self, rep, snaps):
        """|B| with field lines across conductor and iron, to scale, at up to ``report_options["frames"]`` of
        the states ``snaps`` = [(t, x)] (a slider and a play button when there are several)."""
        if not self.report_options.get("field_map", True) or not snaps:
            return
        from .fieldmap import FieldMap

        uniq = [sn for i, sn in enumerate(snaps) if i == 0 or sn[0] != snaps[i - 1][0]]
        keep = np.unique(np.linspace(0, len(uniq) - 1, min(len(uniq), int(self.report_options.get("frames", 12)))).round().astype(int))
        states = [uniq[i] for i in keep]
        labels = [f"{t:.6g} s" for t, _ in states]
        irons = [self.iron_state(x, t) for t, x in states] if self.iron is not None else None
        maps = [("", self.report_options.get("field_map_bounds"))]
        if self.iron is not None and maps[0][1] is None:  # a second map zoomed on the conductor, if it is small in the first
            lo, hi = np.minimum(self.E[:, :2], self.E[:, 2:]).min(axis=0), np.maximum(self.E[:, :2], self.E[:, 2:]).max(axis=0)
            full = np.ptp(np.vstack([self.E[:, :2], self.E[:, 2:], self.iron.mesh.p]), axis=0).max()
            if (hi - lo).max() < 0.4 * full:
                pad = 0.35 * (hi - lo).max()
                x0, y0 = lo - pad
                x1, y1 = hi + pad
                mir = self.images.terms if self.images.mirrors_only else []  # no map is cut at a sector's faces
                if any(sx < 0 for sx, _, _ in mir):
                    x0 = max(x0, 0.0)
                if any(sy < 0 for _, sy, _ in mir) or self.metric.axisym:
                    y0 = max(y0, 0.0)
                maps.append((", around the conductor", (x0, x1, y0, y1)))
        for suffix, bounds in maps:
            fm = FieldMap(self, bounds=bounds)
            frames = list(zip(labels, fm.evaluate_frames(states, irons), strict=True))
            rep.add_figure(f"Field map{suffix}: |B| and field lines" + (" (move the slider through the records)" if len(frames) > 1 else ""), fm.figure(frames),
                           note=f"Grid of {fm.nx} x {fm.ny} points" + ("" if suffix else " over the fundamental domain") + ". Field lines are contours of "
                           + ("psi = r A_theta" if self.metric.axisym else "A_z") + ", the same levels in every frame. Colour scale clipped at the 99.5th percentile."
                           + (" Inside the iron: the finite-element field per triangle." if self.iron is not None else "")
                           + (" The field of the applied potential (aext) is in the field lines but not in |B|." if self.aext is not None else ""))  # fmt: skip

    def energy_circuits(self, x, I=None):
        """Magnetic energy (J) of the modelled circuits with their lumped lengths: 1/2 sum_sheets ell int A K ds
        (+ 1/2 I Llump I). With ``ell`` = 1 this is ``energy`` of the fundamental domain. Where the return
        conductor of a circuit is an image, ``ell`` counts its length, so the images are NOT counted again."""
        W = 0.5 * float((self.ell_x * x) @ (self.M @ x))
        if I is not None:
            W += 0.5 * float(np.asarray(I) @ (self.Llump @ np.asarray(I)))
        return W

    def run_circuit(self, net, t_end, t_start=0.0, currents=None, state=None, breakpoints=(), events=None, record=None,
                    record_all=False, dt0=1e-3, dt_max=np.inf, growth=1.3, dt_min=1e-9, lte=None, callback=None,
                    on_record=None, verbose=False, report=None, thermal=None, scheme="bdf2"):  # fmt: skip
        """Time loop with a circuit network (``circuits``): charging through contacts, discharges, decays.
        scheme: "bdf2" (the default) or "euler", as in ``run``; the Euler steps of "bdf2" are the first one and the one after
        every breakpoint and event. With "bdf2" quote ``Qtr`` and ``Enet``; ``Q`` and ``Dnum`` mean nothing.

        net: the network closing the circuits in ``net.free``. currents: t -> (nc,) currents of the other
        circuits (default zero). state: dict(x, u, I, z) to continue from, e.g. ``self.last`` of an earlier
        ``run`` or ``run_circuit`` (default: the virgin state).
        events: {t: f(state)}: when the run lands on t, f may change the network (open a switch:
        ``net.extract(...)``) and return the new network unknowns z, or None. Event times and ``breakpoints``
        restart the step at dt0; ``record`` times are landed on without a restart.
        Steps: dt0 after a restart, then growing by ``growth`` per step up to ``dt_max`` (a number, or a
        callable t -> cap); halved when Newton fails. lte: error-driven steps instead (``linalg.stepctl``), a
        dict with rtol (default 1e-3) and atol (A; default 1e-4 of the largest current), on x and the circuit
        currents.

        Records (and ``self.trace``, one entry per step) are totals of the network: the books of the modelled
        circuits times ``net.mult``.
          Q, Qtr   loss in the sheets (J), sum of ell h w E K: implicit Euler's own book and the trapezoid
                   book. Quote Qtr.
          W        magnetic energy (``energy_circuits``)
          Wsrc     energy that entered the field model through its terminals, sum_c V_c I_c dt (Euler book)
          Dnum     implicit Euler's numerical dissipation: Wsrc = Q + (W - W_0) + Dnum when ``ell`` is uniform
          Enet     energy dissipated in the network elements by name (trapezoid book), from ``net.power``
          I, V, z, P (W, by name, with "sheets")
        The trace also holds the network's terminal current and voltage (IT, U) where it has a terminal.
        thermal: an ``quench.sheets2d.Adiabatic`` or ``Conduction``, as in ``run``. The Joule heat that the network
        deposits in the conductor (``net.heat``: the contacts of a ``TurnLadder``) is part of its heat source,
        ``thermal.energy["network"]``, in the implicit-Euler book: on a decay it is short of the released
        field energy by ``Dnum``, so keep the steps short against the decay (``growth`` near 1, or ``lte``)
        when the temperature matters.
        Returns the list of records."""
        self._no_source_only("run_circuit")
        tw = time.time()
        if scheme not in ("euler", "bdf2"):
            raise ValueError("scheme must be 'euler' or 'bdf2'")
        bdf = scheme == "bdf2"
        self.scheme = scheme
        events = dict(events or {})
        stops = Stops(t_start, t_end, breakpoints, record, hard=[*breakpoints, *events])  # events restart the step like breakpoints
        ev = {round(float(k), 9): f for k, f in events.items()}
        mult = float(getattr(net, "mult", 1))
        fc = list(net.free)
        cur = (lambda t_: np.zeros(self.nc)) if currents is None else (lambda t_: np.asarray(currents(t_), float))
        t = t_start
        if state is None:
            x, u, I, z = np.zeros(self.N), np.zeros(self.ng), cur(t).copy(), np.zeros(net.nz)
            I[fc] = 0.0
            x = self._project_currents(x, self.Wgc @ I)
        else:
            x, u, I = state["x"].copy(), state["u"].copy(), np.array(state["I"], float)
            z = np.array(state.get("z", np.zeros(net.nz)), float).reshape(-1)
        if len(z) != net.nz:
            raise ValueError(f"the network has {net.nz} unknowns z, the state has {len(z)}")
        self.thermal, self.stopped, self._net = thermal, None, net
        if thermal is not None and getattr(thermal, "model", None) is not self:
            thermal.begin(self)  # a thermal state that this model has stepped before is continued, not restarted
        if thermal is not None:
            self._set_temperature(thermal.T_elem.copy())  # the network's temperature-dependent elements start from it
        Ar = None
        if self.iron is not None:
            self.iron.state = self.iron_state(x, t)
            Ar = self.iron.Ar_sheets(self.iron.state)
        self.update_kc(x, t, None if self.iron is None else self.iron.state)  # Kc(B) with the yoke's field: it matters when x is not zero
        jcn = self.jc_newton and self.jc_field_dep
        w_el = self.hw * self.ell_e

        def powers(x_, I_, z_, t_):
            K = self.Dx @ x_
            E, _ = self.Efield(K)
            P = {k: float(v) for k, v in net.power(t_, I_, z_).items()} if hasattr(net, "power") else {}
            P["sheets"] = mult * float((w_el * E * K).sum())
            return P

        P_prev = powers(x, I, z, t)
        Q = Qtr = Wsrc = Dnum = Wsrctr = 0.0
        src_prev = Ar_prev = None
        _K0 = self.Dx @ x
        self._heat_prev = (self.hw * self.Efield(_K0)[0] * _K0, self.network_heat(net, t, I, z))
        Enet = {k: 0.0 for k in P_prev if k != "sheets"}
        V = np.zeros(self.nc)
        out = []
        term = hasattr(net, "terminal_current") and hasattr(net, "terminal_voltage")
        trace = dict(t=[t], dt=[0.0], I=[I.copy()], V=[V.copy()], z=[z.copy()], Q=[0.0], Qtr=[0.0], Wsrc=[0.0], Wsrctr=[0.0], Dnum=[0.0],
                     W=[mult * self.energy_circuits(x, I)], P=[dict(P_prev)])  # fmt: skip
        if thermal is not None:
            trace.update(Tmax=[float(thermal.T_elem.max())], Tmean=[float(np.average(thermal.T_elem, weights=self.hw))])
        if term:  # as the network's mode at that time defines them
            trace.update(IT=[net.terminal_current(t, z)], U=[net.terminal_voltage(V)])
        stats0 = dict(self.stats)

        snaps = []

        def rec():
            snaps.append((t, x.copy()))
            r = dict(t=t, x=x.copy(), u=u.copy(), I=I.copy(), z=z.copy(), V=V.copy(), Q=Q, Qtr=Qtr, Wsrc=Wsrc, Wsrctr=Wsrctr, Dnum=Dnum,
                     W=mult * self.energy_circuits(x, I), Enet=dict(Enet), P=dict(P_prev))  # fmt: skip
            if thermal is not None:
                r["T"] = thermal.T_elem.copy()
            out.append(r)
            if on_record is not None:
                on_record(r)

        if record is None or stops.is_record(t_start) or record_all:
            rec()
        cap = dt_max if callable(dt_max) else (lambda t_: dt_max)
        ctl = None
        if lte is not None:
            lte = dict(lte) if isinstance(lte, dict) else dict(rtol=float(lte))
            Iscale = max(float(np.max(np.abs(I), initial=0.0)), float(np.max(self.kc * self.h)))
            a = lte.get("atol", 1e-4 * Iscale)
            ctl = LTEController(rtol=lte.get("rtol", 1e-3), atol=dict(x=a, I=a), dt_min=dt_min, dt_max=np.inf, order=2 if bdf else 1, estimate=lte.get("estimate", "lte"), scale=lte.get("scale", "state"))
            ctl.start(dict(x=x, I=I))
        if report is not None:
            self.report_setup(report, dict(scheme=scheme, t_start=t_start, t_end=t_end, breakpoints=list(breakpoints), events=sorted(events), dt0=dt0,
                                           dt_max=None if callable(dt_max) else dt_max, growth=growth, dt_min=dt_min, lte=lte,
                                           record=None if record is None else list(record), record_all=record_all))  # fmt: skip
            report.add_inputs(dict(type=type(net).__name__, free_circuits=len(fc), unknowns_z=int(net.nz), mult=mult,
                                   **(net.describe() if hasattr(net, "describe") else {})), group="circuit network")  # fmt: skip
        dt = dt0
        x_prev = I_prev = z_prev = None
        hist = History(bdf)
        nnewt = 0
        # The network's books by the end-point rule for one step: after a breakpoint that is not an event (0.122.47),
        # and on the first step of a run that goes on from a state it was handed (0.122.49). The powers at the start
        # are then those of the network's unknowns AS HANDED OVER, and a state without them, or with the nodes'
        # potentials left at zero, had the first trapezoid start from a network at rest (a dump's energy half a
        # step short). With a consistent state the one step costs half a step times the change of the power in it.
        # The same on the first step of a run from rest whose network is not at rest: a charged capacitor, an
        # inductor with a current, a source that is on at the start. The unknowns z are zero then and do not
        # satisfy the network's rows, so the powers at the start are not the network's (until 0.122.53 the first
        # trapezoid started from them: a capacitor discharged through contacts with a time constant of 12 steps
        # had 7.5 % of its energy missing from ``Enet``). A network without unknowns has its powers from the
        # currents and the time alone, which are known at the start: the trapezoid stays.
        net_jump = self._net_jump = state is not None or (net.nz > 0 and bool(np.any(net.rows(t, dt0, np.zeros(self.nc), I, z, z)[0] != 0.0)))
        t_last_ckpt = time.time()
        loop = RunLoop(stops, dt_min, "run_circuit")

        def propose(t, tb):
            return min(dt, float(cap(t)))

        def attempt(t, t1, _, land):
            nonlocal nnewt
            h = t1 - t
            Ip = cur(t1)
            xg, Ig = x, I
            f = hist.factor(h)
            if f is not None:
                xg, Ig = x + (x - x_prev) * f, I + (I - I_prev) * f
            kc_save = self.kc.copy()
            xo, Io, zo, to, Aro, Aeo = x, I, z, t, Ar, None
            c = hist.bdf2(h) if z_prev is not None else None
            if c is not None:
                c1, c2, a0 = c
                xo, Io, to = c1 * x + c2 * x_prev, c1 * I + c2 * I_prev, t1 - h / a0
                # The network's own history, combined like the currents': its capacitors and inductors then take
                # the same BDF2 step. Until 0.122.24 the network was handed z of the last step with the BDF2
                # step's Euler length h / a0, so that every rate in it came out a0 = 3/2 times too large: a
                # capacitor or an inductor of the network acted as 1.5 times its value (ALGORITHMS dup. 34).
                zo = c1 * z + c2 * z_prev
                Aro = None if Ar is None else c1 * Ar + c2 * Ar_prev
                Aeo = c1 * self.Aext_int(t) + c2 * self.Aext_int(t - hist.dt)
            do_step = lambda: self.step_net(xo, to, t1, Ip, net, Io, zo, x_guess=xg, u0=u, I_guess=Ig, z_guess=z, Ar_old=Aro, Aext_old=Aeo, x_last=x, I_last=I)
            net_heat = lambda res: self.network_heat(net, t1, res[2], res[3])
            res, th_ok = (do_step(), True) if thermal is None else self._coupled(thermal, do_step, x, t, t1, net_heat, trapezoid=bdf)
            nnewt += res[5]["newton"]
            return bool(res[5]["ok"] and th_ok), (res, kc_save)

        def undo(res):
            self.kc = res[1]
            if thermal is not None:
                self._thermal_reject(thermal, x, t)

        def failed(t, t1, _, res):
            nonlocal dt
            dt = 0.5 * (t1 - t)
            if verbose:
                print(f"  step {t:.6g} -> {t1:.6g} rejected ({res[0][5]['newton']} Newton), dt -> {dt:.3g}", flush=True)

        def retry(h, ratio):
            nonlocal dt
            dt = ctl.retry_dt(h, ratio)

        def commit(res, t0, t1, _, land, dt_try, r_lte):
            nonlocal x, u, I, z, V, t, P_prev, x_prev, I_prev, z_prev, Ar, Ar_prev, dt, src_prev, Q, Qtr, Wsrc, Wsrctr, Dnum, t_last_ckpt, net_jump
            xn, un, In, zn, Vn, info = res[0]
            h = t1 - t
            if self.iron is not None:
                self.iron.state = info["iron"]
                Ar_prev, Ar = Ar, self.iron.Ar_sheets(info["iron"])
            if not jcn:
                self.update_kc(xn, t1)  # Kc lags the field by one step
            P = powers(xn, In, zn, t1)
            Q += h * P["sheets"]
            Qtr += 0.5 * h * (P_prev["sheets"] + P["sheets"])
            for k in Enet:
                # After a breakpoint the end-point rule for one step, as for the supply's work below: an element of
                # the network may have switched there by itself (``circuits.Switch(t_open=)``), and P_prev is then
                # the power BEFORE the switch, of a branch that carries nothing after it. Until 0.122.47 the
                # trapezoid went across: half a step of the old power in the book (0.125 mJ for a lead behind a
                # switch that had opened). An ``events=`` time recomputes P_prev with the network as the event left it.
                Enet[k] += h * P[k] if net_jump else 0.5 * h * (P_prev.get(k, 0.0) + P[k])
            net_jump = self._net_jump = False
            src = mult * float(Vn @ In)
            Wsrc += h * src
            Wsrctr += h * src if src_prev is None else 0.5 * h * (src_prev + src)
            src_prev = src
            dxn, dIn = xn - x, In - I
            Dnum += mult * (0.5 * float((self.ell_x * dxn) @ (self.M @ dxn)) + 0.5 * float(dIn @ (self.Llump @ dIn)))
            if bdf:
                Dnum = float("nan")  # the identity it closes is implicit Euler's
            # a z of all zeros is the network's START (its elements have their initial values, which z does not hold):
            # no history to combine, so the step after it is an Euler step as well
            # (a network whose z holds more than its elements' unknowns says itself which part counts: ``at_start``)
            x_prev, I_prev, z_prev = x, I, (z if not net.nz or not (net.at_start(z) if hasattr(net, "at_start") else not np.any(z)) else None)
            hist.accepted(h)
            x, u, I, z, V, t, P_prev = xn, un, In, zn, Vn, t1, P
            if thermal is not None:
                thermal.commit()
                self._heat_prev = self._heat_last
                self._set_temperature(thermal.T_elem.copy())
                trace["Tmax"].append(float(self.T.max()))
                trace["Tmean"].append(float(np.average(self.T, weights=self.hw)))
            restart = False
            if land:
                key = round(t, 9)
                if key in ev:
                    st = dict(x=x, u=u, I=I, z=z, V=V, t=t)
                    znew = ev[key](st)
                    if znew is not None:
                        z = np.array(znew, float).reshape(-1)
                    if len(z) != net.nz:
                        raise ValueError(f"after the event at t = {t:g} s the network has {net.nz} unknowns z, but {len(z)} were handed over")
                    P_prev = powers(x, I, z, t)
                    self._heat_prev = (self._heat_prev[0], self.network_heat(net, t, I, z))  # the network after the switch
                    for k in P_prev:
                        if k != "sheets":
                            Enet.setdefault(k, 0.0)
                restart = stops.is_corner(t)
                net_jump = self._net_jump = restart and key not in ev  # also for the heat the network gives the conductor
            if restart:
                # no extrapolated start value either: a switch may have opened, and the currents' rate with it
                dt = dt0
                x_prev = I_prev = z_prev = src_prev = None
                hist.corner(forget=True)
                if ctl is not None:
                    ctl.reset(dict(x=x, I=I))
            elif ctl is not None:
                ctl.accept(dict(x=x, I=I), h)
                dt = ctl.next_dt(h, r_lte, dt_try if h < dt_try else None)
            else:
                dt = dt_try * growth  # also after a step cut short to land: the proposal is what grows
            if record_all or stops.is_record(t):
                rec()
            for k, v in (("t", t), ("dt", h), ("I", I.copy()), ("V", V.copy()), ("z", z.copy()), ("Q", Q), ("Qtr", Qtr),
                         ("Wsrc", Wsrc), ("Wsrctr", Wsrctr), ("Dnum", Dnum), ("W", mult * self.energy_circuits(x, I)), ("P", dict(P_prev))):  # fmt: skip
                trace[k].append(v)
            if term:
                trace["IT"].append(net.terminal_current(t, z))
                trace["U"].append(net.terminal_voltage(V))
            if callback is not None:
                callback(self, dict(x=x, u=u, I=I, z=z, V=V, t=t))
            if thermal is not None and thermal.T_stop is not None and trace["Tmax"][-1] >= thermal.T_stop:
                if not (record_all or stops.is_record(t)):
                    rec()
                return dict(t=t, reason=f"an element reached T_stop = {thermal.T_stop:g} K")
            if report is not None and time.time() - t_last_ckpt > 120.0:
                t_last_ckpt = time.time()
                self.report_circuit_results(report, net, trace, x, loop.nsteps, loop.nrej, stats0, partial=True)
                report.checkpoint()
            return None

        loop.run(t, propose, attempt, commit, undo=undo, failed=failed, judge=None if ctl is None else (lambda res, h: ctl.ratio(dict(x=res[0][0], I=res[0][2]), h)), retry=retry,
                 state=lambda: dict(t=t, x=x.copy(), u=u.copy(), I=I.copy(), z=z.copy(), V=V.copy()))  # fmt: skip
        self.stopped = loop.stopped
        nsteps, nrej = loop.nsteps, loop.nrej
        if verbose:
            print(f"  run_circuit {t_start:g} -> {t_end:g} s: {nsteps} steps, {nnewt} Newton, {nrej} rejected, {time.time() - tw:.1f} s", flush=True)
        self.nsteps, self.nrej = nsteps, nrej
        self.last = dict(x=x, t=t, u=u, I=I, z=z, V=V, Q=Q, Qtr=Qtr, Wsrc=Wsrc, Wsrctr=Wsrctr, Dnum=Dnum, Enet=dict(Enet))
        self.trace = {k: (v if k in ("P", "z") else np.array(v)) for k, v in trace.items()}
        if report is not None:
            self.report_circuit_results(report, net, trace, x, nsteps, nrej, stats0)
            self.report_field_map(report, [*snaps, (t, x)])
        return out

    def report_circuit_results(self, rep, net, trace, x, nsteps, nrej, stats0, partial=False):
        """Currents, voltages, powers and energy books of a ``run_circuit`` against time."""
        t = np.array(trace["t"])
        Ic = np.array(trace["I"])
        Vc = np.array(trace["V"])
        rep.rec["excitation"] = []
        rep.rec["results"] = []
        show = np.unique(np.linspace(0, self.nc - 1, min(self.nc, 12)).round().astype(int))
        some = "" if len(show) == self.nc else f" ({len(show)} of {self.nc})"
        fixed = [c for c in range(self.nc) if c not in set(net.free)]
        if "IT" in trace:
            rep.add_excitation(t, {"terminal current (A)": np.array(trace["IT"])},
                               title="Terminal current of the network (prescribed while a supply drives it, a result otherwise)")  # fmt: skip
        if fixed:
            rep.add_excitation(t, {f"circuit {c} (A)": Ic[:, c] for c in fixed[:12]}, title="Prescribed circuit currents")
        if "IT" not in trace and not fixed:
            rep.add_excitation(np.arange(self.nc), {"I (A)": Ic[0]}, title="Nothing is prescribed: the circuit currents at the start", xlabel="circuit")
        rep.add_result("Circuit currents" + some, t, {f"circuit {c}": Ic[:, c] for c in show}, xlabel="t (s)", ylabel="A")
        rep.add_result("Circuit voltages" + some, t, {f"circuit {c}": Vc[:, c] for c in show}, xlabel="t (s)", ylabel="V",
                       note="V I is the power into the field model.")  # fmt: skip
        if "IT" in trace:
            rep.add_result("Terminal", t, {"terminal current (A)": np.array(trace["IT"]), "terminal voltage (V)": np.array(trace["U"])}, xlabel="t (s)")
        names = sorted({k for P in trace["P"] for k in P})
        rep.add_result("Dissipated power", t, {k: np.array([P.get(k, 0.0) for P in trace["P"]]) for k in names}, xlabel="t (s)", ylabel="W")
        second = getattr(self, "scheme", "euler") == "bdf2"  # then the rectangle books mean nothing
        books = {"sheet loss Qtr (trapezoid book)": trace["Qtr"], "magnetic energy W": trace["W"]}
        if second:
            books["through the terminals Wsrctr (trapezoid book)"] = trace["Wsrctr"]
        else:
            books.update({"sheet loss Q (rectangle book: dt x power at the end of the step)": trace["Q"], "through the terminals Wsrc (rectangle book)": trace["Wsrc"]})
        rep.add_result("Energy books", t, books, xlabel="t (s)", ylabel="J",
                       note="Totals of the network (modelled circuits times its multiplicity)." + (" Second-order time integration: trapezoid books only." if second else ""))  # fmt: skip
        rep.rec["counters"] = dict(steps=nsteps, rejected_steps=nrej, **{k: self.stats[k] - stats0[k] for k in self.stats})
        rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[model] ")]
        rep.add_scalar("[model] sheet loss, trapezoid book" + (" (so far)" if partial else ""), float(trace["Qtr"][-1]), "J")
        rep.add_scalar("[model] time reached", float(t[-1]), "s")
        self._report_thermal(rep, trace, partial)

    def record(self, x, t, u, Q, Qel, Wsrc):
        r = dict(t=t, x=x.copy(), u=u.copy(), I=x[self.n_int :].copy(), Q=Q * self.n_copies, Qel=Qel.copy(),
                 Wsrc=Wsrc * self.n_copies, W=self.energy(x))  # fmt: skip
        if self.iron is not None:  # the state of the step just accepted
            r["Wtot"] = self.energy_total(x, self.iron.state)
        if getattr(self, "thermal", None) is not None:
            r["T"] = self.thermal.T_elem.copy()
        if self.ap is not None:
            r["C"] = self.harmonics(x, iron_state=None if self.iron is None else self.iron.state)
        return r

    # ------------------------------------------------------------------------------------------- run report
    def report_setup(self, rep, stepping=None):
        """Describe the model in a run report: geometry, material laws, solver settings."""
        sheets = {}
        for k, sh in enumerate(self.sheets):
            el = np.nonzero(self.esheet == k)[0]
            # a legend entry per group while they are few; otherwise per sheet law
            key = (f"group {sh.group}" if self.ng <= 12 else f"conductor ({self.ns} sheets in {self.ng} groups)") + (
                f" ({type(sh.law).__name__})" if len(self.law_of) > 1 else "")
            sheets.setdefault(key, []).append(self.E[el].reshape(-1, 2, 2))
        sheets = {k: np.concatenate(v) for k, v in sheets.items()}
        axi = self.metric.axisym
        polys = points = None
        iron_params = {}
        if self.iron is not None:  # conductor and iron in ONE figure, to scale
            me = self.iron.mesh
            sheets["iron-air interface (boundary elements)"] = me.p[me.iface]
            fe = self.iron
            is_pm = np.isin(me.region, fe.magnet_regions)
            polys = {}
            if np.any(~is_pm):
                polys["iron (finite elements)"] = list(me.p[me.tri[~is_pm][:20000]])
            if np.any(is_pm):
                polys["permanent magnets (finite elements)"] = list(me.p[me.tri[is_pm][:20000]])
                # an arrow per magnet region: from its centroid along the mean remanence, a third of its size long
                arrows = []
                for r in fe.magnet_regions:
                    el = fe.rsel[r]
                    c = np.average(me.p[me.tri[el]].mean(axis=1), axis=0, weights=fe.area[el])
                    b = np.average(fe.Brem[el], axis=0, weights=fe.area[el])
                    if np.linalg.norm(b) > 0.0:
                        d = 0.35 * np.sqrt(fe.area[el].sum()) * b / np.linalg.norm(b)
                        arrows += [np.array([c - d, c + d]), np.array([c + d, c + d - 0.4 * d + 0.25 * np.array([-d[1], d[0]])]),
                                   np.array([c + d, c + d - 0.4 * d - 0.25 * np.array([-d[1], d[0]])])]  # fmt: skip
                if arrows:
                    sheets["magnetisation of each magnet region (arrow along Br)"] = np.array(arrows)
            points = {"held nodes (potential = 0)": me.p[me.dir_nodes]} if len(me.dir_nodes) else None
            iron_params = dict(iron=dict(metric=fe.metric.name, triangles=len(me.tri), nodes=len(me.p), free_nodes=fe.nf, interface_edges=fe.Nb,
                                         held_nodes=len(me.dir_nodes), images=[list(tm) for tm in fe.images.terms],
                                         regions={str(r): law.name for r, law in list(fe.laws.items())[:200]}, magnet_regions=fe.magnet_regions[:200],
                                         magnet_scale="a function of time" if fe.magnet_scale is not None else None))  # fmt: skip
        what = "conductor and iron" if self.iron is not None else "conductor"
        rep.add_geometry_2d(sheets, polys, points, title=f"Meridional section (x = z, y = r), {what}: fundamental domain, to scale" if axi
                            else f"Cross-section, {what}: fundamental domain, to scale", params=dict(
            metric=self.metric.name, **(dict(ring_kernel_gauss_order=self.metric.order, ring_kernel_graded=self.metric.graded) if axi else {}),
            sheets=[dict(tag=sh.tag, p1=sh.p1, p2=sh.p2, ne=sh.ne, grade=sh.grade, group=sh.group, face=getattr(sh, "face", 1), law=type(sh.law).__name__) for sh in self.sheets[:400]],
            sheets_listed=min(len(self.sheets), 400), sheets_total=len(self.sheets), groups=self.groups[:400], **iron_params,
            images=[list(tm) for tm in self.images.maps], aperture=None if self.ap is None else {k: self.ap[k] for k in ("x0", "y0", "R_ref")}))  # fmt: skip
        for law in self.law_of.values():
            n_el = len(self.law_elems[id(law)])
            rep.add_material(law, role=f"sheet law of {n_el} elements")
        if self.iron is not None:
            fe = self.iron
            seen = {}
            for r, law in fe.laws.items():  # one entry per law, however many regions share it
                seen.setdefault(id(law), (law, []))[1].append(r)
            for law, regs in list(seen.values())[:40]:
                where = "" if len(fe.laws) == 1 else f", region{'s' if len(regs) > 1 else ''} {', '.join(str(r) for r in regs[:12])}"
                two = hasattr(law, "along")  # an anisotropic law: one curve along its axis, one across
                rep.add_material(law, role=("permanent magnet" if regs[0] in fe.magnet_regions else "anisotropic iron law" if two else "iron B-H curve") + where)
        rep.add_solver_settings(dict(
            formulation="thin conical bands revolved about the axis, stream function per band (K = dg/ds), Galerkin ring-kernel integral "
            "equation with the circumference 2 pi r as element weight; totals (V, H, J)" if axi
            else "thin sheets, stream function per sheet (K = dg/ds), Galerkin log-kernel integral equation, per unit length",
            unknowns=self.N, elements=self.Ne, sheets=self.ns, groups=self.ng, images=self.n_copies,
            time_integration="variable-step BDF2 (second order); an implicit Euler step at the start and after every breakpoint" if (stepping or {}).get("scheme") == "bdf2" else "implicit Euler",
            nonlinear="Newton with backtracking line search, step capped at |dK| <= 2 Kc",
            critical_current_field_dependence=("in the Newton Jacobian (self field)" if self.jc_newton and self.jc_field_dep
                                               else "lagged, fixed-point iteration per step" if self.jc_field_dep else "none"),
            linear_solver="dense double-precision solve of the scaled Newton matrix, every iteration" if self.linear == "direct"
            else "flexible GMRES on the exact Jacobian (matrix-free, double precision) to a relative true residual eta, "
            "preconditioned by a single-precision inverse of an earlier Newton matrix; dense double-precision solve where "
            "single precision cannot invert the matrix (counters: direct_solves, poor_preconditioners)",
            linear_solver_settings=dict(self.krylov, linear=self.linear),
            compression=None if not self.compressed else dict(
                operators="M and the self-field operators as H-matrices (adaptive cross approximation, near field stored), one per image term",
                M=self.M.info(), field=None if not hasattr(self.Bxo, "info") else dict(Bxo=self.Bxo.info(), Byo=self.Byo.info()),
                linear_solver="flexible GMRES on the exact Jacobian (H-matrix products), preconditioned by "
                + (f"a hierarchical factorisation of the system with all of M (linalg.hodlr: recursive bisection, low-rank blocks between "
                   f"the halves to {self.pc_options['tol']:g}, Woodbury recursion; group and circuit rows by a dense Schur complement)" if self.pc == "hlu"
                   else "the system with M replaced by its near field plus the far field of the uniform sheet currents (sparse LU of the internal "
                   "unknowns, dense Schur complement of the sheet currents)" if self._sheet_modes() else "the system with M replaced by its near field (sparse LU)"),
                preconditioner="hlu" if self.pc == "hlu" else "near", hierarchical_factorisation=None if self._hodlr is None else self._hodlr.info(),
                sheet_modes_in_preconditioner=self.pc != "hlu" and self._sheet_modes(), settings=dict(self.krylov_compressed)),
            iron=None if self.iron is None else dict(
                formulation="P1 finite elements in the iron (total potential, nu(|B|^2)) coupled to collocation boundary elements on the "
                "iron-air interface; solved to convergence at every residual evaluation of the sheet solver; its linearization is a "
                "low-rank term of the sheet solver's Jacobian", newton_tolerance=self.iron.tol, setup_time_s=round(self.iron.setup_s, 3)),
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
            rep.add_excitation(t, {"Bz (T)": Bx} if self.metric.axisym else {"Bx (T)": Bx, "By (T)": By}, title="Uniform applied field")
        unit = "J, full magnet" if self.metric.axisym else "J/m, full cross-section"
        if getattr(self, "scheme", "euler") == "bdf2":
            rep.add_result("Loss", t, {"Qtr: trapezoid book": trace["Qtr"]}, xlabel="t (s)", ylabel=unit,
                           note="Second-order time integration: the trapezoid book is the loss.")  # fmt: skip
        else:
            rep.add_result("Loss", t, {"Qtr: trapezoid book": trace["Qtr"], "Q: rectangle book (dt x power at the end of the step)": trace["Q"]},
                           xlabel="t (s)", ylabel=unit, note="The two differ where the steps are too long for the loss; neither is reliably the closer one.")  # fmt: skip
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
        if self.iron is not None:
            rep.rec["counters"].update({f"iron_{k}": v for k, v in self.iron.stats.items()})
            b = np.sqrt(self.iron.state["b2"])
            rep.add_result("Field in the iron at the last time", np.sort(b), {"|B| per triangle, sorted (T)": np.arange(1, len(b) + 1) / len(b)},
                           xlabel="|B| (T)", ylabel="fraction of triangles below")  # fmt: skip
        rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[model] ")]
        if self.iron is not None and self.iron.magnet_regions:
            wp = self.iron.magnet_working_point(self.iron.state)
            rep.add_scalar("[model] lowest mu0 H along the magnetisation in a magnet, at the last time (compare with the knee of the grade)",
                           min(v["mu0_H_parallel_T"][0] for v in wp.values()), "T")  # fmt: skip
            rep.add_scalar("[model] lowest B along the magnetisation in a magnet, at the last time", min(v["B_parallel_T"][0] for v in wp.values()), "T")
        rep.add_scalar("[model] loss, trapezoid book" + (" (so far)" if partial else ""), float(trace["Qtr"][-1]), "J" if self.metric.axisym else "J/m")
        rep.add_scalar("[model] time reached", float(t[-1]), "s")
        self._report_thermal(rep, trace, partial)

    # ------------------------------------------------------------------------------------------- post
    def energy(self, x):
        """Magnetic energy of the full cross-section: per unit length (J/m), or of the whole magnet (J) in the
        axisymmetric metric."""
        return 0.5 * float(x @ (self.M @ x)) * self.n_copies

    def shielded_state(self, I_groups, t=0.0):
        """Fully screened (E = 0) state carrying the group currents: [M C^T; C 0][x; u] = [0; I]. With iron:
        M plus the iron's contribution linearised at zero field (exact for linear iron)."""
        if self.compressed:
            raise NotImplementedError("shielded_state forms M densely; with compress= start a run from x0=None, which projects onto the group currents")
        A = np.zeros((self.N + self.ng, self.N + self.ng))
        A[: self.N, : self.N] = self.M
        if self.iron is not None:
            st = self.iron.solve(np.zeros(self.Ne))
            A[: self.N, : self.N] += self._iron_term(self.iron.linearization(st, rel_change=0.0))[2]
        A[: self.N, self.N :] = self.C.T.toarray()
        A[self.N :, : self.N] = self.C.toarray()
        rhs = np.concatenate([np.zeros(self.N), I_groups])
        x = sla.solve(A, rhs, check_finite=False, overwrite_a=True)[: self.N]
        if self.iron is not None:
            self.iron.state = self.iron_state(x, t)
        return x

    def energy_total(self, x, iron_state=None, t=0.0):
        """Magnetic energy (full cross-section, or the whole magnet in axisymmetry) including the iron:
        W = 1/2 int A J, with A including the iron's reaction, + int_iron (w(B) - B.H / 2). Without iron this
        is ``energy``. Not meaningful with an applied field (its sources are not in the model)."""
        W = 0.5 * float(x @ (self.M @ x))
        if self.iron is not None:
            st = iron_state if iron_state is not None else self.iron_state(x, t)
            W += 0.5 * float((self.Dx @ x) @ self.iron.Ar_sheets(st)) + self.iron.iron_energy_correction(st)
        return W * self.n_copies

    def inductance_uniform(self, chunk_bytes=2e8):
        """Energy-consistent circuit inductances (H/m, times the groups' ``ell``; H in the axisymmetric metric,
        where ``ell`` stays 1) of uniform sheet currents:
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

    def harmonics(self, x, nmax=15, iron_state=None):
        """B_n + i A_n (T) at R_ref, n = 1..nmax (European convention B_y + i B_x = sum (B_n + i A_n)
        (z/R)^(n-1)), of the sheet currents and, if the model has iron, of the iron's reaction to them
        (``iron_state``: its state for x; computed if not given). The applied field is not included, and since
        a uniform applied field is an n = 1 term that rescales every normalised harmonic, the call is refused
        when one is set.

        Mirror images force terms to zero identically, whatever the conductor does, and which ones depends on
        the symmetry AND on where the aperture sits. Comparing a forced zero with a measurement is not a
        comparison. Verified in tests/unit/test_em2d_model.py (b = real part, a = imaginary part):
          half_odd_x, aperture on the mirror plane     b1, a2, b3, a4, ... survive; a1, b2, a3, b4, ... vanish
          half_even_x, aperture on the mirror plane    a1, b2, a3, b4, ... survive; b1, a2, b3, a4, ... vanish
          quarter_odd, aperture at the centre          only a2, a4, a6, ... survive
          quarter_odd, aperture on y = 0 off-centre    all a_n survive, every b_n vanishes"""
        if self.metric.axisym:
            raise NotImplementedError("harmonics are Cartesian; use bz_axis / field_at / psi_at")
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
        if self.iron is not None:
            bxi, byi = self.iron.B_points(iron_state if iron_state is not None else self.iron_state(x), self.ap["px"], self.ap["py"])
            bx, by = bx + bxi, by + byi
        c = np.fft.fft(by + 1j * bx) / len(bx)
        return c[:nmax]

    def moment(self, x):
        """Magnetic moment per unit length (A m) of the full cross-section: m = (int y J, -int x J)."""
        if self.metric.axisym:
            raise NotImplementedError("the moment per unit length is Cartesian; use moment_z (A m^2)")
        K = self.Dx @ x
        mx = 0.0
        my = 0.0
        for a, b, c, d, sg in self.images.maps:
            mx += sg * np.sum((c * self.xc + d * self.yc) * K * self.h)
            my += -sg * np.sum((a * self.xc + b * self.yc) * K * self.h)
        return np.array([mx, my])

    # ------------------------------------------------------------------------- axisymmetric post-processing
    # What is measured on a solenoid instead of harmonics: the field on the axis, the field at a point, the flux
    # function, the total moment. The operators are built per call (a handful of points), not kept.
    def _require_axi(self, what):
        if not self.metric.axisym:
            raise NotImplementedError(f"{what} is axisymmetric; this model was built with metric='cart'")

    def _iron_for_post(self, x, t, iron_state):
        if iron_state is not None:
            return iron_state
        if t is None and (self.Bext is not None or self.aext is not None):
            raise ValueError("this model has iron and an applied field: give t (the iron's state depends on the applied field) or iron_state")
        return self.iron_state(x, 0.0 if t is None else t)

    def field_at(self, x, pz, pr, t=None, iron_state=None):
        """The field at arbitrary points IN THE AIR (T): (Bz, Br) at (z, r) in the axisymmetric metric, (Bx, By)
        at (x, y) in the Cartesian one. The field of the sheet currents (images included), of the iron's reaction
        if the model has iron (at ``iron_state``, computed for x if not given), and, if a time ``t`` is given, the
        applied field at that time (``Bext``, and ``aext`` differentiated numerically). Points on the axis are
        allowed (r = 0); there the field of ``aext`` is not added (it is formed as (1/r) d(r A)/dr). Inside the
        iron use ``iron.B_iron``.

        Sheets and iron are compiled sums (``kernels.pointsum2d``): no matrix of points x elements is formed.
        Up to some 2e7 pairs (points x elements x images) the sum is direct. Beyond, with at least 20 000
        points, the points are clustered and the far sources interpolated per box (``kernels.cluster2d``,
        0.116.0), to the relative tolerance ``self.post_tol`` (1e-8 of the largest value; None: always the
        direct sum, which is the reference). For the field's derivatives, ``field_derivatives``."""
        pz, pr = np.broadcast_arrays(np.atleast_1d(np.asarray(pz, float)), np.atleast_1d(np.asarray(pr, float)))
        shape = pz.shape
        pz, pr = pz.ravel(), pr.ravel()
        b1, b2, _ = self.metric.B_sum(pz, pr, self.E, self.images, self.Dx @ x, tol=self.post_tol)
        B1, B2 = MU0 * b1, MU0 * b2
        if self.iron is not None:
            bi1, bi2, _ = self.iron_at_points([self._iron_for_post(x, t, iron_state)], pz, pr, potential=False)
            B1, B2 = B1 + bi1[:, 0], B2 + bi2[:, 0]
        if t is not None:
            if self.Bext is not None:
                e1, e2 = self.Bext(t)
                B1, B2 = B1 + e1, B2 + e2  # in axisymmetry e2 is 0 (A_uniform refuses anything else)
            if self.aext is not None and hasattr(self.aext, "B"):  # a table: its own flux density
                a1, a2 = self.aext.B(t, pz, pr)
                B1, B2 = B1 + a1, B2 + a2
            elif self.aext is not None and self.metric.axisym:  # B_z = (1/r) dpsi/dr, B_r = -(1/r) dpsi/dz by central differences
                d = 1e-6 * max(1.0, float(np.max(pr)))
                psi = lambda z, r: r * np.asarray(self.aext(t, z, r), float)
                rr = np.where(pr > 0.0, pr, 1.0)
                B1 = B1 + np.where(pr > 0.0, (psi(pz, rr + d) - psi(pz, rr - d)) / (2 * d) / rr, 0.0)
                B2 = B2 - np.where(pr > 0.0, (psi(pz + d, rr) - psi(pz - d, rr)) / (2 * d) / rr, 0.0)
            elif self.aext is not None:  # B_x = dA/dy, B_y = -dA/dx by central differences
                d = 1e-6 * max(1.0, float(np.max(np.abs(np.concatenate([pz, pr])))))
                A = lambda px_, py_: np.asarray(self.aext(t, px_, py_), float)
                B1 = B1 + (A(pz, pr + d) - A(pz, pr - d)) / (2 * d)
                B2 = B2 - (A(pz + d, pr) - A(pz - d, pr)) / (2 * d)
        return B1.reshape(shape), B2.reshape(shape)

    def iron_at_points(self, states, px, py, field=True, potential=True):
        """The iron's reaction at points in the air for several iron states: (B1, B2, potential), each
        (points, states); what is not asked for is zero. Direct compiled sums, or clustered beyond some 2e7
        pairs (``field_at``; ``self.post_tol``)."""
        fe = self.iron
        px, py = np.ascontiguousarray(px, float).ravel(), np.ascontiguousarray(py, float).ravel()
        if self.post_tol is not None and cluster2d.worth(len(px), fe.Nb * len(fe._maps)):
            f = cluster2d.iron_axi_field if self.metric.axisym else cluster2d.iron_cart_field
            return f(fe, states, px, py, field, potential, tol=self.post_tol)
        if not self.metric.axisym:
            return pointsum2d.iron_cart_field(fe, states, px, py, field=field, potential=potential)
        out = np.zeros((3, len(px), len(states)))
        for k, st in enumerate(states):
            if field:
                out[0, :, k], out[1, :, k] = pointsum2d.iron_axi_field(fe, st, px, py)
            if potential:
                out[2, :, k] = pointsum2d.iron_axi_psi(fe, st, px, py)
        return out[0], out[1], out[2]

    def field_derivatives(self, x, px, py, order=8, t=None, iron_state=None, **kw):
        """B and all its spatial derivatives to ``order`` at the points (px, py) in the air, exact derivatives of
        the kernels (``em2d.derivatives``). Cartesian: a ``FieldDerivatives2D`` (the Taylor coefficients of
        B_y + i B_x about each point, closed forms, no tolerance). Axisymmetric: the points are (z, r) and the
        result is the 3D ``em3d.derivatives.FieldDerivatives`` at (r, 0, z). Points too near a sheet or the iron
        for an order are refused (NaN, mask, warning). ``kw``: guard; in axisymmetry also tol, relative_to."""
        from .derivatives import field_derivatives

        return field_derivatives(self, x, px, py, order=order, t=t, iron_state=iron_state, **kw)

    def field_derivatives_3d(self, x, X, order=8, t=None, iron_state=None, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), **kw):
        """Axisymmetric only: B and its derivatives at points X (n, 3) anywhere in space, in the frame of X, in
        which the model's axis is ``axis`` through ``origin`` (default z). A 3D ``FieldDerivatives``; its
        ``rotated(Q)`` gives another frame. See ``em2d.derivatives.field_derivatives_3d``."""
        from .derivatives import field_derivatives_3d

        return field_derivatives_3d(self, x, X, order=order, t=t, iron_state=iron_state, origin=origin, axis=axis, **kw)

    def bz_axis(self, x, z, t=None, iron_state=None):
        """B_z (T) on the axis: what a Hall probe in the bore of a solenoid reads."""
        self._require_axi("bz_axis")
        z = np.atleast_1d(np.asarray(z, float))
        return self.field_at(x, z, np.zeros_like(z), t=t, iron_state=iron_state)[0]

    def psi_at(self, x, pz, pr, iron_state=None):
        """psi = r A_theta (T m^2 per radian) of the sheet currents and of the iron's reaction to them (points
        in the air): its contours are the field lines, and 2 pi psi is the flux through the circle of radius
        pr at pz. The applied field is not included. The iron's part is a compiled sum (``pointsum2d.iron_axi_psi``,
        0.115.1; ``Iron.A_points`` forms the points x edges matrices and was 60 times slower on a field-line map)."""
        self._require_axi("psi_at")
        pz, pr = np.broadcast_arrays(np.atleast_1d(np.asarray(pz, float)), np.atleast_1d(np.asarray(pr, float)))
        psi = MU0 * self.metric.B_sum(pz.ravel(), pr.ravel(), self.E, self.images, self.Dx @ x, potential=True, tol=self.post_tol)[2]
        if self.iron is not None:
            if iron_state is None and (self.Bext is not None or self.aext is not None):
                raise ValueError("psi_at with iron and an applied field: give iron_state (model.iron_state(x, t))")
            psi = psi + self.iron_at_points([iron_state if iron_state is not None else self.iron_state(x)], pz.ravel(), pr.ravel(), field=False)[2][:, 0]
        return psi.reshape(pz.shape)

    def moment_z(self, x):
        """Axial magnetic moment (A m^2) of the FULL magnet: m_z = int pi r^2 dI = sum pi r_c^2 K h. A total,
        not a density. A mirror in z does not change r, so the images contribute sum(sign) times the moment of
        the fundamental domain: 2 for half_even_x, 0 for half_odd_x (a pair driven in opposition has none)."""
        self._require_axi("moment_z")
        sg = sum(g for _, g in ring.axi_terms(self.images))
        return sg * float(np.sum(np.pi * self.yc**2 * (self.Dx @ x) * self.h))
