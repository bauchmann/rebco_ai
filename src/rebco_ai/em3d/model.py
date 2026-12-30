"""The 3D stream-function model of thin sheets: ``Model3D``.

Unknown: T (A) at the nodes of a triangulated surface; K = grad_s T x n (A/m). Faraday's law tested with the
basis currents w_i = grad phi_i x n (Galerkin):

    d/dt [ M T + sum_c b_c B_c(t) ] + F(T) = 0
    M    inductance matrix (H), ``operators.inductance_dense``
    F_i  = sum_e A_e (E(|K_e|) / |K_e|) grad T . grad phi_i          the sheet law, isotropic in the sheet
    b_c,i = int phi_i n_c dS                                         flux of a unit field along c through phi_i

for a uniform applied field B(t) (T). T is zero on the rim of every sheet and one unknown on each hole; a hole's
row also carries the flux through the hole itself (its area vector), since T is constant across it.

Sheet laws are those of the 2D solver (``conductors.sheet``): they give E(K) and its slope for the magnitude of
K, and Kc from the field. Time integration, loss books and the Newton iteration follow ``em2d``: implicit Euler
or BDF2, the trapezoid book ``Qtr`` and the rectangle book ``Q``, damping on the change of K against Kc and
backtracking on the residual.

Ported from ``striation/surfT.py`` (``SurfaceMesh.resistive``, ``ramp``). In SI units here; the research code
is dimensionless (lengths / a, T / (Kc a), H / Kc, t / (mu0 Kc a / Ec)), which this reproduces with Kc = 1 A/m,
Ec = mu0 V/m and lengths in metres. What is not here yet: mirror and periodic images, transport current,
compressed operators, Kc from the SELF field (the applied field is in Kc), contacts, iron.
"""

import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from ..conductors import sheet as _sheet
from ..conductors.tape import law_of
from ..kernels import tet3d, tri3d
from ..linalg.factor import factor_work, factorize, splu, splu_symmetric
from ..linalg.fixedpoint import alternate
from ..linalg.gmres import fgmres
from ..linalg.linesearch import backtrack
from ..linalg.pdnewton import DualState
from ..linalg.precond import KeptPreconditioner
from ..linalg.runloop import History, RunLoop, Stops
from ..linalg.stepctl import LTEController
from ..linalg.threads import resolve as resolve_threads
from . import mortar, operators
from .compressed import CompressedInductance
from .field import SheetField, TetField
from .mixed import MixedCompressed, MixedDense

MU0 = operators.MU0

__all__ = ["Model3D"]


_field_dependent = _sheet.depends_on_field  # one answer for 2D and 3D since 0.122.14 (its text says what differed)


class _NetBorder:
    """The border of ``Model3D._newton`` for a circuit network: the currents of the circuits in ``net.free`` and the
    network's unknowns z, with the network's rows. Holds the currents Ic (nc,: terminals, driven electrodes,
    sources), z, the circuit voltages V and the rows at the present iterate."""

    def __init__(self, m, net, t, he, I_presc, I_old, z_old, I_guess, z_guess, x_old, source_flux_rate, I_last=None):
        self.m, self.net, self.t, self.he, self.x_old, self.source_flux_rate = m, net, t, he, x_old, source_flux_rate
        self.I_last = None if I_last is None else np.asarray(I_last, float)
        self.fc = [int(c) for c in net.free]
        self.nf, self.nz = len(self.fc), int(net.nz)
        self.I_old = np.asarray(I_old, float)
        self.Ic = np.array(I_presc, float)
        self.Ic[self.fc] = (self.I_old if I_guess is None else np.asarray(I_guess, float))[self.fc]
        self.z_old = np.asarray(z_old, float).reshape(self.nz)
        self.z = np.array(self.z_old if z_guess is None else z_guess, float).reshape(self.nz)
        self.eidx = np.array([el["index"] for el in m.driven], int)
        self.V = self.rows = self.dI = self.dz = self.dB = None
        self.scale_I = 0.0

    def start(self, x_old, x_last, x_guess, rhs0, dt):
        m, N, nt = self.m, self.m.N, self.m.nt
        x = np.array(x_last if x_guess is None else x_guess, float)
        if m._Mcol is None:  # Mall e_k for the terminals: their inductive coupling to everything
            m._Mcol = np.zeros((len(x), nt))
            for k in range(nt):
                e_ = np.zeros(len(x))
                e_[N + k] = 1.0
                m._Mcol[:, k] = m.Mv(e_)
        self.dB = rhs0  # the applied field's and the other fluxes' (the iron's) rate
        x = x.copy()
        x[N:] = self.Ic[:nt]
        self.scale_I = max(float(np.max(np.abs(self.Ic), initial=0.0)), float(np.max(np.abs(self.I_old), initial=0.0)), float(m.kc[m.stiff].max(initial=0.0)) * float(np.sqrt(m.mesh.area.sum())), 1e-12)
        if not m.net_start or x_guess is None or self.I_last is None or not len(m.predictor_fractions):
            return x
        # ``Model3D._start``'s rule for a step with a network (``net_start``, 0.122.47, off until measured at
        # production size): on the line from the last state to the extrapolated one, of the sheet currents and of
        # the free currents alike, the point with the smallest field residual. The prescribed currents are at
        # their new values on the whole line.
        I1, I0 = self.Ic, self.Ic.copy()
        I0[self.fc] = self.I_last[self.fc]
        x0 = np.array(x_last, float)
        x0[N:] = I0[:nt]
        d = x - x0
        if not np.any(d) and not np.any(I1 != I0):
            return x
        M0 = m.Mv(x0 - x_old) / dt if np.any(x0 != x_old) else 0.0
        Md = m.Mv(d) / dt
        best = None
        for th in m.predictor_fractions:
            xt, It = x0 + th * d, I0 + th * (I1 - I0)
            f = float(np.linalg.norm((M0 + th * Md + m._F(m.law(m.g(xt))[0]) + self._rhs(It) + m._lin(xt))[:N]))
            if best is None or f < best[0]:
                best = (f, xt, It)
        self.Ic = best[2]
        return best[1]

    def _voltages(self, r, xx, II):
        m, he = self.m, self.he
        N, nt, ne, ns = m.N, m.nt, len(m.driven), len(m.sources)
        V = (m.Llump @ (II - self.I_old)) / he
        V[:nt] += r[N:]
        if ne:
            V[nt : nt + ne] += xx[self.eidx]
        if ns:
            V[nt + ne :] += m.src_phi.T @ (xx - self.x_old) / he
            if self.source_flux_rate is not None:  # of fluxes that are not the model's own (the iron's), through the source coils
                V[nt + ne :] += self.source_flux_rate
        return V

    def _rhs(self, II):
        m, he = self.m, self.he
        nt, ne, ns = m.nt, len(m.driven), len(m.sources)
        out = self.dB.copy()
        if ns:
            out = out + m.src_phi @ (II[nt + ne :] - self.I_old[nt + ne :]) / he
        if ne:
            out = out + m.inj @ II[nt : nt + ne]
        return out

    def res(self, x, Mx):
        """The field residual at x with the present currents, and with it the circuit voltages and the network's rows."""
        m, N = self.m, self.m.N
        F, J, s_, E = m.resistive(x)
        rhs0 = self._rhs(self.Ic)
        r = Mx + F + rhs0 + m._lin(x)
        scale = float(np.linalg.norm(Mx[:N]) + np.linalg.norm(F[:N]) + np.linalg.norm(rhs0[:N]))
        self.V = self._voltages(r, x, self.Ic)
        self.rows = self.net.rows(self.t, self.he, self.V, self.Ic, self.z, self.z_old)
        self.terms = (Mx, F, rhs0, 0.0 if m.Lin is None else m._absLin @ np.abs(x))
        self.x = x
        return r, J, s_, E, scale

    def at_rounding(self, r, tol=1e-10):
        """The field residual r of the last ``res`` is at rounding (``Model3D._residual_at_rounding``, the plain
        step's test), and so is every row of the network: below tol of the size of the row's own terms, which is
        that of the circuit voltages (the sum of the sizes of what each is made of), the currents and z, each
        times the size of the row's derivative. A row whose terms are all zero passes only with a residual of
        exactly zero."""
        m, he = self.m, self.he
        if not m._residual_at_rounding(r, self.terms, tol):
            return False
        r3, jV, jI, jz = self.rows
        if not len(r3):
            return True
        N, nt, ne, ns = m.N, m.nt, len(m.driven), len(m.sources)
        Va = (np.abs(m.Llump) @ np.abs(self.Ic - self.I_old)) / he
        if nt:
            Va[:nt] += sum(np.abs(np.asarray(q)[N:]) for q in self.terms if np.ndim(q))
        if ne:
            Va[nt : nt + ne] += np.abs(self.x[self.eidx])
        if ns:
            Va[nt + ne :] += np.abs(m.src_phi).T @ np.abs(self.x - self.x_old) / he
            if self.source_flux_rate is not None:
                Va[nt + ne :] += np.abs(self.source_flux_rate)
        size = np.abs(jV) @ Va + np.abs(jI) @ np.abs(self.Ic) + (np.abs(jz) @ np.abs(self.z) if self.nz else 0.0)
        return bool(np.all(np.abs(r3) <= tol * size))

    def solve(self, dxf, r, J, f0, f_prev):
        """The bordered system: fills dxf and keeps the updates of the currents and of z."""
        m, he, fc, nf, nz, eidx = self.m, self.he, self.fc, self.nf, self.nz, self.eidx
        N, nt, ne, ns = m.N, m.nt, len(m.driven), len(m.sources)
        r3, jV, jI, jz = self.rows
        Jn = m._jac(J)
        Jfull = J if m.Lin is None else (J + m.Lin).tocsr()
        # the border: d(field residual) / d(free currents), d(circuit voltages) / d(unknowns, free currents)
        Bc = np.zeros((N, nf))
        dVdI = np.tile((m.Llump[:, fc] / he)[:, :], 1)
        for j, c in enumerate(fc):
            if c < nt:
                col = m._Mcol[:, c] / he + np.asarray(Jfull[:, N + c].todense()).ravel()
                Bc[:, j] = col[:N]
                dVdI[:nt, j] += col[N:]
                if ns:
                    dVdI[nt + ne :, j] += m.src_phi[N + c, :] / he
            elif c < nt + ne:
                col = np.asarray(m.inj[:, c - nt].todense()).ravel()
                Bc[:, j] = col[:N]
                dVdI[:nt, j] += col[N:]
            else:
                col = m.src_phi[:, c - nt - ne] / he
                Bc[:, j] = col[:N]
                dVdI[:nt, j] += col[N:]

        def dVdx(v):  # (nc, k) for v (N, k): the circuit voltages' change with the unknowns
            v = v.reshape(N, -1)
            out = np.zeros((m.nc, v.shape[1]))
            if nt:
                out[:nt] = m._Mcol[:N, :].T @ v / he + (Jfull[N:, :N] @ v)
            if ne:
                out[nt : nt + ne] = v[eidx]
            if ns:
                out[nt + ne :] = m.src_phi[:N].T @ v / he
            return out

        y0 = m._solve(he, Jn, -r[:N], f0 / f_prev if f_prev else None)
        Y = np.column_stack([m._solve(he, Jn, Bc[:, j], eta=1e-8) for j in range(nf)]) if nf else np.zeros((N, 0))
        S3 = np.hstack([jV @ (dVdI - dVdx(Y)) + jI[:, fc], jz]) if nf + nz else np.zeros((0, 0))
        rhs3 = -r3 - (jV @ dVdx(y0)).ravel()
        dq = np.linalg.solve(S3, rhs3) if nf + nz else np.zeros(0)
        self.dI, self.dz = np.zeros(m.nc), dq[nf:]
        self.dI[fc] = dq[:nf]
        dxf[:N] = y0 - Y @ dq[:nf]
        dxf[N:] = self.dI[:nt]

    def update(self, lam, tol):
        """Take the fraction lam of the currents' and z's update; says whether the full one was small."""
        self.Ic, self.z = self.Ic + lam * self.dI, self.z + lam * self.dz
        self.scale_I = max(self.scale_I, float(np.max(np.abs(self.Ic), initial=0.0)), float(np.max(np.abs(self.z), initial=0.0)))  # the currents may start at zero
        return max(float(np.max(np.abs(self.dI), initial=0.0)), float(np.max(np.abs(self.dz), initial=0.0))) < max(tol, 1e-10) * self.scale_I


class Model3D:
    """mesh: ``SurfaceMesh``. law: a sheet law (``conductors.sheet``), or {region: law}.
    images: [(R, t, s)] with T(R x + t) = s T(x), from ``linalg.hmat_point.periodic_images`` / ``mirror_images``
    / ``sector_images`` (rotations about an axis: one sector of a multipole; sheets and iron, no volume conductor), joined by
    ``combine_images`` (default: none). The mesh is then the fundamental domain; energies, losses and moments
    are of that domain. A uniform applied field must have the symmetry of rotated images (``run`` checks it).
    far_points, near_factor: the far field of a triangle (DECISIONS D42). Default: 6 quadrature points per triangle
    and the exact pair integrals within 2 longest edges, in the inductance (dense and compressed) and in the field
    for Kc(B): 4e-7 to 7e-7 from the inductance with every pair integrated. ``far_points=1``: one point at the
    centroid and exact within 4 edges, the operator of every version up to 0.100.1 (2.4e-4 to 4.4e-4), for
    reproducing a number computed with it. ``near_factor`` alone moves the exact part (1.0 with six points:
    5e-5 to 1.2e-4 for a tenth of the old default's near pairs, where memory is the limit). With ``volume=`` one
    point. ``compress=dict(far_points=)`` and ``field=dict(far_points=, near_factor=)`` set one part only.
    self_term, sub_factor: see ``operators.laplace_dense``.
    compress: None (dense matrices: a few thousand triangles) or a dict of options for the compressed operator
    (``compressed.CompressedInductance``: tol, pc_factor, shift, threads, leaf, eta; {} for the defaults). The
    Newton systems are then solved by GMRES, preconditioned by a sparse factorisation of the near field.
    ``compress=dict(device="gpu")``: the operator products on a GPU (cupy and a CUDA device, an error where there is
    none). Since 0.93.0 the vectors stay there through a whole product (near correction, far field, the maps to the
    current densities) and through the flexible GMRES; only the preconditioner's solve runs on the host
    (``linalg.device``). Below ``gpu_min`` triangles (default ``linalg.device.GPU_MIN_POINTS``) the CPU is used.
    ``resident=False``: only the far-field product on the GPU, every product's vector sent there and back (the
    path until 0.93.0, kept for comparison). device="batched" with resident=True: the resident path with numpy (a test).
    tape_direction: (Ne, 3) or (3,) or a function of the centroids: the direction ALONG the tape at every
    triangle, for laws that are not mirror symmetric in the field angle (a measured fit with a tilted ab peak,
    ``sheet.KcFromFit(fit, signed=True)``). The law then receives the tangential field with the sign of its
    component along w = n x direction, the tape's width (as ``em2d.Sheet`` does with t from p1 to p2: a 2D
    sheet with face=+1 is a tape whose direction is t x n). Reversing the direction mirrors the angle (the
    tape turned end for end); which side the REBCO is on does not matter (n and w change sign together).
    Laws of |Bt| and |Bn| do not notice. angle_plane: "tangent" (default): the tangential field is ALL of
    the field in the tape's plane, the part along the tape included (the angle is that between B and the
    normal); "transverse": the angle is that of the components across the tape and along the normal only,
    with the whole |B| (the research code's ``sigma_c_signed``: a field along the tape then counts as if it
    stood where the rest of the field stands).
    pair_rule: how the near field integrates a pair of triangles. "classic" (default): the outer 7-point rule, or
    the outer triangle cut 4 x 4, of the exact inner potential. "extruded": pairs that share a vertex and pairs
    with a needle (aspect above 10) by the extruded rule of ``kernels.needles`` where they have parallel edges
    (structured meshes of straight or wound tapes do): accurate to 1e-10 at any aspect ratio, where the classic
    rule is 1 % off for a common short edge at aspect 3 and 6 % at 100; it costs 0.2 to 3 ms per such pair
    at set-up. Not with a volume conductor yet.
    field: options of the field evaluation for Kc(B) (``field.SheetField``: near_factor, theta, leaf, needle_far,
    needle_reach, far_points). With ``pair_rule="extruded"`` and ``compress=dict(needle_far=q)`` the field takes the same
    needle far field (0.57.0) unless ``field=dict(needle_far=0)`` says otherwise. With ``compress=dict(device="gpu")`` the
    field at the centroids runs on the GPU as well (``field=dict(device="gpu")``, above ``field.FIELD_GPU_MIN`` triangles
    or the field's own ``gpu_min``); ``field=dict(device=None)`` keeps it on the CPU."""

    def __init__(self, mesh, law, images=None, near_factor=None, self_term="exact", sub_factor=0.5, compress=None, verbose=False,
                 self_field=None, field=None, contacts=None, sources=None, volume=None, electrodes=None, lumped_inductance=None, iron=None,
                 tape_direction=None, angle_plane="tangent", pair_rule="classic", far_points=None):  # fmt: skip
        tw = time.time()
        # the far field of a triangle (DECISIONS D42): 6 quadrature points and the exact pair integrals within 2
        # longest edges, in the inductance (dense or compressed) and in the field for Kc(B); far_points=1 is the
        # operator of every version up to 0.100.1 (one point at the centroid, exact within 4 edges), 2.4e-4 to
        # 3.5e-4 from the exact inductance. With a volume conductor the mixed operators keep one point.
        if far_points is None:
            far_points = 1 if volume is not None else int((compress or {}).get("far_points", 6))
        if volume is not None and far_points != 1:
            raise NotImplementedError("far_points is for sheets (not with volume=)")
        if near_factor is None:
            near_factor = 4.0 if far_points == 1 else 2.0
        self.far_points = int(far_points)
        self.mesh, self.verbose = mesh, verbose
        regions = [int(r) for r in np.unique(mesh.region)]
        self.conductors = law  # as given: laws, or conductors (``conductors.tape.Tape``) whose laws the model computes with
        if isinstance(law, dict):
            missing = [r for r in regions if r not in law]
            if missing:
                raise ValueError(f"no sheet law for the mesh regions {missing}")
            self.laws = {r: law_of(law[r]) for r in regions}
        elif len(regions) > 1:
            raise ValueError(f"the mesh has the regions {regions}: give a law for each, {{region: law}}")
        else:
            self.laws = {regions[0]: law_of(law)}
        self.rsel = {r: np.nonzero(mesh.region == r)[0] for r in self.laws}
        self.wdir = None  # the width direction of the tape per triangle, for signed field angles
        if angle_plane not in ("tangent", "transverse"):
            raise ValueError("angle_plane is \"tangent\" or \"transverse\"")
        self.angle_plane = angle_plane
        if tape_direction is not None:
            d = np.asarray(tape_direction(mesh.cent) if callable(tape_direction) else tape_direction, float)
            w = np.cross(mesh.n, np.broadcast_to(d, mesh.n.shape))
            nw = np.linalg.norm(w, axis=1)
            if np.any(nw < 1e-6 * np.linalg.norm(np.broadcast_to(d, mesh.n.shape), axis=1)) or not np.all(np.isfinite(w)):
                raise ValueError("tape_direction: a direction along the normal of its triangle (or zero) gives no width direction")
            self.wdir = w / nw[:, None]
        if pair_rule not in ("classic", "extruded"):
            raise ValueError("pair_rule is \"classic\" or \"extruded\"")
        extruded = pair_rule == "extruded"
        self.settings = dict(near_factor=near_factor, far_points=self.far_points, self_term=self_term, sub_factor=sub_factor, pair_rule=pair_rule)
        self.images = operators.Images(images)
        if iron is not None:
            # iron and conductors share one symmetry (D23): the iron was set up with its images, the model's
            mine = [(self.images.R[m], self.images.t[m], self.images.s[m]) for m in range(self.images.n)]
            same = len(mine) == len(iron.images) and all(
                any(np.allclose(R, R2) and np.allclose(t_, t2, atol=1e-12 * (1.0 + np.abs(t2).max())) and s_ == s2 for R2, t2, s2 in iron.images) for R, t_, s_ in mine)
            if not same:
                raise ValueError("the iron and the model must have the same images: Iron3D(..., images=...) with the list given to Model3D "
                                 f"(the model has {len(mine)}, the iron {len(iron.images)})")  # fmt: skip
        # The state x: [T at the unknown nodes and holes (nT) | psi (npsi) | V (nV) | volume (nvol) | terminal
        # currents (nt)]. psi and V exist on the nodes of every conductor with a contact or an electrode
        # (``_contact_setup``): a sheet's current is then K = grad T x n + grad psi, the volume's J = curl T +
        # grad psi, and V is the electric potential (the nodes of an electrode share one V). The volume
        # unknowns are those of a ``volume.TetMesh`` (edge values of its vector potential, hole currents).
        # N counts the unknowns, the terminals are prescribed and sit behind them.
        self.nT, self.nt = mesh.nfree, mesh.n_terminals
        self.vol = volume
        self.nvol = 0 if volume is None else volume.ndof
        psi_map, V_map, Lc = self._contact_setup(contacts, electrodes)
        self.npsi, self.nV = psi_map.shape[1], V_map.shape[1]
        self.vol0 = self.nT + self.npsi + self.nV  # first volume unknown
        self.N = self.vol0 + self.nvol
        nd, Nn = self.N + self.nt, mesh.N
        pad = lambda Mat, c0: sp.hstack([sp.csr_matrix((Mat.shape[0], c0)), Mat, sp.csr_matrix((Mat.shape[0], nd - c0 - Mat.shape[1]))]).tocsr()
        Q = sp.hstack([mesh.Q[:, : self.nT], sp.csr_matrix((Nn, self.npsi + self.nV + self.nvol)), mesh.Q[:, self.nT :]]).tocsr()
        self.Q, self.QT = Q, Q.T.tocsr()  # T at the nodes = Q x
        self._Qstrand = sp.hstack([mesh.Qstrand[:, : self.nT], sp.csr_matrix((len(mesh.strands), self.npsi + self.nV + self.nvol)), mesh.Qstrand[:, self.nT :]]).tocsr()
        self.Ppsi, self.PV = pad(psi_map[:Nn], self.nT), pad(V_map[:Nn], self.nT + self.npsi)  # psi, V at the sheets' nodes
        self.Ppsi_v, self.PV_v = pad(psi_map[Nn:], self.nT), pad(V_map[Nn:], self.nT + self.npsi)  # and at the volume's
        # the electrodes that carry a current: the state entry that is their potential, and the vector that puts
        # their current into the conservation of charge (positive into the conductor)
        self.driven = [el for el in self.electrodes if not el["ground"]]
        for el in self.driven:
            el["index"] = self.nT + self.npsi + el["column"]
        self.inj = sp.csr_matrix((np.ones(len(self.driven)), ([el["index"] for el in self.driven], np.arange(len(self.driven)))), shape=(nd, len(self.driven)))
        # per triangle and component: K = Sx x, and g = Gx x with K = g x n (so |g| = |K|: the laws work on g)
        self.Sx = [(mesh.Wc[c] @ Q + mesh.Gc[c] @ self.Ppsi).tocsr() for c in range(3)]
        self.Gx = [(mesh.Gc[c] @ Q - mesh.Wc[c] @ self.Ppsi).tocsr() for c in range(3)]
        self.GxT = [G.T.tocsr() for G in self.Gx]
        self.SxT = [S_.T.tocsr() for S_ in self.Sx]
        # the linear part that contacts add to the equations: rows of T and psi get int tau . grad V, the rows
        # of V are the conservation of charge, int K . grad phi = (Lc V)_phi with the mortar form Lc
        self.Lc = self.Lin = self.Rvol = self._lin_contacts = None
        self.T_elem = None  # temperature per triangle (K), set by a thermal coupling: what the laws see
        self.B_elem = None
        self.volume_rho = None  # T per tetrahedron -> resistivity of the volume conductor (a thermal coupling's)
        # per element (triangles, then the volume's tetrahedra) and component: the current density D x, which is
        # what the inductance acts on. Without a volume D = S.
        self.Dx = self.Sx
        Dv = None
        if volume is not None:
            rows = np.repeat(np.arange(volume.Nt), 4)
            Gv = [sp.csr_matrix((volume.G[:, :, c].ravel(), (rows, volume.t.ravel())), shape=(volume.Nt, len(volume.p))) for c in range(3)]
            Dv = [(pad(volume.W[c], self.vol0) + Gv[c] @ self.Ppsi_v).tocsr() for c in range(3)]  # J = curl T + grad psi
            self.Dv = Dv
            self.Dx = [sp.vstack([self.Sx[c], Dv[c]]).tocsr() for c in range(3)]
            self._Dstack = sp.vstack(Dv).tocsr()
            self.Rvol = self._volume_ohmic()  # the volume's ohmic term, linear
            self.Lin = self.Rvol
        if self.nV or self.npsi:
            # int tau . grad V over the sheets and the volume, and the contact form on all potentials
            DV = sum(self.SxT[c] @ sp.diags(mesh.area) @ (mesh.Gc[c] @ self.PV) for c in range(3))
            if Dv is not None:
                DV = DV + sum(Dv[c].T @ sp.diags(volume.vol) @ (Gv[c] @ self.PV_v) for c in range(3))
            PVall = sp.vstack([self.PV, self.PV_v]).tocsr()
            self.Lc = (PVall.T @ Lc @ PVall).tocsr() if Lc is not None else sp.csr_matrix((nd, nd))
            for el in self.electrodes:
                if "triangles" in el:  # (Vn - V_e 1)^T M (Vn - V_e 1) / rho, V_e = 0 for a grounded one
                    A_ = (self.PV.T @ el["M"] @ self.PV).tocsr()
                    if not el["ground"]:
                        k_ = self.nT + self.npsi + el["column"]
                        mv = np.asarray(self.PV.T @ (el["M"] @ np.ones(Nn))).ravel()
                        nz = np.nonzero(mv)[0]
                        kk = np.full(len(nz), k_)
                        A_ = A_ + sp.coo_matrix((np.concatenate([-mv[nz], -mv[nz], [el["area"]]]), (np.concatenate([nz, kk, [k_]]), np.concatenate([kk, nz, [k_]]))), shape=(nd, nd)).tocsr()
                    self.Lc = (self.Lc + A_ / el["rho"]).tocsr()
            lin = (DV + DV.T - self.Lc).tocsr()
            self._lin_contacts = lin
            self.Lin = lin if self.Lin is None else (self.Lin + lin).tocsr()
        self.LinN = None if self.Lin is None else self.Lin[: self.N][:, : self.N].tocsr()
        self._absLin = None if self.Lin is None else abs(self.Lin).tocsr()
        self.DxT = [D_.T.tocsr() for D_ in self.Dx]
        self.compressed = compress is not None
        self._res, self.device_note = None, None
        self.pc, self.pc_options = None, {}
        if self.compressed:
            opt = dict(compress)
            bad = set(opt) - {"tol", "pc_factor", "shift", "threads", "leaf", "eta", "needle_far", "device", "pc", "pc_tol", "pc_leaf", "far", "far_options", "far_points", "far_dtype",
                              "resident", "gpu_min", "gpu_kernel"}  # fmt: skip
            if bad:
                raise ValueError(f"unknown compress option {sorted(bad)}")
            from ..linalg.device import choose_device

            resident, gpu_min = opt.pop("resident", None), opt.pop("gpu_min", None)
            if volume is None and opt.get("far", "hmat") == "hmat":  # the MLFMM keeps its own device; the mixed operator is not gated
                opt["device"], self.device_note = choose_device(opt.get("device"), mesh.Ne, gpu_min)
            # the preconditioner: None / "near" (a sparse LU of the near field) or "hlu" (a hierarchical factorisation
            # of the whole operator, ``linalg.hodlr``: ``_hlu_factor``)
            self._pc_threads = opt.get("threads")  # the compression of pc="hlu" follows the H-matrices' setting
            self.pc, self.pc_options = opt.pop("pc", None), dict(tol=float(opt.pop("pc_tol", 1e-3)), leaf=int(opt.pop("pc_leaf", 128)))
            if self.pc not in (None, "near", "hlu"):
                raise ValueError(f"compress['pc'] is 'near' (default) or 'hlu', not {self.pc!r}")
            self.pc = None if self.pc == "near" else self.pc
            if self.pc == "hlu" and volume is not None:
                raise NotImplementedError("compress=dict(pc='hlu') is for sheets; with a volume conductor use the default preconditioner")
            # the preconditioner's reach: 2 sizes; with the needle far field 1, where a size is a needle's length (on
            # 24 tapes of 14 m: 1511 GMRES and a run of 54 s against 1261 and 90 s with 2, for a sixth of the pairs)
            needles_far = bool(opt.get("needle_far")) and extruded
            self.pc_factor, self.pc_shift = float(opt.pop("pc_factor", 1.0 if needles_far else 2.0)), bool(opt.pop("shift", True))
            if volume is None:
                opt.setdefault("far_points", self.far_points)
                # the pairs kept for the preconditioner are those it uses, no more (in a wound stack the pairs within
                # 2 sizes are all of the near field: 24 bytes each for a preconditioner of half a size)
                self.cop = CompressedInductance(mesh, self.images, near_factor, self_term, sub_factor, pc_store=self.pc_factor, verbose=verbose, extruded=extruded, **opt)
            else:
                opt.pop("gpu_kernel", None)  # the mixed operator's far fields take the default ("fused")
                if opt.pop("far_points", 1) != 1:
                    raise NotImplementedError("compress=dict(far_points=...) is for sheets (not with volume=)")
                self.cop = MixedCompressed(mesh, volume, self.images, near_factor, self_term, sub_factor, pc_store=max(2.0, self.pc_factor), verbose=verbose, **opt)
            Mn = self.cop.near_matrix(self.pc_factor, self.pc_shift, S={c: self.Dx[c] for c in self.cop.comps})
            self.Mn = Mn[: self.N][:, : self.N].tocsc()
            self._res = None  # the vectors on a device through a whole product and GMRES (``linalg.device``, 0.93.0)
            if volume is None and opt.get("far", "hmat") == "hmat" and opt.get("device") in ("gpu", "batched") and (resident if resident is not None else opt.get("device") == "gpu"):
                self.make_resident(opt["device"])
            if hasattr(self.cop, "rss"):
                from .compressed import peak_rss_mb

                self.cop.rss["near matrix for the preconditioner"] = peak_rss_mb()
            self.Mall = self.M = self.P = None
        elif volume is None:
            self.P = operators.laplace_dense(mesh, self.images, near_factor, self_term, sub_factor, extruded=extruded, far_points=self.far_points)
            Mall = operators.inductance_dense(mesh, self.P, S=self.Sx)  # on unknowns and terminals, symmetric
            self.Mall = 0.5 * (Mall + Mall.T)
            self.M = self.Mall[: self.N, : self.N]
        else:
            md = MixedDense(mesh, volume, self.images, near_factor, self_term, sub_factor)
            self.P = md.P
            self.Mall = md.inductance(self.Dx)
            self.M = self.Mall[: self.N, : self.N]
        # flux of a unit field along x, y, z: through the basis functions, and through the holes themselves
        bn = mesh.n * (mesh.area / 3.0)[:, None]
        b = np.zeros((mesh.N, 3))
        for k in range(3):
            np.add.at(b, mesh.t[:, k], bn)
        self.b_all = np.asarray(Q.T @ b)
        if volume is not None:  # the flux of a uniform field linked with the volume's currents: A = B x r / 2 at the centroids
            for k in range(3):
                a = 0.5 * np.cross(np.eye(3)[k][None, :], volume.cent) * volume.vol[:, None]
                self.b_all[:, k] += sum(Dv[c].T @ a[:, c] for c in range(3))
        self.hole_area = np.array([self._hole_area(lp) for lp in mesh.holes]).reshape(-1, 3)
        self.b_all[mesh.n_int : mesh.n_int + mesh.n_holes] += self.hole_area
        if mesh.n_shared:
            # Joined strands: the difference of two strands' voltages has the flux BETWEEN the strands in it, which
            # neither sheet's surface holds. With int K . A instead, in a gauge that does not depend on the
            # coordinate along the period d (so that it is periodic):  A = (B . d) d x r / 2 + d ((d x B) . r).
            # For closed currents (interior nodes, holes) the two forms agree; they differ in the columns of the
            # strands' currents, where this one refers every strand's voltage to the axis through the origin.
            if mesh.period is None:
                raise ValueError("joined strands (parallel) need an endless mesh with one period")
            d = mesh.period / np.linalg.norm(mesh.period)
            cols = np.r_[mesh.n_int + mesh.n_holes : mesh.nfree, self.N : nd]
            for k in range(3):
                e = np.eye(3)[k]
                a = (0.5 * (e @ d) * np.cross(d[None, :], mesh.cent) + np.outer(mesh.cent @ np.cross(d, e), d)) * mesh.area[:, None]
                self.b_all[cols, k] = sum(self.SxT[c] @ a[:, c] for c in range(3))[cols]
        if self.npsi:  # the part of the current with a divergence: int grad psi . A, A = 1/2 B x r
            for k in range(3):
                a = 0.5 * np.cross(np.eye(3)[k][None, :], mesh.cent) * mesh.area[:, None]
                self.b_all[:, k] += sum((mesh.Gc[c] @ self.Ppsi).T @ a[:, c] for c in range(3))
        self.b = self.b_all[: self.N]
        # sources that are not a uniform field (coils: anything with A(X) and B(X) per ampere): per source the
        # flux linked with every unknown, int K . A, by the 7-point rule on each triangle, and B at the centroids
        self.sources = list(sources or [])
        self.src_phi = np.zeros((nd, len(self.sources)))
        self.src_B = np.zeros((len(self.sources), mesh.Ne, 3))
        if self.sources:
            v = [mesh.p[mesh.t[:, k]] for k in range(3)]
            for k, src in enumerate(self.sources):
                Abar = sum(w * src.A(l1 * v[0] + l2 * v[1] + l3 * v[2]) for l1, l2, l3, w in tri3d.DUNAVANT7)
                self.src_phi[:, k] = sum(self.SxT[c] @ (mesh.area * Abar[:, c]) for c in range(3))
                self.src_B[k] = src.B(mesh.cent)
                if volume is not None:
                    Bq, wq = tet3d.tet_rule(2)
                    Xq = np.einsum("qa,tac->tqc", Bq, volume.p[volume.t])
                    Av = np.einsum("q,tqc->tc", wq, src.A(Xq.reshape(-1, 3)).reshape(volume.Nt, len(wq), 3))
                    self.src_phi[:, k] += sum(Dv[c].T @ (volume.vol * Av[:, c]) for c in range(3))
        # The circuits of the model, for a network (``run(network=)``): the terminals, the electrodes that carry
        # a current, the sources, in this order. Circuit c has the current I_c and the voltage V_c, with I_c V_c
        # the power INTO the field model: a terminal's is the voltage along its sheet, an electrode's its
        # potential, a source's the rate of the flux of the model's currents through it; plus
        # lumped_inductance dI/dt (H, (nc, nc)): the sources' own inductances, whatever else is in series.
        self.circuit_names = [f"terminal {k}" for k in range(self.nt)] + [el["name"] for el in self.driven] + [getattr(s_, "name", f"source {k}") for k, s_ in enumerate(self.sources)]
        self.nc = len(self.circuit_names)
        self.Llump = np.zeros((self.nc, self.nc)) if lumped_inductance is None else np.asarray(lumped_inductance, float).reshape(self.nc, self.nc)
        self._Mcol = None  # Mall on the terminals' unit currents, made when a network first needs it
        # Iron and permanent magnets (``em3d.iron.Iron3D``): magnetised by the field of the model's currents (the
        # sheets' and the volume conductor's), of the sources and of the applied field; its reaction enters the
        # equations as a flux linked with the unknowns, like an applied field that is not uniform, and Kc(B). Within a step the two
        # are iterated (sheets with the iron's flux frozen, iron in the sheets' field) until the flux changes by
        # less than iron_tol of itself.
        self.iron = iron
        self.iron_tol, self.iron_maxit, self.iron_accelerate = 1e-4, 12, True
        self._B_iron = None  # the iron's field at the triangles' centroids (T), for Kc(B)
        self.iron_state = None  # the iron's state at the last accepted time of a run
        if iron is not None:
            if volume is not None and self.images.n > 1:
                raise NotImplementedError("iron with a volume conductor and images: the field of the volume's currents with images is not built")
            self._iron_op = iron.field_operator(mesh.cent, method="auto")  # a tree where the dense one would exceed 8 GB (0.85.0)
            # the sources' field per ampere at the iron's tetrahedra: the iron's flux through a source coil is
            # sum (moment of a tetrahedron) . (that field), by reciprocity
            self._iron_src = None
            # boundary edges whose nodes carry a value of T (holes, terminals, open ends): where the iron's
            # vector potential is needed
            ea, eb = mesh.bedges_oriented[:, 0], mesh.bedges_oriented[:, 1]
            has = np.asarray(abs(self.Q).sum(axis=1)).ravel() > 0
            keep = has[ea] | has[eb]
            self._iron_edges = (ea[keep], eb[keep], 0.5 * (mesh.p[ea[keep]] + mesh.p[eb[keep]]), mesh.p[eb[keep]] - mesh.p[ea[keep]]) if keep.any() else None
            # contacts and electrodes (0.122.51): the part grad psi of the current is not closed, so its rows take
            # int grad psi . A with the iron's vector potential itself, by a 3-point rule on the triangles that
            # carry psi (``Iron3D.vector_potential_at``: the boundary elements' potential, exact near the iron)
            self._iron_psi = None
            if self.npsi:
                Gp = [(mesh.Gc[c] @ self.Ppsi).tocsr() for c in range(3)]
                on = np.nonzero(sum(np.asarray(abs(G_).sum(axis=1)).ravel() for G_ in Gp) > 0)[0]
                v = [mesh.p[mesh.t[on, k]] for k in range(3)]
                pts = np.concatenate([(4.0 * v[k] + v[(k + 1) % 3] + v[(k + 2) % 3]) / 6.0 for k in range(3)])
                self._iron_psi = (on, pts, [(G_[on].T.tocsr() @ sp.diags(mesh.area[on] / 3.0)).tocsr() for G_ in Gp])
            # a volume conductor (refused with iron until it was built): its rows take int J_i . A with the iron's vector
            # potential, by the 8-point rule on every tetrahedron (J_i = curl T + grad psi is constant in it), as
            # the sources' potential is taken (``src_phi``); and its currents' field is part of the iron's source
            self._iron_vol = None
            if volume is not None:
                Bq, wq = tet3d.tet_rule(2)
                self._iron_vol = (np.einsum("qa,tac->qtc", Bq, volume.p[volume.t]).reshape(-1, 3), wq, [(Dv[c].T.tocsr() @ sp.diags(volume.vol)).tocsr() for c in range(3)])
        self.Gg_rows = np.repeat(np.arange(mesh.Ne), 3)
        self.kc = np.ones(mesh.Ne)
        self.aux = np.zeros(mesh.Ne)
        # Kc(B) with the field of the sheet currents themselves: on by default where a law depends on B
        fd = any(_field_dependent(lw) for lw in self.laws.values())
        self.self_field = fd if self_field is None else bool(self_field)
        for lw in {id(lw_): lw_ for lw_ in self.laws.values()}.values():
            # a raw fit with the self field on counts it twice, a corrected fit without it misses it (D26)
            _sheet.warn_self_field(lw, self.self_field)
        self.field_options = dict(field or {})
        # the field takes the operator's far points and reach unless it is told otherwise
        if self.far_points != 1 and self.field_options.setdefault("far_points", self.far_points) != 1:
            self.field_options.setdefault("near_factor", near_factor)
        if compress is not None and compress.get("device") == "gpu":
            # the field for Kc(B) on the GPU too (``field_gpu``, its own size gate); field=dict(device=None) keeps it on the CPU
            self.field_options.setdefault("device", "gpu")
        if extruded and compress is not None and compress.get("needle_far"):
            # the field for Kc(B) with the far field the operator has: a needle as points along its length, exact
            # only near its axis, in place of exact within four LENGTHS (half of all pairs on a stack of long tapes)
            self.field_options.setdefault("needle_far", int(compress["needle_far"]))
        self._field = None
        self.volume_field, self._tet_field = "auto", None  # the volume conductor's field (``_volume_field``)
        # Kc(B(K)) over a step: Kc is evaluated at the extrapolated state (second order in the step, like the
        # extrapolation), and the step is solved kappa_iters times, Kc updated in between, while Kc moves by more
        # than kappa_tol. One solve where there is an extrapolation; kappa_iters_corner where there is none (the
        # first step and the one after every breakpoint, where Kc would lag by a whole step).
        self.kappa_iters, self.kappa_iters_corner, self.kappa_tol = 1, 3, 1e-3
        # Kc inside the Newton iteration (``kc_in_newton = True``; primal Newton without a network): every residual is
        # taken with Kc in the field of ITS state, so the converged step has Kc at the new state exactly. The
        # Jacobian leaves dKc/dx out, so the last iterations converge linearly, at the rate of the self field's
        # hold on Kc; the iteration stops at max |dK| / Kc < kc_newton_tol.
        self.kc_in_newton, self.kc_newton_tol = True, 1e-4
        # ``kc_jacobian = True`` puts dKc/dx into the Newton matrix (``_kc_term``): the term is a product with the
        # field evaluation, so it is in the operator of the Krylov solve and not in its preconditioner, and every
        # Krylov iteration costs one field evaluation more. Off by default until a case of production size says
        # which is cheaper: fewer Newton iterations and no step redone with Kc held, or cheaper iterations.
        self.kc_jacobian, self._extra = False, None
        self._kc_live = None
        self.kc_extrapolate = True
        self.T_elem = None
        self.predictor_fractions = (1.0, 0.5, 0.25, 0.0)  # of the extrapolation, tried at the start of a step; () = all of it
        # the same search for a step with a network (``_NetBorder.start``): off, the bordered step starts at the
        # extrapolated state as it always did, until a quench of production size has been run both ways
        self.net_start = False
        self.cut_rule = "carried"  # or "share", the 2D model's: ``_update_size``
        self.newton = "primal"  # or "pd": the hybrid primal-dual Newton of ``linalg.pdnewton``
        self.pd_threshold = 1.1
        self.stiff = np.zeros(mesh.Ne, bool)  # elements with a power law (the only ones linearised through the inverse law)
        self.shunted = np.zeros(mesh.Ne, bool)  # of those, the ones with a temperature-dependent parallel conductance
        for r, lw in self.laws.items():
            self.stiff[self.rsel[r]] = _sheet.is_power_law(lw)
            self.shunted[self.rsel[r]] = _sheet.is_shunted(lw)
        # The primal-dual Newton (``_step_pd``; its text says why): elements that start a step above pd_overshoot Kc
        # are linearised at the threshold; an update is cut to pd_cap Kc in every element, unless it is beyond
        # pd_full Kc somewhere: then it is taken in full, from a linear system solved to pd_eta.
        self.pd_overshoot, self.pd_eta, self.pd_cap, self.pd_full = 3.0, 1e-4, 2.0, 10.0
        # dense models: "direct", a dense solve at every Newton iteration; "krylov", GMRES with a kept
        # factorisation; "auto", direct below ``linear_auto`` unknowns (no faster at 900) and krylov above
        # (seven times faster at 3100)
        self.linear, self.linear_auto = "auto", 1500
        self.krylov = dict(eta=1e-9, m=30, refresh=10)
        # compressed path: forcing by Eisenstat-Walker's second choice, eta_0 at the first Newton iteration of a step, then
        # clip(gamma (|r_k| / |r_k-1|)^2, eta_min, eta_max) with its safeguard (the research code's measured setting); the
        # Krylov basis; and when the sparse factorisation is replaced: when GMRES needs more than max(refresh, drift x what
        # it needed with that factorisation when new), or dt has changed by dt_change
        self.krylov_compressed = dict(eta_0=1e-2, eta_max=0.1, eta_min=1e-7, gamma=0.9, m=200, refresh=15, drift=1.6, dt_change=0.3, floor=1e-13,
                                      always=False, ordering=None, patience=1.0)  # fmt: skip
        self._scale = 0.0  # size of the terms of the residual at the current iterate (set by the Newton loops)
        self._hodlr = None
        # the kept preconditioner of the compressed path, with this model's rule (``linalg.precond``): the count of the
        # first converged solve as baseline, replaced at once, and only once its extra iterations have cost a new one
        self._kept = KeptPreconditioner(baseline="converged", base_floor=3, when="eager", gate=True, on_fail="continue")
        self.pc_coords = None  # (mesh.N, d), optional: what pc="hlu" bisects on instead of the nodes' positions (set before the first step)
        if self.compressed and self.pc == "hlu":
            # a hierarchical factorisation costs a few iterations: any drift counts, and it is replaced once the drift
            # has cost as much as a new one (``patience``)
            self.krylov_compressed.update(refresh=0, drift=1.0)
        self._near_spd = True
        self._op_cost = 3.0 * self.cop.megabytes() * 1e6 / 8.0 if self.compressed else 0.0  # entries of the stored operator, three components
        self._eta = None
        # the dense path's kept LU (``linalg.precond``): the exact factorisation of the matrix it is made for, kept until
        # GMRES needs more than krylov["refresh"] iterations with it; no ratio, no rule on the step
        # an aged LU is replaced before the NEXT system, which the new one then solves directly (0.122.8; until then
        # at once, at the state just solved: 83 s against 60 s on a strip of 3337 unknowns, ALGORITHMS section 10)
        self._kept_dense = KeptPreconditioner(refresh=10.0, drift=0.0, key_change=float("inf"), baseline="converged", base_floor=0, when="lazy")
        self.stats = dict(newton=0, steps=0, rejected=0, factorisations=0, gmres=0, gmres_failures=0, dual_elements=0, kc_passes=0, hlu_factor_s=0.0)
        self.setup_s = time.time() - tw
        self.update_kc(np.zeros(3))
        if verbose:
            print(f"Model3D: {mesh.Ne} triangles, {self.N} unknowns ({mesh.n_holes} holes), set up in {self.setup_s:.1f} s")

    def _contact_setup(self, contacts, electrodes=None):
        """Contacts and electrodes: who gets a psi and a V, how the V are tied, and the contact form.

        contacts: [(region_k, region_l, rho_c), ...] or dicts(regions=(k, l), rho=, normal=None, max_gap=None,
        chart=None, faces=None, gap=None, cosmin=0.7, gap_min=0.0, oneside=False): the triangles of mesh
        region k face those of region l, or with l = "volume" the boundary faces of the volume conductor,
        across a contact of resistance times area rho (ohm m^2).
        Planar faces (the default): the overlap is taken in the projection along ``normal`` (default: the mean
        normal of region k) or in the node chart ``chart`` (all nodes, sheet then volume, (n, 2)). With the
        volume: ``faces``, a function of the boundary faces' centroids -> bool, picks the faces; without it
        those nearest to region k along the normal are taken (max_gap = 1.5 times the smallest distance).
        Curved faces: give ``gap``, the largest distance between the two along their normal that still counts
        (1.5 times the layer between them, say); the overlap is then taken pair by pair on the mid-surface
        (``mortar.face_overlap_matrices``; cosmin, gap_min, oneside go to it). k = l with gap_min and
        oneside=True is a surface in contact with itself: a spiral winding against its next wrap.

        electrodes: [dict(name=, sheet_nodes= or volume_nodes= (indices, a bool mask, or a function of the node
        coordinates -> bool), ground=False), ...]: the nodes of an electrode are at one potential. A grounded
        electrode is at V = 0; the others carry the currents given to ``run(electrode_currents=)``, positive
        into the conductor.
        Or dict(name=, sheet_triangles= (indices, mask, or a function of the centroids -> bool), rho=, ground=):
        a body at one potential that touches those triangles through a layer of resistance times area rho
        (ohm m^2): a terminal that feeds a winding over a whole turn. The current crosses as (V - V_e) / rho per
        area; the layer's loss is part of ``Qc``.

        Returns the maps from the psi and V unknowns to the nodes (sheet nodes, then volume nodes) and the
        contact form on those nodes."""
        m, vol = self.mesh, self.vol
        Nn, Nv = m.N, (0 if vol is None else len(vol.p))
        Na = Nn + Nv
        self.contacts, self.electrodes = [], []
        if not contacts and not electrodes:
            return sp.csr_matrix((Na, 0)), sp.csr_matrix((Na, 0)), None
        rep, sheet = m.rep, m.sheet_of_node
        p_all = m.p if vol is None else np.vstack([m.p, vol.p])
        VOL = m.n_sheets  # the volume as one more conductor in the contact graph
        Lc = sp.csr_matrix((Na, Na))
        edges, involved = [], np.zeros(m.n_sheets + 1, bool)
        for c in contacts or []:
            c = dict(regions=(c[0], c[1]), rho=c[2]) if not isinstance(c, dict) else dict(c)
            k, l_ = c["regions"]
            tk = m.t[m.region == k]
            if not len(tk):
                raise ValueError(f"contact {c['regions']}: no triangles in region {k}")
            nrm = c.get("normal")
            nrm = m.n[m.region == k].mean(axis=0) if nrm is None else np.asarray(nrm, float)
            nrm = nrm / np.linalg.norm(nrm)
            max_gap = c.get("max_gap")
            curved = c.get("gap") is not None
            if isinstance(l_, str):
                if l_ != "volume" or vol is None:
                    raise ValueError(f"contact {c['regions']}: the second region is a mesh region or \"volume\" (with a volume conductor)")
                bf = vol.boundary_faces_outward()
                fc = vol.p[bf].mean(axis=1)
                if c.get("faces") is not None:
                    sel = np.asarray(c["faces"](fc), bool)
                elif curved:
                    # the gap along the normal picks the faces; the smooth patches they lie on are kept whole,
                    # so that the vertex normals are the patch's and not tilted by the faces round an edge
                    hit = np.unique(mortar.face_overlap_matrices(p_all, tk, bf + Nn, float(c["gap"]), cosmin=float(c.get("cosmin", 0.7)))[3]["tl"])
                    patch = mortar.smooth_patches(vol.p, bf, float(c.get("cosmin", 0.7)))
                    sel = np.isin(patch, patch[hit])
                else:
                    dist = np.abs((fc - m.cent[m.region == k].mean(axis=0)) @ nrm)
                    sel = dist <= 1.5 * dist.min() + 1e-12 * float(np.ptp(p_all, axis=0).max())
                tl = bf[sel] + Nn
                sl = np.array([VOL])
            elif l_ == k:
                tl = tk  # the same array: a surface in contact with itself
                sl = np.unique(sheet[tl])
            else:
                tl = m.t[m.region == l_]
                sl = np.unique(sheet[tl]) if len(tl) else np.zeros(0, int)
            if not len(tl):
                raise ValueError(f"contact {c['regions']}: no triangles in one of the regions")
            if curved:
                Mkk, Mkl, Mll, quad = mortar.face_overlap_matrices(p_all, tk, tl, float(c["gap"]), cosmin=float(c.get("cosmin", 0.7)),
                                                                   gap_min=float(c.get("gap_min", 0.0)), oneside=bool(c.get("oneside", False)))  # fmt: skip
            elif l_ == k:
                raise ValueError(f"contact {c['regions']}: a region in contact with itself needs gap, gap_min and oneside=True")
            else:
                if c.get("chart") is not None:
                    chart, height = np.asarray(c["chart"], float), None
                else:
                    chart, height = mortar.planar_chart(p_all, nrm)
                Mkk, Mkl, Mll, quad = mortar.overlap_matrices(Na, tk, tl, chart, height=height, max_gap=max_gap)
            if quad["w"].sum() <= 0.0:
                raise ValueError(f"contact {c['regions']}: the two regions do not overlap in the projection")
            Lc = Lc + (Mkk + Mll - Mkl - Mkl.T) / float(c["rho"])
            sk = np.unique(sheet[tk])
            involved[sk] = involved[sl] = True
            edges += [(int(sk[0]), int(b_)) for b_ in np.concatenate([sk, sl])]
            self.contacts.append(dict(regions=(k, l_), rho=float(c["rho"]), area=float(quad["w"].sum()), quad=quad, tk=tk, tl=tl, gap=c.get("gap"),
                                      cosmin=float(c.get("cosmin", 0.7)), gap_min=float(c.get("gap_min", 0.0)), oneside=bool(c.get("oneside", False))))  # fmt: skip
        # Endless strands in contact must be joined: the potential difference across a contact has to be periodic,
        # which it is only if both strands have the same voltage per period (``SurfaceMesh(parallel=)``).
        group_of = {k: j for j, g in enumerate(m.terminal_strands) for k in g}
        strand_sheet = {}
        for k, lp in enumerate(m.strands):
            strand_sheet.setdefault(int(sheet[lp[0]]), []).append(k)
        for a_, b_ in edges:
            if a_ != b_ and a_ in strand_sheet and b_ in strand_sheet and m.period is not None and len({group_of[k] for k in strand_sheet[a_] + strand_sheet[b_]}) > 1:
                raise ValueError(f"contact between the endless strands {strand_sheet[a_]} and {strand_sheet[b_]}, which are not joined: with different voltages per period the "
                                 "potential across the contact is not periodic. Join them (mesh.joined([[...]]) or parallel= in the generator); they then share the current given to the group")  # fmt: skip
        # ---- electrodes: node sets at one potential
        def pick(sel, pts):
            if callable(sel):
                sel = sel(pts)
            sel = np.asarray(sel)
            return np.nonzero(sel)[0] if sel.dtype == bool else sel.astype(int)

        tie = -np.ones(Na, int)  # electrode of a node
        for e_, el in enumerate(electrodes or []):
            if sum(k_ in el for k_ in ("sheet_nodes", "volume_nodes", "sheet_triangles")) != 1:
                raise ValueError("an electrode has sheet_nodes, volume_nodes or sheet_triangles")
            if "sheet_triangles" in el:
                # a body at one potential that touches the triangles through a layer: int (V - V_e)^2 / rho
                sel = el["sheet_triangles"]
                tris = pick(sel(m.cent) if callable(sel) else sel, m.cent)
                if not len(tris):
                    raise ValueError(f"electrode {el.get('name', e_)}: no triangles")
                if "rho" not in el:
                    raise ValueError(f"electrode {el.get('name', e_)}: an electrode on triangles needs rho (ohm m^2), the layer between")
                tt = rep[m.t[tris]]
                cond = np.unique(sheet[tt])
                loc = (np.ones((3, 3)) + np.eye(3)) / 12.0
                Me = sp.coo_matrix(((m.area[tris, None, None] * loc).ravel(), (np.repeat(tt, 3, axis=1).ravel(), np.tile(tt, (1, 3)).ravel())), shape=(Nn, Nn)).tocsr()
                involved[cond] = True
                edges += [(int(cond[0]), int(b_)) for b_ in cond]
                self.electrodes.append(dict(name=el.get("name", f"electrode {e_}"), ground=bool(el.get("ground", False)), nodes=np.zeros(0, int), conductors=cond,
                                            triangles=tris, rho=float(el["rho"]), area=float(m.area[tris].sum()), M=Me))  # fmt: skip
                continue
            if "sheet_nodes" in el:
                nodes = np.unique(rep[pick(el["sheet_nodes"], m.p)])
                cond = np.unique(sheet[nodes])
            else:
                if vol is None:
                    raise ValueError("an electrode on volume_nodes needs a volume conductor")
                nodes, cond = Nn + pick(el["volume_nodes"], vol.p), np.array([VOL])
            if not len(nodes):
                raise ValueError(f"electrode {el.get('name', e_)}: no nodes")
            if np.any(tie[nodes] >= 0):
                raise ValueError(f"electrode {el.get('name', e_)}: a node belongs to another electrode already")
            tie[nodes] = e_
            involved[cond] = True
            edges += [(int(cond[0]), int(b_)) for b_ in cond]
            self.electrodes.append(dict(name=el.get("name", f"electrode {e_}"), ground=bool(el.get("ground", False)), nodes=nodes, conductors=cond))
        # identified nodes (seams) share their unknowns: everything through the representative node
        rep_all = np.concatenate([rep, Nn + np.arange(Nv)])
        R = sp.csr_matrix((np.ones(Na), (np.arange(Na), rep_all)), shape=(Na, Na))
        Lc = (R.T @ Lc @ R).tocsr()
        cond_of = np.concatenate([sheet, np.full(Nv, VOL)])
        nodes = np.unique(rep_all[np.nonzero(involved[cond_of])[0]])
        nodes = nodes[~np.isin(nodes, m.tied)]  # a quadrilateral cell's centre carries no unknown: the mean of its corners
        # psi is defined up to a constant per conductor
        first = {int(cd): int(nodes[cond_of[nodes] == cd][0]) for cd in np.unique(cond_of[nodes])}
        psi_nodes = np.array([n for n in nodes if n not in set(first.values())], int)
        # V: one unknown per node, one per electrode for its nodes, none for a grounded electrode; a set of
        # connected conductors without a ground has V defined up to a constant, and one node is held at zero
        ng = m.n_sheets + 1
        comp = sp.csgraph.connected_components(sp.csr_matrix((np.ones(len(edges)), tuple(np.array(edges).T)), shape=(ng, ng)), directed=False)[1]
        grounded = {int(comp[cd]) for el in self.electrodes if el["ground"] for cd in el["conductors"]}
        pinned = set()
        for cc in {int(comp[cd]) for cd in first} - grounded:
            free = [int(n) for n in nodes if comp[cond_of[n]] == cc and tie[n] < 0]
            driven = [el["name"] for el in self.electrodes if int(comp[el["conductors"][0]]) == cc]
            if len(driven) == 1:
                raise ValueError(f"electrode {driven[0]}: its current has nowhere to go (no grounded or second electrode on the conductors it is connected to)")
            if not free:
                raise ValueError("a set of connected conductors consists of electrode nodes only")
            pinned.add(free[0])
        col = -np.ones(Na, int)
        ncol = 0
        for el in self.electrodes:
            if not el["ground"]:
                col[el["nodes"]] = ncol  # none for an electrode on triangles: its potential is a column of its own
                el["column"] = ncol
                ncol += 1
        for n in nodes:
            if tie[n] < 0 and n not in pinned:
                col[n] = ncol
                ncol += 1
        has = col[rep_all] >= 0
        V_map = sp.csr_matrix((np.ones(int(has.sum())), (np.nonzero(has)[0], col[rep_all][has])), shape=(Na, ncol))
        pcol = -np.ones(Na, int)
        pcol[psi_nodes] = np.arange(len(psi_nodes))
        hp = pcol[rep_all] >= 0
        psi_map = sp.csr_matrix((np.ones(int(hp.sum())), (np.nonzero(hp)[0], pcol[rep_all][hp])), shape=(Na, len(psi_nodes)))
        return m.tie_rows(psi_map), m.tie_rows(V_map), Lc

    def g(self, x):
        """Per triangle the vector g = Gx x, (Ne, 3): the sheet current turned by a quarter about the normal,
        K = g x n (without contacts g = grad T). The conductor laws are written on it."""
        return np.column_stack([G @ x for G in self.Gx])

    def K(self, x):
        """The sheet current density per triangle, (Ne, 3) in A/m."""
        return np.column_stack([S_ @ x for S_ in self.Sx])

    def _lin(self, x):
        return 0.0 if self.Lin is None else self.Lin @ x

    def _hole_area(self, loop):
        """Area vector of a hole, along the normal of the sheet around it: -1/2 sum r_a x r_b over its boundary
        edges in the orientation of their triangles (the sheet on the left, the hole on the right)."""
        m, on = self.mesh, {int(i) for i in loop}
        acc = np.zeros(3)
        for tri in m.t:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                if int(a) in on and int(b) in on and self._is_boundary(a, b):
                    acc += np.cross(m.p[a], m.p[b])
        return -0.5 * acc

    def _is_boundary(self, a, b):
        if not hasattr(self, "_bset"):
            self._bset = {(int(min(i, j)), int(max(i, j))) for i, j in self.mesh.bedges}
        return (int(min(a, b)), int(max(a, b))) in self._bset

    # ------------------------------------------------------------------------------------------- the sheet law
    @property
    def field(self):
        """The field evaluation of the sheet currents (``em3d.field.SheetField``), built when first needed."""
        if self._field is None:
            self._field = SheetField(self.mesh, self.images, **self.field_options)
        return self._field

    def self_field_at_centroids(self, x):
        """B (Ne, 3) in tesla of the sheet currents of the state x at the triangle centroids (principal value
        on the triangle itself)."""
        B = self.field.at_centroids(self.K(x))
        if self.vol is not None:
            B = B + self._volume_field(x, self.mesh.cent)
        return B

    def volume_current(self, x):
        """Current density per tetrahedron of the volume conductor, (Nt, 3) in A/m^2."""
        return np.column_stack([D_ @ x for D_ in self.Dv])

    def _volume_field(self, x, X):
        """The field of the volume conductor's currents at the points X. ``volume_field``: "direct" is
        ``tet3d.field``, the exact direct sum (1.2 core-us per pair); "tree" is ``em3d.field.TetField`` (exact
        within 4 longest edges, 8 points per tetrahedron beyond, summed by a tree: below 1e-6 of the largest
        field, KNOWN_ISSUES 0.85.0); "auto" (default) the direct sum up to 1e6 point-tetrahedron pairs, the tree above."""
        if self.images.n > 1:
            raise NotImplementedError("the field of the volume's currents with images is not implemented")
        X = np.ascontiguousarray(X, float)
        mode = self.volume_field
        if mode not in ("auto", "tree", "direct"):
            raise ValueError(f"volume_field is 'auto', 'tree' or 'direct', not {mode!r}")
        if mode == "direct" or (mode == "auto" and len(X) * self.vol.Nt <= 1e6):
            return tet3d.field(self.vol.p, self.vol.t, np.ascontiguousarray(self.volume_current(x)), X)
        if self._tet_field is None:
            self._tet_field = TetField(self.vol.p, self.vol.t)
        return self._tet_field.at(self.volume_current(x), X)

    def field_at(self, x, X, B=None, source_currents=None, iron_state=None):
        """B (n, 3) at the points X (none on a sheet) from the sheet currents of the state x, plus the uniform
        applied field B (3,) and the field of the sources at the given currents, if given; with iron_state (a
        record's ``iron``) also the iron's reaction (points in the air)."""
        out = self.field.at_points(self.K(x), X)
        if iron_state is not None:
            out = out + self.iron.field_at(iron_state, X)
        if self.vol is not None:
            out = out + self._volume_field(x, X)
        if source_currents is not None:
            for src, cur in zip(self.sources, np.asarray(source_currents, float), strict=True):
                out = out + cur * src.B(X)
        return out if B is None else out + np.asarray(B, float)[None, :]

    def field_derivatives(self, x, X, order=8, tol=1e-8, B=None, source_currents=None, iron_state=None, **kw):
        """B and all its spatial derivatives to ``order`` at the points X, of everything ``field_at`` sums: an
        ``em3d.derivatives.FieldDerivatives`` (values, derivative tensors, expansion coefficients, and the mask
        of the points refused as too near a source for an order). ``kw``: guard, method."""
        from .derivatives import field_derivatives, model_sources

        return field_derivatives(model_sources(self, x, B, source_currents, iron_state), X, order=order, tol=tol, **kw)

    def iron_source(self, x, B=None, source_currents=None):
        """H_s (A/m) at the centroids of the iron's boundary triangles: the field of the sheet currents of the
        state x (and of the volume conductor's currents), of the sources at the given currents and the uniform
        applied field B."""
        X = self.iron.cen
        Bs = self.field.at_points(self.K(x), X)
        if self.vol is not None:
            Bs = Bs + self._volume_field(x, X)
        if source_currents is not None:
            for src, cur in zip(self.sources, np.asarray(source_currents, float), strict=True):
                Bs = Bs + cur * src.B(X)
        if B is not None:
            Bs = Bs + np.asarray(B, float)[None, :]
        return Bs / MU0

    def iron_flux(self, state):
        """The flux of the iron's field linked with the stream function's unknowns and terminals (nd,), and the
        field itself at the triangles' centroids (Ne, 3) in tesla.

        int (grad T_i x n) . A dS = int T_i B . n dS - (line integral of T_i A along the sheet's boundary, the
        sheet on its left). The first part is the flux through the sheet's own surface, from B at the
        centroids. The second vanishes where T is zero on the boundary (a rim) and is what a hole, a terminal
        or an open end adds: for a hole it is the flux THROUGH THE HOLE. Without it (the research code's
        coupling had the first part only) a current round a hole does not see the iron inside it.

        With contacts or electrodes the current has the part grad psi as well, which is not closed: its rows take
        int grad psi . A with the iron's vector potential on the triangles (0.122.51; before, iron was refused
        with them). Both parts are the boundary elements' field: A is the potential of that field
        (``Iron3D.vector_potential_at``, source="boundary"), whose circulation is the flux of B. A strip fed
        through a terminal and through electrodes sees the same iron to 0.30 % of what the iron adds, 0.018 %
        on a strip mesh four times as fine (the sheet's quadrature). Only for a sector whose two cut faces
        carry different triangles is A still the magnetisation's (``Iron3D.boundary_potential()`` is False),
        which differs from the boundary elements' by the discretisation of the iron: 2 to 13 % of the iron's
        flux on the meshes of the tests, 1.05 % between the two feeds of that strip.

        A volume conductor's rows (its edge unknowns, hole currents and psi) take int J_i . A dV with the same
        potential, J_i = curl T + grad psi constant per tetrahedron and A by the 8-point rule on it. For a
        current round a ring of tetrahedra inside which a sphere sits, x . flux is the flux of ``field_at``
        through the current's loops to 3.7e-5, and the iron adds the inductance it adds to the same ring as a
        sheet to 0.13 % (``tests/unit/test_em3d_iron_volume.py``). Cost: the potential at 8 points of EVERY
        tetrahedron of the conductor, by direct sums, in every pass of the iron iteration."""
        m = self.mesh
        Bi = self.iron.field_from(self._iron_op, state)
        nodal = np.bincount(m.t.ravel(), weights=np.repeat(np.einsum("ek,ek->e", Bi, m.n) * m.area / 3.0, 3), minlength=m.N)
        if self._iron_edges is not None:
            ea, eb, mid, dl = self._iron_edges
            w = -0.5 * np.einsum("ek,ek->e", self.iron.vector_potential_at(state, mid), dl)
            nodal = nodal + np.bincount(ea, weights=w, minlength=m.N) + np.bincount(eb, weights=w, minlength=m.N)
        out = self.QT @ nodal
        if self._iron_psi is not None:
            on, pts, GT = self._iron_psi
            A = self.iron.vector_potential_at(state, pts).reshape(3, len(on), 3).sum(axis=0)
            out = out + sum(GT[c] @ A[:, c] for c in range(3))
        if self._iron_vol is not None:
            pts, wq, DT = self._iron_vol
            A = np.einsum("q,qtc->tc", wq, self.iron.vector_potential_at(state, pts).reshape(len(wq), self.vol.Nt, 3))
            out = out + sum(DT[c] @ A[:, c] for c in range(3))
        return out, Bi

    def iron_flux_sources(self, state):
        """The flux of the iron's field linked with each source coil (ns,), in Wb: the moments of the iron's
        tetrahedra against the coil's field per ampere there (reciprocity; the coil's field is taken at the
        centroids). It is the iron's part of the coil's voltage when the coil is in a network."""
        fe = self.iron
        if self._iron_src is None:
            cen = fe.p[fe.tet].mean(axis=1)
            # with images the iron is all its copies: the moment of the copy m is s R m at g c, so the coil's field
            # per ampere is taken there and turned back, sum_m s R^T B(g_m c)
            self._iron_src = np.array([sum(sg * (src.B(cen @ R.T + t_) @ R) for R, t_, sg in fe.images) for src in self.sources]).reshape(len(self.sources), len(fe.tet), 3)
        return np.einsum("ktc,tc->k", self._iron_src, fe.magnetisation(state) * fe.vol[:, None])

    def _iron_fluxes(self, state):
        """(flux linked with unknowns and terminals, then with the source coils), B at the triangles."""
        b, Bi = self.iron_flux(state)
        return (np.concatenate([b, self.iron_flux_sources(state)]) if self.sources else b), Bi

    def _volume_ohmic(self):
        w = self.vol.rho * self.vol.vol
        return (self._Dstack.T @ sp.diags(np.tile(w, 3)) @ self._Dstack).tocsr()

    def set_temperature(self, T):
        """Element temperatures (K) from a thermal coupling: per triangle, then per tetrahedron of the volume
        conductor. The sheet laws see the triangles' at the next ``update_kc``; the volume's resistivity
        follows its tetrahedra's through ``volume_rho`` (if set), and with it the linear part of the equations."""
        T = np.asarray(T, float)
        self.T_elem = T[: self.mesh.Ne].copy()
        if self.vol is not None and self.volume_rho is not None:
            rho = np.asarray(self.volume_rho(T[self.mesh.Ne :]), float)
            if np.max(np.abs(rho - self.vol.rho) / self.vol.rho) > 1e-9:
                self.vol.rho = rho.copy()
                self.Rvol = self._volume_ohmic()
                self.Lin = self.Rvol if self._lin_contacts is None else (self.Rvol + self._lin_contacts).tocsr()
                self.LinN = self.Lin[: self.N][:, : self.N].tocsr()
                self._absLin = abs(self.Lin).tocsr()
                self.stats["volume_resistivity_updates"] = self.stats.get("volume_resistivity_updates", 0) + 1

    def heat_sources(self, x, E=None, s=None):
        """The dissipation of the state x as a thermal model takes it (W): per triangle, per tetrahedron of the
        volume conductor (None without one), per node (the sheets', then the volume's) from the contacts:
        int (V_k - V_l)^2 / rho_c, half to each side, at the nodes whose functions the integrand is taken
        with (None without contacts), and per electrode on triangles, in their order, the half of its layer's
        loss that heats the electrode (the other half is in the nodes'; None without such electrodes)."""
        if E is None:
            _, _, s, E = self.resistive(x)
        p_tri = self.mesh.area * E * s
        p_tet = p_node = None
        p_el = []
        if self.vol is not None:
            J = self.volume_current(x)
            p_tet = self.vol.rho * np.sum(J * J, axis=1) * self.vol.vol
        layered = [el for el in self.electrodes if "triangles" in el]
        if self.contacts or layered:
            pot = self.PV @ x if self.vol is None else np.concatenate([self.PV @ x, self.PV_v @ x])
            p_node = np.zeros(len(pot))
            for c in self.contacts:
                q = c["quad"]
                dv = q["Ek"] @ pot - q["El"] @ pot
                pq = q["w"] * dv * dv / c["rho"]
                p_node += 0.5 * (q["Ek"].T @ pq + q["El"].T @ pq)
            for el in layered:  # half to the sheet, half to the electrode
                P_, nodal = self._electrode_layer(el, x)
                p_node[: self.mesh.N] += 0.5 * nodal
                p_el.append(0.5 * P_)
        return p_tri, p_tet, p_node, (np.array(p_el) if layered else None)

    def _electrode_layer(self, el, x):
        """The layer of an electrode on triangles: its power (W), and that power at the sheet's nodes (the
        integrand (V - V_e)^2 / rho at the edge midpoints of every triangle, which is exact, to the two nodes of
        each edge)."""
        m = self.mesh
        tt = m.rep[m.t[el["triangles"]]]
        dv = (self.PV @ x)[tt] - (0.0 if el["ground"] else x[el["index"]])
        mid = 0.5 * (dv + dv[:, [1, 2, 0]])  # at the midpoints of the edges (0,1), (1,2), (2,0)
        pq = m.area[el["triangles"], None] / 3.0 * mid * mid / el["rho"]
        nodal = np.zeros(m.N)
        np.add.at(nodal, tt, 0.5 * (pq + pq[:, [2, 0, 1]]))
        return float(pq.sum()), nodal

    def electrode_heat(self, x):
        """{name: W} for the electrodes on triangles: the half of their layer's loss that heats the electrode."""
        return {el["name"]: 0.5 * self._electrode_layer(el, x)[0] for el in self.electrodes if "triangles" in el}

    def _coupled(self, th, do_step, x_old, t, h, trapezoid):
        """An electromagnetic step with the thermal fixed point of ``quench.sheets3d``. do_step() -> (x, info).
        trapezoid: the heat of the step is the mean of the powers at its two ends (second-order steps).
        Returns x, info and whether the temperatures moved acceptably."""
        moved = [0.0]

        def one_pass(Ts):
            self.set_temperature(Ts)
            xn, info = do_step()
            if not info["ok"]:
                return (xn, info), None
            new = self.heat_sources(xn, info["E"], info["s"])
            self._heat_last = new
            if trapezoid and self._heat_prev is not None:
                new = tuple(None if b_ is None else 0.5 * ((0.0 if a_ is None else a_) + b_) for a_, b_ in zip(self._heat_prev, new, strict=True))
            Tn, moved[0] = th.try_step(t, h, *new)
            return (xn, info), Tn

        (xn, info), _, passes, state = alternate(th.predict(h), one_pass, lambda Tn, Ts: float(np.max(np.abs(Tn - Ts))) < th.couple_tol, th.couple_it)
        self.stats["thermal_iterations"] = self.stats.get("thermal_iterations", 0) + passes - (state == "failed")  # a failed pass was never counted
        if state == "failed":
            return xn, info, False
        if state == "not agreed":
            self.stats["thermal_unconverged"] = self.stats.get("thermal_unconverged", 0) + 1  # accepted as it is
        return xn, info, moved[0] <= 2.0 * th.dT_max

    def update_kc(self, B, T=None, x=None, source_currents=None, self_field=None):
        """Kc per triangle from the field at its centroid (normal component along the triangle's normal,
        tangential component its magnitude) and the element temperatures (T, or those a thermal coupling has
        set). The field is the applied uniform
        one, B (3,) in tesla, plus that of the ``sources`` at the given currents, plus, with ``self_field``
        and a state x, that of the sheet currents. self_field (Ne, 3): that field, where the caller has it
        already (``self_field_at_centroids`` is linear in the state, so the field of x + lam dx needs no
        evaluation of its own). Returns the largest relative change of Kc."""
        m = self.mesh
        T = self.T_elem if T is None else T
        B = np.asarray(B, float)[None, :]
        if source_currents is not None and len(self.sources):
            B = B + np.einsum("k,kec->ec", np.asarray(source_currents, float), self.src_B)
        if self_field is not None:
            B = B + self_field
        elif self.self_field and x is not None:
            B = B + self.self_field_at_centroids(x)
        if self._B_iron is not None:
            B = B + self._B_iron
        kc_old = self.kc.copy()
        # in place: callers hold these arrays; B_elem: |B| per triangle as the laws saw it (a heat model's copper wants it too)
        self.kc[:], self.aux[:], self.B_elem = self._kc_of(np.broadcast_to(B, m.n.shape), None, T)
        return float(np.max(np.abs(self.kc - kc_old) / np.abs(kc_old)))

    def _kc_of(self, B, el, T):
        """Kc, the laws' auxiliary value and |B| of the triangles ``el`` (None: all) in the field B (one row per
        triangle of ``el``); T: the element temperatures of the whole mesh, or None. The one place where the
        field's components and the signed angle are worked out (``update_kc`` and ``kc_on`` both call it)."""
        m = self.mesh
        whole = el is None
        el = slice(None) if whole else np.asarray(el, int)
        n = m.n[el]
        Bn = np.einsum("ij,ij->i", B, n)
        Bt = np.linalg.norm(B - Bn[:, None] * n, axis=1)
        Babs = np.hypot(Bt, Bn)
        if self.wdir is not None:  # signed angles: the tangential field with the sign of its component across the tape
            Bw = np.einsum("ij,ij->i", B, self.wdir[el])
            if self.angle_plane == "tangent":
                Bt = np.where(Bw < 0.0, -Bt, Bt)
            else:  # the angle of (Bw, Bn), the size of all of B
                h = np.hypot(Bw, Bn)
                sc = np.divide(Babs, h, out=np.zeros_like(h), where=h > 1e-14 * np.maximum(Babs, 1e-300))
                Bt, Bn = np.where(sc > 0.0, Bw * sc, Babs), Bn * sc
        kc, aux, reg = self.kc[el].copy(), self.aux[el].copy(), m.region[el]
        Tl = None if T is None else np.asarray(T)[el]
        for r, law in self.laws.items():
            k = self.rsel[r] if whole else np.nonzero(reg == r)[0]
            Te = None if Tl is None else Tl[k]
            kc[k] = law.kc(Bt[k], Bn[k], Te)
            if hasattr(law, "aux"):
                aux[k] = law.aux(Bt[k], Bn[k], Te)
        return kc, aux, Babs

    def kc_on(self, elements, B, T=None, source_currents=None, self_field=None, return_aux=False):
        """Kc of the triangles ``elements`` only (an index array), as ``update_kc`` would set it, WITHOUT changing
        the model: for a reduced model that evaluates the law on a sample of the elements. B (3,): the applied
        field; source_currents as in ``update_kc``; self_field (len(elements), 3): the sheet currents' field at
        those triangles' centroids, which the caller has (``reduced.Projection.field``; this method evaluates no
        field of a state). T: element temperatures of the whole mesh (default: those the model holds).
        return_aux: also the laws' auxiliary value (a shunted law's parallel conductance)."""
        el = np.asarray(elements, int)
        Bf = np.broadcast_to(np.asarray(B, float)[None, :], (len(el), 3)).copy()
        if source_currents is not None and len(self.sources):
            Bf += np.einsum("k,kec->ec", np.asarray(source_currents, float), self.src_B[:, el])
        if self_field is not None:
            Bf += self_field
        if self._B_iron is not None:
            Bf += self._B_iron[el]
        kc, aux, _ = self._kc_of(Bf, el, self.T_elem if T is None else T)
        return (kc, aux) if return_aux else kc

    def law_on(self, elements, g, kc, aux=None):
        """The conductor law on the triangles ``elements`` only: g (len(elements), 3) their element fields
        (``g``), kc (and aux) theirs, from ``kc_on``. Returns E (n, 3), a, b, e with dE/dg = a I + b e e^T, as
        ``law`` does for all triangles from the model's own Kc."""
        el = np.asarray(elements, int)
        kc = np.asarray(kc, float)
        s = np.sqrt(np.sum(g * g, axis=1) + (1e-6 * kc) ** 2)
        E, dE, reg = np.empty(len(el)), np.empty(len(el)), self.mesh.region[el]
        for r, law in self.laws.items():
            k = np.nonzero(reg == r)[0]
            E[k], dE[k] = law.E(s[k], kc[k], (self.aux[el][k] if aux is None else np.asarray(aux)[k]) if hasattr(law, "aux") else None)
        rho = E / s
        return rho[:, None] * g, rho, dE - rho, g / s[:, None]

    def _kc_term(self, live, Bx, x):
        """The term of the Newton matrix that Kc(B(x)) adds, as a product: v (N,) -> dF/dKc . dKc/dB . dB/dx . v on
        the unknowns. dB/dx is the field of the sheet currents (one evaluation per product; the applied field,
        the sources' and the iron's do not depend on x within the iteration). dKc/dB per triangle by central
        differences of the laws' Kc in the three components of B (six evaluations of the fits per Newton
        iteration, steps of 0.1 mT), dE/dKc by a central difference of the law in Kc (it holds for a law with a
        parallel conductance too, where E is not a function of K / Kc alone). The laws' auxiliary value (a
        stabiliser's conductance in the field) is not differentiated. Kc must be the one of (x, Bx)."""
        m, N = self.mesh, self.N
        B = np.broadcast_to(np.asarray(live[0], float)[None, :], m.n.shape).copy()
        if live[1] is not None and len(self.sources):
            B += np.einsum("k,kec->ec", np.asarray(live[1], float), self.src_B)
        B += Bx
        if self._B_iron is not None:
            B += self._B_iron
        h = 1e-4
        grad = np.empty((m.Ne, 3))
        for c in range(3):
            d = np.zeros(3)
            d[c] = h
            grad[:, c] = (self._kc_of(B + d, None, self.T_elem)[0] - self._kc_of(B - d, None, self.T_elem)[0]) / (2.0 * h)
        g = self.g(x)
        s = np.sqrt(np.sum(g * g, axis=1) + (1e-6 * self.kc) ** 2)
        kc0, eps = self.kc.copy(), 1e-6
        try:
            self.kc[:] = kc0 * (1.0 + eps)
            Ep = self._law(s)[0]
            self.kc[:] = kc0 * (1.0 - eps)
            Em = self._law(s)[0]
        finally:
            self.kc[:] = kc0
        w = (Ep - Em) / (2.0 * eps * kc0) / s  # dE/dKc / |K|: times g, the change of the field E with Kc
        pad = np.zeros(N + self.nt)
        self.stats["kc_jacobians"] = self.stats.get("kc_jacobians", 0) + 1

        def term(v):
            pad[:N] = v
            self.stats["kc_evaluations"] = self.stats.get("kc_evaluations", 0) + 1
            dk = np.einsum("ec,ec->e", grad, self.self_field_at_centroids(pad))
            return self._F((w * dk)[:, None] * g)[:N]

        return term

    def _law(self, s):
        """E and dE/dK per triangle for the magnitudes s of K."""
        E, dE = np.empty(len(s)), np.empty(len(s))
        for r, law in self.laws.items():
            el = self.rsel[r]
            E[el], dE[el] = law.E(s[el], self.kc[el], self.aux[el] if hasattr(law, "aux") else None)
        return E, dE

    # ---- the law as the Newton iterations want it: element fields g = grad T (n, 3), |g| = |K|
    def law(self, g):
        """E (n, 3), a, b, e with dE/dg = a I + b e e^T."""
        s = np.sqrt(np.sum(g * g, axis=1) + (1e-6 * self.kc) ** 2)
        E, dE = self._law(s)
        rho = E / s
        return rho[:, None] * g, rho, dE - rho, g / s[:, None]

    def law_magnitude(self, s):
        return self._law(np.asarray(s, float))[0]

    def inverse(self, Ev):
        """g with E(g) = Ev, and the forward law's tangent there: Newton on ln |K| per element (the laws are
        monotone), started from the power law's own inverse where there is one."""
        En = np.maximum(np.linalg.norm(Ev, axis=1), 1e-300)
        ls = np.log(self.kc)
        for r, lw in self.laws.items():
            el = self.rsel[r]
            if _sheet.is_power_law(lw):
                ls[el] = np.log(self.kc[el]) + np.log(np.maximum(En[el] / lw.Ec, 1e-300)) / lw.n
        for _ in range(40):
            sv = np.exp(ls)
            E, dE = self._law(sv)
            st = np.clip((E - En) / np.maximum(dE * sv, 1e-300), -2.0, 2.0)
            ls -= st
            if np.max(np.abs(st)) < 1e-13:
                break
        sv = np.exp(ls)
        E, dE = self._law(sv)
        e = Ev / En[:, None]
        rho = E / sv
        return sv[:, None] * e, rho, dE - rho, e

    def _F(self, Ev):
        """sum_e A_e G^T E on unknowns and terminals."""
        return sum(GT @ (self.mesh.area * Ev[:, c]) for c, GT in enumerate(self.GxT))

    def _assemble(self, Ev, a, b, e):
        """F and the Jacobian for the tangent a I + b e e^T, on unknowns and terminals."""
        m = self.mesh
        J = sum(GT @ sp.diags(m.area * a) @ G for G, GT in zip(self.Gx, self.GxT, strict=True))
        Ge = sum(sp.diags(e[:, c]) @ G for c, G in enumerate(self.Gx))
        J = J + Ge.T @ sp.diags(m.area * b) @ Ge
        return self._F(Ev), J.tocsr()

    def resistive(self, x):
        """F and its Jacobian (sparse) on unknowns and terminals, the magnitude of K and E per triangle, for the
        full state x (unknowns, then terminal currents)."""
        m = self.mesh
        g = self.g(x)
        s = np.sqrt(np.sum(g * g, axis=1) + (1e-6 * self.kc) ** 2)
        E, dE = self._law(s)
        rho = E / s
        Ar = m.area * rho
        F = sum(GT @ (Ar * g[:, c]) for c, GT in enumerate(self.GxT))
        J = sum(GT @ sp.diags(Ar) @ G for G, GT in zip(self.Gx, self.GxT, strict=True))
        Gg = sum(sp.diags(g[:, c]) @ G for c, G in enumerate(self.Gx))
        J = J + Gg.T @ sp.diags(m.area * (dE - rho) / (s * s)) @ Gg
        return F, J.tocsr(), s, E

    # ------------------------------------------------------------------------------------------- one step
    def _start(self, x_old, x_last, x_guess, rhs0, dt, I_new):
        """The starting point of the Newton iteration: on the line from the last state to the extrapolated
        guess, the point with the smallest residual among ``predictor_fractions``. The full extrapolation
        pushes elements at a moving front above Kc, where E ~ (K / Kc)^n is far too large and primal Newton
        comes back by a factor 1/e in the residual per iteration only; no extrapolation wastes what it knows
        about the smooth part. Costs one product with M (two in a BDF2 step)."""
        N = self.N

        def terminals(v):
            v = v.copy()
            if self.nt:
                v[N:] = 0.0 if I_new is None else np.asarray(I_new, float)
            return v

        if x_guess is None:
            return terminals(x_old)
        if not len(self.predictor_fractions):
            return terminals(x_guess)
        x0 = terminals(x_last)
        d = x_guess - x_last
        d[N:] = 0.0
        if not np.any(d):
            return x0
        M0 = self.Mv(x0 - x_old) / dt if np.any(x0 != x_old) else 0.0
        Md = self.Mv(d) / dt
        best, xb = None, None
        for th in self.predictor_fractions:
            xt = x0 + th * d
            f = float(np.linalg.norm((M0 + th * Md + self._F(self.law(self.g(xt))[0]) + rhs0 + self._lin(xt))[:N]))
            if best is None or f < best:
                best, xb = f, xt
        return xb

    def _step_pd(self, x_old, B_old, B_new, dt, I_new, x_guess, x_last, tol, maxit, flux_rate=0.0):
        """``step`` with the hybrid primal-dual Newton: elements above the threshold are linearised through the
        inverse law (``linalg.pdnewton``). No line search. An update is cut to |dK| <= pd_cap Kc (2) in every
        element, as long as that leaves a fair part of it. An update beyond pd_full Kc (10) somewhere is taken in
        FULL, from a linear system solved to pd_eta (0.55.3). Such an update comes from an element below Kc that
        is too small to have an inductance (the wall of a notch, microns wide beside elements of a quarter
        millimetre): below Kc it has no resistance either, and the linearised system sends through it whatever
        its neighbours cannot carry. Cut to 2 Kc of that element, the step moved everything by a few percent and
        made that one element critical: one element per iteration, and the iteration did not arrive. Taken in
        full, every element that the update overloads is made critical at once (``DualState.update``: the
        linearisation point is pulled back to the threshold), and the next system is solved with all of them
        stiff. That decision is only as good as the update: with the forcing tolerance of an inexact Newton
        method (which here follows a model residual that jumps as elements change sides) it was made on wrong
        currents, and the iteration wandered; hence the fixed tolerance for these systems, and only for these
        (taken for every system it costs 3.8 times the run on a cable that needs it nowhere).
        An element that STARTS the step above pd_overshoot Kc (Kc has fallen under the state) is linearised at
        the threshold and not at its own E, which is that of a state that never was."""
        N = self.N
        rhs0 = self.b_all @ (np.asarray(B_new, float) - np.asarray(B_old, float)) / dt + flux_rate
        x = self._start(x_old, x_last, x_guess, rhs0, dt, I_new)
        ds = DualState(self, self.g(x_last), self.pd_threshold, None if self.pd_overshoot is None else np.where(self.shunted, np.inf, self.pd_overshoot))
        tight = ds.n_start > 0
        n0 = float(np.linalg.norm(rhs0[:N]))
        nN, ok = 0, False
        dxf = np.zeros(len(x))
        Mx = self.Mv(x - x_old) / dt
        f_prev = None
        for _ in range(maxit):
            Em, a, b, e, Et = ds.model(self.g(x))
            F, J = self._assemble(Em, a, b, e)
            lin = self._lin(x)
            r = Mx + F + rhs0 + lin
            f0 = float(np.linalg.norm(r[:N]))
            self._scale = float(np.linalg.norm(Mx[:N]) + np.linalg.norm(F[:N]) + n0)
            # the true residual at rounding: the primal solution, whatever the linearisation points
            if nN and float(np.linalg.norm((Mx + self._F(Et) + rhs0 + lin)[:N])) < 1e-11 * self._scale:
                ok = True
                break
            Jn = self._jac(J)
            dxf[:N] = self._solve(dt, Jn, -r[:N], None if f_prev is None else f0 / f_prev, eta=self.pd_eta if tight else None)
            f_prev = f0
            dg = self.g(dxf)
            ratio, cap = self._update_size(dg, x)
            wild = self.pd_full is not None and cap >= self.pd_full
            if wild and not tight and self.pd_eta is not None and self.compressed and self._eta > self.pd_eta:
                dxf[:N] = self._solve(dt, Jn, -r[:N], eta=self.pd_eta)  # again, to the tolerance such a step needs
                dg = self.g(dxf)
                ratio, cap = self._update_size(dg, x)
                wild = cap >= self.pd_full
                self.stats["pd_tight"] = self.stats.get("pd_tight", 0) + 1
            tight = wild
            lam = 1.0 if wild or cap < self.pd_cap else self.pd_cap / cap
            cons = ds.update(dg, lam)
            x = x + lam * dxf
            Mx = Mx + lam * self.Mv(dxf) / dt
            nN += 1
            if ratio < tol and lam == 1.0 and cons < 1e-6 and self._potential_settled(dxf, x):
                ok = True
                break
        F, J, s, E = self.resistive(x)
        r = Mx + F + rhs0 + self._lin(x)
        self.stats["newton"] += nN
        self.stats["dual_elements"] += ds.n_dual
        return x, dict(newton=nN, ok=ok and bool(np.all(np.isfinite(x))), s=s, E=E, V=r[N:].copy())

    def step(self, x_old, B_old, B_new, dt, I_new=None, x_guess=None, tol=1e-8, maxit=60, x_last=None, flux_rate=0.0):
        """Implicit Euler step for the full state x (unknowns, then the terminal currents, which are set to
        I_new): rows of the unknowns of  Mall (x - x_old) / dt + F(x) + b (B_new - B_old) / dt = 0.
        (A BDF2 step is this step from combined old values over a shortened interval, see
        ``linalg.stepctl.bdf2_as_euler``.) flux_rate: the rate of change of the flux of other sources linked with every
        entry of x (V), added to the equations. x_guess: an extrapolated state, x_last: the last accepted state (default
        x_old); the iteration starts between the two, see ``_start``. Returns x, info (newton, ok, s, E per
        triangle, V: the same expression on the terminal rows, the voltage along each terminal's sheet per
        period). The iteration is ``_newton``, which ``step_net`` runs with a network's rows as its border."""
        x_last = x_old if x_last is None else x_last
        if self.newton == "pd":
            return self._step_pd(x_old, B_old, B_new, dt, I_new, x_guess, x_last, tol, maxit, flux_rate)
        if self._kc_live is None and self._far_above(x_last):
            # Kc has fallen under the state (a defect switched on, a quench, a Kc set from outside): from K = x Kc
            # the primal iteration needs n ln(x) iterations, and no shorter time step changes that
            self.stats["pd_starts"] = self.stats.get("pd_starts", 0) + 1
            return self._step_pd(x_old, B_old, B_new, dt, I_new, x_guess, x_last, tol, maxit, flux_rate)
        x, info = self._newton(x_old, B_old, B_new, dt, I_new, x_guess, x_last, tol, maxit, flux_rate, None)
        return x, info

    def _newton(self, x_old, B_old, B_new, dt, I_new, x_guess, x_last, tol, maxit, flux_rate, bd):
        """THE primal Newton loop of the model (ALGORITHMS dup. 4; one loop since 0.122.47, where ``step`` and
        ``step_net`` each had their own). bd None: the terminal currents are prescribed (``I_new``). bd a
        ``_NetBorder``: a network closes some circuits, and their currents and the network's unknowns are solved
        with the field. Returns x, info (newton, ok, s, E, V)."""
        N = self.N
        rhs0 = self.b_all @ (np.asarray(B_new, float) - np.asarray(B_old, float)) / dt + flux_rate
        bordered = bd is not None
        n0 = float(np.linalg.norm(rhs0[:N]))
        live = None if bordered else self._kc_live  # Kc inside the iteration: not with a network (``run`` does not ask for it)
        x = bd.start(x_old, x_last, x_guess, rhs0, dt) if bordered else self._start(x_old, x_last, x_guess, rhs0, dt, I_new)

        def own_field(v):  # the field of the currents of v at the centroids: linear in v, so one evaluation per
            # Newton update serves every step length tried along it
            self.stats["kc_evaluations"] = self.stats.get("kc_evaluations", 0) + 1
            return self.self_field_at_centroids(v)

        Bs = Bd = None
        if live is not None:
            tol = max(tol, self.kc_newton_tol)
            Bs = own_field(x)

        def res(xx, Mx, Bx):
            if live is not None:
                self.update_kc(live[0], source_currents=live[1], self_field=Bx)
            F, J, s, E = self.resistive(xx)
            lin = self._lin(xx)
            # the linear part is a sum of terms that cancel (rho J against grad V): its size is that of its parts
            self._terms = (Mx, F, rhs0, 0.0 if self.Lin is None else self._absLin @ np.abs(xx))
            return Mx + F + rhs0 + lin, J, s, E, float(np.linalg.norm(Mx[:N]) + np.linalg.norm(F[:N]) + n0)

        def fnorm(xx, Mx, Bx):  # the norm of the residual alone: no Jacobian, no product with M, no field evaluation
            if live is not None:
                self.update_kc(live[0], source_currents=live[1], self_field=Bx)
            return float(np.linalg.norm((Mx + self._F(self.law(self.g(xx))[0]) + rhs0 + self._lin(xx))[:N]))

        Mx = self.Mv(x - x_old) / dt
        r, J, s, E, self._scale = bd.res(x, Mx) if bordered else res(x, Mx, Bs)
        f0 = float(np.linalg.norm(r[:N]))
        nN, ok = 0, False
        dxf = np.zeros(len(x))
        f_prev = None
        for _ in range(maxit):
            if bordered:
                # the field equations bordered by the network's rows; the border is eliminated with one more solve
                # per free circuit. The update is capped like every other and taken as it is: NO line search,
                # because the network's rows are part of the system and the norm of the field residual alone does
                # not judge a step (in ``Model2D`` the search stays out for the same reason while the circuit's
                # constraints are open, and comes back once they are closed: that rule is not carried over here
                # unmeasured). Converged when the full update is small in the sheet currents, in the free currents
                # and z, and in the potentials; or, as in the plain step, when the residual is at rounding, here
                # that of the field AND of the network's rows (``_NetBorder.at_rounding``), at the start or after
                # a full update. The border had no such test at first (0.122.47 to 0.122.54; fixed in 0.122.55): GMRES stops at an
                # absolute floor (``krylov_compressed["floor"]``), and on a no-insulation pancake the update
                # computed from a residual at that floor is 1e-8 to 4e-8 Kc against the 1e-8 asked for, so that the
                # iteration went on until one fell below by chance, or to maxit and a rejected step (measured: 35
                # iterations a step and a third of the steps redone, where 1 to 3 iterations had converged).
                if nN == 0 and bd.at_rounding(r):
                    ok = True
                    break
                bd.solve(dxf, r, J, f0, f_prev)
                f_prev = f0
                ratio, cap = self._update_size(self.g(dxf), x)
                lam = 1.0 if cap < 2.0 else 2.0 / cap
                x = x + lam * dxf
                small = bd.update(lam, tol)
                Mx = Mx + lam * self.Mv(dxf) / dt
                nN += 1
                done = lam == 1.0 and ratio < tol and small and self._potential_settled(dxf, x)
                r, J, s, E, self._scale = bd.res(x, Mx)
                f0 = float(np.linalg.norm(r[:N]))
                if done or (lam == 1.0 and bd.at_rounding(r)):
                    ok = True
                    break
                continue
            if nN == 0 and self._residual_at_rounding(r, self._terms):
                ok = True  # the starting point solves the step already (a steady state): nothing to iterate on
                break
            self._extra = self._kc_term(live, Bs, x) if live is not None and self.kc_jacobian else None
            try:
                dxf[:N] = self._solve(dt, self._jac(J), -r[:N], None if f_prev is None else f0 / f_prev)
            finally:
                self._extra = None
            f_prev = f0
            ratio, cap = self._update_size(self.g(dxf), x)
            nN += 1
            Md = self.Mv(dxf) / dt  # the one product of the iteration: every step length shares it
            if live is not None:
                Bd = own_field(dxf)  # and the one field evaluation
            at = (lambda lam, Bs=Bs, Bd=Bd: Bs + lam * Bd) if live is not None else (lambda lam: None)  # the field of x + lam dx
            if ratio < tol and self._potential_settled(dxf, x):
                x, Mx, Bs = x + dxf, Mx + Md, at(1.0)
                r, J, s, E, self._scale = res(x, Mx, Bs)
                ok = True
                break
            lam = 1.0 if cap < 2.0 else 2.0 / cap
            if lam == 1.0:
                # the full step first, with its whole residual: where that is at rounding the step is done (a
                # linear problem, or one whose update no current scale can judge), and a line search on the
                # norm of a residual that is already rounding noise would only cut the step for nothing
                xt, Mt = x + dxf, Mx + Md
                rt, Jt, st, Et, sct = res(xt, Mt, at(1.0))
                ft = float(np.linalg.norm(rt[:N]))
                done = self._residual_at_rounding(rt, self._terms)
                if done or ft <= (1.0 - 1e-4) * f0:
                    x, Mx, Bs, r, J, s, E, self._scale, f0 = xt, Mt, at(1.0), rt, Jt, st, Et, sct, ft
                    if done:
                        ok = True
                        break
                    continue
                lam = 0.5
            lam, _, found = backtrack(lambda q: fnorm(x + q * dxf, Mx + q * Md, at(q)), lambda q, f: f <= (1.0 - 1e-4 * q) * f0, lam, 11)  # noqa: B023
            if not found:
                lam *= 0.5  # as the loop left it: half the last length tried
                if live is not None:
                    # No step length along the update lowers the residual: the Jacobian leaves dKc/dx out, and
                    # where the self field's hold on Kc is strong (a long step, a stack) its direction is not a
                    # descent direction of the residual with Kc following. Further iterations would stand still
                    # (60 of them, each with 12 residuals, until 0.54.4): the step is not converged, and the
                    # caller redoes it with Kc held.
                    r, J, s, E, self._scale = res(x, Mx, Bs)
                    break
            x, Mx, Bs = x + lam * dxf, Mx + lam * Md, at(lam)
            r, J, s, E, self._scale = res(x, Mx, Bs)
            f0 = float(np.linalg.norm(r[:N]))
        self.stats["newton"] += nN
        return x, dict(newton=nN, ok=ok and bool(np.all(np.isfinite(x))), s=s, E=E, V=r[N:].copy())

    def step_net(self, x_old, B_old, B_new, dt, net, t, I_presc, I_old, z_old, x_guess=None, x_last=None, I_guess=None, z_guess=None, tol=1e-8, maxit=60,
                 flux_rate=0.0, source_flux_rate=None, I_last=None):  # fmt: skip
        """``step`` with a circuit network (``circuits``: ``Diagonal``, or anything with ``free``, ``nz``
        and ``rows(t, dt, V, I, z, z_old)``) closing the circuits in ``net.free``; the others carry I_presc
        (nc,: terminals, driven electrodes, sources). I_old (nc,): the currents the rates are taken from (with
        x_old: the old state, or the combination of a BDF2 step). z: the network's own unknowns.
        One Newton system for the field, the free currents and z (``_newton`` with a ``_NetBorder``): the field
        equations are bordered by the network's rows, and the border is eliminated with one more linear solve per
        free circuit. The update is capped at |dK| <= 2 Kc; there is no line search (the network rows are part of
        the system, and the norm of the field residual alone does not judge a step). The iteration ends on a small
        full update, or on a residual at rounding in the field's rows and in the network's (``_NetBorder.at_rounding``).
        I_last (nc,): the currents of the last accepted state; with ``net_start`` set the iteration starts between that
        state and the extrapolated one where the field residual is smallest (``_start``'s rule; otherwise at the guess).
        Returns x, I (nc,), z, V (nc,), info (as ``step``; its V is the terminals' part)."""
        bd = _NetBorder(self, net, t, dt, I_presc, I_old, z_old, I_guess, z_guess, x_old, source_flux_rate, I_last)
        x, info = self._newton(x_old, B_old, B_new, dt, None, x_guess, x_old if x_last is None else x_last, tol, maxit, flux_rate, bd)
        info["r3"] = float(np.max(np.abs(bd.rows[0]), initial=0.0))
        return x, bd.Ic, bd.z, bd.V, info

    def _far_above(self, x):
        """Some element with a bare power law carries more than pd_overshoot times its Kc in the state x."""
        st = self.stiff & ~self.shunted
        if self.pd_overshoot is None or not st.any():
            return False
        return bool(np.any(np.linalg.norm(self.g(x)[st], axis=1) > self.pd_overshoot * self.kc[st]))

    def _update_size(self, dg, x):
        """How large a Newton update dg (per triangle) is: for the convergence test, relative to Kc in the
        elements with a power law and to a current scale in the others (the largest Kc of the model, or the
        largest current of the iterate where nothing has a Kc); and for the cap on the step, among the
        power-law elements only. An ohmic element has no Kc: its law object reports 1 A/m, and until 0.33.0 that
        was used for both, so that every step was cut to 2 A/m in copper and converged to 1e-8 A/m."""
        d = np.linalg.norm(dg, axis=1)
        st = self.stiff
        scale = self.kc
        if self.shunted.any():
            # A power law with a parallel path (the tape's copper) carries more than Kc once Kc has fallen, and
            # is then as linear as the copper: the scale of its update is the current it carries. Measured
            # against a Kc at its floor above Tc, every step was cut to 2e-6 of the current (0.37.0). And one
            # whose Kc is below a thousandth of the model's largest IS the copper, whatever it carries: with
            # the current still zero in a stretch without critical current nothing was allowed to start (0.40.0).
            scale = np.where(self.shunted, np.maximum(self.kc, np.linalg.norm(self.g(x), axis=1)), self.kc)
            st = st & ~(self.shunted & (self.kc < 1e-3 * float(self.kc[self.stiff].max())))
        cap = float((d[st] / scale[st]).max(initial=0.0))
        if self.cut_rule == "share" and self.shunted.any():
            # ``Model2D``'s rule (its ``_cap_ratio`` has the text and the measurement of one against the other: the
            # same Newton iterations on all 25 quench tests): the superconductor's share 1 - g dE/dK of the update
            # against Kc. The convergence test keeps this model's measure.
            sh = np.ones(self.mesh.Ne)
            dE = self._law(np.sqrt(np.sum(self.g(x) ** 2, axis=1) + (1e-6 * self.kc) ** 2))[1]
            sh[self.shunted] = np.clip(1.0 - self.aux[self.shunted] * dE[self.shunted], 0.0, 1.0)
            cut = float((d * sh / self.kc)[self.stiff].max(initial=0.0))
            return (cap if st.all() else max(cap, float(d[~st].max(initial=0.0)) / (float(self.kc[st].max()) if st.any() else 1.0))), cut
        if st.all():
            return cap, cap
        ref = float(self.kc[st].max()) if st.any() else max(float(np.linalg.norm(self.g(x), axis=1).max(initial=0.0)), float(d.max(initial=0.0)), 1e-300)
        return max(cap, float(d[~st].max(initial=0.0)) / ref), cap

    def _residual_at_rounding(self, r, terms, tol=1e-10):
        """The residual r is below tol of the size of its own terms, separately in the rows that are voltages
        (T, psi, the volume's unknowns) and in those that are currents (the conservation of charge on V)."""
        N = self.N
        amp = np.zeros(N, bool)
        amp[self.nT + self.npsi : self.vol0] = True
        for rows in (amp, ~amp):
            if rows.any():
                size = sum(float(np.linalg.norm(np.asarray(q)[:N][rows])) for q in terms if np.ndim(q))
                if float(np.linalg.norm(r[:N][rows])) > tol * size:
                    return False
        return True

    def _jac(self, J):
        """The Newton matrix's sparse part on the unknowns: the resistive Jacobian and the contacts' linear part."""
        N = self.N
        Jn = J[:N][:, :N]
        return (Jn if self.LinN is None else Jn + self.LinN).tocsc()

    def _potential_settled(self, dx, x):
        """The update of psi and V is small beside their values (the test on K does not see V)."""
        if not self.nV:
            return True
        a, b = self.nT, self.vol0
        return bool(np.max(np.abs(dx[a:b])) < 1e-6 * (np.max(np.abs(x[a:b])) + np.max(np.abs(dx[a:b])) + 1e-300) or np.max(np.abs(dx[a:b])) == 0.0)

    def Mv(self, v):
        """Mall v for a full state vector (unknowns, then terminals)."""
        if self._res is not None:
            be = self._res["backend"]
            return be.host(self._Mv_resident(be.to(np.asarray(v, dtype=float))))
        if self.compressed:
            K = np.zeros((self.Dx[0].shape[0], 3))
            for c in self.cop.comps:
                K[:, c] = self.Dx[c] @ v
            PK = self.cop.apply_currents(K)
            return MU0 / (4.0 * np.pi) * sum(self.DxT[c] @ PK[:, c] for c in self.cop.comps)
        return self.Mall @ v

    def make_resident(self, kind):
        """Keep the vectors on a device ("gpu", or "batched": numpy) through the products and GMRES from now on;
        None: the host again. The far fields must be on the same device (``compress=dict(device=kind)``)."""
        if kind is None:
            self._res = None
            return
        from ..linalg.device import Backend

        be = Backend(kind)
        self.cop.resident(be)
        self._res = dict(backend=be, Dx=[be.csr(self.Dx[c]) if c in self.cop.comps else None for c in range(3)],
                         DxT=[be.csr(self.DxT[c]) if c in self.cop.comps else None for c in range(3)])  # fmt: skip

    def _Mv_resident(self, v):
        """``Mv`` with v and the result on the device of ``compress=dict(device=...)``."""
        r = self._res
        xp, Dx, DxT = r["backend"].xp, r["Dx"], r["DxT"]
        K = xp.zeros((Dx[self.cop.comps[0]].shape[0], 3))
        for c in self.cop.comps:
            K[:, c] = Dx[c] @ v
        PK = self.cop.apply_currents_resident(K)
        return MU0 / (4.0 * np.pi) * sum(DxT[c] @ PK[:, c] for c in self.cop.comps)

    def _solve_compressed(self, dt, J, rhs, decrease, eta=None):
        """(M / dt + J) dx = rhs with M as an operator: flexible GMRES, preconditioned by a sparse LU of
        M_near / dt + J. The tolerance follows the Newton residual (Eisenstat-Walker): loose while the residual
        is far from zero, tight as it falls, so that no accuracy is spent on steps that will be corrected."""
        kr, N = self.krylov_compressed, self.N
        if eta is not None:
            pass  # a tolerance of the caller's (the border of a network: a column, not a Newton correction)
        elif decrease is None or self._eta is None:
            eta = self._eta = kr["eta_0"]
        else:
            e_new, guard = kr["gamma"] * decrease**2, kr["gamma"] * self._eta**2
            eta = self._eta = float(min(max(max(e_new, guard) if guard > 0.1 else e_new, kr["eta_min"]), kr["eta_max"]))
        pad = np.zeros(N + self.nt)
        extra = self._extra  # the term of Kc(B(x)), where it is asked for: in the operator, not in the preconditioner

        def op(v):
            pad[:N] = v
            y = self.Mv(pad)[:N] / dt + J @ v
            return y if extra is None else y + extra(v)

        def factor():
            if self.pc == "hlu":
                return self._hlu_factor(dt, J)
            A_ = (self.Mn / dt + J).tocsc()

            def sparse():
                lu = None
                if kr["ordering"] == "symmetric":
                    # The matrix is symmetric and quasi-definite (positive on T and psi, negative on V): scaled by
                    # its diagonal it has an LDL^T for any symmetric ordering, and a fill-reducing one without
                    # pivoting is far sparser than COLAMD on a wound stack, where the near field of a triangle spans
                    # many turns (20 turns of the Pancake3D coil: 11 s against minutes; residual of a solve 2e-2,
                    # which is a preconditioner's).
                    try:
                        lu = splu_symmetric(A_)  # scaled to a unit diagonal, no pivoting (``linalg.factor``)
                    except RuntimeError:  # a zero pivot: the general factorisation instead
                        lu = None
                if lu is None:
                    lu = splu(A_, permc_spec=(kr["ordering"] if kr["ordering"] not in (None, "symmetric") else None) or ("COLAMD" if self.nV else "MMD_AT_PLUS_A"))
                return lu

            # the near field is dense enough on stacks and windings (23 % of n^2 on 8 tapes) that LAPACK's threaded
            # dense factorisation beats serial SuperLU by 9-19x (``linalg.factor``); Cholesky where it is SPD (no
            # potential V: the quasi-definite one has a negative block), LU if a pivot says it is not
            lu = factorize(A_, sparse, spd=not self.nV and self._near_spd)
            if getattr(lu, "kind", "") == "lu" and not self.nV:
                self._near_spd = False  # it was not: do not try Cholesky again
            # what it cost and what an iteration with it costs, in multiply-adds (counted, not timed, so that a
            # run does not depend on the load of the machine): sum over the pivots of (column of L) x (row of U);
            # two triangular solves and one product with the compressed operator
            cost, nnz_lu = factor_work(lu)
            self.stats["factorisations"] += 1
            return lu, cost, 2.0 * nnz_lu + self._op_cost

        # The rule is ``linalg.precond.KeptPreconditioner``'s, with this model's choices: a factorisation that is out
        # of date (another dt, or iteration counts that have drifted) is replaced only once the extra iterations it
        # has cost add up to the work of a new one (``patience`` times it): with a volume conductor a factorisation
        # costs as much as hundreds of iterations, with sheets alone a few. The settings are read at every solve.
        kept = self._kept
        kept.refresh, kept.drift, kept.key_change, kept.patience, kept.always = kr["refresh"], kr["drift"], kr["dt_change"], kr["patience"], kr["always"]
        # the floor of the residual is the rounding of its terms, which cancel: it scales with them and not with
        # a right-hand side that Newton has already driven to zero
        atol = kr["floor"] * self._scale + 1e-300

        def run(P, x0):
            y, its, ok, _ = fgmres(op, P.solve, rhs, eta, kr["m"], atol=atol, x0=x0)
            return y, its, ok

        if self._res is not None:  # the Krylov vectors and the products on the device; the preconditioner's solve on the host
            be = self._res["backend"]
            xp, Jd, padd = be.xp, be.csr(J), be.xp.zeros(N + self.nt)

            def op_d(v):
                padd[:N] = v
                y = self._Mv_resident(padd)[:N] / dt + Jd @ v
                return y if extra is None else y + be.to(extra(be.host(v)))  # the field evaluation has its own device

            def run(P, x0):
                y, its, ok, _ = fgmres(op_d, be.wrap_host(P.solve), be.to(rhs), eta, kr["m"], atol=atol, xp=xp, x0=None if x0 is None else be.to(x0))
                return be.host(y), its, ok

        y, its, ok = kept.solve(dt, factor, run, kr["m"])
        self.stats["gmres"] += its
        if not ok:
            self.stats["gmres_failures"] += 1
            import warnings

            warnings.warn(f"Model3D: GMRES did not reach {eta:g} in 2 x {kr['m']} iterations, the second time from its iterate; the Newton correction is inexact. "
                          "Widen the near field of the preconditioner (compress=dict(pc_factor=...)) or raise krylov_compressed['m'].", stacklevel=3)  # fmt: skip
        return y

    def _hlu_factor(self, dt, J):
        """The preconditioner of ``compress=dict(pc="hlu")``: inv(M / dt + J) with ALL of M, by a hierarchical
        factorisation (``linalg.hodlr``). M between the unknowns is compressed once per model, to ``pc_tol``, from
        its entries (``compressed.entry_blocks``); the factorisation is for this dt and this J, which enters
        exactly (it is sparse). The unknowns of one mesh node are kept in one cluster."""
        from ..linalg.hodlr import Hodlr
        from .compressed import entry_blocks

        N = self.N
        if self._hodlr is None:
            block, X, kernel = entry_blocks(self.cop, self.Dx, N)
            # T, psi and V at one mesh node stay together (``Hodlr``'s groups): the node where each unknown is largest
            Nn, nT = self.mesh.N, self.nT
            maps = abs(sp.hstack([self.mesh.Q[:, :nT], sp.csr_matrix((Nn, N - nT))]) + self.Ppsi[:, :N] + self.PV[:, :N]).tocsc()
            node = np.full(N, -1)
            for j in np.nonzero(np.diff(maps.indptr))[0]:
                seg = slice(maps.indptr[j], maps.indptr[j + 1])
                node[j] = maps.indices[seg][np.argmax(maps.data[seg])]
            has = node >= 0
            X[has] = self.mesh.p[node[has]]
            if self.pc_coords is not None:
                # the caller's coordinates for the bisection, per mesh node: cuts then follow them instead of planes in
                # space (a winding's turn number: a cut between two turns meets one turn's unknowns, a plane all turns')
                pcx = np.asarray(self.pc_coords, float).reshape(Nn, -1)
                X = np.full((N, pcx.shape[1]), np.nan)
                X[has] = pcx[node[has]]
            groups = np.where(has, node, Nn + np.arange(N))
            lost = np.isnan(X[:, 0])
            if lost.any():  # an unknown with neither a node nor a current: where the unknowns it is coupled to are
                pat = abs(self._jac(J)).tocsr()
                for _ in range(8):
                    if not lost.any():
                        break
                    w = pat @ (~lost).astype(float)
                    Xn = pat @ np.where(lost[:, None], 0.0, X)
                    got = lost & (w > 0.0)
                    X[got] = Xn[got] / w[got, None]
                    lost = lost & ~got
                X[lost] = np.nanmean(X, axis=0)
            threads = resolve_threads(self._pc_threads)  # as ``PointHMatrix``
            self._hodlr = Hodlr(X, block, groups=groups, kernel=kernel, threads=threads, **self.pc_options)
        inv = self._hodlr.factor(1.0 / dt, sp.csr_matrix(J))
        self.stats["factorisations"] += 1
        self.stats["hlu_factor_s"] += inv.t_factor
        return inv, inv.factor_cost, inv.solve_work + self._op_cost

    def _solve(self, dt, J, rhs, decrease=None, eta=None):
        """(M / dt + J) dx = rhs. Dense, "direct": factorise and solve. Dense, "krylov": flexible GMRES on the
        exact matrix, preconditioned by the LU factors of an earlier Newton matrix. After a solve that needed more
        than ``krylov["refresh"]`` iterations the next system is factorised and solved directly, and its factors
        are kept (the research code's scheme, with the true residual as the stopping test; until 0.122.8 the
        new factors were made at once, of the matrix just solved). Compressed: ``_solve_compressed``."""
        if self.compressed:
            return self._solve_compressed(dt, J, rhs, decrease, eta)

        def factor():
            self.stats["factorisations"] += 1
            # LAPACK's LU as it is, not ``linalg.factor.DenseFactor``: tried in 0.122.11 and slower. That class forms
            # the explicit inverse after four solves, which pays for a preconditioner that serves hundreds; this one
            # serves about 28 before it is replaced (3337 unknowns: 32.5 s against 26.8 s, the same solves).
            # No counted cost is returned, because the rule that would use it was measured and earns nothing
            # (0.122.46, ALGORITHMS dup. 8): the dense 2D model's budget rule here, with an LU counted as n^3 2/3
            # multiply-adds at the BLAS-3 weight against 2 n^2 per iteration (worth n / 48 iterations), on a strip
            # through a field cycle with 78 steps. 1501 unknowns: 77 factorisations and 2983 iterations against 74
            # and 2555 with the count of 10 (7.0 s, 6.3 s); 2997 unknowns: 69 and 4498 against 92 and 3078 (38.5 s,
            # 40.2 s). The same cost, split differently. A count of 20: 38 and 4427 at 1501 (8.2 s).
            return sla.lu_factor(self.M / dt + J.toarray(), check_finite=False), 0.0, 0.0

        direct = lambda lu: sla.lu_solve(lu, rhs, check_finite=False)
        kept = self._kept_dense
        extra = self._extra
        if extra is not None:
            # with the term of Kc(B(x)) the matrix is not assembled: GMRES on the whole of it, preconditioned by the
            # factors of the matrix without the term, made new for this solve (a dense model is small)
            kept.reset()
            kept.make(dt, factor)
            lu = kept.P
            y, its, ok, _ = fgmres(lambda v: self.M @ v / dt + J @ v + extra(v), lambda v: sla.lu_solve(lu, v, check_finite=False), rhs, self.krylov["eta"],
                                   self.krylov["m"], atol=1e-14 * self._scale + 1e-300)  # fmt: skip
            self.stats["gmres"] += its
            if not ok:
                self.stats["gmres_failures"] = self.stats.get("gmres_failures", 0) + 1
            return y
        if self.linear == "direct" or (self.linear == "auto" and self.N < self.linear_auto):
            kept.reset()  # factorise and solve, every time; nothing is kept on this path
            kept.make(dt, factor)
            return direct(kept.P)
        kr = self.krylov
        kept.refresh = kr["refresh"]

        def run(lu, x0):
            y, its, ok, _ = fgmres(lambda v: self.M @ v / dt + J @ v, lambda v: sla.lu_solve(lu, v, check_finite=False), rhs, kr["eta"], kr["m"],
                                   atol=1e-14 * self._scale + 1e-300, x0=x0)  # fmt: skip
            return y, its, ok

        y, its, _ = kept.solve(dt, factor, run, kr["m"], direct=direct)
        self.stats["gmres"] += its
        return y

    # ------------------------------------------------------------------------------------------- post
    def energy(self, x):
        """Magnetic energy of the sheet currents (J), of the fundamental domain (per period)."""
        return 0.5 * float(x @ self.Mv(x))

    def moment(self, x):
        """Magnetic moment (A m^2) of the fundamental domain, 1/2 int r x K dS. For a periodic strip use
        ``moment_periodic``: half of the moment of an endless conductor sits in the return at infinity."""
        m = self.mesh
        K = self.K(x)
        return 0.5 * np.sum(m.area[:, None] * np.cross(m.cent, K), axis=0)

    def moment_periodic(self, x, axis=1):
        """Transverse moment per period (A m^2) of a structure periodic along ``axis``:
        int r_perp x (K_axis e_axis) dS; the currents across the axis close at infinity."""
        m = self.mesh
        K = self.K(x)
        Ka = np.zeros_like(K)
        Ka[:, axis] = K[:, axis]
        mm = np.sum(m.area[:, None] * np.cross(m.cent, Ka), axis=0)
        mm[axis] = 0.0
        return mm

    def hole_currents(self, x):
        """Net current circulating around each hole (A): the value of T on its rim."""
        return x[self.mesh.n_int : self.mesh.n_int + self.mesh.n_holes].copy()

    def strand_currents(self, x):
        """Net current of every strand (A), in the order of ``mesh.strands``: the prescribed terminals and, for
        strands joined at the ends (``parallel``), each one's share."""
        return self._Qstrand @ x

    def terminal_currents(self, x):
        """Transport current of each terminal (A): T = -I on it. Positive along n x a, a from the rim to the terminal
        across the strand (``em3d.mesh``): +y on ``rect_mesh``, towards +z on the cables of ``conductors.tape_cables``."""
        return x[self.N :].copy()

    def record(self, x, t, B, books, V=None):
        T = self.Q @ x
        s = np.linalg.norm(self.g(x), axis=1)
        r = dict(t=t, x=x.copy(), T=T, B=np.asarray(B, float).copy(), K=s, kc=self.kc.copy(), m=self.moment(x), W=self.energy(x),
                 I=self.terminal_currents(x), V=np.zeros(self.nt) if V is None else V.copy(), **books)  # fmt: skip
        if self.nV or self.npsi:
            # nodal psi and electric potential (zero on conductors without a contact or an electrode); with a
            # volume, ``potential_all`` has the sheets' nodes and then the volume's
            r["psi"], r["potential"] = self.Ppsi @ x, self.PV @ x
            pot = r["potential"] if self.vol is None else np.concatenate([r["potential"], self.PV_v @ x])
            if self.vol is not None:
                r["potential_volume"], r["potential_all"] = self.PV_v @ x, pot
            # per contact: the integral of |j|, and the net current from the first region into the second
            r["contact_current"] = [float(np.abs(mortar.transfer_density(c["quad"], pot, c["rho"])) @ c["quad"]["w"]) for c in self.contacts]
            r["contact_net_current"] = [float(mortar.transfer_density(c["quad"], pot, c["rho"]) @ c["quad"]["w"]) for c in self.contacts]
            r["electrode_potential"] = {el["name"]: (0.0 if el["ground"] else float(x[el["index"]])) for el in self.electrodes}
            if any("triangles" in el for el in self.electrodes):
                r["electrode_power"] = {el["name"]: self._electrode_layer(el, x)[0] for el in self.electrodes if "triangles" in el}  # W in the layer
        if self.self_field:
            r["Bself"] = self.self_field_at_centroids(x)  # (Ne, 3), tesla: what Kc saw besides the applied field
        if self.vol is not None:
            r["Jvol"] = self.volume_current(x)  # (Nt, 3), A/m^2
        return r

    # ------------------------------------------------------------------------------------------- time loop
    def run(self, B, t_end, t_start=0.0, breakpoints=(), record=None, record_all=False, dt_max=1.0, dt_min=1e-12, dt_corner=None, growth=1.3,
            x0=None, scheme="bdf2", on_record=None, callback=None, report=None, verbose=False, currents=None, source_currents=None,
            electrode_currents=None, thermal=None, network=None, network_state=None, lte=None, stop=None, dt_start=None):  # fmt: skip
        """B: t -> applied field (3,) in tesla, uniform in space (None: no field). currents: t -> the transport
        current of every terminal (A), default zero. source_currents: t -> the current (A) of every source
        given to the model (``sources=``: coils), default zero. electrode_currents: t -> the current (A) into
        the conductor through every electrode that is not grounded, in their order, default zero. Steps of dt_max, landing on ``breakpoints``
        (corners of B(t) and of the currents) and ``record`` times; halved when Newton fails and grown back by
        ``growth``.
        dt_corner: the first step after every breakpoint (it then grows by ``growth`` up to dt_max), and of the
        run. None (the default): with "bdf2" dt_max / 20 after every breakpoint, growing back by ``growth`` or
        1.3 per step, whichever is larger; with "euler" no short step (as up to 0.38.0); the run's own first step
        is dt_max either way. False: never a short step.
        The relaxation behind a corner is fastest at its start: with long first steps the loss of a hold is
        far too large in either scheme.
        scheme: "bdf2" (the default since 0.38.0: second order; an Euler step at the start and after every
        breakpoint; quote the trapezoid books, ``Qtr`` and not ``Q``) or "euler" (implicit Euler, first order: the
        scheme of the reference values up to 0.37.0). Records carry t, x, T (nodes), B, K and kc (triangles), the moment m (A m^2), the
        magnetic energy W, and the books:
          Q, Qtr   loss (J): dt x power at the end of the step, and the trapezoid
          Wext     work of the applied field and of the sources on the currents, -sum x . (b dB + dphi) (rectangle book)
          Wsrc     work of the current sources at the terminals and at the electrodes, sum I V dt (rectangle book)
          Qc, Qctr loss in the contacts (J), int (V_k - V_l)^2 / rho_c: rectangle and trapezoid books (0 without contacts)
          Qv, Qvtr loss in the volume conductor (J): rectangle and trapezoid books (0 without one)
          Dnum     implicit Euler's numerical dissipation: Wext + Wsrc = Q + Qc + Qv + (W - W_0) + Dnum (nan with bdf2)
          Wexttr, Wsrctr  the trapezoid books of the two works: with bdf2 the check is that
                   Wexttr + Wsrctr - (W - W_0) - Qtr - Qctr - Qvtr is small beside the loss (it is not zero, and it
                   falls with the error of the loss)
        With iron (``Model3D(iron=)``) records carry ``iron`` (the ``IronState``: its boundary data give the
        field anywhere afterwards, ``field_at(x, X, iron_state=)``), ``B_iron`` at the triangles and the books
        ``Wiron``, ``Wirontr``: the work of the iron's field on the currents, which joins Wext in the balance.
        lte: error-driven steps instead of dt_max with growth (``linalg.stepctl``): a relative tolerance, or a
        dict with rtol (default 1e-3), atol ({block: value}; the blocks are "T" (the stream function, A), "psi",
        "V", "volume", "I" (a network's currents), "temperature"; default for each: rtol times the block's
        largest entry), dt_restart (the step after a breakpoint; default 1e-3 of the span to the next). With
        "bdf2" the estimate is second order (the distance to the quadratic through the last three states), with
        "euler" first order. dt_max stays a cap; dt_corner and growth are ignored. Quote the trapezoid books.
        network: a circuit network (``circuits.Diagonal``, or anything with its interface) that closes the
        circuits in ``network.free`` instead of their currents being prescribed: a voltage source, a resistor, a
        dump. The circuits are the terminals, then the electrodes that carry a current, then the sources
        (``self.circuit_names``); ``lumped_inductance`` of the model is in series with them. The currents of
        the other circuits come from ``currents``, ``electrode_currents`` and ``source_currents`` as before.
        network_state: dict(I=(nc,), z=) to start the free currents and the network's unknowns from (default:
        the prescribed functions' values at t_start, and zero). Records then carry ``circuit_current`` and
        ``circuit_voltage`` (nc,), and the books ``Wnet``, ``Wnettr``: the work of the network on all
        circuits, sum I_c V_c dt (rectangle and trapezoid).
        thermal: an ``quench.sheets3d.Conduction``: the temperature is stepped with the currents and fed back into
        the laws. Records then carry ``temperature`` (per triangle), ``temperature_volume`` (per tetrahedron)
        and ``temperature_nodes`` (the heat model's); ``self.thermal.energy`` is the heat book. With
        ``T_stop`` set the run ends when an element reaches it (``self.stopped``).
        stop: (model, x, t) -> None or a reason (str), asked after every accepted step: with a reason the run
        ends there (``self.stopped`` = dict(t, reason); ``self.last`` holds the state), as ``T_stop`` does.
        dt_start: the first step is no longer than this (a run that goes on from another's state takes the
        other's last step, ``last["dt"]``, instead of starting over with dt_max or the controller's restart).
        Returns the list of records."""
        if scheme not in ("euler", "bdf2"):
            raise ValueError("scheme must be 'euler' or 'bdf2'")

        tw = time.time()
        bdf = scheme == "bdf2"
        stops = Stops(t_start, t_end, breakpoints, record)
        bps = stops.times
        Bf = (lambda t_: np.zeros(3)) if B is None else (lambda t_: np.asarray(B(t_), float))
        if B is not None and self.images.n > 1:
            # The image m sees the field s R^T B, so a uniform field must satisfy s R B = B for every image, or the
            # model is that of another problem. Refused for rotated images (a sector); a warning for mirrors, where
            # the check came later (0.51.0) than the feature.
            for t_ in sorted({t_start, t_end, 0.5 * (t_start + t_end), *[b for b in breakpoints if t_start < b < t_end]}):
                if self.images.field_mismatch(Bf(t_)) > 1e-9:
                    msg = (f"Model3D.run: the uniform field {Bf(t_).tolist()} T at t = {t_:g} s does not have the symmetry of the images "
                           "(s R B = B for every image: along the axis of a periodic sector, across the axis of a dipole's antiperiodic one, "
                           "none for a quadrupole; for a mirror plane with s = +1 only the components in the plane, with s = -1 only the "
                           "one along its normal).")  # fmt: skip
                    if not self.images.diagonal:
                        raise ValueError(msg + " Drive a sector model by sources that have the symmetry.")
                    import warnings

                    warnings.warn(msg + " The result is not that of this uniform field.", stacklevel=2)
                    break
        If = (lambda t_: np.zeros(self.nt)) if currents is None else (lambda t_: np.asarray(currents(t_), float).reshape(self.nt))
        ns = len(self.sources)
        Sf = (lambda t_: np.zeros(ns)) if source_currents is None else (lambda t_: np.asarray(source_currents(t_), float).reshape(ns))
        if source_currents is not None and not ns:
            raise ValueError("source_currents given, but the model has no sources")
        ne_ = len(self.driven)
        Ef = (lambda t_: np.zeros(ne_)) if electrode_currents is None else (lambda t_: np.asarray(electrode_currents(t_), float).reshape(ne_))
        if electrode_currents is not None and not ne_:
            raise ValueError("electrode_currents given, but the model has no electrode that carries a current")
        x = np.zeros(self.N + self.nt) if x0 is None else x0.copy()
        t = t_start
        Bt = Bf(t)
        St = Sf(t)
        x[self.N :] = If(t)
        net = network
        nt_ = self.nt
        nd_ = self.N + self.nt
        if net is not None:
            if self.newton == "pd":
                raise NotImplementedError("a network with the primal-dual Newton")
            Ic = np.concatenate([x[self.N :], Ef(t), St])
            zc = np.zeros(int(net.nz))
            if network_state is not None:
                Ic = np.asarray(network_state.get("I", Ic), float).copy()
                zc = np.asarray(network_state.get("z", zc), float).reshape(int(net.nz)).copy()
                x[self.N :], St = Ic[:nt_], Ic[nt_ + ne_ :].copy()
            Ic_prev, Vc = None, np.zeros(self.nc)
            zc_prev = None
            Wnet = Wnettr = 0.0
            Pnet_prev = 0.0 if not np.any(Ic) else None  # the network's power at the start: zero without current, unknown otherwise
        else:
            Ic = zc = Vc = Ic_prev = zc_prev = None
        fe = self.iron
        bi = bi_prev = st_iron = None
        Wiron = Wirontr = 0.0
        if fe is not None:  # the iron's state in the field of the starting state
            st_iron = fe.solve(self.iron_source(x, Bt, St if ns else None))
            bi, self._B_iron = self._iron_fluxes(st_iron)
            self.iron_state = st_iron
        self.thermal, self.stopped = thermal, None
        if thermal is not None:
            thermal.begin(self)
        self.update_kc(Bt, x=x, source_currents=St)
        self._heat_prev = self.heat_sources(x) if thermal is not None else None
        _, _, s, E = self.resistive(x)
        P_prev = float((self.mesh.area * E * s).sum())
        Q = Qtr = Wext = Wsrc = Dnum = Qc = Qctr = Qv = Qvtr = Wexttr = Wsrctr = 0.0
        # The supply's power at the start of a step, for the trapezoid book of its work: zero in a run from rest,
        # UNKNOWN in a run that goes on from a state with current and after every corner, where the voltage jumps
        # with the rate of the current. The step after it is booked from its end (as ``Model2D`` has always done).
        # Until 0.122.48 the trapezoid went across: half the restart step times the jump of I V, 2.8 % of the loss
        # of a strip ramped to 70 % and held (1.4 % at half the step).
        Psrc_prev = 0.0 if not (np.any(x[self.N :]) or np.any(Ef(t))) else None
        contact_power = lambda xx: float(xx @ (self.Lc @ xx)) if self.Lc is not None else 0.0
        volume_power = lambda xx: float(xx @ (self.Rvol @ xx)) if self.vol is not None else 0.0
        Pc_prev, Pv_prev = contact_power(x), volume_power(x)
        V = np.zeros(self.nt)
        out, trace = [], dict(t=[t], B=[Bt.copy()], Q=[0.0], Qtr=[0.0], Qctr=[0.0], Qvtr=[0.0], W=[self.energy(x)], m=[self.moment(x)], I=[x[self.N :].copy()], V=[V.copy()])
        books = lambda: dict(Q=Q, Qtr=Qtr, Wext=Wext, Wsrc=Wsrc, Dnum=Dnum, Qc=Qc, Qctr=Qctr, Qv=Qv, Qvtr=Qvtr, Wexttr=Wexttr, Wsrctr=Wsrctr)
        if report is not None:
            self.report_setup(report, dict(scheme=scheme, t_start=t_start, t_end=t_end, breakpoints=list(breakpoints), dt_max=dt_max,
                                           dt_corner=dt_max / 20.0 if bdf and dt_corner is None else dt_corner, growth=growth, record=None if record is None else list(record)))  # fmt: skip

        if thermal is not None:
            trace["Tmax"] = [float(thermal.T_elem.max())]

        def rec():
            r = self.record(x, t, Bt, books(), V)
            if ns:
                r["source_currents"] = St.copy()
            if network is not None:
                r.update(circuit_current=Ic.copy(), circuit_voltage=Vc.copy(), network_z=zc.copy(), Wnet=Wnet, Wnettr=Wnettr)
            if self.iron is not None:
                r.update(iron=st_iron, B_iron=self._B_iron.copy(), Wiron=Wiron, Wirontr=Wirontr)
            if thermal is not None:
                Te = thermal.T_elem
                r["temperature"], r["temperature_volume"], r["temperature_nodes"] = Te[: self.mesh.Ne], Te[self.mesh.Ne :], thermal.Tn.copy()
            out.append(r)
            if on_record is not None:
                on_record(r)

        if record is None or stops.is_record(t_start) or record_all:
            rec()
        explicit_corner = dt_corner is not None and dt_corner is not False
        corner_recovery = False
        dt = min(dt_max, dt_corner) if explicit_corner else dt_max
        ctl = None
        if lte is not None:

            lte = dict(lte) if isinstance(lte, dict) else dict(rtol=float(lte))
            ctl = LTEController(rtol=lte.get("rtol", 1e-3), dt_min=dt_min, dt_max=dt_max, order=2 if bdf else 1, estimate=lte.get("estimate", "lte"), scale=lte.get("scale", "state"))
            atol_given = dict(lte.get("atol") or {})
            a_, b_, N_ = self.nT, self.nT + self.npsi, self.N

            def state_of(xx, II=None, Th=None):
                st = {"T": np.concatenate([xx[:a_], xx[N_:]])}
                for key, v in (("psi", xx[a_:b_]), ("V", xx[b_ : self.vol0]), ("volume", xx[self.vol0 : N_])):
                    if len(v):
                        st[key] = v
                if II is not None:
                    st["I"] = II
                if Th is not None:
                    st["temperature"] = Th
                return st

            restart = lambda t_, tb_: min(dt_max, lte.get("dt_restart", 1e-3 * (tb_ - t_)))
            ctl.start(state_of(x, Ic, None if thermal is None else thermal.Tn))
            dt = restart(t, bps[1])
            self.stats["lte_rejected"] = self.stats.get("lte_rejected", 0)
        if dt_start is not None:
            dt = min(dt, float(dt_start))
        x_prev = B_prev = S_prev = None
        hist = History(bdf)  # the last step, and whether two states of one smooth stretch are there
        t_ckpt = time.time()
        loop = RunLoop(stops, dt_min, "Model3D.run")

        def propose(t, tb):
            return min(dt, dt_max)

        def attempt(t, t1, _, land):
            h = t1 - t
            B1, S1 = Bf(t1), Sf(t1)
            kc_save, Bi_save = self.kc.copy(), self._B_iron
            f = hist.factor(h)
            guess = None if f is None else x + (x - x_prev) * f
            xo, Bo, So, he = x, Bt, St, h
            c = hist.bdf2(h) if net is None or zc_prev is not None else None
            if c is not None:
                c1, c2, a0 = c
                xo, Bo, So, he = c1 * x + c2 * x_prev, c1 * Bt + c2 * B_prev, c1 * St + c2 * S_prev, h / a0
            flux_rate = self.src_phi @ (S1 - So) / he if ns else 0.0
            if ne_:  # the electrodes' currents enter the conservation of charge (not a rate: an algebraic row)
                flux_rate = flux_rate + self.inj @ Ef(t1)
            n_pass = max(1, self.kappa_iters if hist.smooth and self.kc_extrapolate else max(self.kappa_iters, self.kappa_iters_corner)) if self.self_field else 1

            if net is not None:  # the currents the network does not close, the old ones the rates are taken from, a guess
                Ip1 = np.concatenate([If(t1), Ef(t1), S1])
                Ico = Ic if Bo is Bt else c1 * Ic + c2 * Ic_prev
                # the network's history combined like the currents' (0.122.25): see ``Model2D.run_circuit``
                zco = zc if Bo is Bt else c1 * zc + c2 * zc_prev
                Ig = Ic if Ic_prev is None else Ic + (Ic - Ic_prev) * f
                S1 = np.where(np.isin(np.arange(nt_ + ne_, self.nc), list(net.free)), Ig[nt_ + ne_ :], S1)  # for Kc: the guessed currents of free sources
            else:
                Ip1 = Ico = Ig = zco = None

            bio = None if fe is None else (bi if Bo is Bt else c1 * bi + c2 * bi_prev)  # the iron's flux the rate is taken from

            def do_step(x=x, guess=guess, B1=B1, S1=S1, xo=xo, Bo=Bo, he=he, t1=t1, flux_rate=flux_rate, n_pass=n_pass, Ip1=Ip1, Ico=Ico, Ig=Ig, zc=zc, zco=zco,
                        bio=bio, bi=bi, st_iron=st_iron):  # fmt: skip
                # the self field of the extrapolated state (of the last one on a first step): corrected by the passes below
                self.update_kc(B1, x=x if guess is None or not self.kc_extrapolate else guess, source_currents=S1)
                xg = x if guess is None else guess
                Igs, zgs = Ig, zc  # a network's start: the extrapolated currents, and from the second pass on those of the pass before (as xg)
                bi_new, st_new = bi, st_iron
                b_prev = f_prev = None
                for itp in range(self.iron_maxit if fe is not None else 1):
                    fi = 0.0 if fe is None else (bi_new - bio)[:nd_] / he  # the iron's flux, frozen for this pass
                    fr = flux_rate + fi
                    for kit in range(n_pass):
                        if net is None:
                            inside = self.kc_in_newton and self.self_field and self.newton != "pd"
                            self._kc_live = (B1, S1) if inside else None
                            try:
                                xn, info = self.step(xo, Bo, B1, he, I_new=If(t1), x_guess=xg, x_last=x, flux_rate=fr)
                            finally:
                                self._kc_live = None
                            S_now = S1
                            if inside and info["ok"]:
                                break  # Kc is that of xn already
                            if inside:  # the iteration with Kc inside did not converge: the passes, from the extrapolated Kc
                                self.stats["kc_fallbacks"] = self.stats.get("kc_fallbacks", 0) + 1
                                self.update_kc(B1, x=x if guess is None or not self.kc_extrapolate else guess, source_currents=S1)
                                xn, info = self.step(xo, Bo, B1, he, I_new=If(t1), x_guess=xg, x_last=x, flux_rate=fr)
                        else:
                            xn, In_, zn_, Vn_, info = self.step_net(xo, Bo, B1, he, net, t1, Ip1, Ico, zco, x_guess=xg, x_last=x, I_guess=Igs, z_guess=zgs, flux_rate=fi, I_last=Ic,
                                                                       source_flux_rate=None if fe is None or not ns else (bi_new - bio)[nd_:] / he)  # the sources' and electrodes' own flux is the network step's
                            info["net"] = (In_, zn_, Vn_)
                            S_now = In_[nt_ + ne_ :]
                            if info["ok"]:
                                Igs, zgs = In_, zn_
                        if not info["ok"] or kit == n_pass - 1:
                            break
                        self.stats["kc_passes"] += 1
                        if self.update_kc(B1, x=xn, source_currents=S_now) < self.kappa_tol:
                            break
                        xg = xn  # Kc has moved: the step again, from this solution
                    if fe is None or not info["ok"]:
                        break
                    # the iron in the field of this solution, and its flux through the sheets: frozen for the next pass
                    st_new = fe.solve(self.iron_source(xn, B1, S_now if ns else None), state=st_new)
                    b2, self._B_iron = self._iron_fluxes(st_new)
                    f2 = b2 - bi_new
                    change = float(np.linalg.norm(f2)) / max(float(np.linalg.norm(b2)), float(np.linalg.norm(bio)), 1e-300)
                    self.stats["iron_passes"] = self.stats.get("iron_passes", 0) + 1
                    info["iron"] = (st_new, b2, self._B_iron, itp + 1, change)
                    if change < self.iron_tol:
                        break
                    # the next frozen flux: the map's value, corrected by the secant through the last two passes
                    # (Anderson, depth 1). A plain fixed point contracts by (iron's share of the inductance) per
                    # pass: 6 passes for a ring round a sphere of mu_r = 1000, 3 with the secant.
                    if f_prev is not None and self.iron_accelerate:
                        df = f2 - f_prev
                        bi_new = b2 - float(f2 @ df) / max(float(df @ df), 1e-300) * (b2 - b_prev)
                    else:
                        bi_new = b2
                    b_prev, f_prev = b2, f2
                    self.update_kc(B1, x=xn, source_currents=S_now)
                    xg = xn
                return xn, info

            if thermal is None:
                (xn, info), th_ok = do_step(), True
            else:
                xn, info, th_ok = self._coupled(thermal, do_step, x, t, h, bdf)
            return bool(info["ok"] and th_ok), dict(xn=xn, info=info, kc=kc_save, Bi=Bi_save, B1=B1, S1=S1)

        def undo(res):
            self.kc, self._B_iron = res["kc"], res["Bi"]
            if thermal is not None:
                self.set_temperature(thermal.T_elem)

        def failed(t, t1, _, res):
            nonlocal dt
            dt = 0.5 * (t1 - t)

        def judge(res, h):
            xn, info = res["xn"], res["info"]
            st_new = res["state"] = state_of(xn, info["net"][0] if net is not None else None, None if thermal is None else thermal._pending[0])
            for key, v in st_new.items():  # an absolute floor per block: what rtol means for its largest entry
                ctl.atol[key] = atol_given.get(key, ctl.rtol * float(np.max(np.abs(v), initial=0.0)))
            return ctl.ratio(st_new, h)

        def retry(h, ratio):
            nonlocal dt
            self.stats["lte_rejected"] += 1
            dt = ctl.retry_dt(h, ratio)

        def commit(res, t0, t1, _, land, h_wanted, r_lte):
            nonlocal x, t, Bt, St, x_prev, B_prev, S_prev, dt, corner_recovery, P_prev, Pc_prev, Pv_prev, Psrc_prev, Q, Qtr, Qc, Qctr, Qv, Qvtr, Wext, Wexttr, Wsrc, Wsrctr, Dnum, V, t_ckpt
            nonlocal Ic, Ic_prev, zc, zc_prev, Vc, Wnet, Wnettr, Pnet_prev, st_iron, bi, bi_prev, Wiron, Wirontr
            xn, info, B1, S1 = res["xn"], res["info"], res["B1"], res["S1"]
            h = t1 - t
            p = float((self.mesh.area * info["E"] * info["s"]).sum())
            Q += h * p
            Qtr += 0.5 * h * (P_prev + p)
            P_prev = p
            pc = contact_power(xn)
            Qc += h * pc
            Qctr += 0.5 * h * (Pc_prev + pc)
            Pc_prev = pc
            pv = volume_power(xn)
            Qv += h * pv
            Qvtr += 0.5 * h * (Pv_prev + pv)
            Pv_prev = pv
            Ie1 = Ef(t1) if ne_ else np.zeros(0)
            if net is not None:  # what the network decided: the sources' and the electrodes' currents among them
                zc_prev = zc if np.any(zc) or not len(zc) else None  # all zeros: the network's start, which is no history
                Icn, zc, Vc = info["net"]
                S1, Ie1 = Icn[nt_ + ne_ :].copy(), Icn[nt_ : nt_ + ne_]
                pnet = float(Icn @ Vc)
                Wnet += h * pnet
                Wnettr += h * pnet if Pnet_prev is None else 0.5 * h * (Pnet_prev + pnet)
                Pnet_prev = pnet
                Ic_prev, Ic = Ic, Icn
            if fe is not None:  # the work of the iron's field on the currents, and its new state
                st_iron, bi_n, self._B_iron = info["iron"][:3]
                self.iron_state = st_iron
                Wiron += -float(xn @ (bi_n - bi)[:nd_])
                Wirontr += -0.5 * float((xn + x) @ (bi_n - bi)[:nd_])
                bi_prev, bi = bi, bi_n
            dflux = self.b_all @ (B1 - Bt) + (self.src_phi @ (S1 - St) if ns else 0.0)
            Wext += -float(xn @ dflux)
            Wexttr += -0.5 * float((xn + x) @ dflux)
            V = info["V"]
            psrc = float(xn[self.N :] @ V)
            if ne_:  # the supply's work through the electrodes: current in times potential
                psrc += float(Ie1 @ xn[[el["index"] for el in self.driven]])
            Wsrc += h * psrc
            Wsrctr += h * psrc if Psrc_prev is None else 0.5 * h * (Psrc_prev + psrc)
            Psrc_prev = psrc
            dxn = xn - x
            Dnum = float("nan") if bdf else Dnum + 0.5 * float(dxn @ self.Mv(dxn))
            if thermal is not None:
                thermal.commit()
                self._heat_prev = self._heat_last
                self.set_temperature(thermal.T_elem)
            x_prev, B_prev, S_prev = x, Bt, St
            hist.accepted(h)
            x, t, Bt, St = xn, t1, B1, S1
            if h >= dt_max:
                corner_recovery = False
            # back from a default corner step by at least 1.3 per step, whatever ``growth`` is
            dt = min(dt_max, h * (max(growth, 1.3) if corner_recovery else growth)) if h < dt_max else dt_max
            if ctl is not None:
                ctl.accept(res["state"], h)
                dt = ctl.next_dt(h, r_lte, h_wanted if h < h_wanted else None)
            if land and stops.is_corner(t):
                hist.corner()
                Psrc_prev = Pnet_prev = None  # the voltages jump with the rates: the next step's work from its end
                if ctl is not None:
                    ctl.reset(res["state"])  # the excitation's derivative jumps: no estimate across it
                    if not stops.done:
                        dt = restart(t, stops.next)
                elif explicit_corner:
                    dt = min(dt_max, dt_corner)
                elif bdf and dt_corner is None:
                    dt = min(dt, dt_max / 20.0)  # never longer than the step that would follow anyway
                    corner_recovery = True
            for k, v in (("t", t), ("B", Bt.copy()), ("Q", Q), ("Qtr", Qtr), ("Qctr", Qctr), ("Qvtr", Qvtr), ("W", self.energy(x)), ("m", self.moment(x)), ("I", x[self.N :].copy()), ("V", V.copy())):
                trace[k].append(v)
            hot = thermal is not None and thermal.T_stop is not None and float(thermal.T_elem.max()) >= thermal.T_stop
            if thermal is not None:
                trace["Tmax"].append(float(thermal.T_elem.max()))
            if record_all or stops.is_record(t) or hot:
                rec()
            if callback is not None:
                callback(self, x, t)
            if hot:
                return dict(t=t, reason=f"an element reached T_stop = {thermal.T_stop:g} K")
            why = stop(self, x, t) if stop is not None else None
            if why:
                return dict(t=t, reason=str(why))
            if report is not None and time.time() - t_ckpt > 120.0:
                t_ckpt = time.time()
                self.report_results(report, trace, x, loop.nsteps, loop.nrej, partial=True)
                report.checkpoint()
            return None

        def last_good():
            st = dict(t=t, x=x.copy(), dt=dt)
            if net is not None:
                st.update(I=Ic.copy(), z=zc.copy(), V=Vc.copy())
            return st

        loop.run(t, propose, attempt, commit, undo=undo, failed=failed, judge=None if ctl is None else judge, retry=retry, state=last_good)
        self.stopped = loop.stopped
        nsteps, nrej = loop.nsteps, loop.nrej
        self.nsteps, self.nrej = nsteps, nrej
        self.stats["steps"] += nsteps
        self.stats["rejected"] += nrej
        self.last = dict(x=x, t=t, dt=dt, **books())
        if net is not None:
            self.last.update(I=Ic.copy(), z=zc.copy(), V=Vc.copy())
        self.trace = {k: np.array(v) for k, v in trace.items()}
        if verbose:
            print(f"  Model3D.run {t_start:g} -> {t_end:g} s: {nsteps} steps, {self.stats['newton']} Newton, {nrej} rejected, {time.time() - tw:.1f} s")
        if report is not None:
            self.report_results(report, trace, x, nsteps, nrej)
        return out

    # ------------------------------------------------------------------------------------------- run report
    def report_setup(self, rep, stepping=None):
        m = self.mesh
        rep.add_mesh_3d(m.p, m.t, title="Surface mesh of the sheets (fundamental domain), to scale",
                        params=dict(m.info(), hole_area_vectors_m2=self.hole_area.tolist(), images=self.images.info()))  # fmt: skip
        seen = {}
        for r, law in self.laws.items():
            seen.setdefault(id(law), (law, []))[1].append(r)
        for law, regs in seen.values():
            rep.add_material(law, role="sheet law" + ("" if len(self.laws) == 1 else f", regions {regs[:12]}"))
        rep.add_solver_settings(dict(
            formulation="stream function T on triangulated surfaces, K = grad T x n, Galerkin 1/r integral equation ("
            + ("compressed: H-matrix far field, exact sparse near field" if self.compressed else "dense") + "), SI units",
            compression=self.cop.info() if self.compressed else None,
            critical_current_field=("applied field + field of the sheet currents (exact near part, tree far part); evaluated at the "
                                    "extrapolated state; a step is solved kappa_iters times (kappa_iters_corner without an extrapolation) while Kc moves by more than kappa_tol"
                                    if self.self_field else "applied field only"),
            self_field=dict(self.field.info(), kappa_iters=self.kappa_iters, kappa_iters_corner=self.kappa_iters_corner, kappa_tol=self.kappa_tol, extrapolate=self.kc_extrapolate) if self.self_field else None,
            unknowns=self.N, unknowns_T_psi_V=[self.nT, self.npsi, self.nV], volume=None if self.vol is None else dict(tetrahedra=self.vol.Nt, unknowns=self.nvol, resistivity_ohm_m=[float(self.vol.rho.min()), float(self.vol.rho.max())], coupling='inductive only'), sources=[s_.info() if hasattr(s_, 'info') else str(s_) for s_ in self.sources] or None, contacts=[dict(regions=list(c['regions']), rho_ohm_m2=c['rho'], area_m2=c['area']) for c in self.contacts] or None, triangles=m.Ne, holes=m.n_holes, terminals=m.n_terminals, images=self.images.n, operators=self.settings, time_integration=(stepping or {}).get("scheme", "euler"),
            nonlinear="Newton, step capped at |dK| <= 2 Kc, backtracking on the residual",
            linear_solver="flexible GMRES on the compressed operator, preconditioned by a hierarchical factorisation of the whole operator (linalg.hodlr: "
            f"recursive bisection, low-rank blocks between the halves to {self.pc_options['tol']:g}, Woodbury recursion); tolerance by Eisenstat-Walker forcing" if self.compressed and self.pc == "hlu"
            else "flexible GMRES on the compressed operator, preconditioned by a sparse LU of the near field"
            + (" with the shifted kernel" if self.pc_shift else "") + f" within {self.pc_factor:g} triangle sizes; tolerance by Eisenstat-Walker forcing" if self.compressed
            else "dense LU at every Newton iteration" if self.linear == "direct" or (self.linear == "auto" and self.N < self.linear_auto) else "flexible GMRES on the exact matrix to a relative true residual "
            f"{self.krylov['eta']:g}, preconditioned by the dense LU of an earlier Newton matrix (replaced when GMRES needs more than {self.krylov['refresh']} iterations)",
            newton_tolerance="max |dK| / Kc < 1e-8",
            stepping=stepping or {}, setup_time_s=round(self.setup_s, 3)))  # fmt: skip

        if self.iron is not None:
            fe = self.iron
            rep.add_mesh_3d(fe.p, fe.tri, title="Surface of the iron and the magnets (their boundary elements), to scale", params=fe.info())
            rep.add_material(fe.bh, role="iron: B-H curve" + ("" if fe.pm is None else f"; {int(fe.pm.sum())} tetrahedra are permanent magnets, recoil permeability {fe.mu_pm / (4e-7 * np.pi):g}"))
            for law in list({id(lw): lw for lw in fe.laws.values()}.values())[1:40]:
                rep.add_material(law, role="iron: B-H law of the regions " + ", ".join(str(r) for r, lw in fe.laws.items() if lw is law)[:200])
            rep.rec["inputs"]["iron coupling"] = dict(
                formulation="total scalar potential in the iron (P1 finite elements), reduced potential in the air (boundary elements at the triangles' centroids)",
                coupling="per time step: sheets with the iron's flux frozen, iron in the sheets' field, until the flux changes by less than iron_tol; secant acceleration" if self.iron_accelerate
                else "per time step: sheets with the iron's flux frozen, iron in the sheets' field, until the flux changes by less than iron_tol",
                iron_tol=self.iron_tol, iron_maxit=self.iron_maxit, operator_to_the_sheets_MB=round(sum(a.nbytes for a in self._iron_op if hasattr(a, "nbytes")) / 1e6, 1) if isinstance(self._iron_op, (tuple, list)) else None)

    def report_results(self, rep, trace, x, nsteps, nrej, partial=False):
        t = np.array(trace["t"])
        Bv, mv = np.array(trace["B"]), np.array(trace["m"])
        rep.rec["excitation"], rep.rec["results"] = [], []
        rep.add_excitation(t, {f"B{c} (T)": Bv[:, k] for k, c in enumerate("xyz") if np.any(Bv[:, k])} or {"Bz (T)": Bv[:, 2]}, title="Applied field")
        if self.nt:
            Iv, Vv = np.array(trace["I"]), np.array(trace["V"])
            rep.add_excitation(t, {f"terminal {k} (A)": Iv[:, k] for k in range(min(self.nt, 12))}, title="Transport currents")
            rep.add_result("Voltage along the sheet of each terminal, per period", t, {f"terminal {k} (V)": Vv[:, k] for k in range(min(self.nt, 12))}, xlabel="t (s)", ylabel="V")
        second = np.all(np.isnan(self.last["Dnum"])) if hasattr(self, "last") and not partial else False
        loss = {"Qtr: trapezoid book": trace["Qtr"]}
        if self.nV:
            loss["Qctr: in the contacts, trapezoid book"] = trace["Qctr"]
        if self.vol is not None:
            loss["Qvtr: in the volume conductor, trapezoid book"] = trace["Qvtr"]
        if not second:
            loss["Q: rectangle book (dt x power at the end of the step)"] = trace["Q"]
        rep.add_result("Loss", t, loss, xlabel="t (s)", ylabel="J")
        rep.add_result("Magnetic moment", t, {f"m{c} (A m^2)": mv[:, k] for k, c in enumerate("xyz")}, xlabel="t (s)", ylabel="A m^2")
        rep.add_result("Magnetic energy of the sheet currents", t, {"W": trace["W"]}, xlabel="t (s)", ylabel="J")
        m = self.mesh
        s = np.linalg.norm(self.g(x), axis=1)
        rep.add_figure("Sheet current density at the last time, |K| / Kc, on the mesh", dict(
            data=[dict(type="mesh3d", x=m.p[:, 0], y=m.p[:, 1], z=m.p[:, 2], i=m.t[:, 0], j=m.t[:, 1], k=m.t[:, 2], intensity=s / self.kc,
                       intensitymode="cell", colorscale="Viridis", colorbar=dict(title="|K| / Kc"), flatshading=True)],
            layout=dict(scene=dict(aspectmode="data"), height=560)))  # fmt: skip
        rep.rec["counters"] = dict(steps=nsteps, rejected_steps=nrej, newton=self.stats["newton"], factorisations=self.stats["factorisations"], gmres=self.stats["gmres"],
                                   gmres_failures=self.stats["gmres_failures"])  # fmt: skip
        rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[model] ")]
        rep.add_scalar("[model] loss, trapezoid book" + (" (so far)" if partial else ""), float(trace["Qtr"][-1]), "J")
        if self.nV:
            rep.add_scalar("[model] loss in the contacts, trapezoid book" + (" (so far)" if partial else ""), float(trace["Qctr"][-1]), "J")
        if self.vol is not None:
            rep.add_scalar("[model] loss in the volume conductor, trapezoid book" + (" (so far)" if partial else ""), float(trace["Qvtr"][-1]), "J")
        rep.add_scalar("[model] time reached", float(t[-1]), "s")
        st = getattr(self, "iron_state", None)
        if self.iron is not None and st is not None:
            fe = self.iron
            Bm = np.linalg.norm(fe.B_iron(st), axis=1)
            rep.add_figure("|B| in the iron and the magnets at the last time, on their surface", dict(
                data=[dict(type="mesh3d", x=fe.p[:, 0], y=fe.p[:, 1], z=fe.p[:, 2], i=fe.tri[:, 0], j=fe.tri[:, 1], k=fe.tri[:, 2], intensity=Bm[fe.tri_tet],
                           intensitymode="cell", colorscale="Viridis", colorbar=dict(title="|B| (T)"), flatshading=True)],
                layout=dict(scene=dict(aspectmode="data"), height=560)))  # fmt: skip
            rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[iron] ")]
            rep.add_scalar("[iron] largest |B| in a tetrahedron", float(Bm.max()), "T")
            rep.add_scalar("[iron] nonlinear solves", fe.stats["solves"], "")
            rep.add_scalar("[iron] coupling passes", self.stats.get("iron_passes", 0), "")
            if not st.converged:
                rep.note("The iron's last solve did not converge.")
        th = getattr(self, "thermal", None)
        if th is not None and "Tmax" in trace:
            rep.rec["inputs"]["thermal coupling"] = th.info()
            if not any(mt["role"].startswith("thermal:") for mt in rep.rec["materials"]):
                for law in {id(b.law): b.law for b in th.heat.blocks}.values():
                    rep.add_material(law, role=f"thermal: {getattr(law, 'name', type(law).__name__)}", T=(float(np.min(trace["Tmax"])), max(float(np.max(trace["Tmax"])), 30.0)))
            rep.add_result("Highest element temperature", t, {"Tmax (K)": trace["Tmax"]}, xlabel="t (s)", ylabel="K")
            Te = th.T_elem[: m.Ne]
            rep.add_figure("Temperature of the sheets at the last time, on the mesh", dict(
                data=[dict(type="mesh3d", x=m.p[:, 0], y=m.p[:, 1], z=m.p[:, 2], i=m.t[:, 0], j=m.t[:, 1], k=m.t[:, 2], intensity=Te,
                           intensitymode="cell", colorscale="Inferno", colorbar=dict(title="T (K)"), flatshading=True)],
                layout=dict(scene=dict(aspectmode="data"), height=560)))  # fmt: skip
            rep.rec["scalars"] = [s_ for s_ in rep.rec.get("scalars", []) if not s_["name"].startswith("[thermal] ")]
            rep.add_scalar("[thermal] highest temperature reached", float(np.max(trace["Tmax"])), "K")
            rep.add_scalar("[thermal] heat put into the thermal model", float(th.energy["source"]), "J")
            rep.add_scalar("[thermal] heat stored", float(th.energy["stored"]), "J")
            rep.add_scalar("[thermal] dissipated where there is no thermal model", float(th.energy["unheated"]), "J")
            rep.add_scalar("[thermal] heat removed by cooling and by held nodes", float(th.energy["robin"] - th.energy["dirichlet"]), "J")
            if getattr(self, "stopped", None):
                rep.note(f"The run ended at t = {self.stopped['t']:.6g} s: {self.stopped['reason']}.")
