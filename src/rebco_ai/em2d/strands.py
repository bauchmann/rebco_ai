"""Round strands in a 2D cross-section as coupled magnetic objects: every strand a line current and a dipole.

A strand carries, besides its transport current,

  * a moment per unit length m (A m), a vector in the plane: the interfilament coupling currents and the
    persistent currents of its filaments (the magnetisation M times the strand's area), and
  * an interstrand coupling current i (A) along the strand, zero in the sum over its cable.

Every strand sees the field and the vector potential of ALL the others, and of the images that complete a
symmetric cross-section. Four operators hold that, each either dense or an H-matrix (``linalg.hmat``):

    B  <- m   (2N x 2N)      B  <- i   (2N x N)      A_z <- m   (N x 2N)      A_z <- i   (N x N)

For round strands that do not overlap these point kernels are exact, not a far-field approximation: outside a
uniformly magnetised round strand the field IS that of the dipole at its centre, and the mean over a round
neighbour of a harmonic field is its value at the centre. A strand's own contributions are local terms:
mu0 M / 2 inside a uniformly magnetised cylinder, and the potential of a uniform round current on itself.

Conventions. A_z of a line current I at q: -mu0 I / (2 pi) ln |p - q|. Moment of a pair +I at q + d/2, -I at
q - d/2: m = I (d_y, -d_x), so that A_z = mu0 / (2 pi) (m_x dy - m_y dx) / r^2 with (dx, dy) = p - q.
An image (a, b, c, d, sign) of ``kernels.log2d.Images`` maps q to L q and the current to sign I; a moment goes
to sign det(L) L m, which is what the pair of line currents does.

The models on top (``StrandDynamics``):

interfilament   M_if = -(2 tau / mu0) dB/dt with B the field IN the strand, its own mu0 M / 2 and the others'
                included: tau is the time constant of a single free strand (LEDET's loop, R' = (mu0 pi / 8) / tau
                and L' = mu0 pi / 8, written for M). LEDET couples each loop to the magnet circuit only (E.
                Ravaioli et al., Cryogenics 80 (2016) 346, section 5.3); here the loops see each other.
interstrand     the strand network of one periodic band of a Rutherford cable (R. De Maria, tesi di laurea, Roma
                2004; ROXIE's network) in a state that repeats from band to band: one current per strand
                position, i = -T dA_z/dt with T from the cross and adjacent contacts (``band_conductance``).
                The currents through the contacts flow across the plane and make no field in 2D.
persistent      a magnetisation law M(B, history) per strand, any object with ``moment`` and ``commit``.

One implicit Euler step is ONE Newton solve for the field in every strand and every interstrand current
together. Losses are booked per step from the step's own state (first order, as the step); see ``run``.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ..kernels.log2d import Images
from ..linalg.gmres import fgmres
from ..linalg.hmat import KernelHMatrix

MU0 = 4e-7 * np.pi
_C = MU0 / (2.0 * np.pi)
__all__ = ["IronCoupling", "StrandDynamics", "StrandOperators", "band_conductance", "dipole_harmonics", "reduced_conductance"]


def band_conductance(n_strands, twist_pitch, Rc, Ra=None):
    """T (S m), n_strands x n_strands, of one Rutherford cable: i = -T dA_z/dt, the strand currents (A) in a state
    that is the same in every band of length twist_pitch / n_strands.

    The positions are counted ROUND the cable: 0 .. n/2 - 1 along one layer, n/2 .. n - 1 back along the other, so
    that a strand moves from position p to p + 1 from band to band. Rc (ohm): the cross contact between a strand
    and each of the two strands of the other layer it crosses in a band (the one opposite and the next); Ra (ohm):
    the adjacent contact to the neighbour in the round (None: none).
    T is symmetric and positive semi-definite, its rows sum to zero (the currents sum to zero, and a dA_z/dt that
    is the same on all strands, the cable's own voltage, drives nothing); the loss is (dA/dt)^T T (dA/dt) in W/m.
    Derivation: the emf of a segment is lb dA/dt; the potential at the middle of segment p is the sum of the
    emfs before it, U = C P e; the contacts draw G U; what a strand carries at p is what entered before p."""
    N = int(n_strands)
    if N < 4 or N % 2:
        raise ValueError("a Rutherford cable has an even number of strands, at least 4")
    n = N // 2
    G = np.zeros((N, N))

    def link(p, q, g):
        G[p, p] += g
        G[q, q] += g
        G[p, q] -= g
        G[q, p] -= g

    for i in range(n):
        link(i, N - 1 - i, 1.0 / Rc)
        if i < n - 1:
            link(i, N - 2 - i, 1.0 / Rc)
    if Ra:
        for p in range(N):
            link(p, (p + 1) % N, 1.0 / Ra)
    C = np.tril(np.ones((N, N)), -1) + 0.5 * np.eye(N)
    P = np.eye(N) - 1.0 / N
    return (twist_pitch / N) * P @ C.T @ G @ C @ P


def reduced_conductance(T, drives):
    """T restricted to the current patterns the network answers the given drives with: W = T drives, one column per
    drive (N, k), and T_red = W (W^T T^+ W)^-1 W^T, the Galerkin projection of the network equation onto them.
    With drives = the dA_z/dt of a uniform field change across the broad face (-u, u the position across the width)
    and along it (v, the position across the thickness), this is the magnetisation model of the cable (M.N. Wilson's
    formulas for the cross and the adjacent contacts are its steady state) with k currents per cable in place of N:
    exact for a field change that is uniform over the cable, the mean of the field over the cable otherwise."""
    W = T @ np.asarray(drives, float).reshape(len(T), -1)
    return W @ np.linalg.solve(W.T @ np.linalg.pinv(T) @ W, W.T)


class _Op:
    """A matrix, dense or compressed, with one product."""

    def __init__(self, n_rows, n_cols, X, Y, kernel, compress):
        self.shape = (n_rows, n_cols)
        if compress is None:
            self.dense, self.h = kernel(np.arange(n_rows), np.arange(n_cols)), None
        else:
            self.dense, self.h = None, KernelHMatrix(X, kernel, Y=Y, **compress)

    def __call__(self, v):
        return self.dense @ v if self.h is None else self.h.apply(np.ascontiguousarray(v, float))

    def to_dense(self):
        return self.dense if self.h is None else self.h.to_dense()

    @property
    def nbytes(self):
        return self.dense.nbytes if self.h is None else self.h.nbytes


class StrandOperators:
    """The four operators between N round strands at ``xy`` (N, 2), m, of ``radius`` (N,) or one value, with the
    images of a symmetric cross-section.

    compress: None (dense; fine to a few thousand strands) or the options of ``linalg.hmat.KernelHMatrix``, e.g.
    dict(tol=1e-8). The tolerance is that of each admissible block, relative.
    own: sources closer than this (m) to a strand's centre are its own and left out of the sums (an image of a strand
    that lies on a symmetry line falls on the strand itself).

    Products, with m and B as (N, 2) and i and A as (N,):
        B_of_m(m), B_of_i(i), A_of_m(m), A_of_i(i)
    A_of_i includes the strand's own term mu0 / (2 pi) (1/4 - ln radius), a uniform round current. B_of_m does not
    include the strand's own mu0 M / 2: ``self_B`` (N,) is that factor per unit moment, mu0 / (2 pi radius^2)."""

    def __init__(self, xy, radius, images=None, compress=None, own=1e-8):
        self.xy = np.ascontiguousarray(np.asarray(xy, float).reshape(-1, 2))
        self.N = N = len(self.xy)
        self.radius = np.broadcast_to(np.asarray(radius, float), N).copy()
        self.images = images or Images()
        self._maps = []
        for a, b, c, d, sg in self.images.maps:
            L = np.array([[a, b], [c, d]])
            self._maps.append((L, float(sg), float(sg) * np.linalg.det(L) * L))
        self._own2 = own * own
        self.self_B = MU0 / (2.0 * np.pi * self.radius**2)
        self._self_A = _C * (0.25 - np.log(self.radius))
        X2 = np.repeat(self.xy, 2, axis=0)
        self.compress = None if compress is None else dict(compress)
        self._mm = _Op(2 * N, 2 * N, X2, None, self._k_mm, self.compress)
        self._bi = _Op(2 * N, N, X2, self.xy, self._k_bi, self.compress)
        self._am = _Op(N, 2 * N, self.xy, X2, self._k_am, self.compress)
        self._ai = _Op(N, N, self.xy, None, self._k_ai, self.compress)

    # -- kernels: blocks for index sets, strand s and component c of a doubled index being s = k // 2, c = k % 2
    def _pairs(self, r, c, at=None):
        p = self.xy[r] if at is None else at
        for L, sg, Lm in self._maps:
            q = self.xy[c] @ L.T
            dx, dy = p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]
            r2 = dx * dx + dy * dy
            far = r2 > self._own2
            yield dx, dy, np.where(far, r2, 1.0), far, sg, Lm

    def _k_ai(self, I, J):
        out = np.zeros((len(I), len(J)))
        for _dx, _dy, r2, far, sg, _ in self._pairs(I, J):
            out -= 0.5 * _C * sg * np.where(far, np.log(r2), 0.0)
        same = np.asarray(I)[:, None] == np.asarray(J)[None, :]
        if same.any():
            out += np.where(same, self._self_A[np.asarray(J)][None, :], 0.0)
        return out

    def _k_bi(self, I, J):
        I = np.asarray(I)
        cx = (I % 2 == 0)[:, None]
        out = np.zeros((len(I), len(J)))
        for dx, dy, r2, far, sg, _ in self._pairs(I // 2, J):
            out += _C * sg * np.where(far, np.where(cx, -dy, dx) / r2, 0.0)
        return out

    def _k_am(self, I, J):
        J = np.asarray(J)
        cx = (J % 2 == 0)[None, :]
        out = np.zeros((len(I), len(J)))
        for dx, dy, r2, far, _sg, Lm in self._pairs(I, J // 2):
            # A = C (m'_x dy - m'_y dx) / r^2 with m' = Lm m
            out += _C * np.where(far, np.where(cx, Lm[0, 0] * dy - Lm[1, 0] * dx, Lm[0, 1] * dy - Lm[1, 1] * dx) / r2, 0.0)
        return out

    def _k_mm(self, I, J):
        I, J = np.asarray(I), np.asarray(J)
        rx, cx = (I % 2 == 0)[:, None], (J % 2 == 0)[None, :]
        out = np.zeros((len(I), len(J)))
        for dx, dy, r2, far, _sg, Lm in self._pairs(I // 2, J // 2):
            txx, txy = (dx * dx - dy * dy) / (r2 * r2), 2.0 * dx * dy / (r2 * r2)  # B_x = txx m'_x + txy m'_y; B_y = txy m'_x - txx m'_y
            bx = np.where(cx, txx * Lm[0, 0] + txy * Lm[1, 0], txx * Lm[0, 1] + txy * Lm[1, 1])
            by = np.where(cx, txy * Lm[0, 0] - txx * Lm[1, 0], txy * Lm[0, 1] - txx * Lm[1, 1])
            out += _C * np.where(far, np.where(rx, bx, by), 0.0)
        return out

    def A_at(self, points):
        """Dense (k, 2N) and (k, N): A_z at ``points`` (k, 2), which are not strand centres, of the moments and of the
        currents, images included."""
        at = np.asarray(points, float).reshape(-1, 2)
        N = self.N
        Cm, Ci = np.zeros((len(at), 2 * N)), np.zeros((len(at), N))
        for dx, dy, r2, _far, sg, Lm in self._pairs(None, np.arange(N), at):
            Ci -= 0.5 * _C * sg * np.log(r2)
            Cm[:, 0::2] += _C * (Lm[0, 0] * dy - Lm[1, 0] * dx) / r2
            Cm[:, 1::2] += _C * (Lm[0, 1] * dy - Lm[1, 1] * dx) / r2
        return Cm, Ci

    # -- products
    def B_of_m(self, m):
        return self._mm(np.asarray(m, float).reshape(-1)).reshape(-1, 2)

    def B_of_i(self, i):
        return self._bi(np.asarray(i, float)).reshape(-1, 2)

    def A_of_m(self, m):
        return self._am(np.asarray(m, float).reshape(-1))

    def A_of_i(self, i):
        return self._ai(np.asarray(i, float))

    @property
    def nbytes(self):
        return sum(o.nbytes for o in (self._mm, self._bi, self._am, self._ai))


def dipole_harmonics(xy, m, R_ref, images=None, nmax=20):
    """B_n + i A_n (T), n = 1 .. nmax, at the origin of the moments m (N, 2), A m, at xy (N, 2) and their images:
    B_y + i B_x = sum (B_n + i A_n) (z / R_ref)^(n - 1), the convention of ``coils.cross_section.line_harmonics``."""
    xy, m = np.asarray(xy, float).reshape(-1, 2), np.asarray(m, float).reshape(-1, 2)
    n = np.arange(1, nmax + 1)
    out = np.zeros(nmax, complex)
    for a, b, c, d, sg in (images or Images()).maps:
        L = np.array([[a, b], [c, d]])
        q, mi = xy @ L.T, sg * np.linalg.det(L) * (m @ L.T)
        z0 = q[:, 0] + 1j * q[:, 1]
        out += (1j * (mi[:, 0] + 1j * mi[:, 1])) @ (_C * n[None, :] * R_ref ** (n[None, :] - 1) / z0[:, None] ** (n[None, :] + 1))
    return out


class IronCoupling:
    """A nonlinear yoke (``em2d.iron.Iron``) in the loop: it sees the transport current AND every strand's moment and
    interstrand current, and its reaction field and potential come back to the strands.

    iron   the ``Iron`` of a model whose sheets carry the transport current, with the same images as ``ops``
    K      callable(t) -> the sheet current densities of that model's elements (A/m) at time t
    The iron is eliminated: ``solve`` is its own Newton solve for given strand sources (warm started), and ``tangent``
    its linearised answer to a change of them, from the factorisation that solve ended with."""

    def __init__(self, iron, ops, K):
        self.iron, self.ops, self.K = iron, ops, K
        self.Cm, self.Ci = ops.A_at(iron.xm)
        x, y = ops.xy[:, 0].copy(), ops.xy[:, 1].copy()
        self._G = iron._rep_matrices_grad(x, y)
        self._R = iron._rep_values(x, y)
        self.state = None

    def _back(self, q, Ag):
        (Gqx, Gqy), (GAx, GAy) = self._G
        return np.column_stack([Gqx @ q + GAx @ Ag, Gqy @ q + GAy @ Ag]), self._R[0] @ q + self._R[1] @ Ag

    def solve(self, t, m, i):
        """(B (N, 2), A_z (N,)) of the iron's reaction at the strands."""
        fe = self.iron
        st = fe.solve(self.K(t), warm=self.state, A_ext_coll=self.Cm @ m.ravel() + self.Ci @ i, magnet=fe.magnet_factor(t))
        if not st["converged"]:
            raise RuntimeError(f"the iron did not converge at t = {t:g}")
        self.state = st
        return self._back(st["q"], st["A"][fe.gnodes])

    def tangent(self, dm, di):
        fe = self.iron
        d = self.state["lu"].solve(np.concatenate([np.zeros(fe.nf), (self.Cm @ dm.ravel() + self.Ci @ di) / MU0]))
        dA = np.zeros(len(fe.mesh.p))
        if fe.tie is not None:
            dA = fe.T @ d[: fe.nf]
        else:
            dA[fe.free] = d[: fe.nf]
        return self._back(d[fe.nf : fe.nf + fe.Nb], dA[fe.gnodes])


class StrandDynamics:
    """Interfilament, interstrand and persistent currents of N strands, coupled through ``StrandOperators``.

    ops      ``StrandOperators``
    area     (N,) or one value, m^2: the area the magnetisation of a strand is spread over, m = M area. Default: the
             strand's cross-section pi radius^2, which is what the own-field term mu0 M / 2 assumes.
    tau      interfilament time constant of a single free strand, s: (N,), one value, or callable(|B| (N,)) -> (N,)
             for a matrix resistivity that depends on the field. None or 0: no interfilament currents.
    cables   interstrand networks: a list of (index array, T) with the strands of one cable in the order ROUND the
             cable and T of ``band_conductance``. Strands in no cable carry no interstrand current.
    pc       persistent currents: an object with ``moment(B, state) -> (m (N, 2), dm/dB (N, 2, 2))`` and
             ``commit(B, state) -> state``; None: none.
    source   callable(t) -> (B (N, 2), A (N,)): the field and the vector potential at the strands of everything that
             is prescribed (the transport currents; with ``iron`` not the yoke's answer, which is then computed).
    iron     ``IronCoupling`` or None: a yoke that answers the transport current, the moments and the interstrand
             currents. The linear solves are then iterative whatever ``ops`` holds, the yoke's part by its tangent.

    rtol, atol_B, atol_i: a Newton step is accepted when the residuals are below rtol x the size of the state plus
    atol_B (T) for the field equations and atol_i (A) for the interstrand ones. gmres_rtol: the linear solves of the
    compressed path, relative to the Newton residual."""

    def __init__(self, ops, source, area=None, tau=None, cables=(), pc=None, iron=None, rtol=1e-10, atol_B=1e-13, atol_i=1e-10,
                 max_newton=30, gmres_rtol=1e-11, gmres_m=200):  # fmt: skip
        self.ops, self.source, self.pc, self.iron = ops, source, pc, iron
        N = self.N = ops.N
        self.area = np.broadcast_to(np.pi * ops.radius**2 if area is None else np.asarray(area, float), N).copy()
        self.tau = tau if (tau is not None and (callable(tau) or np.any(np.asarray(tau) > 0))) else None
        self.cables = [(np.asarray(ix, int), np.asarray(T, float)) for ix, T in cables]
        for ix, T in self.cables:
            if T.shape != (len(ix), len(ix)):
                raise ValueError("a cable's T does not match its number of strands")
        self.rtol, self.atol_B, self.atol_i, self.max_newton = rtol, atol_B, atol_i, max_newton
        self.gmres_rtol, self.gmres_m = gmres_rtol, gmres_m
        self.linear = pc is None and not callable(self.tau)
        self.dense_newton = 300  # strands up to which a nonlinear problem refactors a dense Jacobian in every iteration
        self._lu = None  # (dt, factorisation) of the dense Jacobian of a linear problem
        self._Lc = None  # per cable the block of A <- i, for the preconditioner
        self.stats = dict(steps=0, newton=0, gmres=0, gmres_fail=0)

    # -- the laws
    def _k(self, Bmag):
        """k = 2 tau area / mu0 (A m per T/s) and dk/d|B|."""
        if self.tau is None:
            return np.zeros(self.N), np.zeros(self.N)
        if not callable(self.tau):
            return 2.0 * np.broadcast_to(np.asarray(self.tau, float), self.N) * self.area / MU0, np.zeros(self.N)
        h = 1e-6 * np.maximum(Bmag, 1e-3)
        t0, t1, t2 = (np.asarray(self.tau(b), float) for b in (Bmag, Bmag + h, np.maximum(Bmag - h, 0.0)))
        return 2.0 * t0 * self.area / MU0, 2.0 * (t1 - t2) / (Bmag + h - np.maximum(Bmag - h, 0.0)) * self.area / MU0

    def _moment(self, B, B0, dt, pc_state):
        """m_if, m_pc and D = d(m_if + m_pc)/dB (N, 2, 2) at the field B, the step having started at B0."""
        Bmag = np.hypot(B[:, 0], B[:, 1])
        k, dk = self._k(Bmag)
        dB = B - B0
        m_if = -(k / dt)[:, None] * dB
        D = -(k / dt)[:, None, None] * np.eye(2)[None]
        if callable(self.tau):
            Bhat = B / np.maximum(Bmag, 1e-300)[:, None]
            D = D - (dk / dt)[:, None, None] * dB[:, :, None] * Bhat[:, None, :]
        if self.pc is None:
            return m_if, np.zeros_like(B), D
        m_pc, Dpc = self.pc.moment(B, pc_state)
        return m_if, m_pc, D + Dpc

    def _T(self, v):
        out = np.zeros(self.N)
        for ix, T in self.cables:
            out[ix] = T @ v[ix]
        return out

    # -- one step
    def _fields(self, m, i, Bs, As):
        o = self.ops
        return Bs + o.B_of_m(m) + o.self_B[:, None] * m * (np.pi * o.radius**2 / self.area)[:, None] + o.B_of_i(i), As + o.A_of_m(m) + o.A_of_i(i)

    def _residual(self, B, i, st, Bs, As, dt, t=None):
        m_if, m_pc, D = self._moment(B, st["B"], dt, st["pc"])
        Bn, An = self._fields(m_if + m_pc, i, Bs, As)
        if self.iron is not None:
            Bf, Af = self.iron.solve(t, m_if + m_pc, i)
            Bn, An = Bn + Bf, An + Af
        return B - Bn, i + self._T(An - st["A"]) / dt, m_if, m_pc, D, An

    def _jv(self, dB, di, D, dt):
        dm = np.einsum("nij,nj->ni", D, dB)
        Bn, An = self._fields(dm, di, 0.0, 0.0)
        if self.iron is not None:
            Bf, Af = self.iron.tangent(dm, di)
            Bn, An = Bn + Bf, An + Af
        return dB - Bn, di + self._T(An) / dt

    def _solve_dense(self, rB, ri, D, dt):
        N = self.N
        if self.linear and self._lu is not None and self._lu[0] == dt:
            lu = self._lu[1]
        else:
            o = self.ops
            Dm = np.zeros((2 * N, 2 * N))
            for a in range(2):
                for b in range(2):
                    Dm[a::2, b::2] = np.diag(D[:, a, b])
            sf = np.repeat(o.self_B * np.pi * o.radius**2 / self.area, 2)
            Tm = np.zeros((N, N))
            for ix, T in self.cables:
                Tm[np.ix_(ix, ix)] = T
            J = np.zeros((3 * N, 3 * N))
            J[: 2 * N, : 2 * N] = np.eye(2 * N) - (o._mm.to_dense() + np.diag(sf)) @ Dm
            J[: 2 * N, 2 * N :] = -o._bi.to_dense()
            J[2 * N :, : 2 * N] = Tm @ o._am.to_dense() @ Dm / dt
            J[2 * N :, 2 * N :] = np.eye(N) + Tm @ o._ai.to_dense() / dt
            lu = lu_factor(J)
            if self.linear:
                self._lu = (dt, lu)
        x = lu_solve(lu, np.concatenate([rB.ravel(), ri]))
        return x[: 2 * N].reshape(N, 2), x[2 * N :]

    def _solve_gmres(self, rB, ri, D, dt, atol):
        """Matrix-free, preconditioned by what is local: each strand's own 2 x 2 field equation and each cable's
        own network with the inductances inside that cable."""
        N, o = self.N, self.ops
        if self._Lc is None:
            self._Lc = [o._k_ai(ix, ix) for ix, _ in self.cables]
        sf = o.self_B * np.pi * o.radius**2 / self.area
        Pb = np.linalg.inv(np.eye(2)[None] - sf[:, None, None] * D)
        Pc = [lu_factor(np.eye(len(ix)) + T @ L / dt) for (ix, T), L in zip(self.cables, self._Lc, strict=True)]

        def op(v):
            a, b = self._jv(v[: 2 * N].reshape(N, 2), v[2 * N :], D, dt)
            return np.concatenate([a.ravel(), b])

        def pre(v):
            a = np.einsum("nij,nj->ni", Pb, v[: 2 * N].reshape(N, 2))
            b = v[2 * N :].copy()
            for (ix, _), lu in zip(self.cables, Pc, strict=True):
                b[ix] = lu_solve(lu, b[ix])
            return np.concatenate([a.ravel(), b])

        x, it, ok, _ = fgmres(op, pre, np.concatenate([rB.ravel(), ri]), eta=self.gmres_rtol, m=self.gmres_m, atol=atol)
        self.stats["gmres"] += it
        if not ok:
            self.stats["gmres_fail"] += 1
        return x[: 2 * N].reshape(N, 2), x[2 * N :], ok

    def start(self, t=0.0):
        """The state at rest at time t: no coupling currents, the persistent currents those of the law's own start."""
        Bs, As = self.source(t)
        st = dict(t=float(t), B=np.array(Bs, float), A=np.array(As, float), i=np.zeros(self.N), m_if=np.zeros((self.N, 2)), m_pc=np.zeros((self.N, 2)),
                  pc=None if self.pc is None else self.pc.start(self.N), P_if=np.zeros(self.N), P_is=np.zeros(len(self.cables)), P_pc=np.zeros(self.N))  # fmt: skip
        if self.pc is not None or self.iron is not None:  # the field with the iron and the magnetisation the start already has
            st = self._advance(st, float(t), None)
        return st

    def step(self, st, t1):
        """The state at t1 from the state ``st`` by one implicit Euler step."""
        return self._advance(st, float(t1), float(t1) - st["t"])

    def _advance(self, st, t1, dt):
        N = self.N
        static = dt is None  # the start: fields consistent with the magnetisation law, nothing induced
        dtn = np.inf if static else dt
        if not static and dt <= 0:
            raise ValueError("time must advance")
        Bs, As = self.source(t1)
        B, i = st["B"].copy(), st["i"].copy()
        for it in range(self.max_newton + 1):
            rB, ri, m_if, m_pc, D, An = self._residual(B, i, st, Bs, As, dtn, t1)
            sB = self.rtol * max(np.abs(B).max(), 1e-12) + self.atol_B
            si = self.rtol * np.abs(i).max() + self.atol_i
            if np.abs(rB).max() <= sB and np.abs(ri).max() <= si:
                break
            if it == self.max_newton:
                raise RuntimeError(f"Newton did not converge in {self.max_newton} iterations at t = {t1:g}: residual {np.abs(rB).max():.3g} T, {np.abs(ri).max():.3g} A")
            if self.ops.compress is None and self.iron is None and (self.linear or self.N <= self.dense_newton):
                dB, di = self._solve_dense(-rB, -ri, D, dtn)
            else:
                dB, di, ok = self._solve_gmres(-rB, -ri, D, dtn, atol=0.1 * min(sB, si))
                if not ok:
                    raise RuntimeError(f"GMRES did not converge within {self.gmres_m} iterations at t = {t1:g}; the correction is not used")
            if self.pc is not None:
                dB, di = self._line_search(B, i, dB, di, st, Bs, As, dtn, rB, ri, t1)
            B, i = B + dB, i + di
            self.stats["newton"] += 1
        self.stats["steps"] += 0 if static else 1
        k, _ = self._k(np.hypot(B[:, 0], B[:, 1]))
        P_if = np.where(k > 0, (m_if**2).sum(axis=1) / np.where(k > 0, k, 1.0), 0.0)
        dA = np.zeros(N) if static else (An - st["A"]) / dt
        P_is = np.array([dA[ix] @ T @ dA[ix] for ix, T in self.cables])
        P_pc = np.zeros(N) if static else -0.5 * ((m_pc + st["m_pc"]) * (B - st["B"])).sum(axis=1) / dt
        return dict(t=t1, B=B, A=An, i=i, m_if=m_if, m_pc=m_pc, P_pc=P_pc, pc=None if self.pc is None else self.pc.commit(B, st["pc"]), P_if=P_if, P_is=P_is)

    def _line_search(self, B, i, dB, di, st, Bs, As, dt, rB, ri, t):
        """Halve the correction until the residual falls: the magnetisation law has kinks where a layer is wiped out."""
        n0 = np.linalg.norm(rB) + np.linalg.norm(ri) * self._i_scale()
        s = 1.0
        for _ in range(12):
            r1 = self._residual(B + s * dB, i + s * di, st, Bs, As, dt, t)
            if np.linalg.norm(r1[0]) + np.linalg.norm(r1[1]) * self._i_scale() < n0:
                break
            s *= 0.5
        return s * dB, s * di

    def _i_scale(self):
        return self.atol_B / self.atol_i

    def run(self, times, record=None):
        """Step through ``times`` from rest at times[0]; returns the list of states, or of record(state) if given.
        A state: t, B (N, 2) the field in the strands, A (N,), i (N,), m_if and m_pc (N, 2), P_if (N,) W/m per strand and
        P_is W/m per cable, the powers of the step that ended at t (implicit Euler's own book, first order in dt);
        P_pc (N,) W/m, -m dB/dt of the persistent currents with m at mid-step: work that is partly stored and returned,
        the hysteresis loss only in the sum over a closed cycle."""
        st = self.start(times[0])
        out = [record(st) if record else st]
        for t in times[1:]:
            st = self.step(st, t)
            out.append(record(st) if record else st)
        return out
