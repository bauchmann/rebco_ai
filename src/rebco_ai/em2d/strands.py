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

import copy
import inspect

import numpy as np
import scipy.sparse as sp
from scipy.linalg import lu_factor, lu_solve
from scipy.spatial import cKDTree

from ..circuits import Network, bdf
from ..kernels.log2d import Images, seg_potential, seg_seg
from ..linalg.gmres import fgmres
from ..linalg.hmat import KernelHMatrix
from ..linalg.linesearch import backtrack
from ..linalg.runloop import RunLoop, Stops
from ..linalg.stall import Stall
from ..linalg.stepctl import LTEController

MU0 = 4e-7 * np.pi
_C = MU0 / (2.0 * np.pi)
LEN = 0.01  # m: the length that puts A_z (T m) beside B (T) in norms
__all__ = ["Circuit", "IronCoupling", "StrandDynamics", "StrandOperators", "applied_field", "band_conductance", "cable_projection", "dipole_harmonics", "project_conductance", "reduced_conductance"]


def band_conductance(n_strands, twist_pitch, Rc, Ra=None):
    """T (S m), n_strands x n_strands, of one Rutherford cable: i = -T dA_z/dt, the strand currents (A) in a state
    that is the same in every band of length twist_pitch / n_strands.

    The positions are counted ROUND the cable: 0 .. n/2 - 1 along one layer, n/2 .. n - 1 back along the other, so
    that a strand moves from position p to p + 1 from band to band. Rc (ohm): the cross contact between a strand
    and each of the two strands of the other layer it crosses in a band (the one opposite and the next); Ra (ohm):
    the adjacent contact to the neighbour in the round, of which there are two per strand and band (2 N per band in
    R. De Maria's count and in ROXIE's network; with one, the LHC dipole's interstrand loss came out 10 % below
    ROXIE's, with two within 0.1 %). None: none.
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
            link(p, (p + 1) % N, 2.0 / Ra)  # two adjacent contacts per strand and band, as the thesis counts them
    C = np.tril(np.ones((N, N)), -1) + 0.5 * np.eye(N)
    P = np.eye(N) - 1.0 / N
    return (twist_pitch / N) * P @ C.T @ G @ C @ P


def applied_field(field, xy):
    """The ``source`` of ``StrandDynamics`` from a field object in the plane: anything with ``field(t, x, y)`` (A_z,
    T m) and ``field.B(t, x, y)`` ((Bx, By), T), as ``kernels.tables.FieldTable2D`` and
    ``em2d.boundary.BoundaryField2D`` (Cartesian). xy (N, 2): the strands' points. The field is applied: the strands
    do not act on it. A yoke in the loop (``IronCoupling``) answers it (0.122.53): the field object is evaluated at
    the iron's collocation points too, so it must be the field WITHOUT the yoke and be defined at the iron. With images the field must have the images' symmetry itself."""
    if getattr(field, "metric", "cart") != "cart":
        raise ValueError("the strand model is Cartesian: an applied field in the axisymmetric metric is not its field")
    x, y = np.array(xy[:, 0], float), np.array(xy[:, 1], float)

    def source(t):
        bx, by = field.B(t, x, y)
        return np.column_stack([bx, by]), np.asarray(field(t, x, y), float)

    return source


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
    """A matrix, dense or compressed, with one product. near: a sparse matrix added to it (the cells' near field)."""

    def __init__(self, n_rows, n_cols, X, Y, kernel, compress, near=None):
        self.shape = (n_rows, n_cols)
        self.near = near
        if compress is None:
            self.dense, self.h = kernel(np.arange(n_rows), np.arange(n_cols)), None
            if near is not None:
                self.dense = self.dense + near.toarray()
        else:
            self.dense, self.h = None, KernelHMatrix(X, kernel, Y=Y, **compress)

    def __call__(self, v):
        if self.h is None:
            return self.dense @ v
        out = self.h.apply(np.ascontiguousarray(v, float))
        return out if self.near is None else out + self.near @ v

    def to_dense(self):
        if self.h is None:
            return self.dense
        return self.h.to_dense() if self.near is None else self.h.to_dense() + self.near.toarray()

    def block(self, kernel, I, J):
        """The entries (I, J), the near field included."""
        out = kernel(I, J)
        return out if self.near is None else out + self.near[np.asarray(I)][:, np.asarray(J)].toarray()

    @property
    def nbytes(self):
        return (self.dense.nbytes if self.h is None else self.h.nbytes) + (0 if self.near is None else self.near.data.nbytes)


class StrandOperators:
    """The four operators between N round strands at ``xy`` (N, 2), m, of ``radius`` (N,) or one value, with the
    images of a symmetric cross-section.

    compress: None (dense; fine to a few thousand strands) or the options of ``linalg.hmat.KernelHMatrix``, e.g.
    dict(tol=1e-8). The tolerance is that of each admissible block, relative.
    own: sources closer than this (m) to a strand's centre are its own and left out of the sums (an image of a strand
    that lies on a symmetry line falls on the strand itself).
    cells: (N, k, 2) or None: for points that stand for several strands, the polygon of the cable they cover, corners
    counter-clockwise (rows of NaN for points that are single strands). Such a point's moment is a uniform magnetisation
    of its cell: for pairs closer than ``near`` times the larger cell's diameter, and for the cell itself, B <- m is the
    mean over the target cell of the field of the source cell's edge currents (closed form, symmetric), B <- i the mean
    over the cell of a line current's field and A <- m its transpose. Then B <- m is a positive operator again, which
    point dipoles closer to each other than the size of what they stand for are not (a growing mode in fast transients).
    ``cell_area`` (N,) holds the cells' areas, NaN where there is none.

    Products, with m and B as (N, 2) and i and A as (N,):
        B_of_m(m), B_of_i(i), A_of_m(m), A_of_i(i)
    A_of_i includes the strand's own term mu0 / (2 pi) (1/4 - ln radius), a uniform round current, or -mu0 / (2 pi) ln gmd
    where ``gmd`` (N,) is given: the self inductance that a model with few line currents per cable must carry. B_of_m does not
    include the strand's own mu0 M / 2: ``self_B`` (N,) is that factor per unit moment, mu0 / (2 pi radius^2)."""

    def __init__(self, xy, radius, images=None, compress=None, own=1e-8, gmd=None, cells=None, near=4.0):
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
        if gmd is not None:  # points that stand for a cell of the cable: the cell's geometric mean distance from itself
            self._self_A = -_C * np.log(np.broadcast_to(np.asarray(gmd, float), N))
        X2 = np.repeat(self.xy, 2, axis=0)
        self.compress = None if compress is None else dict(compress)
        self.cell_area = np.full(N, np.nan)
        nmm = nbi = nam = None
        if cells is not None:
            nmm, nbi, nam = self._cell_near(np.asarray(cells, float).reshape(N, -1, 2), float(near))
        self._mm = _Op(2 * N, 2 * N, X2, None, self._k_mm, self.compress, nmm)
        self._bi = _Op(2 * N, N, X2, self.xy, self._k_bi, self.compress, nbi)
        self._am = _Op(N, 2 * N, self.xy, X2, self._k_am, self.compress, nam)
        self._ai = _Op(N, N, self.xy, None, self._k_ai, self.compress)

    def _cell_near(self, cells, near):
        """Sparse corrections of B <- m, B <- i and A <- m for points that are cells: the kernels of uniformly
        magnetised polygons in place of the point kernels, for pairs closer than ``near`` times the larger cell."""
        N = self.N
        has = np.isfinite(cells).all(axis=(1, 2))
        ix = np.flatnonzero(has)
        P = cells[ix]
        nxt = np.roll(P, -1, axis=1)
        area = 0.5 * (P[:, :, 0] * nxt[:, :, 1] - nxt[:, :, 0] * P[:, :, 1]).sum(axis=1)
        if np.any(area <= 0.0):
            raise ValueError("cells: polygons with their corners counter-clockwise")
        self.cell_area[ix] = area
        size = np.sqrt(((P[:, :, None, :] - P[:, None, :, :]) ** 2).sum(axis=3)).max(axis=(1, 2))
        ctr = self.xy[ix]
        tree = cKDTree(ctr)
        t0 = nxt - P
        tan = t0 / np.linalg.norm(t0, axis=2)[:, :, None]  # (n, k, 2) unit tangents, counter-clockwise
        acc = {k: ([], [], []) for k in ("mm", "bi", "am")}

        def put(k, r, c, v):
            acc[k][0].append(np.asarray(r).ravel()), acc[k][1].append(np.asarray(c).ravel()), acc[k][2].append(np.asarray(v).ravel())

        for L, sg, Lm in self._maps:
            Q = P @ L.T  # the sources' polygons under the map
            flip = np.sign(np.linalg.det(L))
            qc = ctr @ L.T
            pairs = tree.query_ball_point(qc, near * size.max())
            s = np.repeat(np.arange(len(ix)), [len(p) for p in pairs])
            t = np.concatenate([np.asarray(p, int) for p in pairs]) if len(s) else np.zeros(0, int)
            d = np.linalg.norm(ctr[t] - qc[s], axis=1)
            keep = d < near * np.maximum(size[t], size[s])
            ident = np.allclose(L, np.eye(2))
            own = d * d <= self._own2
            if not ident:
                keep &= ~own  # an image that falls on the cell itself is the cell
            s, t, d, own = s[keep], t[keep], d[keep], own[keep]
            if not len(s):
                continue
            Qn = np.roll(Q, -1, axis=1)
            ts = flip * (Qn - Q) / np.linalg.norm(Qn - Q, axis=2)[:, :, None]  # tangents of the mapped polygon in its counter-clockwise sense
            # cell to cell: mean over the target of the field of the source's edge currents
            G = seg_seg(P[t][:, :, None, 0], P[t][:, :, None, 1], nxt[t][:, :, None, 0], nxt[t][:, :, None, 1],
                        Q[s][:, None, :, 0], Q[s][:, None, :, 1], Qn[s][:, None, :, 0], Qn[s][:, None, :, 1])  # fmt: skip
            mt = np.einsum("pjx,xc->pjc", ts[s], Lm)  # m' . t_j per unit m_c
            val = MU0 * np.einsum("pie,pij,pjc->pec", tan[t], G, mt) / (area[t] * area[s])[:, None, None]
            # a line current at the source's centre: its field's mean over the target cell, and A_z at a centre of a cell's moment
            gt = seg_potential(qc[s][:, None, 0], qc[s][:, None, 1], P[t][:, :, 0], P[t][:, :, 1], nxt[t][:, :, 0], nxt[t][:, :, 1])
            vb = -MU0 * sg * np.einsum("pie,pi->pe", tan[t], gt) / area[t][:, None]
            gs = seg_potential(ctr[t][:, None, 0], ctr[t][:, None, 1], Q[s][:, :, 0], Q[s][:, :, 1], Qn[s][:, :, 0], Qn[s][:, :, 1])
            va = -MU0 * np.einsum("pjc,pj->pc", mt, gs) / area[s][:, None]
            # less the point kernels that the operators already hold
            dx, dy = ctr[t, 0] - qc[s, 0], ctr[t, 1] - qc[s, 1]
            r2 = np.where(own, 1.0, d * d)
            far = (~own).astype(float)
            txx, txy = far * (dx * dx - dy * dy) / (r2 * r2), far * 2.0 * dx * dy / (r2 * r2)
            val[:, 0, :] -= _C * (txx[:, None] * Lm[0][None, :] + txy[:, None] * Lm[1][None, :])
            val[:, 1, :] -= _C * (txy[:, None] * Lm[0][None, :] - txx[:, None] * Lm[1][None, :])
            vb[:, 0] -= _C * sg * far * (-dy) / r2
            vb[:, 1] -= _C * sg * far * dx / r2
            va -= _C * far[:, None] * (dy[:, None] * Lm[0][None, :] - dx[:, None] * Lm[1][None, :]) / r2[:, None]
            T, S = ix[t], ix[s]
            e, c = np.arange(2)[None, :, None], np.arange(2)[None, None, :]
            put("mm", 2 * T[:, None, None] + e + 0 * c, 2 * S[:, None, None] + c + 0 * e, val)
            put("bi", 2 * T[:, None] + np.arange(2)[None, :], S[:, None] + 0 * np.arange(2)[None, :], vb)
            put("am", T[:, None] + 0 * np.arange(2)[None, :], 2 * S[:, None] + np.arange(2)[None, :], va)
        mk = lambda k, shape: sp.csr_matrix((np.concatenate(acc[k][2]), (np.concatenate(acc[k][0]), np.concatenate(acc[k][1]))), shape=shape) if acc[k][0] else None
        return mk("mm", (2 * N, 2 * N)), mk("bi", (2 * N, N)), mk("am", (N, 2 * N))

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
    K0     the sheet current densities of that model's elements (A/m) at the factor 1 of the transport current
    The iron is eliminated: ``solve`` is its own Newton solve for given strand sources (warm started), and ``tangent``
    its linearised answer to a change of them, from the factorisation that solve ended with."""

    def __init__(self, iron, ops, K0):
        self.iron, self.ops, self.K0 = iron, ops, np.asarray(K0, float)
        self.Cm, self.Ci = ops.A_at(iron.xm)
        x, y = ops.xy[:, 0].copy(), ops.xy[:, 1].copy()
        self._G = iron._rep_matrices_grad(x, y)
        self._R = iron._rep_values(x, y)
        self._A0 = iron.S @ self.K0  # the transport current's potential at the iron, per unit factor
        self.state, self.chord, self.full, self.chord_max = None, 0, 0, 12
        self.applied = None  # A_z (T m) of an applied field at the iron's collocation points, set by the strand model per time
        self.gmres, self.refactored, self.stale = 0, 0, 12

    def _back(self, q, Ag):
        (Gqx, Gqy), (GAx, GAy) = self._G
        return np.column_stack([Gqx @ q + GAx @ Ag, Gqy @ q + GAy @ Ag]), self._R[0] @ q + self._R[1] @ Ag

    def solve(self, factor, m, i):
        """(B (N, 2), A_z (N,)) of the iron's reaction at the strands, the transport current at ``factor``.
        From a state already solved the iron is corrected by Newton's method with its exact Jacobian, each iteration
        one assembly and one GMRES solve preconditioned with the factorisation the iron has (``gmres`` counts the
        iterations, ``chord`` the Newton iterations). That factorisation is renewed only when it has aged: when a
        solve took more than ``stale`` GMRES iterations (``refactored`` counts). Only where this does not converge
        is the iron solved afresh by its own damped Newton (``full``)."""
        fe = self.iron
        A_ext = self.Cm @ m.ravel() + self.Ci @ i
        if self.applied is not None:
            A_ext = A_ext + self.applied
        st = self._newton(factor * self._A0 + A_ext) if self.state is not None and fe.tie is None else None
        if st is None:
            st = fe.solve(factor * self.K0, warm=self.state, A_ext_coll=A_ext)
            self.full += 1
            if not st["converged"]:
                raise RuntimeError(f"the iron did not converge at the factor {factor:g}")
        self.state = st
        return self._back(st["q"], st["A"][fe.gnodes])

    def _newton(self, As):
        fe, old = self.iron, self.state
        A, q, lu = old["A"].copy(), old["q"].copy(), old["lu"]
        nf, Nb, fr = fe.nf, fe.Nb, fe.free
        scale = max(float(np.abs(As).max()), 1e-30)
        worst = 0
        floor = 1e-14 * scale / MU0 * np.sqrt(nf + Nb)  # absolute, of the sources: near convergence a relative target is below round-off
        for _ in range(self.chord_max):
            r, Jm, _, nu, b2 = fe._fem(A)
            rhs = np.concatenate([(r - fe.fpm + fe.Mq @ q)[fr], (fe.BA @ A[fe.gnodes] - fe.V @ q - As) / MU0])
            J = Jm[fr][:, fr]
            # preconditioned from the right, so that GMRES measures the true residual: from the left the iteration stops
            # on the preconditioned one, whose units are a potential's, and is then found to have failed on the true
            # one. Until 0.122.0 this was scipy's GMRES, restarted at 60 with one cycle and right-preconditioned by
            # hand; ``fgmres`` is that iteration (measured on the yoke of the tests: the same counts, see PERFORMANCE).
            def op(v, J=J):
                return np.concatenate([J @ v[:nf] + fe._Mqf @ v[nf:], fe._BAf @ v[:nf] + fe._Vs @ v[nf:]])

            d, its, ok, _ = fgmres(op, lu.solve, -rhs, eta=1e-8, m=60, atol=floor)
            self.gmres += its
            worst = max(worst, its)
            info = 0 if ok else 1
            if info != 0:
                return None
            A[fr] += d[:nf]
            q += d[nf:]
            self.chord += 1
            if np.abs(d[:nf]).max() < fe.tol * scale:
                r, Jm, _, nu, b2 = fe._fem(A)
                if worst > self.stale:  # the factorisation has aged: a new one, at this state, for the solves to come
                    lu = fe.factorise(Jm)
                    self.refactored += 1
                return {**old, "A": A, "q": q, "As": As, "nu": nu, "nu_across": fe._nu_across, "b2": b2, "lu": lu}
        return None

    def refresh(self):
        """A new factorisation at the state the iron is in: ``tangent`` is then exact (it is otherwise the tangent of the
        state the factorisation was made at, which the solves keep within ``stale`` GMRES iterations of the present one)."""
        self.state["lu"] = self.iron.factorise(self.iron._fem(self.state["A"])[1])
        self.refactored += 1

    def tangent(self, dm, di, dfactor=0.0):
        fe = self.iron
        d = self.state["lu"].solve(np.concatenate([np.zeros(fe.nf), (self.Cm @ dm.ravel() + self.Ci @ di + dfactor * self._A0) / MU0]))
        dA = np.zeros(len(fe.mesh.p))
        if fe.tie is not None:
            dA = fe.T @ d[: fe.nf]
        else:
            dA[fe.free] = d[: fe.nf]
        return self._back(d[fe.nf : fe.nf + fe.Nb], dA[fe.gnodes])


class Circuit:
    """The magnet in a series circuit: V(t) = R I + L dI/dt + length x d(linkage)/dt, the current an unknown of the step.

    length   m, the magnetic length the cross-section stands for
    V        callable(t) -> the source's voltage (V); default 0: a discharge
    R        ohm in series (a dump resistor, the leads, a quenched part): a number or callable(t, I)
    L        H in series outside the magnet
    I_start  A at the start, where the state is at rest"""

    def __init__(self, length, V=None, R=0.0, L=0.0, I_start=0.0):
        self.length, self.V, self.R, self.L, self.I_start = float(length), V or (lambda t: 0.0), R, float(L), float(I_start)

    def resistance(self, t, I):
        return float(self.R(t, I)) if callable(self.R) else float(self.R)


def cable_projection(real_xy, model_xy):
    """E (N_real, 3 n): the vector potential at the real strands of a cable from A_z and B at the n points that stand
    for it in the model, columns (A_1 .. A_n, Bx_1, By_1, .. Bx_n, By_n): each real strand takes the value of its
    nearest model point and that point's field as the slope, A(p) = A_j - By_j dx + Bx_j dy.
    By reciprocity E^T turns the real strands' currents into the model's sources: the current of a model point is the
    sum of its strands', and their offsets give it a moment (sum of i (dy, -dx)). ``project_conductance`` uses both."""
    p, q = np.asarray(real_xy, float).reshape(-1, 2), np.asarray(model_xy, float).reshape(-1, 2)
    n = len(q)
    j = np.argmin(((p[:, None, :] - q[None, :, :]) ** 2).sum(axis=2), axis=1)
    d = p - q[j]
    E = np.zeros((len(p), 3 * n))
    r = np.arange(len(p))
    E[r, j] = 1.0
    E[r, n + 2 * j] = d[:, 1]
    E[r, n + 2 * j + 1] = -d[:, 0]
    return E


def project_conductance(T, E):
    """E^T T E, (3 n, 3 n): the network of the real cable seen from the model's points. It gives (i, m) = -Tg d/dt (A, B):
    the points' interstrand currents and moments from the rates of A_z and B there; the loss is the quadratic form."""
    return E.T @ T @ E


class _Scalar:
    """The border of ``StrandDynamics._newton`` for one transport factor f: given (from the drive, or handed over),
    or the unknown current of a series circuit (``dyn.circuit``), which is then eliminated with one more solve."""

    def __init__(self, dyn, st, t1, f):
        self.dyn = dyn
        self.B0, self.A0 = dyn.unit if dyn.unit is not None else (np.zeros((dyn.N, 2)), np.zeros(dyn.N))
        self.circ = dyn.circuit if f is None else None
        if f is None:
            f = st["f"] if self.circ is not None else (float(dyn.drive(t1)) if dyn.drive is not None else 0.0)
        self.f, self.search = f, self.circ is None
        self.rc = self.U = self.Rv = self.Ic = 0.0

    def sources(self, Bp, Ap, f):
        return Bp + f * self.B0, Ap + f * self.A0

    def measure(self, size, A, f, sch, t1):
        d, a, w, circ = self.dyn, sch[0], self.dyn.weights, self.circ
        if w is not None:
            self.U = (d.circuit.length if d.circuit is not None else 1.0) * (a * (w @ A) + (w @ sch[2] if a else 0.0))
        if circ is not None:
            U = self.U
            self.Ic = Ic = f * d.I_unit
            self.Rv = Rv = circ.resistance(t1, Ic)
            parts = (U, Rv * Ic, circ.L * (a * Ic + sch[3] * d.I_unit), -circ.V(t1))
            self.rc = sum(parts)
            terms = max(abs(v) for v in parts) if not a else max(*(abs(v) for v in parts), abs(U - (d.circuit.length if d.circuit is not None else 1.0) * (w @ sch[2])))  # as for a network
            size = max(size, abs(self.rc) / (d.rtol * terms + 1e-12))
        return size

    def eliminate(self, dB, dA, rB, s, a, atol, t1, f):
        d, circ = self.dyn, self.circ
        if circ is None:
            return dB, dA, 0.0
        w, Ic, Rv = d.weights, self.Ic, self.Rv
        cB, cA = self.B0, self.A0
        if d.iron is not None:
            tB, tA = d.iron.tangent(np.zeros((d.N, 2)), np.zeros(d.N), 1.0)
            cB, cA = cB + tB, cA + tA
        yB, yA = d._lin(cB, cA, s["D"], a, atol * max(np.abs(cB).max(), 1e-30) / max(np.abs(rB).max(), 1e-30), t1)
        h = 1e-6 * max(abs(Ic), 1.0)
        e = (Rv + (circ.resistance(t1, Ic + h) - Rv) / h * Ic + circ.L * a) * d.I_unit
        row = circ.length * a
        df = (-self.rc - row * (w @ dA)) / (e + row * (w @ yA))
        return dB + df * yB, dA + df * yA, df


class _Windings:
    """The border of ``StrandDynamics._newton`` for the windings of a network (``dyn.net``): their currents f (A),
    unknown where ``sys`` (the network's system for this step, with its solution x as a start) is given, prescribed
    where it is None. No line search (``_newton``)."""

    search = False

    def __init__(self, dyn, f, sys, x):
        self.dyn, self.f, self.sys, self.x = dyn, f, sys, x
        self.UB, self.UA = np.stack([u[0] for u in dyn.units]), np.stack([u[1] for u in dyn.units])  # (nw, N, 2), (nw, N)
        self.U = self.Rv = None

    def sources(self, Bp, Ap, f):
        return Bp + np.tensordot(f, self.UB, 1), Ap + f @ self.UA

    def measure(self, size, A, f, sch, t1):
        d, a, W = self.dyn, sch[0], self.dyn.weights
        self.U = U = d.length * (a * (W @ A) + (W @ sch[2] if a else 0.0))  # the windings' inductive voltages
        self.Rv = Rv = d._winding_R(t1, f)
        if self.sys is not None:
            NA, Nb, NB, NS = self.sys
            x = self.x
            parts = np.array([U, Rv * f, -(NS.T @ x)])
            rc = parts.sum(axis=0)
            # against the largest term of the rows as they are assembled: the inductive voltage is the difference
            # of the flux now and the history over the step, and at a current that hardly changes (a magnet on
            # its crowbar before anything happens) the two cancel to nothing; measured against their difference
            # the row's round-off never passed, and every step was halved until none was left
            terms = np.abs(parts).max() if not a else max(np.abs(parts).max(), np.abs(d.length * a * (W @ A)).max())
            size = max(size, np.abs(rc).max() / (d.rtol * terms + 1e-12))
            rn = np.abs(NA @ x - Nb - NB @ f)  # the nodal equations (linear), each against its own terms
            size = max(size, (rn / (d.rtol * (np.abs(NA) @ np.abs(x) + np.abs(Nb) + np.abs(NB) @ np.abs(f)) + 1e-12)).max())
        return size

    def eliminate(self, dB, dA, rB, s, a, atol, t1, f):
        d = self.dyn
        if self.sys is None:
            return dB, dA, 0.0
        W, U, Rv, nw = d.weights, self.U, self.Rv, len(d.units)
        cols = [(self.UB[k], self.UA[k]) for k in range(nw)]
        if d.iron is not None:  # and the yoke's answer to one ampere in each winding
            zero = np.zeros((d.N, 2))
            cols = [(cb + tb, ca + ta) for (cb, ca), (tb, ta) in zip(cols, (d.iron.tangent(zero, d.shares[k]) for k in range(nw)), strict=True)]
        Y = [d._lin(cb, ca, s["D"], a, atol * max(np.abs(cb).max(), 1e-30) / max(np.abs(rB).max(), 1e-30), t1) for cb, ca in cols]
        h = 1e-6 * np.maximum(np.abs(f), 1.0)
        E = np.diag(Rv + (d._winding_R(t1, f + h) - Rv) / h * f)
        row = d.length * a
        df, self.x = d.net.solve_with(self.sys, E + row * np.column_stack([W @ y[1] for y in Y]), -U - Rv * f - row * (W @ dA), f)
        for k in range(nw):
            dB, dA = dB + df[k] * Y[k][0], dA + df[k] * Y[k][1]
        return dB, dA, df


class StrandDynamics:
    """Interfilament, interstrand and persistent currents of N strands, coupled through ``StrandOperators``.

    The unknowns of a step are the field B (N, 2) and the potential A_z (N,) at every strand; the sources are local
    functions of them and of their rates,

        m_if = -k dB/dt,   m_pc = law(B, history),   (i, m_is) = -Tg d/dt (A, B) per cable,

    and the fields are the operators applied to the sources: x = x_source + K S(x), one Newton solve per step.

    ops      ``StrandOperators``
    source   callable(t) -> (B (N, 2), A (N,)) of prescribed fields, or a field object (``applied_field`` says
             which: a table or a boundary field), or None
    unit     (B (N, 2), A (N,)): the transport current's field and potential at the points at the factor 1, which is
             ``I_unit`` amperes (without the yoke's answer, which ``iron`` computes)
    drive    callable(t) -> the factor, or a ``Circuit``: the current is then an unknown of every step
    area     (N,) or one value, m^2: the area the magnetisation of a point is spread over, m = M area. Default: the
             strand's cross-section. A point that stands for several strands has their total area.
    tau      interfilament time constant of a single free strand, s: (N,), one value, or callable(|B| (N,)) -> (N,).
    cables   interstrand currents: a list of (index array, T). T (n, n) of ``band_conductance`` with the points in the
             order round the cable, one point per strand; or Tg (3 n, 3 n) of ``project_conductance`` for points that
             stand for several strands (any order). Points in no cable carry no interstrand current.
    cell_area  (N,) or None: for points that stand for several strands, the area of the cable they cover (m^2): the
             interstrand moment m_is makes the field mu0 m_is / cell_area in its own cell (two current sheets).
    pc       persistent currents: an object with ``start``, ``moment(B, state) -> (m, dm/dB)`` and ``commit``.
    iron     ``IronCoupling`` or None. With a ``source`` that is a field object the yoke answers the applied field as
             well; a source that is a plain function is refused with a yoke (it has no values at the iron).
    weights  (N,) or None: the share of the circuit's current that each point carries, signed, times the number of
             images it stands for: ``linkage`` is then the flux linked with the circuit per metre (V s / m).

    Time stepping: implicit Euler or variable-step BDF2 (``order``), at given times (``run``) or with the step chosen
    from the local error (``run_adaptive``). Losses: P_if (N,) and P_is (per cable) in W/m are the powers AT the state;
    E_if, E_is their time integrals by the trapezoid rule and E_pc that of -m_pc . dB with m_pc at mid-step, all J/m and
    for the points of the model (times the number of images for the whole cross-section). E_pc is work that is partly
    stored and returned: the hysteresis loss only over a closed cycle.
    rtol, atol_B, atol_A: a Newton step is accepted when the residuals are below rtol x the size of the state plus
    atol_B (T) and atol_A (T m), or when it has stalled within ten times that (``stats["stalled"]`` counts those)."""

    def __init__(self, ops, source=None, area=None, tau=None, cables=(), pc=None, iron=None, cell_area=None, weights=None, rtol=1e-9,
                 atol_B=1e-13, atol_A=1e-16, max_newton=30, gmres_rtol=1e-11, gmres_m=300, unit=None, drive=None, I_unit=1.0, length=1.0, winding_R=None):  # fmt: skip
        self.ops, self.pc, self.iron = ops, pc, iron
        # an applied field beside a yoke (0.122.53, DECISIONS D79): the yoke answers it too, from the field's potential at
        # the iron's collocation points, which a field object has and a function of the time at the strands has not
        self._iron_field = None
        if source is not None and iron is not None:
            if not hasattr(source, "B"):
                raise ValueError("an applied field given as a function of the time (source=) with a yoke in the loop (iron=): the yoke cannot see "
                                 "it, because the function has values at the strands only. Give a field object (a table, a boundary field, line "
                                 "sources), which is evaluated at the iron as well")  # fmt: skip
            xm, ym = np.array(iron.iron.xm[:, 0], float), np.array(iron.iron.xm[:, 1], float)
            self._iron_field = lambda t: np.asarray(source(t, xm, ym), float)
        self.source = applied_field(source, ops.xy) if hasattr(source, "B") else source
        self.net = drive if isinstance(drive, Network) else None
        if self.net is not None:  # one unit field, one row of weights and one current per winding of the network
            self.units = [(np.asarray(b, float), np.asarray(a_, float)) for b, a_ in unit]
            if len(self.units) != len(self.net.windings) or np.shape(weights) != (len(self.units), ops.N):
                raise ValueError("one unit field (B, A) per ampere and one row of weights per winding of the network, in its order")
            # the points' transport currents per ampere of each winding: what the yoke sees of the windings' currents
            self.shares = np.asarray(weights, float) / len(ops.images)
            unit, drive, I_unit = None, None, 1.0
        self.length, self.winding_R = float(length), winding_R
        self.unit = None if unit is None else (np.asarray(unit[0], float), np.asarray(unit[1], float))
        self.drive, self.I_unit = drive, float(I_unit)
        self.circuit = drive if isinstance(drive, Circuit) else None
        N = self.N = ops.N
        self.area = np.broadcast_to(np.pi * ops.radius**2 if area is None else np.asarray(area, float), N).copy()
        self.tau = tau if (tau is not None and (callable(tau) or np.any(np.asarray(tau) > 0))) else None
        # a time constant given as tau(|B|, T) follows the points' temperatures; tau(|B|) does not. ``T_points`` (K,
        # (N,)) is the temperature of a run without a thermal model (the conductors' own). A thermal model gives its
        # temperatures to ``step(..., T=)`` (0.122.19; DECISIONS D70, question 3): until then it overwrote ``T_points``
        # and the magnetisation law's ``T`` before every field step, and whoever read them later got the last guess.
        self._tau_T = callable(self.tau) and len(inspect.signature(self.tau).parameters) >= 2
        self.T_points, self._T_now = None, None
        self.weights = None if weights is None else np.asarray(weights, float)
        self._sf = MU0 / (2.0 * self.area)  # own field per unit moment of the strands' magnetisation: mu0 M / 2
        self._sc = np.zeros(N) if cell_area is None else MU0 / np.broadcast_to(np.asarray(cell_area, float), N)
        cell = np.isfinite(ops.cell_area)
        if cell.any():
            # Points that are cells of the operators: the cell's own mean field, mu0 (1 - N) M_cell with its demagnetising
            # factors, is in B <- m. Of the strands' moments a strand sees its own mu0 M / 2 and the others' field in the
            # smeared cell less that of the round hole it sits in (Lorentz), mu0 M_cell / 2. Of the interstrand moment,
            # which is edge currents of the cell, nothing is left to add.
            self._sf[cell] -= MU0 / (2.0 * ops.cell_area[cell])
            self._sc[cell] = 0.0
        self.cables = []  # (ix, Tl): Tl (3n, 3n) maps the rates of z = (Bx_1, By_1, .., A_1 .. A_n) to -(mx_1, my_1, .., i_1 ..)
        for ix, T in cables:
            ix, T = np.asarray(ix, int), np.asarray(T, float)
            n = len(ix)
            Tl = np.zeros((3 * n, 3 * n))
            if T.shape == (n, n):
                Tl[2 * n :, 2 * n :] = T
            elif T.shape == (3 * n, 3 * n):
                o = np.r_[np.arange(n, 3 * n), np.arange(n)]  # (A, B) -> (B, A)
                Tl = T[np.ix_(o, o)]
            else:
                raise ValueError("a cable's T does not match its number of points")
            self.cables.append((ix, Tl))
        self._zi = [np.r_[np.column_stack([2 * ix, 2 * ix + 1]).ravel(), 2 * N + ix] for ix, _ in self.cables]  # the cable's unknowns in (B.ravel(), A)
        self.rtol, self.atol_B, self.atol_A, self.max_newton = rtol, atol_B, atol_A, max_newton
        self.gmres_rtol, self.gmres_m = gmres_rtol, gmres_m
        self.linear = pc is None and not callable(self.tau)
        self.dense_newton = 300  # points up to which a nonlinear problem refactors a dense Jacobian in every iteration
        self._lu = self._Kd = self._Kloc = self._own_cell = None
        self.stats = dict(steps=0, newton=0, gmres=0, gmres_fail=0, rejected=0, stalled=0)
        # after 4 iterations, within ten times the tolerance, not halved by the last iteration
        self._stall = Stall(below=10.0, rate=0.5, after=4, what="StrandDynamics", stats=self.stats)

    # -- the local laws
    def _k(self, Bmag):
        """k = 2 tau area / mu0 (A m per T/s) and dk/d|B|."""
        if self.tau is None:
            return np.zeros(self.N), np.zeros(self.N)
        if not callable(self.tau):
            return 2.0 * np.broadcast_to(np.asarray(self.tau, float), self.N) * self.area / MU0, np.zeros(self.N)
        h = 1e-6 * np.maximum(Bmag, 1e-3)
        lo = np.maximum(Bmag - h, 0.0)
        Tp = self.T_points if self._T_now is None else self._T_now
        tau = (lambda b: self.tau(b, Tp)) if self._tau_T else self.tau  # with the points' temperatures where it takes them
        t0, t1, t2 = (np.asarray(tau(b), float) for b in (Bmag, Bmag + h, lo))
        return 2.0 * t0 * self.area / MU0, 2.0 * (t1 - t2) / (Bmag + h - lo) * self.area / MU0

    def _sources(self, B, A, sch, pc_state):
        """The sources at the state (B, A): dict of m_if, m_pc, m_is, i, D = d(m_if + m_pc)/dB, and the rates."""
        a, rB, rA = sch[:3]
        dB, dA = a * B + rB, a * A + rA
        Bmag = np.hypot(B[:, 0], B[:, 1])
        k, dk = self._k(Bmag)
        m_if = -k[:, None] * dB
        D = -(k * a)[:, None, None] * np.eye(2)[None]
        if callable(self.tau):
            D = D - dk[:, None, None] * dB[:, :, None] * (B / np.maximum(Bmag, 1e-300)[:, None])[:, None, :]
        m_pc = np.zeros_like(B)
        if self.pc is not None:
            m_pc, Dpc = self.pc.moment(B, pc_state) if self._T_now is None else self.pc.moment(B, pc_state, self._T_now)
            D = D + Dpc
        m_is, i, P_is = np.zeros_like(B), np.zeros(self.N), np.zeros(len(self.cables))
        for c, (ix, Tl) in enumerate(self.cables):
            y = np.r_[dB[ix].ravel(), dA[ix]]
            s = -Tl @ y
            n = len(ix)
            m_is[ix], i[ix], P_is[c] = s[: 2 * n].reshape(n, 2), s[2 * n :], -s @ y
        return dict(m_if=m_if, m_pc=m_pc, m_is=m_is, i=i, D=D, k=k, P_is=P_is)

    def _fields(self, m_loc, m_is, i, t=None):
        """B and A at the points of the sources; t: the transport factor for the iron's own solve, None for its tangent."""
        o = self.ops
        m = m_loc + m_is
        B = o.B_of_m(m) + self._sf[:, None] * m_loc + self._sc[:, None] * m_is + o.B_of_i(i)
        A = o.A_of_m(m) + o.A_of_i(i)
        if self.iron is not None:
            if t is None:
                Bf, Af = self.iron.tangent(m, i)
            elif self.net is not None:  # t: the windings' currents; the yoke sees them as the points' line currents
                Bf, Af = self.iron.solve(0.0, m, i + np.asarray(t, float) @ self.shares)
            else:
                Bf, Af = self.iron.solve(t, m, i)
            B, A = B + Bf, A + Af
        return B, A

    def _residual(self, B, A, sch, pc_state, Bs, As, t):
        s = self._sources(B, A, sch, pc_state)
        Bn, An = self._fields(s["m_if"] + s["m_pc"], s["m_is"], s["i"], t)
        return B - Bs - Bn, A - As - An, s

    def _dsources(self, dB, dA, D, a):
        dm = np.einsum("nij,nj->ni", D, dB)
        dmi, di = np.zeros_like(dB), np.zeros(self.N)
        for ix, Tl in self.cables:
            n = len(ix)
            s = -a * (Tl @ np.r_[dB[ix].ravel(), dA[ix]])
            dmi[ix], di[ix] = s[: 2 * n].reshape(n, 2), s[2 * n :]
        return dm, dmi, di

    def _jv(self, dB, dA, D, a):
        Bn, An = self._fields(*self._dsources(dB, dA, D, a))
        return dB - Bn, dA - An

    # -- linear solves
    def _dense_K(self):
        """K (3N, 3N): (B.ravel(), A) of the sources (m.ravel(), i), without the own-field terms."""
        if self._Kd is None:
            o, N = self.ops, self.N
            K = np.zeros((3 * N, 3 * N))
            K[: 2 * N, : 2 * N], K[: 2 * N, 2 * N :] = o._mm.to_dense(), o._bi.to_dense()
            K[2 * N :, : 2 * N], K[2 * N :, 2 * N :] = o._am.to_dense(), o._ai.to_dense()
            self._Kd = K
        return self._Kd

    def _solve_dense(self, rB, rA, D, a):
        N = self.N
        if self.linear and self._lu is not None and self._lu[0] == a:
            lu = self._lu[1]
        else:
            K = self._dense_K()
            J = np.eye(3 * N)
            for p in range(2):  # the strands' own law: columns B_q of strand n from its moment components
                for q in range(2):
                    d = D[:, p, q]
                    J[:, q : 2 * N : 2] -= K[:, p : 2 * N : 2] * d[None, :]
                    J[p : 2 * N : 2, q : 2 * N : 2] -= np.diag(self._sf * d)
            for (_ix, Tl), z in zip(self.cables, self._zi, strict=True):
                n = len(z) // 3
                J[:, z] += a * (K[:, z] @ Tl)
                J[np.ix_(z[: 2 * n], z)] += a * np.repeat(self._sc[_ix], 2)[:, None] * Tl[: 2 * n]
            lu = lu_factor(J)
            if self.linear:
                self._lu = (a, lu)
        x = lu_solve(lu, np.concatenate([rB.ravel(), rA]))
        return x[: 2 * N].reshape(N, 2), x[2 * N :]

    def _solve_gmres(self, rB, rA, D, a, atol):
        """Matrix-free, preconditioned by what is local: each strand's own field equation, and each cable's own
        network and magnetisation with the operators inside that cable. A is scaled by 1 / LEN to stand beside B."""
        N, o = self.N, self.ops
        if self._Kloc is None:
            self._Kloc = []
            for ix, _ in self.cables:
                b2 = np.column_stack([2 * ix, 2 * ix + 1]).ravel()
                self._Kloc.append(np.block([[o._mm.block(o._k_mm, b2, b2), o._bi.block(o._k_bi, b2, ix)], [o._am.block(o._k_am, ix, b2), o._k_ai(ix, ix)]]))
        own = self._sf[:, None, None] * np.eye(2)[None]
        if o._mm.near is not None:  # cells: their own mean field, the 2 x 2 blocks on the near field's diagonal
            if self._own_cell is None:
                d = sp.bsr_matrix(o._mm.near, blocksize=(2, 2))
                self._own_cell = np.zeros((N, 2, 2))
                for r in range(N):
                    j = np.flatnonzero(d.indices[d.indptr[r] : d.indptr[r + 1]] == r)
                    if len(j):
                        self._own_cell[r] = d.data[d.indptr[r] + j[0]]
            own = own + self._own_cell
        Pb = np.linalg.inv(np.eye(2)[None] - own @ D)
        Pc = []
        for (ix, Tl), Kl in zip(self.cables, self._Kloc, strict=True):
            n = len(ix)
            Dl = np.zeros((3 * n, 3 * n))
            for p in range(2):
                for q in range(2):
                    Dl[p : 2 * n : 2, q : 2 * n : 2] = np.diag(D[ix][:, p, q])
            own = np.zeros(3 * n)
            own[: 2 * n] = np.repeat(self._sf[ix], 2)
            ownc = np.zeros(3 * n)
            ownc[: 2 * n] = np.repeat(self._sc[ix], 2)
            Pc.append(lu_factor(np.eye(3 * n) - (Kl + np.diag(own)) @ Dl + a * (Kl + np.diag(ownc)) @ Tl))
        w = np.r_[np.ones(2 * N), np.full(N, 1.0 / LEN)]

        def op(v):
            v = v / w
            p, q = self._jv(v[: 2 * N].reshape(N, 2), v[2 * N :], D, a)
            return np.concatenate([p.ravel(), q]) * w

        def pre(v):
            v = v / w
            out = np.concatenate([np.einsum("nij,nj->ni", Pb, v[: 2 * N].reshape(N, 2)).ravel(), v[2 * N :]])
            for z, lu in zip(self._zi, Pc, strict=True):
                out[z] = lu_solve(lu, v[z])
            return out * w

        x, it, ok, _ = fgmres(op, pre, np.concatenate([rB.ravel(), rA]) * w, eta=self.gmres_rtol, m=self.gmres_m, atol=atol)
        x = x / w
        self.stats["gmres"] += it
        self.stats["gmres_fail"] += not ok
        return x[: 2 * N].reshape(N, 2), x[2 * N :], ok

    # -- time stepping
    def _prescribed(self, t):
        if self.source is None:
            return np.zeros((self.N, 2)), np.zeros(self.N)
        if self._iron_field is not None:  # the applied potential at the iron at this time: the yoke's solves take it from here
            self.iron.applied = self._iron_field(t)
        Bs, As = self.source(t)
        return np.asarray(Bs, float), np.asarray(As, float)

    def _lin(self, rB, rA, D, a, atol, t1):
        if self.ops.compress is None and self.iron is None and (self.linear or self.N <= self.dense_newton):
            return self._solve_dense(rB, rA, D, a)
        dB, dA, ok = self._solve_gmres(rB, rA, D, a, atol)
        if not ok:
            raise RuntimeError(f"GMRES did not converge within {self.gmres_m} iterations at t = {t1:g}; the correction is not used")
        return dB, dA

    def _newton(self, st, t1, sch, bd):
        """THE Newton iteration on B and A at the strands (ALGORITHMS N13, dup. 26; one loop since 0.122.47, where the
        drive or series circuit and the network each had their own copy). ``bd`` is the border: what closes the
        circuit (``_Scalar``: a transport factor that is given, or the one current of a series circuit;
        ``_Windings``: the currents of a network's windings). It gives the sources for its currents, adds its rows
        to the measure of the residual, and eliminates its unknowns (one more linear solve per current: the system
        bordered by their columns and rows).

        The rules, kept from where they were found:
        - the measure is the residual against rtol times the largest field and potential plus the absolute floors;
          a border's rows against the largest of their own TERMS, not their sum (an inductive voltage is a
          difference of the flux and its history, and at a current that hardly changes the two cancel);
        - the iteration ends at a measure of one, or where it has stalled (``linalg.stall``: accepted after 4
          iterations within ten times the tolerance; the magnetisation law's slope is a difference and its kinks
          are real);
        - with a magnetisation law and NO unknown current the update is halved until the residual falls (the law
          has kinks where a layer is wiped out). With a current as an unknown there is no search: the border's rows
          are part of the system, and the residual of the field alone does not judge a step.
        Returns B, A, f, Bs, As and the sources' parts s."""
        Bp, Ap = self._prescribed(t1)
        a, last, f = sch[0], np.inf, bd.f
        Bs, As = bd.sources(Bp, Ap, f)
        B, A = st["B"] + (Bs - st["Bs"]), st["A"] + (As - st["As"])  # start: the sources move, the magnetisation stays
        for it in range(self.max_newton + 1):
            Bs, As = bd.sources(Bp, Ap, f)
            rB, rA, s = self._residual(B, A, sch, st["pc"], Bs, As, f)
            sB = self.rtol * max(np.abs(B).max(), 1e-12) + self.atol_B
            sA = self.rtol * np.abs(A).max() + self.atol_A
            size = bd.measure(max(np.abs(rB).max() / sB, np.abs(rA).max() / sA), A, f, sch, t1)
            if size <= 1.0:
                break
            if self._stall.stalled(it, size, last):  # within ten times the tolerance: the magnetisation law's slope is a
                break  # difference and its kinks are real; counted and said (``linalg.stall``)
            last = size
            if it == self.max_newton:
                raise RuntimeError(f"Newton did not converge in {self.max_newton} iterations at t = {t1:g}: residual {np.abs(rB).max():.3g} T, {np.abs(rA).max():.3g} T m")
            atol = 0.1 * min(sB, sA / LEN)
            dB, dA = self._lin(-rB, -rA, s["D"], a, atol, t1)
            dB, dA, df = bd.eliminate(dB, dA, rB, s, a, atol, t1, f)
            if self.pc is not None and bd.search:  # the magnetisation law has kinks where a layer is wiped out: halve until the residual falls
                n0 = np.linalg.norm(rB) + np.linalg.norm(rA) / LEN
                lam, _, found = backtrack(lambda q: self._residual(B + q * dB, A + q * dA, sch, st["pc"], Bs, As, f), lambda q, r1: np.linalg.norm(r1[0]) + np.linalg.norm(r1[1]) / LEN < n0, 1.0, 12)  # noqa: B023
                if not found:
                    lam *= 0.5  # as the loop left it: half the last length tried
                dB, dA = lam * dB, lam * dA
            B, A, f = B + dB, A + dA, f + df
            self.stats["newton"] += 1
        return B, A, f, Bs, As, s

    def _solve(self, st, t1, sch, f=None):
        """Newton for the state at t1 with the time scheme sch = (a, rB, rA, rf): d/dt x = a x + r. f: the transport
        factor if it is given; None: from the drive, or with a circuit an unknown."""
        bd = _Scalar(self, st, t1, f)
        B, A, f, Bs, As, s = self._newton(st, t1, sch, bd)
        P_if = np.where(s["k"] > 0, (s["m_if"] ** 2).sum(axis=1) / np.where(s["k"] > 0, s["k"], 1.0), 0.0)
        return dict(t=float(t1), B=B, A=A, Bs=Bs, As=As, i=s["i"], m_if=s["m_if"], m_pc=s["m_pc"], m_is=s["m_is"], P_if=P_if, P_is=s["P_is"],
                    f=float(f), I=float(f * self.I_unit), U=float(bd.U), R=float(bd.Rv))  # fmt: skip

    # -- with a network: the windings' currents are unknowns of the step, their rows the network's equivalent
    def _winding_R(self, t, I):
        nw = len(self.units)
        if self.winding_R is None:
            return np.zeros(nw)
        return np.broadcast_to(np.asarray(self.winding_R(t, I) if callable(self.winding_R) else self.winding_R, float), (nw,)).copy()

    def _solve_net(self, st, t1, sch, coef=None, f=None):
        """Newton for the state at t1 with the windings' currents f (A) unknown (coef: of ``circuits.bdf``, for the
        network's capacitors and inductors) or, where f is given, prescribed (the start). The windings' rows are

            length x d(w_s . A)/dt + R_s I_s = V(n1) - V(n2),

        and the nodes' potentials are unknowns too, with the network's nodal equations as their rows. The diodes' states are found by
        repeating the solve until they agree with the solution. The iteration is ``_newton`` with the windings as
        its border. Returns the state and the network's solution."""
        net = self.net
        free = f is None
        f = np.array(st["f"], float) if free else np.asarray(f, float)
        on, x = dict(net.state["on"]), None
        for _trial in range(20):
            sys = None
            if free:
                sys = net._system(t1, coef, on)
                x = np.linalg.solve(sys[0], sys[1] + sys[2] @ f)  # a start only: the iterations solve for x with the currents
            bd = _Windings(self, f, sys, x)
            B, A, f, Bs, As, s = self._newton(st, t1, sch, bd)  # f goes on into the next trial of the diodes' states
            x = bd.x
            if not free:
                break
            new_on = net.diodes(x, on)
            if new_on == on:
                break
            on = new_on
        else:
            raise RuntimeError(f"the diodes did not settle in the step to t = {t1:g} s")
        P_if = np.where(s["k"] > 0, (s["m_if"] ** 2).sum(axis=1) / np.where(s["k"] > 0, s["k"], 1.0), 0.0)
        new = dict(t=float(t1), B=B, A=A, Bs=Bs, As=As, i=s["i"], m_if=s["m_if"], m_pc=s["m_pc"], m_is=s["m_is"], P_if=P_if, P_is=s["P_is"],
                   f=f.copy(), I=float(f[0]), Iw=f.copy(), U=bd.U.copy(), R=bd.Rv.copy())  # fmt: skip
        return new, x, on

    def start(self, t=0.0):
        """The state at rest at time t: no coupling currents, the fields consistent with the iron and with the
        magnetisation the law starts with. With a circuit the current is its ``I_start``; with a network the windings'
        currents are theirs at the start, and the network is at rest."""
        if self.net is not None:
            self.net.start()
            f = np.array([w.i0 for w in self.net.windings], float)
            Bp, Ap = self._prescribed(t)
            Bp, Ap = Bp + np.tensordot(f, np.stack([u[0] for u in self.units]), 1), Ap + f @ np.stack([u[1] for u in self.units])
            st = dict(t=float(t), B=Bp.copy(), A=Ap.copy(), Bs=Bp, As=Ap, f=f, pc=None if self.pc is None else self.pc.start(self.N))
            new = self._solve_net(st, t, (0.0, 0.0, 0.0, 0.0), f=f)[0]
            new.update(pc=st["pc"] if self.pc is None else self.pc.commit(new["B"], st["pc"]), prev=None, E_if=0.0, E_is=0.0, E_pc=0.0,
                       net=copy.deepcopy(self.net.state), circuit=None)  # fmt: skip
            return new
        f = self.circuit.I_start / self.I_unit if self.circuit is not None else (float(self.drive(t)) if self.drive is not None else 0.0)
        Bp, Ap = self._prescribed(t)
        if self.unit is not None:
            Bp, Ap = Bp + f * self.unit[0], Ap + f * self.unit[1]
        st = dict(t=float(t), B=Bp.copy(), A=Ap.copy(), Bs=Bp, As=Ap, f=f, pc=None if self.pc is None else self.pc.start(self.N))
        new = self._solve(st, t, (0.0, 0.0, 0.0, 0.0), f=f)
        new.update(pc=st["pc"] if self.pc is None else self.pc.commit(new["B"], st["pc"]), prev=None, E_if=0.0, E_is=0.0, E_pc=0.0)
        return new

    def step(self, st, t1, order=1, T=None):
        """``_step`` at the points' temperatures T (K, (N,)): for the interfilament time constant where it was given
        as tau(|B|, T), and for the filaments' critical current. None: ``T_points`` and the magnetisation law's own."""
        if T is None:
            return self._step(st, t1, order)
        keep, self._T_now = self._T_now, np.asarray(T, float)
        try:
            return self._step(st, t1, order)
        finally:
            self._T_now = keep

    def _step(self, st, t1, order=1):
        """The state at t1 from ``st``: one implicit Euler step, or (order=2) a variable-step BDF2 step where the state
        has one behind it (the first step of a run, and the first after ``restart``, is implicit Euler)."""
        dt = float(t1) - st["t"]
        if dt <= 0:
            raise ValueError("time must advance")
        if order == 2 and st["prev"] is not None:
            Bm, Am, dtp, fm = st["prev"]
            a, c0, c1 = bdf(dt, dtp, 2)
            sch = (a, c0 * st["B"] + c1 * Bm, c0 * st["A"] + c1 * Am, c0 * st["f"] + c1 * fm)
        else:
            sch = (1.0 / dt, -st["B"] / dt, -st["A"] / dt, -st["f"] / dt)
        if self.net is not None:  # the network steps with the field, from the state this field state carries
            self.net.state = copy.deepcopy(st["net"])
            two = order == 2 and st["prev"] is not None
            new, x, on = self._solve_net(st, t1, sch, bdf(dt, st["prev"][2] if two else None, 2 if two else 1))
            new["circuit"] = self.net.commit(float(t1), x, on, dt)
            new["net"] = copy.deepcopy(self.net.state)
        else:
            new = self._solve(st, t1, sch)
        commit = (lambda B, h: self.pc.commit(B, h)) if self._T_now is None else (lambda B, h: self.pc.commit(B, h, self._T_now))
        new.update(pc=None if self.pc is None else commit(new["B"], st["pc"]), prev=(st["B"], st["A"], dt, st["f"]),
                   E_if=st["E_if"] + 0.5 * dt * (st["P_if"].sum() + new["P_if"].sum()), E_is=st["E_is"] + 0.5 * dt * (st["P_is"].sum() + new["P_is"].sum()),
                   E_pc=st["E_pc"] - 0.5 * ((new["m_pc"] + st["m_pc"]) * (new["B"] - st["B"])).sum())  # fmt: skip
        self.stats["steps"] += 1
        return new

    @staticmethod
    def restart(st):
        """The state with its time history forgotten: for a corner of the excitation, where the rates jump."""
        return {**st, "prev": None}

    def run(self, times, order=1, record=None, breaks=()):
        """Step through ``times`` from rest at times[0]; returns the list of states, or of record(state) if given.
        breaks: the times among them where the excitation has a corner. A second-order step across a corner carries the
        old slope into the new stretch and overshoots (on the LHC dipole's flat top the interstrand field came out
        with the wrong sign one step after the ramp); the history is forgotten there and that step is implicit Euler."""
        st = self.start(times[0])
        out = [record(st) if record else st]
        for t in times[1:]:
            if any(abs(st["t"] - b) <= 1e-12 * max(abs(b), 1.0) for b in breaks):
                st = self.restart(st)
            st = self.step(st, t, order)
            out.append(record(st) if record else st)
        return out

    def run_adaptive(self, t_end, state=None, t0=0.0, breaks=(), dt0=None, dt_max=np.inf, dt_min=None, rtol=1e-3, atol_B=1e-9, atol_A=1e-12, order=2, record=None):
        """From ``state`` (default: rest at t0) to t_end with steps chosen from the local error of B and A
        (``linalg.stepctl.LTEController``): the error of the field and potential that the magnetisation and the
        coupling currents make, to rtol of their largest value plus atol_B (T) and atol_A (T m), in the max norm.
        breaks: times where the excitation has a corner; a step ends on each and the history restarts there.
        dt_min (default dt0 / 1000): a step this short is accepted whatever its estimate. The sources are rates of the
        fields, so below some step the solver's own tolerance divided by the step is all the estimate sees, and it
        would shrink the step for ever (met on the LHC dipole's flat top: steps of 4e-9 s).
        rtol is the error allowed PER STEP: what accumulates over a transient was 40 to 80 times that in the unit test.
        Returns the list of accepted states (or of record(state)), the first included."""
        st = self.start(t0) if state is None else state
        out = [record(st) if record else st]
        stops = Stops(st["t"], float(t_end), breakpoints=[float(b) for b in breaks])
        dt0 = dt0 or (stops.next - st["t"]) / 100.0
        dt_min = 1e-3 * dt0 if dt_min is None else dt_min
        ctl = LTEController(rtol=rtol, atol=dict(B=atol_B, A=atol_A), order=order, dt_max=dt_max, dt_min=dt_min, dt_restart=dt0, scale="block")

        def blocks(s):
            # What is controlled is the field and potential of everything BUT the prescribed sources, each against its
            # own largest value (``scale="block"``): a total field good to 1e-3 says nothing about a magnetisation
            # that makes a millitesla. The sources themselves (rates of the fields) are not controlled: see dt_min.
            return dict(B=(s["B"] - s["Bs"]).ravel(), A=s["A"] - s["As"])

        # The loop is ``linalg.runloop``'s (0.122.47), with its landing rule; until then a step that ended within
        # 1e-3 of itself of a stop took the rest, and otherwise the remainder was left for the next step.
        dt = dt0
        st = self.restart(st)
        ctl.reset(blocks(st))
        loop = RunLoop(stops, 1.001 * dt_min, "StrandDynamics.run_adaptive")

        def retry(h, ratio):
            nonlocal dt
            self.stats["rejected"] += 1
            self.stats["steps"] -= 1
            dt = ctl.retry_dt(h, ratio)

        def commit(new, t, t1, h, land, wanted, ratio):
            nonlocal st, dt
            ctl.accept(blocks(new), h)
            st = new
            out.append(record(st) if record else st)
            dt = ctl.next_dt(h, ratio, dt_wanted=wanted)
            if land and not stops.done:  # a corner of the excitation: the history restarts there
                st = self.restart(st)
                ctl.reset(blocks(st))

        loop.run(st["t"], lambda t, tb: dt, lambda t, t1, h, land: (True, self.step(st, t1, order)), commit,
                 judge=lambda new, h: ctl.ratio(blocks(new), h) if ctl.can_estimate else None, retry=retry)  # fmt: skip
        return out

    # -- what a circuit and a field-quality plot need
    def linkage(self, st):
        """The flux linked with the circuit per metre of magnet (V s / m): sum of weights x A_z. Its rate is the
        inductive voltage per metre (a state's ``U``, times the circuit's length where there is one), and that over
        dI/dt the differential inductance per metre, magnetisation, coupling currents and iron included."""
        if self.weights is None:
            raise ValueError("no weights: the points' shares of the circuit current were not given")
        return self.weights @ st["A"] if self.net is not None else float(self.weights @ st["A"])

    def harmonics(self, st, R_ref, nmax=15, origin=(0.0, 0.0), per_point=False):
        """B_n + i A_n (T) about ``origin`` of each part of the state: dict of 'pc', 'if', 'is' (the interstrand currents
        and their moments). The transport current's and the iron's are not in it.
        per_point: each entry (N, nmax), what every point and its images contribute: which strands make a multipole."""
        o = np.asarray(origin, float)
        out = {q: np.zeros((self.N, nmax), complex) for q in ("pc", "if", "is")}
        n = np.arange(1, nmax + 1)[None, :]
        for L, sg, Lm in self.ops._maps:
            z0 = (self.ops.xy @ L.T - o) @ np.array([1.0, 1j])
            dip = _C * n * R_ref ** (n - 1) / z0[:, None] ** (n + 1)  # per unit i (m_x + i m_y)
            lin = -_C / z0[:, None] * (R_ref / z0[:, None]) ** (n - 1)  # per unit current
            for q in out:
                m = st["m_" + q] @ Lm.T
                out[q] += (1j * (m[:, 0] + 1j * m[:, 1]))[:, None] * dip
            out["is"] += (sg * st["i"])[:, None] * lin
        return out if per_point else {q: v.sum(axis=0) for q, v in out.items()}
