"""Nonlinear iron and permanent magnets in 3D: finite elements for the TOTAL magnetic scalar potential in the
iron, boundary elements for the reduced potential in the unbounded air. No air mesh. The conductors stay in
their integral formulation and enter through their field H_s on the iron's surface only.

    iron    H = -grad psi,  B = mu(|H|) H (+ Br in a magnet)          psi: P1 on the iron's nodes
    air     H = H_s - grad phi,  phi harmonic and zero at infinity     q = d phi / dn: one value per boundary triangle
    Gamma   tangential H:  phi = psi + u with grad_t u = H_s,t  (u from a least-squares fit on Gamma; single valued
                           when no loop inside the iron encloses a net current: true for a dipole yoke, NOT for a
                           yoke round a solenoid, which needs a cut that is not here)
            normal B:      mu d psi / dn = -mu0 H_s . n + mu0 q         (n from the iron into the air)
    FEM     int mu grad psi . grad w dV + mu0 int_Gamma (H_s . n) w - mu0 int_Gamma q w = int Br . grad w
    BEM     c_e phi - int_Gamma phi dG/dn + int_Gamma G q = 0 at the triangles' centroids, G = 1 / (4 pi r);
            c_e = 1 - (interior row sum), so that no solid angle is needed at an edge or a corner

Newton on mu with the exact tangent. The boundary-element block depends on the geometry only: it is factorised
once and eliminated, the interior nodes are eliminated sparsely, and what is solved per iteration is a dense
system on the boundary nodes. The field in the air follows from the boundary data (psi on Gamma, u, q) alone:
``field_operator`` assembles the map to fixed points once, after which every evaluation is two products.

Mirror symmetry (``images``, the model's own: [(R, t, s)] with the stream function T(R x + t) = s T(x)). The
field of currents with that symmetry obeys H(g x) = s R H(x), so the scalar potentials have the parity of the
stream function: psi(g x) = s psi(x), and phi, q and u with it. For a mirror plane that means
    s = -1  (the field crosses the plane at right angles):  psi = 0 on the plane, held nodes;
    s = +1  (no flux crosses the plane):                    d psi / dn = 0, the natural condition, nothing to do.
The iron's faces in a mirror plane are not boundary (the iron goes on behind them). The boundary elements see the
images of Gamma: every image of a triangle with the image of its normal and the sign s. The free term c_e is
the row sum over the images WITHOUT their signs, because that is the closed surface.

Sector symmetry (rotated images, ``linalg.hmat_point.sector_images``, alone or combined with mirrors; D25). The
same parity holds: psi(g x) = s psi(x) for the rotation g by 2 pi / n. A body that goes all the way round is
meshed as one sector, with two CUT FACES a and b = g a where it goes on into its own image. They are found
(a face of the mesh whose image under g lies in another face with the opposite normal), they are not boundary,
and they are tied: on b,

    psi^b = s P psi^a,    P = Mbb^-1 Mba,    Mbb = int_b N^b N^b,    Mba = int_b N^b (N^a o g^-1),

the L2 projection of the turned trace of a onto the shape functions of b (``cut_face_tie``), so that the two
faces need not have the same mesh (D23); Mba is integrated on the intersection of every overlapping pair of
triangles (``em3d.mortar``'s clipping). The master a is the face with the fewer nodes. The slave's nodes are not
unknowns: all nodal values are T a with T = [I; s P], and the equations are T^T (...). The flux through the cut
needs no equation (the natural condition). Nodes on the axis are their own image: held at zero where s = -1,
free and in both faces where s = +1 (they stay unknowns, and enter the projection of the others as data).
The boundary elements, the field operators and the vector potentials take rotated images as they
took mirrors. The source's surface potential u has the same parity: on the rim of b it is s times the value on
the rim of a, carried over by linear interpolation along the rim (u is the source's own trace, fitted by least
squares; it is not an unknown of the iron). A piece of iron that does not reach the sector's edge has no cut
face and needs nothing.

Why not a magnetisation (volume-integral) method: one scalar per node against three per element, and no loss of
accuracy at high permeability (the same error at mu_r = 5000 as at 100; steels sit at 1e3 to 5e3 between 0.5
and 2 T, where the volume-integral operator is ill-conditioned).

Anisotropic iron and several laws (0.115.0, ``docs/dev/ANISOTROPIC_IRON.md``). ``bh`` may be a
``materials.bh.AnisotropicBH``, B = b_along(H . e) e + mu_across(|H_perp|) H_perp with a unit axis e per
tetrahedron (at its centroid), or {region: law} with an integer ``region`` per tetrahedron. The weak form is
then written with B itself, -int B(H) . grad w, and its tangent with dB/dH: int grad w . (dB/dH) grad psi. The
law is the gradient of a co-energy, so dB/dH is symmetric and positive definite and the interior block stays
what the Cholesky factorisation of the compressed path needs.

Ported from ``striation/iron3d.py`` of the research code. Different here: the kernels are compiled and assemble
row by row (the research code's built arrays of (points, triangles, 3) and needed several GB of scratch for a
400 MB result); the field's gradient is taken analytically for the double layer and by a central difference of
the EXACT potential for the single layer; the B-H curve is the 2D solver's (``materials.bh.BHCurve``, inverted),
so that a 2D and a 3D model of one magnet share it.
"""

import time
import warnings

import numba as nb
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..kernels.tri3d import DUNAVANT7, _tri_pot
from ..linalg.factor import factorize, splu
from ..linalg.gmres import fgmres_continued
from ..linalg.hodlr import Hodlr
from ..linalg.linesearch import backtrack
from ..materials.bh import AnisotropicBH
from .field import _near_row
from .iron_bem import DOUBLE, SINGLE, BEMHMatrix
from .mortar import _pairs_kernel, planar_chart

MU0 = 4e-7 * np.pi
__all__ = ["Iron3D", "IronFieldTree", "IronState", "cut_face_tie", "halbach_remanence"]


@nb.njit(parallel=True, cache=True)
def _single(X, V):
    """int_T dS / (4 pi |x - y|), exact, for the points X (n, 3) and the triangles V (m, 3, 3): (n, m)."""
    n, m = len(X), len(V)
    out = np.full((n, m), np.nan)  # nan, not empty: numba ends a thread's share of a parallel loop silently when an iteration raises (0.50.1)
    for i in nb.prange(n):
        for j in range(m):
            out[i, j] = _tri_pot(X[i, 0], X[i, 1], X[i, 2], V[j]) / (4.0 * np.pi)
    return out


@nb.njit(parallel=True, cache=True)
def _double(X, V, nrm, area, node, nbn, Q):
    """int_T dG/dn_y N_k(y) dS_y summed onto the boundary nodes: (n, nbn). 7-point rule (the self term of a flat
    triangle vanishes: (x - y) . n = 0)."""
    n, m, nq = len(X), len(V), len(Q)
    out = np.zeros((n, nbn))
    for i in nb.prange(n):
        for j in range(m):
            for q in range(nq):
                yx = Q[q, 0] * V[j, 0, 0] + Q[q, 1] * V[j, 1, 0] + Q[q, 2] * V[j, 2, 0]
                yy = Q[q, 0] * V[j, 0, 1] + Q[q, 1] * V[j, 1, 1] + Q[q, 2] * V[j, 2, 1]
                yz = Q[q, 0] * V[j, 0, 2] + Q[q, 1] * V[j, 1, 2] + Q[q, 2] * V[j, 2, 2]
                rx, ry, rz = X[i, 0] - yx, X[i, 1] - yy, X[i, 2] - yz
                R2 = rx * rx + ry * ry + rz * rz
                if R2 < 1e-28:
                    continue
                k = (rx * nrm[j, 0] + ry * nrm[j, 1] + rz * nrm[j, 2]) / (4.0 * np.pi * R2 * np.sqrt(R2)) * Q[q, 3] * area[j]
                for c in range(3):
                    out[i, node[j, c]] += k * Q[q, c]
    return out


@nb.njit(parallel=True, cache=True)
def _field_ops(X, V, nrm, area, node, nbn, Q, eps):
    """The maps from the boundary data to -grad phi at the points X: D (3, n, nbn) on phi at the boundary nodes
    (the gradient of the double layer, analytic, 7-point rule) and S (3, n, m) on q (the single layer: central
    difference of the exact potential over eps)."""
    n, m, nq = len(X), len(V), len(Q)
    D = np.zeros((3, n, nbn))
    S = np.zeros((3, n, m))
    for i in nb.prange(n):
        for j in range(m):
            for c in range(3):
                xp = np.array([X[i, 0], X[i, 1], X[i, 2]])
                xm = xp.copy()
                xp[c] += eps
                xm[c] -= eps
                # -grad phi = -(D phi - S q)  ->  on q: + grad of the single layer
                S[c, i, j] = (_tri_pot(xp[0], xp[1], xp[2], V[j]) - _tri_pot(xm[0], xm[1], xm[2], V[j])) / (2.0 * eps * 4.0 * np.pi)
            for q in range(nq):
                yx = Q[q, 0] * V[j, 0, 0] + Q[q, 1] * V[j, 1, 0] + Q[q, 2] * V[j, 2, 0]
                yy = Q[q, 0] * V[j, 0, 1] + Q[q, 1] * V[j, 1, 1] + Q[q, 2] * V[j, 2, 1]
                yz = Q[q, 0] * V[j, 0, 2] + Q[q, 1] * V[j, 1, 2] + Q[q, 2] * V[j, 2, 2]
                rx, ry, rz = X[i, 0] - yx, X[i, 1] - yy, X[i, 2] - yz
                R2 = rx * rx + ry * ry + rz * rz
                R = np.sqrt(R2)
                rn = rx * nrm[j, 0] + ry * nrm[j, 1] + rz * nrm[j, 2]
                w = Q[q, 3] * area[j] / (4.0 * np.pi * R2 * R)
                # grad_x [(r . n) / R^3] = n / R^3 - 3 r (r . n) / R^5 ; the map is to MINUS the gradient
                gx = -(nrm[j, 0] - 3.0 * rx * rn / R2) * w
                gy = -(nrm[j, 1] - 3.0 * ry * rn / R2) * w
                gz = -(nrm[j, 2] - 3.0 * rz * rn / R2) * w
                for c in range(3):
                    D[0, i, node[j, c]] += gx * Q[q, c]
                    D[1, i, node[j, c]] += gy * Q[q, c]
                    D[2, i, node[j, c]] += gz * Q[q, c]
    return D, S


@nb.njit(parallel=True, cache=True)
def _tet_A(X, C, mom, F, Mn, reach2):
    """Vector potential (T m) at the points X of tetrahedra with a uniform magnetisation: beyond the reach of a
    tetrahedron (reach2 (m,): squared distance from its centroid C) the dipole of its moment mom, within it the
    exact one, mu0 / (4 pi) sum over its four faces of (M x n) int dS / |x - y| (the magnetisation's surface
    current on the faces F (m, 4, 3, 3); Mn (m, 4, 3) is M x n)."""
    n, m = len(X), len(C)
    out = np.zeros((n, 3))
    for i in nb.prange(n):
        ax = ay = az = 0.0
        for j in range(m):
            rx, ry, rz = X[i, 0] - C[j, 0], X[i, 1] - C[j, 1], X[i, 2] - C[j, 2]
            R2 = rx * rx + ry * ry + rz * rz
            if R2 > reach2[j]:
                w = 1.0 / (R2 * np.sqrt(R2))
                ax += (mom[j, 1] * rz - mom[j, 2] * ry) * w
                ay += (mom[j, 2] * rx - mom[j, 0] * rz) * w
                az += (mom[j, 0] * ry - mom[j, 1] * rx) * w
            else:
                for k in range(4):
                    s_ = _tri_pot(X[i, 0], X[i, 1], X[i, 2], F[j, k])
                    ax += Mn[j, k, 0] * s_
                    ay += Mn[j, k, 1] * s_
                    az += Mn[j, k, 2] * s_
        out[i, 0], out[i, 1], out[i, 2] = 1e-7 * ax, 1e-7 * ay, 1e-7 * az
    return out


@nb.njit(parallel=True, cache=True)
def _tri_A(X, V, K):
    """Vector potential (T m) at the points X of the uniform surface currents K (m, 3) in A/m on the triangles
    V (m, 3, 3): mu0 / (4 pi) sum K int dS / |x - y|, exact."""
    n, m = len(X), len(V)
    out = np.zeros((n, 3))
    for i in nb.prange(n):
        ax = ay = az = 0.0
        for j in range(m):
            s_ = _tri_pot(X[i, 0], X[i, 1], X[i, 2], V[j])
            ax += K[j, 0] * s_
            ay += K[j, 1] * s_
            az += K[j, 2] * s_
        out[i, 0], out[i, 1], out[i, 2] = 1e-7 * ax, 1e-7 * ay, 1e-7 * az
    return out


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _single_near_fill(X, org, hs, dims, cptr, skey, sm, sj, C, reach2, Ne, ptr, V, area, sgn, Q, eps, col, g):
    """For every near pair (point i, image m, triangle j): the single layer's map to the field as
    ``_field_ops`` has it (central difference of the exact potential over eps) MINUS the 7 point charges the
    tree holds for it, times the image's sign: the near correction of ``IronFieldTree``, acting on q[j]."""
    nq = len(Q)
    for i in nb.prange(len(X)):
        n = ptr[i + 1] - ptr[i]
        if n == 0:
            continue
        keys = np.empty(n, np.int64)
        dummy, thr = np.zeros((1, 1, 3)), np.zeros(1)
        _near_row(X[i], org, hs, dims, cptr, skey, sm, sj, C, reach2, False, dummy, dummy, thr, Ne, keys)
        keys.sort()
        for k in range(n):
            q_ = ptr[i] + k
            m, j = keys[k] // Ne, keys[k] % Ne
            v = V[m, j]
            for c in range(3):
                xp = np.array([X[i, 0], X[i, 1], X[i, 2]])
                xm = xp.copy()
                xp[c] += eps
                xm[c] -= eps
                s = (_tri_pot(xp[0], xp[1], xp[2], v) - _tri_pot(xm[0], xm[1], xm[2], v)) / (2.0 * eps * 4.0 * np.pi)
                for q in range(nq):
                    yc = (Q[q, 0] * v[0, 0] + Q[q, 1] * v[1, 0] + Q[q, 2] * v[2, 0], Q[q, 0] * v[0, 1] + Q[q, 1] * v[1, 1] + Q[q, 2] * v[2, 1],
                          Q[q, 0] * v[0, 2] + Q[q, 1] * v[1, 2] + Q[q, 2] * v[2, 2])  # fmt: skip
                    r0, r1, r2 = X[i, 0] - yc[0], X[i, 1] - yc[1], X[i, 2] - yc[2]
                    R2 = r0 * r0 + r1 * r1 + r2 * r2
                    if R2 == 0.0:
                        continue
                    rc = r0 if c == 0 else (r1 if c == 1 else r2)
                    s += Q[q, 3] * area[j] * rc / (4.0 * np.pi * R2 * np.sqrt(R2))
                g[q_, c] = sgn[m] * s
            col[q_] = j


class IronFieldTree:
    """``Iron3D.field_operator(X, method="tree")``: the same map from an iron state to its field at the fixed
    points X as the dense operator, held as a tree instead of 3 n (nb + nt) numbers.

    The dense operator is a sum over the 7 points of every boundary triangle of every image: point dipoles for
    the double layer (moment w A phi(y) n / 4 pi, phi linear on the triangle) and, for the single layer, the exact
    potential of the triangle differenced over eps. Here the same 7 points carry the dipoles and point charges
    -w A q / 4 pi, summed by ``em3d.field.PointTree`` (moments to third order); the single
    layer of the triangles within near_factor of their longest edge of a point is the exact one, as in the dense
    operator, through a sparse correction built once. The double layer needs none: its 7 points are what the
    dense operator sums. Memory: the tree and the near pairs (32 bytes each); an evaluation is O(n log nt).
    Accuracy against the dense operator in float64: KNOWN_ISSUES 0.85.0."""

    def __init__(self, iron, X, near_factor=2.0, theta=0.05, leaf=24):
        from .field import PointTree, _near_grid, _points_near_count

        self.iron, self.theta, self.near_factor = iron, float(theta), float(near_factor)
        X = np.ascontiguousarray(X, float)
        self.X, Q = X, DUNAVANT7
        Vs = np.ascontiguousarray(np.stack([iron.V @ R.T + t_ for R, t_, _ in iron.images]))  # (ni, nt, 3, 3)
        self.nrm = np.stack([iron.n @ R.T for R, _, _ in iron.images])
        self.sgn = np.array([float(sg) for _, _, sg in iron.images])
        Y = np.einsum("qk,mjkc->mjqc", Q[:, :3], Vs)  # (ni, nt, 7, 3)
        self.tree = PointTree(Y.reshape(-1, 3), leaf)
        cen = np.ascontiguousarray(Vs.mean(axis=2))
        diam = np.max([np.linalg.norm(iron.V[:, a] - iron.V[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
        reach = self.near_factor * diam
        eps = 1e-3 * float(np.sqrt(iron.area.min()))
        grid = _near_grid(cen, reach)
        args = (X, *grid, cen, np.ascontiguousarray(reach * reach), iron.nt)
        cnt = _points_near_count(*args)
        ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        col, g = np.empty(ptr[-1], np.int32), np.empty((ptr[-1], 3))
        _single_near_fill(*args, ptr, Vs, np.ascontiguousarray(iron.area), self.sgn, np.ascontiguousarray(Q), eps, col, g)
        self.near = [sp.csr_matrix((g[:, c], col, ptr), shape=(len(X), iron.nt)) for c in range(3)]
        self.n_near = int(ptr[-1])

    def field(self, state):
        """B (n, 3) in tesla at the points for an ``IronState``: the iron's reaction."""
        fe, Q = self.iron, DUNAVANT7
        phiq = (state.psi[fe.bnodes] + state.u)[fe.tnode] @ Q[:, :3].T  # (nt, 7): phi at the 7 points
        wA = fe.area[:, None] * Q[None, :, 3] / (4.0 * np.pi)  # (nt, 7)
        ch = np.concatenate([(-sg * state.q[:, None] * wA).ravel() for sg in self.sgn])
        dp = np.concatenate([(sg * (phiq * wA)[:, :, None] * nm[:, None, :]).reshape(-1, 3) for sg, nm in zip(self.sgn, self.nrm, strict=True)])
        E = self.tree.scalar(ch, dp, self.X, self.theta)
        E += np.column_stack([self.near[c] @ state.q for c in range(3)])
        return MU0 * E

    @property
    def nbytes(self):
        return int(self.tree.megabytes() * 1e6) + sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in self.near)


def halbach_remanence(centroids, Br, nseg=0, k=1, phase=0.0):
    """Remanence (n, 3) in tesla of a Halbach cylinder about the z axis at the given points (the centroids of
    its tetrahedra): Br (cos((k + 1) theta + phase), sin(...), 0), a 2 k-pole (k = 1: the dipole, whose
    direction turns twice as fast as the azimuth). nseg > 0: wedges, each magnetised at the direction of its
    own centre. An infinitely long continuous dipole cylinder of mu_r = 1 has the uniform bore field
    Br ln(ro / ri) and nothing outside; nseg wedges multiply it by sin(a) / a with a = (k + 1) pi / nseg.
    Ported from ``striation/halbach.py`` (``remanence``)."""
    c = np.asarray(centroids, float)
    th = np.arctan2(c[:, 1], c[:, 0])
    if nseg:
        d = 2.0 * np.pi / nseg
        th = np.floor(th / d) * d + 0.5 * d
    a = (k + 1) * th + phase
    return np.column_stack([Br * np.cos(a), Br * np.sin(a), np.zeros(len(c))])


def cut_face_tie(p, tri_m, tri_s, R, t):
    """The weak tie of the two cut faces of a sector of iron (D23, D25): the L2 projection of the master face's
    turned trace onto the slave face's own shape functions.

    tri_m (nm, 3), tri_s (ns, 3): the triangles of the two faces, as node indices into p; g x = R x + t takes the
    master face onto the slave face. The two triangulations need not match. With N^s the slave face's P1 functions
    and N^m the master's,

        Mss = int_s N^s_i N^s_j,        Msm = int_s N^s_i (N^m_j o g^-1),

    the second on the intersection of every overlapping pair of triangles (clipped exactly, ``em3d.mortar``), so
    that a function that is linear on the face is carried over exactly, and with the same nodes on both faces
    Mss^-1 Msm is the identity. Returns the master face's nodes, the slave face's nodes, Mss and Msm (dense, in
    that order of nodes). Raises where the faces are not images of each other (their areas, or the area of their
    overlap, differ by more than 1e-6)."""
    tri_m, tri_s = np.asarray(tri_m, np.int64), np.asarray(tri_s, np.int64)
    nm_, ns_ = np.unique(tri_m), np.unique(tri_s)
    a, b, c = (p[tri_s[:, k]] for k in range(3))
    nrm = np.cross(b - a, c - a).sum(axis=0)
    cs, hs = planar_chart(p[ns_], nrm)
    cm, hm = planar_chart(p[nm_] @ np.asarray(R, float).T + np.asarray(t, float), nrm)
    size = float(np.sqrt(np.abs(np.cross(b - a, c - a)).sum()))
    if max(np.ptp(hs), np.ptp(hm), abs(hs.mean() - hm.mean())) > 1e-7 * size:
        raise ValueError("cut_face_tie: the two faces do not lie in one plane after the map")
    Xs = np.ascontiguousarray(cs[np.searchsorted(ns_, tri_s)])
    Xm = np.ascontiguousarray(cm[np.searchsorted(nm_, tri_m)])
    area = lambda X: 0.5 * np.abs((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
    As, Am = area(Xs), area(Xm)
    ck, cl = Xs.mean(axis=1), Xm.mean(axis=1)
    rk = np.max(np.linalg.norm(Xs - ck[:, None, :], axis=2), axis=1)
    rl = np.max(np.linalg.norm(Xm - cl[:, None, :], axis=2), axis=1)
    lists = cKDTree(cl).query_ball_point(ck, rk + rl.max() + 1e-12)
    I = np.repeat(np.arange(len(tri_s)), [len(q) for q in lists]).astype(np.int64)
    J = np.concatenate([np.asarray(q, np.int64) for q in lists]) if len(I) else np.zeros(0, np.int64)
    keep = np.linalg.norm(ck[I] - cl[J], axis=1) <= rk[I] + rl[J] + 1e-12
    I, J = I[keep], J[keep]
    _, Mkl, _, _, _, _, qw, _ = _pairs_kernel(Xs, Xm, I, J, 1e-14 * float(rk.max()) ** 2)
    if abs(Am.sum() / As.sum() - 1.0) > 1e-6 or abs(qw.sum() / As.sum() - 1.0) > 1e-6:
        raise ValueError(f"cut_face_tie: the two cut faces are not images of each other (areas {As.sum():.6g} and {Am.sum():.6g} m^2, overlap {qw.sum():.6g})")
    ls, lm = np.searchsorted(ns_, tri_s), np.searchsorted(nm_, tri_m)
    Msm = np.zeros((len(ns_), len(nm_)))
    np.add.at(Msm, (np.repeat(ls[I], 3, axis=1).ravel(), np.tile(lm[J], (1, 3)).ravel()), Mkl.ravel())
    Mss = np.zeros((len(ns_), len(ns_)))
    loc = (np.ones((3, 3)) + np.eye(3)) / 12.0
    np.add.at(Mss, (np.repeat(ls, 3, axis=1).ravel(), np.tile(ls, (1, 3)).ravel()), (As[:, None, None] * loc[None]).ravel())
    return nm_, ns_, Mss, Msm


def _rim_interpolation(p, nodes, edges, R, t):
    """For the points p[nodes], the two ends and the weights of the nearest of the edges (ne, 2) after the map
    x -> R x + t of the edges' nodes: (i0, i1, w) with value = (1 - w) v[i0] + w v[i1]; and the largest distance
    in units of that edge's length."""
    a, b = p[edges[:, 0]] @ R.T + t, p[edges[:, 1]] @ R.T + t
    d = b - a
    L2 = np.einsum("ek,ek->e", d, d)
    x = p[nodes]
    w = np.clip(np.einsum("iek,ek->ie", x[:, None, :] - a[None, :, :], d) / L2[None, :], 0.0, 1.0)
    dist = np.linalg.norm(x[:, None, :] - (a[None, :, :] + w[:, :, None] * d[None, :, :]), axis=2)
    k = np.argmin(dist, axis=1)
    r = np.arange(len(nodes))
    w = w[r, k]
    w[w < 1e-9], w[w > 1.0 - 1e-9] = 0.0, 1.0
    return edges[k, 0], edges[k, 1], w, float(np.max(dist[r, k] / np.sqrt(L2[k]), initial=0.0))


class IronState:
    """psi on the iron's nodes, q on its boundary triangles, the source's trace (u at the boundary nodes,
    H_s . n per triangle), Newton iterations and residual. psi on the boundary, u and q determine the field in
    the air: keep the state of every recorded step and any field can be evaluated afterwards without a solve."""

    __slots__ = ("Hsn", "converged", "it", "psi", "q", "res", "u")

    def __init__(self, psi, q, u, Hsn, it=0, res=0.0, converged=True):
        self.psi, self.q, self.u, self.Hsn, self.it, self.res, self.converged = psi, q, u, Hsn, it, res, converged


class Iron3D:
    """p (n, 3) nodes in metres, tet (m, 4): the iron (any number of separate bodies). bh: a
    ``materials.bh.BHCurve`` or ``AnisotropicBH``, or {region: law} with ``region`` an integer per tetrahedron
    (``laws`` holds them, ``bh`` the first). Br: remanence (T) per tetrahedron, (m, 3), zero outside the magnets: those
    elements are permanent magnets on their recoil line B = mu0 mu_r_magnet H + Br, in the same solve
    (integrating the remanence's load by parts makes the surface charges Br . n on the magnets' faces by
    itself). The boundary triangles are found and oriented outwards.
    images: the model's images, [(R, t, s)]: mirrors (``mirror_images``), the rotations of a sector
    (``sector_images``) or both (``combine_images``). The mesh is then the part of the iron in the fundamental
    domain, with flat faces in the mirror planes and, where the iron goes all the way round, on the two cuts of
    the sector, whose meshes need not match (module text). ``ties`` lists what was tied: per pair of cut faces
    the nodes of the master and of the slave face and the numbers of nodes and triangles of each.
    """

    def __init__(self, p, tet, bh, Br=None, mu_r_magnet=1.05, verbose=False, images=None, bem="dense", bem_tol=1e-6, bem_leaf=64, pc_tol=1e-3,
                 gmres_bytes=2e8, region=None):  # fmt: skip
        t0 = time.time()
        if bem not in ("dense", "hmat"):
            raise ValueError(f"bem must be 'dense' or 'hmat', not {bem!r}")
        self.bem, self.bem_tol, self.bem_leaf, self.pc_tol, self.gmres_bytes = bem, float(bem_tol), int(bem_leaf), float(pc_tol), float(gmres_bytes)
        self.p = np.ascontiguousarray(p, float)
        self.region = np.zeros(len(tet), np.int64) if region is None else np.asarray(region, np.int64).reshape(-1)
        if self.region.shape != (len(tet),):
            raise ValueError("region needs one integer per tetrahedron")
        regions = [int(r) for r in np.unique(self.region)]
        if isinstance(bh, dict):
            missing = [r for r in regions if r not in bh]
            if missing:
                raise ValueError(f"no material for the regions {missing}")
            self.laws = {r: bh[r] for r in regions}
        elif len(regions) > 1:
            raise ValueError(f"the mesh has the regions {regions}: give a law for each, {{region: law}}")
        else:
            self.laws = {regions[0]: bh}
        self.bh = next(iter(self.laws.values()))
        # one isotropic curve everywhere takes the scalar path (mu(|H|), as before 0.115.0); anything else the
        # general one, with B and dB/dH per tetrahedron
        self._general = len({id(law) for law in self.laws.values()}) > 1 or isinstance(self.bh, AnisotropicBH)
        imgs = [(np.eye(3), np.zeros(3), 1.0)] if images is None else [(np.asarray(R, float), np.asarray(t, float), float(sg)) for R, t, sg in images]
        ident = [k for k, (R, t, _) in enumerate(imgs) if np.allclose(R, np.eye(3)) and np.allclose(t, 0.0)]
        if len(ident) != 1 or imgs[ident[0]][2] != 1.0:
            raise ValueError("the images must contain the identity exactly once, with s = 1")
        self.images = [imgs[ident[0]]] + [im for k, im in enumerate(imgs) if k != ident[0]]
        tet = np.array(tet, np.int64)
        e = self.p[tet[:, 1:]] - self.p[tet[:, :1]]
        vol = np.einsum("ij,ij->i", np.cross(e[:, 0], e[:, 1]), e[:, 2]) / 6.0
        tet[vol < 0] = tet[vol < 0][:, [0, 1, 3, 2]]
        self.tet, self.vol = tet, np.abs(vol)
        if np.any(self.vol <= 0.0):
            raise ValueError("degenerate tetrahedra in the iron mesh")
        Mi = np.zeros((len(tet), 4, 4))
        Mi[:, :, 0] = 1.0
        Mi[:, :, 1:] = self.p[tet]
        self.gradN = np.ascontiguousarray(np.linalg.inv(Mi)[:, 1:, :].transpose(0, 2, 1))  # (m, 4, 3)
        cen4 = self.p[tet].mean(axis=1)
        self._parts = []  # (law, its tetrahedra, their unit axes or None)
        for r, law in self.laws.items():
            el = np.nonzero(self.region == r)[0]
            self._parts.append((law, el, law.axes(cen4[el]) if isinstance(law, AnisotropicBH) else None))
        self.nv = len(self.p)
        # the faces of the mesh that no second tetrahedron shares, the iron on the inside
        f = np.concatenate([tet[:, [1, 2, 3]], tet[:, [0, 3, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 1]]])
        opp = np.concatenate([tet[:, 0], tet[:, 1], tet[:, 2], tet[:, 3]])
        _, idx, cnt = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
        tri, opp = f[idx[cnt == 1]], opp[idx[cnt == 1]]
        self.tri_tet = idx[cnt == 1] % len(tet)  # the tetrahedron behind each boundary triangle
        a, b, c = (self.p[tri[:, k]] for k in range(3))
        flip = np.einsum("ij,ij->i", (a + b + c) / 3.0 - self.p[opp], np.cross(b - a, c - a)) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        # Faces in a mirror plane (every corner is its own image) are not boundary; nodes that are their own image
        # under an odd map (s = -1) are held at psi = 0: the nodes of an odd mirror plane, and those on the axis
        # of an antiperiodic sector.
        scale = float(np.ptp(self.p, axis=0).max())
        held = np.zeros(self.nv, bool)
        on_plane = np.zeros(len(tri), bool)
        for R, t_, sg in self.images[1:]:
            fixed = np.linalg.norm(self.p @ R.T + t_ - self.p, axis=1) < 1e-9 * scale
            on_plane |= fixed[tri].all(axis=1)
            if sg < 0:
                held |= fixed
        tri, self.tri_tet = tri[~on_plane], self.tri_tet[~on_plane]
        self.held = np.nonzero(held)[0]
        # The cut faces of a sector: where the iron goes on into its own turned image. Not boundary either; the
        # potential on one is tied to the other's (``_tie_cut_faces``).
        cut, pairs = self._find_cut_faces(tri, scale)
        self.ties = [self._tie_cut_faces(tri[fa], tri[fb], R, t_, sg, held) for fa, fb, (R, t_, sg) in pairs]
        tri, self.tri_tet = tri[~cut], self.tri_tet[~cut]
        slave = np.zeros(self.nv, bool)
        for tie in self.ties:
            if slave[tie["slave"]].any() or slave[tie["master"]].any():
                raise NotImplementedError("a node of the iron on more than one pair of cut faces")
            slave[tie["slave"]] = True
        for tie in self.ties:
            if slave[tie["master"]].any():
                raise NotImplementedError("a node of the iron on more than one pair of cut faces")
        self.slave = np.nonzero(slave)[0]
        a, b, c = (self.p[tri[:, k]] for k in range(3))
        nv = np.cross(b - a, c - a)
        self.tri = tri
        self.area = 0.5 * np.linalg.norm(nv, axis=1)
        self.n = nv / (2.0 * self.area[:, None])
        self.cen = (a + b + c) / 3.0
        # Two boundary triangles on top of each other: two bodies that touch, meshed with nodes of their own, so
        # that their common face is boundary of both. The boundary elements then collocate each triangle ON the
        # other (the 2D solver's case: a wrong field without a sign, KNOWN_ISSUES 0.115.3).
        twin = cKDTree(self.cen).query_pairs(1e-9 * scale)
        if twin:
            i = next(iter(twin))[0]
            raise ValueError(f"{len(twin)} pairs of boundary triangles of the iron lie on each other (one at {np.round(self.cen[i], 6).tolist()}): bodies that touch are "
                             "one body and must share the nodes of their common face (one conforming mesh, a region per material)")  # fmt: skip
        self.V = np.ascontiguousarray(self.p[tri])
        self.bnodes = np.unique(tri)
        self.nb, self.nt = len(self.bnodes), len(tri)
        bidx = -np.ones(self.nv, np.int64)
        bidx[self.bnodes] = np.arange(self.nb)
        self.bidx, self.tnode = bidx, np.ascontiguousarray(bidx[tri])
        self._bheld = np.nonzero(held[self.bnodes])[0]  # held nodes on Gamma (where it meets an odd mirror plane), as boundary indices
        self._bfree = np.nonzero(~held[self.bnodes])[0]
        # All nodal values are T a for the unknowns a: the identity on free nodes, s P on the slave face of a tie,
        # nothing on held nodes. The equations are T^T (...).
        free = ~held & ~slave
        Tm = sp.lil_matrix((self.nv, self.nv))
        Tm.setdiag(free.astype(float))
        for tie in self.ties:
            Tm[np.ix_(tie["slave"], tie["master"])] = tie["sP"]
        self._T = Tm.tocsr()
        self._plain = not len(self.ties) and not held.any()  # T is the identity
        # What is solved densely: the unknowns that the boundary elements see, which are the free nodes of Gamma
        # and, where a slave node lies on Gamma, the master face's nodes it is projected from.
        dense = np.zeros(self.nv, bool)
        dense[self.bnodes] = True
        for tie in self.ties:
            if dense[tie["slave"]].any():
                dense[tie["master"]] = True
        self._D = np.nonzero(dense & free)[0]
        self.inner = np.nonzero(free & ~dense)[0]  # the unknowns that are eliminated sparsely
        self._free = np.nonzero(free)[0]
        if bem == "dense":
            self._Tb = self._T[self.bnodes][:, self._D].toarray()  # psi on Gamma from the dense unknowns
        self.Br = None if Br is None else np.asarray(Br, float).reshape(len(tet), 3)
        self.pm = None if self.Br is None else np.linalg.norm(self.Br, axis=1) > 0
        self.mu_pm = MU0 * float(mu_r_magnet)
        # boundary elements, collocated at the centroids
        if bem == "dense":
            self._dense_bem()
        # the surface potential u of the source: a constant per closed surface is free
        ei = np.concatenate([self.tnode[:, i] for i in (0, 1, 2)])
        a, b, c = (self.p[tri[:, k]] for k in range(3))
        ej = np.concatenate([self.tnode[:, j] for j in (1, 2, 0)])
        G = np.zeros((self.nt, 3, 3))  # surface gradients of the three linear functions on each triangle
        for j, (pk, pl) in enumerate(((b, c), (c, a), (a, b))):
            G[:, j, :] = np.cross(self.n, pl - pk) / (2.0 * self.area[:, None])
        self._Gs = G
        A = np.einsum("t,tik,tjk->tij", self.area, G, G)
        L = sp.coo_matrix((A.ravel(), (np.repeat(self.tnode, 3, axis=1).ravel(), np.tile(self.tnode, (1, 3)).ravel())), shape=(self.nb, self.nb)).tocsr()
        # u has the parity of psi. Where Gamma meets an odd mirror plane it is zero (pinned); on the rim of a
        # slave face it is s times the master rim's, carried over by interpolation along the rim (u is the
        # source's trace, fitted by least squares, not an unknown of the iron; with the same nodes on both rims
        # that is the identity). On every closed surface of the WHOLE body that these conditions leave free by a
        # constant, u is pinned at one node.
        link_i, link_j, link_s = [ei], [ej], [np.ones(len(ei))]
        tied = np.zeros(self.nb, bool)
        rows, cols, vals = [], [], []
        for tie in self.ties:
            sl = tie["slave"][bidx[tie["slave"]] >= 0]
            if not len(sl):
                continue
            em = tie["rim"][np.all(bidx[tie["rim"]] >= 0, axis=1)] if len(tie["rim"]) else tie["rim"]
            if not len(em):
                raise ValueError("a slave face of the iron reaches its surface where the master face does not")
            i0, i1, w, off = _rim_interpolation(self.p, sl, em, tie["R"], tie["t"])
            if off > 0.05:
                raise ValueError(f"the rims of the iron's two cut faces are not images of each other (a node {off:.2g} of an edge length off)")
            tied[bidx[sl]] = True
            for ii, ww in ((i0, 1.0 - w), (i1, w)):
                nz = ww > 0.0
                rows.append(bidx[sl][nz])
                cols.append(bidx[ii][nz])
                vals.append(tie["s"] * ww[nz])
            link_i += rows[-2:]
            link_j += cols[-2:]
            link_s += [np.sign(v) for v in vals[-2:]]
        link_i, link_j, link_s = np.concatenate(link_i), np.concatenate(link_j), np.concatenate(link_s)
        ncomp, lab = connected_components(sp.coo_matrix((np.ones(len(link_i)), (link_i, link_j)), shape=(self.nb, self.nb)), directed=False)
        self.n_bodies = int(ncomp)
        # a component keeps a free constant unless a held node is in it, or a walk through it comes back with the
        # opposite sign (an antiperiodic tie between two rims of one surface)
        odd = np.zeros(ncomp, bool)
        odd[lab[self._bheld]] = True
        sign = np.zeros(self.nb)
        adj = sp.coo_matrix((link_s, (link_i, link_j)), shape=(self.nb, self.nb))
        adj = (adj + adj.T).tocsr()
        pins = [self._bheld]
        for k in range(ncomp):
            if odd[k]:
                continue
            nodes_k = np.nonzero(lab == k)[0]
            sign[nodes_k[0]] = 1.0
            stack, consistent = [nodes_k[0]], True
            while stack and consistent:
                i = stack.pop()
                for j, sg in zip(adj.indices[adj.indptr[i] : adj.indptr[i + 1]], np.sign(adj.data[adj.indptr[i] : adj.indptr[i + 1]]), strict=True):
                    if sg == 0.0:  # an edge of the mesh and a tie of the other sign between the same two nodes
                        consistent = False
                        break
                    if sign[j] == 0.0:
                        sign[j] = sign[i] * sg
                        stack.append(j)
                    elif sign[j] != sign[i] * sg:
                        consistent = False
                        break
            if consistent:
                free_k = nodes_k[~tied[nodes_k]]
                pins.append(free_k[:1])
        self._bpin = np.unique(np.concatenate(pins)).astype(np.int64)
        ub = np.ones(self.nb)
        ub[tied], ub[self._bpin] = 0.0, 0.0  # the unknowns of u
        Tu = sp.diags(ub).tolil()
        if rows:
            Tu[np.concatenate(rows), np.concatenate(cols)] = np.concatenate(vals)
            Tu = Tu.tocsr() @ sp.diags(ub)  # a master that is pinned gives nothing
        self._Tu = Tu.tocsr()
        self._Lu = splu((self._Tu.T @ L @ self._Tu + sp.diags(1.0 - ub)).tocsc())
        self.stats = dict(solves=0, newton=0)
        if bem == "hmat":
            self._hmat_bem(lab, verbose)
        self.setup_s = time.time() - t0
        if verbose:
            print(f"Iron3D: {len(tet)} tetrahedra, {self.nv} nodes, {self.nt} boundary triangles, {self.nb} boundary nodes, {ncomp} bodies, set up in {self.setup_s:.1f} s", flush=True)

    # ------------------------------------------------------------------------------------------- the BEM block
    def _dense_bem(self):
        """The single and double layer as dense matrices; S factorised, q eliminated (``bem="dense"``)."""
        self.S = _single(self.cen, self.V)
        Dn = _double(self.cen, self.V, self.n, self.area, self.tnode, self.nb, DUNAVANT7)
        closed = Dn.sum(axis=1)
        for R, t_, sg in self.images[1:]:  # the images of Gamma, each with the image of its normal and its sign
            Vm, nm = np.ascontiguousarray(self.V @ R.T + t_), np.ascontiguousarray(self.n @ R.T)
            Dm = _double(self.cen, Vm, nm, self.area, self.tnode, self.nb, DUNAVANT7)
            self.S += sg * _single(self.cen, Vm)
            Dn += sg * Dm
            closed += Dm.sum(axis=1)
        c_e = 1.0 + closed  # 1 - c_i, c_i = -(row sum over the CLOSED surface, the images without their signs): the interior free term
        P = np.zeros((self.nt, self.nb))
        for j in range(3):
            P[np.arange(self.nt), self.tnode[:, j]] += 1.0 / 3.0
        self.Bpsi = c_e[:, None] * P - Dn
        self.Mb = np.zeros((self.nb, self.nt))  # int_Gamma N_i against the triangles' constants
        for j in range(3):
            self.Mb[self.tnode[:, j], np.arange(self.nt)] += self.area / 3.0
        # the BEM block is geometry only: factorised once, q eliminated from every Newton system
        self._Slu = sla.lu_factor(self.S)
        self._SiB = sla.lu_solve(self._Slu, self.Bpsi)
        # the boundary load on the dense unknowns, and their part in q (without held or slave nodes Tb is the identity)
        self._MbT = self.Mb if self._plain else self._Tb.T @ self.Mb
        self._SiBT = self._SiB if self._plain else self._SiB @ self._Tb
        self._W = MU0 * (self._MbT @ self._SiBT)

    def _hmat_bem(self, lab, verbose):
        """The compressed path (``bem="hmat"``, ``docs/dev/IRON_BEM_COMPRESSED.md``): the single and double layer
        as H-matrices, the free term from the unsigned double layer's row sum, a HODLR of the single layer and the
        Robin term of the preconditioner, calibrated on each body's constant. Everything here is geometry only."""
        geo = dict(cen=self.cen, V=self.V, nrm=self.n, area=self.area, tnode=self.tnode, nb=self.nb)
        kw = dict(tol=self.bem_tol, leaf=self.bem_leaf)
        self._SH = BEMHMatrix(SINGLE, geo, self.images, verbose=verbose, **kw)
        self._DH = BEMHMatrix(DOUBLE, geo, self.images, verbose=verbose, **kw)
        if all(sg > 0 for _, _, sg in self.images):
            closed = self._DH.apply(np.ones(self.nb))
        else:
            closed = BEMHMatrix(DOUBLE, geo, self.images, unsigned=True, rowsum=True, **kw).rowsum
        self._ce = 1.0 + closed
        r3 = np.repeat(np.arange(self.nt), 3)
        self._P = sp.csr_matrix((np.full(3 * self.nt, 1.0 / 3.0), (r3, self.tnode.ravel())), shape=(self.nt, self.nb))
        self.Mb = sp.csr_matrix((np.repeat(self.area / 3.0, 3), (self.tnode.ravel(), r3)), shape=(self.nb, self.nt))
        F = self._free
        Eb = sp.csr_matrix((np.ones(self.nb), (self.bnodes, np.arange(self.nb))), shape=(self.nv, self.nb))
        self._TF = self._T[:, F].tocsr()
        self._TbF = (Eb.T @ self._TF).tocsr()  # psi on Gamma from the unknowns
        self._C = (MU0 * (self._TF.T @ (Eb @ self.Mb))).tocsr()
        # the HODLR of the single layer, scaled by the areas (S_ij ~ G(c_i, c_j) A_j is symmetric in the far field)
        A = self.area
        self._Shod = Hodlr(self.cen, lambda I, J: self._SH.block(I, J) / A[np.asarray(J)][None, :], tol=self.pc_tol, verbose=verbose)
        self._Sinv = self._Shod.factor()
        # the Robin term: per body, gamma_b times the P1 mass matrix of its surface, exact on the body's constant
        loc = (np.ones((3, 3)) + np.eye(3)) / 12.0
        Mg = sp.coo_matrix(((A[:, None, None] * loc[None]).ravel(), (np.repeat(self.tnode, 3, axis=1).ravel(), np.tile(self.tnode, (1, 3)).ravel())),
                           shape=(self.nb, self.nb)).tocsr()  # fmt: skip
        free_b = np.ones(self.nb, bool)
        free_b[self._bheld] = False
        gam = np.zeros(self.nb)
        self.robin = []
        for k in range(int(lab.max()) + 1):
            one = ((lab == k) & free_b).astype(float)
            Ab = float(one @ Mg @ np.ones(self.nb))
            if Ab <= 0.0:
                continue
            g = MU0 / np.sqrt(Ab / (4.0 * np.pi))  # the equal-area sphere: the guess, and the fallback
            rhs = self._Bp(one)
            qb, info = self._gmres_S(rhs, 1e-4)
            num = MU0 * float(one @ (self.Mb @ qb))
            gb = num / Ab if info == 0 and np.isfinite(num) and num > 0.0 else g
            gam[lab == k] = gb
            self.robin.append(dict(body=k, area=Ab, gamma=gb, sphere=g, calibrated=bool(gb != g)))
        Rg = sp.diags(gam) @ Mg
        self._RF = (self._TbF.T @ Rg @ self._TbF).tocsr()
        ones = np.ones(self.nt)
        self._kappa = float(np.linalg.norm(self._C @ ones) / np.linalg.norm(self._SH.apply(ones)))  # balances the BEM rows against the FEM rows

    def _Bp(self, v):
        """Bpsi v: (c_e P - Dn) v, for v on the boundary nodes."""
        return self._ce * (self._P @ v) - self._DH.apply(v) if self.bem == "hmat" else self.Bpsi @ v

    def _Sq(self, q):
        return self._SH.apply(q) if self.bem == "hmat" else self.S @ q

    def _gmres_S(self, b, rtol):
        """S q = b by GMRES on the compressed S, right-preconditioned by the HODLR: (q, info)."""
        n = self.nt
        A = self.area
        q, its, ok, _, _ = fgmres_continued(self._SH.apply, lambda y: self._Sinv.solve(y) / A, b, eta=rtol, m=min(n, 100), passes=5)
        self.stats["gmres_setup"] = self.stats.get("gmres_setup", 0) + its
        return q, 0 if ok else 1

    # ------------------------------------------------------------------------------------------- a sector's cut
    def _find_cut_faces(self, tri, scale):
        """The faces of the mesh where the iron goes on into its own image under a rotation of the images: a
        triangle (outward normal n) whose image under g lies in another such triangle with the normal -R n.
        Returns the mask of those triangles and, per pair of faces, (triangles of a, triangles of b, g) with
        b = g a. Translations are left alone (a period along the axis is not tied)."""
        cut, pairs = np.zeros(len(tri), bool), []
        if len(self.images) == 1 or not len(tri):
            return cut, pairs
        a, b, c = (self.p[tri[:, k]] for k in range(3))
        nv = np.cross(b - a, c - a)
        n = nv / np.linalg.norm(nv, axis=1)[:, None]
        cen = (a + b + c) / 3.0
        tree = cKDTree(cen)
        rad = 2.0 * float(np.max(np.linalg.norm(a - cen, axis=1)))
        tol = 1e-7 * scale
        found = {}
        for k, (R, t_, _) in enumerate(self.images):
            if k == 0 or np.abs(t_).max() > 0.0:
                continue
            ci, ni = cen @ R.T, n @ R.T
            near = tree.query_ball_point(ci, rad)
            I = np.repeat(np.arange(len(tri)), [len(q) for q in near])
            J = np.concatenate([np.asarray(q, np.int64) for q in near]) if len(I) else np.zeros(0, np.int64)
            d = ci[I] - a[J]
            ok = (np.einsum("ek,ek->e", n[J], ni[I]) < -1.0 + 1e-6) & (np.abs(np.einsum("ek,ek->e", d, n[J])) < tol)
            I, J, d = I[ok], J[ok], d[ok]
            # barycentric coordinates of the image of A's centroid in B
            e1, e2 = b[J] - a[J], c[J] - a[J]
            g11, g12, g22 = np.einsum("ek,ek->e", e1, e1), np.einsum("ek,ek->e", e1, e2), np.einsum("ek,ek->e", e2, e2)
            d1, d2 = np.einsum("ek,ek->e", d, e1), np.einsum("ek,ek->e", d, e2)
            det = g11 * g22 - g12 * g12
            l1, l2 = (g22 * d1 - g12 * d2) / det, (g11 * d2 - g12 * d1) / det
            hit = np.zeros(len(tri), bool)
            hit[I[np.minimum(np.minimum(l1, l2), 1.0 - l1 - l2) > -1e-9]] = True
            if hit.any():
                found[k] = np.nonzero(hit)[0]
        for k, fa in found.items():
            R, t_, sg = self.images[k]
            inv = [m for m, (R2, t2, _) in enumerate(self.images) if np.allclose(R2 @ R, np.eye(3)) and np.abs(t2).max() == 0.0]
            if not inv or (inv[0] != k and inv[0] not in found):
                raise ValueError("the iron meets its image under a map of the images whose inverse is not among them, or does not meet it back")
            if inv[0] == k:  # a half turn takes the two halves of one plane onto each other: a is the half with the larger first coordinate that differs
                d = cen[fa] - cen[fa] @ R.T
                first = np.argmax(np.abs(d) > 1e-9 * scale, axis=1)
                side = d[np.arange(len(fa)), first] > 0.0
                pairs.append((fa[side], fa[~side], (R, t_, sg)))
            elif k < inv[0]:
                pairs.append((fa, found[inv[0]], (R, t_, sg)))
            cut[fa] = True
        return cut, pairs

    def _tie_cut_faces(self, tri_a, tri_b, R, t_, sg, held):
        """The tie of the cut faces a and b = g a (psi(g x) = s psi(x)): the master is the face with the coarser
        trace (D25: the projection then loses nothing the master can hold; a tie: a), and the slave's nodal
        values are s P times the master's, P the L2 projection of the turned trace (``cut_face_tie``). Slave
        nodes that are held, or that are nodes of the master face too (on the axis of a periodic sector, where
        they are their own image), keep their own value and enter the projection of the others as data."""
        if len(np.unique(tri_b)) < len(np.unique(tri_a)):
            tri_m, tri_s, R, t_ = tri_b, tri_a, R.T, -R.T @ t_
        else:
            tri_m, tri_s = tri_a, tri_b
        nm_, ns_, Mss, Msm = cut_face_tie(self.p, tri_m, tri_s, R, t_)
        shared = np.isin(ns_, nm_) & ~held[ns_]
        fr = ~np.isin(ns_, nm_) & ~held[ns_]
        rhs = sg * Msm[fr]
        if shared.any():
            rhs[:, np.searchsorted(nm_, ns_[shared])] -= Mss[np.ix_(fr, shared)]
        sP = np.linalg.solve(Mss[np.ix_(fr, fr)], rhs) if fr.any() else np.zeros((0, len(nm_)))
        sP[:, held[nm_]] = 0.0
        near = np.round(sP)
        snap = np.abs(sP - near) < 1e-11  # the same nodes on both faces: exactly s times a permutation
        sP[snap] = near[snap]
        e = np.sort(np.concatenate([tri_m[:, [0, 1]], tri_m[:, [1, 2]], tri_m[:, [2, 0]]]), axis=1)
        ue, cnt = np.unique(e, axis=0, return_counts=True)
        return dict(master=nm_, slave=ns_[fr], sP=sP, s=float(sg), R=np.asarray(R, float), t=np.asarray(t_, float), rim=ue[cnt == 1],
                    nodes=(len(nm_), len(ns_)), triangles=(len(tri_m), len(tri_s)))  # fmt: skip

    # ------------------------------------------------------------------------------------------- pieces
    def _mu(self, Hm):
        mu, dmu = self.bh.mu_of_H(Hm)
        if self.pm is not None:  # magnets: the recoil line, no tangent
            mu, dmu = np.where(self.pm, self.mu_pm, mu), np.where(self.pm, 0.0, dmu)
        return mu, dmu

    def _BH(self, H):
        """B (m, 3) without the remanence and dB/dH (m, 3, 3) per tetrahedron, each from its law."""
        B, D = np.empty_like(H), np.empty((len(H), 3, 3))
        for law, el, e in self._parts:
            if e is not None:
                B[el], D[el] = law.B_of_H(H[el], e)
            else:
                h = H[el]
                hm = np.linalg.norm(h, axis=1)
                mu, dmu = law.mu_of_H(hm)
                B[el] = mu[:, None] * h
                D[el] = mu[:, None, None] * np.eye(3)[None] + (np.where(hm > 1e-12, dmu / np.maximum(hm, 1e-12), 0.0))[:, None, None] * (h[:, :, None] * h[:, None, :])
        if self.pm is not None:  # magnets: the recoil line
            B[self.pm], D[self.pm] = self.mu_pm * H[self.pm], self.mu_pm * np.eye(3)
        return B, D

    def _fem(self, psi):
        """Stiffness with the Newton tangent, and the residual of int mu grad psi . grad w - int Br . grad w."""
        g = np.einsum("tij,ti->tj", self.gradN, psi[self.tet])
        if self._general:
            B, D = self._BH(-g)
            if self.Br is not None:
                B = B + self.Br
            r = np.zeros(self.nv)
            np.add.at(r, self.tet, -np.einsum("tij,tj,t->ti", self.gradN, B, self.vol))
            Kt = np.einsum("t,tik,tkl,tjl->tij", self.vol, self.gradN, D, self.gradN)
            return sp.csr_matrix((Kt.ravel(), (np.repeat(self.tet, 4, axis=1).ravel(), np.tile(self.tet, (1, 4)).ravel())), shape=(self.nv, self.nv)), r
        Hm = np.linalg.norm(g, axis=1)
        mu, dmu = self._mu(Hm)
        r = np.zeros(self.nv)
        np.add.at(r, self.tet, np.einsum("tij,tj,t->ti", self.gradN, g, mu * self.vol))
        if self.Br is not None:
            np.add.at(r, self.tet, -np.einsum("tij,tj,t->ti", self.gradN, self.Br, self.vol))
        gn = np.einsum("tij,tj->ti", self.gradN, g)
        s_ = np.where(Hm > 1e-12, dmu / np.maximum(Hm, 1e-12), 0.0) * self.vol
        Kt = np.einsum("t,tik,tjk->tij", mu * self.vol, self.gradN, self.gradN) + np.einsum("t,ti,tj->tij", s_, gn, gn)
        K = sp.csr_matrix((Kt.ravel(), (np.repeat(self.tet, 4, axis=1).ravel(), np.tile(self.tet, (1, 4)).ravel())), shape=(self.nv, self.nv))
        return K, r

    def remanence_load(self):
        """int Br . grad w on the nodes (zero without magnets)."""
        r = np.zeros(self.nv)
        if self.Br is not None:
            np.add.at(r, self.tet, np.einsum("tij,tj,t->ti", self.gradN, self.Br, self.vol))
        return r

    def source(self, Hs):
        """H_s . n per boundary triangle and the surface potential u (grad_t u = H_s,t in the least-squares
        sense) at the boundary nodes, from H_s (nt, 3) at the triangles' centroids (A/m)."""
        Hs = np.asarray(Hs, float).reshape(self.nt, 3)
        Hsn = np.einsum("tk,tk->t", Hs, self.n)
        Hst = Hs - Hsn[:, None] * self.n
        rhs = np.zeros(self.nb)
        for i in range(3):
            np.add.at(rhs, self.tnode[:, i], self.area * np.einsum("tk,tk->t", self._Gs[:, i, :], Hst))
        return Hsn, self._Tu @ self._Lu.solve(self._Tu.T @ rhs)

    def solve(self, Hs, state=None, tol=1e-9, maxit=30):
        """The iron's state in the source field Hs: (nt, 3) at ``self.cen`` in A/m, or a function of points.
        state: an earlier one to start from. Newton with backtracking on the residual, which is relative to the
        source terms of the two equations. Returns an ``IronState``."""
        if callable(Hs):
            Hs = Hs(self.cen)
        Hsn, u = self.source(Hs)
        psi = np.zeros(self.nv) if state is None else state.psi.copy()
        psi[self.held] = 0.0
        for tie in self.ties:
            psi[tie["slave"]] = tie["sP"] @ psi[tie["master"]]
        q = np.zeros(self.nt) if state is None else state.q.copy()
        rhs_b = -self._Bp(u)
        fsrc = self.Mb @ (MU0 * Hsn)
        nrmF = max(np.linalg.norm(fsrc), np.linalg.norm(self.remanence_load()), 1e-30)
        nrmB0 = max(np.linalg.norm(rhs_b), 1e-30)
        bn = self.bnodes

        def resid(psi_, q_):
            K, r = self._fem(psi_)
            r[bn] += fsrc - self.Mb @ (MU0 * q_)
            if not self._plain:  # the equations of the unknowns: T^T (...); none for held and slave nodes
                r = self._T.T @ r
            bp, sq = self._Bp(psi_[bn]), self._Sq(q_)
            rB = bp + sq - rhs_b
            nB = max(nrmB0, np.linalg.norm(bp), np.linalg.norm(sq))
            return K, r, rB, max(np.linalg.norm(r) / nrmF, np.linalg.norm(rB) / nB), nB

        K, rF, rB, res, nB = resid(psi, q)
        it = 0
        for it in range(maxit + 1):
            if res < tol or it == maxit:
                break
            if self.bem == "hmat":  # inexact Newton: the forcing term min(0.1, res), a floor of a tenth of the target
                dpsi, dq = self._linear_solve_hmat(K, rF, rB, nrmF, nB, res, min(0.1, res), 0.1 * tol)
            else:
                dpsi, dq = self._linear_solve(K, rF, rB)
            # mu(|H|) varies fastest at low field, where the full step overshoots: any decrease, down to 1e-3
            lam, (Kt, rFt, rBt, rest, nBt), _ = backtrack(lambda lam: resid(psi + lam * dpsi, q + lam * dq), lambda lam, v: v[3] < res, 1.0, 12, 1e-3)  # noqa: B023
            psi, q, K, rF, rB, res, nB = psi + lam * dpsi, q + lam * dq, Kt, rFt, rBt, rest, nBt
        self.stats["solves"] += 1
        self.stats["newton"] += it
        return IronState(psi, q, u, Hsn, it=it, res=float(res), converged=bool(res < tol))

    def _linear_solve(self, K, rF, rB):
        """Interior unknowns eliminated sparsely, q through the factorised BEM block; what remains is a system on
        the dense unknowns d (the free nodes of Gamma; with a tie whose slave face reaches Gamma also the master
        face's nodes), (S_dd + mu0 Tb^T Mb S^-1 Bpsi Tb) dpsi_d = -r_d - mu0 Tb^T Mb S^-1 r_B, with S_dd the Schur
        complement of the interior and Tb the map from d to psi on Gamma. It is solved by GMRES with S_dd applied
        as it is (one sparse solve per product) and the dense LU of K_dd + W as preconditioner: forming S_dd
        takes one sparse triangular solve per boundary node, which was 14.5 of the 16.5 s of a solve with 4880
        boundary nodes (the research code's scheme; 5.4 s per Newton iteration, 1.1 s this way). If GMRES does
        not converge, S_dd is formed. K and rF arrive unreduced and reduced: the matrix is T^T K T."""
        D, inn = self._D, self.inner
        if not self._plain:
            K = (self._T.T @ K @ self._T).tocsr()
        Kdd = K[D][:, D].toarray()
        SirB = sla.lu_solve(self._Slu, rB)
        load = MU0 * (self._MbT @ SirB)
        a = np.zeros(self.nv)
        if not len(inn):
            a[D] = np.linalg.solve(Kdd + self._W, -rF[D] - load)
        else:
            lu = splu(K[inn][:, inn].tocsc())
            Kid, Kdi = K[inn][:, D].tocsr(), K[D][:, inn].tocsr()
            yi = lu.solve(rF[inn])
            rhs = -(rF[D] - Kdi @ yi) - load
            P = sla.lu_factor(Kdd + self._W)
            nd = len(D)
            op = lambda v: Kdd @ v - Kdi @ lu.solve(Kid @ v) + self._W @ v
            a[D], its, ok, _, _ = fgmres_continued(op, lambda v: sla.lu_solve(P, v), rhs, eta=1e-11, m=min(300, nd), atol=1e-300, passes=2)
            self.stats["gmres_dense"] = self.stats.get("gmres_dense", 0) + its
            info = 0 if ok else 1
            if info != 0:
                # A miss at 1e-11 is a matter of rounding, far below what the Newton iteration needs: an iterate
                # within 1e-9 is taken and counted (``gmres_near``). The rule is from 0.56.0, when this was scipy's
                # GMRES preconditioned from the left: that one stops on the preconditioned residual, came back with a
                # true one of 1.1e-11 to 1.9e-11 in a third of the solves and was sent to the dense Schur complement
                # for it, several times the cost of the solve. ``fgmres`` stops on the true residual, so the miss is
                # rare now (none on the cases of PERFORMANCE 0.122.1); the rule stays for the solve that stagnates there.
                info = int(np.linalg.norm(op(a[D]) - rhs) > 1e-9 * np.linalg.norm(rhs))
                self.stats["gmres_near"] = self.stats.get("gmres_near", 0) + (info == 0)
            self.stats["gmres_fallbacks"] = self.stats.get("gmres_fallbacks", 0) + (info != 0)
            if info != 0:  # not converged: the Schur complement itself
                a[D] = np.linalg.solve(Kdd - Kdi @ lu.solve(Kid.toarray()) + self._W, rhs)
            a[inn] = -yi - lu.solve(Kid @ a[D])
        return (a if self._plain else self._T @ a), -SirB - self._SiBT @ a[D]

    def _linear_solve_hmat(self, K, rF, rB, nF, nB, res, eta, atol):
        """The Newton system on the unknowns a (free nodes) and q together, by GMRES right-preconditioned with

            P = [[K^ + R, -C], [0, S~]]:   dq = S~^-1 g,  da = (K^ + R)^-1 (f + C dq)

        (``docs/dev/IRON_BEM_COMPRESSED.md`` section 3). GMRES runs on rows balanced by the operator itself (the FEM
        rows over nF, the BEM rows times kappa / nF, kappa = |C 1| / |S 1|, geometry only), NOT on Newton's own
        scaling: where the source vanishes, Newton's scale of the BEM rows is 1e-30 at the start, and that scaling
        is a similarity transform with a condition of 1e30, under which GMRES does not move. The answer is then
        judged in Newton's norm, the BEM scale taken at the candidate state as ``solve``'s residual takes it,
        against max(eta res, atol); a miss continues from the iterate with a tighter tolerance, three times at
        most. A final miss is counted and warned; it is taken if it still halves Newton's residual, and raises
        otherwise. K and rF arrive unreduced and reduced, as for ``_linear_solve``."""
        F, TF, C, Tb = self._free, self._TF, self._C, self._TbF
        Kh = K.tocsr() if self._plain else (TF.T @ K @ TF).tocsr()
        nf, nt = len(F), self.nt
        Kt = (Kh + self._RF).tocsc()
        lu = factorize(Kt, lambda: splu(Kt), spd=True, cholmod=True)  # CHOLMOD where installed and SPD (D40)
        A, sb = self.area, self._kappa / nF

        def pinv(y):
            dq = self._Sinv.solve(y[nf:] / sb) / A
            return np.concatenate([lu.solve(y[:nf] * nF + C @ dq), dq])

        def parts(x):
            a, q = x[:nf], x[nf:]
            bp, sq = self._Bp(Tb @ a), self._SH.apply(q)
            return Kh @ a - C @ q, bp + sq, bp, sq

        def amul(x):
            f, g, _, _ = parts(x)
            return np.concatenate([f / nF, g * sb])

        bF, bB = -rF[F], -rB
        b = np.concatenate([bF / nF, bB * sb])
        n = nf + nt
        restart = int(np.clip(self.gmres_bytes / (8.0 * n), 20, 300))
        count = [0]
        target = max(eta * res, atol)
        rtol, x, info = eta, None, 0
        for _ in range(4):
            # the package's GMRES since 0.122.1, on the same balanced rows with the same preconditioner from the right;
            # the basis by ``gmres_bytes`` as before, and what were restarts are passes that go on from the iterate
            x, its, ok, _, _ = fgmres_continued(amul, pinv, b, eta=rtol, m=min(restart, n), atol=0.0, passes=max(1, 600 // restart), x0=x)
            count[0] += its
            info = 0 if ok else 1
            f, g, bp, sq = parts(x)
            nBx = max(nB, np.linalg.norm(bp), np.linalg.norm(sq))
            rho = max(np.linalg.norm(bF - f) / nF, np.linalg.norm(bB - g) / nBx)  # the linear residual in Newton's norm
            if rho <= target:
                break
            rtol *= max(0.5 * target / rho, 1e-3)
        self.stats["gmres"] = self.stats.get("gmres", 0) + count[0]
        self.stats["linear"] = self.stats.get("linear", 0) + 1
        if rho > 1.5 * target:
            self.stats["gmres_fail"] = self.stats.get("gmres_fail", 0) + 1
            warnings.warn(f"Iron3D: GMRES missed its tolerance (info {info}, {count[0]} iterations): linear residual {rho:.3g} in Newton's norm, "
                          f"target {target:.3g}, Newton's residual {res:.3g}", RuntimeWarning, stacklevel=3)  # fmt: skip
            if rho > 0.5 * res:
                raise RuntimeError(f"Iron3D: the iterative linear solve did not halve the residual ({rho:.3g} against Newton's {res:.3g} after "
                                   f"{count[0]} GMRES iterations): the preconditioner does not fit this case")  # fmt: skip
        return TF @ x[:nf], x[nf:]

    # ------------------------------------------------------------------------------------------- the field
    def field_operator(self, X, dtype=np.float32, max_bytes=8e9, method="dense", dense_bytes=None):
        """The linear map from an iron state's boundary data to its field B (T) at the fixed points X (n, 3) in
        the air: (D (3, n, nb), S (3, n, nt)) with B[:, k] = D[k] (psi_Gamma + u) + S[k] q. For the sheets'
        centroids of a coupled model it is assembled once. Its size, 3 n (nb + nt) entries, is checked against
        max_bytes BEFORE anything is allocated: the research code fell back silently to a full boundary
        evaluation at every iteration when its cap was exceeded, 4000 times slower, and a 40 h job finished 20
        of 132 steps that way. Here it is an error that says what to change.

        method: "dense" (the above, the reference); "tree" (``IronFieldTree``: the same sum held as a tree and a
        sparse near part, O(n + nt) memory, 0.85.0); "auto": dense up to dense_bytes (default max_bytes), the
        tree above, where the dense operator used to be refused. Not lower: where it fits, the dense operator
        wins on a long run (on 34 000 boundary triangles and 2e4 points, 408 s and 12 GB to build, then 0.44 s
        per evaluation, against 1.6 s and 47 MB, then 3.7 s: PERFORMANCE.md). ``field_from`` takes either."""
        X = np.ascontiguousarray(X, float)
        need = 3 * len(X) * (self.nb + self.nt) * np.dtype(dtype).itemsize
        if method not in ("dense", "tree", "auto"):
            raise ValueError(f"method is 'dense', 'tree' or 'auto', not {method!r}")
        if method == "tree" or (method == "auto" and need > (max_bytes if dense_bytes is None else dense_bytes)):
            return IronFieldTree(self, X)
        if need > max_bytes:
            raise MemoryError(f"the iron's field operator at {len(X)} points needs {need / 1e9:.1f} GB (max_bytes = {max_bytes / 1e9:.1f} GB): "
                              "raise max_bytes with the memory to hold it, or coarsen the iron's surface mesh")  # fmt: skip
        eps = 1e-3 * float(np.sqrt(self.area.min()))
        D, S_ = _field_ops(X, self.V, self.n, self.area, self.tnode, self.nb, DUNAVANT7, eps)
        for R, t_, sg in self.images[1:]:  # the images of the boundary data: the mirrored triangles and normals, with their sign
            Dm, Sm = _field_ops(X, np.ascontiguousarray(self.V @ R.T + t_), np.ascontiguousarray(self.n @ R.T), self.area, self.tnode, self.nb, DUNAVANT7, eps)
            D += sg * Dm
            S_ += sg * Sm
        return (MU0 * D).astype(dtype), (MU0 * S_).astype(dtype)

    def field_from(self, op, state):
        """B (n, 3) in tesla at the points of ``field_operator`` for an iron state: the iron's REACTION (the
        source's own field is not in it)."""
        if isinstance(op, IronFieldTree):
            return op.field(state)
        D, S_ = op
        phiG, q = (state.psi[self.bnodes] + state.u).astype(D.dtype), state.q.astype(S_.dtype)
        return np.stack([D[k] @ phiG + S_[k] @ q for k in range(3)], axis=1).astype(float)

    def field_at(self, state, X, chunk=2000, method="auto", theta=0.05):
        """B (n, 3) in tesla of the iron's reaction at any points X in the air.

        method: "dense" is the dense operator, built and applied in chunks of points (the reference; points x
        boundary in time: 29 s for 30 000 points and 5414 boundary triangles); "tree" is ``IronFieldTree`` with
        the opening angle theta (0.2 s on that case, 1.8e-7 of the largest field from the dense one at theta =
        0.05, 7e-6 at 0.1); "auto" (default since 0.116.0) the dense operator up to 2e7 pairs of points and
        boundary unknowns, the tree above."""
        if method not in ("auto", "dense", "tree"):
            raise ValueError(f"method is 'auto', 'dense' or 'tree', not {method!r}")
        X = np.ascontiguousarray(X, float).reshape(-1, 3)
        if method == "tree" or (method == "auto" and len(X) * (self.nb + self.nt) * len(self.images) > 2e7):
            return IronFieldTree(self, X, theta=theta).field(state)
        out = np.zeros_like(X)
        for i0 in range(0, len(X), chunk):
            out[i0 : i0 + chunk] = self.field_from(self.field_operator(X[i0 : i0 + chunk], dtype=np.float64), state)
        return out

    def potential_at(self, state, X):
        """The reduced potential phi (A) of the iron at points in the air."""
        X = np.ascontiguousarray(X, float).reshape(-1, 3)
        phiG, out = state.psi[self.bnodes] + state.u, np.zeros(len(X))
        for R, t_, sg in self.images:
            Vm, nm = np.ascontiguousarray(self.V @ R.T + t_), np.ascontiguousarray(self.n @ R.T)
            out += sg * (_double(X, Vm, nm, self.area, self.tnode, self.nb, DUNAVANT7) @ phiG - _single(X, Vm) @ state.q)
        return out

    def B_iron(self, state):
        """B (m, 3) in tesla per tetrahedron of the iron (in a magnet with its remanence)."""
        g = np.einsum("tij,ti->tj", self.gradN, state.psi[self.tet])
        B = self._BH(-g)[0] if self._general else -self._mu(np.linalg.norm(g, axis=1))[0][:, None] * g
        return B if self.Br is None else B + self.Br

    def magnetisation(self, state):
        """M = B / mu0 - H (m, 3) in A/m per tetrahedron: the iron's reaction in the air is the field of this
        magnetisation (in a magnet it includes the remanence)."""
        return self.B_iron(state) / MU0 - self.H_iron(state)

    def vector_potential_at(self, state, X, near=None, source=None):
        """A (n, 3) in T m of the iron's reaction at points X in the air (Coulomb gauge).

        source="boundary" (the default wherever it is built): the potential of the BOUNDARY ELEMENTS' field, the
        one ``field_at`` gives. In the air that field is -mu0 grad (D[phi] - S[q]), and each part is the field
        of currents that are known exactly from the state:

            D[phi], phi = psi + u linear on a boundary triangle: a magnetic shell of strength phi on Gamma,
                which is the surface current K = grad_s phi x n, constant per triangle (n out of the iron);
                on the closed surface the currents along the triangles' edges cancel. No solve.
            -S[q]: the field of the magnetic surface charge -q. It is the field of ANY magnetisation in the
                iron without divergence and with M . n = -q on Gamma. One that is constant per tetrahedron
                with a continuous normal component is M = grad w, w the Crouzeix-Raviart solution (one value
                per face) of int grad w . grad v = -int_Gamma q v: its rows ARE the continuity of M . n across
                the inner faces and M . n = -q on Gamma. A sparse symmetric system on the faces, factorised
                once (``_charge_setup``); its potential is that of tetrahedra with a uniform magnetisation,
                the same sum as for source="magnetisation", with the same ``near``.

        Its circulation round a loop is the flux of the boundary elements' field through it, to the accuracy
        with which THAT is evaluated: measured under a saturating block of 3456 tetrahedra with every
        tetrahedron taken exactly, 1.2e-7 of the flux 2 mm under it, and 0.4 mm under it 6e-8 against the field
        with each boundary triangle split in 16 (2.7e-6 against ``field_at`` as it is, and 1.7 % on 432
        tetrahedra, where the double layer's 7-point rule is off a fifth of an element from the surface);
        2e-4 with the default ``near`` (``tests/unit/test_em3d_iron_potential.py``). A body's charge must add up to zero (div B = 0);
        what the solve leaves (1e-11 of int |q| on those blocks) is taken off uniformly over the body's surface.
        Images: the mirrored and turned shells and tetrahedra, with phi(g x) = s phi(x) and M(g x) = s R M(x).
        Where Gamma ends on a mirror plane the shell's rim current cancels against the image's (s = +1: phi
        is the same on both sides) or vanishes (s = -1: phi = 0 there), and w takes the plane's condition (free,
        or zero on the faces in an odd plane). On a sector's cut faces w is tied as psi is, face to face.
        Magnets and several bodies need nothing of their own. NOT built for a sector whose two cut faces carry
        different triangles (the shell's rims would not cancel, and w would need a projection): there
        ``boundary_potential()`` is False, the default is source="magnetisation", and "boundary" is refused.

        source="magnetisation": the potential of M = B / mu0 - H per tetrahedron (0.122.51; the only one before the boundary source).
        Its circulation differs from the flux of ``field_at`` by the discretisation of the iron: +12.9 %
        with 432 tetrahedra, +3.8 % with 3456, +2.2 % with 11 664 on the blocks of the tests, because
        M = (mu_r - 1) H multiplies the iron's small, first-order H.

        A tetrahedron further from a point than ``near`` times its longest edge is the dipole of its moment at
        its centroid; a nearer one is taken exactly, as the surface current M x n on its four faces. near:
        None for ``self.A_near`` (4), 0 for dipoles everywhere, large for none."""
        X = np.ascontiguousarray(X, float).reshape(-1, 3)
        near = self.A_near if near is None else float(near)
        if source is None:
            source = "boundary" if self.boundary_potential() else "magnetisation"
        if source not in ("boundary", "magnetisation"):
            raise ValueError(f"source is 'boundary' or 'magnetisation', not {source!r}")
        if source == "magnetisation":
            return self._tets_A(self.magnetisation(state), X, near)
        if not self.boundary_potential():
            raise NotImplementedError("the boundary elements' vector potential is not built for a sector whose two cut faces do not carry the same "
                                      "triangles: source='magnetisation'")  # fmt: skip
        out = self._tets_A(self.charge_magnetisation(state.q), X, near)
        phiG = state.psi[self.bnodes] + state.u
        g = np.einsum("tjk,tj->tk", self._Gs, phiG[self.tnode])  # grad_s phi per boundary triangle
        for R, t_, sg in self.images:  # the image of the shell: phi(g x) = s phi(x), with the image of the outward normal
            out += _tri_A(X, np.ascontiguousarray(self.V @ R.T + t_), np.ascontiguousarray(sg * np.cross(g @ R.T, self.n @ R.T)))
        return out

    def _tets_A(self, M, X, near):
        """The vector potential at X of the magnetisation M (m, 3), uniform per tetrahedron, and of its images."""
        mom = M * self.vol[:, None]
        out = np.zeros_like(X)
        for R, t_, sg in self.images:  # the magnetisation of the image: M(g x) = s R M(x), as H
            P = self.p @ R.T + t_
            V = P[self.tet]  # (m, 4, 3)
            Mi = sg * (M @ R.T)
            edge = np.linalg.norm(V[:, self._TET_EDGES[:, 0]] - V[:, self._TET_EDGES[:, 1]], axis=2).max(axis=1)
            F = np.ascontiguousarray(V[:, self._TET_FACES])  # (m, 4, 3, 3): the face k is opposite the vertex k
            nrm = np.cross(F[:, :, 1] - F[:, :, 0], F[:, :, 2] - F[:, :, 0])
            nrm /= np.linalg.norm(nrm, axis=2)[:, :, None]
            nrm *= np.where(np.einsum("mkc,mkc->mk", nrm, V - F[:, :, 0]) > 0.0, -1.0, 1.0)[:, :, None]  # outwards: away from the opposite vertex
            out += _tet_A(X, np.ascontiguousarray(V.mean(axis=1)), np.ascontiguousarray(sg * (mom @ R.T)), F,
                          np.ascontiguousarray(np.cross(Mi[:, None, :], nrm)), (near * edge) ** 2)  # fmt: skip
        return out

    def _charge_setup(self):
        """What ``charge_magnetisation`` needs, geometry only, built at its first call: the faces of the
        tetrahedra, the Crouzeix-Raviart stiffness on them (the shape function of the face opposite the vertex k
        is 1 - 3 lambda_k) and its factorisation. Faces in an odd mirror plane are held at zero. On a sector's
        cut faces w has the parity of psi, w(g x) = s w(x): a face of b is the face of a it is the image of,
        times s, which makes M . n continuous from the sector into its image. That needs the same triangles on
        both cut faces; where they differ ``_charge`` is False and the boundary source is not offered. A piece
        of iron (tetrahedra joined through faces and ties) without a held face and without an odd tie has a
        free constant and is pinned at one face."""
        tet, scale = self.tet, float(np.ptp(self.p, axis=0).max())
        f = np.sort(np.concatenate([tet[:, self._TET_FACES[k]] for k in range(4)] + [self.tri]), axis=1)
        uniq, inv, cnt = np.unique(f, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        nf, m = len(uniq), len(tet)
        tf = np.ascontiguousarray(inv[: 4 * m].reshape(4, m).T)  # (m, 4): the face opposite each vertex
        gam = inv[4 * m :]  # the faces that are Gamma's triangles
        Ke = 9.0 * np.einsum("t,tik,tjk->tij", self.vol, self.gradN, self.gradN)
        K = sp.csr_matrix((Ke.ravel(), (np.repeat(tf, 4, axis=1).ravel(), np.tile(tf, (1, 4)).ravel())), shape=(nf, nf))
        outer = cnt == 1  # with Gamma's own rows appended its faces count 2, as the inner ones: 1 is a face in a plane or on a cut
        zero = np.zeros(nf, bool)
        for R, t_, sg in self.images[1:]:
            if sg < 0:
                fixed = np.linalg.norm(self.p @ R.T + t_ - self.p, axis=1) < 1e-9 * scale
                zero |= outer & fixed[uniq].all(axis=1)
        rep, sgn, slave = np.arange(nf), np.ones(nf), np.zeros(nf, bool)
        cand = np.nonzero(outer & ~zero)[0]
        cen = self.p[uniq[cand]].mean(axis=1)
        for tie in self.ties:
            if not np.all(np.isin(np.abs(np.asarray(tie["sP"])), [0.0, 1.0])):
                self._charge = False
                return
            on_a = cand[np.isin(uniq[cand], tie["master"]).all(axis=1)]
            d, j = cKDTree(cen).query(self.p[uniq[on_a]].mean(axis=1) @ tie["R"].T + tie["t"])
            ok = (d < 1e-9 * scale) & (cand[j] != on_a)
            fa, fb = on_a[ok], cand[j[ok]]
            if len(fa) != tie["triangles"][0] or len(fa) != tie["triangles"][1] or slave[fb].any() or slave[fa].any():
                self._charge = False
                return
            rep[fb], sgn[fb], slave[fb] = fa, tie["s"], True
        T = sp.csr_matrix((sgn, (np.arange(nf), rep)), shape=(nf, nf))
        Kt = (T.T @ K @ T).tocsr()
        ncomp, lab = connected_components(Kt, directed=False)
        floating = np.ones(ncomp, bool)
        floating[lab[zero]] = False
        floating[lab[slave]] = False  # a slave's own column is empty: a component by itself, no unknown
        floating[lab[rep[slave & (sgn < 0)]]] = False
        pin = zero | slave
        for k in np.nonzero(floating)[0]:
            pin[np.nonzero(lab == k)[0][0]] = True
        free = np.nonzero(~pin)[0]
        Kf = Kt[free][:, free].tocsc()
        self._charge = dict(tf=tf, gam=gam, nf=nf, free=free, lab=lab[gam], floating=floating, T=T, lu=factorize(Kf, lambda: splu(Kf), spd=True, cholmod=True))

    def boundary_potential(self):
        """Whether ``vector_potential_at`` has its boundary source: always, but for a sector whose two cut faces
        do not carry the same triangles."""
        if self._charge is None:
            self._charge_setup()
        return self._charge is not False

    def charge_magnetisation(self, q):
        """M (m, 3) in A/m per tetrahedron: a magnetisation without divergence, its normal component continuous
        from one tetrahedron to the next and M . n = -q on the boundary triangles, so that its field in the air
        is exactly that of the boundary elements' single layer, -mu0 grad (-S[q]) (``vector_potential_at``).
        It is not the iron's magnetisation (``magnetisation``), and means nothing inside the iron."""
        if not self.boundary_potential():
            raise NotImplementedError("not built for a sector whose two cut faces do not carry the same triangles")
        c = self._charge
        load = -np.asarray(q, float) * self.area
        for k in np.nonzero(c["floating"])[0]:  # a body without a face in an odd plane: its charge adds up to zero
            on = c["lab"] == k
            if on.any():
                load[on] -= load[on].sum() * self.area[on] / self.area[on].sum()
        rhs = np.zeros(c["nf"])
        rhs[c["gam"]] = load
        w = np.zeros(c["nf"])
        w[c["free"]] = c["lu"].solve((c["T"].T @ rhs)[c["free"]])
        w = c["T"] @ w
        return -3.0 * np.einsum("tk,tkc->tc", w[c["tf"]], self.gradN)

    _charge = None
    _TET_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    _TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    A_near = 4.0

    def H_iron(self, state):
        """H (m, 3) in A/m per tetrahedron."""
        return -np.einsum("tij,ti->tj", self.gradN, state.psi[self.tet])

    def info(self):
        return dict(tetrahedra=len(self.tet), nodes=self.nv, boundary_triangles=self.nt, boundary_nodes=self.nb, bodies=self.n_bodies,
                    images=len(self.images), held_nodes=len(self.held), cut_faces=[dict(master_nodes=tie["nodes"][0], slave_nodes=tie["nodes"][1],
                    master_triangles=tie["triangles"][0], slave_triangles=tie["triangles"][1], sign=tie["s"]) for tie in self.ties],
                    magnets=int(self.pm.sum()) if self.pm is not None else 0, curve=self.bh.info() if hasattr(self.bh, "info") else str(self.bh),
                    laws={str(r): getattr(law, "name", str(law)) for r, law in self.laws.items()},
                    setup_s=round(self.setup_s, 3), solves=self.stats["solves"], newton=self.stats["newton"])  # fmt: skip
