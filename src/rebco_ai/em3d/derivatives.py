"""The magnetic field and all its spatial derivatives to a chosen order (8 and beyond) at arbitrary points, for
every source of the 3D models: sheet currents, volume currents, the iron's boundary data, coils of segments.

    B(x) = mu0 / (4 pi) [ curl a(x) + grad s(x) ],
    a = sum_triangles c_T u_T + sum_tets c_t U_t + sum_segments I t w,     s = sum_triangles q_T u_T

with u, U, w the 1/r potentials of a triangle, a tetrahedron and a segment (``kernels.local3d``). That covers
    sheets      c = K, the sheet current density per triangle (A/m), with the model's images;
    volume      c = J per tetrahedron (A/m^2);
    iron        H = -grad phi, phi = (double layer of phi on Gamma) - (single layer of q). The gradient of a double
                layer with a continuous, piecewise linear density is the field of the sheet current
                K = grad phi x n, constant per triangle (the density is its stream function), so the iron is
                c = grad_Gamma phi x n and q = d phi / dn on its boundary triangles, with its images;
    coils       straight segments with their currents.

Away from the sources every component of a and s is harmonic. At each point the LOCAL EXPANSION of the four
potentials is computed, to degree order + 1 in regular solid harmonics (``kernels.solid``); B and its
derivatives to ``order`` follow from the coefficients exactly, with no differencing: the degree-n coefficients
of B ARE its n-th derivative tensor, 2 n + 1 independent numbers per component.

Exact path (``method="direct"``): every element and every point. An element is never a point at its centroid.
Within ``eta`` sizes (the longest edge) of a point its expansion is the exact one of ``kernels.local3d``
(closed forms and line integrals along its edges, to the tolerance at any distance); beyond, a point rule of
degree 5 or 7 on the element, with eta set from the tolerance and the order by the rule's measured error,
c C(n + m + 1, m + 1) eta^-(m+1) for degree n of the expansion and a rule of degree m: the distance at which a
fixed rule is good GROWS with the derivative order.

Points on or too near a source. On a sheet B jumps, and inside a conductor or the iron the potentials are not
harmonic: there is no expansion. Near an element the derivatives exist, but they are those of the DISCRETE
source: a current that is constant per triangle jumps at every mesh edge, and the n-th derivative of its
field grows like (jump) (n - 1)! / d^n at the distance d from the edge, which the smooth current it stands
for does not have. So an order k is given only where the point is at least ``guard[k]`` element sizes away
from every element; closer, that order and all higher ones are NaN, never a number. The result carries the mask,
the distance to the nearest element and that distance in element sizes (``FieldDerivatives``).

``tol`` is relative to each element's own contribution to each degree, so the error of an order k is below
tol times sum_elements |density| k! / d^(k+1): an absolute scale that the nearest elements dominate at high
order. Where the true derivative is much smaller than that scale (it cancels by symmetry), its relative error
is larger by that ratio, as for any sum.
"""

import warnings
from math import comb

import numba as nb
import numpy as np

from ..kernels import local3d, solid
from ..kernels.local3d import _FACES, _seg_dist2, _segment, _tet, _triangle
from ..kernels.solid import _irregular
from ..kernels.tet3d import tet_rule
from ..kernels.tri3d import DUNAVANT7

MU0 = 4e-7 * np.pi
__all__ = ["FieldDerivatives", "Sources", "coil_sources", "default_guard", "field_derivatives", "iron_field_derivatives", "iron_sources", "model_sources",
           "sheet_sources", "volume_sources"]  # fmt: skip

# Measured error constants of the point rules, relative, for degree n of the expansion at eta longest edges from
# the centroid: err = C_RULE C(n + m + 1, m + 1) eta^-(m+1) (docs/dev/profile_3d/field_derivatives_convergence.py;
# worst of random elements and directions, times 2.5).
C_TRI7, C_TET27, C_TET64 = 1.0e-3, 1.5e-4, 1.0e-4
ON_SOURCE = 1e-9  # a point closer to an element than this fraction of its size is on it


def default_guard(order):
    """The least distance, in element sizes (longest edge), at which the derivatives of order k = 0 ... order
    are given: 0 for the field itself (anywhere off the element), k sizes for order k. Measured on a sphere with
    the surface current of a uniform magnetisation, 720 to 11 520 triangles, against the dipole
    (docs/user/KNOWN_ISSUES.md): at k sizes the order k of the discrete source is within about 1 % of the smooth
    one's (0.1 to 0.5 % for k = 1, 0.6 to 3.5 % for k = 8); at half that distance 2 to 40 %."""
    return np.arange(order + 1, dtype=float)


class Sources:
    """What makes the field: triangles with a vector density c (A/m) and a scalar density q (A/m), tetrahedra
    with c (A/m^2), segments with a current (A), and a uniform field. ``+`` joins two sets. Densities may be
    complex (amplitudes of a steady sinusoidal state)."""

    def __init__(self):
        self.tri_v, self.tri_c, self.tri_q = np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0)
        self.tet_v, self.tet_c = np.zeros((0, 4, 3)), np.zeros((0, 3))
        self.seg_v, self.seg_i = np.zeros((0, 2, 3)), np.zeros(0)
        self.uniform = np.zeros(3)

    def add_triangles(self, v, c=None, q=None):
        v = np.asarray(v, float).reshape(-1, 3, 3)
        c = np.zeros((len(v), 3)) if c is None else np.asarray(c).reshape(len(v), 3)
        q = np.zeros(len(v)) if q is None else np.asarray(q).reshape(len(v))
        self.tri_v, self.tri_c, self.tri_q = np.concatenate([self.tri_v, v]), np.concatenate([self.tri_c, c]), np.concatenate([self.tri_q, q])
        return self

    def add_tets(self, v, c):
        v = np.array(v, float).reshape(-1, 4, 3)
        neg = np.linalg.det(v[:, 1:] - v[:, :1]) < 0
        v[neg] = v[neg][:, [0, 1, 3, 2]]
        self.tet_v, self.tet_c = np.concatenate([self.tet_v, v]), np.concatenate([self.tet_c, np.asarray(c).reshape(len(v), 3)])
        return self

    def add_segments(self, a, b, current):
        v = np.stack([np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)], axis=1)
        cur = np.broadcast_to(np.asarray(current), (len(v),))
        keep = np.linalg.norm(v[:, 1] - v[:, 0], axis=1) > 0.0
        self.seg_v, self.seg_i = np.concatenate([self.seg_v, v[keep]]), np.concatenate([self.seg_i, cur[keep]])
        return self

    def add_uniform(self, B):
        self.uniform = self.uniform + np.asarray(B)
        return self

    def __add__(self, o):
        out = Sources()
        out.add_triangles(self.tri_v, self.tri_c, self.tri_q).add_triangles(o.tri_v, o.tri_c, o.tri_q)
        out.add_tets(self.tet_v, self.tet_c).add_tets(o.tet_v, o.tet_c)
        out.add_segments(self.seg_v[:, 0], self.seg_v[:, 1], self.seg_i).add_segments(o.seg_v[:, 0], o.seg_v[:, 1], o.seg_i)
        return out.add_uniform(self.uniform).add_uniform(o.uniform)

    @property
    def is_complex(self):
        return any(np.iscomplexobj(a) for a in (self.tri_c, self.tri_q, self.tet_c, self.seg_i, self.uniform))

    def info(self):
        return dict(triangles=len(self.tri_v), tetrahedra=len(self.tet_v), segments=len(self.seg_v), uniform_T=np.asarray(self.uniform).tolist())


def sheet_sources(mesh, K, images=None):
    """The sheet currents K (Ne, 3) in A/m on a ``TriMesh`` with the model's images (an ``operators.Images`` or
    the list it is made from): every image as a copy of the triangles with the image of the current."""
    from .operators import Images

    img = images if isinstance(images, Images) else Images(images)
    v, K, out = mesh.p[mesh.t], np.asarray(K), Sources()
    for m in range(img.n):
        out.add_triangles(v @ img.R[m].T + img.t[m], K @ img.T[m].T)
    return out


def volume_sources(mesh, J):
    """The currents J (Nt, 3) in A/m^2, constant per tetrahedron, of a ``TetMesh``."""
    return Sources().add_tets(mesh.p[mesh.t], J)


def coil_sources(coil, current=1.0):
    """A ``kernels.segments.Coil`` at the given current."""
    return Sources().add_segments(coil.S0, coil.S1, coil.I * current)


def iron_sources(iron, state):
    """The reaction of an ``Iron3D`` in the air for an ``IronState``: per boundary triangle the equivalent sheet
    current grad_Gamma phi x n (phi = psi + u on the boundary nodes, linear per triangle) and the single-layer
    density q, with the iron's images (phi and q with the image's sign, the geometry mapped)."""
    V, n = iron.V, iron.n
    phi = (state.psi[iron.bnodes] + state.u)[iron.tnode]  # (nt, 3)
    # the gradient of the linear function on the triangle: sum_k phi_k grad lambda_k, grad lambda_k = n x e_k / (2 A)
    e = np.stack([V[:, 2] - V[:, 1], V[:, 0] - V[:, 2], V[:, 1] - V[:, 0]], axis=1)
    two_a = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1)
    g = np.einsum("tk,tkc->tc", phi, np.cross(n[:, None, :], e)) / two_a[:, None]
    K = np.cross(g, n)
    out = Sources()
    for R, t, s in iron.images:
        out.add_triangles(V @ R.T + t, s * np.linalg.det(R) * (K @ R.T), s * state.q)
    return out


# ------------------------------------------------------------------------------------------------ distances
@nb.njit(cache=True)
def _tri_dist2(px, py, pz, v):
    """Squared distance of a point from a triangle v (3, 3) (C. Ericson, Real-Time Collision Detection, 5.1.5)."""
    abx, aby, abz = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
    acx, acy, acz = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
    apx, apy, apz = px - v[0, 0], py - v[0, 1], pz - v[0, 2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz
    bpx, bpy, bpz = px - v[1, 0], py - v[1, 1], pz - v[1, 2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        w = d1 / (d1 - d3)
        qx, qy, qz = apx - w * abx, apy - w * aby, apz - w * abz
        return qx * qx + qy * qy + qz * qz
    cpx, cpy, cpz = px - v[2, 0], py - v[2, 1], pz - v[2, 2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        qx, qy, qz = apx - w * acx, apy - w * acy, apz - w * acz
        return qx * qx + qy * qy + qz * qz
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        qx, qy, qz = bpx - w * (v[2, 0] - v[1, 0]), bpy - w * (v[2, 1] - v[1, 1]), bpz - w * (v[2, 2] - v[1, 2])
        return qx * qx + qy * qy + qz * qz
    nx, ny, nz = aby * acz - abz * acy, abz * acx - abx * acz, abx * acy - aby * acx
    h = apx * nx + apy * ny + apz * nz
    return h * h / (nx * nx + ny * ny + nz * nz)


@nb.njit(cache=True)
def _tet_dist2(px, py, pz, v):
    """Squared distance of a point from a positively oriented tetrahedron v (4, 3); 0 inside."""
    f = np.empty((3, 3))
    inside = True
    best = np.inf
    for k in range(4):
        for a in range(3):
            for c in range(3):
                f[a, c] = v[_FACES[k, a], c]
        nx = (f[1, 1] - f[0, 1]) * (f[2, 2] - f[0, 2]) - (f[1, 2] - f[0, 2]) * (f[2, 1] - f[0, 1])
        ny = (f[1, 2] - f[0, 2]) * (f[2, 0] - f[0, 0]) - (f[1, 0] - f[0, 0]) * (f[2, 2] - f[0, 2])
        nz = (f[1, 0] - f[0, 0]) * (f[2, 1] - f[0, 1]) - (f[1, 1] - f[0, 1]) * (f[2, 0] - f[0, 0])
        if (px - f[0, 0]) * nx + (py - f[0, 1]) * ny + (pz - f[0, 2]) * nz > 0.0:
            inside = False
        best = min(best, _tri_dist2(px, py, pz, f))
    return 0.0 if inside else best


# -------------------------------------------------------------------------------------------- the direct sum
@nb.njit(parallel=True, cache=True)
def _direct(X, P, tri_v, tri_cen, tri_h, tri_w, eta_tri, tet_v, tet_cen, tet_h, tet_w, eta64, eta27, B64, W64, B27, W27, seg_v, seg_i,
            gx3, gw3, go3, rho3, gx4, gw4, go4, rho4, gx1, gw1, go1, rho1, L, dmin, ratio, nev):  # fmt: skip
    """L[i, c, :] = the local expansion (to degree P) about X[i] of channel c: a_x, a_y, a_z, s. dmin: distance
    to the nearest element; ratio: the least distance in sizes of the element (0: on an element, which is then
    left out); nev: kernel evaluations."""
    nc = (P + 1) * (P + 2) // 2
    nt = len(X)
    Q7 = DUNAVANT7
    for i in nb.prange(nt):
        x0 = X[i]
        acc = np.zeros((4, nc), np.complex128)
        tmp = np.empty(nc, np.complex128)
        U = np.empty(nc, np.complex128)
        wk = np.empty((22, nc), np.complex128)
        y = np.empty(3)
        dm = np.inf
        rt = np.inf
        count = 0
        for j in range(len(tri_v)):
            v = tri_v[j]
            h = tri_h[j]
            dc = np.sqrt((x0[0] - tri_cen[j, 0]) ** 2 + (x0[1] - tri_cen[j, 1]) ** 2 + (x0[2] - tri_cen[j, 2]) ** 2)
            far = dc >= eta_tri * h
            if (not far) or dc - h < dm:
                d = np.sqrt(_tri_dist2(x0[0], x0[1], x0[2], v))
                dm = min(dm, d)
                rt = min(rt, d / h)
                if d <= ON_SOURCE * h:
                    rt = 0.0
                    continue
            else:
                rt = min(rt, dc / h - 1.0)
            if far:
                area = 0.5 * np.sqrt(
                    ((v[1, 1] - v[0, 1]) * (v[2, 2] - v[0, 2]) - (v[1, 2] - v[0, 2]) * (v[2, 1] - v[0, 1])) ** 2
                    + ((v[1, 2] - v[0, 2]) * (v[2, 0] - v[0, 0]) - (v[1, 0] - v[0, 0]) * (v[2, 2] - v[0, 2])) ** 2
                    + ((v[1, 0] - v[0, 0]) * (v[2, 1] - v[0, 1]) - (v[1, 1] - v[0, 1]) * (v[2, 0] - v[0, 0])) ** 2
                )
                U[:] = 0.0
                for q in range(7):
                    for c in range(3):
                        y[c] = Q7[q, 0] * v[0, c] + Q7[q, 1] * v[1, c] + Q7[q, 2] * v[2, c] - x0[c]
                    _irregular(y[0], y[1], y[2], P, tmp)
                    wq = Q7[q, 3] * area
                    for k in range(nc):
                        U[k] += wq * tmp[k]
                count += 7
            else:
                count += _triangle(x0, v, P, gx3, gw3, go3, rho3, U, wk)
            for c in range(4):
                w = tri_w[j, c]
                if w != 0.0:
                    for k in range(nc):
                        acc[c, k] += w * U[k]
        for j in range(len(tet_v)):
            v = tet_v[j]
            h = tet_h[j]
            dc = np.sqrt((x0[0] - tet_cen[j, 0]) ** 2 + (x0[1] - tet_cen[j, 1]) ** 2 + (x0[2] - tet_cen[j, 2]) ** 2)
            far = dc >= eta64 * h
            if (not far) or dc - h < dm:
                d = np.sqrt(_tet_dist2(x0[0], x0[1], x0[2], v))
                dm = min(dm, d)
                rt = min(rt, d / h)
                if d <= ON_SOURCE * h:
                    rt = 0.0
                    continue
            else:
                rt = min(rt, dc / h - 1.0)
            if far:
                vol = (
                    (v[1, 0] - v[0, 0]) * ((v[2, 1] - v[0, 1]) * (v[3, 2] - v[0, 2]) - (v[2, 2] - v[0, 2]) * (v[3, 1] - v[0, 1]))
                    + (v[1, 1] - v[0, 1]) * ((v[2, 2] - v[0, 2]) * (v[3, 0] - v[0, 0]) - (v[2, 0] - v[0, 0]) * (v[3, 2] - v[0, 2]))
                    + (v[1, 2] - v[0, 2]) * ((v[2, 0] - v[0, 0]) * (v[3, 1] - v[0, 1]) - (v[2, 1] - v[0, 1]) * (v[3, 0] - v[0, 0]))
                ) / 6.0
                Bq, Wq = (B27, W27) if dc >= eta27 * h else (B64, W64)
                U[:] = 0.0
                for q in range(len(Wq)):
                    for c in range(3):
                        y[c] = Bq[q, 0] * v[0, c] + Bq[q, 1] * v[1, c] + Bq[q, 2] * v[2, c] + Bq[q, 3] * v[3, c] - x0[c]
                    _irregular(y[0], y[1], y[2], P, tmp)
                    wq = Wq[q] * vol
                    for k in range(nc):
                        U[k] += wq * tmp[k]
                count += len(Wq)
            else:
                count += _tet(x0, v, P, gx4, gw4, go4, rho4, U, wk)
            for c in range(3):
                w = tet_w[j, c]
                if w != 0.0:
                    for k in range(nc):
                        acc[c, k] += w * U[k]
        for j in range(len(seg_v)):
            a, b = seg_v[j, 0], seg_v[j, 1]
            ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            Ls = np.sqrt(ex * ex + ey * ey + ez * ez)
            d = np.sqrt(_seg_dist2(x0[0], x0[1], x0[2], a[0], a[1], a[2], b[0], b[1], b[2]))
            dm = min(dm, d)
            if d <= ON_SOURCE * Ls:
                rt = 0.0
                continue
            U[:] = 0.0
            count += _segment(x0, a, b, P, gx1, gw1, go1, rho1, U, tmp)
            w0, w1, w2 = seg_i[j] * ex / Ls, seg_i[j] * ey / Ls, seg_i[j] * ez / Ls
            for k in range(nc):
                acc[0, k] += w0 * U[k]
                acc[1, k] += w1 * U[k]
                acc[2, k] += w2 * U[k]
        L[i] = acc
        dmin[i] = dm
        ratio[i] = rt
        nev[i] = count


def _eta(c_rule, m, P, tol):
    """The distance, in sizes, from which a point rule of degree m with the error constant c_rule is good to
    tol for every degree of the expansion up to P."""
    return (c_rule * comb(P + m + 1, m + 1) / tol) ** (1.0 / (m + 1))


def _channels(src, X, P, tol):
    """The local expansions (n, 4, ncx(P)) of a_x, a_y, a_z, s for real densities, and the distances."""
    X = np.ascontiguousarray(X, float)
    tri_v = np.ascontiguousarray(src.tri_v)
    tri_h = np.max(np.linalg.norm(tri_v - np.roll(tri_v, 1, axis=1), axis=2), axis=1) if len(tri_v) else np.zeros(0)
    tet_v = np.ascontiguousarray(src.tet_v)
    tet_h = np.max([np.linalg.norm(tet_v[:, a] - tet_v[:, b], axis=1) for a in range(4) for b in range(a)], axis=0) if len(tet_v) else np.zeros(0)
    B64, W64 = tet_rule(4)
    B27, W27 = tet_rule(3)
    eta_tri = _eta(C_TRI7, 5, P, tol)
    eta27 = _eta(C_TET27, 5, P, tol)
    eta64 = min(_eta(C_TET64, 7, P, tol), eta27)
    n = len(X)
    L = np.zeros((n, 4, solid.ncx(P)), np.complex128)
    dmin, ratio, nev = np.full(n, np.inf), np.full(n, np.inf), np.zeros(n, np.int64)
    _direct(X, P, tri_v, np.ascontiguousarray(tri_v.mean(axis=1)), tri_h, np.ascontiguousarray(np.column_stack([src.tri_c.real, src.tri_q.real]).astype(float)),
            eta_tri, tet_v, np.ascontiguousarray(tet_v.mean(axis=1)), tet_h, np.ascontiguousarray(src.tet_c.real.astype(float)), eta64, eta27,
            np.ascontiguousarray(B64), W64, np.ascontiguousarray(B27), W27, np.ascontiguousarray(src.seg_v), np.ascontiguousarray(src.seg_i.real.astype(float)),
            *local3d.gauss_plan(P - 1, tol, 1), *local3d.gauss_plan(max(P - 2, 0), tol, 2), *local3d.gauss_plan(P, tol, 0), L, dmin, ratio, nev)  # fmt: skip
    return L, dmin, ratio, dict(eta_triangle=float(eta_tri), eta_tet=[float(eta64), float(eta27)], kernel_evaluations=int(nev.sum()))


def _imag(src):
    out = Sources()
    out.tri_v, out.tri_c, out.tri_q = src.tri_v, np.imag(src.tri_c), np.imag(src.tri_q)
    out.tet_v, out.tet_c, out.seg_v, out.seg_i = src.tet_v, np.imag(src.tet_c), src.seg_v, np.imag(src.seg_i)
    return out


def field_derivatives(sources, X, order=8, tol=1e-8, guard=None, method="direct"):
    """B and its derivatives to ``order`` at the points X (n, 3) for a ``Sources``: a ``FieldDerivatives``.

    tol: relative to each element's own contribution to each order (module text); 1e-11 is the floor of the
    closed forms. guard: the least distance, in element sizes, for each order 0 ... order (default
    ``default_guard``: k), or one number g for g k; an order closer than that is NaN, and so are the higher
    ones. A point on an element is NaN in every order."""
    if method != "direct":
        raise ValueError(f"method must be 'direct', not {method!r}")
    if order < 0:
        raise ValueError("order must be 0 or more")
    X = np.ascontiguousarray(np.asarray(X, float).reshape(-1, 3))
    g = default_guard(order) if guard is None else (float(guard) * np.arange(order + 1) if np.ndim(guard) == 0 else np.asarray(guard, float))
    if len(g) != order + 1:
        raise ValueError(f"guard needs {order + 1} values, one per order")
    g = np.maximum.accumulate(g)
    P = order + 1
    L, dmin, ratio, info = _channels(sources, X, P, tol)
    if sources.is_complex:
        Li, _, _, info_i = _channels(_imag(sources), X, P, tol)
        info["kernel_evaluations"] += info_i["kernel_evaluations"]
    coef = _field_coefficients(L)
    if sources.is_complex:
        coef = coef + 1j * _field_coefficients(Li)
    coef[:, :, 0] += np.asarray(sources.uniform)[None, :]
    valid = (ratio[:, None] >= g[None, :]) & (ratio[:, None] > 0.0)
    for k in range(order + 1):
        coef[~valid[:, k], :, k * k : (k + 1) ** 2] = np.nan
    info.update(sources.info(), order=order, tol=tol, method=method, guard=g.tolist(), points=len(X), refused=[int((~valid[:, k]).sum()) for k in range(order + 1)],
                on_a_source=int((ratio <= 0.0).sum()))  # fmt: skip
    res = FieldDerivatives(X, order, coef, valid, dmin, ratio, info)
    if info["refused"][-1]:
        warnings.warn(res.refusal_text(), stacklevel=2)
    return res


def _field_coefficients(L):
    """The real coefficients (n, 3, P^2) of B from the complex ones of the four potentials (n, 4, ncx(P))."""
    A = np.moveaxis(L[:, :3], 1, 0)
    return MU0 / (4.0 * np.pi) * np.moveaxis(solid.to_real(solid.curl(A) + solid.grad(L[:, 3])), 0, 1)


class FieldDerivatives:
    """B and its derivatives at points.

    x (n, 3)             the points
    coef (n, 3, (order + 1)^2)   per component of B the coefficients of its local expansion,
                         B_a(x + h) = sum_k coef[:, a, k] b_k(h) + O(h^(order + 1)),  b = ``solid.real_basis``;
                         entries n^2 ... (n + 1)^2 - 1 are the order-n derivatives (2 n + 1 numbers)
    valid (n, order + 1) False where an order is refused (NaN): too near an element, or on one
    dmin (n,)            distance to the nearest element (m)
    near (n,)            the least distance to an element in units of that element's longest edge
    info                 what was computed, with the numbers of refused points per order
    """

    def __init__(self, x, order, coef, valid, dmin, near, info):
        self.x, self.order, self.coef, self.valid, self.dmin, self.near, self.info = x, order, coef, valid, dmin, near, info

    @property
    def B(self):
        """The field itself, (n, 3) in tesla."""
        return self.coef[:, :, 0].copy()

    @property
    def indices(self):
        """The exponents (a, b, c) of the Cartesian derivatives in ``cartesian()``, (N, 3)."""
        return solid.multi_indices(self.order)

    def cartesian(self):
        """Every Cartesian derivative, (n, 3, N): [:, a, j] = d^(i+k+l) B_a / dx^i dy^k dz^l for
        (i, k, l) = indices[j]. T / m^order."""
        return self._map(lambda c: solid.cartesian(solid.from_real(c), self.order))

    def derivative(self, i, j=0, k=0):
        """d^(i+j+k) B / dx^i dy^j dz^k, (n, 3)."""
        if i + j + k > self.order:
            raise ValueError(f"order {i + j + k} was not computed (order = {self.order})")
        al = self.indices
        return self.cartesian()[:, :, int(np.nonzero((al == (i, j, k)).all(axis=1))[0][0])]

    def tensor(self, k):
        """The full derivative tensor of order k: (n, 3, 3, ..., 3) with k derivative axes after the component,
        [p, a, i1, ..., ik] = d^k B_a / dx_i1 ... dx_ik (symmetric in i1 ... ik). 3^(k + 1) numbers per point."""
        if k > self.order:
            raise ValueError(f"order {k} was not computed (order = {self.order})")
        D, al = self.cartesian(), self.indices
        pos = {tuple(a): j for j, a in enumerate(al)}
        idx = np.zeros((3,) * k, np.int64)
        for I in np.ndindex(*idx.shape):
            idx[I] = pos[tuple(int(np.sum(np.array(I) == c)) for c in range(3))]
        return D[:, :, idx]

    def gradient(self):
        """dB_a / dx_j, (n, 3, 3)."""
        return self.tensor(1)

    def taylor(self, h, order=None):
        """The expansion evaluated at x + h (h (n, 3) or (3,)): B there up to the truncation, (n, 3)."""
        order = self.order if order is None else order
        b = solid.real_basis(np.broadcast_to(np.asarray(h, float), self.x.shape), order)
        return np.einsum("nak,nk->na", self.coef[:, :, : (order + 1) ** 2], b)

    def residuals(self):
        """How well the returned tensors obey Maxwell's equations in free space, per order: a dict of arrays
        (order,) with the largest |div|, |curl| and |Laplacian| over the valid points, each relative to the largest
        derivative of that order at the point. All three are round-off for a field computed here; ``laplace`` is
        zero by construction of the coefficients, ``div`` and ``curl`` are not."""
        D, al = self.cartesian(), self.indices
        pos = {tuple(a): j for j, a in enumerate(al)}
        e = np.eye(3, dtype=int)
        out = dict(div=np.zeros(self.order), curl=np.zeros(self.order), laplace=np.zeros(max(self.order - 1, 0)))
        for k in range(1, self.order + 1):
            ok = self.valid[:, k]
            if not ok.any():
                continue
            sc = np.abs(D[ok][:, :, al.sum(axis=1) == k]).max(axis=(1, 2)) + 1e-300
            low = [a for a in al if a.sum() == k - 1]
            dv = np.stack([sum(D[ok, c, pos[tuple(a + e[c])]] for c in range(3)) for a in low], axis=1)
            cu = np.stack([D[ok, (c + 2) % 3, pos[tuple(a + e[(c + 1) % 3])]] - D[ok, (c + 1) % 3, pos[tuple(a + e[(c + 2) % 3])]] for a in low for c in range(3)], axis=1)
            out["div"][k - 1] = np.abs(dv / sc[:, None]).max()
            out["curl"][k - 1] = np.abs(cu / sc[:, None]).max()
            if k >= 2:
                lw = [a for a in al if a.sum() == k - 2]
                lp = np.stack([sum(D[ok, b, pos[tuple(a + 2 * e[c])]] for c in range(3)) for a in lw for b in range(3)], axis=1)
                out["laplace"][k - 2] = np.abs(lp / sc[:, None]).max()
        return out

    def scale(self, k):
        """n! style size of order k for judging a tolerance: the largest |derivative| of that order, (n,)."""
        D, al = self.cartesian(), self.indices
        return np.abs(D[:, :, al.sum(axis=1) == k]).max(axis=(1, 2))

    def refusal_text(self):
        r, n = self.info["refused"], len(self.x)
        first = next((k for k, c in enumerate(r) if c), None)
        if first is None:
            return "no point was refused"
        parts = ", ".join(f"order {k}: {c}" for k, c in enumerate(r) if c)
        return (f"field derivatives: of {n} points, refused (NaN) because too near a source element for the order ({parts}); "
                f"{self.info['on_a_source']} on an element. Least distance {np.nanmin(self.dmin):.3g} m, {np.nanmin(self.near):.3g} element sizes; "
                f"an order k needs {self.info['guard'][1] if self.order else 0:g} k sizes by default (guard=).")  # fmt: skip

    def _map(self, f):
        c = self.coef
        if np.iscomplexobj(c):
            return np.stack([f(c[:, a].real) + 1j * f(c[:, a].imag) for a in range(3)], axis=1)
        return np.stack([f(c[:, a]) for a in range(3)], axis=1)

    def report(self, rep, title="Field and its derivatives at points"):
        """What was computed, and which points were refused, into a run report (``rebco_ai.report.RunReport``)."""
        rep.add_solver_settings({title: dict(self.info, least_distance_m=float(np.min(self.dmin)), least_distance_in_element_sizes=float(np.min(self.near)))})
        if self.info["refused"][-1]:
            rep.note("WARNING. " + self.refusal_text())


def model_sources(model, x, B=None, source_currents=None, iron_state=None):
    """Everything that makes the field of a ``Model3D`` in the state x: the sheet currents with the model's
    images, the volume conductor's currents, the iron's reaction for ``iron_state`` (a record's ``iron``), the
    coils at ``source_currents`` and the uniform field B. A source that is a table has no derivatives and is an
    error unless its current is zero."""
    src = sheet_sources(model.mesh, model.K(x), model.images)
    if model.vol is not None:
        if model.images.n > 1:
            raise NotImplementedError("the field of the volume's currents with images is not implemented")
        src = src + volume_sources(model.vol, model.volume_current(x))
    if iron_state is not None:
        src = src + iron_sources(model.iron, iron_state)
    if source_currents is not None:
        for s_, cur in zip(model.sources, np.asarray(source_currents), strict=True):
            if cur == 0.0:
                continue
            if not hasattr(s_, "S0"):
                raise TypeError(f"the source {getattr(s_, 'name', s_)!r} is not a coil of segments: its field's derivatives are not available")
            src = src + coil_sources(s_, cur)
    return src if B is None else src.add_uniform(B)


def iron_field_derivatives(iron, state, X, order=8, tol=1e-8, **kw):
    """B of the iron's reaction and its derivatives at points X in the air: ``field_derivatives`` of
    ``iron_sources``. Points inside the iron are not detected (the boundary is all this sees): only those within
    the guard of its surface are refused."""
    return field_derivatives(iron_sources(iron, state), X, order=order, tol=tol, **kw)
