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

The tolerance. A sum can only be controlled relative to the sum of its terms in absolute value: every element
is good to a working tolerance of its own contribution to each degree, so the error of an order is below that
tolerance times S = sum_elements |density| x (its coefficients of that order). A derivative is often much smaller
than S: the contributions cancel, the more the higher the order and the finer the mesh (on 1e5 triangles the 7th
derivative was a 60th of S in the median and a 3e6th at worst). ``tol`` is therefore relative to the largest
derivative of each order at the point (``relative_to="value"``): a first pass measures S / |derivative|, the
points that need it are evaluated again with the working tolerance tightened by that ratio, and the result says
what was reached (``error_bound``). ``relative_to="sum"`` is the one-pass statement.

Many points and many elements: ``method="tree"`` (``em3d.fieldtree``), the same sum with the far elements taken
together as multipoles. Another far field (an MLFMM for point sources): ``far=``.
"""

import time
import warnings
from functools import cache
from math import comb

import numba as nb
import numpy as np

from ..kernels import local3d, solid
from ..kernels.local3d import (
    MAX_DEPTH,
    ON_SOURCE,
    _add_abs,
    _band,
    _element_segment,
    _element_tet,
    _element_triangle,
    _seg_dist2,
    _tet_dist2,
    _tri_dist2,
)
from ..kernels.solid import _irregular, _regular
from ..kernels.tet3d import tet_rule
from ..kernels.tri3d import DUNAVANT7

MU0 = 4e-7 * np.pi
__all__ = ["FieldDerivatives", "KeptTree", "Sources", "axisymmetric_sources", "coil_sources", "default_guard", "field_derivatives", "iron_field_derivatives", "iron_sources", "model_sources",
           "point_sources", "point_sum", "sheet_sources", "volume_sources"]  # fmt: skip

# Measured error constants of the point rules, relative, for degree n of the expansion at eta longest edges from
# the centroid: err = C_RULE C(n + m + 1, m + 1) eta^-(m+1) (docs/dev/profile_3d/field_derivatives_convergence.py;
# worst of random elements and directions, times 2.5).
C_TRI7, C_TET27, C_TET64 = 1.0e-3, 1.5e-4, 1.0e-4
SEG_RULE = 3  # the rule of ``local3d.GAUSS_POINTS`` (4 points) that stands for a segment as point sources


def default_guard(order):
    """The least distance, in element sizes (longest edge), at which the derivatives of order k = 0 ... order
    are given: 0 for the field itself (anywhere off the element), k sizes for order k. Measured on a sphere with
    the surface current of a uniform magnetisation, 720 to 11 520 triangles, against the dipole
    (docs/user/KNOWN_ISSUES.md): at k sizes the order k of the discrete source is within about 1 % of the smooth
    one's (0.1 to 0.5 % for k = 1, 0.6 to 3.5 % for k = 8); at half that distance 2 to 40 %."""
    return np.arange(order + 1, dtype=float)


class Sources:
    """What makes the field: triangles with a vector density c (A/m) and a scalar density q (A/m), tetrahedra
    with c (A/m^2), segments with a current (A), bands about an axis with an azimuthal current (``add_bands``), and
    a uniform field. ``+`` joins two sets. Densities may be
    complex (amplitudes of a steady sinusoidal state)."""

    def __init__(self):
        self.tri_v, self.tri_c, self.tri_q = np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0)
        self.tet_v, self.tet_c = np.zeros((0, 4, 3)), np.zeros((0, 3))
        self.seg_v, self.seg_i = np.zeros((0, 2, 3)), np.zeros(0)
        self.band_g, self.band_f, self.band_w = np.zeros((0, 4)), np.zeros((0, 12)), np.zeros((0, 4))
        self.tri_gd, self.tet_gd, self.band_gd = np.zeros(0), np.zeros(0), np.zeros(0)  # 1: the element is a piece of a mesh (guarded), 0: not
        self.uniform = np.zeros(3)

    def add_triangles(self, v, c=None, q=None, guard=True):
        """Triangles v (n, 3, 3) with a vector density c (n, 3) and a scalar density q (n,). guard (one flag, or one
        per triangle): False where the triangle is a source in its own right, not a piece of a mesh standing for a
        smooth density, so that its edges are physical and no order is refused near them (``field_derivatives``)."""
        v = np.asarray(v, float).reshape(-1, 3, 3)
        c = np.zeros((len(v), 3)) if c is None else np.asarray(c).reshape(len(v), 3)
        q = np.zeros(len(v)) if q is None else np.asarray(q).reshape(len(v))
        self.tri_v, self.tri_c, self.tri_q = np.concatenate([self.tri_v, v]), np.concatenate([self.tri_c, c]), np.concatenate([self.tri_q, q])
        self.tri_gd = np.concatenate([self.tri_gd, _flags(guard, len(v))])
        return self

    def add_tets(self, v, c, guard=True):
        """Tetrahedra v (n, 4, 3) with a current density c (n, 3); guard as for ``add_triangles``."""
        v = np.array(v, float).reshape(-1, 4, 3)
        neg = np.linalg.det(v[:, 1:] - v[:, :1]) < 0
        v[neg] = v[neg][:, [0, 1, 3, 2]]
        self.tet_v, self.tet_c = np.concatenate([self.tet_v, v]), np.concatenate([self.tet_c, np.asarray(c).reshape(len(v), 3)])
        self.tet_gd = np.concatenate([self.tet_gd, _flags(guard, len(v))])
        return self

    def add_segments(self, a, b, current):
        v = np.stack([np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)], axis=1)
        cur = np.broadcast_to(np.asarray(current), (len(v),))
        keep = np.linalg.norm(v[:, 1] - v[:, 0], axis=1) > 0.0
        self.seg_v, self.seg_i = np.concatenate([self.seg_v, v[keep]]), np.concatenate([self.seg_i, cur[keep]])
        return self

    def add_bands(self, zr1, zr2, K=None, charge=None, rings=None, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), guard=True):
        """Bodies of revolution: the bands that the segments zr1 -> zr2 ((n, 2): z along the axis, r from it) of a
        meridian plane sweep about ``axis`` through ``origin`` (any line in space: a solenoid that is tilted or
        off-centre is the same source). K: an azimuthal sheet current density per band (A/m, positive round the
        axis by the right hand), the conical band of an axisymmetric model. charge, rings: what the iron's boundary
        data need (``axisymmetric_sources``): a charge per band that is uniform per unit of azimuth and of length
        along the segment (A), and a charge per unit of azimuth on the circles through its two ends ((n, 2), A m).
        guard (one flag, or one per band): False for a band that is a whole conductor with a uniform current (a turn
        of tape in a winding given turn by turn), True (default) for a band that is one element of a sheet's mesh.
        Near an unguarded band no order is refused for being near it (it is not a discretisation); just above its
        surface the high orders are still reported as not reached where they cannot be had (DECISIONS D35, D41)."""
        z1, z2 = np.asarray(zr1, float).reshape(-1, 2), np.asarray(zr2, float).reshape(-1, 2)
        n = len(z1)
        if np.any(z1[:, 1] < 0.0) or np.any(z2[:, 1] < 0.0):
            raise ValueError("bands: the radius (second column) must not be negative")
        e1, e2, e3 = local3d.axis_frame(axis)
        frame = np.tile(np.concatenate([np.asarray(origin, float), e1, e2, e3]), (n, 1))
        zero = np.zeros(n)
        rg = np.zeros((n, 2)) if rings is None else np.asarray(rings).reshape(n, 2)
        w = np.column_stack([zero if K is None else np.broadcast_to(np.asarray(K), (n,)), zero if charge is None else np.broadcast_to(np.asarray(charge), (n,)), rg])
        keep = np.linalg.norm(z2 - z1, axis=1) > 0.0
        self.band_g = np.concatenate([self.band_g, np.column_stack([z1, z2])[keep]])
        self.band_f, self.band_w = np.concatenate([self.band_f, frame[keep]]), np.concatenate([self.band_w, w[keep]])
        self.band_gd = np.concatenate([self.band_gd, _flags(guard, n)[keep]])
        return self

    def add_uniform(self, B):
        self.uniform = self.uniform + np.asarray(B)
        return self

    def __add__(self, o):
        out = Sources()
        out.add_triangles(self.tri_v, self.tri_c, self.tri_q, self.tri_gd).add_triangles(o.tri_v, o.tri_c, o.tri_q, o.tri_gd)
        out.add_tets(self.tet_v, self.tet_c, self.tet_gd).add_tets(o.tet_v, o.tet_c, o.tet_gd)
        out.add_segments(self.seg_v[:, 0], self.seg_v[:, 1], self.seg_i).add_segments(o.seg_v[:, 0], o.seg_v[:, 1], o.seg_i)
        out.band_g, out.band_f, out.band_w = np.concatenate([self.band_g, o.band_g]), np.concatenate([self.band_f, o.band_f]), np.concatenate([self.band_w, o.band_w])
        out.band_gd = np.concatenate([self.band_gd, o.band_gd])
        return out.add_uniform(self.uniform).add_uniform(o.uniform)

    @property
    def is_complex(self):
        return any(np.iscomplexobj(a) for a in (self.tri_c, self.tri_q, self.tet_c, self.seg_i, self.band_w, self.uniform))

    def info(self):
        unguarded = int((self.tri_gd == 0).sum() + (self.tet_gd == 0).sum() + (self.band_gd == 0).sum())
        return dict(triangles=len(self.tri_v), tetrahedra=len(self.tet_v), segments=len(self.seg_v), bands=len(self.band_g), unguarded_elements=unguarded,
                    uniform_T=np.asarray(self.uniform).tolist())  # fmt: skip


def _flags(guard, n):
    """1.0 / 0.0 per element from one flag or one per element."""
    return np.broadcast_to(np.asarray(guard, bool), (n,)).astype(float).copy()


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


def axisymmetric_sources(model, x, iron_state=None, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)):
    """An axisymmetric ``em2d.Model2D`` in the state x as sources in space: its sheets as bands about ``axis``
    through ``origin`` (the model's first coordinate along the axis, the second the radius) with the sheet
    current K = dg/ds, and its mirror images about z = 0. A sheet of ONE element is a whole conductor with a uniform
    current (a turn of tape), not a mesh: it is not guarded (``add_bands``, DECISIONS D41). With ``iron_state`` also the iron's reaction: the
    representation psi_r = sum_f [q_f S_f - sum_k psi_k D_fk] of ``em2d.iron`` is, edge by edge, the band with the
    azimuthal current q_f / mu0 (the single layer has the sheets' own kernel) and, for the double layer of a psi
    that is linear along the edge, a charge -sigma psi' / mu0 per unit of azimuth and length with -sigma psi_1 / mu0
    and +sigma psi_2 / mu0 on the circles through its ends (sigma = +1 if the normal is the tangent turned by a
    quarter towards (-t_r, t_z)); the end terms of neighbouring edges cancel where psi is continuous. Checked
    edge by edge against the iron's own kernels (tests/unit/test_em2d_derivatives.py)."""
    from ..kernels import ring

    out = Sources()
    K = model.Dx @ x
    E = model.E
    alone = np.bincount(model.esheet, minlength=int(model.esheet.max()) + 1)[model.esheet] == 1  # a sheet of one element: a whole conductor
    for sz, sg in ring.axi_terms(model.images):
        out.add_bands(np.column_stack([sz * E[:, 0], E[:, 1]]), np.column_stack([sz * E[:, 2], E[:, 3]]), K=sg * K, origin=origin, axis=axis, guard=~alone)
    if iron_state is not None:
        fe = model.iron
        m = fe.mesh
        e1, e2 = m.iface[:, 0], m.iface[:, 1]
        psi = np.asarray(iron_state["A"])[fe.gnodes]
        p1, p2, q = psi[fe.gidx[e1]], psi[fe.gidx[e2]], np.asarray(iron_state["q"])
        for Mi, sg in fe._maps:
            f1, f2, nn = m.p[e1] @ Mi.T, m.p[e2] @ Mi.T, m.n @ Mi.T
            t = f2 - f1
            Ln = np.linalg.norm(t, axis=1)
            t = t / Ln[:, None]
            sigma = np.sign(-nn[:, 0] * t[:, 1] + nn[:, 1] * t[:, 0])
            out.add_bands(f1, f2, K=sg * q / MU0, charge=-sg * sigma * (p2 - p1) / Ln / MU0, rings=np.column_stack([-sg * sigma * p1, sg * sigma * p2]) / MU0,
                          origin=origin, axis=axis)  # fmt: skip
    return out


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


# ------------------------------------------------------------------- segments alone, the field itself: closed form
# The closed form of the field of straight segments (``kernels.segments``) is taken for order 0 of sources that are
# segments only, at every size: measured up to 30 000 points on 640 000 segments (1.9e10 pairs) the tree is 2.5 to
# 60 times slower at order 0 (0.122.63, PERFORMANCE), its cost a point growing with the segments as the closed
# form's does. A size from which the tree wins was looked for and not found.


# Triangles and tetrahedra (sheets, the iron's boundary, volume conductors): "auto" takes the tree from this many
# points AND this many of them. Measured (0.122.64, ALGORITHMS): a sphere's surface with points outside and a
# tube's with points in the bore, 3600 to 230 400 triangles, orders 0, 4 and 8. The tree wins from 200 to 1000
# points upwards, by 1.6 to 10 times, and loses below (its setup: 4 to 5 times slower at 100 points).
TREE_POINTS, TREE_ELEMENTS = 500, 2000


@nb.njit(parallel=True, cache=True)
def _segments_field(X, seg_v, seg_i):
    """B / (mu0 / 4 pi) at X of the segments, by the closed form; the sum of the segments' contributions in
    absolute value; the distance to the nearest segment; and 0 where the point is on a segment (that segment is
    then left out), inf elsewhere: what ``_direct`` gives for its order 0."""
    n = len(X)
    B, sabs, dmin, ratio = np.zeros((n, 3)), np.zeros(n), np.full(n, np.inf), np.full(n, np.inf)
    for i in nb.prange(n):
        x, y, z = X[i, 0], X[i, 1], X[i, 2]
        bx = 0.0
        by = 0.0
        bz = 0.0
        sa = 0.0
        dm = np.inf
        rt = np.inf
        for j in range(len(seg_v)):
            ax, ay, az = seg_v[j, 0, 0], seg_v[j, 0, 1], seg_v[j, 0, 2]
            lx, ly, lz = seg_v[j, 1, 0] - ax, seg_v[j, 1, 1] - ay, seg_v[j, 1, 2] - az
            r1x, r1y, r1z = x - ax, y - ay, z - az
            r2x, r2y, r2z = r1x - lx, r1y - ly, r1z - lz
            L2 = lx * lx + ly * ly + lz * lz
            u = (r1x * lx + r1y * ly + r1z * lz) / L2
            u = min(max(u, 0.0), 1.0)
            d = np.sqrt((r1x - u * lx) ** 2 + (r1y - u * ly) ** 2 + (r1z - u * lz) ** 2)
            dm = min(dm, d)
            if d <= ON_SOURCE * np.sqrt(L2):
                rt = 0.0
                continue
            R1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
            R2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
            g = seg_i[j] * (R1 + R2) / (R1 * R2 * (R1 * R2 + r1x * r2x + r1y * r2y + r1z * r2z))
            cx, cy, cz = ly * r1z - lz * r1y, lz * r1x - lx * r1z, lx * r1y - ly * r1x
            bx += g * cx
            by += g * cy
            bz += g * cz
            sa += abs(g) * np.sqrt(cx * cx + cy * cy + cz * cz)
        B[i, 0], B[i, 1], B[i, 2] = bx, by, bz
        sabs[i], dmin[i], ratio[i] = sa, dm, rt
    return B, sabs, dmin, ratio


def _closed_form(sources, X, t0, tol, relative_to, g):
    """``field_derivatives`` at order 0 for segments alone."""
    sv = np.ascontiguousarray(sources.seg_v)
    B, sabs, dmin, ratio = _segments_field(X, sv, np.ascontiguousarray(np.real(sources.seg_i).astype(float)))
    if sources.is_complex:
        Bi, si, _, _ = _segments_field(X, sv, np.ascontiguousarray(np.imag(sources.seg_i).astype(float)))
        B, sabs = B + 1j * Bi, sabs + si
    c = MU0 / (4.0 * np.pi)
    coef = (c * B + np.asarray(sources.uniform)[None, :])[:, :, None]
    sabs = c * sabs[:, None]
    valid = (ratio[:, None] >= g[None, :]) & (ratio[:, None] > 0.0)
    coef[~valid[:, 0]] = np.nan
    size = np.abs(c * B).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):  # exact but for round-off, which the cancellation multiplies
        bound = np.where(valid[:, 0], np.where(size > 0.0, 4.0 * np.finfo(float).eps * sabs[:, 0] / size, np.inf), np.nan)[:, None]
    info = dict(kernel_evaluations=len(X) * len(sv), passes=1, point_evaluations=len(X))
    info.update(sources.info(), order=0, tol=tol, relative_to=relative_to, method="closed", guard=g.tolist(), points=len(X), refused=[int((~valid[:, 0]).sum())],
                on_a_source=int((ratio <= 0.0).sum()), tolerance_not_reached=[int((valid[:, 0] & ~(bound[:, 0] <= tol)).sum())] if relative_to == "value" else None,
                seconds=round(time.time() - t0, 3))  # fmt: skip
    res = FieldDerivatives(X, 0, coef, valid, dmin, ratio, info, sabs, bound)
    if info["refused"][-1]:
        warnings.warn(res.refusal_text(), stacklevel=3)
    return res


# -------------------------------------------------------------------------------------------- the direct sum
@nb.njit(parallel=True, cache=True)
def _direct(X, P, mode, tri_v, tri_cen, tri_h, tri_gh, tri_w, eta_tri, tet_v, tet_cen, tet_h, tet_gh, tet_w, eta64, eta27, B64, W64, B27, W27, seg_v, seg_i,
            gx3, gw3, go3, rho3, gx4, gw4, go4, rho4, gx1, gw1, go1, rho1, L, sabs, dmin, ratio, nev):  # fmt: skip
    """L[i, c, :] = the local expansion (to degree P) about X[i] of channel c: a_x, a_y, a_z, s. sabs[i, j]: the
    sum over the elements of |density| times the size of their degree-j coefficients. dmin: distance
    to the nearest element; ratio: the least distance in sizes of the element (0: on an element, which is then
    left out); nev: kernel evaluations. mode 0: every element. mode 1: only the correction of the elements near
    the point, exact minus the point rule of ``point_sources`` (for a far field of point sources, ``far=``)."""
    nc = (P + 1) * (P + 2) // 2
    for i in nb.prange(len(X)):
        x0 = X[i]
        acc = np.zeros((4, nc), np.complex128)
        tmp = np.empty(nc, np.complex128)
        U = np.empty(nc, np.complex128)
        U2 = np.empty(nc, np.complex128)
        wk = np.empty((22, nc), np.complex128)
        sa = np.zeros(P + 1)
        dm = np.inf
        rt = np.inf
        count = 0
        for j in range(len(tri_v)):
            v = tri_v[j]
            h = tri_h[j]
            dc = np.sqrt((x0[0] - tri_cen[j, 0]) ** 2 + (x0[1] - tri_cen[j, 1]) ** 2 + (x0[2] - tri_cen[j, 2]) ** 2)
            far = dc >= eta_tri * h
            if dc - h < dm or dc - h < rt * h:  # it can be the nearest, in metres or in its own sizes
                d = np.sqrt(_tri_dist2(x0[0], x0[1], x0[2], v))
                dm = min(dm, d)
                if d <= ON_SOURCE * h:
                    rt = 0.0
                elif tri_gh[j] > 0.0:
                    rt = min(rt, d / tri_gh[j])
            if mode == 1 and far:
                continue
            cnt = _element_triangle(x0, v, tri_cen[j], h, P, eta_tri, gx3, gw3, go3, rho3, U, wk, tmp)
            if cnt < 0:
                continue
            if mode == 1:
                cnt += _element_triangle(x0, v, tri_cen[j], h, P, 0.0, gx3, gw3, go3, rho3, U2, wk, tmp)
                for k in range(nc):
                    U[k] -= U2[k]
            count += cnt
            wa = 0.0
            for c in range(4):
                w = tri_w[j, c]
                wa += abs(w)
                if w != 0.0:
                    for k in range(nc):
                        acc[c, k] += w * U[k]
            _add_abs(U, P, wa, sa)
        for j in range(len(tet_v)):
            v = tet_v[j]
            h = tet_h[j]
            dc = np.sqrt((x0[0] - tet_cen[j, 0]) ** 2 + (x0[1] - tet_cen[j, 1]) ** 2 + (x0[2] - tet_cen[j, 2]) ** 2)
            far = dc >= (eta27 if mode == 1 else eta64) * h
            if dc - h < dm or dc - h < rt * h:
                d = np.sqrt(_tet_dist2(x0[0], x0[1], x0[2], v))
                dm = min(dm, d)
                if d <= ON_SOURCE * h:
                    rt = 0.0
                elif tet_gh[j] > 0.0:
                    rt = min(rt, d / tet_gh[j])
            if mode == 1 and far:
                continue
            cnt = _element_tet(x0, v, tet_cen[j], h, P, eta64, eta27, B64, W64, B27, W27, gx4, gw4, go4, rho4, U, wk, tmp)
            if cnt < 0:
                continue
            if mode == 1:
                cnt += _element_tet(x0, v, tet_cen[j], h, P, 0.0, 0.0, B64, W64, B27, W27, gx4, gw4, go4, rho4, U2, wk, tmp)
                for k in range(nc):
                    U[k] -= U2[k]
            count += cnt
            wa = 0.0
            for c in range(3):
                w = tet_w[j, c]
                wa += abs(w)
                if w != 0.0:
                    for k in range(nc):
                        acc[c, k] += w * U[k]
            _add_abs(U, P, wa, sa)
        for j in range(len(seg_v)):
            a, b = seg_v[j, 0], seg_v[j, 1]
            ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            Ls = np.sqrt(ex * ex + ey * ey + ez * ez)
            d = np.sqrt(_seg_dist2(x0[0], x0[1], x0[2], a[0], a[1], a[2], b[0], b[1], b[2]))
            dm = min(dm, d)
            if d <= ON_SOURCE * Ls:
                rt = 0.0
                continue
            if mode == 1:
                if d / (0.5 * Ls) + np.sqrt((d / (0.5 * Ls)) ** 2 + 1.0) >= rho1[SEG_RULE]:
                    continue
                cnt = _element_segment(x0, a, b, P, gx1, gw1, go1, rho1, U, tmp)
                U2[:] = 0.0
                for g in range(go1[SEG_RULE], go1[SEG_RULE + 1]):
                    u = 0.5 * (gx1[g] + 1.0)
                    _irregular(a[0] + u * ex - x0[0], a[1] + u * ey - x0[1], a[2] + u * ez - x0[2], P, tmp)
                    for k in range(nc):
                        U2[k] += 0.5 * gw1[g] * Ls * tmp[k]
                for k in range(nc):
                    U[k] -= U2[k]
            else:
                cnt = _element_segment(x0, a, b, P, gx1, gw1, go1, rho1, U, tmp)
            count += cnt
            w0, w1, w2 = seg_i[j] * ex / Ls, seg_i[j] * ey / Ls, seg_i[j] * ez / Ls
            for k in range(nc):
                acc[0, k] += w0 * U[k]
                acc[1, k] += w1 * U[k]
                acc[2, k] += w2 * U[k]
            _add_abs(U, P, abs(seg_i[j]), sa)
        L[i] = acc
        sabs[i] = sa
        dmin[i] = dm
        ratio[i] = rt
        nev[i] = count


@nb.njit(parallel=True, cache=True)
def _bands(X, P, band_g, band_f, band_w, band_gd, band_ax, taken, gx, gw, goff, rho, dmax, mt0, clog, L, sabs, dmin, ratio, nev):
    """ADDS the bands' part to L and sabs, and takes their distances into dmin and ratio (the distance of a point
    from a band is that from its segment in the meridian plane; its size is the segment's length). A band whose
    axis band_ax[j] is ``taken`` for the point (``_Evaluator._expansions``) gives its distance only."""
    nc = (P + 1) * (P + 2) // 2
    for i in nb.prange(len(X)):
        x0 = X[i]
        acc = np.zeros((4, nc), np.complex128)
        Wc = np.empty((3, nc), np.complex128)
        Wq = np.empty(nc, np.complex128)
        Wn = np.empty((2, nc), np.complex128)
        wk = np.empty((4, nc), np.complex128)
        sab = np.empty(P + 1)
        sa = np.zeros(P + 1)
        dm = dmin[i]
        rt = ratio[i]
        count = 0
        for j in range(len(band_g)):
            z1, r1, z2, r2 = band_g[j, 0], band_g[j, 1], band_g[j, 2], band_g[j, 3]
            org, e1, e2, e3 = band_f[j, 0:3], band_f[j, 3:6], band_f[j, 6:9], band_f[j, 9:12]
            vx, vy, vz = x0[0] - org[0], x0[1] - org[1], x0[2] - org[2]
            zt = vx * e3[0] + vy * e3[1] + vz * e3[2]
            xt = vx * e1[0] + vy * e1[1] + vz * e1[2]
            yt = vx * e2[0] + vy * e2[1] + vz * e2[2]
            d = np.sqrt(_seg_dist2(zt, np.sqrt(xt * xt + yt * yt), 0.0, z1, r1, 0.0, z2, r2, 0.0))
            h = np.sqrt((z2 - z1) ** 2 + (r2 - r1) ** 2)
            dm = min(dm, d)
            if d <= ON_SOURCE * h:
                rt = 0.0
                continue
            if band_gd[j] > 0.0:
                rt = min(rt, d / h)
            if taken[i, band_ax[j]]:
                continue
            K, q, g1, g2 = band_w[j, 0], band_w[j, 1], band_w[j, 2], band_w[j, 3]
            count += _band(x0, org, e1, e2, e3, z1, r1, z2, r2, P, gx, gw, goff, rho, dmax, mt0, clog, g1 != 0.0 or g2 != 0.0, Wc, Wq, Wn, wk, sab)
            for k in range(nc):
                acc[0, k] += K * Wc[0, k]
                acc[1, k] += K * Wc[1, k]
                acc[2, k] += K * Wc[2, k]
                acc[3, k] += q * Wq[k] + g1 * Wn[0, k] + g2 * Wn[1, k]
            if sab[0] < 0.0:  # far enough for the trapezoid rule: the band's own contributions
                for c in range(3):
                    _add_abs(Wc[c], P, abs(K), sa)
                _add_abs(Wq, P, abs(q), sa)
            else:  # close: the terms round the axis in absolute value, not their sum (``_band``)
                wa = abs(K) * max(r1, r2) + abs(q)
                for k in range(P + 1):
                    sa[k] += wa * sab[k]
        for c in range(4):
            for k in range(nc):
                L[i, c, k] += acc[c, k]
        for k in range(P + 1):
            sabs[i, k] += sa[k]
        dmin[i] = dm
        ratio[i] = rt
        nev[i] += count


@nb.njit(cache=True, inline="always")
def _ring_series(z0, a, wI, wg, N, T, G, Ga):
    """Adds to G[0 .. N] the Taylor coefficients in t of 2 pi (wI a^2 - wg zeta) (a^2 + zeta^2)^(-3/2) at
    zeta = z0 + t (a ring of radius a with the current wI and the charge wg per unit of azimuth, on its axis),
    and to Ga the same with every term in absolute value."""
    r2 = a * a + z0 * z0
    ir = 1.0 / np.sqrt(r2)
    x = -z0 * ir
    T[0] = 0.0  # T[n + 1]: the coefficient of t^n of (a^2 + zeta^2)^(-3/2)
    c0 = ir * ir * ir
    T[1] = c0
    if N >= 1:
        T[2] = 3.0 * x * c0 * ir
    for n in range(2, N + 1):
        # n C_n = 2 x (n + 1/2) C_(n-1) - (n + 1) C_(n-2), with a factor 1 / rho0 per degree
        T[n + 1] = (2.0 * x * (n + 0.5) * T[n] * ir - (n + 1.0) * T[n - 1] * ir * ir) / n
    cI, cg = 2.0 * np.pi * wI * a * a, 2.0 * np.pi * wg
    for n in range(N + 1):
        G[n] += cI * T[n + 1] - cg * (z0 * T[n + 1] + T[n])
        Ga[n] += abs(cI * T[n + 1]) + abs(cg) * (abs(z0 * T[n + 1]) + abs(T[n]))
    return 1


@nb.njit(cache=True)
def _band_series(zt, z1, r1, z2, r2, K, q, g1, g2, N, gx, gw, goff, rho, T, G, Ga, s0, s1):
    """Adds a band's part to the series on the axis at zt (``_ring_series``): Gauss rings along its segment, the
    segment halved while the axis point is too near for a rule (``rho``: what each rule needs at degree N), and
    the two end circles with their charges g1, g2. Returns the number of rings."""
    nrule = len(rho)
    Lb = np.sqrt((z2 - z1) ** 2 + (r2 - r1) ** 2)
    count = 0
    if K != 0.0 or q != 0.0:
        s0[0], s1[0] = 0.0, 1.0
        sp = 1
        while sp > 0:
            sp -= 1
            u0, u1 = s0[sp], s1[sp]
            half = 0.5 * (u1 - u0) * Lb
            dd = np.sqrt(_seg_dist2(zt, 0.0, 0.0, z1 + u0 * (z2 - z1), r1 + u0 * (r2 - r1), 0.0, z1 + u1 * (z2 - z1), r1 + u1 * (r2 - r1), 0.0)) / half
            rh = dd + np.sqrt(dd * dd + 1.0)
            kr = -1
            for qq in range(nrule):
                if rh >= rho[qq]:
                    kr = qq
                    break
            if kr < 0:
                if sp < 60:
                    um = 0.5 * (u0 + u1)
                    s0[sp], s1[sp] = u0, um
                    s0[sp + 1], s1[sp + 1] = um, u1
                    sp += 2
                    continue
                kr = nrule - 1
            uc, uh = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
            for g in range(goff[kr], goff[kr + 1]):
                u = uc + gx[g] * uh
                aa = r1 + u * (r2 - r1)
                if aa > 0.0:
                    count += _ring_series(zt - (z1 + u * (z2 - z1)), aa, K * gw[g] * half, q * gw[g] * half, N, T, G, Ga)
    if g1 != 0.0 and r1 > 0.0:
        count += _ring_series(zt - z1, r1, 0.0, g1, N, T, G, Ga)
    if g2 != 0.0 and r2 > 0.0:
        count += _ring_series(zt - z2, r2, 0.0, g2, N, T, G, Ga)
    return count


AXIS_DEGREE = 200  # the highest degree of the expansion about an axis point
AXIS_SPAN = 0.1  # points share an axis centre over this fraction of its distance from the nearest ring
AXIS_REACH = 0.9  # an axis centre is tried to this fraction of its distance (the tolerance decides; about 0.7 is reached)


@nb.njit(parallel=True, cache=True)
def _axis_centres(cz, j0, j1, band_g, band_w, gx, gw, goff, rho, cD, G, Ga, nev):
    """The bands j0 ... j1 - 1 of one axis as ONE series about each point cz of the axis, lengths in units of
    cD[c] (set: the distance of the axis point from the nearest ring).

    On the axis d s / d z = G(z) = 2 pi sum_rings [I a^2 - g zeta] (a^2 + zeta^2)^(-3/2) (I: the ring's current, g
    its charge per unit of azimuth, zeta = z - z_ring), with Taylor coefficients G[c, n] about the centre from the
    Gegenbauer recurrence, (a^2 + (zeta0 + t)^2)^(-3/2) = rho0^-3 sum_n C_n^(3/2)(-zeta0 / rho0) (t / rho0)^n; a
    band is a Gauss rule of rings along its segment, by the Bernstein plan for the degree (``_band_series``).
    Ga: the same with every term in absolute value."""
    NM = AXIS_DEGREE
    for c in nb.prange(len(cz)):
        D = np.inf
        for j in range(j0, j1):
            D = min(D, np.sqrt(_seg_dist2(cz[c], 0.0, 0.0, band_g[j, 0], band_g[j, 1], 0.0, band_g[j, 2], band_g[j, 3], 0.0)))
        cD[c] = D
        if not (D > 0.0 and D < np.inf):
            cD[c] = 0.0
            continue
        T = np.empty(NM + 2)
        s0 = np.empty(66)
        s1 = np.empty(66)
        count = 0
        for j in range(j0, j1):
            count += _band_series(0.0, (band_g[j, 0] - cz[c]) / D, band_g[j, 1] / D, (band_g[j, 2] - cz[c]) / D, band_g[j, 3] / D, band_w[j, 0] * D * D, band_w[j, 1] * D,
                                  band_w[j, 2], band_w[j, 3], NM, gx, gw, goff, rho, T, G[c], Ga[c], s0, s1)  # fmt: skip
        nev[c] = count


@nb.njit(parallel=True, cache=True)
def _axis_points(pz, pr, pphi, pcl, P, tol, cz, cD, G, Ga, binom, Ls, sab, took):
    """The axis centres' series shifted to their points, in the axis' frame (the scalar channel: B = mu0 / 4 pi
    grad s): Ls[i], sab[i, k], took[i].

    An axisymmetric harmonic function is its values on the axis continued: s(c + h) = sum_n (G_(n-1) / n) |h|^n
    P_n(h^ . e3), which in the solid harmonics of the axis' frame has the order 0 only, L^c_n^0 = (G_(n-1) / n) n!.
    The shift to the point at t = (r, 0, z - z_c) is exact, L_k^l = (-1)^l sum_(n >= k) L^c_n^0 Y_(n-k)^l(t), and
    what is left out beyond n = k + p is bounded by sum_(j > p) C(k + j, k) (|t| / D)^j relative to degree k: p from
    tol, and the centre is used where k + p stays within AXIS_DEGREE. The factorials are taken together (j! Y_j^l by
    its own recurrence, n! / (n - k)! as a product), so that degree 200 neither overflows nor underflows; the
    azimuth of the point is a phase."""
    NM = AXIS_DEGREE
    for i in nb.prange(len(pz)):
        c = pcl[i]
        if c < 0:
            continue
        D = cD[c]
        if not D > 0.0:
            continue
        tx, tz = pr[i] / D, (pz[i] - cz[c]) / D
        r2 = tx * tx + tz * tz
        th = np.sqrt(r2)
        p = -1
        thn = th
        for pp in range(NM - P + 1):
            r = th * (pp + 1 + P) / (pp + 1)
            if th == 0.0 or (r < 1.0 and binom[pp + 1 + P, P] * thn / (1.0 - r) <= tol):
                p = pp
                break
            thn *= th
        if p < 0:
            continue
        N = P + p
        Yh = np.zeros((N + 1, P + 1))  # j! Y_j^mu(t)
        Yh[0, 0] = 1.0
        for j in range(1, N + 1):
            for mu in range(min(j, P) + 1):
                if mu == j:
                    Yh[j, mu] = 0.5 * tx * Yh[j - 1, j - 1]
                elif mu == j - 1:
                    Yh[j, mu] = j * tz * Yh[j - 1, mu]
                else:
                    Yh[j, mu] = ((2 * j - 1) * j * tz * Yh[j - 1, mu] - j * (j - 1) * r2 * Yh[j - 2, mu]) / (j * j - mu * mu)
        g, ga = G[c], Ga[c]
        sc = 1.0 / D
        fk = 1.0
        for k in range(1, P + 1):
            b = k * (k + 1) // 2
            sc /= D
            fk *= k
            mx = 0.0
            for ll in range(k + 1):
                s, sa = 0.0, 0.0
                ff = fk  # n! / (n - k)!
                for n in range(k, N + 1):
                    if n - k >= ll:
                        s += g[n - 1] / n * ff * Yh[n - k, ll]
                        sa += ga[n - 1] / n * ff * abs(Yh[n - k, ll])
                    ff *= (n + 1.0) / (n + 1.0 - k)
                s *= sc if ll % 2 == 0 else -sc
                Ls[i, b + ll] = s * complex(np.cos(ll * pphi[i]), np.sin(ll * pphi[i]))
                mx = max(mx, sa * sc)  # the size of the terms: the rings' and the shift's, in absolute value
            sab[i, k] = mx
        took[i] = True


def _plan_axis(z, Da, ok):
    """Centres on the axis for the points ``ok``, along z: a centre serves the points over AXIS_SPAN of the first
    one's distance Da. Returns the centres' z and each point's centre (-1)."""
    cl = np.full(len(z), -1, np.int64)
    cz = []
    zend = -np.inf
    for i in np.argsort(z, kind="stable"):
        if not ok[i]:
            continue
        if z[i] > zend:
            zend = z[i] + AXIS_SPAN * Da[i]
            cz.append(z[i] + 0.5 * AXIS_SPAN * Da[i])
        cl[i] = len(cz) - 1
    return np.asarray(cz, float), cl


CLUSTER_DEGREE = 48  # the highest degree of the expansion about the centre of a cluster of points
CLUSTER_MIN_POINTS = 6  # fewer points than this are not worth a centre (one costs about as much as 4 points)
CLUSTER_GROWTH = 1.2  # an error of the degree below is taken into a degree with this factor over the centre's radius (measured 0.9 to 1.16)
SEED_FLOOR = 1e-14  # no tolerance of the seeds' quadrature below this
SEED_TRAPEZOID_MAX = 640  # more points than this round a band: Gauss panels refined towards the centre's azimuth


@nb.njit(cache=True, inline="always")
def _irregular01(x, y, z, N, t0, t1):
    """t0[n] = T_n^0 (real) and t1[n] = T_n^1 for n <= N: the two lowest orders of ``_irregular`` by themselves."""
    ir2 = 1.0 / (x * x + y * y + z * z)
    zr = z * ir2
    t0[0] = np.sqrt(ir2)
    t1[0] = 0.0
    if N >= 1:
        t0[1] = zr * t0[0]
        t1[1] = complex(x, y) * ir2 * t0[0]
    for n in range(2, N + 1):
        t0[n] = (2 * n - 1) * zr * t0[n - 1] - (n - 1) * (n - 1) * ir2 * t0[n - 2]
        t1[n] = (2 * n - 1) * zr * t1[n - 1] - ((n - 1) * (n - 1) - 1) * ir2 * t1[n - 2]


@nb.njit(cache=True)
def _band_seeds(rc, zc, z1, r1, z2, r2, K, q, g1, g2, N, gx, gw, goff, rho, dmax, mt0, clog, b0, b1, a0, a1, t0, t1):
    """One band's part of the two SEEDS per degree of the scalar potential s (B = mu0 / 4 pi grad s) about the
    point (rc, 0, zc) of the band's own frame (set, not added):

        b0[n] = s_n^0 = int int [K r (cos phi Re T_n^1 + sin phi Im T_n^1) + q T_n^0] dphi ds   (+ the end circles)
        b1[n] = s_n^1 = int int [-K r cos phi T_n^0 + q Re T_n^1] dphi ds

    (from a = K int int r phi^ T: s_n^0 = [curl a]_z = Re (a_y)_n^1 - Im (a_x)_n^1 and s_n^1 = [curl a]_x =
    -(a_y)_n^0 one degree down). The quadrature is that of ``local3d._band``, for the degree N: the trapezoid rule
    round the axis or Gauss panels towards the centre's azimuth, Gauss along the generator; the integrand is even
    in phi, so half the circle is taken. a0, a1: the sizes of the terms (the band's own with the trapezoid rule,
    every node's with the panels, as in ``_band``). Returns the kernel evaluations."""
    for n in range(N + 1):
        b0[n] = 0.0
        b1[n] = 0.0
        a0[n] = 0.0
        a1[n] = 0.0
    dz, dr = z2 - z1, r2 - r1
    L2 = dz * dz + dr * dr
    Lb = np.sqrt(L2)
    u = ((zc - z1) * dz + (rc - r1) * dr) / L2 if L2 > 0.0 else 0.0
    u = min(1.0, max(0.0, u))
    zn, rn = z1 + u * dz, r1 + u * dr
    d2 = (zc - zn) ** 2 + (rc - rn) ** 2
    beta = np.arccosh(1.0 + d2 / (2.0 * rn * rc)) if rn * rc > 0.0 else 1e30
    xb = clog + N * beta
    for _ in range(4):
        xb = clog + N * beta + (N + 0.5) * np.log(np.e * max(xb, N + 0.5) / (N + 0.5))
    mt = mt0 + xb / beta
    trap = mt <= SEED_TRAPEZOID_MAX
    M = int(np.ceil(mt)) if trap else 0
    nrule = len(rho)
    q0 = np.empty(MAX_DEPTH + 6)
    q1 = np.empty(MAX_DEPTH + 6)
    dep = np.empty(MAX_DEPTH + 6, np.int64)
    s0 = np.empty(MAX_DEPTH + 2)
    s1 = np.empty(MAX_DEPTH + 2)
    sd = np.empty(MAX_DEPTH + 2, np.int64)
    sp = 0
    if not trap:
        q0[0], q1[0], dep[0] = 0.0, 0.5 * np.pi, 0
        q0[1], q1[1], dep[1] = 0.5 * np.pi, np.pi, 0
        sp = 2
    lines = (K != 0.0 or q != 0.0) and Lb > 0.0
    count = 0
    g = 0
    n_ang, k_rule, pc, ph = 0, 0, 0.0, 0.0
    done = False
    while not done:
        if trap:
            n_ang = M // 2 + 1
            done = True
        else:
            sp -= 1
            p0, p1, d = q0[sp], q1[sp], dep[sp]
            ph = 0.5 * (p1 - p0)
            pc = 0.5 * (p0 + p1)
            rb = np.sqrt(p0 * p0 + beta * beta) / ph
            rh = rb + np.sqrt(rb * rb + 1.0)
            k_rule = -1
            for qq in range(nrule):
                if rh >= rho[qq] and ph <= dmax[qq]:
                    k_rule = qq
                    break
            if k_rule < 0:
                if d < MAX_DEPTH:
                    q0[sp], q1[sp], dep[sp] = p0, pc, d + 1
                    q0[sp + 1], q1[sp + 1], dep[sp + 1] = pc, p1, d + 1
                    sp += 2
                    continue
                k_rule = nrule - 1
            n_ang = goff[k_rule + 1] - goff[k_rule]
            done = sp == 0
        for g in range(n_ang):
            if trap:
                psi = 2.0 * np.pi * g / M
                wq = 2.0 * np.pi / M if (g == 0 or 2 * g == M) else 4.0 * np.pi / M
            else:
                psi = pc + gx[goff[k_rule] + g] * ph
                wq = 2.0 * gw[goff[k_rule] + g] * ph
            cp, sn = np.cos(psi), np.sin(psi)
            if lines:
                s0[0], s1[0], sd[0] = 0.0, 1.0, 0
                tp = 1
                while tp > 0:
                    tp -= 1
                    u0, u1, dd = s0[tp], s1[tp], sd[tp]
                    ra, rb2 = r1 + u0 * dr, r1 + u1 * dr
                    half = 0.5 * (u1 - u0) * Lb
                    rr = np.sqrt(_seg_dist2(rc, 0.0, zc, ra * cp, ra * sn, z1 + u0 * dz, rb2 * cp, rb2 * sn, z1 + u1 * dz)) / half
                    rh = rr + np.sqrt(rr * rr + 1.0)
                    kr = -1
                    for qq in range(nrule):
                        if rh >= rho[qq]:
                            kr = qq
                            break
                    if kr < 0:
                        if dd < MAX_DEPTH:
                            um = 0.5 * (u0 + u1)
                            s0[tp], s1[tp], sd[tp] = u0, um, dd + 1
                            s0[tp + 1], s1[tp + 1], sd[tp + 1] = um, u1, dd + 1
                            tp += 2
                            continue
                        kr = nrule - 1
                    uc, uh = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
                    for gg in range(goff[kr], goff[kr + 1]):
                        uu = uc + gx[gg] * uh
                        ry = r1 + uu * dr
                        _irregular01(ry * cp - rc, ry * sn, z1 + uu * dz - zc, N, t0, t1)
                        w = wq * gw[gg] * half
                        f, wqq = w * K * ry, w * q
                        for n in range(N + 1):
                            v0 = f * (cp * t1[n].real + sn * t1[n].imag) + wqq * t0[n]
                            v1 = -f * cp * t0[n] + wqq * t1[n].real
                            b0[n] += v0
                            b1[n] += v1
                            if not trap:
                                a0[n] += abs(v0)
                                a1[n] += abs(v1)
                    count += goff[kr + 1] - goff[kr]
            for e in range(2):
                ge, re, ze = (g1, r1, z1) if e == 0 else (g2, r2, z2)
                if ge != 0.0 and re > 0.0:
                    _irregular01(re * cp - rc, re * sn, ze - zc, N, t0, t1)
                    for n in range(N + 1):
                        v0, v1 = wq * ge * t0[n], wq * ge * t1[n].real
                        b0[n] += v0
                        b1[n] += v1
                        if not trap:
                            a0[n] += abs(v0)
                            a1[n] += abs(v1)
                    count += 1
    if trap:
        for n in range(N + 1):
            a0[n] = abs(b0[n])
            a1[n] = abs(b1[n])
    return count


@nb.njit(parallel=True, cache=True)
def _cluster_centres(cz, cr, cD, tolq, tol, P, j0, j1, band_g, band_w, gx, gw, goff, rho, dmax, mt0, clog, wmax, Lc, Nok, Asz, nev):
    """The expansion of the bands j0 ... j1 - 1 (one axis) about each centre (cz, cr) of its meridian plane, in the
    axis' own frame with the centre at the azimuth 0, lengths in units of cD (the centre's distance from the
    nearest band): Lc[c, n (n + 1) / 2 + m], real, for the scalar potential.

    Two seeds per degree come from the quadrature (``_band_seeds``); the others follow from the axial symmetry,
    (x d/dy - y d/dx) s = 0, which in the coefficients about a point at the radius r_c is

        s_(n+1)^(m+1) = -s_(n+1)^(m-1) - (2 m / r_c) s_n^m,      m = 1 ... n.

    The recurrence takes an error of degree n into degree n + 1 with the factor CLUSTER_GROWTH / r_c, while the
    coefficients themselves grow by 1 / D: it is stable where D < r_c / 1.25 and loses (1.25 D / r_c) per degree
    otherwise. Nok[c]: the highest degree to which the error (the seeds' tolerance tolq, carried through) stays
    below tol / 2 of the terms' size; Asz[c, n]: the terms' size (the largest value on the unit sphere)."""
    NM = CLUSTER_DEGREE
    for c in nb.prange(len(cz)):
        D = cD[c]
        rc, zc = cr[c] / D, cz[c] / D
        S0, S1, A0, A1 = np.zeros(NM + 1), np.zeros(NM + 1), np.zeros(NM + 1), np.zeros(NM + 1)
        b0, b1, a0, a1 = np.empty(NM + 1), np.empty(NM + 1), np.empty(NM + 1), np.empty(NM + 1)
        t0, t1 = np.empty(NM + 1), np.empty(NM + 1, np.complex128)
        count = 0
        for j in range(j0, j1):
            count += _band_seeds(rc, zc, band_g[j, 0] / D, band_g[j, 1] / D, band_g[j, 2] / D, band_g[j, 3] / D, band_w[j, 0] * D * D, band_w[j, 1] * D,
                                 band_w[j, 2], band_w[j, 3], NM, gx, gw, goff, rho, dmax, mt0, clog, b0, b1, a0, a1, t0, t1)  # fmt: skip
            for n in range(NM + 1):
                S0[n] += b0[n]
                S1[n] += b1[n]
                A0[n] += a0[n]
                A1[n] += a1[n]
        L = Lc[c]
        L[0] = 0.0
        for n in range(1, NM + 1):
            b = n * (n + 1) // 2
            L[b] = S0[n]
            L[b + 1] = S1[n]
        for n in range(1, NM):
            b = n * (n + 1) // 2
            u = (n + 1) * (n + 2) // 2
            for m in range(1, n + 1):
                L[u + m + 1] = -L[u + m - 1] - (2.0 * m / rc) * L[b + m]
        E = 0.0
        ok = 0
        for n in range(1, NM + 1):
            b = n * (n + 1) // 2
            S = 0.0
            for m in range(n + 1):
                S = max(S, abs(L[b + m]) * wmax[n, m])
            A = max(S, A0[n] * wmax[n, 0] + A1[n] * wmax[n, 1])
            E = tolq * A + CLUSTER_GROWTH / rc * E
            if not E <= 0.5 * tol * A:
                break
            ok = n
            Asz[c, n] = A
        Nok[c] = ok
        nev[c] = count


@nb.njit(parallel=True, cache=True)
def _cluster_points(pz, pr, pphi, pcl, P, tol, cz, cr, cD, Nok, Lc, Asz, wmax, binom, Ls, sab, took):
    """The centres' expansions shifted to their points (exact; truncated as in ``_axis_points``, with half the
    tolerance) and turned to the points' azimuths: Ls[i] (the scalar channel, in the axis' frame), sab[i, k] (the
    terms' size at the point) and took[i] where the centre's degree Nok sufficed."""
    NM = CLUSTER_DEGREE
    for i in nb.prange(len(pz)):
        c = pcl[i]
        if c < 0:
            continue
        D = cD[c]
        tx, tz = (pr[i] - cr[c]) / D, (pz[i] - cz[c]) / D
        th = np.sqrt(tx * tx + tz * tz)
        p = -1
        thn = th
        for pp in range(Nok[c] - P + 1):
            r = th * (pp + 1 + P) / (pp + 1)
            if th == 0.0 or (r < 1.0 and binom[pp + 1 + P, P] * thn / (1.0 - r) <= 0.5 * tol):
                p = pp
                break
            thn *= th
        if p < 0:
            continue
        N = P + p
        Y = np.empty((NM + 1) * (NM + 2) // 2, np.complex128)
        _regular(tx, 0.0, tz, N - 1, Y)
        L = Lc[c]
        sc = 1.0 / D
        for k in range(1, P + 1):
            b = k * (k + 1) // 2
            sc /= D
            mx, sz = 0.0, 0.0
            for ll in range(k + 1):
                s = 0.0
                for n in range(k, N + 1):
                    nk = n - k
                    for m in range(max(-n, ll - nk), min(n, ll + nk) + 1):
                        am, aj = abs(m), abs(m - ll)
                        v = L[n * (n + 1) // 2 + am] * Y[nk * (nk + 1) // 2 + aj].real
                        if (m < 0 and am % 2 == 1) != (m - ll < 0 and aj % 2 == 1):
                            v = -v
                        s += v
                sz = max(sz, abs(s) * wmax[k, ll])
                s *= sc
                Ls[i, b + ll] = s * complex(np.cos(ll * pphi[i]), np.sin(ll * pphi[i]))
                mx = max(mx, abs(s))
            # the terms' size at the point, from the centre's per degree, over the sum's: what cancels
            sa = 0.0
            tj = 1.0
            for n in range(k, N + 1):
                sa += Asz[c, n] * binom[n, k] * tj
                tj *= th
            sab[i, k] = mx * max(1.0, sa / sz) if sz > 0.0 else 0.0
        took[i] = True


@nb.njit(parallel=True, cache=True)
def _axis_coordinates(X, org, e1, e2, e3, j0, j1, band_g, zt, rt, pt, Dd, Da):
    """Height, radius and azimuth of the points in an axis' frame, their distance Dd from its nearest band and that
    of their axis point, Da."""
    for i in nb.prange(len(X)):
        vx, vy, vz = X[i, 0] - org[0], X[i, 1] - org[1], X[i, 2] - org[2]
        z = vx * e3[0] + vy * e3[1] + vz * e3[2]
        x = vx * e1[0] + vy * e1[1] + vz * e1[2]
        y = vx * e2[0] + vy * e2[1] + vz * e2[2]
        r = np.sqrt(x * x + y * y)
        d2, da = np.inf, np.inf
        for j in range(j0, j1):
            d2 = min(d2, _seg_dist2(z, r, 0.0, band_g[j, 0], band_g[j, 1], 0.0, band_g[j, 2], band_g[j, 3], 0.0))
            da = min(da, _seg_dist2(z, 0.0, 0.0, band_g[j, 0], band_g[j, 1], 0.0, band_g[j, 2], band_g[j, 3], 0.0))
        zt[i], rt[i], pt[i], Dd[i], Da[i] = z, r, np.arctan2(y, x) if r > 0.0 else 0.0, np.sqrt(d2), np.sqrt(da)


@cache
def _basis_sizes(N):
    """wmax[n, m]: the largest value on the unit sphere of the real basis function (n, m) of ``solid.real_basis``,
    so that |coefficient| wmax is the size of its term."""
    ct = np.cos(np.linspace(0.0, np.pi, 4 * N + 9))
    Y = np.abs(solid.regular(np.column_stack([np.sqrt(1.0 - ct * ct), 0.0 * ct, ct]), N)).max(axis=0)
    w = np.zeros((N + 1, N + 1))
    for n in range(N + 1):
        w[n, : n + 1] = Y[n * (n + 1) // 2 : n * (n + 1) // 2 + n + 1] * np.where(np.arange(n + 1) == 0, 1.0, 2.0)
    return w


def _shift_radius(P, N, tol):
    """The largest |t| / D for which the shift of an expansion of degree N meets tol at degree P
    (``_cluster_points``); 0 if N leaves nothing beyond P."""
    p = N - P
    if p < 1:
        return 0.0
    lo, hi = 0.0, (p + 1.0) / (p + 1.0 + P)
    for _ in range(50):
        th = 0.5 * (lo + hi)
        r = th * (p + 1 + P) / (p + 1)
        if comb(p + 1 + P, P) * th ** (p + 1) / (1.0 - r) <= tol:
            lo = th
        else:
            hi = th
    return lo


def _plan_clusters(z, r, D, P, tol, tolq):
    """Clusters of points in a meridian plane, greedily from the largest: a point is the centre of the points
    within the radius its own expansion reaches (from the degree the recurrence allows at its D / r), if there are
    CLUSTER_MIN_POINTS of them that no centre has yet. Returns the centres' indices and each point's cluster (-1)."""
    from scipy.spatial import cKDTree

    kap = CLUSTER_GROWTH * D / np.maximum(r, 1e-300)
    budget = 0.5 * tol / tolq
    with np.errstate(divide="ignore", invalid="ignore"):
        npred = np.where(kap < 0.99, CLUSTER_DEGREE, np.floor(np.log(np.maximum(budget * np.maximum(kap - 1.0, 0.01) / kap, 1.0)) / np.log(np.maximum(kap, 1.0001))))
    npred = np.clip(np.where(np.isfinite(npred), npred, 0), 0, CLUSTER_DEGREE).astype(int)
    radius = np.array([_shift_radius(P, n, 0.5 * tol) for n in range(CLUSTER_DEGREE + 1)])[npred] * D
    radius[~(np.isfinite(D) & (D > 0.0) & (r > 0.0))] = 0.0
    pts = np.column_stack([z, r])
    tree = cKDTree(pts)
    cluster = np.full(len(z), -1, np.int64)
    centres = []
    for i in np.argsort(-radius, kind="stable"):
        if radius[i] <= 0.0:
            break
        if cluster[i] >= 0:
            continue
        nb_ = np.asarray(tree.query_ball_point(pts[i], radius[i]), np.int64)
        nb_ = nb_[cluster[nb_] < 0]
        if len(nb_) < CLUSTER_MIN_POINTS:
            continue
        cluster[nb_] = len(centres)
        centres.append(i)
    return np.asarray(centres, np.int64), cluster


def _eta(c_rule, m, P, tol):
    """The distance, in sizes, from which a point rule of degree m with the error constant c_rule is good to
    tol for every degree of the expansion up to P."""
    return (c_rule * comb(P + m + 1, m + 1) / tol) ** (1.0 / (m + 1))


def _arrays(src, imag=False):
    """The element arrays of a ``Sources`` as the compiled loops take them (real or imaginary part of the densities)."""
    part = np.imag if imag else np.real
    tri_v, tet_v = np.ascontiguousarray(src.tri_v), np.ascontiguousarray(src.tet_v)
    B64, W64 = tet_rule(4)
    B27, W27 = tet_rule(3)
    return dict(
        tri_v=tri_v, tri_cen=np.ascontiguousarray(tri_v.mean(axis=1)),
        tri_h=np.max(np.linalg.norm(tri_v - np.roll(tri_v, 1, axis=1), axis=2), axis=1) if len(tri_v) else np.zeros(0),
        tri_gd=np.ascontiguousarray(src.tri_gd), tet_gd=np.ascontiguousarray(src.tet_gd),
        tri_w=np.ascontiguousarray(np.column_stack([part(src.tri_c), part(src.tri_q)]).astype(float)),
        tet_v=tet_v, tet_cen=np.ascontiguousarray(tet_v.mean(axis=1)),
        tet_h=np.max([np.linalg.norm(tet_v[:, a] - tet_v[:, b], axis=1) for a in range(4) for b in range(a)], axis=0) if len(tet_v) else np.zeros(0),
        tet_w=np.ascontiguousarray(part(src.tet_c).astype(float)), seg_v=np.ascontiguousarray(src.seg_v), seg_i=np.ascontiguousarray(part(src.seg_i).astype(float)),
        B64=np.ascontiguousarray(B64), W64=W64, B27=np.ascontiguousarray(B27), W27=W27,
        **_band_arrays(src, part))  # fmt: skip


def _band_arrays(src, part):
    """The bands sorted by their axis: band_ax[j] is the axis of band j, the bands of axis a are
    ax_ptr[a] ... ax_ptr[a + 1] - 1 and ax_f its frame."""
    f = np.ascontiguousarray(src.band_f)
    if len(f):
        ax_f, inv = np.unique(f, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
    else:
        ax_f, inv = np.zeros((0, 12)), np.zeros(0, np.int64)
    o = np.argsort(inv, kind="stable")
    return dict(band_g=np.ascontiguousarray(src.band_g[o]), band_gd=np.ascontiguousarray(src.band_gd[o]), band_f=np.ascontiguousarray(f[o]), band_w=np.ascontiguousarray(part(src.band_w[o]).astype(float)),
                band_ax=inv[o].astype(np.int64), ax_ptr=np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=len(ax_f)))]).astype(np.int64),
                ax_f=np.ascontiguousarray(ax_f))  # fmt: skip


def point_sources(src, imag=False):
    """The sources as POINT sources, for a far field that knows only those (``far=``): positions Y (m, 3) and
    weights W (m, 4) of the four potentials a_x, a_y, a_z, s, so that potential_c(x) = sum_k W[k, c] / |x - Y[k]|.
    Triangles by the 7-point rule, tetrahedra by the 27-point rule, segments by 4 Gauss points: the rules the
    near correction of ``field_derivatives(far=...)`` is made against, term by term."""
    a = _arrays(src, imag)
    Y, W = [], []
    v = a["tri_v"]
    if len(v):
        area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
        for q in DUNAVANT7:
            Y.append(np.einsum("k,tkc->tc", q[:3], v))
            W.append(q[3] * area[:, None] * a["tri_w"])
    v = a["tet_v"]
    if len(v):
        vol = np.abs(np.linalg.det(v[:, 1:] - v[:, :1])) / 6.0
        for bq, wq in zip(a["B27"], a["W27"], strict=True):
            Y.append(np.einsum("k,tkc->tc", bq, v))
            W.append(np.column_stack([wq * vol[:, None] * a["tet_w"], np.zeros(len(v))]))
    v = a["seg_v"]
    if len(v):
        gx, gw = np.polynomial.legendre.leggauss(local3d.GAUSS_POINTS[SEG_RULE])
        for x, w in zip(gx, gw, strict=True):
            Y.append(v[:, 0] + 0.5 * (x + 1.0) * (v[:, 1] - v[:, 0]))
            W.append(np.column_stack([0.5 * w * a["seg_i"][:, None] * (v[:, 1] - v[:, 0]), np.zeros(len(v))]))
    if not Y:
        return np.zeros((0, 3)), np.zeros((0, 4))
    return np.ascontiguousarray(np.vstack(Y)), np.ascontiguousarray(np.vstack(W))


@nb.njit(parallel=True, cache=True)
def _point_sum(Y, W, X, P, L):
    nc = (P + 1) * (P + 2) // 2
    for i in nb.prange(len(X)):
        tmp = np.empty(nc, np.complex128)
        acc = np.zeros((4, nc), np.complex128)
        for k in range(len(Y)):
            _irregular(Y[k, 0] - X[i, 0], Y[k, 1] - X[i, 1], Y[k, 2] - X[i, 2], P, tmp)
            for c in range(4):
                w = W[k, c]
                if w != 0.0:
                    for s in range(nc):
                        acc[c, s] += w * tmp[s]
        L[i] = acc


def point_sum(Y, W, X, P):
    """The local expansions (n, 4, ncx(P)) at the points X of point sources at Y (m, 3) with the weights W (m, 4),
    by direct summation: what a far field passed as ``far=`` has to return (complex, m >= 0, ``kernels.solid``)."""
    L = np.zeros((len(X), 4, solid.ncx(P)), np.complex128)
    _point_sum(np.ascontiguousarray(Y, float), np.ascontiguousarray(W, float), np.ascontiguousarray(X, float), P, L)
    return L


PASSES = 6  # of a relative tolerance: a point that changes its route between passes meets another cancellation
TOL_FLOOR = 1e-13  # no working tolerance below this: the closed forms' accuracy, and round-off in a sum that cancels


class KeptTree:
    """A tree kept between calls of ``field_derivatives(..., method="tree", keep=this)``: for evaluations on the
    SAME elements with other densities, as the steps of a transient are (the iron's boundary with its state of
    each step, a sheet's mesh with its currents). The first call builds the tree and keeps every element's
    moments for the density 1; a later call on the same elements only sums them with the new densities and
    passes them up the tree. Whether the elements are the same is checked on every call (their number, their
    vertices, the tree's settings); if not, the tree is built anew. With the same densities too, nothing is
    done. Memory: 2.4 kB an element at the default degree of 16. A complex source keeps a tree for each part.

    ``built`` and ``reused`` count what happened; ``megabytes()`` is what it holds."""

    def __init__(self):
        self._kept, self.built, self.reused = {}, 0, 0

    @staticmethod
    def _geometry(a, settings):
        import hashlib

        h = hashlib.blake2b(digest_size=16)
        for key in ("tri_v", "tet_v", "seg_v", "tri_gd", "tet_gd"):
            h.update(np.ascontiguousarray(a[key]).tobytes())
        return (len(a["tri_v"]), len(a["tet_v"]), len(a["seg_v"]), h.hexdigest(), tuple(sorted(settings.items())))

    def tree(self, a, settings, imag):
        from .fieldtree import FieldTree

        geo = self._geometry(a, settings)
        dens = tuple(np.ascontiguousarray(a[key]).tobytes() for key in ("tri_w", "tet_w", "seg_i"))
        kept = self._kept.get(imag)
        if kept is None or kept[0] != geo:
            t = FieldTree(a, unit=True, **settings)
            self.built += 1
        else:
            t = kept[1]
            if kept[2] != dens:
                t.set_densities(a)
            else:
                t.a = a
            self.reused += 1
        self._kept[imag] = (geo, t, dens)
        return t

    def megabytes(self):
        return sum(k[1].megabytes() for k in self._kept.values())


class _Evaluator:
    """The local expansions of the four potentials of one real part of the sources, at working tolerances that
    may differ from point to point: the direct sum, the tree, or a far field of point sources with the correction."""

    def __init__(self, src, P, method, far, tree, imag, axis=True, cluster=True, keep=None):
        self.src, self.P, self.method, self.far, self.imag, self.axis, self.cluster = src, P, method, far, imag, axis, cluster
        self.a = _arrays(src, imag)
        self.info = dict(kernel_evaluations=0, passes=0, point_evaluations=0)
        self.tree = None
        if method == "tree" and len(self.a["tri_v"]) + len(self.a["tet_v"]) + len(self.a["seg_v"]):  # bands are taken one by one
            from .fieldtree import FieldTree

            t0 = time.time()
            self.tree = FieldTree(self.a, **tree) if keep is None else keep.tree(self.a, tree, imag)
            self.info["tree"] = dict(p=self.tree.p, cells=self.tree.n_cells, leaves=self.tree.n_leaves, megabytes=round(self.tree.megabytes(), 1), setup_s=round(time.time() - t0, 3), kept=keep is not None,
                                     evaluation_s=0.0, cells_per_point=0.0, elements_per_point=0.0, multipole_terms=0)  # fmt: skip

    def distances(self, X):
        return self.tree.nearest(X)

    def _expansions(self, Xb, tol, taken, Lb, sb, nev):
        """The bands of each axis at many points at once, in the scalar channel: near the axis by a series about
        centres on it (``_axis_centres``, ``_axis_points``), further out by one expansion per cluster of points in
        the meridian plane (``_cluster_centres``, ``_cluster_points``). Adds to Lb[:, 3] and sb and sets taken;
        what neither reaches is left to the bands one by one."""
        P, a, NM, n = self.P, self.a, CLUSTER_DEGREE, len(Xb)
        gxa, gwa, goa, _ = local3d.gauss_plan(P, tol, 0)
        rho_a = np.array([(comb(2 * N + AXIS_DEGREE, AXIS_DEGREE) / tol) ** (1.0 / (2 * N)) for N in local3d.GAUSS_POINTS])
        binom = np.array([[float(comb(i, j)) if j <= i else 0.0 for j in range(P + 1)] for i in range(AXIS_DEGREE + 3)])
        tolq = max(1e-6 * tol, SEED_FLOOR)
        zt, rt, pt, Dd, Da = (np.empty(n) for _ in range(5))
        for ia, f in enumerate(a["ax_f"]):
            j0, j1 = a["ax_ptr"][ia], a["ax_ptr"][ia + 1]
            _axis_coordinates(Xb, f[0:3], f[3:6], f[6:9], f[9:12], j0, j1, a["band_g"], zt, rt, pt, Dd, Da)
            Ls, sab, took = np.zeros((n, solid.ncx(P)), np.complex128), np.zeros((n, P + 1)), np.zeros(n, np.bool_)
            cz, cl = _plan_axis(zt, Da, np.isfinite(Da) & (rt < AXIS_REACH * Da))
            if len(cz):
                cD, cnt = np.zeros(len(cz)), np.zeros(len(cz), np.int64)
                G, Ga = np.zeros((len(cz), AXIS_DEGREE + 1)), np.zeros((len(cz), AXIS_DEGREE + 1))
                _axis_centres(cz, j0, j1, a["band_g"], a["band_w"], gxa, gwa, goa, rho_a, cD, G, Ga, cnt)
                _axis_points(zt, rt, pt, cl, P, tol, cz, cD, G, Ga, binom, Ls, sab, took)
                nev[0] += int(cnt.sum())
                self.info["points_by_axis_expansion"] = self.info.get("points_by_axis_expansion", 0) + int(took.sum())
                self.info["axis_expansions"] = self.info.get("axis_expansions", 0) + len(cz)
            idx = np.nonzero(~took)[0]
            if self.cluster and len(idx) >= CLUSTER_MIN_POINTS:
                z, r = np.ascontiguousarray(zt[idx]), np.ascontiguousarray(rt[idx])
                centres, cl = _plan_clusters(z, r, Dd[idx], P, tol, tolq)
                if len(centres):
                    gx, gw, goff, rho = local3d.gauss_plan(NM, tolq, 0)
                    dmax, mt0, clog = local3d.band_plan(NM, tolq)
                    cz, cr, cD = z[centres], r[centres], Dd[idx][centres]
                    Lc, Nok = np.zeros((len(centres), solid.ncx(NM))), np.zeros(len(centres), np.int64)
                    Asz, cnt = np.zeros((len(centres), NM + 1)), np.zeros(len(centres), np.int64)
                    _cluster_centres(cz, cr, cD, tolq, tol, P, j0, j1, a["band_g"], a["band_w"], gx, gw, goff, rho, dmax, mt0, clog, _basis_sizes(NM), Lc, Nok, Asz, cnt)
                    Lk, sk, tk = np.zeros((len(idx), solid.ncx(P)), np.complex128), np.zeros((len(idx), P + 1)), np.zeros(len(idx), np.bool_)
                    _cluster_points(z, r, np.ascontiguousarray(pt[idx]), cl, P, tol, cz, cr, cD, Nok, Lc, Asz, _basis_sizes(NM), binom, Lk, sk, tk)
                    Ls[idx], sab[idx], took[idx] = Lk, sk, tk
                    nev[0] += int(cnt.sum())
                    self.info["points_by_cluster_expansion"] = self.info.get("points_by_cluster_expansion", 0) + int(tk.sum())
                    self.info["cluster_expansions"] = self.info.get("cluster_expansions", 0) + len(centres)
            E = f[3:12].reshape(3, 3)
            if np.abs(E - np.eye(3)).max() > 0.0:  # from the axis' frame to the fixed one
                Ls = solid.from_real(solid.rotate_real(solid.to_real(Ls), E.T))
            Lb[:, 3] += Ls
            sb += sab
            taken[:, ia] = took

    def run(self, X, tolw):
        """L (n, 4, ncx(P)), sabs (n, P + 1), dmin, ratio at the points X with the tolerances tolw (n, P + 1) per
        point and degree. The elements' rules are set per decade of a point's tightest tolerance."""
        P, a, n = self.P, self.a, len(X)
        L, sabs = np.zeros((n, 4, solid.ncx(P)), np.complex128), np.zeros((n, P + 1))
        dmin, ratio = np.full(n, np.inf), np.full(n, np.inf)
        key = np.floor(np.log10(np.maximum(tolw[:, 1:].min(axis=1), TOL_FLOOR)) + 1e-9).astype(int)
        self.info["passes"] += 1
        self.info["point_evaluations"] += n
        for kb in np.unique(key):
            sel = np.nonzero(key == kb)[0]
            tol = 10.0**kb
            Xb = np.ascontiguousarray(X[sel])
            eta_tri = _eta(C_TRI7, 5, P, tol)
            eta27 = _eta(C_TET27, 5, P, tol)
            eta64 = min(_eta(C_TET64, 7, P, tol), eta27)
            plans = (local3d.gauss_plan(P - 1, tol, 1), local3d.gauss_plan(max(P - 2, 0), tol, 2), local3d.gauss_plan(P, tol, 0))
            if self.tree is not None:
                t0 = time.time()
                Lb, sb, st = self.tree.expansions(Xb, P, tolw[sel], (eta_tri, eta64, eta27), plans)
                ti = self.info["tree"]
                ti["evaluation_s"] = round(ti["evaluation_s"] + time.time() - t0, 3)
                ti["cells_per_point"] += st["cells_per_point"] * len(sel)
                ti["elements_per_point"] += st["elements_per_point"] * len(sel)
                ti["multipole_terms"] += st["multipole_terms"]
                self.info["kernel_evaluations"] += st["kernel_evaluations"]
                db, rb, nev = np.full(len(sel), np.inf), np.full(len(sel), np.inf), np.zeros(len(sel), np.int64)
            else:
                Lb, sb = np.zeros((len(sel), 4, solid.ncx(P)), np.complex128), np.zeros((len(sel), P + 1))
                db, rb, nev = np.full(len(sel), np.inf), np.full(len(sel), np.inf), np.zeros(len(sel), np.int64)
                _direct(Xb, P, 0 if self.far is None else 1, a["tri_v"], a["tri_cen"], a["tri_h"], a["tri_h"] * a["tri_gd"], a["tri_w"], eta_tri, a["tet_v"], a["tet_cen"], a["tet_h"], a["tet_h"] * a["tet_gd"], a["tet_w"], eta64, eta27,
                        a["B64"], a["W64"], a["B27"], a["W27"], a["seg_v"], a["seg_i"], *plans[0], *plans[1], *plans[2], Lb, sb, db, rb, nev)  # fmt: skip
            if len(a["band_g"]):
                taken = np.zeros((len(sel), len(a["ax_f"])), np.bool_)
                if self.axis:  # many points at once: near an axis, and in clusters off it
                    self._expansions(Xb, tol, taken, Lb, sb, nev)
                _bands(Xb, P, a["band_g"], a["band_f"], a["band_w"], a["band_gd"], a["band_ax"], taken, *plans[2], *local3d.band_plan(P, tol), Lb, sb, db, rb, nev)
            self.info["kernel_evaluations"] += int(nev.sum())
            L[sel], sabs[sel], dmin[sel], ratio[sel] = Lb, sb, db, rb
        if self.far is not None:
            Y, W = point_sources(self.src, self.imag)
            Lf = np.asarray(self.far(Y, W, X, P))
            if Lf.shape != L.shape:
                raise ValueError(f"far= returned the shape {Lf.shape}, not {L.shape}: local expansions (points, 4, ncx(P)) are expected")
            L += Lf
            self.info["far_point_sources"] = len(Y)
        return L, sabs, dmin, ratio


def _order_size(c, order):
    """(n, order + 1): the largest coefficient of each order of B (n, 3, (order + 1)^2)."""
    return np.stack([np.abs(c[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) for k in range(order + 1)], axis=1)


def _one_part(src, X, order, tol, g, method, far, tree, relative, imag, axis=True, cluster=True, keep=None):
    """The coefficients of B for one real part of the densities, with the tolerance relative to each order's own
    size if ``relative`` (module text): coef, sum_abs, error bound, dmin, ratio, info."""
    P, n = order + 1, len(X)
    ev = _Evaluator(src, P, method, far, tree, imag, axis, cluster, keep)
    relative = relative and far is None
    # degree 0 of the potentials is not in B: nothing is asked of it. The first pass of a relative tolerance only
    # has to find the size of each order, so it need not be tighter than 1e-5.
    tolw = np.full((n, P + 1), max(tol, 1e-5) if relative else tol)
    tolw[:, 0] = 1e300
    L, sabs = np.zeros((n, 4, solid.ncx(P)), np.complex128), np.zeros((n, P + 1))
    dmin, ratio = ev.distances(X) if ev.tree is not None else (None, None)
    todo = np.arange(n)
    bound = np.full((n, order + 1), np.nan)
    for it in range(PASSES):
        Lt, st, dt, rt = ev.run(np.ascontiguousarray(X[todo]), tolw[todo])
        L[todo], sabs[todo] = Lt, st
        if dmin is None:
            dmin, ratio = dt, rt
        elif it == 0:  # the tree's own search knows nothing of the bands
            dmin, ratio = np.minimum(dmin, dt), np.minimum(ratio, rt)
        if far is not None:
            break
        size = _order_size(_field_coefficients(Lt), order)
        with np.errstate(divide="ignore", invalid="ignore"):
            canc = np.where(st[:, 1:] == 0.0, 0.0, np.where(size > 0.0, MU0 / (4.0 * np.pi) * st[:, 1:] / size, np.inf))
            est = 2.0 * tolw[todo][:, 1:] * canc  # the error over the order's size, if the size is right
            safe = est < 0.5
            bound[todo] = np.where(safe, est / (1.0 - est), np.inf)
        if not relative or it == PASSES - 1:
            break
        asked = (ratio[todo, None] >= g[None, :]) & (ratio[todo, None] > 0.0)  # an order that is refused anyway asks nothing
        short = asked & ~(bound[todo] <= tol)
        with np.errstate(divide="ignore", invalid="ignore"):
            want = np.where(safe, tol / (4.0 * canc), 1e-3 * tolw[todo][:, 1:])  # size unknown: three decades down, and look again
        new = np.where(short, np.maximum(np.minimum(want, tolw[todo][:, 1:]), TOL_FLOOR), tolw[todo][:, 1:])
        again = np.any(new < 0.5 * tolw[todo][:, 1:], axis=1)
        tolw[todo, 1:] = new
        todo = todo[again]
        if not len(todo):
            break
    info = ev.info
    if ev.tree is not None:
        info["tree"]["cells_per_point"] = round(info["tree"]["cells_per_point"] / max(info["point_evaluations"], 1), 1)
        info["tree"]["elements_per_point"] = round(info["tree"]["elements_per_point"] / max(info["point_evaluations"], 1), 1)
    return _field_coefficients(L), MU0 / (4.0 * np.pi) * sabs[:, 1:], bound, dmin, ratio, info


def field_derivatives(sources, X, order=8, tol=1e-8, guard=None, method="auto", far=None, tree=None, relative_to="value", axis_expansion=True, cluster_expansion=True, keep=None):
    """B and its derivatives to ``order`` at the points X (n, 3) for a ``Sources``: a ``FieldDerivatives``.

    tol, relative_to: with "value" (default) the error of every order at every point is asked to be below tol
    times the largest derivative of THAT order there. A first pass finds how much the elements' contributions
    cancel in each order (``cancellation()``), and the points are evaluated again with the tolerance of the sum
    tightened by that factor where needed (no further than 1e-13, where round-off takes over; ``error_bound`` says
    what was reached, and where an order vanishes by symmetry it is infinite). With "sum" tol is relative to the
    sum of the elements' contributions in absolute value, one pass: cheaper, and for a high order near a fine mesh
    much weaker (module text).
    guard: the least distance, in element sizes, for each order 0 ... order (default ``default_guard``: k), or one
    number g for g k; an order closer than that is NaN, and so are the higher ones. A point on an element is NaN in
    every order.
    method: "direct" (every element at every point), "tree" (``em3d.fieldtree``: multipoles of the cells of a
    tree for what is far, the same exact element expansions for what is near; tree=dict(p=, leaf=) are its
    settings), "closed" (order 0 of sources that are segments only: the closed form of the field of a straight
    segment, exact to round-off, in one pass whatever ``relative_to``; ``sum_abs`` is then the sum of the
    segments' fields in absolute value and ``error_bound`` the round-off that their cancellation leaves), or
    "auto" (default): "closed" where it applies, at every size (the tree was not faster in any case measured, up
    to 30 000 points on 640 000 segments); "tree" for at least ``TREE_POINTS`` points on at least
    ``TREE_ELEMENTS`` triangles and tetrahedra (since 0.122.64: faster there at every order measured, the same
    numbers to the tolerance); "direct" otherwise, and always with ``far=``. ``info["method"]`` says which was
    taken.
    far: a far field of your own in place of the direct sum over what is far. A callable (Y, W, X, P) that
    returns the local expansions (n, 4, ncx(P)) at X of ALL the point sources Y (m, 3) with weights W (m, 4)
    (``point_sources``; ``point_sum`` is the reference implementation). The elements near each point are then
    corrected here by exact minus their point rule, so that the sum is the same as method="direct" to the
    tolerance, whatever computes the point sums (the seam for an MLFMM: docs/dev/MLFMM_FARFIELD.md). One pass, tol
    relative to the sum.
    axis_expansion: bands (``Sources.add_bands``) are taken all at once for many points: near their axis as a
    series about centres on it, shifted to the points (``_axis_centres``; to about 0.7 of the axis point's distance
    from the nearest ring at order 8), and further out, with ``cluster_expansion``, as one expansion per cluster
    of points in the meridian plane (``_cluster_centres``; a cluster needs CLUSTER_MIN_POINTS points within the
    reach of its centre). False takes every band by itself everywhere (the reference, and 10 to 100 times the
    cost); ``cluster_expansion=False`` leaves out the clusters only. ``info`` counts what each took.
    keep: a ``KeptTree``, for the tree: it is then built once and only its moments renewed on later calls with
    the same elements (the steps of a transient)."""
    if method not in ("auto", "direct", "tree", "closed"):
        raise ValueError(f"method must be 'auto', 'direct', 'tree' or 'closed', not {method!r}")
    if relative_to not in ("value", "sum"):
        raise ValueError(f"relative_to must be 'value' or 'sum', not {relative_to!r}")
    if keep is not None and not isinstance(keep, KeptTree):
        raise ValueError("keep is a KeptTree (derivatives.KeptTree()), held by the caller between the calls")
    if far is not None and method not in ("direct", "auto"):
        raise ValueError("far= replaces the far part of method='direct'; it cannot be combined with the tree")
    if order < 0:
        raise ValueError("order must be 0 or more")
    X = np.ascontiguousarray(np.asarray(X, float).reshape(-1, 3))
    g = default_guard(order) if guard is None else (float(guard) * np.arange(order + 1) if np.ndim(guard) == 0 else np.asarray(guard, float))
    if len(g) != order + 1:
        raise ValueError(f"guard needs {order + 1} values, one per order")
    g = np.maximum.accumulate(g)
    t0 = time.time()
    segments_only = order == 0 and far is None and len(sources.seg_v) > 0 and not (len(sources.tri_v) or len(sources.tet_v) or len(sources.band_g))
    if method == "closed" and not segments_only:
        raise ValueError("method='closed' is the field itself (order=0) of sources that are segments only, without far=")
    if method == "auto":
        many = far is None and len(X) >= TREE_POINTS and len(sources.tri_v) + len(sources.tet_v) >= TREE_ELEMENTS
        method = "closed" if segments_only else ("tree" if many else "direct")
    if method == "closed":
        return _closed_form(sources, X, t0, tol, relative_to, g)
    rel = relative_to == "value"
    coef, sum_abs, bound, dmin, ratio, info = _one_part(sources, X, order, tol, g, method, far, dict(tree or {}), rel, False, axis_expansion, cluster_expansion and axis_expansion, keep)
    if sources.is_complex:
        ci, si, bi, _, _, info_i = _one_part(sources, X, order, tol, g, method, far, dict(tree or {}), rel, True, axis_expansion, cluster_expansion and axis_expansion, keep)
        coef, sum_abs, bound = coef + 1j * ci, sum_abs + si, np.fmax(bound, bi)
        for k in ("kernel_evaluations", "passes", "point_evaluations"):
            info[k] += info_i[k]
    coef[:, :, 0] += np.asarray(sources.uniform)[None, :]
    valid = (ratio[:, None] >= g[None, :]) & (ratio[:, None] > 0.0)
    for k in range(order + 1):
        coef[~valid[:, k], :, k * k : (k + 1) ** 2] = np.nan
    bound = np.where(valid, bound, np.nan)
    info.update(sources.info(), order=order, tol=tol, relative_to=relative_to if far is None else "sum",
                method=method if far is None else "far= with the near correction", guard=g.tolist(), points=len(X),
                refused=[int((~valid[:, k]).sum()) for k in range(order + 1)], on_a_source=int((ratio <= 0.0).sum()),
                tolerance_not_reached=[int((valid[:, k] & ~(bound[:, k] <= tol)).sum()) for k in range(order + 1)] if rel and far is None else None,
                seconds=round(time.time() - t0, 3))  # fmt: skip
    res = FieldDerivatives(X, order, coef, valid, dmin, ratio, info, None if far is not None else sum_abs, None if far is not None else bound)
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
    error_bound (n, order + 1)   the bound of each order's error relative to its largest derivative at the point:
                         at most tol with relative_to="value" unless the cancellation was beyond reach (then it
                         says what was reached; inf where an order vanishes); None with far=
    sum_abs (n, order + 1)   per order the sum of the elements' contributions in absolute value, in the units of
                         ``coef`` (``cancellation()`` is its ratio to the largest coefficient); None with far=
    info                 what was computed, with the numbers of refused points per order
    """

    def __init__(self, x, order, coef, valid, dmin, near, info, sum_abs=None, error_bound=None):
        self.x, self.order, self.coef, self.valid, self.dmin, self.near, self.info = x, order, coef, valid, dmin, near, info
        self.sum_abs, self.error_bound = sum_abs, error_bound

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

    def rotated(self, Q):
        """The same field and derivatives in another frame: a ``FieldDerivatives`` whose components AND derivative
        axes are along the rows of Q ((3, 3) orthonormal for all points, or (n, 3, 3), one per point; a proper
        rotation or one with a mirror). ``B``, ``cartesian()``, ``derivative()``, ``tensor()``, ``taylor(h)`` (h in
        the new frame) and ``residuals()`` of the result are in that frame; its ``x`` are the points' coordinates
        in it, Q x. Exact: a rotation mixes the 2 k + 1 numbers of order k among themselves
        (``solid.rotate_real``), so no order is truncated and the refusals (``valid``, NaN), ``dmin``, ``near``
        are carried over as they are. ``error_bound`` and ``sum_abs`` are carried over too: both are per order,
        relative to that order's largest number, which a rotation changes by a factor of order one.

        A point at azimuth phi about z, computed at (r, 0, z) in its meridian plane, in the frame (x, y, z):
        Q = [[cos phi, -sin phi, 0], [sin phi, cos phi, 0], [0, 0, 1]]. A frame turned by th about y (a beam
        at a crossing angle): Q = [[cos th, 0, -sin th], [0, 1, 0], [sin th, 0, cos th]]."""
        Q = np.asarray(Q, float)
        c = solid.rotate_real(self.coef, Q)
        one = Q.ndim == 2
        coef = np.einsum("ab,nbk->nak", Q, c) if one else np.einsum("nab,nbk->nak", Q, c)
        x = self.x @ Q.T if one else np.einsum("nab,nb->na", Q, self.x)
        return FieldDerivatives(x, self.order, coef, self.valid.copy(), self.dmin.copy(), self.near.copy(), dict(self.info, rotated=True),
                                None if self.sum_abs is None else self.sum_abs.copy(), None if self.error_bound is None else self.error_bound.copy())  # fmt: skip

    def taylor(self, h, order=None):
        """The expansion evaluated at x + h (h (n, 3) or (3,)): B there up to the truncation, (n, 3)."""
        order = self.order if order is None else order
        b = solid.real_basis(np.broadcast_to(np.asarray(h, float), self.x.shape), order)
        return np.einsum("nak,nk->na", self.coef[:, :, : (order + 1) ** 2], b)

    def residuals(self):
        """How well the returned tensors obey Maxwell's equations in free space, per order: a dict of arrays
        (order,) with the largest |div|, |curl| and |Laplacian| over the valid points, each relative to the largest
        derivative of that order at the point. All three are round-off for a field computed here; ``laplace`` is
        zero by construction of the coefficients, ``div`` and ``curl`` are not. Points where an order vanishes (its
        ``error_bound`` is not small) are left out of that order."""
        D, al = self.cartesian(), self.indices
        pos = {tuple(a): j for j, a in enumerate(al)}
        e = np.eye(3, dtype=int)
        out = dict(div=np.zeros(self.order), curl=np.zeros(self.order), laplace=np.zeros(max(self.order - 1, 0)))
        for k in range(1, self.order + 1):
            ok = self.valid[:, k]
            if self.error_bound is not None:  # an order that vanishes at a point (by symmetry) has no relative size there
                ok = ok & (self.error_bound[:, k] < 1e-3)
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

    def cancellation(self):
        """(n, order + 1): the sum of the elements' contributions in absolute value over the largest coefficient
        of the order. tol times this bounds the relative error of the order's derivatives; where it is 1e4 the
        derivative is what is left of contributions 1e4 times larger, and a tolerance of 1e-8 gives it to 1e-4."""
        big = np.stack([np.abs(self.coef[:, :, k * k : (k + 1) ** 2]).max(axis=(1, 2)) for k in range(self.order + 1)], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sum_abs / big

    def refusal_text(self):
        r, n = self.info["refused"], len(self.x)
        first = next((k for k, c in enumerate(r) if c), None)
        if first is None:
            return "no point was refused"
        parts = ", ".join(f"order {k}: {c}" for k, c in enumerate(r) if c)
        return (f"field derivatives: of {n} points, refused (NaN) because too near a source element for the order ({parts}); "
                f"{self.info['on_a_source']} on an element. Nearest element of any kind: {np.nanmin(self.dmin):.3g} m. Least distance in its own sizes "
                f"among the GUARDED elements, which set the refusal and need not be the nearest: {np.nanmin(self.near):.3g} sizes; "
                f"an order k needs {self.info['guard'][1] if self.order else 0:g} k sizes by default (guard=).")  # fmt: skip

    def _map(self, f):
        c = self.coef
        if np.iscomplexobj(c):
            return np.stack([f(c[:, a].real) + 1j * f(c[:, a].imag) for a in range(3)], axis=1)
        return np.stack([f(c[:, a]) for a in range(3)], axis=1)

    def report(self, rep, title="Field and its derivatives at points"):
        """What was computed, and which points were refused, into a run report (``rebco_ai.post.report.RunReport``)."""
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
