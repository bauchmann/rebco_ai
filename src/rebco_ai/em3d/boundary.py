# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) CERN
"""An applied field from data on a closed surface (0.122.52).

A field without sources inside a closed surface is fixed there by its normal component on the surface (the
interior Neumann problem). ``BoundaryField3D`` takes that normal component from a prescribed field and finds the
CURRENT SHEET on the surface whose field has it: a stream function T on the surface's triangles,

    M T = phi,   phi_i = int T_i B . n dS,

with M the sheets' own inductance (``operators.inductance_dense``) and T_i the nodal functions. Inside the surface
the sheet's field is then the prescribed one, and its vector potential (Coulomb gauge) and flux density come from
one set of sources with the sheets' kernels: what ``Model3D(sources=[...])`` asks of a source.

Why not the Kirchhoff integral of a Dirichlet and Neumann pair: the pair is redundant (one fixes the other, and an
inconsistent pair puts sources inside), and its Neumann part is a magnetic charge, which has no vector potential.

The field is that of the DISCRETE sheet: good to about two of the surface's elements from it, and wrong outside,
where ``A`` and ``B`` refuse a point. It is an applied field: it has no circuit and does not feel the model."""

import numba as nb
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import ConvexHull

from ..kernels.tri3d import DUNAVANT7, _tri_pot
from .field import SheetField
from .mesh import SurfaceMesh
from .operators import inductance_dense, laplace_dense

MU0 = 4e-7 * np.pi
__all__ = ["BoundaryField3D", "box_surface", "sphere_surface"]


def _outwards(p, t):
    """Triangles of a convex surface turned so that their normals point away from its centre."""
    t = np.array(t, int)
    nrm = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, p[t].mean(axis=1) - p.mean(axis=0)) < 0.0
    t[flip] = t[flip][:, [0, 2, 1]]
    return t


def sphere_surface(center, radius, n):
    """(p, t) of a sphere with n nodes on a spiral (nearly uniform), triangles outwards."""
    i = np.arange(int(n)) + 0.5
    ph, th = np.pi * (1.0 + 5.0**0.5) * i, np.arccos(1.0 - 2.0 * i / int(n))
    u = np.column_stack([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th), np.cos(th)])
    return np.asarray(center, float) + float(radius) * u, _outwards(u, ConvexHull(u).simplices)


def box_surface(lo, hi, n):
    """(p, t) of the box from lo to hi (3,) with n = (nx, ny, nz) cells along its edges, triangles outwards."""
    lo, hi, n = np.asarray(lo, float), np.asarray(hi, float), np.broadcast_to(np.asarray(n, int), 3)
    ax = [np.linspace(lo[k], hi[k], n[k] + 1) for k in range(3)]
    pts, tris = [], []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        U, V = np.meshgrid(ax[a], ax[b], indexing="ij")
        na, nb_ = len(ax[a]), len(ax[b])
        I = np.arange(na * nb_).reshape(na, nb_)
        q = np.column_stack([I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel()])
        for side in (lo[k], hi[k]):
            P = np.zeros((na * nb_, 3))
            P[:, a], P[:, b], P[:, k] = U.ravel(), V.ravel(), side
            off = sum(len(x) for x in pts)
            pts.append(P)
            tris.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) + off)
    P, T = np.concatenate(pts), np.concatenate(tris)
    key = np.round((P - lo) / (hi - lo).max() * 1e9).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    p = P[first]
    return p, _outwards(p, inv.ravel()[T])


@nb.njit(parallel=True, cache=True)
def _sheet_A(X, V, K):
    """mu0 / (4 pi) sum_e K_e int_e dS / |x - y| at the points X, and the solid angle of the surface seen from
    each point over 4 pi (van Oosterom and Strackee): 1 inside a closed surface with outward triangles, 0 outside."""
    n, m = len(X), len(V)
    A, wind = np.zeros((n, 3)), np.zeros(n)
    for i in nb.prange(n):
        ax = ay = az = om = 0.0
        for j in range(m):
            s_ = _tri_pot(X[i, 0], X[i, 1], X[i, 2], V[j])
            ax += K[j, 0] * s_
            ay += K[j, 1] * s_
            az += K[j, 2] * s_
            a0, a1, a2 = V[j, 0, 0] - X[i, 0], V[j, 0, 1] - X[i, 1], V[j, 0, 2] - X[i, 2]
            b0, b1, b2 = V[j, 1, 0] - X[i, 0], V[j, 1, 1] - X[i, 1], V[j, 1, 2] - X[i, 2]
            c0, c1, c2 = V[j, 2, 0] - X[i, 0], V[j, 2, 1] - X[i, 1], V[j, 2, 2] - X[i, 2]
            la, lb, lc = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2), np.sqrt(b0 * b0 + b1 * b1 + b2 * b2), np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            det = a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0)
            den = la * lb * lc + (a0 * b0 + a1 * b1 + a2 * b2) * lc + (a0 * c0 + a1 * c1 + a2 * c2) * lb + (b0 * c0 + b1 * c1 + b2 * c2) * la
            om += 2.0 * np.arctan2(det, den)
        A[i, 0], A[i, 1], A[i, 2], wind[i] = 1e-7 * ax, 1e-7 * ay, 1e-7 * az, om / (4.0 * np.pi)
    return A, wind


class BoundaryField3D:
    """A source for ``Model3D(sources=[...])`` from a field given on a closed surface round the model.

    p (n, 3), t (m, 3): the surface, closed, every triangle's normal outwards (``sphere_surface``, ``box_surface``).
    B: a function X (k, 3) -> (k, 3) in T per unit of the source's current (it is called on seven points of every
       triangle), or (m, 3): the field at the triangles' centroids (from a measurement or another code).
       Only its normal component is used.
    The model scales it with ``run(source_currents=)``, as any source. ``net_flux`` is the flux out of the surface over
    the flux through it: a field without sources inside has none, and more than ``max_net_flux`` (1e-2) is refused.
    ``edge`` is the surface's longest edge: keep the conductors two of them inside the surface.
    With iron in the model it is refused (0.122.53)."""

    boundary = True  # ``Model3D`` refuses it together with iron

    def __init__(self, p, t, B, name="boundary field", max_net_flux=1e-2):
        mesh = SurfaceMesh(np.asarray(p, float), np.asarray(t, int))
        self.mesh, self.name = mesh, name
        ed = np.concatenate([mesh.t[:, [0, 1]], mesh.t[:, [1, 2]], mesh.t[:, [2, 0]]])
        _, cnt = np.unique(ed[:, 0] * mesh.N + ed[:, 1], return_counts=True)
        und, cu = np.unique(np.sort(ed, axis=1), axis=0, return_counts=True)
        if np.any(cu != 2) or np.any(cnt != 1):
            raise ValueError(f"boundary field '{name}': the surface is not closed with its triangles turned alike (every edge in two triangles, once in each direction)")
        V = mesh.p[mesh.t]
        vol = float(np.einsum("ij,ij->i", V[:, 0], np.cross(V[:, 1], V[:, 2])).sum()) / 6.0
        if vol <= 0.0:
            raise ValueError(f"boundary field '{name}': the triangles' normals point inwards")
        self.edge = float(np.linalg.norm(mesh.p[und[:, 0]] - mesh.p[und[:, 1]], axis=1).max())
        nodal, gross = np.zeros(mesh.N), 0.0
        if callable(B):
            for l1, l2, l3, w in DUNAVANT7:
                bn = np.einsum("ek,ek->e", np.asarray(B(l1 * V[:, 0] + l2 * V[:, 1] + l3 * V[:, 2]), float).reshape(mesh.Ne, 3), mesh.n) * mesh.area * w
                gross += float(np.abs(bn).sum())
                for k, l_ in enumerate((l1, l2, l3)):
                    np.add.at(nodal, mesh.t[:, k], l_ * bn)
        else:
            bn = np.einsum("ek,ek->e", np.asarray(B, float).reshape(mesh.Ne, 3), mesh.n) * mesh.area
            gross = float(np.abs(bn).sum())
            np.add.at(nodal, mesh.t.ravel(), np.repeat(bn / 3.0, 3))
        self.given = "a function" if callable(B) else "values at the centroids"
        self.net_flux = float(nodal.sum()) / max(gross, 1e-300)
        if abs(self.net_flux) > max_net_flux:
            raise ValueError(f"boundary field '{name}': the flux out of the surface is {self.net_flux:.2g} of the flux through it: not a field "
                             "without sources inside (check the components and the triangles' orientation)")  # fmt: skip
        # the constant is no current: the last node's value is zero, and the equation it leaves out is the net flux
        M = inductance_dense(mesh, laplace_dense(mesh, near_factor=2.0, far_points=6))  # the operator of DECISIONS D42
        T = np.zeros(mesh.N)
        T[:-1] = cho_solve(cho_factor(M[:-1, :-1]), nodal[:-1] - nodal.mean())
        self.T = T
        self.K = np.column_stack([W @ T for W in mesh.Wc])
        self._V = np.ascontiguousarray(V)
        self._field = None

    def _inside(self, X, wind):
        if np.any(wind < 0.5):
            raise ValueError(f"boundary field '{self.name}': {int((wind < 0.5).sum())} of {len(X)} points are outside its surface, where its field "
                             "is not the prescribed one. Make the surface larger than the model")  # fmt: skip

    def A(self, X):
        """Vector potential (k, 3) in T m per unit current, Coulomb gauge."""
        X = np.ascontiguousarray(X, float).reshape(-1, 3)
        A, wind = _sheet_A(X, self._V, self.K)
        self._inside(X, wind)
        return A

    def B(self, X):
        """Flux density (k, 3) in T per unit current."""
        X = np.ascontiguousarray(X, float).reshape(-1, 3)
        self._inside(X, _sheet_A(X, self._V, self.K)[1])
        if self._field is None:
            self._field = SheetField(self.mesh)
        return self._field.at_points(self.K, X)

    def info(self):
        return dict(name=self.name, kind="current sheet on a closed surface with the prescribed normal flux density", given=self.given,
                    nodes=self.mesh.N, triangles=self.mesh.Ne, longest_edge_m=self.edge, net_flux_over_flux=self.net_flux,
                    bounds_m=[self.mesh.p.min(axis=0).tolist(), self.mesh.p.max(axis=0).tolist()])  # fmt: skip
