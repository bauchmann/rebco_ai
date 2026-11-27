"""Triangulated surfaces for the 3D stream-function solver.

A sheet carries the surface current density K = grad_s T x n (A/m), with T (A) a nodal stream function, linear on
each triangle. div K = 0 by construction; no current crosses a boundary edge if T is constant along it.

    boundary loops   every closed chain of boundary edges is one loop. T is constant on a loop: zero on the
                     first loop of each connected sheet (its outer rim) and ONE unknown on every further loop
                     (a hole: its value is the net current circulating around the hole).
    regions          an integer per triangle, mapped to a sheet law by the model.

Ported from ``striation/surfT.py`` (``SurfaceMesh``, ``rect_mesh``); holes as unknowns are new.
"""

import numpy as np
import scipy.sparse as sp

__all__ = ["SurfaceMesh", "annulus_mesh", "rect_mesh"]


class SurfaceMesh:
    """nodes (N, 3) in metres, tris (M, 3). The orientation of each triangle defines its normal; neighbouring
    triangles of one sheet should be oriented alike (the generators here do that), or the sign of T means
    different things on the two sides of an edge."""

    def __init__(self, nodes, tris, region=None):
        self.p = np.asarray(nodes, float)
        self.t = np.asarray(tris, int)
        if self.p.ndim != 2 or self.p.shape[1] != 3 or self.t.ndim != 2 or self.t.shape[1] != 3:
            raise ValueError("SurfaceMesh needs nodes (N, 3) and triangles (M, 3)")
        P, T = self.p, self.t
        self.N, self.Ne = len(P), len(T)
        v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        cr = np.cross(v1 - v0, v2 - v0)
        A2 = np.linalg.norm(cr, axis=1)
        if np.any(A2 <= 0.0):
            raise ValueError("degenerate triangles in the surface mesh")
        self.area = 0.5 * A2
        self.n = cr / A2[:, None]
        self.cent = (v0 + v1 + v2) / 3.0
        self.diam = np.max([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)], axis=0)
        self.region = np.zeros(self.Ne, int) if region is None else np.asarray(region, int).reshape(-1)
        if self.region.shape != (self.Ne,):
            raise ValueError("region needs one integer per triangle")
        # grad phi_k = n x (opposite edge) / (2 A); basis currents w_k = grad phi_k x n
        G = np.zeros((self.Ne, 3, 3))
        for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
            G[:, k, :] = np.cross(self.n, P[T[:, b]] - P[T[:, a]]) / A2[:, None]
        self.G = G
        W = np.cross(G, self.n[:, None, :])
        rows = np.repeat(np.arange(self.Ne), 3)
        self.Gc = [sp.csr_matrix((G[:, :, c].ravel(), (rows, T.ravel())), shape=(self.Ne, self.N)) for c in range(3)]
        self.Wc = [sp.csr_matrix((W[:, :, c].ravel(), (rows, T.ravel())), shape=(self.Ne, self.N)) for c in range(3)]
        self._boundary()

    def _boundary(self):
        """Boundary edges (used by one triangle), their loops, and the map from unknowns to nodal values."""
        T = self.t
        E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        Eu, cnt = np.unique(E, axis=0, return_counts=True)
        if np.any(cnt > 2):
            raise ValueError("an edge belongs to more than two triangles: sheets that meet in a line are not one surface")
        bedges = Eu[cnt == 1]
        self.bedges = bedges
        self.bnodes = np.unique(bedges)
        # loops: connected components of the boundary-edge graph
        nb_of = {}
        for a, b in bedges:
            nb_of.setdefault(int(a), []).append(int(b))
            nb_of.setdefault(int(b), []).append(int(a))
        seen, loops = set(), []
        for start in sorted(nb_of):
            if start in seen:
                continue
            comp, stack = [], [start]
            seen.add(start)
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in nb_of[u]:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            loops.append(np.array(sorted(comp)))
        # sheets: connected components of the triangles (through shared nodes)
        parent = np.arange(self.N)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b, c in T:
            ra, rb, rc = find(a), find(b), find(c)
            parent[rb] = ra
            parent[rc] = ra
        root = np.array([find(i) for i in range(self.N)])
        _, self.sheet_of_node = np.unique(root, return_inverse=True)
        self.n_sheets = int(self.sheet_of_node.max()) + 1 if self.N else 0
        # the rim of each sheet: its boundary loop with the largest extent; the others are holes
        by_sheet = {}
        for lp in loops:
            by_sheet.setdefault(int(self.sheet_of_node[lp[0]]), []).append(lp)
        self.rims, self.holes = [], []
        for s in sorted(by_sheet):
            lps = sorted(by_sheet[s], key=lambda lp: -float(np.ptp(self.p[lp], axis=0).max()))
            self.rims.append(lps[0])
            self.holes += lps[1:]
        interior = np.setdiff1d(np.arange(self.N), self.bnodes)
        self.interior = interior
        self.n_int, self.n_holes = len(interior), len(self.holes)
        self.ndof = self.n_int + self.n_holes
        rows = list(interior)
        cols = list(range(self.n_int))
        for k, lp in enumerate(self.holes):
            rows += list(lp)
            cols += [self.n_int + k] * len(lp)
        self.Q = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.N, self.ndof))  # T_nodes = Q x

    def grad(self, T):
        """grad_s T per triangle (Ne, 3); |grad T| = |K|."""
        return np.stack([Gc @ T for Gc in self.Gc], axis=1)

    def current_density(self, T):
        """K = grad_s T x n per triangle (A/m)."""
        return np.cross(self.grad(T), self.n)

    def info(self):
        return dict(nodes=self.N, triangles=self.Ne, sheets=self.n_sheets, holes=self.n_holes, unknowns=self.ndof, area_m2=float(self.area.sum()),
                    edge_min_m=float(np.min(self.diam)), edge_max_m=float(np.max(self.diam)), regions=[int(r) for r in np.unique(self.region)])  # fmt: skip


def rect_mesh(xe, ye, transform=None, region=None):
    """Structured triangulation of the rectangle with node coordinates xe (across) and ye (along) in the plane
    z = 0, diagonals alternating so that the mesh has no preferred direction. ``region``: per x-column (len(xe)-1)
    or per cell (len(ye)-1, len(xe)-1). ``transform``: a function (N, 3) -> (N, 3) applied to the nodes (bending
    the sheet). Nodes are numbered j * len(xe) + i."""
    xe, ye = np.asarray(xe, float), np.asarray(ye, float)
    Nx, Ny = len(xe) - 1, len(ye) - 1
    X, Y = np.meshgrid(xe, ye)
    nodes = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    idx = lambda i, j: j * (Nx + 1) + i
    reg = None if region is None else np.asarray(region, int)
    tris, mat = [], []
    for j in range(Ny):
        for i in range(Nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            if reg is not None:
                mat += [reg[j, i] if reg.ndim == 2 else reg[i]] * 2
    if transform is not None:
        nodes = transform(nodes)
    return SurfaceMesh(nodes, np.array(tris), None if reg is None else np.array(mat))


def annulus_mesh(r_in, r_out, nr=8, nt=48, grade=0.0):
    """Flat ring r_in <= r <= r_out in the plane z = 0, normal +z: nr rings of elements, nt around. ``grade``
    in [0, 1) refines towards both rims, as ``em2d.Sheet`` does. Its inner rim is a hole."""
    s = np.linspace(-1.0, 1.0, nr + 1)
    u = 0.5 * ((1.0 - grade) * s + grade * np.sin(0.5 * np.pi * s) + 1.0)
    r = r_in + u * (r_out - r_in)
    th = 2.0 * np.pi * np.arange(nt) / nt
    nodes = np.array([[rr * np.cos(a), rr * np.sin(a), 0.0] for rr in r for a in th])
    idx = lambda i, j: i * nt + (j % nt)
    tris = []
    for i in range(nr):
        for j in range(nt):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return SurfaceMesh(nodes, np.array(tris))
