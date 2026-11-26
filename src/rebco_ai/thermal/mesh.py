"""Small structured meshes for 2D heat models, and the lumped boundary areas a cooled edge needs. Anything
larger comes from a mesh generator; ``thermal.fem`` takes any nodes and simplices.

Coordinates are (x, y), or (z, r) in an axisymmetric model: column 1 is the radius.
"""

import numpy as np


def line(p0, p1, n, grade=0.0):
    """n line elements from p0 to p1. ``grade`` in [0, 1) refines towards both ends, as ``em2d.Sheet`` does, so
    that a tape meshed with the same n and grade has the same elements in both models.
    Returns nodes (n + 1, 2) and elements (n, 2)."""
    s = np.linspace(-1.0, 1.0, n + 1)
    u = 0.5 * ((1.0 - grade) * s + grade * np.sin(0.5 * np.pi * s) + 1.0)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return p0[None, :] + u[:, None] * (p1 - p0)[None, :], np.column_stack([np.arange(n), np.arange(1, n + 1)])


def rectangle(x0, x1, y0, y1, nx, ny, xs=None, ys=None):
    """Triangulated rectangle [x0, x1] x [y0, y1], nx x ny cells of two triangles each (diagonals alternating,
    so that the mesh has no preferred direction). ``xs`` / ``ys``: node coordinates instead of a uniform grid.
    Returns nodes (N, 2), triangles (2 nx ny, 3) and the boundary edges by side, a dict with keys
    "x0", "x1", "y0", "y1" of arrays (n, 2)."""
    x = np.linspace(x0, x1, nx + 1) if xs is None else np.asarray(xs, float)
    y = np.linspace(y0, y1, ny + 1) if ys is None else np.asarray(ys, float)
    nx, ny = len(x) - 1, len(y) - 1
    X, Y = np.meshgrid(x, y, indexing="ij")
    p = np.column_stack([X.ravel(), Y.ravel()])
    idx = lambda i, j: i * (ny + 1) + j
    tri = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tri += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    edges = dict(
        x0=np.array([[idx(0, j), idx(0, j + 1)] for j in range(ny)]),
        x1=np.array([[idx(nx, j), idx(nx, j + 1)] for j in range(ny)]),
        y0=np.array([[idx(i, 0), idx(i + 1, 0)] for i in range(nx)]),
        y1=np.array([[idx(i, ny), idx(i + 1, ny)] for i in range(nx)]),
    )
    return p, np.array(tri), edges


def boundary_edges(tri):
    """Edges of a triangulation that belong to exactly one triangle, (n, 2), in the triangle's orientation."""
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def edge_areas(p, edges, depth=1.0, axisym=False):
    """Lumped areas of boundary edges at their nodes, for ``fem.Robin``: nodes (n,), areas (n,) in m^2.
    Cartesian: edge length x ``depth`` / 2 to each end. Axisymmetric: the exact share of int phi_i 2 pi r ds,
    which is 2 pi L (2 r_i + r_j) / 6, times ``depth`` (leave it at 1)."""
    p, edges = np.asarray(p, float), np.asarray(edges, np.int64)
    L = np.linalg.norm(p[edges[:, 1], :2] - p[edges[:, 0], :2], axis=1)
    if axisym:
        r = p[edges, 1]
        a = 2.0 * np.pi * L[:, None] * (r + r.sum(axis=1)[:, None]) / 6.0
    else:
        a = np.repeat(0.5 * L[:, None], 2, axis=1)
    nodes, inv = np.unique(edges, return_inverse=True)
    return nodes, depth * np.bincount(inv.ravel(), weights=a.ravel(), minlength=len(nodes))
