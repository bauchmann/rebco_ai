"""An ``IronMesh`` from outlines: closed polygons with holes, a material each, meshed with gmsh (the ``mesh`` extra).

The polygons' edges become edges of the mesh, none is divided: whoever draws the outline decides how fine the
boundary is (curves are polygons already), and the triangles grow from there to ``h_max`` inside. What is boundary follows
from the mesh itself: an edge of one triangle only is iron to air, unless it lies on a symmetry line. So areas that
share an outline are one body, whatever their materials, if they have the same points along it.
"""

import numpy as np

from .iron import IronMesh

__all__ = ["mesh_outlines"]


def mesh_outlines(areas, h_max, mirror_x=0, mirror_y=0, tol=None):
    """areas: a list of (outline, holes, region): outline (n, 2) and every hole (n, 2) the corners of a closed polygon,
    without the first repeated, in either sense; region an integer (a material). h_max: the largest triangle side inside.
    mirror_x: the parity of the potential under x -> -x if the line x = 0 is a symmetry line of the model: +1 even (the
    field crosses it at right angles), -1 odd (the field runs along it: its nodes are held at A = 0), 0: it is not one.
    mirror_y: the same for y = 0. tol: points closer than this are one (default 1e-7 of the size)."""
    import gmsh

    size = max(float(np.ptp(np.vstack([a[0] for a in areas]), axis=0).max()), 1e-300)
    tol = 1e-7 * size if tol is None else float(tol)
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(interruptible=False)
    before = None if own else gmsh.model.getCurrent()
    gmsh.model.add("outlines")
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        g = gmsh.model.geo
        P, Pxy, E = {}, [], {}

        def point(q):
            """The gmsh point at q: an existing one within tol (looked up in the neighbouring cells too)."""
            i, j = int(np.floor(q[0] / tol)), int(np.floor(q[1] / tol))
            for a in (0, -1, 1):
                for b in (0, -1, 1):
                    k = P.get((i + a, j + b))
                    if k is not None and np.hypot(*(Pxy[k - 1] - q)) <= tol:
                        return k
            P[i, j] = g.addPoint(float(q[0]), float(q[1]), 0.0)
            Pxy.append(np.array(q, float))
            return P[i, j]

        def loop(poly):
            ids = [point(q) for q in np.asarray(poly, float)]
            ids = [a for a, b in zip(ids, ids[1:] + ids[:1], strict=True) if a != b]
            if len(ids) < 3:
                raise ValueError("an outline needs three different points")
            lines = []
            for a, b in zip(ids, ids[1:] + ids[:1], strict=True):
                if (b, a) in E:
                    lines.append(-E[b, a])
                else:
                    if (a, b) not in E:
                        E[a, b] = g.addLine(a, b)
                    lines.append(E[a, b])
            return g.addCurveLoop(lines)

        tags = [(g.addPlaneSurface([loop(o), *[loop(h) for h in holes]]), int(r)) for o, holes, r in areas]
        g.synchronize()
        for e in E.values():
            gmsh.model.mesh.setTransfiniteCurve(e, 2)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(h_max))
        gmsh.model.mesh.generate(2)
        nt, xyz, _ = gmsh.model.mesh.getNodes()
        p = np.asarray(xyz, float).reshape(-1, 3)[:, :2]
        at = np.full(int(nt.max()) + 1, -1)
        at[nt.astype(int)] = np.arange(len(nt))
        tri, region = [], []
        for s, r in tags:
            _, nodes = gmsh.model.mesh.getElementsByType(2, s)
            t = at[np.asarray(nodes, int)].reshape(-1, 3)
            if not len(t):
                raise ValueError("gmsh made no triangles in an area: its outline crosses itself or a hole leaves it")
            tri.append(t)
            region.append(np.full(len(t), r))
    finally:
        gmsh.model.remove()
        if own:
            gmsh.finalize()
        elif before:
            gmsh.model.setCurrent(before)
    tri, region = np.vstack(tri), np.concatenate(region)
    used, tri = np.unique(tri, return_inverse=True)
    p, tri = p[used], tri.reshape(-1, 3)
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    free = edges[count == 1]
    held = np.zeros(len(p), bool)
    for parity, c in ((mirror_x, 0), (mirror_y, 1)):
        if parity:
            on = np.abs(p[:, c]) <= 10.0 * tol
            p[on, c] = 0.0
            if p[:, c].min() < 0.0 < p[:, c].max():
                raise ValueError(f"the iron lies on both sides of the symmetry line {'xy'[c]} = 0")
            free = free[~(on[free[:, 0]] & on[free[:, 1]])]
            if parity < 0:
                held |= on
    return IronMesh(p, tri, free, np.nonzero(held)[0], region=region)
