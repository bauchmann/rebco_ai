"""A cable whose tapes change places, carried along a winding's path (``docs/dev/COIL_INTERFACE.md`` step 3, the part
left open after the stack): a Roebel cable, a T^2 cable or helical tapes on a core as ``conductors.tape_cables``
makes them, straight and one period long, laid along an open path.

The straight cable has its own coordinates: z along the cable, x across the tapes' width and y along their stacking
(``ribbon_strands``; for helical tapes x and y are the core's cross-section). The path has a frame at every length
s along its line: the position r, the unit tangent t and the unit vector b across the tape (``coils.paths``). A
point (x, y, z) of the cable goes to

    r(z) + (x - x0) b(z) + (y - y0) t(z) x b(z),

(x0, y0) the middle of the cable's cross-section (of its nodes' bounding box), which thereby lies on the path's
line. A stack's tapes lie along t x b too (``Winding``), so a ``Stack`` and a cable are placed alike, and the
triangles keep their orientation ((b, t x b, t) is right-handed). The cross-section is carried rigidly: lengths
along a tape change by the factor 1 - (curvature of the path towards the tape's place), as in any bent cable.

The period is the cable's and is not stretched: the path's length has to be a whole number of periods (to 1e-6,
within which the stations are scaled so that the last one is the path's end), and the periods are laid one after
the other with the seam of one merged into the start of the next. The winding is then open: the tapes begin at the
path's start and end at its end, where the terminals are, and nothing is endless."""

import numpy as np

from ..em3d.mesh import SurfaceMesh

__all__ = ["cable_along"]


def cable_along(path, cable):
    """(mesh, info) of ``cable`` (a ``conductors.tape_cables.TapeCable`` with its mesh of one period along z) laid
    along ``path`` (an open path with ``frame(lengths) -> (r, t, b)`` and ``length``: ``Straight``, ``Spline``, ``Route``).

    mesh: its nodes are the cable's, period after period, without the seam's doubles; its regions the cable's,
    numbered from 0 in their order (``info["regions"]``: the cable's own number of each).
    info: ``periods``; the turn coordinate, the share of the path's length, of every node (``s``) and triangle
    (``s_tri``); ``length_tri`` (m, along the path's line) and ``length``; ``tape_of_tri`` and ``direction`` (the
    unit vector along each triangle's tape) where the cable's generator gives them; ``pitch`` and ``turns`` of
    the path."""
    m = getattr(cable, "mesh", None)
    Lp = getattr(cable, "period", None)
    if m is None or Lp is None or getattr(cable, "axis", 2) != 2:
        raise NotImplementedError(f"{type(cable).__name__} along a path: it needs the cable's mesh of one period along z (a meander pair runs along y and has no cable period)")
    if not hasattr(path, "frame") or getattr(path, "turns", None) != 1:
        raise NotImplementedError(f"{type(cable).__name__} on a {type(path).__name__} is not built: its tapes change places along the cable, and such a cable is carried along an open path that "
                                  "gives its frame at every length (Straight, Spline, Route) only. A Stack(tape, N, d) is wound on every path")  # fmt: skip
    if len(m.tied):
        raise NotImplementedError("a cable of quadrilateral cells along a path is not built")
    Lp, length = float(Lp), float(path.length)
    nper = round(length / Lp)
    if nper < 1 or abs(length / Lp - nper) > 1e-6 * nper:
        near = ", ".join(f"{k * Lp:.9g}" for k in (max(nper, 1), max(nper, 1) + 1))
        raise ValueError(f"the path is {length:.9g} m long and the cable's period {Lp:.9g} m: {length / Lp:.6f} periods. A cable is laid in whole periods and is not stretched: "
                         f"make the path {near} m long, or the period {length / max(nper, 1):.9g} m")  # fmt: skip
    ez = np.array([0.0, 0.0, 1.0])
    slave, master = m.merge[:, 0], m.merge[:, 1]
    step = m.p[slave] - m.p[master]
    if len(step) and np.allclose(step, -Lp * ez, rtol=0, atol=1e-9 * Lp):
        slave, master = master, slave
    elif not len(step) or not np.allclose(step, Lp * ez, rtol=0, atol=1e-9 * Lp) or np.isin(slave, master).any():
        raise NotImplementedError(f"{type(cable).__name__}: its mesh is not one period with a seam (every merged pair of nodes one period apart along z)")
    # the periods one after the other: the seam's nodes at the end of one are the first nodes of the next
    idx = np.arange(nper * m.N).reshape(nper, m.N)
    for k in range(nper - 1):
        idx[k, slave] = idx[k + 1, master]
    used, new = np.unique(idx, return_inverse=True)
    new = new.reshape(nper, m.N)
    k_of, i_of = np.divmod(used, m.N)
    x0, y0 = 0.5 * (m.p[:, :2].min(axis=0) + m.p[:, :2].max(axis=0))
    z = (m.p[i_of, 2] + k_of * Lp) * (length / (nper * Lp))
    r, t, b = path.frame(z)
    out = np.cross(t, b)
    nodes = r + (m.p[i_of, 0] - x0)[:, None] * b + (m.p[i_of, 1] - y0)[:, None] * out
    tris = np.vstack([new[k][m.t] for k in range(nper)])
    regions, rank = np.unique(m.region, return_inverse=True)
    mesh = SurfaceMesh(nodes, tris, np.tile(rank, nper))
    zt = z[tris].mean(axis=1)
    info = dict(periods=nper, regions=[int(r) for r in regions], s=z / length, s_tri=zt / length, length_tri=zt, length=length, pitch=path.pitch, turns=path.turns, centre=(float(x0), float(y0)))
    src = cable.info_mesh
    if "tape_of_tri" in src:
        info["tape_of_tri"] = np.tile(src["tape_of_tri"], nper)
    if "direction" in src:  # a vector of the cable's frame at the triangle's place along the path
        d = np.tile(src["direction"], (nper, 1))
        _, tc, bc = path.frame(zt)
        info["direction"] = d[:, :1] * bc + d[:, 1:2] * np.cross(tc, bc) + d[:, 2:] * tc
    return mesh, info
