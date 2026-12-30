"""Windings as sheets: spiral pancakes, and the closed cylinders next to them (terminals, formers).

One sheet per pancake: the mid-surface of the tape wound as an Archimedean spiral,

    r(theta) = r_in + pitch / 2 + pitch theta / (2 pi),   0 <= theta <= 2 pi turns,   z0 <= z <= z0 + height,

``pitch`` the radial distance from one turn to the next (tape plus whatever lies between two wraps). The contact
of a turn with the next one is the contact of the sheet with itself,
``contacts=[dict(regions=(k, k), rho=, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)]``.

Ported from ``striation/pancake3d_geom.py`` (``spiral_sheet``, ``terminal_ring``).
"""

import numpy as np

from ..em3d.mesh import rect_mesh

__all__ = ["cylinder", "racetrack_winding", "spiral_winding", "turn_coordinate"]


def spiral_winding(r_in, pitch, turns, height, n_az, n_z, z0=0.0, ccw=True, theta0=0.0, region=None, cells="tri", offset=0.0):
    """A spiral pancake as a ``SurfaceMesh``: n_az elements per turn along the tape, n_z across its height.
    ccw: the sense in which the radius grows (successive pancakes of a double pancake wind in opposite senses,
    so that the current turns the same way in both when they are joined at the inner turn).
    region: a function of the turn coordinate of each cell (0 at the inner end, ``turns`` at the outer one) and
    of its relative height (0 .. 1) -> region number; default 0 everywhere.
    The triangles are oriented consistently (the normal points inwards for ccw, outwards otherwise).
    offset: the sheet lies this far (m) outside the winding's own line, turn by turn: one tape of a cable of
    several that is wound as one (``coils.Winding`` with a ``Stack``). The turn coordinate stays the winding's.
    Returns the mesh and a dict with the turn coordinate of every node (``s``) and triangle (``s_tri``)."""
    nth = round(turns * n_az)
    th = np.linspace(0.0, 2.0 * np.pi * turns, nth + 1)
    z = np.linspace(z0, z0 + height, n_z + 1)
    sgn = 1.0 if ccw else -1.0

    def wind(q):
        r = r_in + 0.5 * pitch + pitch * q[:, 1] / (2.0 * np.pi) + offset
        phi = theta0 + sgn * q[:, 1]
        return np.column_stack([r * np.cos(phi), r * np.sin(phi), q[:, 0]])

    reg = None
    if region is not None:
        sc = 0.5 * (th[:-1] + th[1:]) / (2.0 * np.pi)
        zc = (0.5 * (z[:-1] + z[1:]) - z0) / height
        reg = np.array([[int(region(s_, u_)) for u_ in zc] for s_ in sc])
    mesh = rect_mesh(z, th, transform=wind, region=reg, cells=cells)  # cells="quad": ``rect_mesh``
    s = turn_coordinate(mesh.p, r_in + offset, pitch)
    return mesh, dict(s=s, s_tri=s[mesh.t].mean(axis=1), pitch=pitch, turns=turns, r_in=r_in, z0=z0, height=height, ccw=ccw)


def racetrack_winding(r_in, straight, pitch, turns, height, n_arc, n_straight, n_z, z0=0.0, ccw=True, region=None, refine=None, cells="tri", offset=0.0, bend=None):
    """A spiral racetrack pancake as a ``SurfaceMesh``: per turn two straights of length ``straight`` along x and
    two half circles about (-+ straight / 2, 0), wound outwards from the radius r_in + pitch / 2 by ``pitch`` per
    turn. The distance from the path's centre line grows linearly along the turn (each stretch by its share of
    the turn's length at the winding's mean radius), so that a turn lies one pitch from the next all the way
    round and the sheet's contact with itself is that of ``spiral_winding``. n_arc elements per half circle,
    n_straight per straight, n_z across the tape's height; the count of elements along the tape is
    round(turns x (2 n_arc + 2 n_straight)).
    ccw, region, z0: as ``spiral_winding`` (the first turn starts at (straight / 2, r, z) and runs towards -x).
    With straight = 0 and n_straight = 0 it is ``spiral_winding(theta0=pi / 2)`` with n_az = 2 n_arc.
    cells: "tri" or "quad" (``rect_mesh``).
    refine: (u0, u1, k): the elements whose middle lies between the shares u0 and u1 of a turn (0 at the start of
    the first straight, 1 at the end of the second half circle; ``info["u_stretch"]`` gives the stretches' ends)
    are cut into k along the tape, in EVERY turn: a mesh that is fine along the tape at one place round the coil
    (a hot spot goes through all turns of a thin winding) and coarse elsewhere. A list of such windows: each
    element is cut by the largest k of the windows it is in.
    offset: as ``spiral_winding``: the sheet this far outside the winding's own line, with the same stations
    along the turn, so that the tapes of a cable lie side by side at one distance all the way round.
    bend: a function (N, 3) -> (N, 3) applied to the nodes of the flat racetrack (``coils.FlaredRacetrack``: its ends
    bent out of the plane); the lengths and the turn coordinate stay the flat racetrack's.
    Returns the mesh and a dict: the turn coordinate of every node (``s``) and triangle (``s_tri``), the length
    along the tape from its inner end at every triangle (``length_tri``, m), the stretch of the turn a triangle
    is on (``stretch_tri``: 0 and 2 the straights at +y and -y, 1 and 3 the half circles at -x and +x), and the
    winding's numbers."""
    if straight < 0.0 or n_arc < 1 or (straight > 0.0) != (n_straight > 0):
        raise ValueError("racetrack_winding: n_arc >= 1, and n_straight > 0 exactly when straight > 0")
    r_mean = r_in + 0.5 * pitch * (turns + 1.0)
    per = 2.0 * straight + 2.0 * np.pi * r_mean
    # one turn: the nodes' share of the turn (u, 0 .. 1) and what they are on
    seg_n = [n_straight, n_arc, n_straight, n_arc]
    seg_u = np.array([straight, np.pi * r_mean, straight, np.pi * r_mean]) / per
    u1, st1 = [], []
    u0 = 0.0
    for k in range(4):
        u1 += list(u0 + seg_u[k] * np.arange(seg_n[k]) / max(seg_n[k], 1))
        st1 += [k] * seg_n[k]
        u0 += seg_u[k]
    n_turn = len(u1)
    nth = round(turns * n_turn)
    idx = np.arange(nth + 1)
    q = idx // n_turn + np.array(u1)[idx % n_turn]  # the turn coordinate of the nodes along the tape
    ub = np.concatenate([[0.0], np.cumsum(seg_u)])
    if refine is not None:
        windows = [refine] if np.ndim(refine[0]) == 0 else list(refine)
        mid = 0.5 * (q[:-1] + q[1:])
        cut = np.ones(len(mid), np.int64)
        for u0, u1r, k in windows:
            u0, u1r, k = float(u0), float(u1r), int(k)
            if not (0.0 <= u0 < u1r <= 1.0 and k >= 1):
                raise ValueError("racetrack_winding: refine=(u0, u1, k) with 0 <= u0 < u1 <= 1 and k >= 1")
            cut = np.maximum(cut, np.where((mid - np.floor(mid) >= u0) & (mid - np.floor(mid) <= u1r), k, 1))
        q = np.concatenate([np.concatenate([q[i] + (q[i + 1] - q[i]) * np.arange(c) / c for i, c in enumerate(cut)]), q[-1:]])
        nth = len(q) - 1
    um = 0.5 * (q[:-1] + q[1:])
    stretch = np.clip(np.searchsorted(ub, um - np.floor(um), side="right") - 1, 0, 3)
    z = np.linspace(z0, z0 + height, n_z + 1)
    sgn = 1.0 if ccw else -1.0

    def centre_line(qq):
        rho = r_in + 0.5 * pitch + pitch * qq + offset
        u = qq - np.floor(qq + 1e-12)
        k = np.clip(np.searchsorted(ub, u + 1e-12, side="right") - 1, 0, 3)
        w = (u - ub[k]) / np.where(seg_u[k] > 0.0, seg_u[k], 1.0)  # 0 .. 1 along the stretch
        x = np.where(k == 0, 0.5 * straight - w * straight, np.where(k == 2, -0.5 * straight + w * straight, 0.0))
        ang = np.where(k == 1, 0.5 * np.pi + w * np.pi, np.where(k == 3, -0.5 * np.pi + w * np.pi, 0.0))
        cx = np.where(k == 1, -0.5 * straight, 0.5 * straight)
        arc = (k == 1) | (k == 3)
        X = np.where(arc, cx + rho * np.cos(ang), x)
        Y = np.where(arc, rho * np.sin(ang), np.where(k == 0, rho, -rho))
        return X, sgn * Y

    def wind(pq):
        X, Y = centre_line(pq[:, 1])
        flat = np.column_stack([X, Y, pq[:, 0]])
        return flat if bend is None else bend(flat)

    reg = None
    if region is not None:
        sc = 0.5 * (q[:-1] + q[1:])
        zc = (0.5 * (z[:-1] + z[1:]) - z0) / height
        reg = np.array([[int(region(s_, u_)) for u_ in zc] for s_ in sc])
    mesh = rect_mesh(z, q, transform=wind, region=reg, cells=cells)
    s = np.repeat(q, n_z + 1)
    per_cell = 4 if cells == "quad" else 2  # triangles per cell (``rect_mesh``); a cell's centre node has its corners' mean
    centre = lambda v: np.concatenate([v, v[mesh.tied_corners].mean(axis=1)])
    # length along the tape at the nodes' stations, from the polyline of the centre line
    X, Y = centre_line(q)
    L = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    Ln = centre(np.repeat(L, n_z + 1))
    s = centre(s)
    cell = np.repeat(np.arange(nth), per_cell * n_z)  # rect_mesh: the triangles row by row along the tape
    return mesh, dict(s=s, s_tri=s[mesh.t].mean(axis=1), length_tri=Ln[mesh.t].mean(axis=1), stretch_tri=stretch[cell], tri_per_cell=per_cell, pitch=pitch, turns=turns, r_in=r_in,
                      straight=straight, z0=z0, height=height, ccw=ccw, length=float(L[-1]), elements_per_turn=n_turn, u_stretch=ub, elements_along=nth)  # fmt: skip


def turn_coordinate(p, r_in, pitch):
    """Turn number (0 at the inner end) of points on a spiral of ``spiral_winding``, from their radius."""
    return (np.hypot(p[:, 0], p[:, 1]) - r_in - 0.5 * pitch) / pitch


def cylinder(radius, z, n_az, outward=True):
    """A closed cylinder as nodes (N, 3) and triangles (M, 3): n_az elements around, nodes at the heights z.
    For bodies that are not part of the current model (a terminal tube in a heat model): no ``SurfaceMesh``,
    no seam to manage."""
    z = np.asarray(z, float)
    th = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
    TH, Z = np.meshgrid(th, z, indexing="ij")
    p = np.column_stack([radius * np.cos(TH).ravel(), radius * np.sin(TH).ravel(), Z.ravel()])
    nz = len(z)
    idx = lambda i, k: (i % n_az) * nz + k
    t = np.array([tri for i in range(n_az) for k in range(nz - 1)
                  for tri in ((idx(i, k), idx(i + 1, k), idx(i + 1, k + 1)), (idx(i, k), idx(i + 1, k + 1), idx(i, k + 1)))])  # fmt: skip
    return p, (t if outward else t[:, [0, 2, 1]])


