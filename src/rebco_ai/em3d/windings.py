"""Windings as sheets: spiral pancakes, and the closed cylinders next to them (terminals, formers).

One sheet per pancake: the mid-surface of the tape wound as an Archimedean spiral,

    r(theta) = r_in + pitch / 2 + pitch theta / (2 pi),   0 <= theta <= 2 pi turns,   z0 <= z <= z0 + height,

``pitch`` the radial distance from one turn to the next (tape plus whatever lies between two wraps). The contact
of a turn with the next one is the contact of the sheet with itself,
``contacts=[dict(regions=(k, k), rho=, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)]``.

Ported from ``striation/pancake3d_geom.py`` (``spiral_sheet``, ``terminal_ring``).
"""

import numpy as np

from .mesh import rect_mesh

__all__ = ["cylinder", "spiral_winding", "turn_coordinate"]


def spiral_winding(r_in, pitch, turns, height, n_az, n_z, z0=0.0, ccw=True, theta0=0.0, region=None):
    """A spiral pancake as a ``SurfaceMesh``: n_az elements per turn along the tape, n_z across its height.
    ccw: the sense in which the radius grows (successive pancakes of a double pancake wind in opposite senses,
    so that the current turns the same way in both when they are joined at the inner turn).
    region: a function of the turn coordinate of each cell (0 at the inner end, ``turns`` at the outer one) and
    of its relative height (0 .. 1) -> region number; default 0 everywhere.
    The triangles are oriented consistently (the normal points inwards for ccw, outwards otherwise).
    Returns the mesh and a dict with the turn coordinate of every node (``s``) and triangle (``s_tri``)."""
    nth = round(turns * n_az)
    th = np.linspace(0.0, 2.0 * np.pi * turns, nth + 1)
    z = np.linspace(z0, z0 + height, n_z + 1)
    sgn = 1.0 if ccw else -1.0

    def wind(q):
        r = r_in + 0.5 * pitch + pitch * q[:, 1] / (2.0 * np.pi)
        phi = theta0 + sgn * q[:, 1]
        return np.column_stack([r * np.cos(phi), r * np.sin(phi), q[:, 0]])

    reg = None
    if region is not None:
        sc = 0.5 * (th[:-1] + th[1:]) / (2.0 * np.pi)
        zc = (0.5 * (z[:-1] + z[1:]) - z0) / height
        reg = np.array([[int(region(s_, u_)) for u_ in zc] for s_ in sc])
    mesh = rect_mesh(z, th, transform=wind, region=reg)
    s = turn_coordinate(mesh.p, r_in, pitch)
    return mesh, dict(s=s, s_tri=s[mesh.t].mean(axis=1), pitch=pitch, turns=turns, r_in=r_in, z0=z0, height=height, ccw=ccw)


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


