"""Square plate in a perpendicular field: triangles (alternating diagonals) against the cheap quadrilateral
(criss-cross of four triangles per cell, the centre slaved to the mean of its corners: the bilinear function's
P1 interpolant), same unknowns. docs/dev/QUAD_SHEETS.md section 6.

    python quad_against_triangles.py 8,16,32 tri,quad,cross [ohmic]

tri: ``rect_mesh`` (two triangles per cell, diagonals alternating); quad: the stand-in; cross: the criss-cross with
free centres (more unknowns). Prints the moment and the loss at three times of a field ramp."""
import sys
import time

import numpy as np
import scipy.sparse as sp

from rebco_ai.em3d import MU0, Model3D, SurfaceMesh, rect_mesh
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import Ohmic, PowerLaw


def crisscross(xe, ye, slave=True):
    Nx, Ny = len(xe) - 1, len(ye) - 1
    X, Y = np.meshgrid(xe, ye)
    nodes = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    idx = lambda i, j: j * (Nx + 1) + i
    n0 = len(nodes)
    cen, tris, corners = [], [], []
    for j in range(Ny):
        for i in range(Nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            m = n0 + len(cen)
            cen.append(nodes[[a, b, c, d]].mean(axis=0))
            corners.append((a, b, c, d))
            tris += [(a, b, m), (b, c, m), (c, d, m), (d, a, m)]
    mesh = SurfaceMesh(np.vstack([nodes, cen]), np.array(tris))
    if slave:
        cols = np.array([mesh.Q[n0 + k].indices[0] for k in range(len(cen))])
        Qc = mesh.Q.tocsr()
        rows = sp.vstack([Qc[:n0]] + [0.25 * (Qc[a] + Qc[b] + Qc[c] + Qc[d]) for a, b, c, d in corners]).tocsc()
        keep = np.setdiff1d(np.arange(mesh.ndof), cols)
        assert cols.max() < mesh.n_int
        mesh.Q = rows[:, keep].tocsr()
        mesh.n_int -= len(cols); mesh.nfree -= len(cols); mesh.ndof -= len(cols)
        mesh.Qstrand = mesh.Qstrand.tocsc()[:, keep].tocsr()
    return mesh

a, Kc = 1.0, 1.0
law = Ohmic(2.0 * MU0) if len(sys.argv) > 3 and sys.argv[3] == "ohmic" else PowerLaw(KcConst(Kc), n=25.0, Ec=MU0)
B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.5)])
for n in [int(v) for v in sys.argv[1].split(",")]:
    xe = np.linspace(-a, a, n + 1)
    for kind in sys.argv[2].split(","):
        mesh = rect_mesh(xe, xe) if kind == "tri" else crisscross(xe, xe, slave=(kind == "quad"))
        t0 = time.perf_counter()
        m = Model3D(mesh, law)
        out = m.run(B, 0.5, record=[0.1, 0.25, 0.5], dt_max=0.01, scheme="euler")
        print(f"{kind:5s} n={n:3d} unknowns {m.N:5d} triangles {mesh.Ne:6d}  m_z " + " ".join(f"{r['m'][2]:.5f}" for r in out) + "  Q " + " ".join(f"{r['Q']:.5e}" for r in out) + f"  {time.perf_counter()-t0:.1f} s rej {m.nrej}", flush=True)
