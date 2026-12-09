"""A state carried from one mesh of a surface to another (docs/dev/ADAPTIVE_HOT_SPOT.md): what a run needs to
go on on a mesh that is finer where its hot spots have shown.

Both meshes lie on the same surface and share a chart, coordinates in which both are flat (as
``quench.mesh_transfer``: height and length along a winding). Nodal functions go over by their L2 projection in
the chart, from the overlap integrals of the two triangulations (``mortar.overlap_matrices``): exact where the
new mesh subdivides the old one triangle by triangle, the best fit otherwise.

    nodal_projection    the projection of nodal P1 functions, old mesh to new
    state_transfer      the state of a ``Model3D`` (stream function, psi, potential) on another model
    heat_transfer       the temperatures of a ``quench.Conduction`` on another, by the enthalpy, with the book
    hot_windows         the stretches of a coordinate along the tape that an indicator marks
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import mortar

__all__ = ["heat_transfer", "hot_windows", "nodal_projection", "state_transfer"]


def nodal_projection(chart_old, t_old, chart_new, t_new, tol=1e-6):
    """The L2 projection of nodal P1 functions on the triangles t_old (nodes with chart coordinates chart_old,
    (n_old, 2)) to nodal P1 functions on t_new (chart_new, (n_new, 2)): a function g (n_old,) or (n_old, k) ->
    (n_new,) or (n_new, k), M' f = B g with M' the new mesh's mass matrix and B_ij = int N'_i N_j. New nodes
    that no triangle of t_new uses get zero. The integral of a function is kept: sum_i m'_i f_i = sum_j m_j g_j
    with the nodal areas (the mass matrices' row sums), for any two meshes that cover the same chart area.

    Raises if a new triangle is not covered by the old mesh to ``tol`` of its chart area."""
    t_old, t_new = np.asarray(t_old, np.int64), np.asarray(t_new, np.int64)
    chart_old, chart_new = np.asarray(chart_old, float), np.asarray(chart_new, float)
    n_old, n_new = len(chart_old), len(chart_new)
    Mkk, Mkl, _, q = mortar.overlap_matrices(n_new + n_old, t_new, t_old + n_new, chart_new[t_new], chart_old[t_old])
    X = chart_new[t_new]
    area = 0.5 * np.abs((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
    cover = np.bincount(q["tk"], weights=q["w"], minlength=len(t_new))
    if len(t_new) and np.max(np.abs(cover / area - 1.0)) > tol:
        raise ValueError(f"nodal_projection: the old mesh covers {np.min(cover / area):.6f} to {np.max(cover / area):.6f} of a new triangle's chart area: the two "
                         "meshes are not on the same surface in this chart")  # fmt: skip
    M = Mkk[:n_new, :n_new].tocsc()
    B = Mkl[:n_new, n_new:].tocsr()
    used = np.zeros(n_new, bool)
    used[t_new.ravel()] = True
    lu = spla.splu((M + sp.diags((~used).astype(float))).tocsc())

    def project(g):
        return lu.solve(B @ np.asarray(g, float))

    project.nodal_area_new, project.nodal_area_old = np.asarray(M.sum(axis=1)).ravel(), np.asarray(B.sum(axis=0)).ravel()
    return project


def _fit(A, f):
    """The unknowns whose nodal function A x is closest to f (least squares; the smallest ones where A has a
    null space, a gauge)."""
    if A.shape[1] == 0:
        return np.zeros(0)
    return spla.lsqr(A, f, atol=1e-14, btol=1e-14, iter_lim=20 * max(A.shape))[0]


def state_transfer(model, x, new_model, chart, new_chart, tol=1e-6):
    """The state x of ``model`` as a state of ``new_model``, a model of the same conductors on another mesh of
    the same surfaces: the stream function, psi and the electric potential at the new nodes are the L2
    projections of the old ones (``nodal_projection``; chart, new_chart: (nodes, 2) for the two meshes), and the
    new unknowns are fitted to them. The terminals' currents are carried as they are. On a new mesh that
    subdivides the old one the current density, and with it the field, the energy and every terminal's current,
    are unchanged; otherwise they change by what the old mesh's functions cannot be on the new one.

    Sheets only (no volume conductor); the two models have the same terminals, and electrodes of the same names."""
    if model.vol is not None or new_model.vol is not None:
        raise NotImplementedError("state_transfer: a volume conductor")
    if model.nt != new_model.nt:
        raise ValueError(f"state_transfer: the models have {model.nt} and {new_model.nt} terminals")
    P = nodal_projection(chart, model.mesh.t, new_chart, new_model.mesh.t, tol=tol)
    a, b, n = new_model.nT, new_model.nT + new_model.npsi, new_model.N
    y = np.zeros(n + new_model.nt)
    y[n:] = x[model.N :]
    y[:a] = _fit(new_model.Q[:, :a], P(model.Q @ x) - new_model.Q[:, n:] @ y[n:])
    if new_model.npsi:
        y[a:b] = _fit(new_model.Ppsi[:, a:b], P(model.Ppsi @ x))
    if new_model.nV:
        y[b:n] = _fit(new_model.PV[:, b:n], P(model.PV @ x))
        old = {el["name"]: el for el in model.electrodes if not el["ground"]}
        for el in new_model.electrodes:  # an electrode on triangles: its potential is an unknown of its own
            if not el["ground"] and new_model.PV[:, b + el["column"]].nnz == 0:
                if el["name"] not in old:
                    raise ValueError(f"state_transfer: the old model has no electrode {el['name']!r}")
                y[b + el["column"]] = x[model.nT + model.npsi + old[el["name"]]["column"]]
    return y


def heat_transfer(old, new, charts, tol=1e-6):
    """The temperatures of the heat model ``old`` (a ``quench.Conduction`` after a run) put on ``new``, the heat
    model of the same conductors on another mesh, and the books carried over.

    charts: {region: (chart of old's heat nodes (old.heat.N, 2), chart of new's (new.heat.N, 2))} for every
    region with a shell; rows of nodes that are not the region's are not read. What goes over is the shell's
    ENTHALPY per volume at the nodes, by ``nodal_projection``, and the new temperature is its inverse: the
    heat stored is then kept, where a projection of the temperature would lose or make heat wherever c_v is
    steep. What is left (the two meshes' areas differ on a curved surface; capacities of contact layers) is
    booked: ``new.energy["transfer"]`` (J) is the heat the new model holds more than the old one did.
    Nodes of ``new`` outside the shells given keep their starting temperature."""
    Tn = new.Tn.copy()
    for r, (c_old, c_new) in charts.items():
        bo, bn = old.shells[r], new.shells[r]
        P = nodal_projection(c_old, bo.el, c_new, bn.el, tol=tol)
        h = P(bo.law.h(old.Tn))
        Tn[bn.nodes] = bn.law.T_of_h(h[bn.nodes])
    new.Tn = Tn
    new.energy = dict(old.energy)
    new.energy["transfer"] = old.energy.get("transfer", 0.0) + float(new.heat.H(Tn).sum() - old.heat.H(old.Tn).sum())
    return new


def hot_windows(coord, value, level, margin=0.0, merge=0.0, period=None):
    """The stretches of a coordinate that are marked: coord (n,) of the elements (length along the tape, or the
    share of a turn), value (n,) their indicator; marked is value > level. Each marked element's coordinate is
    widened by ``margin`` to either side, and stretches closer than ``merge`` are joined. period: the coordinate
    is taken modulo it first (the share of a turn: all turns fall on each other), and the windows are clipped
    to 0 .. period. Returns a list of (c0, c1), in ascending order; empty when nothing is marked."""
    c = np.asarray(coord, float)[np.asarray(value) > level]
    if period is not None:
        c = np.mod(c, period)
    if not len(c):
        return []
    c = np.sort(c)
    out = [[c[0] - margin, c[0] + margin]]
    for v in c[1:]:
        if v - margin <= out[-1][1] + merge:
            out[-1][1] = v + margin
        else:
            out.append([v - margin, v + margin])
    if period is not None:
        out = [[max(0.0, a), min(float(period), b)] for a, b in out]
    return [(float(a), float(b)) for a, b in out]
