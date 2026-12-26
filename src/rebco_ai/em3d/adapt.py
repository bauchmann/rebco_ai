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

A mesh that follows a front (docs/dev/HP_ADAPTIVE.md, stage A): a run in segments, each on the meshes that the
indicator asked for, refined ahead of what moves and coarsened behind it, the state carried at every switch.

    change_per_cell     the indicator: how much a quantity changes along the tape over one cell of the base mesh
    new_windows         what the monitor asks: the windows the indicator wants now, or None while the mesh fits
    run_following       the run
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..linalg.factor import splu
from . import mortar

__all__ = ["change_per_cell", "heat_transfer", "hot_windows", "new_windows", "nodal_projection", "run_following", "state_transfer"]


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
    lu = splu((M + sp.diags((~used).astype(float))).tocsc())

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


def change_per_cell(value, station, along, h_base, scale=1.0, tape=None, kind="bend", cell=None):
    """The indicator of a mesh that follows a front: per station (a row of elements across the tape), how much a
    quantity changes along the tape over one cell of the BASE mesh, in units of ``scale``.

    kind "bend" (default): the change of the SLOPE over a base cell times the cell's length, h_base^2 |f''|:
    what first-order elements of the base size cannot represent. A front has it; a steady slope behind a front
    does not, and is left coarse. kind "slope": the change of the value itself, h_base |f'|: marks every stretch
    in which the quantity varies, smooth or not.
    value (ne,): per element (a temperature, a current density). station (ne,): the element's station, 0 .. ns-1.
    along (ns,): the stations' coordinate along the tape. h_base: the base mesh's cell length there, a number or
    (ns,), in the units of ``along``. scale: a number or (ns,) (for a superconductor: the margin to current
    sharing, so that 1 is "the margin is used up within one base cell"). tape (ns,): stations of different tapes
    are not compared. A station's value is the mean of its elements'; a station gets the larger of its own
    number and its neighbours' (both sides of a kink are marked). Derivatives are taken, not differences
    between neighbours, so the number does not fall when the mesh is refined: what was refined at ``refine`` is
    not coarsened again merely for being fine.
    cell (ns,): the base cell a station is in. With it the stations of a cell are averaged first and the
    derivatives are taken between base cells, whatever the mesh: the number is then the same on every mesh
    up to what the meshes resolve, and the temperatures' scatter between fine stations (second differences
    multiply it by the square of the cut) does not reach it. Give it whenever cells are cut."""
    if kind not in ("bend", "slope"):
        raise ValueError("change_per_cell: kind is 'bend' or 'slope'")
    station = np.asarray(station, np.int64)
    ns = len(along)
    v = np.bincount(station, weights=np.asarray(value, float), minlength=ns) / np.maximum(np.bincount(station, minlength=ns), 1)
    along = np.asarray(along, float)
    if cell is not None:  # the same on the base cells, and back to their stations
        cell = np.asarray(cell, np.int64)
        nc, cnt = int(cell.max()) + 1, np.maximum(np.bincount(cell), 1)
        mean = lambda a: np.bincount(cell, weights=np.broadcast_to(np.asarray(a, float), (ns,)), minlength=nc) / cnt
        first = np.zeros(nc, np.int64)
        first[cell[::-1]] = np.arange(ns)[::-1]
        g = change_per_cell(mean(v), np.arange(nc), mean(along), mean(h_base), mean(scale), None if tape is None else np.asarray(tape)[first], kind)
        return g[cell]
    tape = np.zeros(ns, np.int64) if tape is None else np.asarray(tape)
    o = np.lexsort((along, tape))
    ds = np.diff(along[o])
    ok = (np.diff(tape[o]) == 0) & (ds > 0)
    slope = np.where(ok, np.diff(v[o]) / np.where(ds > 0, ds, 1.0), 0.0)
    h = np.broadcast_to(np.asarray(h_base, float), (ns,))
    g = np.zeros(ns)
    if kind == "slope":
        np.maximum.at(g, o[:-1], np.abs(slope))
        np.maximum.at(g, o[1:], np.abs(slope))
        return g * h / np.asarray(scale, float)
    if ns < 3:
        return g
    bend = np.where(ok[1:] & ok[:-1], np.abs(np.diff(slope)) / (0.5 * (ds[1:] + ds[:-1]) + 1e-300), 0.0)  # at o[1:-1]
    for sl in (o[:-2], o[1:-1], o[2:]):
        np.maximum.at(g, sl, bend)
    return g * h * h / np.asarray(scale, float)


def _snap(windows, grid, domain):
    """Windows widened to the lines of ``grid`` (the base cells' ends; None: as they are), clipped to the domain
    and joined where they touch."""
    out = []
    for a, b in windows:
        if grid is not None:
            g = np.asarray(grid, float)
            a = g[max(np.searchsorted(g, a + 1e-12 * (1.0 + abs(a)), side="right") - 1, 0)]
            b = g[min(np.searchsorted(g, b - 1e-12 * (1.0 + abs(b)), side="left"), len(g) - 1)]
        a, b = max(a, domain[0]), min(b, domain[1])
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def _inside(u, windows, shrink=0.0, domain=None):
    """Which of the coordinates u lie in a window, at least ``shrink`` from its ends (an end that is the
    domain's is not an end: nothing can leave there)."""
    u = np.asarray(u, float)
    ok = np.zeros(len(u), bool)
    for a, b in windows:
        lo = a if domain is not None and a <= domain[0] else a + shrink
        hi = b if domain is not None and b >= domain[1] else b - shrink
        ok |= (u >= lo) & (u <= hi)
    return ok


def new_windows(u, indicator, windows, refine=1.0, coarsen=0.5, margin=0.0, guard=None, fraction=0.3, grid=None, domain=None, period=None):
    """The monitor of a mesh that follows a front. u, indicator (ns,): the stations' window coordinate and their
    indicator (``change_per_cell``); windows: the stretches [(u0, u1)] that are fine now. Returns the windows to
    switch to, or None while the mesh fits.

    A switch is asked for when a station above ``refine`` is outside the fine windows or within ``guard`` of
    the end of one (default margin / 2: the front is about to leave it), or when more than ``fraction`` of the
    fine stations lie outside what is wanted now (the front has left them behind). Wanted: the stations above
    ``coarsen`` (< refine: what was refined is kept until it is clearly smooth), widened by ``margin`` and to
    the lines of ``grid``. period: as ``hot_windows``. None also when the wanted windows are the present ones."""
    u, ind = np.asarray(u, float), np.asarray(indicator, float)
    if period is not None:
        u = np.mod(u, period)
        domain = (0.0, float(period)) if domain is None else domain
    domain = (float(u.min()), float(u.max())) if domain is None else domain
    guard = 0.5 * margin if guard is None else guard
    want = _snap(hot_windows(u, ind, coarsen, margin=margin, merge=margin), grid, domain)
    same = len(want) == len(windows) and all(abs(a - c) + abs(b - d) <= 1e-9 * (1.0 + abs(c) + abs(d)) for (a, b), (c, d) in zip(want, windows, strict=True))
    if same:
        return None
    hot = ind > refine
    if hot.any() and not _inside(u[hot], windows, guard, domain).all():
        return want
    fine = _inside(u, windows)
    if fine.any() and (fine & ~_inside(u, want)).sum() > fraction * fine.sum():
        return want
    return None


def run_following(build, t_end, run, k=4, value=None, scale=1.0, kind="bend", refine=1.0, coarsen=0.5, margin=0.0, guard=None, fraction=0.3, windows=(),
                  t_start=0.0, x0=None, min_steps=2, max_switches=200, on_switch=None, verbose=False):  # fmt: skip
    """A run on meshes that follow what moves along the tape (docs/dev/HP_ADAPTIVE.md, stage A): segments of
    ``Model3D.run``, each on the meshes that ``build`` makes for the windows asked, with the state and the
    temperatures carried at every switch (``state_transfer``, ``heat_transfer``) and the energies they change
    booked.

    build(windows) -> a stage, a dict: ``model`` (the ``Model3D``), ``thermal`` (its ``quench.Conduction``, or
    absent), ``chart`` ((nodes, 2): the model's nodes in a chart that all stages share), ``heat_charts``
    ({region: chart of the heat nodes}, with thermal), ``station`` ((ne,): the row across the tape an element
    is in), ``along`` and ``u`` ((ns,): the stations' coordinate along the tape, and the coordinate the windows
    are in; the same unless tapes or turns share windows), ``h_base`` (the base mesh's cell length, a number or
    (ns,), units of along), and optionally ``cell`` ((ns,): the base cell of a station, ``change_per_cell``), ``tape`` (ns,), ``grid`` (the base cells' ends in u), ``domain``
    ((u0, u1)), ``period``. windows: [(u0, u1, k)], cells in them cut into k along the tape; [] is the base mesh.
    run: the arguments of ``Model3D.run`` for every segment (B, currents, record, dt_max, lte, ...).
    value: (stage, x) -> (ne,), what the indicator watches (default: the elements' temperature); scale: a number,
    or (stage) -> (ns,); kind: ``change_per_cell``. refine, coarsen, margin, guard, fraction: ``new_windows`` (margin and guard in units of
    u). min_steps: steps a segment takes before the monitor is asked. on_switch: (segment dict) -> None.

    Returns a dict: ``records`` (every segment's, each with ``segment``), ``segments`` (per segment: t0, t1,
    windows, triangles, unknowns, steps, the model's books ``last``), ``stage``, ``x``, ``t``, ``stopped``, and
    ``energy``: ``magnetic_transfer`` (J, what the magnetic energy gained at the switches, summed) and
    ``heat_transfer`` (J, the same for the heat stored; also in ``thermal.energy["transfer"]``)."""
    run = dict(run)
    B = run.pop("B", None)
    user_stop = run.pop("stop", None)
    win = [(float(a), float(b)) for a, b, *_ in windows]
    stage = build([(a, b, k) for a, b in win])
    x, t, dt = x0, float(t_start), run.pop("dt_start", None)
    net_state = run.pop("network_state", None)
    out = dict(records=[], segments=[], energy=dict(magnetic_transfer=0.0, heat_transfer=0.0), stopped=None)
    for iseg in range(max_switches + 1):
        model, th = stage["model"], stage.get("thermal")
        ask = {}

        def monitor(m, xx, tt, stage=stage, th=th, ask=ask, win=win, last=iseg == max_switches):
            why = user_stop(m, xx, tt) if user_stop is not None else None
            if why:
                return why
            ask["steps"] = ask.get("steps", 0) + 1
            if ask["steps"] < min_steps or last:
                return None
            v = th.T_elem[: m.mesh.Ne] if value is None else value(stage, xx)
            ind = change_per_cell(v, stage["station"], stage["along"], stage["h_base"], scale(stage) if callable(scale) else scale, stage.get("tape"), kind, stage.get("cell"))
            w = new_windows(stage["u"], ind, win, refine, coarsen, margin, guard, fraction, stage.get("grid"), stage.get("domain"), stage.get("period"))
            if w is None:
                return None
            ask["windows"] = w
            return "the indicator asks for another mesh"

        kw = dict(run, t_start=t, x0=x, stop=monitor)
        if th is not None:
            kw["thermal"] = th
        if dt is not None:
            kw["dt_start"] = dt
        if net_state is not None:
            kw["network_state"] = net_state
        recs = model.run(B, t_end, **kw)
        for r in recs:
            r["segment"] = iseg
        out["records"] += recs
        last = model.last
        x, t1, dt = last["x"], float(last["t"]), last.get("dt")
        seg = dict(t0=t, t1=t1, windows=[(a, b, k) for a, b in win], triangles=model.mesh.Ne, unknowns=len(x), steps=model.nsteps,
                   last={key: v for key, v in last.items() if np.isscalar(v)})  # fmt: skip
        out["segments"].append(seg)
        if verbose:
            print(f"  run_following: segment {iseg}, {t:g} -> {t1:g} s, {model.mesh.Ne} triangles, {model.nsteps} steps, windows {seg['windows']}")
        t = t1
        if "windows" not in ask:  # the end, T_stop or the user's stop
            out["stopped"] = model.stopped
            break
        if "network" in run:
            net_state = dict(I=last["I"], z=last["z"])
        win = ask["windows"]
        new = build([(a, b, k) for a, b in win])
        y = state_transfer(model, x, new["model"], stage["chart"], new["chart"])
        dW = float(new["model"].energy(y) - model.energy(x))
        out["energy"]["magnetic_transfer"] += dW
        seg["magnetic_transfer"] = dW
        if th is not None:
            h0 = th.energy.get("transfer", 0.0)
            heat_transfer(th, new["thermal"], {r: (stage["heat_charts"][r], new["heat_charts"][r]) for r in new["heat_charts"]})
            seg["heat_transfer"] = new["thermal"].energy["transfer"] - h0
            out["energy"]["heat_transfer"] += seg["heat_transfer"]
        if on_switch is not None:
            on_switch(seg)
        stage, x = new, y
    out.update(stage=stage, x=x, t=t)
    return out
