"""A state carried from one mesh of a surface to another (``em3d.adapt``, docs/dev/ADAPTIVE_HOT_SPOT.md)."""

import numpy as np
import pytest

from rebco_ai.em3d import adapt, rect_mesh


def _red(p, t):
    """Every triangle cut into four at its edges' middles: a mesh that subdivides the given one."""
    edges = {}
    pts = [*p]

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in edges:
            edges[key] = len(pts)
            pts.append(0.5 * (p[a] + p[b]))
        return edges[key]

    out = []
    for a, b, c in t:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return np.array(pts), np.array(out), edges


def test_projection_to_a_subdivision_is_the_function_itself():
    """On a mesh that subdivides the old one triangle by triangle the old nodal function IS a new one: the
    projection returns its values at the old nodes and the mean of the two ends at every new edge middle, to
    the round-off of the overlap integrals and the sparse solve (1e-11 of the values, which are of order one)."""
    m = rect_mesh(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 2.0, 6))
    p = m.p[:, :2]
    pf, tf, edges = _red(p, m.t)
    g = np.random.default_rng(3).normal(size=len(p))
    f = adapt.nodal_projection(p, m.t, pf, tf)(g)
    assert np.max(np.abs(f[: len(p)] - g)) < 1e-11
    for (a, b), k in edges.items():
        assert abs(f[k] - 0.5 * (g[a] + g[b])) < 1e-11


def test_projection_keeps_the_integral_between_meshes_that_do_not_nest():
    """Two unrelated triangulations of the same rectangle: a linear function is reproduced (both spaces hold it),
    and the integral of any nodal function, sum of nodal area x value, is the same before and after. Both to
    1e-11 relative: round-off of the overlap quadrature (exact for the products of linear functions) and of the
    solve."""
    a = rect_mesh(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 8))
    b = rect_mesh(np.linspace(0.0, 1.0, 4) ** 1.3, np.linspace(0.0, 2.0, 12))
    P = adapt.nodal_projection(a.p[:, :2], a.t, b.p[:, :2], b.t)
    lin = lambda q: 0.3 + 1.7 * q[:, 0] - 0.4 * q[:, 1]
    assert np.max(np.abs(P(lin(a.p)) - lin(b.p))) < 1e-11
    g = np.random.default_rng(5).normal(size=a.N)
    assert abs(P.nodal_area_new @ P(g) - P.nodal_area_old @ g) < 1e-11 * np.abs(g).sum()
    assert P.nodal_area_new.sum() == pytest.approx(2.0, rel=1e-12)


def test_projection_refuses_meshes_that_do_not_cover_each_other():
    a = rect_mesh(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 8))
    b = rect_mesh(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 2.2, 12))
    with pytest.raises(ValueError, match="not on the same surface"):
        adapt.nodal_projection(a.p[:, :2], a.t, b.p[:, :2], b.t)


def test_hot_windows():
    c = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.3, 1.4])
    v = np.array([0.0, 2.0, 3.0, 0.0, 0.0, 2.0, 0.0, 2.5, 0.0])
    assert adapt.hot_windows(c, v, 5.0) == []
    w = adapt.hot_windows(c, v, 1.0, margin=0.05)
    assert np.allclose(w, [(0.15, 0.35), (0.55, 0.65), (1.25, 1.35)])
    assert np.allclose(adapt.hot_windows(c, v, 1.0, margin=0.05, merge=0.25), [(0.15, 0.65), (1.25, 1.35)])
    # modulo a turn: 1.3 falls on 0.3; clipped to the turn
    assert np.allclose(adapt.hot_windows(c, v, 1.0, margin=0.25, period=1.0), [(0.0, 0.85)])


@pytest.fixture(scope="module")
def small_coil():
    """A two-turn racetrack charged to 100 A in 0.2 s with the heater's region warmed: a state with a transport
    current, contact currents and a temperature profile."""
    from rebco_ai.benchmarks import racetrack_quench as RQ

    model, info = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6)
    th = RQ.heat(model, info, energy=0.0)
    load = th.triangle_load(np.where(np.isin(np.arange(model.mesh.Ne), info["heater"]), 1.0 / len(info["heater"]), 0.0))
    th.F_extra = lambda t0, t1: load * 0.4  # 0.4 W on the heater's triangles
    recs = model.run(None, 0.2, record=[0.2], dt_max=0.02, electrode_currents=lambda t: np.array([500.0 * min(t, 0.2)]), thermal=th)
    return RQ, model, info, th, recs[-1]["x"]


def test_state_on_the_same_mesh_is_unchanged(small_coil):
    """Old and new mesh the same: the projection is the identity and the fit returns the unknowns. 1e-9 of the
    largest unknown: the least-squares iteration's own tolerance (1e-14) times the conditioning of the maps."""
    RQ, model, info, th, x = small_coil
    new, ninfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6)
    y = adapt.state_transfer(model, x, new, info["chart"], ninfo["chart"])
    assert np.max(np.abs(new.Q @ y - model.Q @ x)) < 1e-9 * np.max(np.abs(model.Q @ x))
    assert np.max(np.abs(new.Ppsi @ y - model.Ppsi @ x)) < 1e-9 * np.max(np.abs(model.Ppsi @ x))
    assert new.energy(y) == pytest.approx(model.energy(x), rel=1e-9)
    nth = RQ.heat(new, ninfo, energy=0.0)
    adapt.heat_transfer(th, nth, {0: (th.chart, nth.chart)})
    assert np.max(np.abs(nth.Tn - th.Tn)) < 1e-9 * th.Tn.max()
    assert abs(nth.energy["transfer"]) < 1e-12 * th.heat.H(th.Tn).sum()
    assert nth.energy["stored"] == th.energy["stored"]


def test_state_on_a_mesh_cut_along_the_tape(small_coil):
    """The window about the heater cut into 3 along the tape. The cells' diagonals do not nest, and the half
    circles are polygons with more corners, so the state is not carried exactly: the magnetic energy and the
    field at the centre within 1 % (measured 0.03 % and 0.25 % on this very coarse coil), the electrode's
    potential exactly (it is an unknown of its own), the hottest triangle not lower (its triangles are smaller)
    and within 3 K (measured 1.2 K). The heat booked to the transfer is what the new mesh holds more, here its larger area on
    the half circles: measured 1.8 %, below 3 % of the heat stored."""
    RQ, model, info, th, x = small_coil
    new, ninfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, refine=(0.03, 3))
    y = adapt.state_transfer(model, x, new, info["chart"], ninfo["chart"])
    nth = RQ.heat(new, ninfo, energy=0.0)
    adapt.heat_transfer(th, nth, {0: (th.chart, nth.chart)})
    o, n = RQ.observables(model, info, x, th), RQ.observables(new, ninfo, y, nth)
    assert n["W"] == pytest.approx(o["W"], rel=1e-2)
    assert n["Bz0"] == pytest.approx(o["Bz0"], rel=1e-2)
    assert n["V"] == o["V"]
    assert -0.05 < n["Tmax"] - o["Tmax"] < 3.0
    H0, H1 = th.heat.H(th.Tn).sum(), nth.heat.H(nth.Tn).sum()
    assert nth.energy["transfer"] == pytest.approx(H1 - H0, rel=1e-12, abs=1e-15)
    assert abs(H1 - H0) < 0.03 * H0


def test_several_windows_in_a_racetrack():
    """A list of windows: every element is cut by the largest k of the windows its middle is in."""
    from rebco_ai.coils.windings import racetrack_winding

    _, i1 = racetrack_winding(0.02, 0.06, 1.1e-4, 2, 4e-3, 4, 2, 1)
    two, _ = racetrack_winding(0.02, 0.06, 1.1e-4, 2, 4e-3, 4, 2, 1, refine=[(0.0, 0.3, 2), (0.2, 0.5, 3)])
    um = np.sort(i1["s_tri"]).reshape(-1, 2).mean(axis=1) % 1.0  # the middles of the uncut elements along the tape
    cut = np.maximum(1, np.maximum(2 * (um <= 0.3), 3 * ((um >= 0.2) & (um <= 0.5))))
    assert set(cut) == {1, 2, 3}
    assert two.Ne == 2 * cut.sum()


def test_a_run_goes_on_from_the_transferred_state(small_coil):
    """Coarse to 0.2 s, the state carried to the mesh cut along the tape, on to 0.3 s at 100 A with the heating
    still on: against the cut mesh run from the start. The two differ by the coarse mesh's error up to the
    switch and by the transfer: hot spot within 5 %, magnetic energy and terminal voltage within 3 % (measured
    1 %, 0.04 % and 0.2 %; the meshes have 4 elements per half circle). The heat book of the continued run closes:
    stored = source to 1e-9, with the transfer's heat booked apart."""
    RQ, model, info, th, x = small_coil
    I = lambda t: np.array([500.0 * min(t, 0.2)])

    def warm(m, i):
        h = RQ.heat(m, i, energy=0.0)
        load = h.triangle_load(np.where(np.isin(np.arange(m.mesh.Ne), i["heater"]), 1.0 / len(i["heater"]), 0.0))
        h.F_extra = lambda t0, t1: load * 0.4
        return h

    new, ninfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, refine=(0.03, 3))
    nth = warm(new, ninfo)
    y = adapt.state_transfer(model, x, new, info["chart"], ninfo["chart"])
    adapt.heat_transfer(th, nth, {0: (th.chart, nth.chart)})
    stored0, source0 = nth.energy["stored"], nth.energy["source"]
    r = new.run(None, 0.3, t_start=0.2, x0=y, record=[0.3], dt_max=0.02, electrode_currents=I, thermal=nth)
    a = RQ.observables(new, ninfo, r[-1]["x"], nth)
    assert nth.energy["stored"] - stored0 == pytest.approx(nth.energy["source"] - source0, rel=1e-9)
    ref, rinfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, refine=(0.03, 3))
    rth = warm(ref, rinfo)
    r = ref.run(None, 0.3, record=[0.3], dt_max=0.02, electrode_currents=I, thermal=rth)
    b = RQ.observables(ref, rinfo, r[-1]["x"], rth)
    assert a["Tmax"] == pytest.approx(b["Tmax"], rel=0.05)
    assert a["W"] == pytest.approx(b["W"], rel=0.03)
    assert a["V"] == pytest.approx(b["V"], rel=0.03)
