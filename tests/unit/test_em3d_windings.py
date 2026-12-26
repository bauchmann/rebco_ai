"""Spiral windings as sheets (``coils.windings``), electrodes that touch triangles through a layer (a terminal
over a whole turn), and the symmetric factorisation of the preconditioner that wound stacks need."""

import numpy as np
import pytest

from rebco_ai.coils.windings import cylinder, spiral_winding, turn_coordinate
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, mortar, rect_mesh
from rebco_ai.materials.critical_current import KcConst

balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]


def test_spiral_winding_geometry():
    r_in, pitch, turns, h = 5e-3, 130e-6, 6, 4e-3
    m, info = spiral_winding(r_in, pitch, turns, h, 30, 4, z0=1e-3, region=lambda s, u: 1 if 2.0 <= s <= 2.4 else 0)
    assert m.Ne == 2 * 30 * turns * 4 and m.N == (30 * turns + 1) * 5
    assert info["s"].min() == pytest.approx(0.0, abs=1e-12) and info["s"].max() == pytest.approx(turns, rel=1e-12)
    np.testing.assert_allclose(turn_coordinate(m.p, r_in, pitch), info["s"], atol=1e-12)
    assert m.p[:, 2].min() == pytest.approx(1e-3) and m.p[:, 2].max() == pytest.approx(1e-3 + h)
    assert np.bincount(m.region)[1] == 2 * 12 * 4 and np.all((info["s_tri"][m.region == 1] > 2.0) & (info["s_tri"][m.region == 1] < 2.4))
    radial = m.cent[:, :2] / np.linalg.norm(m.cent[:, :2], axis=1)[:, None]
    assert np.all(np.einsum("ij,ij->i", m.n[:, :2], radial) < -0.99)  # one orientation throughout: inwards for ccw
    cw, _ = spiral_winding(r_in, pitch, turns, h, 30, 4, ccw=False)
    assert np.all(np.einsum("ij,ij->i", cw.n[:, :2], cw.cent[:, :2] / np.linalg.norm(cw.cent[:, :2], axis=1)[:, None]) > 0.99)
    assert np.allclose(cw.p[:, 0], m.p[:, 0]) and np.allclose(cw.p[:, 1], -m.p[:, 1])  # the mirror image
    # the contact of the winding with its next wrap: the area of the surface half-way between two turns
    q = mortar.face_overlap_matrices(m.p, m.t, m.t, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)[3]
    th = np.linspace(0, 2 * np.pi * (turns - 1), 20001)
    length = np.trapezoid(np.hypot(r_in + pitch + pitch * th / (2 * np.pi), pitch / (2 * np.pi)), th)
    assert q["w"].sum() == pytest.approx(length * h, rel=3e-3)  # -1.8e-3: the facets (30 per turn)
    p, t = cylinder(4e-3, [0.0, 1e-3, 3e-3], 24)
    area = 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    assert len(p) == 72 and len(t) == 96 and area.sum() == pytest.approx(2 * np.pi * 4e-3 * 3e-3, rel=4e-3)
    nrm = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert np.all(np.einsum("ij,ij->i", nrm[:, :2], p[t].mean(axis=1)[:, :2]) > 0)


def test_racetrack_winding_geometry():
    """The spiral racetrack: without straights it is the spiral pancake node for node; with them the turns lie one
    pitch apart all the way round (the contact of the sheet with itself has the area of the surface half-way
    between two turns: tape length of all turns but one, times the height; -3e-3 from the facets of the arcs),
    the straights are straight and along x, and the triangles keep one orientation."""
    from rebco_ai.coils.windings import racetrack_winding

    r_in, pitch, turns, h = 5e-3, 130e-6, 4, 4e-3
    sp, _ = spiral_winding(r_in, pitch, turns, h, 24, 3, z0=1e-3, theta0=0.5 * np.pi)
    m0, i0 = racetrack_winding(r_in, 0.0, pitch, turns, h, 12, 0, 3, z0=1e-3)
    np.testing.assert_allclose(m0.p, sp.p, atol=1e-15)
    assert np.array_equal(m0.t, sp.t) and np.all(i0["stretch_tri"] % 2 == 1)
    Ls = 30e-3
    m, info = racetrack_winding(r_in, Ls, pitch, turns, h, 12, 8, 3, region=lambda s, u: 1 if 1.0 <= s <= 1.2 else 0)
    n_turn = 2 * 12 + 2 * 8
    assert info["elements_per_turn"] == n_turn and m.Ne == 2 * n_turn * turns * 3 and m.N == (n_turn * turns + 1) * 4
    assert info["s"].min() == 0.0 and info["s"].max() == pytest.approx(turns) and np.bincount(m.region)[1] > 0
    on = info["stretch_tri"]
    assert np.all(np.abs(m.n[(on == 0) | (on == 2), 0]) < 2e-3) and np.all(np.abs(m.n[:, 2]) < 1e-12)  # the straights creep by a pitch per turn, no more
    assert np.all(m.cent[on == 0, 1] > 0) and np.all(m.cent[on == 2, 1] < 0) and np.all(m.cent[on == 1, 0] < -0.5 * Ls) and np.all(m.cent[on == 3, 0] > 0.5 * Ls)
    # one orientation: the normal points to the inside of the racetrack (as the spiral's, for ccw)
    c = m.cent[:, :2].copy()
    c[:, 0] -= np.clip(c[:, 0], -0.5 * Ls, 0.5 * Ls)
    assert np.all(np.einsum("ij,ij->i", m.n[:, :2], c / np.linalg.norm(c, axis=1)[:, None]) < -0.99)
    length = sum(2 * Ls + 2 * np.pi * (r_in + pitch * (k + 1.0)) for k in range(turns))  # centre lines of the turns, to pitch^2
    assert info["length"] == pytest.approx(length, rel=4e-3) and info["length_tri"].max() < info["length"]
    assert np.all(np.diff(info["length_tri"][:: 2 * 3]) > 0)
    q = mortar.face_overlap_matrices(m.p, m.t, m.t, gap=1.5 * pitch, gap_min=0.5 * pitch, oneside=True)[3]
    between = sum(2 * Ls + 2 * np.pi * (r_in + pitch * (k + 1.5)) for k in range(turns - 1))
    assert q["w"].sum() == pytest.approx(between * h, rel=6e-3)
    cw, _ = racetrack_winding(r_in, Ls, pitch, turns, h, 12, 8, 3, ccw=False)
    assert np.allclose(cw.p[:, 0], m.p[:, 0]) and np.allclose(cw.p[:, 1], -m.p[:, 1])
    with pytest.raises(ValueError):
        racetrack_winding(r_in, Ls, pitch, turns, h, 12, 0, 3)
    # finer along the tape in the middle half of the first half circle, in every turn: the same surface
    ub = info["u_stretch"]
    u0, u1 = ub[1] + 0.25 * (ub[2] - ub[1]), ub[1] + 0.75 * (ub[2] - ub[1])
    f, fi = racetrack_winding(r_in, Ls, pitch, turns, h, 12, 8, 3, refine=(u0, u1, 4))
    assert fi["elements_along"] == turns * (n_turn + 3 * 6) and f.Ne == 2 * 3 * fi["elements_along"]
    assert fi["length"] == pytest.approx(info["length"], rel=1e-3)  # +2.4e-4: the finer polygon of the half circle is longer
    assert np.bincount(fi["stretch_tri"])[1] == 2 * 3 * turns * (12 + 3 * 6) and np.bincount(fi["stretch_tri"])[3] == 2 * 3 * turns * 12
    assert np.all(np.isin(np.round(info["s"], 12), np.round(fi["s"], 12)))  # the coarse stations are all there
    with pytest.raises(ValueError, match="refine"):
        racetrack_winding(r_in, Ls, pitch, turns, h, 12, 8, 3, refine=(0.5, 0.2, 2))


@pytest.mark.parametrize("ny", [40, 80])
def test_strip_fed_through_layered_electrodes_against_the_line_model(ny):
    """An ohmic strip fed over its first 10 mm and grounded over its last 10 mm, each through a layer of
    resistance times area rho: under an electrode the potential obeys V'' = (V - V_e) / lambda^2 with
    lambda = sqrt(rho / Rs), so that each terminal adds (Rs / w) lambda coth(Le / lambda). Terminal voltage:
    -2.1e-4 with 1 mm elements, -4.6e-5 with 0.5 mm. The layers' loss is in Qc; half of it heats the strip."""
    W, L, Le, Rs, rho, I0 = 4e-3, 40e-3, 10e-3, 1e-5, 2e-9, 50.0
    m = Model3D(rect_mesh(np.linspace(0, W, 5), np.linspace(0, L, ny + 1)), Ohmic(Rs),
                electrodes=[dict(name="in", sheet_triangles=lambda c: c[:, 1] < Le, rho=rho), dict(name="out", sheet_triangles=lambda c: c[:, 1] > L - Le, rho=rho, ground=True)])  # fmt: skip
    r = m.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    lam = np.sqrt(rho / Rs)
    R = 2 * Rs / W * lam / np.tanh(Le / lam) + Rs / W * (L - 2 * Le)
    assert r["electrode_potential"]["in"] == pytest.approx(I0 * R, rel=4e-4 * (40 / ny) ** 2)
    assert r["electrode_potential"]["out"] == 0.0 and abs(balance(r)) < 1e-8
    P = r["electrode_power"]
    a = Le / lam  # of the loss under an electrode, I^2 (Rs / w) lambda coth(a), the layer has (1 + a / (sinh a cosh a)) / 2
    assert P["in"] == pytest.approx(P["out"], rel=1e-9) and P["in"] == pytest.approx(0.5 * I0**2 * Rs / W * lam * (1 / np.tanh(a) + a / np.sinh(a) ** 2), rel=2e-3)
    x = m.last["x"]
    _, p_tet, p_node, p_el = m.heat_sources(x)
    assert p_tet is None and p_node.sum() == pytest.approx(0.5 * (P["in"] + P["out"]), rel=1e-12)
    assert p_el == pytest.approx([0.5 * P["in"], 0.5 * P["out"]], rel=1e-12)
    assert float(x @ (m.Lc @ x)) == pytest.approx(P["in"] + P["out"], rel=1e-10)  # the contact form is these layers


def test_layered_electrode_needs_its_resistance_and_triangles():
    sh = rect_mesh(np.linspace(0, 4e-3, 3), np.linspace(0, 8e-3, 5))
    with pytest.raises(ValueError, match="needs rho"):
        Model3D(sh, Ohmic(1e-5), electrodes=[dict(name="in", sheet_triangles=[0, 1])])
    with pytest.raises(ValueError, match="no triangles"):
        Model3D(sh, Ohmic(1e-5), electrodes=[dict(name="in", sheet_triangles=lambda c: c[:, 1] < -1.0, rho=1e-9)])
    with pytest.raises(ValueError, match="sheet_nodes, volume_nodes or sheet_triangles"):
        Model3D(sh, Ohmic(1e-5), electrodes=[dict(name="in", sheet_triangles=[0], sheet_nodes=[0], rho=1e-9)])


def test_symmetric_factorisation_of_the_preconditioner_gives_the_same_run():
    """A small spiral with turn-to-turn contact and layered terminals, compressed: with the preconditioner
    factorised symmetrically (scaled by its diagonal, no pivoting) the run is the one of the general
    factorisation to the tolerance of the linear solves."""
    out = {}
    for ordering in (None, "symmetric"):
        mesh, info = spiral_winding(5e-3, 130e-6, 4, 4e-3, 16, 3)
        m = Model3D(mesh, PowerLaw(KcConst(2e5), n=30.0), compress={},
                    contacts=[dict(regions=(0, 0), rho=1.12e-9, gap=1.5 * 130e-6, gap_min=0.5 * 130e-6, oneside=True)],
                    electrodes=[dict(name="in", sheet_triangles=np.nonzero(info["s_tri"] > 3)[0], rho=1.12e-9),
                                dict(name="out", sheet_triangles=np.nonzero(info["s_tri"] < 1)[0], rho=1.12e-9, ground=True)])  # fmt: skip
        m.krylov_compressed["ordering"] = ordering
        r = m.run(None, 0.2, breakpoints=[0.1], record=[0.2], dt_max=0.01, electrode_currents=lambda t: np.array([100.0 * min(t / 0.1, 1.0)]), scheme="euler")[-1]
        out[ordering] = (r, m.stats["gmres_failures"], m.stats["factorisations"])
    a, b = out[None][0], out["symmetric"][0]
    assert out[None][1] == out["symmetric"][1] == 0
    assert b["electrode_potential"]["in"] == pytest.approx(a["electrode_potential"]["in"], rel=1e-6)
    assert b["W"] == pytest.approx(a["W"], rel=1e-6) and b["Qc"] == pytest.approx(a["Qc"], rel=1e-6)
