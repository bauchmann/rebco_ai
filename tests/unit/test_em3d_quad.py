"""Quadrilateral cells as an option beside triangles (``rect_mesh(cells="quad")``, docs/dev/QUAD_SHEETS.md,
DECISIONS D53): the stream function bilinear on a cell, integrated on four flat triangles about the cell's
centre, whose value is tied to the mean of the corners."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import MU0, Model3D, join_meshes, rect_mesh
from rebco_ai.materials.critical_current import KcConst

NORMALISED = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)  # Kc = 1 A/m, Ec = mu0 V/m, lengths in m


def test_quad_mesh_has_the_unknowns_of_the_triangle_mesh():
    xe, ye = np.linspace(0.0, 1.0, 4), np.linspace(0.0, 2.0, 6)
    tri, quad = rect_mesh(xe, ye), rect_mesh(xe, ye, cells="quad")
    assert (quad.Ne, quad.N) == (2 * tri.Ne, tri.N + 15) and len(quad.tied) == 15
    assert (quad.nfree, quad.n_int, quad.ndof) == (tri.nfree, tri.n_int, tri.ndof)
    assert quad.area.sum() == pytest.approx(tri.area.sum(), rel=1e-14)
    x = np.random.default_rng(1).normal(size=quad.ndof)
    T = quad.Q @ x
    np.testing.assert_allclose(T[: tri.N], tri.Q @ x, atol=1e-15)  # the corners: the triangle mesh's nodes
    np.testing.assert_allclose(T[quad.tied], T[quad.tied_corners].mean(axis=1), atol=1e-15)
    # a region per cell goes to its four triangles; the centre of a cell after a transform is its corners' mean
    bent = rect_mesh(xe, ye, cells="quad", region=np.arange(15).reshape(5, 3), transform=lambda p: np.column_stack([p[:, 0], np.sin(p[:, 1]), np.cos(p[:, 1])]))
    assert np.array_equal(bent.region, np.repeat(np.arange(15), 4))
    np.testing.assert_allclose(bent.p[bent.tied], bent.p[bent.tied_corners].mean(axis=1), atol=1e-15)
    two = join_meshes([quad, quad])
    assert len(two.tied) == 30 and two.nfree == 2 * quad.nfree and np.array_equal(two.tied_corners[15:], quad.tied_corners + quad.N)
    with pytest.raises(ValueError, match="cells"):
        rect_mesh(xe, ye, cells="hex")


def test_long_strip_in_the_critical_state_is_the_triangles_answer():
    """The Brandt-Indenbom strip of ``test_em3d_model.test_brandt_indenbom_strip`` (half-width 1, 12 long, field
    ramped to H = 2 Kc), on triangles and on quadrilateral cells with the same nodes: int T dx across the middle
    against -Kc a^2 tanh(pi H / Kc). Away from the ends the current runs along the strip and is uniform along
    it, where a bilinear cell and two triangles are the same function: the two meshes agree to 0.5 % at every
    field (measured: at most 0.20 %; the strip has ends, where the current turns), and both are within 2 % of the closed form
    (triangles -0.9 % to +0.8 %)."""
    nx = 16
    xe = np.sin(0.5 * np.pi * np.linspace(-1, 1, nx + 1))
    ye = np.linspace(-6.0, 6.0, 25)
    mid = int(np.argmin(np.abs(ye)))
    got = {}
    for cells in ("tri", "quad"):
        m = Model3D(rect_mesh(xe, ye, cells=cells), NORMALISED)
        out = m.run(lambda t: np.array([0.0, 0.0, MU0 * 2.0 * t]), 1.0, record=[0.05, 0.1, 0.2, 0.4, 1.0], dt_max=0.01, scheme="euler")
        got[cells] = np.array([-np.trapezoid(r["T"][: len(ye) * (nx + 1)].reshape(len(ye), nx + 1)[mid], xe) for r in out])
        H = np.array([r["B"][2] / MU0 for r in out])
        assert got[cells] == pytest.approx(np.tanh(np.pi * H), rel=0.02)
        assert m.nrej == 0
    assert got["quad"] == pytest.approx(got["tri"], rel=5e-3)


def test_square_plate_better_where_smooth_worse_in_the_critical_state():
    """A square plate of side 2 in a perpendicular field ramped to H = Kc, 16 cells per side, the magnetic moment
    at the end against references on triangles at 64 per side (superconductor: -1.31864; ohmic sheet: the
    second-order limit of 16, 32, 64, -0.5585). What the option is and is not (KNOWN_ISSUES 0.111.0):
    ohmic, where the current is smooth: triangles -1.07 %, cells -0.74 %; superconductor, whose saturated
    current turns sharply on the plate's diagonals: triangles -0.10 %, cells -0.61 %. Asserted with a margin of
    0.1 % of the reference on each (ARM and x86 differ in the last digits of a run of 50 Newton steps)."""
    xe = np.linspace(-1.0, 1.0, 17)
    B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.5)])
    err = {}
    for name, law, ref in (("ohmic", Ohmic(2.0 * MU0), -0.5585), ("sc", NORMALISED, -1.31864)):
        for cells in ("tri", "quad"):
            m = Model3D(rect_mesh(xe, xe, cells=cells), law)
            err[name, cells] = m.run(B, 0.5, record=[0.5], dt_max=0.01, scheme="euler")[-1]["m"][2] / ref - 1.0
    assert err["ohmic", "tri"] == pytest.approx(-0.0107, abs=1e-3) and err["ohmic", "quad"] == pytest.approx(-0.0074, abs=1e-3)
    assert err["sc", "tri"] == pytest.approx(-0.0010, abs=1e-3) and err["sc", "quad"] == pytest.approx(-0.0061, abs=1e-3)


def test_a_wound_coil_with_contacts_and_heat_on_quadrilateral_cells():
    """The racetrack yardstick's coil, two turns, on quadrilateral cells: the unknowns (stream function, psi,
    potential) are those of the triangle mesh, psi and the potential at a cell's centre are the mean of its
    corners', the charge to 100 A gives the triangles' magnetic energy, terminal voltage and field at the centre
    to 1 % (measured: 0.07 %, 0.04 %, 0.04 %), and the heat book closes (stored = source to 1e-9)."""
    from rebco_ai.benchmarks import racetrack_quench as RQ

    out = {}
    for cells in ("tri", "quad"):
        model, info = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, cells=cells)
        th = RQ.heat(model, info, energy=0.0)
        recs = model.run(None, 0.2, record=[0.2], dt_max=0.02, electrode_currents=lambda t: np.array([500.0 * min(t, 0.2)]), thermal=th)
        out[cells] = (model, RQ.observables(model, info, recs[-1]["x"], th), recs[-1], th)
    (mt, ot, _, _), (mq, oq, rq, thq) = out["tri"], out["quad"]
    assert (mq.nT, mq.npsi, mq.nV) == (mt.nT, mt.npsi, mt.nV) and mq.mesh.Ne == 2 * mt.mesh.Ne
    tied, corners = mq.mesh.tied, mq.mesh.tied_corners
    for f in (rq["psi"], rq["potential"], rq["T"]):
        np.testing.assert_allclose(f[tied], f[corners].mean(axis=1), atol=1e-12 * np.abs(f).max())
    for k in ("W", "V", "Bz0"):
        assert oq[k] == pytest.approx(ot[k], rel=1e-2)
    assert thq.energy["stored"] == pytest.approx(thq.energy["source"], rel=1e-9)


def test_compressed_operators_and_the_adaptive_transfer_take_quadrilateral_cells():
    """The other consumers of a mesh, on the same two-turn coil. The compressed operator (``compress={}``) gives
    the dense run's magnetic energy, voltage and centre field to 1e-5 (measured 1e-7 on a three-turn coil: its own
    tolerance). The state carried to the same cells is unchanged (energy to 1e-9), and carried to cells cut into 3
    along the tape about the heater it keeps the tie (a centre is the mean of its corners, by construction) and the
    magnetic energy and centre field to 1 % (measured 0.03 % and 0.25 %, the triangles' numbers)."""
    from rebco_ai.benchmarks import racetrack_quench as RQ
    from rebco_ai.em3d import adapt

    I = lambda t: np.array([500.0 * min(t, 0.2)])
    obs = {}
    for name, kw in (("dense", {}), ("compressed", dict(compress={}))):
        model, info = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, cells="quad", **kw)
        th = RQ.heat(model, info, energy=0.0)
        x = model.run(None, 0.2, record=[0.2], dt_max=0.02, electrode_currents=I, thermal=th)[-1]["x"]
        obs[name] = RQ.observables(model, info, x, th)
        if name == "dense":
            dense = (model, info, th, x)
    for k in ("W", "V", "Bz0"):
        assert obs["compressed"][k] == pytest.approx(obs["dense"][k], rel=1e-5)
    model, info, th, x = dense
    same, sinfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, cells="quad")
    assert same.energy(adapt.state_transfer(model, x, same, info["chart"], sinfo["chart"])) == pytest.approx(model.energy(x), rel=1e-9)
    new, ninfo = RQ.build(4, 2, 2, turns=2, rho_contact=1e-6, cells="quad", refine=(0.03, 3))
    y = adapt.state_transfer(model, x, new, info["chart"], ninfo["chart"])
    nth = RQ.heat(new, ninfo, energy=0.0)
    adapt.heat_transfer(th, nth, {0: (th.chart, nth.chart)})
    n = RQ.observables(new, ninfo, y, nth)
    assert n["W"] == pytest.approx(obs["dense"]["W"], rel=1e-2) and n["Bz0"] == pytest.approx(obs["dense"]["Bz0"], rel=1e-2)
    assert n["V"] == obs["dense"]["V"]
