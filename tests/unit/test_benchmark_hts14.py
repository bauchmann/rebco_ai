"""The 14 T block-coil benchmark (``benchmarks.hts14``): its definition, its shipped data, and the field of
uniform turn currents with the nonlinear yoke on the coarse mesh, against the GetDP magnetostatic model of the
benchmark (its table of B1 and b_n against current). The fine mesh, all six currents and the screening-current
ramp are in tests/reference/test_hts14.py.

Tolerances against GetDP: B1 to 1e-3, b3 to 0.4, b5 to 0.1, b7 to 0.05 units, stored energy to 3e-3. They are
the research code's, and they describe GetDP as much as this code: its model has an 8 mm iron mesh, a P1 field
on the reference circle and A = 0 at 1 m. This code's own yoke-mesh convergence (4 to 2 mm) is 0.01 units at
injection and 0.1 at nominal (below).
"""

import numpy as np
import pytest

from rebco_ai.benchmarks import hts14

# I (A), B1 (T), b3, b5, b7, b9 at 17 mm: GetDP, uniform J, nonlinear yoke
GETDP = np.array([[2060, -1.2584, -44.472, 2.934, 2.036, -0.347], [10000, -5.8371, -17.237, 2.448, 2.16, -0.36],
                  [27485, -14.0329, 0.544, 2.295, 2.462, -0.41]])  # fmt: skip


def test_definition_and_shipped_data():
    T = hts14.turns()
    assert len(T) == 76 and [sum(t["block"] == b for t in T) for b in range(1, 9)] == [8, 8, 11, 11, 8, 8, 11, 11]
    x = sorted(t["xc"] for t in T if t["block"] == 3)
    np.testing.assert_allclose(np.diff(x), 3.65e-3, rtol=1e-12)  # insulated cell: 1.35 + 2 x 1.15 mm
    assert x[0] == pytest.approx(20.65e-3 + 1.15e-3 + 0.675e-3)
    assert {round(abs(t["yc"] - hts14.Y_AP) * 1e3, 3) for t in T} == {7.45, 22.05, 36.95, 51.55}  # block centres above and below
    bh = hts14.bh_curve()
    assert len(bh.points[0]) == 33 and bh.points[0][-1] == pytest.approx(7.49, abs=0.01) and "BHiron2" in bh.info()["source"]["citation"]
    for name, nodes in (("h4_16mm", 1200), ("h2_8mm", 4424)):
        me = hts14.yoke_mesh(name)
        assert len(me.p) == nodes
        assert np.hypot(*me.p.T).max() == pytest.approx(0.35, rel=1e-6) and me.p.min() > -1e-12
        assert np.all(np.minimum(np.abs(me.p[me.dir_nodes, 0]), np.abs(me.p[me.dir_nodes, 1])) < 1e-9)  # held nodes on the axes
    assert hts14.CYCLE[1, 0] == round(hts14.I_NOM / hts14.RAMP_RATE)
    m = hts14.build(n_lines=3, ne=2, iron=False, field_ops=False)
    assert (m.ns, m.ng, m.nc, m.N) == (228, 76, 1, 456) and m.iron is None
    mi = hts14.build(n_lines=5, ne=2, circuit="ins", iron=False, field_ops=False)
    assert (mi.ns, mi.ng) == (380, 380) and mi.gw.sum() == pytest.approx(76.0)
    with pytest.raises(ValueError, match="divide 15"):
        hts14.build(n_lines=4)


@pytest.fixture(scope="module")
def coarse():
    return hts14.build(n_lines=3, ne=2, grade=0.0, yoke="h4_16mm", field_ops=False)


@pytest.mark.parametrize("row", GETDP, ids=["2060 A", "10 kA", "nominal"])
def test_uniform_current_field_against_getdp(coarse, row):
    r = hts14.geometric(coarse, row[0])
    assert r["iron"]["converged"]
    assert r["B1"] == pytest.approx(row[1], rel=1e-3)
    assert abs(r["bn"][2] - row[2]) < 0.4 and abs(r["bn"][4] - row[3]) < 0.1 and abs(r["bn"][6] - row[4]) < 0.05
    assert np.max(np.abs(r["bn"][1::2])) < 1e-6  # even normal terms are forbidden by the symmetry


def test_stored_energy_against_getdp(coarse):
    """GetDP: 25.9 kJ/m at 2.75 kA (where it equals half the flux linkage times the current) and 1907 kJ/m at
    nominal, of which 135 in the iron."""
    assert hts14.geometric(coarse, 2750.0)["W"] == pytest.approx(25.9e3, rel=3e-3)
    r = hts14.geometric(coarse, hts14.I_NOM)
    assert r["W"] == pytest.approx(1907e3, rel=3e-3)
    assert r["W"] < coarse.energy(r["x"]) + 0.5 * coarse.n_copies * float((coarse.Dx @ r["x"]) @ coarse.iron.Ar_sheets(r["iron"]))  # saturation lowers it
    assert np.sqrt(r["iron"]["b2"]).max() > 2.0


def test_yoke_mesh_convergence_of_the_uniform_current_field():
    fine = hts14.build(n_lines=3, ne=2, grade=0.0, yoke="h2_8mm", field_ops=False)
    crs = hts14.build(n_lines=3, ne=2, grade=0.0, yoke="h4_16mm", field_ops=False)
    for current, tol in ((2060.0, 0.02), (hts14.I_NOM, 0.1)):
        a, b = hts14.geometric(fine, current), hts14.geometric(crs, current)
        assert a["B1"] == pytest.approx(b["B1"], rel=3e-4)
        assert abs(a["bn"][2] - b["bn"][2]) < tol and abs(a["bn"][4] - b["bn"][4]) < 0.01


def test_a_run_continued_from_a_state_books_the_loss_of_an_uninterrupted_one():
    """Stop at 18.5 kA, continue from the saved x in a NEW model (a restart after a killed run): the same
    records as the run that did not stop, to the Newton tolerance. Up to 0.15.0 a new model evaluated the first
    Kc(B) of a continued run without the yoke's field (the model had no yoke state yet), which put the wrong
    power into the first half step of the trapezoid book."""
    cur = lambda t: np.array([hts14.RAMP_RATE * t])
    kw = dict(dt_max=50.0, dt_plateau=(50.0, 1.0))
    whole = hts14.build(n_lines=1, ne=8).run(cur, 1200.0, record=[900.0, 1200.0], **kw, scheme="euler")
    first = hts14.build(n_lines=1, ne=8).run(cur, 900.0, record=[900.0], **kw, scheme="euler")[-1]
    second = hts14.build(n_lines=1, ne=8).run(cur, 1200.0, t_start=900.0, x0=first["x"], record=[1200.0], **kw, scheme="euler")[-1]
    assert whole[0]["Qtr"] > 0.0 and whole[1]["Qtr"] > 2 * whole[0]["Qtr"]
    for k in ("Q", "Qtr"):
        assert first[k] + second[k] == pytest.approx(whole[1][k], rel=1e-6)
    np.testing.assert_allclose(second["x"], whole[1]["x"], rtol=0, atol=1e-6 * np.max(np.abs(whole[1]["x"])))
    np.testing.assert_allclose(second["C"][:5], whole[1]["C"][:5], rtol=0, atol=1e-7 * abs(whole[1]["C"][0]))
