"""Field maps for the run report (``em2d.fieldmap``): the numbers behind the picture. Against a line current's
closed form, the method of images beside an iron cylinder, the model's own point evaluation in axisymmetry, and
the finite-element field inside the iron."""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.em2d import MU0, Model2D, Sheet
from rebco_ai.em2d.fieldmap import FieldMap
from rebco_ai.em2d.iron import Iron, axi_torus_mesh, disc_mesh
from rebco_ai.kernels import log2d
from rebco_ai.materials.bh import BHCurve
from rebco_ai.post.report import RunReport


def line_current(x0, iron=None, images=None):
    return Model2D([Sheet((x0 - 5e-6, 0.0), (x0 + 5e-6, 0.0), Ohmic(1e-9), group=0, ne=1)], [dict(circuit=0, weight=1.0)], iron=iron, images=images)


def test_map_of_a_line_current():
    m, I = line_current(0.0), 1000.0
    fm = FieldMap(m, bounds=(-0.05, 0.05, -0.03, 0.03), n_max=40)
    f = fm.evaluate(m.Uinc @ np.array([I]))
    assert f["absB"].shape == (fm.ny, fm.nx) == (24, 40)
    X, Y = np.meshgrid(fm.x, fm.y)
    r = np.hypot(X, Y)
    far = r > 2e-3
    np.testing.assert_allclose(f["absB"][far], MU0 * I / (2 * np.pi * r[far]), rtol=1e-6)
    np.testing.assert_allclose((f["Bx"] * X + f["By"] * Y)[far], 0.0, atol=1e-9)  # azimuthal
    dA = f["A"] + MU0 * I / (2 * np.pi) * np.log(r)  # A_z = -mu0 I ln(r) / 2 pi + const: its contours are circles
    assert np.ptp(dA[far]) < 1e-6 * np.ptp(f["A"][far])  # the sheet is 10 um long, not a point
    fig = fm.figure([("0 s", f)])
    assert fig["layout"]["yaxis"]["scaleanchor"] == "x" and "frames" not in fig and len(fig["data"]) == 3  # to scale: map, lines, conductor


def test_map_beside_an_iron_cylinder_follows_the_images_and_uses_the_iron_field_inside():
    R0, d, I, mur = 0.05, 0.1, 1000.0, 1000.0
    m = line_current(d, iron=Iron(disc_mesh(R0, nr=12, nt=96), BHCurve.linear(mur)))
    x = m.Uinc @ np.array([I])
    fm = FieldMap(m, bounds=(-0.12, 0.2, -0.1, 0.1), n_max=64)
    st = m.iron_state(x)
    f = fm.evaluate(x, iron_state=st)
    X, Y = np.meshgrid(fm.x, fm.y)
    k, b = (mur - 1) / (mur + 1), R0**2 / d

    def line(I0, x0):
        r2 = (X - x0) ** 2 + Y**2
        return -MU0 * I0 / (2 * np.pi) * Y / r2, MU0 * I0 / (2 * np.pi) * (X - x0) / r2

    bx, by = (sum(c) for c in zip(line(I, d), line(k * I, b), line(-k * I, 0.0), strict=True))
    air = (np.hypot(X, Y) > 1.15 * R0) & (np.hypot(X - d, Y) > 5e-3)
    err = np.hypot(f["Bx"] - bx, f["By"] - by)[air] / np.hypot(bx, by)[air]
    assert err.max() < 5e-3
    inside = fm.tri.reshape(fm.ny, fm.nx) >= 0
    assert inside.sum() == pytest.approx(np.pi * R0**2 / ((fm.x[1] - fm.x[0]) * (fm.y[1] - fm.y[0])), rel=0.05)
    bix, biy = m.iron.B_iron(st)
    np.testing.assert_allclose(f["Bx"][inside], bix[fm.tri.reshape(fm.ny, fm.nx)[inside]], rtol=1e-12)
    np.testing.assert_allclose(f["By"][inside], biy[fm.tri.reshape(fm.ny, fm.nx)[inside]], rtol=1e-12)
    # the potential is continuous across the iron's surface: the largest jump between neighbouring cells is a cell's worth
    assert np.abs(np.diff(f["A"], axis=1)).max() < 0.2 * np.ptp(f["A"])
    assert np.all(fm.evaluate(x)["absB"] == f["absB"])  # the iron state is computed when not given


def test_axisymmetric_map_agrees_with_point_evaluation_and_includes_iron_and_applied_field():
    law = Ohmic(1e-12)
    sheets = [Sheet((-0.02, 0.05), (0.02, 0.05), law, group=0, ne=16)]
    m = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi", iron=Iron(axi_torus_mesh(0.07, 0.09, -0.03, 0.03, nr=3, nz=8), BHCurve.linear(200.0), metric="axi"))
    m.Bext = lambda t: (0.01 * t, 0.0)
    x = m.Uinc @ np.array([500.0])
    fm = FieldMap(m, n_max=30)
    assert fm.y[0] > 0.0 and fm.y[0] < 0.5 * (fm.y[1] - fm.y[0]) * 1.001  # the map starts at the axis
    f = fm.evaluate(x, t=2.0)
    air = fm.tri < 0
    bz, br = m.field_at(x, fm.px[air], fm.py[air], t=2.0)
    # Since 0.115.2 the map and field_at evaluate the iron's reaction by the same compiled sum
    # (``pointsum2d.iron_axi_field``); from 0.98.0 to 0.115.1 the map used the matrices of ``ring.dl_linear_axi``
    # and the two were 1.4e-9 of the largest field apart, hence the tolerance. The map holds no matrix of
    # points x edges any more (asserted below).
    big = max(np.abs(bz).max(), np.abs(br).max())
    np.testing.assert_allclose(f["Bx"].ravel()[air], bz, rtol=0, atol=1e-8 * big)
    np.testing.assert_allclose(f["By"].ravel()[air], br, rtol=0, atol=1e-8 * big)
    psi = m.psi_at(x, fm.px[air], fm.py[air], iron_state=m.iron_state(x, 2.0)) + 0.5 * 0.02 * fm.py[air] ** 2
    np.testing.assert_allclose(f["A"].ravel()[air], psi, rtol=1e-9, atol=1e-15)
    assert not hasattr(fm, "G") and not hasattr(fm, "R")
    st = m.iron_state(x, 2.0)  # against the matrices (the reference): the iron's part of the field and of the potential
    gz, gr = m.iron.B_points(st, fm.px[air], fm.py[air])
    bare = Model2D(sheets, [dict(circuit=0, weight=1.0)], metric="axi").field_at(x, fm.px[air], fm.py[air])
    np.testing.assert_allclose(f["Bx"].ravel()[air] - bare[0] - 0.02, gz, rtol=0, atol=1e-7 * np.abs(gz).max())
    np.testing.assert_allclose(f["By"].ravel()[air] - bare[1], gr, rtol=0, atol=1e-7 * np.abs(gz).max())
    two = fm.evaluate_frames([(0.0, x), (2.0, x)])
    np.testing.assert_allclose(two[1]["absB"], f["absB"], rtol=1e-12)
    # the applied 20 mT arrive, changed by the iron's response: less inside the ring, which shunts the flux, more at its ends
    dB = (two[1]["Bx"] - two[0]["Bx"])[air.reshape(fm.ny, fm.nx)]
    assert 0.01 < np.median(dB) < 0.02 < dB.max()


def test_run_report_shows_geometry_to_scale_and_a_field_map_with_frames(tmp_path):
    m = line_current(0.1, iron=Iron(disc_mesh(0.05, nr=4, nt=24), BHCurve.linear(100.0)))
    m.report_options["frames"] = 3
    with RunReport("map_test", purpose="field map in the report", path=tmp_path / "map.html") as rep:
        m.run(lambda t: np.array([100.0 * t]), 4.0, record=[1.0, 2.0, 3.0, 4.0], dt_max=1.0, dt_plateau=(1.0, 1.0), report=rep, scheme="euler")
    html = (tmp_path / "map.html").read_text()
    assert [g["title"] for g in rep.rec["geometry"]] == ["Cross-section, conductor and iron: fundamental domain, to scale"]
    titles = [r["title"] for r in rep.rec["results"]]
    assert "Field map: |B| and field lines (move the slider through the records)" in titles
    assert "Field map, around the conductor: |B| and field lines (move the slider through the records)" in titles
    figs = [f for f in rep._figs.values() if "frames" in f]
    assert len(figs) == 2 and all(len(f["frames"]) == 3 for f in figs) and "Plotly.addFrames" in html
    assert [fr["name"] for fr in figs[0]["frames"]] == ["1 s", "3 s", "4 s"]
    m.report_options["field_map"] = False
    with RunReport("map_off", purpose="no field map", path=tmp_path / "off.html") as rep2:
        m.run(lambda t: np.array([100.0 * t]), 1.0, dt_max=1.0, dt_plateau=(1.0, 1.0), report=rep2, scheme="euler")
    assert not any("Field map" in r["title"] for r in rep2.rec["results"]) and any("Field map" in r["title"] for r in rep.rec["results"])
    bare = line_current(0.02, images=log2d.Images.half_odd_x())
    assert FieldMap(bare, n_max=20).x[0] > 0.0  # a map does not extend beyond a mirror plane
