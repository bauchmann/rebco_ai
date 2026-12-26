"""What the ROXIE-style viewer page carries (``rebco_ai.post.roxie_view``): the numbers in it against the model's own. How it looks
was compared by eye with ROXIE 26.1's plots of the same magnet (2026-12-17)."""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("roxieapi")

from rebco_ai.io.roxie import read_coil
from rebco_ai.post.roxie_view import write_viewer

DATA = Path(__file__).parent / "data" / "roxie"


def carried(path):
    text = path.read_text()
    assert not re.search(r"(src|href)=|https?://", text)  # needs nothing from anywhere
    return json.loads(re.search(r"const D = (.*);\n", text).group(1).replace("<\\/", "</"))


arr = lambda s, kind="<f4": np.frombuffer(base64.b64decode(s), kind)


@pytest.fixture(scope="module")
def coil():
    return read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")


def test_coil_without_iron(coil, tmp_path):
    d = carried(write_viewer(coil, tmp_path / "c.html", title="A </script> title"))
    assert d["title"] == "A </script> title" and "yoke" not in d and d["mirror"] == [0, 0]
    g, c = coil.margins(every=True), d["coil"]
    assert c["n"] == len(g["B"]) == sum(len(t.points(*coil.n[t.group]).reshape(-1, 2)) for t in coil.turns)
    np.testing.assert_allclose(arr(c["B"]), g["B"], rtol=1e-6)
    cells = arr(c["cells"]).reshape(-1, 4, 2)
    np.testing.assert_allclose(cells.mean(axis=1), 1e3 * np.column_stack([g["x"], g["y"]]), atol=2e-2)  # a cell's middle is its strand
    x, y = cells[..., 0], cells[..., 1]
    A = 0.5 * np.abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(axis=1))
    first = arr(c["turn"], "<i4") == 0
    assert (arr(c["J"])[first] * A[first]).sum() == pytest.approx(11000.0, rel=1e-5)  # the cable's current


def test_coil_in_its_yoke(coil, tmp_path):
    pytest.importorskip("gmsh")
    m = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=12e-3, half_circles="in")
    d = carried(write_viewer(m, tmp_path / "m.html", points=2000))
    assert d["mirror"] == [-1, 1]
    y, nodes = d["yoke"], arr(d["yoke"]["p"]).reshape(-1, 2)
    tri = arr(y["tri"], "<u4").reshape(-1, 3)
    assert len(tri) == len(m.iron.mesh.tri) and tri.max() == len(nodes) - 1
    assert len(nodes) > len(m.iron.mesh.p)  # nodes on the face of two materials are there once for each
    A = arr(y["A"])
    assert A.max() == pytest.approx(m.state["A"].max(), rel=1e-6) and abs(A[np.abs(nodes[:, 0]) < 1e-6]).max() == 0.0
    assert arr(y["mu"]).min() > 1.0 and 1.5 < arr(y["B"]).max() < 4.0
    for g in d["grids"]:  # from the symmetry lines on; on x = 0, where A is odd, the field runs along y
        B = arr(g["B"]).reshape(g["ny"], g["nx"], 2)
        assert g["x0"] == 0.0 and g["y0"] == 0.0
        assert np.abs(B[0, :, 0]).max() < 1e-3 * np.abs(B[0, :, 1]).max()  # on y = 0 it crosses the line
    centre = arr(d["grids"][1]["B"])[:2]
    assert centre[1] == pytest.approx(sum(m.harmonics(17e-3).real[:1]), rel=1e-4)


def test_transient_page(tmp_path):
    """The page of a transient holds every quantity per time and point, the graphs, and the viewer's script; the
    numbers in it are the model's (the interstrand current of one point at one time, through the 16-bit packing)."""
    import base64
    import json
    import warnings

    from rebco_ai.coils.coil import _dynamics, _symmetric_part
    from rebco_ai.io.roxie import read_coil
    from rebco_ai.post.roxie_view import write_transient_viewer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    sd = _dynamics(coil, *_symmetric_part(coil), lambda t: min(t, 1.0), strands=(1, 4), tau=0.01, twist_pitch=0.1, Rc=50e-6, Ra=10e-6, pc=True)
    out = sd.run(np.linspace(0, 1.2, 13), order=2)
    page = write_transient_viewer(sd, out, tmp_path / "t.html", R_ref=0.017).read_text()
    d = json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])
    f = d["frames"]
    assert len(f["t"]) == 13 and set(f["q"]) == {"pc", "ifc", "isc", "all", "B", "dB", "i", "p", "s1", "s3", "s5"} and len({c["id"] for c in f["curves"]}) == len(f["curves"])
    assert d["coil"]["n"] == sd.N and d["mirror"] == [1, 1] or d["mirror"] != [0, 0]
    v = np.frombuffer(base64.b64decode(f["q"]["i"]["v"]), "<i2").reshape(13, sd.N) * f["q"]["i"]["scale"]
    k = int(np.abs(out[7]["i"]).argmax())
    assert abs(v[7, k] / (out[7]["i"][k] / sd.per_point[k]) - 1) < 1e-3  # 16 bits of the largest value
    by = {c["name"]: c for c in f["curves"]}
    assert {"B3 persistent", "B3 sum", "b3", "P interstrand", "E persistent (work)", "Differential inductance", "Flux linkage", "Current"} <= set(by)
    assert {c["unit"] for c in f["curves"]} >= {"T", "W/m", "J/m", "mH/m", "A"}  # an axis per unit in the page
    assert abs(by["P interstrand"]["y"][7] / (len(sd.ops.images) * out[7]["P_is"].sum()) - 1) < 1e-12
    # the relative multipole is the total's, transport current and magnetisation, over the main field (units of 1e-4)
    C0 = np.asarray(sd.coil.harmonics(0.017, 0.0, 0.0, 7))
    tot = C0 * out[7]["I"] / sd.I0 + sum(sd.harmonics(out[7], 0.017, 7).values())
    assert abs(by["b3"]["y"][7] - 1e4 * tot[2].real / tot[0].real) < 1e-9 * abs(by["b3"]["y"][7]) + 1e-12
    assert 'id="tree"' in page and 'id="props"' in page and "ROXIE<sub>ai</sub>" in page  # tree, settings, the logo


def test_field_quality_of_the_aperture(tmp_path):
    """The aperture's plot holds 1e4 |B - B_main| / |B_main| from the harmonics: at a node on the reference circle it
    is the sum of the other multipoles there, and for this dipole the main one is n = 1."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    d = json.loads(write_viewer(coil, tmp_path / "s.html", R_ref=0.02).read_text().split("const D = ", 1)[1].split(";\n", 1)[0])["aper"]
    p = np.frombuffer(base64.b64decode(d["p"]), "<f4").reshape(-1, 2) * 1e-3
    err = np.frombuffer(base64.b64decode(d["err"]), "<f4")
    C = coil.harmonics(0.02, 0.0, 0.0, 15)
    k = int(np.argmin(np.abs(np.hypot(p[:, 0], p[:, 1]) - 0.015) + np.abs(p[:, 1] - 0.3 * p[:, 0])))
    z = (p[k, 0] + 1j * p[k, 1]) / 0.02
    ref = 1e4 * abs(sum(C[n] * z**n for n in range(1, 15))) / abs(C[0])
    assert d["main"] == 1 and abs(err[k] / ref - 1) < 1e-4 and d["cap"] > 0


def test_quench_page_with_its_circuit(tmp_path):
    """The page of a quench run holds the cables' temperatures per time, the hot spot, the MIITs and the quench
    resistance as curves, and the circuit that ran: every element with its nodes and its current per time, every node's
    potential, and the switches' states (the dump switch is closed before the detection is validated and open after)."""
    import json
    import warnings

    from rebco_ai.circuits import energy_extraction
    from rebco_ai.io.roxie import read_coil
    from rebco_ai.post.roxie_view import write_transient_viewer
    from rebco_ai.quench.strands import StrandQuench

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    sd = coil.dynamics(energy_extraction(0.03, None, 8000.0), length=2.0, strands=(1, 6))
    q = StrandQuench(sd, n_value=30).protect(0.1, validation=0.002, switches=dict(converter_switch=("open", 0.0), dump_switch=("open", 0.0)))
    out = q.run(np.r_[0, np.geomspace(1e-4, 0.02, 10)], hot={4: 15.0})
    page = write_transient_viewer(q, out, tmp_path / "q.html", shares=()).read_text()
    d = json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])
    c, f = d["circuit"], d["frames"]
    assert [e["kind"] for e in c["elements"]].count("Winding") == 1 and c["nodes"][0] == "0" and set(c["V"]) == set(c["nodes"][1:])
    assert c["state"]["dump_switch"][0] is True and c["state"]["dump_switch"][-1] is False
    assert abs(c["I"]["magnet"][0] - 8000.0) < 1e-6 and abs(c["I"]["dump"][-1] / out[-1]["Iw"][0] - 1) < 1e-3  # after the switch the dump carries it
    names = {x["name"] for x in f["curves"]}
    assert {"Hot spot", "MIITs", "R quench magnet", "I magnet (coil)", "I dump", "V a", "E dump", "P Joule", "P total", "E total"} <= names and "T" in f["q"] and "pj" in f["q"]
    assert "function CK()" in page
    # the classical hot-spot curves: temperature against MIITs, with an abscissa of their own
    mc = [x for x in f["curves"] if x["group"] == "MIITs curves"]
    assert len(mc) == 5 and all(x["xunit"].startswith("MIITs") and x["x"][0] == 0.0 and x["y"][-1] == 400.0 for x in mc)
    assert 5.0 < mc[0]["x"][-1] < 200.0 and mc[-1]["x"][-1] < mc[0]["x"][-1]  # tens of MA^2 s to 400 K, fewer in a field


def test_load_lines_in_the_static_page(tmp_path):
    """ROXIE's load-line plot: per block the line from the origin through (peak field, current) and the critical
    current of the block's cable against the field. The working point lies below the critical current at its field,
    and the line is drawn on to where it crosses the critical curve."""
    import warnings

    from rebco_ai.io.roxie import read_coil
    from rebco_ai.post.roxie_view import write_viewer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coil = read_coil(DATA / "invented.data", DATA / "invented.cadata", jc_data="raw")
    d = carried(write_viewer(coil, tmp_path / "s.html"))
    by = {c["id"]: c for c in d["curves"]}
    blocks = sorted(int(k[2:]) for k in by if k.startswith("ll"))
    assert blocks and all(f"ic{b}" in by for b in blocks) and all(c["xunit"] == "B (T)" for c in by.values())
    for b in blocks:
        ll, ic = by[f"ll{b}"], by[f"ic{b}"]
        assert ll["x"][0] == 0.0 and ll["y"][0] == 0.0 and abs(ll["y"][1] - abs(coil.current[b])) < 1e-9
        assert np.interp(ll["x"][1], ic["x"], ic["y"]) > ll["y"][1]  # the margin: the working point is below the critical current
        assert ll["y"][2] >= ll["y"][1] and np.all(np.diff(ic["y"]) <= 0)
