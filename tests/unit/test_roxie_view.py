"""What the ROXIE-style viewer page carries (``rebco_ai.roxie.view``): the numbers in it against the model's own. How it looks
was compared by eye with ROXIE 26.1's plots of the same magnet (2026-12-17)."""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("roxieapi")

from rebco_ai.roxie import read_coil, write_viewer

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
