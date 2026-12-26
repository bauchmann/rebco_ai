"""ROXIE's .iron language read into outlines and an ``IronMesh`` (``rebco_ai.io.roxie_iron``, ``em2d.outline``), against ROXIE
26.1's own mesher and field on an invented yoke that uses every line type, an include, conditions, a hole and two
materials."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.io.roxie import RoxieNotSupported, read_bhdata, read_iron

DATA = Path(__file__).parent / "data" / "roxie"
YOKE = DATA / "yoke.iron"


def area(o):
    return 0.5 * float(np.sum(o[:, 0] * np.roll(o[:, 1], -1) - o[:, 1] * np.roll(o[:, 0], -1)))


def distance(q, polygons):
    """Of the points q from the nearest edge of closed polygons."""
    best = np.full(len(q), np.inf)
    for a in polygons:
        d = np.roll(a, -1, axis=0) - a
        r = q[:, None] - a[None]
        t = np.clip((r * d).sum(2) / np.maximum((d * d).sum(1), 1e-300), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(r - t[..., None] * d, axis=2).min(axis=1))
    return best


def small(tmp_path, body):
    f = tmp_path / "x.iron"
    f.write_text("HyperMesh;\nPi = 3.14159265;\n" + body)
    return f


SQUARE = """kp1=[0,0]; kp2=[2,0]; kp3=[2,2]; kp4=[0,2]; kpa=[1.4,2]; kpb=[0.6,2];
ln1=HyperLine(kp1,kp2,"Line"); ln2=HyperLine(kp2,kp3,"Line"); ln3=HyperLine(kp3,kpa,"Line");
lnc=HyperLine(kpa,kpb,"Arc",0.4); ln4=HyperLine(kpb,kp4,"Line"); ln5=HyperLine(kp4,kp1,"Line");
ar1=HyperArea(ln1,ln2,ln3,lnc,ln4,ln5,BHiron1);
"""


def test_outlines_are_those_of_roxies_mesher():
    """Every point that ROXIE puts on a line lies on ours, to its single precision and our chords: 2 um of 180 mm."""
    g = read_iron(YOKE, half_circles="in")
    assert g.materials == ["BHiron1", "BHiron2"] and g.holes == {"aryoke": ["arhole", "arpin"]}
    assert distance(np.loadtxt(DATA / "yoke_outline_roxie.txt"), [g.outline(a, 5e-4, 40, 0.005) for a in g.areas]).max() < 2e-6


def test_a_half_circle_is_the_users_choice(tmp_path):
    with pytest.raises(ValueError, match="yoke.iron:.*diameter"):  # as ROXIE: it refuses
        read_iron(YOKE).outline("aryoke", 5e-3)
    f, half = small(tmp_path, SQUARE + "Mirrorx;"), 0.5 * np.pi * 0.4**2
    fine = lambda g, a="ar1": area(g.outline(a, 1.0, 2, 1e-3))
    for choice, A in (("in", 4 - half), ("out", 4 + half), ({"lnc": "in"}, 4 - half), ({"lnc": ("out", "ar1")}, 4 + half)):
        g = read_iron(f, half_circles=choice)
        assert fine(g) == pytest.approx(A, rel=1e-6) and fine(g, "ar1_yyy") == pytest.approx(A, rel=1e-6)
    assert fine(read_iron(f, half_circles={"lnc": "in", "lnc_yyy": "out"}), "ar1_yyy") == pytest.approx(4 + half, rel=1e-6)
    with pytest.raises(KeyError, match="ln1"):
        read_iron(f, half_circles={"ln1": "in"})
    with pytest.raises(ValueError, match="'in'"):
        read_iron(f, half_circles="left")


def test_half_circle_as_roxie_draws_it_follows_the_rounding(tmp_path):
    """Points handed on with six significant digits: a little too far apart, and the area's sense decides (r > 0:
    out); a little too close, and the ordinary rule does (clockwise from the first point: here into the area)."""
    for x, sign in (("0.5999994", 1), ("0.6000006", -1)):
        f = small(tmp_path, SQUARE.replace("kpb=[0.6,2]", f"kpb=[{x},2]"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            A = area(read_iron(f).outline("ar1", 1.0, 2, 1e-3))
        assert any("diameter" in str(v.message) for v in w)
        assert A - 4 == pytest.approx(sign * 0.5 * np.pi * 0.16, rel=1e-3)


def test_the_language(tmp_path):
    v = read_iron(small(tmp_path, """a = -2^2; b = 2*(3-1)/4; c = 2^3^2; kpa = [2 @ Pi/2]; d = kpa.y + (kpa-[0,1]).y; e = Abs([3,4]);
        dv R = 5; if a > 3 & !(b == 2)  f = 1; else f = 2; endif  if FALSE g = undefined_thing; endif""")).values  # fmt: skip
    assert v["a"] == 4.0 and v["b"] == 1.0 and v["c"] == 512.0 and v["e"] == 5.0 and v["f"] == 1.0 and "g" not in v
    assert v["d"] == pytest.approx(3.0) and v["R"] == 5.0
    assert read_iron(small(tmp_path, "dv R = 5; s = 2*R;"), design=dict(R=7)).values["s"] == 14.0


@pytest.mark.parametrize(("body", "error", "text"), [
    ("a = b;", SyntaxError, "x.iron:3: 'b' is not defined"),
    ("a = 1 b = 2;", SyntaxError, "x.iron:3: ';' expected"),
    ('kp1=[0,0]; kp2=[1,0];\nln1=HyperLine(kp1,kp2,"Wiggle"); ar1=HyperArea(ln1,ln1,BHiron1);', RoxieNotSupported, "x.iron:4: HyperLine of type 'Wiggle'"),
    ("Extrude(1,2,3,4);", RoxieNotSupported, "x.iron:3: statement 'Extrude'"),
    ("define(a, 3)", RoxieNotSupported, "m4"),
    ("include(nowhere.mod)", FileNotFoundError, "nowhere.mod"),
    ('kp1=[0,0]; kp2=[1,0]; kp3=[1,1]; kp4=[5,5]; ln1=HyperLine(kp1,kp2,"Line"); ln2=HyperLine(kp2,kp3,"Line"); ln3=HyperLine(kp3,kp4,"Line"); ar1=HyperArea(ln1,ln2,ln3,BHiron1);',
     ValueError, "do not close"),
])  # fmt: skip
def test_errors_name_the_place(tmp_path, body, error, text):
    import re

    with pytest.raises(error, match=re.escape(text)):
        g = read_iron(small(tmp_path, body))
        g.outline("ar1", 1.0)


def test_bhdata(tmp_path):
    c = read_bhdata(DATA / "yoke.bhdata")
    assert set(c) == {"BHiron1", "BHiron2"} and c["BHiron1"].pack == 0.97
    f = tmp_path / "b"
    f.write_text("BHiron1\n3 1.0\n0 0\n1.0 100.\n1.5 1000.  comment\n9 9\nBHiron2\n5 1.0\n0 0\n1 100\n")
    assert set(read_bhdata(f)) == {"BHiron1"}
    with pytest.raises(ValueError, match="BHiron2"):
        read_bhdata(f, ["BHiron2"])


def test_mesh_from_outlines_two_bodies_and_a_hole():
    pytest.importorskip("gmsh")
    from rebco_ai.em2d.outline import mesh_outlines

    box = lambda x0, x1, y0, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    m = mesh_outlines([(box(0, 1, 0, 1), [box(0.4, 0.6, 0.4, 0.6)], 1), (box(1, 2, 0, 1), [], 2)], 0.2, mirror_x=-1, mirror_y=1)
    X = m.p[m.tri]
    d1, d2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    A = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    assert A[m.region == 1].sum() == pytest.approx(0.96) and A[m.region == 2].sum() == pytest.approx(1.0)
    assert m.L.sum() == pytest.approx(0.8 + 2.0 + 1.0)  # hole, top, right: not the shared face, not the symmetry lines
    np.testing.assert_allclose(m.p[m.dir_nodes, 0], 0.0)
    with pytest.raises(ValueError, match="both sides"):
        mesh_outlines([(box(-1, 1, 0, 1), [], 1)], 0.3, mirror_x=1)


def test_dipole_in_its_yoke_is_roxies():
    """Field and margins per strand and harmonics of the coil in saturated iron (B1 5.8 T). What is left is the two meshes':
    B1 to 2e-4 and b_n to 0.15 units (b3 is 418), 1.5 mT on a strand. Beyond the critical surface ROXIE writes a temperature margin
    of zero, this code the negative one."""
    pytest.importorskip("gmsh")
    pytest.importorskip("roxieapi")
    from rebco_ai.io.roxie import read_coil

    c = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    m = c.with_iron(YOKE, DATA / "yoke.bhdata", h=6e-3, per_element=4, half_circles="in")
    C = m.harmonics(17e-3).real
    assert C[0] == pytest.approx(-5.765149, rel=2e-4)
    np.testing.assert_allclose(1e4 * C[2:9:2] / C[0], [417.88724, 27.45559, 19.76151, -3.59358], atol=0.15)
    ref, g = np.loadtxt(DATA / "yoke_roxie.txt"), m.margins()
    d = np.hypot(1e3 * g["x"][None] - ref[:, :1], 1e3 * g["y"][None] - ref[:, 1:2])
    j = d.argmin(axis=1)
    assert d.min(axis=1).max() < 1e-6
    np.testing.assert_allclose(g["B"][j], ref[:, 2], atol=1.5e-3)
    np.testing.assert_allclose(100 * g["margin"][j], ref[:, 3], atol=5e-2)
    np.testing.assert_allclose(np.maximum(g["dT"][j], 0.0), ref[:, 4], atol=3e-3)
