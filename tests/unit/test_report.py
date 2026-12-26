"""Run reports (docs/user/DOCUMENTATION_STANDARD.md): the file is self-contained, complete or says what is
missing, survives a failing run, and gives back what went in."""

import hashlib
import re
import warnings

import numpy as np
import pytest

from rebco_ai.materials import critical_current as cc
from rebco_ai.materials import senatore, thermal
from rebco_ai.post import report


def _full(tmp_path, name="demo"):
    deck = tmp_path / "input.geo"
    deck.write_text("// a mesh script\nPoint(1) = {0, 0, 0};\n")
    out = tmp_path / "result.csv"
    with report.RunReport(name, purpose="unit test of the report", path=tmp_path / f"{name}.html", external_versions={"getdp": "3.5.0"}) as rep:
        rep.add_inputs(dict(I=np.float64(400.0), ramp=[0.0, 1.0], nested=dict(n=np.int64(3))))
        rep.attach_file(deck)
        seg = np.array([[[0.0, 0.0], [1e-3, 0.0]], [[1e-3, 0.0], [2e-3, 0.0]], [[0.0, 1e-4], [2e-3, 1e-4]]])
        rep.add_geometry_2d({"tapes": seg}, polygons={"yoke": [np.array([[0, 0.01], [0.01, 0.01], [0.01, 0.02]])]}, params=dict(width=2e-3))
        rep.add_mesh_3d(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), np.array([[0, 1, 2], [0, 1, 3]]), title="surface")
        rep.add_material(senatore.superox(20.0), role="REBCO")
        rep.add_material(cc.KcFleiter.fujikura_2014(20.0), role="REBCO, Fleiter form")
        rep.add_material(thermal.Hastelloy(), role="substrate", T=(4.0, 300.0))
        rep.add_material(thermal.Copper(100.0), role="stabiliser", T=(4.0, 300.0))
        t = np.linspace(0, 1, 11)
        rep.add_excitation(t, {"I (A)": 400 * t})
        rep.add_solver_settings(dict(rtol=1e-6, method="test"))
        warnings.warn("something the reader should see", stacklevel=1)
        rep.count(steps=10, newton=31)
        rep.count(steps=1)
        rep.add_result("Loss", t, {"Q (J/m)": t**2, "with a gap": np.where(t > 0.5, np.nan, t)}, xlabel="t (s)")
        rep.add_scalar("loss per cycle", 0.123, "J/m")
        np.savetxt(out, np.column_stack([t, t**2]))
        rep.add_data_file(out, where="eos:/somewhere/result.csv", embed=True)
    return rep.path, deck, out


def test_report_is_complete_self_contained_and_readable_back(tmp_path):
    path, deck, out = _full(tmp_path)
    text = path.read_text()
    assert not re.search(r'<(script|link|img)[^>]+(src|href)=["\']https?:', text)  # nothing fetched from outside
    assert "Plotly" in text and len(text) > 4_000_000  # the plotting library is inside
    rec = report.load(path)
    assert rec["status"] == "COMPLETED" and rec["missing_sections"] == [] and "— MISSING" not in text
    assert rec["inputs"]["inputs"] == dict(I=400.0, ramp=[0.0, 1.0], nested=dict(n=3))  # as used, plain numbers
    m = rec["identity"]["machine"]
    assert m["cpu"] and m["cores_logical"] >= 1 and m["memory_GB"] > 0 and "numba_threads" in m and m["blas"]
    v = rec["code"]["versions"]
    assert all(k in v for k in ("python", "rebco_ai", "numpy", "scipy", "numba")) and rec["code"]["external"] == {"getdp": "3.5.0"}
    g = rec["code"]["rebco_ai_git"]
    assert g is None or (len(g["commit"]) == 40 and isinstance(g["dirty"], bool))
    c = rec["computation"]
    assert c["wall_s"] > 0 and c["peak_memory_MB"] > 10 and c["counters"] == dict(steps=11, newton=31)
    assert [w["message"] for w in rec["warnings"]] == ["something the reader should see"]
    roles = {mt["role"]: mt for mt in rec["materials"]}
    assert "figshare" in roles["REBCO"]["info"]["source"]["url"] and len(roles["REBCO"]["figs"]) == 3  # Ic(B), Ic(angle), n
    assert roles["REBCO, Fleiter form"]["range_plotted"]["B"][0] == 0.5 and "no n-value" in roles["REBCO, Fleiter form"]["notes"][0]
    assert "beyond the law's own range" in roles["substrate"]["notes"][0] and roles["stabiliser"]["notes"] == []
    assert rec["geometry"][0]["stats"]["tapes"]["count"] == 3 and rec["geometry"][1]["stats"]["mesh"]["triangles"] == 2
    assert rec["data"][0]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest() and rec["data"][0]["location"].startswith("eos:")
    # the embedded files come back bit for bit: the report alone is enough to rerun
    got = report.extract_files(path, tmp_path / "again")
    assert {p.name for p in got} >= {"input.geo", "result.csv"}
    assert (tmp_path / "again" / "input.geo").read_bytes() == deck.read_bytes()


def test_incomplete_report_says_so(tmp_path):
    with report.RunReport("bare", purpose="nothing added", path=tmp_path / "bare.html") as rep:
        pass
    rec = report.load(rep.path)
    assert len(rec["missing_sections"]) == 6 and rep.path.read_text().count("— MISSING") == 6


def test_failed_run_still_writes_its_report(tmp_path):
    with pytest.raises(ZeroDivisionError), report.RunReport("crash", purpose="fails half way", path=tmp_path / "crash.html") as rep:
        rep.add_inputs(dict(a=1))
        rep.checkpoint()
        assert report.load(rep.path)["status"] == "RUNNING"  # what a killed run leaves behind
        1 / 0  # noqa: B018
    rec = report.load(tmp_path / "crash.html")
    assert rec["status"] == "FAILED" and "ZeroDivisionError" in rec["failure"] and rec["inputs"]["inputs"] == dict(a=1)
    assert "did not complete" in (tmp_path / "crash.html").read_text()


def test_not_a_report(tmp_path):
    (tmp_path / "x.html").write_text("<html></html>")
    with pytest.raises(ValueError, match="not a rebco_ai run report"):
        report.load(tmp_path / "x.html")


def test_json_writer_replaces_numbers_that_are_not_finite_and_leaves_text_alone():
    """Until 0.115.0 the writer replaced the letters "NaN" and "Infinity" in the finished JSON text: a note
    that mentions NaN came out as "null", and so did base64 data in which the letters occur by chance (a plotly
    typed array; reported by a project whose 3D figure was corrupted). Numbers that are not finite become
    null wherever they sit: in lists, tuples, numpy arrays and numpy scalars."""
    import json

    import numpy as np

    from rebco_ai.post.report import _dumps

    src = {"note": "NaNs where refused; Infinity norm", "bdata": "AAxNaN9Q", "v": [1.0, float("nan"), -np.inf], "a": np.array([[1.0, np.nan], [np.inf, 2.0]]),
           "n": np.float64("nan"), "t": (1, np.int64(2)), "i": np.arange(3), "nested": [{"x": np.float32("inf")}]}  # fmt: skip
    out = json.loads(_dumps(src))
    assert out == {"note": "NaNs where refused; Infinity norm", "bdata": "AAxNaN9Q", "v": [1.0, None, None], "a": [[1.0, None], [None, 2.0]],
                   "n": None, "t": [1, 2], "i": [0, 1, 2], "nested": [{"x": None}]}  # fmt: skip
