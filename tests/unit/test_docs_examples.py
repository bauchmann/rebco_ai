"""The documentation an agent or a person works from cannot rot unnoticed: the two quick-start examples run and
give their numbers, AGENTS.md shows them verbatim, every ``import`` of the package written in the user
documentation still resolves, and the version the documents name is the installed one."""

import importlib
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

import rebco_ai
from rebco_ai.post import report

ROOT = Path(__file__).parents[2]
DOCS = [ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "llms.txt", *sorted((ROOT / "docs" / "user").glob("*.md"))]
IMPORT = re.compile(r"^\s*(?:>>> )?from (rebco_ai[\w.]*) import ([\w, ]+?)\s*(?:#.*)?$", re.MULTILINE)


def _code_blocks(text):
    return re.findall(r"```python\n(.*?)```", text, re.DOTALL)


def _body(path):
    """An example file without its module docstring."""
    return path.read_text().split('"""', 2)[2].strip()


@pytest.mark.parametrize("name, key, value", [("quickstart_2d", "Q", 1.3516e-2), ("quickstart_3d", "end", 3.9237e-5)])
def test_quick_start_examples_run_and_agents_md_shows_them(name, key, value, tmp_path, monkeypatch, capsys):
    path = ROOT / "examples" / f"{name}.py"
    monkeypatch.chdir(tmp_path)
    ns = runpy.run_path(str(path))
    got = ns[key] if key == "Q" else ns[key]["Qtr"]
    # 1e-3: the numbers are a property of the discretisation written in the file, the same on ARM and x86 to
    # many more digits than that; the bound only says "this example still computes what the document quotes"
    np.testing.assert_allclose(got, value, rtol=1e-3)
    assert (tmp_path / "runs" / f"{name}.html").stat().st_size > 1e6 and "loss" in capsys.readouterr().out
    if name == "quickstart_2d":  # the report names the scheme that ran: it said "implicit Euler" for every 2D run until 0.100.1
        assert "BDF2" in report.load(tmp_path / "runs" / f"{name}.html")["solver"]["time_integration"]
    if name == "quickstart_2d":  # against Brandt's strip in the critical state: n = 30 is close to it
        np.testing.assert_allclose(got, ns["Q_brandt"], rtol=0.01)
    assert _body(path) in [b.strip() for b in _code_blocks((ROOT / "AGENTS.md").read_text())], f"AGENTS.md does not show examples/{name}.py as it is"


def test_every_import_written_in_the_user_documentation_resolves():
    found = 0
    for doc in DOCS:
        for mod, names in IMPORT.findall(doc.read_text()):
            m = importlib.import_module(mod)
            for nm in names.split(","):
                nm = nm.strip().split(" as ")[0]
                if not hasattr(m, nm):
                    importlib.import_module(f"{mod}.{nm}")  # a submodule that is not loaded yet
                found += 1
    assert found > 60


def test_the_documents_name_the_installed_version():
    v = rebco_ai.__version__
    for doc in (ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "llms.txt", ROOT / "docs" / "user" / "README.md"):
        assert f"@v{v}" in doc.read_text() or f"({v}" in doc.read_text(), f"{doc.name} does not name version {v}"


def test_the_examples_of_the_conductors_page_run():
    """``docs/user/CONDUCTORS.md`` has one example per conductor type; they run one after the other as one script (a
    later one uses the names of an earlier one, as a reader would), and give what the text beside them says."""
    ns = {}
    blocks = _code_blocks((ROOT / "docs" / "user" / "CONDUCTORS.md").read_text())
    assert len(blocks) == 6
    for b in blocks:
        exec(compile(b, "CONDUCTORS.md", "exec"), ns)  # noqa: S102
    assert ns["Kc"] == 3.0e4 and ns["tape"].heat() is ns["tape"].layup
    assert np.all(ns["Ic"] > 0) and ns["Ic"][1] < ns["Ic"][0] and 0.0 < ns["tau"] < 1.0 and ns["filaments"] is not None
    np.testing.assert_allclose(ns["Ic_cable"], 36 * ns["Ic"], rtol=1e-13)
    assert ns["T"].shape == (36, 36) and abs(ns["T"].sum()) < 1e-9 * np.abs(ns["T"]).max()
    assert sorted(ns["pairs"]) == [(0, 1), (0, 4), (1, 2), (2, 3), (3, 4)] and len(ns["model"].contacts) == 5
    assert ns["share"][0] == 0.0 and ns["E"][0] == pytest.approx(2e-3)
    # the coil of stacks in the plane: 3 turns of 5 tapes in the quarter, the rest images; a loss after the ramp
    assert len(ns["plane"].sheets) == 15 and len(ns["coil"].turns) == 12 and ns["out"][-1]["Q"] > 0.0


def test_the_examples_of_the_coils_page_run():
    """``docs/user/COILS.md``: a coil in the plane, a no-insulation coil in r-z, a 3D winding and its cross-section,
    run one after the other as one script, and give what the text beside them says."""
    ns = {}
    blocks = _code_blocks((ROOT / "docs" / "user" / "COILS.md").read_text())
    assert len(blocks) == 12
    for b in blocks:
        exec(compile(b, "COILS.md", "exec"), ns)  # noqa: S102
    assert len(ns["quench"].heat.ifaces) == 5 and ns["heated"][-1]["T"].min() > 20.0 and ns["quench"].energy["network"] > 0.0
    assert ns["both"].nc == 2 and list(ns["magnet"].supplies) == ["inner", "outer"]
    assert np.allclose(ns["trim"][0]["I"][[0, -1]], [40.0, 0.0], atol=1e-9) and np.allclose(ns["trim"][1]["I"][[0, -1]], [40.0, 20.0])  # per tape
    assert ns["induced"][-1]["I"][0] > 1.0 and ns["induced"][-1]["I"][1] < -0.5
    assert len(ns["model"].sheets) == 15 and ns["model"].nc == 1 and ns["ramp"][-1]["Q"] > 0.0
    I = ns["charge"][-1]["I"]
    assert ns["ni"].nc == 6 and np.all(I > 0.0) and np.all(I < 50.0) and np.ptp(I) > 0.0  # the turns lag, and not alike
    assert len(ns["model3d"].contacts) == 2 and [e["name"] for e in ns["model3d"].electrodes] == ["in", "mid", "out"]
    assert ns["track"].network() == [] and ns["double"].s_tri.max() <= 4.0
    lim = {c: r["limits"]["load_line"] for c, r in ns["by_criterion"].items()}  # the shared current is the less critical
    assert 0.0 < lim["shared"] < lim["uniform"] < 1.0 and 0.0 < ns["weakest"] < 1.0 and ns["limits"]["fraction"] < lim["self-consistent"]
    # the further paths: open paths with terminals at their ends, the spline's bending, a flared racetrack, a pair of canted layers
    assert [len(ns[k].model().electrodes) for k in ("lead", "hop")] == [2, 2] and np.abs(ns["strain"]["hard"]).max() > 1.0 and np.abs(ns["strain"]["twist"]).max() < 0.1
    assert np.allclose(ns["jump"].end_direction, [0.0, 0.0, 1.0]) and ns["jump"].end[0] == pytest.approx(2.0 * 50e-3 * (1.0 - np.cos(0.2))) and len(ns["linked"].model().electrodes) == 2
    assert ns["windable"] and np.abs(ns["bent"]["hard"]).max() < 0.1 and ns["gap"] < 1e-8 and ns["kink"] < 1e-7 and ns["joined"].length > 0.38
    assert len(ns["on_ear"].model().electrodes) == 2 and len(ns["clover"].model().electrodes) == 2
    assert ns["fits"] and np.abs(ns["cost"]["hard"]).max() < 20.0 and len(ns["tape_cct"].model().electrodes) == 2 and ns["combined"].info()["skew_orders"] == [1]
    assert ns["oval"].info()["semi_axes_m"] == [25e-3, 10e-3] and ns["b3_per_amp"] < 0.0
    assert len(ns["pure"]) == 35 and ns["units"][1:14].max() < 1e-6 and len(ns["dipole_layer"].pieces) == 69
    assert ns["single"].clearance > 5e-3 and len(ns["serpentine"].pieces) == 13 and ns["bezier_end"].regression(12e-3).max() < 1.0
    assert len(ns["flared"].model().contacts) == 1 and ns["canted"].model().circuit_names == ["inner: in", "outer: in"]
    # the end of a cos-theta coil: six cables at 17 stations, the turn closed, the straight part the 2D block's corners
    assert ns["end"].corners.shape == (6, 17, 4, 3) and ns["points"].shape == (6, 17, 4, 3) and np.all(ns["points"][:, 1, :, 2] == 0.2)
    np.testing.assert_allclose(ns["points"][0, 0, 0, :2], ns["block"][-1].corners()[3], atol=1e-15)
    assert ns["turn"].length > 4 * 0.2 and ns["end"].torsion.shape == (6, 17)
    assert (ns["section"].metric, len(ns["section"].turns), ns["model2d"].nc) == ("axi", 8, 8)
    assert len(ns["heat"].heat.ifaces) == 1 and ns["heat"].heat.volume() > 0.0


def test_the_task_map_points_at_pages_and_headings_that_exist():
    """``AGENTS.md`` sends a reader to "a page: a heading in it", and ``USAGE.md`` lists every page with its
    sections (one long page until 0.122.28, pages per task since). A heading that is renamed, or a section that
    moves to another page, without the two tables following would leave a reader in front of nothing."""
    user = ROOT / "docs" / "user"
    heads = {p.name: [line.lstrip("# ") for line in p.read_text().splitlines() if line.startswith("#")] for p in user.glob("*.md")}
    cells = re.findall(r"`(\w+\.md)`: ([^|;]+)", (ROOT / "AGENTS.md").read_text().split("## I want X")[1].split("\n## ")[0])
    assert len(cells) > 20
    for page, section in cells:
        section = section.split(" (")[0].strip()
        assert any(h.startswith(section) for h in heads[page]), f"AGENTS.md: {page} has no heading '{section}'"
    rows = re.findall(r"^\| \[`(\w+\.md)`\]\((\w+\.md)\) \| [^|]+ \| ([^|]+) \|$", (user / "USAGE.md").read_text(), re.MULTILINE)
    assert len(rows) >= 8
    for page, link, sections in rows:
        assert page == link and page in heads
        if page != "CONDUCTORS.md":
            for section in sections.split("; "):
                assert section.strip() in heads[page], f"USAGE.md: {page} has no heading '{section.strip()}'"
    for line in (ROOT / "llms.txt").read_text().splitlines():
        for path in re.findall(r"\]\(([^)]+)\)", line):
            assert (ROOT / path).exists(), f"llms.txt links {path}, which does not exist"
