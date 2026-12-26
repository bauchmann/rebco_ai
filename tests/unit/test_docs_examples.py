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
