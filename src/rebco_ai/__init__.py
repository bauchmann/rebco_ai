"""rebco_ai: screening currents, coupling currents, AC loss and heat transport in REBCO conductors."""

import json as _json
import re as _re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path as _Path


def _find_version():
    """The version of the code that runs, which is not always what the installed metadata says:
    - a copy packed for a cluster job (``cluster.submit`` writes ``_packed.json`` beside this file) has no metadata;
    - a checkout installed in editable mode keeps the version of the day it was installed: the tree's own
      ``pyproject.toml`` says what runs."""
    here = _Path(__file__).resolve()
    packed = here.with_name("_packed.json")
    if packed.is_file():
        try:
            return str(_json.loads(packed.read_text())["version"])
        except (OSError, ValueError, KeyError):
            pass
    pyproject = here.parents[2] / "pyproject.toml" if len(here.parents) > 2 else None
    if pyproject is not None and pyproject.is_file():
        text = pyproject.read_text()
        m = _re.search(r'^version\s*=\s*"([^"]+)"', text, _re.MULTILINE)
        if m and _re.search(r'^name\s*=\s*"rebco_ai"', text, _re.MULTILINE):
            return m.group(1)
    try:
        return version("rebco_ai")
    except PackageNotFoundError:
        return "0+unknown"


__version__ = _find_version()
