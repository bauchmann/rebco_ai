"""The modules moved in 0.121.0 (DECISIONS D60 step 2, D67): every old path still imports, warns once with the new
path, and hands out the new module itself, so that a class is one class under both names."""

import importlib
import sys

import pytest

from rebco_ai._moved import MovedWarning

MOVED = {
    "rebco_ai.em2d.quench": "rebco_ai.quench.sheets2d",
    "rebco_ai.em3d.quench": "rebco_ai.quench.sheets3d",
    "rebco_ai.em2d.strand_quench": "rebco_ai.quench.strands",
    "rebco_ai.em2d.strand_quench_z": "rebco_ai.quench.along",
    "rebco_ai.em2d.strand_quench_r": "rebco_ai.quench.fronts",
    "rebco_ai.em2d.circuit": "rebco_ai.circuits",
    "rebco_ai.em3d.cables": "rebco_ai.conductors.tape_cables",
    "rebco_ai.em3d.windings": "rebco_ai.coils.windings",
}


@pytest.mark.parametrize("old", sorted(MOVED))
def test_old_path_warns_and_is_the_new_module(old):
    new = MOVED[old]
    sys.modules.pop(old, None)
    with pytest.warns(MovedWarning, match=new.replace(".", r"\.")) as seen:
        module = importlib.import_module(old)
    assert module is importlib.import_module(new)
    assert "rebco_ai" not in seen[0].filename.split("/")[-2:], "the warning points at the importer, not into the package"
    parent, _, name = old.rpartition(".")
    assert getattr(importlib.import_module(parent), name) is module


def test_circuits_keeps_every_name():
    """``circuits`` became a package of three modules; what was imported from the one module still is."""
    import rebco_ai.circuits as c

    names = ["C", "Diagonal", "Diode", "DiodeString", "L", "LumpedWindings", "Network", "NetworkRows", "R", "Switch",
             "TurnLadder", "V", "Winding", "bdf", "cliq", "energy_extraction", "esc", "turn_contact_resistance"]  # fmt: skip
    assert sorted(c.__all__) == sorted(names)
    assert all(hasattr(c, n) for n in names)


def test_package_imports_no_old_path():
    """Nothing in the package uses a path that will go: importing all of it raises no MovedWarning."""
    import subprocess

    code = ("import pkgutil, importlib, rebco_ai\n"
            f"old = {sorted(MOVED)!r}\n"
            "for m in pkgutil.walk_packages(rebco_ai.__path__, 'rebco_ai.'):\n"
            "    if m.name in old or m.name.startswith(('rebco_ai.roxie', 'rebco_ai.cluster.__main__')) or 'gpu' in m.name:\n"
            "        continue\n"
            "    importlib.import_module(m.name)\n")  # fmt: skip
    run = subprocess.run([sys.executable, "-W", "error::FutureWarning", "-c", code], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-800:]
