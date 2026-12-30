"""The modules moved in 0.121.0 and 0.122.0 (DECISIONS D60 step 2, D67): every old path still imports, warns once with the new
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
    # 0.122.0
    "rebco_ai.report": "rebco_ai.post.report",
    "rebco_ai.materials.sheet": "rebco_ai.conductors.sheet",
    "rebco_ai.materials.persistent": "rebco_ai.conductors.strand",
    "rebco_ai.roxie.iron": "rebco_ai.io.roxie_iron",
    "rebco_ai.roxie.view": "rebco_ai.post.roxie_view",
}

# names that went to several modules, and two that have a new name (DECISIONS D66)
NAMES = {
    ("rebco_ai.roxie", "RoxieCoil"): ("rebco_ai.coils", "Coil"),
    ("rebco_ai.roxie", "RoxieMagnet"): ("rebco_ai.coils", "Magnet"),
    ("rebco_ai.roxie", "read_coil"): ("rebco_ai.io.roxie", "read_coil"),
    ("rebco_ai.roxie", "read_cadata"): ("rebco_ai.io.roxie", "read_cadata"),
    ("rebco_ai.roxie", "read_iron"): ("rebco_ai.io.roxie", "read_iron"),
    ("rebco_ai.roxie", "read_bhdata"): ("rebco_ai.io.roxie", "read_bhdata"),
    ("rebco_ai.roxie", "IronGeometry"): ("rebco_ai.io.roxie", "IronGeometry"),
    ("rebco_ai.roxie", "RoxieNotSupported"): ("rebco_ai.coils", "NotSupported"),
    ("rebco_ai.roxie", "copper_wire"): ("rebco_ai.conductors.rutherford", "copper_wire"),
    ("rebco_ai.roxie", "write_viewer"): ("rebco_ai.post.roxie_view", "write_viewer"),
    ("rebco_ai.roxie", "write_transient_viewer"): ("rebco_ai.post.roxie_view", "write_transient_viewer"),
    ("rebco_ai.roxie", "write_quench_3d_viewer"): ("rebco_ai.post.roxie_view", "write_quench_3d_viewer"),
    ("rebco_ai.roxie.read", "RoxieCoil"): ("rebco_ai.coils.coil", "Coil"),
    ("rebco_ai.roxie.read", "Conductor"): ("rebco_ai.conductors.rutherford", "Conductor"),
    ("rebco_ai.roxie.read", "_dynamics"): ("rebco_ai.coils.coil", "_dynamics"),
    ("rebco_ai.roxie.errors", "RoxieNotSupported"): ("rebco_ai.io.roxie", "RoxieNotSupported"),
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


@pytest.mark.parametrize("old", sorted(NAMES))
def test_old_name_warns_and_is_the_new_object(old):
    (module, name), (new_module, new_name) = old, NAMES[old]
    with pytest.warns(MovedWarning, match=new_name) as seen:
        got = getattr(importlib.import_module(module), name)
    assert got is getattr(importlib.import_module(new_module), new_name)
    assert seen[0].filename == __file__, "the warning points at the line that asked for the name"


def test_a_name_that_never_was_is_still_an_error():
    with pytest.raises(AttributeError):
        _ = importlib.import_module("rebco_ai.roxie").no_such_name


def test_the_warning_names_a_date():
    """DECISIONS D68: the old paths go by date (the end of January 2027), in one place, not by a count of releases."""
    from rebco_ai import _moved

    assert _moved.UNTIL == "the end of January 2027"
    sys.modules.pop("rebco_ai.em3d.windings", None)
    with pytest.warns(MovedWarning, match="kept until the end of January 2027"):
        importlib.import_module("rebco_ai.em3d.windings")
    with pytest.warns(MovedWarning, match="kept until the end of January 2027"):
        _ = importlib.import_module("rebco_ai.roxie").RoxieCoil


def test_circuits_keeps_every_name():
    """``circuits`` became a package of three modules; what was imported from the one module still is."""
    import rebco_ai.circuits as c

    names = ["C", "Diagonal", "Diode", "DiodeString", "L", "LumpedWindings", "Network", "NetworkRows", "R", "Switch",
             "TurnLadder", "V", "Winding", "bdf", "cliq", "energy_extraction", "esc", "turn_contact_resistance"]  # fmt: skip
    assert sorted(c.__all__) == sorted([*names, "Ladders", "LadderNetwork"])  # added since: several ladders on one model, and under a network
    assert all(hasattr(c, n) for n in names)


def test_package_imports_no_old_path():
    """Nothing in the package uses a path that will go: importing all of it raises no MovedWarning."""
    import subprocess

    code = ("import pkgutil, importlib, rebco_ai\n"
            f"old = {sorted(MOVED)!r}\n"
            "for m in pkgutil.walk_packages(rebco_ai.__path__, 'rebco_ai.'):\n"
            "    if m.name in old or m.name.startswith('rebco_ai.cluster.__main__') or 'gpu' in m.name:\n"
            "        continue\n"
            "    importlib.import_module(m.name)\n")  # fmt: skip
    run = subprocess.run([sys.executable, "-W", "error::FutureWarning", "-c", code], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-800:]
