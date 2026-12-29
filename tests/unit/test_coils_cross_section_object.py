"""``coils.CrossSection``: the coil in the plane without a file (``docs/dev/COIL_INTERFACE.md`` step 1, DECISIONS D75).
``Coil`` is that object with a ROXIE input's record, so the contract is: the same turns, currents and conductors
given by hand answer as the coil read from the file does, to the last bit, since it is the same code."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.coils import Coil, CrossSection

DATA = Path(__file__).parent / "data" / "roxie"


def by_hand(coil):
    return CrossSection(coil.turns, coil.primary, coil.current, coil.n, coil.conductor, symmetry=coil.symmetry)


@pytest.fixture(scope="module")
def coil():
    pytest.importorskip("roxieapi")
    from rebco_ai.io.roxie import read_coil

    return read_coil(DATA / "invented.data", DATA / "invented.cadata", jc_data="raw")


def test_a_cross_section_by_hand_answers_as_the_coil_read_from_a_file(coil):
    cs = by_hand(coil)
    assert isinstance(coil, CrossSection) and type(cs) is CrossSection and not isinstance(cs, Coil)
    assert [f.name for f in dataclasses.fields(CrossSection)] == ["turns", "primary", "current", "n", "conductor", "symmetry", "metric", "contact", "turn_length"]
    for a, b in zip(cs.strands(), coil.strands(), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(cs.harmonics(17e-3), coil.harmonics(17e-3))
    np.testing.assert_array_equal(cs.cells(), coil.cells())
    # without a file there is no LSELF: "file" is then "none"; the rule by name is the coil's
    for rule, ref in (("file", "none"), ("none", "none"), ("cell", "cell"), ("strand", "strand")):
        g, r = cs.margins(self_field=rule), coil.margins(self_field=ref)
        assert g["self_field"] == ref
        for k in ("B", "J", "margin", "dT"):
            np.testing.assert_array_equal(g[k], r[k])
    # what is ROXIE's is not a cross-section's
    for name in ("quench_inputs", "electrical_order", "lself", "iron_options", "quench", "winding", "not_read", "title"):
        assert hasattr(coil, name) and not hasattr(cs, name), name
    assert cs.default_rrr() is None and coil.default_rrr() == coil.winding.get("rrr")
    # one more winding, and the cables' own network: the object stays what it was
    more, idx = cs.with_winding(coil.turns[:2], coil.conductor[1])
    assert type(more) is CrossSection and idx == [len(cs.turns), len(cs.turns) + 1] and type(coil.with_winding(coil.turns[:2], coil.conductor[1])[0]) is Coil
    assert type(cs.with_cable(Rc=1e-5)) is CrossSection and type(coil.with_cable(Rc=1e-5)) is Coil


def test_the_strand_model_of_a_cross_section_by_hand_is_the_coils(coil):
    """``dynamics`` asks the conductors and the turns, nothing of the file: the same operators and the same step. The
    RRR is the one thing the file adds (its global value); given in the call, the two are one model."""
    cs = by_hand(coil)
    kw = dict(tau=0.02, rrr=coil.default_rrr() or 100.0, strands=(2, 4))
    a, b = cs.dynamics(lambda t: t, **kw), coil.dynamics(lambda t: t, **kw)
    np.testing.assert_array_equal(a.currents0, b.currents0)
    np.testing.assert_array_equal(a.block, b.block)
    assert a.I0 == b.I0 and a.coil is cs and b.coil is coil
    sa, sb = a.run([0.0, 0.5, 1.0]), b.run([0.0, 0.5, 1.0])
    assert set(sa[-1]) == set(sb[-1])
    for k, v in sa[-1].items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(v, sb[-1][k], err_msg=k)


def test_a_cross_section_in_a_yoke_needs_no_file():
    """``CrossSection.with_iron`` takes a mesh and its laws; the symmetry that reduces the yoke is the object's own
    field, where ``Coil`` reads it from the input's IRONYOKEOPTIONS. Same mesh, same laws: the same magnet."""
    pytest.importorskip("gmsh")
    pytest.importorskip("roxieapi")
    from rebco_ai.io.roxie import read_coil

    c = read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")
    m = c.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=12e-3, half_circles="in")
    assert c.symmetry == (c.iron_options["mirror_x"], c.iron_options["mirror_y"]) and any(c.symmetry)
    cs = by_hand(c)
    h = cs.with_iron(m.iron.mesh, m.iron.laws)
    assert type(h.coil) is CrossSection and len(h.turns) == len(m.turns)
    np.testing.assert_allclose(h.harmonics(17e-3), m.harmonics(17e-3), rtol=0, atol=1e-12)  # T: two solves of one saturating yoke agree to the Newton tolerance (0.122.33)
    np.testing.assert_allclose(h.margins(self_field="none")["B"], m.margins(self_field="none")["B"], rtol=0, atol=1e-12)
    # a symmetry the turns do not have is refused, as for a file that claims one
    with pytest.raises(ValueError, match="the coil is not"):
        dataclasses.replace(cs, current={b: (v if b == min(cs.current) else 0.0) for b, v in cs.current.items()}, symmetry=(1, 1)).with_iron(m.iron.mesh, m.iron.laws)
    # giving a symmetry line up: the object's own field loses it
    sym = "xy"[next(k for k, v in enumerate(cs.symmetry) if v)]
    u = cs.with_iron(m.iron.mesh, m.iron.laws, unfold=sym)
    assert u.coil.symmetry["xy".index(sym)] == 0 and len(u.turns) == 2 * len(h.turns)
    with pytest.raises(ValueError, match="not a symmetry line"):
        u.coil.with_iron(u.iron.mesh, u.iron.laws, unfold=sym)
