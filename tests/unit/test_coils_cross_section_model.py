"""``CrossSection.model()`` and the conductors' sixth answer, ``in_cross_section`` (``docs/dev/COIL_INTERFACE.md``
step 2, DECISIONS D75): a coil of tapes built from turns and a conductor gives the model that the benchmarks build
by hand, sheet by sheet. The two benchmarks stay as they are here and are the reference."""

import warnings

import numpy as np
import pytest

from rebco_ai.benchmarks import hts14, psi_stack
from rebco_ai.coils import CableEnvelope, CrossSection, NotSupported, Turn
from rebco_ai.conductors.rutherford import copper_wire
from rebco_ai.conductors.section import SheetLines, StrandPoints
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Roebel, Stack
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials import SelfFieldMismatchWarning
from rebco_ai.materials.critical_current import KcFleiter, KcKim

C = hts14.CABLE


def hts14_by_hand(n_lines, ne, circuit):
    """The benchmark's model as ``benchmarks.hts14.build`` wrote it out until 0.122.42, sheet by sheet: the reference."""
    mult, pitch, h = C["n_tapes"] // n_lines, C["bare_w"] / n_lines, C["bare_h"]
    law = PowerLaw(KcFleiter.hts14(T=20.0, layers=mult), n=30.0)
    sheets, groups = [], []
    for k, t in enumerate(hts14.turns()):
        for j in range(n_lines):
            x = t["xc"] + (j - (n_lines - 1) / 2) * pitch
            g = k if circuit == "parallel" else len(groups)
            if circuit == "ins":
                groups.append(dict(circuit=0, weight=mult / C["n_tapes"]))
            sheets.append(Sheet((x, t["yc"] - h / 2), (x, t["yc"] + h / 2), law, group=g, ne=ne, grade=0.78, tag=f"turn {k + 1} line {j + 1}"))
        if circuit == "parallel":
            groups.append(dict(circuit=0, weight=1.0))
    return Model2D(sheets, groups, images=Images.quarter_odd(), aperture=dict(x0=0.0, y0=hts14.Y_AP, R_ref=hts14.R_REF, npts=128))


def hts14_section(parallel):
    """The benchmark's 76 turns of the quarter as turns of a stack of 15 tapes: the tape's 12 mm along the turn's u
    (pointing up), the stack's 1.35 mm across."""
    env = CableEnvelope(C["bare_h"], C["bare_w"], C["bare_w"], C["ins"], C["ins"])
    turns = [Turn(env, t["xc"], t["yc"] - C["bare_h"] / 2, np.pi / 2, 1, 1.0) for t in hts14.turns()]
    tape = Tape(PowerLaw(KcFleiter.hts14(T=20.0), n=30.0), width=C["bare_h"])
    stack = Stack(tape, C["n_tapes"], C["bare_w"] / C["n_tapes"], parallel=parallel)
    return CrossSection.symmetric(turns, {1: hts14.I_NOM}, {1: (C["n_tapes"], 8)}, {1: stack}, (-1, -1))


@pytest.mark.parametrize(("circuit", "parallel", "lines"), [("parallel", "all", 15), ("parallel", "all", 3), ("ins", None, 15), ("ins", None, 3)])
def test_hts14_through_the_cross_section_is_the_benchmark_built_by_hand(circuit, parallel, lines):
    """Same sheets, same groups, same images: the field of the uniform currents and a transient agree to round-off
    (the images are summed in another order, and the lines of a turn are counted from its other side)."""
    cs = hts14_section(parallel)
    assert len(cs.turns) == 4 * 76 and cs.primary == 76 and cs.symmetry == (-1, -1)
    ne = 6 if lines == 3 else 2  # every tape a line: 1140 sheets, so few elements each
    kw = dict(aperture=dict(x0=0.0, y0=hts14.Y_AP, R_ref=hts14.R_REF, npts=128), ne=ne, grade=0.78)
    if lines != C["n_tapes"]:
        kw.update(lines=lines, law=PowerLaw(KcFleiter.hts14(T=20.0, layers=C["n_tapes"] // lines), n=30.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SelfFieldMismatchWarning)  # the benchmark's fit is a raw one, in both
        m, h = cs.model(**kw), hts14_by_hand(lines, ne, circuit)
        b = hts14.build(n_lines=lines, ne=ne, circuit=circuit, iron=False) if lines == 3 else m  # the benchmark is built through the object
    assert b.N == m.N and np.array_equal(b.xc, m.xc) and (lines != 3 or np.array_equal(b.M, m.M))
    assert (m.N, len(m.groups), len(m.sheets)) == (h.N, len(h.groups), len(h.sheets))
    np.testing.assert_allclose(np.sort(m.xc), np.sort(h.xc), rtol=0, atol=1e-15)
    a, b = hts14.geometric(m, hts14.I_NOM), hts14.geometric(h, hts14.I_NOM)
    assert a["B1"] == pytest.approx(b["B1"], rel=1e-13) and a["W"] == pytest.approx(b["W"], rel=1e-13)
    np.testing.assert_allclose(a["bn"][:10], b["bn"][:10], rtol=0, atol=1e-11)  # units of 1e-4 of B1
    if lines == C["n_tapes"]:
        return  # the transient on the small model is enough
    cur = lambda t: np.array([hts14.RAMP_RATE * t])
    ra, rb = (x.run(cur, 30.0, dt_max=10.0, record=[30.0])[-1] for x in (m, h))
    np.testing.assert_allclose(ra["C"][:10], rb["C"][:10], rtol=0, atol=1e-13 * abs(rb["C"][0]))
    assert ra["Q"] == pytest.approx(rb["Q"], rel=1e-9)


def test_a_stack_of_tapes_without_symmetry_is_the_stack_benchmark():
    """``benchmarks.psi_stack``: five tapes 76 um apart carrying equal currents, no symmetry line, no images."""
    p = dict(psi_stack.DEFAULT, ne=30)
    law = PowerLaw(KcKim(p["Jc0"], p["B0"], p["alpha"], p["k"], p["delta"], p["Beps"]), n=p["n"], Ec=p["Ec"])
    hand = Model2D([Sheet(((j - (p["n_tapes"] - 1) / 2) * p["pitch"], -p["width"] / 2), ((j - (p["n_tapes"] - 1) / 2) * p["pitch"], p["width"] / 2), law, group=j, ne=30, grade=p["grade"])
                    for j in range(p["n_tapes"])], [dict(circuit=0, weight=1.0 / p["n_tapes"]) for _ in range(p["n_tapes"])])  # fmt: skip
    assert psi_stack.build(ne=30)[0].N == hand.N  # the benchmark itself is built through the object since 0.122.42
    tape = Tape(PowerLaw(KcKim(p["Jc0"], p["B0"], p["alpha"], p["k"], p["delta"], p["Beps"]), n=p["n"], Ec=p["Ec"]), width=p["width"])
    nt, d = p["n_tapes"], p["pitch"]
    turn = Turn(CableEnvelope(p["width"], nt * d, nt * d), 0.0, -p["width"] / 2, np.pi / 2)
    cs = CrossSection([turn], 1, {0: 1.0}, {0: (nt, 1)}, {0: Stack(tape, nt, d)})
    m = cs.model(ne=30, grade=p["grade"])
    assert (m.N, len(m.groups)) == (hand.N, len(hand.groups)) and [g["weight"] for g in m.groups] == [1.0 / nt] * nt
    np.testing.assert_allclose(np.sort(m.xc), np.sort(hand.xc), rtol=0, atol=1e-18)
    cur = lambda t: np.array([100.0 * np.sin(2 * np.pi * t / 400.0)])
    ra, rb = (x.run(cur, 100.0, dt_max=10.0, record=[100.0])[-1] for x in (m, hand))
    assert ra["Q"] == pytest.approx(rb["Q"], rel=1e-9) and ra["W"] == pytest.approx(rb["W"], rel=1e-9)
    # joined at their ends the five share the turn's current: one group
    joined = CrossSection([turn], 1, {0: 1.0}, {0: (nt, 1)}, {0: Stack(tape, nt, d, parallel="all")}).model(ne=30)
    assert [g["weight"] for g in joined.groups] == [1.0] and len(joined.sheets) == nt


def test_what_each_conductor_is_in_a_cross_section_and_what_is_refused():
    law = PowerLaw(KcKim(), n=30.0)
    tape = Tape(law, width=4e-3)
    one = tape.in_cross_section()
    assert isinstance(one, SheetLines) and (one.count, one.joined, one.conductor) == (1, True, tape)
    s = Stack(tape, 4, 1e-4).in_cross_section()
    assert (s.count, s.joined, s.conductor) == (4, False, tape) and Stack(tape, 4, 1e-4, parallel="all").in_cross_section().joined
    # a stack without a period is a cross-section only; with one it is the 3D cable it was, and both give the answer
    flat, long = Stack(tape, 4, 1e-4), Stack(tape, 4, 1e-4, L=0.02, nz=4, nu=2)
    assert flat.mesh is None and flat.tapes == long.tapes == 4 and flat.info()["tapes"] == 4 and long.in_cross_section().count == 4
    with pytest.raises(ValueError, match="cross-section only"):
        flat.model()
    # per unit length a contact resistance between tapes has no equation: its two limits are named
    with pytest.raises(NotImplementedError, match="no equation in a cross-section"):
        Stack(tape, 4, 1e-4, contact=1e-8).in_cross_section()
    # a transposed cable has no one cross-section
    with pytest.raises(NotImplementedError, match="no single cross-section"):
        Roebel(Tape(law, width=1.9e-3), N=3, g=0.2e-3, d=0.1e-3, r=5e-3, Lv=1e-3, ns_per_move=2, nu=2).in_cross_section()
    wire = copper_wire("wire", 2e-3, 1e-3)
    assert isinstance(wire.in_cross_section(), StrandPoints)

    env = CableEnvelope(4e-3, 4e-4, 4e-4)
    t1, t2 = Turn(env, 0.01, 0.0, np.pi / 2, 1), Turn(replace_cable(wire), 0.02, 0.0, np.pi / 2, 2)
    # tapes and strands in one coil: two models that are not coupled
    with pytest.raises(NotSupported, match="one model holds one kind"):
        CrossSection([t1, t2], 2, {1: 100.0, 2: 100.0}, {1: (4, 1), 2: (1, 1)}, {1: Stack(tape, 4, 1e-4), 2: wire}).model()
    # a bare sheet law is the smallest conductor, one line of it, as everywhere; anything else is refused
    bare = CrossSection([t1], 1, {1: 100.0}, {1: (1, 1)}, {1: law}).model(ne=4)
    assert len(bare.sheets) == 1 and bare.sheets[0].law is law
    with pytest.raises(TypeError, match="not a conductor"):
        CrossSection([t1], 1, {1: 100.0}, {1: (4, 1)}, {1: "REBCO"}).model()
    # lines must divide the tapes, and fewer lines need their law
    cs = CrossSection([t1], 1, {1: 100.0}, {1: (4, 1)}, {1: Stack(tape, 4, 1e-4)})
    with pytest.raises(ValueError, match="do not divide"):
        cs.model(lines=3)
    with pytest.raises(ValueError, match="needs their law"):
        cs.model(lines=2)
    assert len(cs.model(lines=2, law=PowerLaw(KcKim(layers=2), n=30.0), ne=4).sheets) == 2
    # blocks in series carry the circuit's current in the ratio of their currents, with the turn's sign
    two = CrossSection([t1, Turn(env, 0.02, 0.0, np.pi / 2, 2, -1.0)], 2, {1: 100.0, 2: 50.0}, {1: (1, 1), 2: (1, 1)}, {1: tape, 2: tape}).model(ne=4)
    assert [g["weight"] for g in two.groups] == [1.0, -0.5]
    # for strands, model(current=) is dynamics(current)
    sd = CrossSection([t2], 1, {2: 100.0}, {2: (1, 1)}, {2: wire}).model(current=lambda t: t, tau=1e-3)
    assert type(sd).__name__ == "StrandDynamics"


def replace_cable(wire):
    return wire.cable
