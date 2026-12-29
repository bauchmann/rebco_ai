"""``CrossSection.heat()``: the heat model of a coil in 2D from the coil itself (``docs/dev/COIL_INTERFACE.md`` step 4,
DECISIONS D75). Against the cases that ``tests/unit/test_em2d_quench.py`` builds by hand, line by line and pair by
pair: two tapes across Kapton in the plane, and a no-insulation pancake in r-z whose contacts heat a turn."""

import numpy as np
import pytest

from rebco_ai.circuits import TurnLadder, turn_contact_resistance
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, Turn
from rebco_ai.conductors.sheet import OhmicT, PowerLaw, Stabilised
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels import log2d
from rebco_ai.materials import thermal
from rebco_ai.materials.critical_current import KcConst, KcLinearT
from rebco_ai.quench.sheets2d import Conduction
from rebco_ai.thermal import Block, HeatModel, Interface, axi_width, edge_edge, mesh

W, TCU, RRR, T0 = 4e-3, 20e-6, 50.0, 20.0
CU = thermal.Copper(RRR)


def test_two_tapes_across_kapton_are_the_heat_model_built_by_hand():
    """Two copper tapes 150 um apart, one carrying the current: the lines, the blocks and the pairing that the
    script wrote out come from the coil. The temperatures agree to round-off (1e-12; the same nodes, the pairs
    found with another reach)."""
    ne, t_end, dt = 6, 0.05, 5e-4
    law = OhmicT.copper(TCU, RRR, T0)
    run = lambda m, th: m.run(lambda t: np.array([150.0, 0.0][: m.nc]), t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th, scheme="euler")[-1]

    hand = Model2D([Sheet((-W / 2, 0.0), (W / 2, 0.0), law, group=0, ne=ne), Sheet((-W / 2, 150e-6), (W / 2, 150e-6), law, group=1, ne=ne)],
                   [dict(circuit=0, weight=1.0), dict(circuit=0, weight=0.0)])  # fmt: skip
    pa, ea = mesh.line((-W / 2, 0.0), (W / 2, 0.0), ne)
    pb, eb = mesh.line((-W / 2, 150e-6), (W / 2, 150e-6), ne)
    p, eb = np.vstack([pa, pb]), eb + len(pa)
    b0, b1 = Block(ea, CU, weight=TCU), Block(eb, CU, weight=TCU)
    href = HeatModel(p, [b0, b1], interfaces=[Interface(edge_edge(p, ea, eb, gap=300e-6), layer=(150e-6, thermal.Kapton()), n_layer=3)])
    ref = run(hand, Conduction(hand, href, {0: b0, 1: b1}, T0, dT_max=50.0))

    outline = CableEnvelope(W, TCU, TCU, 0.0, 0.5 * (150e-6 - TCU))  # the insulated turns touch at a pitch of 150 um
    cs = CrossSection([Turn(outline, -W / 2, 0.0, 0.0, 1), Turn(outline, -W / 2, 150e-6, 0.0, 2)], 2, {1: 150.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: law, 2: law})
    m = cs.model(ne=ne)
    assert cs.facing_turns(m) == [(0, 1, 0, 1, pytest.approx(150e-6))]
    with pytest.raises(ValueError, match="layup"):  # a bare law brings no heat capacity
        cs.heat(m, T0)
    th = cs.heat(m, T0, between=dict(layer=(150e-6, thermal.Kapton()), n_layer=3), shells={1: (CU, TCU), 2: (CU, TCU)}, dT_max=50.0)
    out = run(m, th)
    assert out["T"][m.esheet == 1].mean() - T0 > 1.0  # the neighbour warms
    np.testing.assert_allclose(out["T"], ref["T"], rtol=1e-12)
    assert th.heat.energy["stored"] == pytest.approx(href.energy["stored"], rel=1e-12) and out["Q"] == pytest.approx(th.heat.energy["stored"], rel=1e-7)
    assert [f.name for f in th.heat.ifaces] == ["turns 1-2"] and [b.name for b in th.heat.blocks] == ["turn 1 line 1", "turn 2 line 1"]
    # the layer's thickness from the turns' own insulation, where only its material is named
    plain = cs.heat(cs.model(ne=ne), T0, between=thermal.Kapton(), shells={1: (CU, TCU), 2: (CU, TCU)})
    assert plain.heat.ifaces[0].layer[0] == pytest.approx(130e-6)
    with pytest.raises(ValueError, match="model\\(\\) made"):
        cs.heat(hand, T0)


def test_a_no_insulation_pancake_in_r_z_with_the_heat_of_its_contacts():
    """The pancake of ``test_contact_heat_enters_the_conduction_model_and_spreads_to_the_neighbours``: four turns in
    r-z, the heat of all contacts put into the innermost, 50 um of Kapton from turn to turn. The coil gives the
    ladder and the heat model; the result is the one built by hand to 1e-10 (interface widths 2 pi r, the same
    pairs)."""
    nt, ne, w, r0, pitch, rho, tcu = 4, 6, 4e-3, 0.02, 0.15e-3, 1e-8, 20e-6
    r = r0 + np.arange(nt) * pitch
    law = PowerLaw(KcConst(2e5), n=25.0)
    IT = lambda t: 150.0 * min(t / 0.5, 1.0) if t <= 0.8 else 0.0
    share = np.zeros((nt, nt))
    share[:, 0] = 1.0
    run = lambda m, net, th: m.run_circuit(net, 3.0, breakpoints=[0.5, 0.8], record=[3.0], dt0=5e-3, growth=1.2, dt_max=0.1, thermal=th, scheme="euler")[-1]

    hand = Model2D([Sheet((0.2e-3, r[j]), (0.2e-3 + w, r[j]), law, group=j, ne=ne, grade=0.5) for j in range(nt)],
                   [dict(circuit=j, weight=1.0) for j in range(nt)], images=log2d.Images.half_even_x(), metric="axi")  # fmt: skip
    lines = [mesh.line((0.2e-3, r[j]), (0.2e-3 + w, r[j]), ne, grade=0.5) for j in range(nt)]
    off = np.cumsum([0] + [len(q) for q, _ in lines])
    p = np.vstack([q for q, _ in lines])
    els = [el + off[j] for j, (_, el) in enumerate(lines)]
    blocks = [Block(el, CU, weight=tcu, axisym=True) for el in els]
    pairs = [edge_edge(p, els[j], els[j + 1], gap=0.2e-3) for j in range(nt - 1)]
    href = HeatModel(p, blocks, interfaces=[Interface(pr, width=axi_width(pr, p), layer=(50e-6, thermal.Kapton())) for pr in pairs])
    ref_th = Conduction(hand, href, dict(enumerate(blocks)), T0, dT_max=20.0)
    ref = run(hand, TurnLadder(hand.nc, range(nt), turn_contact_resistance(rho, w, 2 * np.pi * r), mult=2, I_T=IT, contact_heat=share), ref_th)

    outline = CableEnvelope(w, 0.1e-3, 0.1e-3, 0.0, 25e-6)  # 0.1 mm of tape and 25 um of insulation a side: the pitch of 0.15 mm
    cs = CrossSection.symmetric([Turn(outline, 0.2e-3, r[j], 0.0) for j in range(nt)], {0: 1.0}, {0: (1, 1)}, {0: Tape(law, width=w)},
                                (1, 0), metric="axi", contact=rho)  # fmt: skip
    m = cs.model(ne=ne, grade=0.5)
    assert [(k, q) for k, q, *_ in cs.facing_turns(m)] == [(0, 1), (1, 2), (2, 3)]  # neighbours only, and only the modelled half
    th = cs.heat(m, T0, between=thermal.Kapton(), shells={0: (CU, tcu)}, dT_max=20.0)
    out = run(m, cs.network(m, I_T=IT, mult=2, contact_heat=share), th)
    np.testing.assert_allclose(out["T"], ref["T"], rtol=1e-10)
    assert out["T"].mean() - T0 > 1.0 and th.energy["network"] == pytest.approx(ref_th.energy["network"], rel=1e-10)
    assert th.heat.energy["stored"] == pytest.approx(th.heat.energy["source"], rel=1e-6)


def stacks(lines):
    """Two layers of three turns, each turn a stack of four tapes with its layup; insulation as thick as a tape."""
    t_tape, n = 70e-6, 4
    lay = thermal.Layup([(TCU, CU), (50e-6, thermal.Hastelloy())])
    law = Stabilised(KcLinearT(KcConst(1e5), T0=20.0, Tc=80.0), n=30.0, t_cu=TCU, RRR=RRR, T0=20.0)
    tape = Tape(law, lay, width=W)
    outline = CableEnvelope(W, n * t_tape, n * t_tape, 50e-6, t_tape)
    pitch = n * t_tape + 2 * t_tape
    turns = [Turn(outline, 0.01 + layer * (W + 1e-4), 0.001 + k * pitch, 0.0) for layer in range(2) for k in range(3)]
    cs = CrossSection.symmetric(turns, {0: 300.0}, {0: (n, 4)}, {0: Stack(tape, n, t_tape)}, (-1, 1))
    kw = {} if lines == n else dict(lines=lines, law=Stabilised(KcLinearT(KcConst(1e5 * n / lines), T0=20.0, Tc=80.0), n=30.0, t_cu=TCU * n / lines, RRR=RRR, T0=20.0))
    return cs, cs.model(ne=4, **kw), lay


@pytest.mark.parametrize("lines", [4, 2, 1])
def test_which_turns_face_each_other(lines):
    """Turns stacked across their broad faces are neighbours; a turn and the one beside it in the next layer, edge to
    edge, are not, nor is a second neighbour, whatever the number of lines a turn is modelled with and with an
    insulation as thick as a tape (where the far line of a neighbour is nearer than 1.5 times the facing one)."""
    cs, m, lay = stacks(lines)
    pairs = cs.facing_turns(m)
    assert [(k, q) for k, q, *_ in pairs] == [(0, 1), (1, 2), (3, 4), (4, 5)]
    # the two lines of a pair are the nearest ones: the last of the lower turn and the first of the upper
    assert all(a == k * lines + lines - 1 and b == q * lines for k, q, a, b, _ in pairs)
    th = cs.heat(m, T0, between=thermal.Kapton(), inside=dict(h=2e3))
    assert len(th.heat.ifaces) == 4 + 6 * (lines - 1)
    # every line has the tapes it stands for: the heat model holds the whole conductor of the modelled turns
    assert th.heat.volume() == pytest.approx(6 * 4 * lay.t * W, rel=1e-12)


def test_a_quench_in_a_coil_of_stacks_keeps_its_energy_books():
    """Six turns of four tapes ramped to 800 A at 60 K, a third above their critical current: the heat the field model dissipates is
    what the heat model receives and holds (no cooling); with Kapton between the turns and a contact between the
    tapes the hottest line is cooler than without any exchange."""
    hot = {}
    for exchange in (False, True):
        cs, m, _ = stacks(4)
        th = cs.heat(m, 60.0, dT_max=5.0, **(dict(between=thermal.Kapton(), inside=dict(h=2e3)) if exchange else {}))
        out = m.run(lambda t: np.array([800.0 * min(t / 0.01, 1.0)]), 0.05, dt_max=2e-3, dt_plateau=(1e-3, 1.2), record=[0.05], thermal=th, scheme="euler")[-1]
        assert th.heat.energy["source"] == pytest.approx(out["Q"] / m.n_copies, rel=1e-9)
        assert th.heat.energy["stored"] == pytest.approx(th.heat.energy["source"], rel=1e-6)
        hot[exchange] = out["T"].max()
    assert hot[False] > 100.0 and hot[True] < hot[False] - 0.1  # 180.6 K and 180.1 K


def test_the_heat_model_of_a_magnet_is_that_of_its_coils_together():
    """Two coils whose turns face each other: as a magnet their turns exchange heat like the turns of one coil."""
    law = OhmicT.copper(TCU, RRR, T0)
    outline = CableEnvelope(W, TCU, TCU, 0.0, 0.5 * (150e-6 - TCU))
    coil = lambda y, current: CrossSection([Turn(outline, -W / 2, y, 0.0, 1)], 1, {1: current}, {1: (1, 1)}, {1: law})
    magnet = Magnet(dict(a=coil(0.0, 150.0), b=coil(150e-6, 1.0)), circuit="separate")
    m = magnet.model(ne=6)
    th = magnet.heat(m, T0, between=(150e-6, thermal.Kapton()), shells={1: (CU, TCU), 2: (CU, TCU)}, dT_max=50.0)
    out = m.run(magnet.currents([1.0, 0.0]), 0.05, dt_max=5e-4, dt_plateau=(5e-4, 1.0), record=[0.05], thermal=th, scheme="euler")[-1]
    assert [f.name for f in th.heat.ifaces] == ["turns 1-2"] and out["T"][m.esheet == 1].mean() - T0 > 1.0
