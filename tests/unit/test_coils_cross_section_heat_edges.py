"""Heat across the narrow edges of turns in the 2D heat model of a coil (``CrossSection.heat(edges=)``; the piece
that ``docs/dev/COIL_INTERFACE.md`` step 4 left open): a lumped conductance from the end of a line of sheet to the ends
of the lines it meets in the turn beside it."""

import numpy as np
import pytest

from rebco_ai.coils import CableEnvelope, CrossSection, Turn
from rebco_ai.conductors.sheet import OhmicT
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.materials import thermal
from rebco_ai.quench.sheets2d import Conduction
from rebco_ai.thermal import Block, HeatModel, Links, mesh

W, TCU, RRR, T0, GAP = 4e-3, 20e-6, 50.0, 20.0, 100e-6
CU = thermal.Copper(RRR)
LAW = OhmicT.copper(TCU, RRR, T0)
SHELLS = {1: (CU, TCU), 2: (CU, TCU)}


def side_by_side(first=LAW, shift=0.0, thickness=TCU):
    """Two tapes in one plane, edge to edge across GAP (half of it each turn's edge insulation); the first carries
    the current."""
    env = CableEnvelope(W, thickness, thickness, 0.5 * GAP, 0.0)
    return CrossSection([Turn(env, -W, 0.0, 0.0, 1), Turn(env, GAP, shift, 0.0, 2)], 2, {1: 150.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: first, 2: LAW})


def test_two_tapes_edge_to_edge_are_the_heat_model_with_one_link():
    """Against the heat model by hand: two lines and one conductance k_Kapton(T) x thickness / gap between the end of
    the first and the start of the second (per metre). The same nodes and the same link: 1e-12. The heat that
    arrives in the second tape is what the link carried, so without it the second tape stays cold."""
    ne, t_end, dt = 6, 0.05, 5e-4
    run = lambda m, th: m.run(lambda t: np.array([150.0]), t_end, dt_max=dt, dt_plateau=(dt, 1.0), record=[t_end], thermal=th, scheme="euler")[-1]
    hand = Model2D([Sheet((-W, 0.0), (0.0, 0.0), LAW, group=0, ne=ne), Sheet((GAP, 0.0), (GAP + W, 0.0), LAW, group=1, ne=ne)],
                   [dict(circuit=0, weight=1.0), dict(circuit=0, weight=0.0)])  # fmt: skip
    pa, ea = mesh.line((-W, 0.0), (0.0, 0.0), ne)
    pb, eb = mesh.line((GAP, 0.0), (GAP + W, 0.0), ne)
    p, eb = np.vstack([pa, pb]), eb + len(pa)
    b0, b1 = Block(ea, CU, weight=TCU), Block(eb, CU, weight=TCU)
    kap = thermal.Kapton()
    href = HeatModel(p, [b0, b1], links=[Links([ne], [ne + 1], lambda T: kap.k(T) / GAP * TCU)])
    ref = run(hand, Conduction(hand, href, {0: b0, 1: b1}, T0, dT_max=50.0))

    cs = side_by_side()
    m = cs.model(ne=ne)
    assert cs.edge_turns(m, GAP) == [(0, 1, 1, 0, 0.0, 1.0)] and cs.facing_turns(m) == []
    th = cs.heat(m, T0, edges=kap, shells=SHELLS, dT_max=50.0)  # the layer as thick as the two turns' edge insulation
    assert [L.name for L in th.heat.links] == ["edges"] and th.heat.links[0].i.tolist() == [ne] and th.heat.links[0].j.tolist() == [ne + 1]
    out = run(m, th)
    np.testing.assert_allclose(out["T"], ref["T"], rtol=1e-12)
    warm = out["T"][m.esheet == 1]
    assert warm.max() - T0 > 1e-3 and warm[0] == warm.max()  # the neighbour warms from the edge it shares
    cold = run(cs.model(ne=ne), cs.heat(cs.model(ne=ne), T0, shells=SHELLS, dT_max=50.0))
    assert np.abs(cold["T"][m.esheet == 1] - T0).max() < 1e-6 * (warm.max() - T0)
    # the same layer written out, and a conductance per area
    for spec in ((GAP, kap), dict(h=lambda T: kap.k(T) / GAP, gap=GAP)):
        np.testing.assert_allclose(run(cs.model(ne=ne), cs.heat(cs.model(ne=ne), T0, edges=spec, shells=SHELLS, dT_max=50.0))["T"], ref["T"], rtol=1e-12)


def test_lines_meet_over_the_thickness_they_share():
    """A turn of two lines beside a turn of one: each of the two meets the one over half the thickness. Turns shifted
    by a quarter of their thickness share three quarters of it; shifted by more than their thickness they do not
    meet. In r-z a link carries the edge's circumference."""
    t = 200e-6

    def G(cs):  # the links' nodes, and their areas from the conductance at T0
        L = cs._edge_links(cs.model(ne=2), thermal.Kapton())
        return L.i.tolist(), L.j.tolist(), (L.G(np.full(len(L.i), T0)) * GAP / thermal.Kapton().k(T0)).tolist()

    i, j, area = G(side_by_side(first=Stack(Tape(LAW, width=W), 2, 0.5 * t), thickness=t))  # nodes: 0-2 and 3-5 the two lines, 6-8 the neighbour
    assert (i, j) == ([2, 5], [6, 6]) and area == pytest.approx([0.5 * t, 0.5 * t], rel=1e-12)
    i, j, area = G(side_by_side(shift=0.25 * t, thickness=t))
    assert (i, j) == ([2], [3]) and area == pytest.approx([0.75 * t], rel=1e-12)
    far = side_by_side(shift=1.5 * t, thickness=t)
    assert far.edge_turns(far.model(ne=2), GAP) == [] and far._edge_links(far.model(ne=2), thermal.Kapton()) is None
    assert len(far.heat(far.model(ne=2), T0, edges=thermal.Kapton(), shells=SHELLS).heat.links) == 0
    # r-z: two turns one above the other along z at the radius 30 mm (a turn's x is z, its y is r)
    env = CableEnvelope(W, t, t, 0.5 * GAP, 0.0)
    ax = CrossSection([Turn(env, 0.0, 0.03, 0.0, 1), Turn(env, W + GAP, 0.03, 0.0, 2)], 2, {1: 1.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: LAW, 2: LAW}, metric="axi")
    _, _, area = G(ax)
    assert area == pytest.approx([2 * np.pi * 0.03 * t], rel=1e-12)


def test_what_the_edges_need():
    bare = CableEnvelope(W, TCU, TCU, 0.0, 0.0)
    cs = CrossSection([Turn(bare, -W, 0.0, 0.0, 1), Turn(bare, GAP, 0.0, 0.0, 2)], 2, {1: 1.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: LAW, 2: LAW})
    m = cs.model(ne=2)
    with pytest.raises(ValueError, match="no edge insulation"):
        cs.heat(m, T0, edges=thermal.Kapton(), shells=SHELLS)
    with pytest.raises(ValueError, match="dict\\(h=, gap=\\)"):
        cs.heat(m, T0, edges=dict(h=10.0), shells=SHELLS)
    th = cs.heat(m, T0, edges=(GAP, thermal.Kapton()), shells=SHELLS, links=[Links([0], [1], 1e-3, name="mine")])
    assert [L.name for L in th.heat.links] == ["mine", "edges"]
