"""Heat across the narrow edges of turns in the 2D heat model of a coil (``CrossSection.heat(edges=)``; the piece
that ``docs/dev/COIL_INTERFACE.md`` step 4 left open): from the end of a line of sheet to the ends of the lines it
meets in the turn beside it, a layer as one element through its thickness (conductance and heat capacity, 0.122.47)
or a conductance per area alone."""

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
    """Against the heat model by hand: two lines and, between the end of the first and the start of the second, one
    element of Kapton as long as the gap and as wide as the tapes are thick (per metre): k(T) x thickness / gap and
    the layer's heat capacity, half at each end. The same nodes and the same element: 1e-12. A conductance per area
    (``dict(h=, gap=)``) is the model by hand with one link and no capacity, also to 1e-12; the two differ, by what
    the layer stores. The heat that arrives in the second tape is what the edge carried, so without it the second
    tape stays cold."""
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
    bare = run(hand, Conduction(hand, href, {0: b0, 1: b1}, T0, dT_max=50.0))  # a conductance alone
    b0, b1 = Block(ea, CU, weight=TCU), Block(eb, CU, weight=TCU)
    layer = Block(np.array([[ne, ne + 1]]), kap, weight=TCU)  # the nodes are GAP apart: the element is the layer
    ref = run(hand, Conduction(hand, HeatModel(p, [b0, b1, layer]), {0: b0, 1: b1}, T0, dT_max=50.0))

    cs = side_by_side()
    m = cs.model(ne=ne)
    assert cs.edge_turns(m, GAP) == [(0, 1, 1, 0, 0.0, 1.0)] and cs.facing_turns(m) == []
    th = cs.heat(m, T0, edges=kap, shells=SHELLS, dT_max=50.0)  # the layer as thick as the two turns' edge insulation
    assert len(th.heat.links) == 0 and th.heat.blocks[-1].name == "edges" and th.heat.blocks[-1].el.tolist() == [[ne, ne + 1]]
    assert th.heat.blocks[-1].vol.tolist() == pytest.approx([GAP * TCU], rel=1e-12)  # what the book counts of the layer
    out = run(m, th)
    np.testing.assert_allclose(out["T"], ref["T"], rtol=1e-12)
    warm = out["T"][m.esheet == 1]
    assert warm.max() - T0 > 1e-3 and warm[0] == warm.max()  # the neighbour warms from the edge it shares
    cold = run(cs.model(ne=ne), cs.heat(cs.model(ne=ne), T0, shells=SHELLS, dT_max=50.0))
    assert np.abs(cold["T"][m.esheet == 1] - T0).max() < 1e-6 * (warm.max() - T0)
    # the same layer written out, and a conductance per area, which is the link alone
    np.testing.assert_allclose(run(cs.model(ne=ne), cs.heat(cs.model(ne=ne), T0, edges=(GAP, kap), shells=SHELLS, dT_max=50.0))["T"], ref["T"], rtol=1e-12)
    m2 = cs.model(ne=ne)
    th2 = cs.heat(m2, T0, edges=dict(h=lambda T: kap.k(T) / GAP, gap=GAP), shells=SHELLS, dT_max=50.0)
    assert [L.name for L in th2.heat.links] == ["edges"] and th2.heat.links[0].i.tolist() == [ne] and th2.heat.links[0].j.tolist() == [ne + 1]
    np.testing.assert_allclose(run(m2, th2)["T"], bare["T"], rtol=1e-12)
    assert np.abs(bare["T"] - ref["T"]).max() > 1e-6 * (warm.max() - T0)


def test_the_edge_layers_heat_capacity_is_in_the_book():
    """Two tapes at 30 K and 20 K, edge to edge across a layer whose capacity is as large as a tape's, left alone:
    they settle at the mean weighted by each tape's capacity PLUS half the layer's (constant properties, so the
    mean is exact; the run is 50 times the edge's time constant long and the spread left is 1e-6 K, the bound 1e-5).
    Between equal tapes the two halves of the layer weigh the same on both sides and the end is 25 K either way,
    so the second tape is twice as thick: 23.333 K with a conductance alone (capacities 1 and 2 in units of the
    thin tape's), 23.750 K with a layer as heavy as the thin tape (1.5 and 2.5)."""
    k, cv, t = 400.0, 1e3, 50e-6
    cu = thermal.Const(k=k, cv=cv)
    heavy = thermal.Const(k=1.0, cv=cv * W * t / (GAP * t))  # the layer's capacity, cv x GAP x t, is that of the thin tape
    env1, env2 = CableEnvelope(W, t, t, 0.5 * GAP, 0.0), CableEnvelope(W, 2 * t, 2 * t, 0.5 * GAP, 0.0)
    cs = CrossSection([Turn(env1, -W, 0.0, 0.0, 1), Turn(env2, GAP, 0.0, 0.0, 2)], 2, {1: 1.0, 2: 0.0}, {1: (1, 1), 2: (1, 1)}, {1: LAW, 2: LAW})
    end = {}
    for name, spec in (("layer", heavy), ("conductance", dict(h=1.0 / GAP, gap=GAP))):
        m = cs.model(ne=4)
        heat = cs.heat(m, T0, edges=spec, shells={1: (cu, t), 2: (cu, 2 * t)}).heat
        T = np.where(heat.p[:, 0] < 0.5 * GAP, 30.0, 20.0)
        tau = cv * W * t / (1.0 * t / GAP)  # a tape's capacity over the edge's conductance (per metre)
        T = heat.run(T, 50 * tau, tau / 50, dT_max=1e9)
        assert np.ptp(T) < 1e-5
        end[name] = float(T.mean())
    assert end["conductance"] == pytest.approx(20.0 + 10.0 / 3.0, abs=1e-5)
    assert end["layer"] == pytest.approx((1.5 * 30.0 + 2.5 * 20.0) / 4.0, abs=1e-5)  # the overlap is the thin tape's thickness


def test_lines_meet_over_the_thickness_they_share():
    """A turn of two lines beside a turn of one: each of the two meets the one over half the thickness. Turns shifted
    by a quarter of their thickness share three quarters of it; shifted by more than their thickness they do not
    meet. In r-z a link carries the edge's circumference."""
    t = 200e-6

    def G(cs):  # the nodes that are joined, and the areas: from the elements' volume (layer), and from the links' conductance at T0
        _, blk = cs._edge_links(cs.model(ne=2), thermal.Kapton())
        blk._setup(np.zeros((9, 3)))
        L, _ = cs._edge_links(cs.model(ne=2), dict(h=7.0, gap=GAP))
        area = (blk.vol / GAP).tolist()
        assert (L.i.tolist(), L.j.tolist()) == (blk.el[:, 0].tolist(), blk.el[:, 1].tolist()) and (L.G(np.full(len(L.i), T0)) / 7.0).tolist() == pytest.approx(area, rel=1e-12)
        return L.i.tolist(), L.j.tolist(), area

    i, j, area = G(side_by_side(first=Stack(Tape(LAW, width=W), 2, 0.5 * t), thickness=t))  # nodes: 0-2 and 3-5 the two lines, 6-8 the neighbour
    assert (i, j) == ([2, 5], [6, 6]) and area == pytest.approx([0.5 * t, 0.5 * t], rel=1e-12)
    i, j, area = G(side_by_side(shift=0.25 * t, thickness=t))
    assert (i, j) == ([2], [3]) and area == pytest.approx([0.75 * t], rel=1e-12)
    far = side_by_side(shift=1.5 * t, thickness=t)
    assert far.edge_turns(far.model(ne=2), GAP) == [] and far._edge_links(far.model(ne=2), thermal.Kapton()) == (None, None)
    hf = far.heat(far.model(ne=2), T0, edges=thermal.Kapton(), shells=SHELLS).heat
    assert len(hf.links) == 0 and len(hf.blocks) == 2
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
    th = cs.heat(m, T0, edges=dict(h=5.0, gap=GAP), shells=SHELLS, links=[Links([0], [1], 1e-3, name="mine")])
    assert [L.name for L in th.heat.links] == ["mine", "edges"]
    th = cs.heat(m, T0, edges=(GAP, thermal.Kapton()), shells=SHELLS, links=[Links([0], [1], 1e-3, name="mine")], extra_blocks=[])
    assert [L.name for L in th.heat.links] == ["mine"] and [b.name for b in th.heat.blocks][-1] == "edges"
