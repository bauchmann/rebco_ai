"""``coils.Magnet`` for several coils (``docs/dev/COIL_INTERFACE.md``, DECISIONS D75 and D76): the coils in one
cross-section, a circuit per supply, the yoke and the symmetry the magnet's. Every case is compared with the same
model built without the object: by hand, sheet by sheet, or as one coil with its ``sections`` written out."""

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rebco_ai.circuits import LumpedWindings, Network, R, V, Winding, cliq
from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, NotSupported, Turn
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials.critical_current import KcConst

DATA = Path(__file__).parent / "data" / "roxie"
W = 4e-3
PLACES = dict(inner=(0.02, 3), outer=(0.04, 4))  # x of the first turn (m) and the turns of each coil's leg at x > 0


def tape_coil(name, law, current, symmetry=(-1, 0)):
    """A coil of upright tapes side by side: its leg at x > 0, the return leg its mirror image."""
    x0, n = PLACES[name]
    env = CableEnvelope(W, 1e-4, 1e-4, 0.0, 0.0)
    turns = [Turn(env, x0 + 3e-4 * k, -W / 2, np.pi / 2, 1, 1.0) for k in range(n)]
    return CrossSection.symmetric(turns, {1: current}, {1: (1, 4)}, {1: Tape(law, width=W)}, symmetry)


def by_hand(law, ne, ell=None):
    """The two coils as ``Model2D`` written out: a circuit per coil."""
    sheets, groups = [], []
    for c, (x0, n) in enumerate(PLACES.values()):
        for k in range(n):
            groups.append(dict(circuit=c, weight=1.0, **({} if ell is None else {"ell": ell})))
            sheets.append(Sheet((x0 + 3e-4 * k, -W / 2), (x0 + 3e-4 * k, W / 2), law, len(groups) - 1, ne=ne))
    return Model2D(sheets, groups, images=Images([(1, 1, 1.0), (-1, 1, -1.0)]))


def test_two_coils_on_separate_supplies_are_the_model_with_a_circuit_each():
    """Bit for bit the model written out by hand (the same sheets in the same order), in its matrices and through a
    ramp in which the two supplies go different ways."""
    law = PowerLaw(KcConst(100.0 / W), n=25.0)
    m = Magnet(dict(inner=tape_coil("inner", law, 60.0), outer=tape_coil("outer", law, 40.0)), circuit="separate")
    assert m.supplies == dict(inner=["inner"], outer=["outer"]) and np.array_equal(m.I0, [60.0, 40.0])
    assert m.blocks_of == dict(inner=[1], outer=[2]) and m.coil.primary == 7 and len(m.coil.turns) == 14
    assert m.turns_of == dict(inner=[0, 1, 2, 7, 8, 9], outer=[3, 4, 5, 6, 10, 11, 12, 13])
    assert m.sections() == dict(inner=[0, 1, 2], outer=[3, 4, 5, 6])
    model, ref = m.model(ne=8), by_hand(law, 8)
    assert model.nc == 2 and np.array_equal(model.E, ref.E) and np.array_equal(model.M, ref.M)
    factor = lambda t: np.array([min(t, 1.0), 0.5 * min(t, 1.0) - 0.25 * max(t - 1.0, 0.0)])
    a = model.run(m.currents(factor), 2.0, dI_max=3.0, dt_max=0.2, record=[1.0, 2.0])
    b = ref.run(lambda t: np.array([60.0, 40.0]) * factor(t), 2.0, dI_max=3.0, dt_max=0.2, record=[1.0, 2.0])
    assert a[-1]["Qtr"] > 0 and all(np.array_equal(p["x"], q["x"]) and p["Qtr"] == q["Qtr"] for p, q in zip(a, b, strict=True))
    assert np.allclose(m.currents(0.5)(3.0), [30.0, 20.0]) and np.allclose(m.currents([1.0, 2.0])(0.0), [60.0, 80.0])


def test_coils_in_series_are_one_circuit_in_the_ratio_of_their_currents():
    """No circuit named: one supply, as one coil of two blocks."""
    law = PowerLaw(KcConst(100.0 / W), n=25.0)
    a, b = tape_coil("inner", law, 60.0), tape_coil("outer", law, 40.0)
    m = Magnet([a, b])
    assert m.supplies == dict(magnet=["coil1", "coil2"]) and np.array_equal(m.I0, [60.0])
    model = m.model(ne=6)
    one = CrossSection(m.coil.turns, m.coil.primary, {1: 60.0, 2: 40.0}, {1: (1, 4), 2: (1, 4)}, {1: a.conductor[1], 2: b.conductor[1]}, symmetry=(-1, 0)).model(ne=6)
    assert model.nc == 1 and np.array_equal(model.M, one.M) and [g["weight"] for g in model.groups] == [g["weight"] for g in one.groups]
    assert [g["weight"] for g in model.groups] == [1.0] * 3 + [40.0 / 60.0] * 4


def test_a_network_of_two_windings_against_coupled_inductors():
    """Two coils of ohmic tape, one element per tape so that its current is uniform: the model is then two coupled
    inductors with their resistances, and a network that switches a source onto one coil and shorts the other gives
    the currents of ``circuits.LumpedWindings`` with the model's own inductance matrix. 1e-4 of the largest current:
    2.4e-5 measured with 160 steps, 3.5e-4 with 40 (both are second order, started with a first-order step).
    The magnet's length is in the model: half a metre of both legs."""
    rho, length = 1e-3, 0.5
    law = Ohmic(rho)
    net = lambda: Network([Winding("inner", "a", "0"), R("lead", "a", "s", 0.5), V("source", "s", "0", 1.0), Winding("outer", "b", "0"), R("short", "b", "0", 0.2)])
    m = Magnet(dict(inner=tape_coil("inner", law, 60.0), outer=tape_coil("outer", law, 40.0)), circuit=net())
    with pytest.raises(ValueError, match="length"):
        m.model(ne=1)
    model = m.model(ne=1, length=length)
    L = model.inductance_uniform()
    ref = by_hand(law, 1, ell=2 * length)
    assert np.array_equal(L, ref.inductance_uniform()) and L[0, 1] > 0.1 * L[0, 0]
    t = np.linspace(0.0, 4e-6, 161)
    rec = model.run_circuit(m.network(model), t[-1], record=list(t[1:]), dt0=t[1], dt_max=t[1])
    lumped = LumpedWindings(L, np.array([3, 4]) * 2 * length * rho / W).run(net(), t)
    I, Ir = np.array([r["I"] for r in rec]), np.array([o["Iw"] for o in lumped])[1:]
    assert I[-1, 0] > 0.4 and I[-1, 1] < -0.05  # the shorted coil answers against the rise
    assert np.abs(I - Ir).max() < 1e-4 * np.abs(Ir).max()
    # the energy the source gave is in the resistors, the tapes and the field
    s = rec[-1]
    given = np.trapezoid(I[:, 0], t[1:]) + 0.5 * t[1] * I[0, 0]  # the 1 V source's current, from zero
    assert abs(sum(s["Enet"].values()) + s["Qtr"] + s["W"] - given) < 2e-3 * given


def test_what_a_magnet_refuses():
    law = PowerLaw(KcConst(100.0 / W), n=25.0)
    a, b = tape_coil("inner", law, 60.0), tape_coil("outer", law, 40.0)
    with pytest.raises(ValueError, match="symmetries differ"):
        Magnet([a, replace(b, symmetry=(0, 0))])
    with pytest.raises(ValueError, match="do not match"):
        Magnet(dict(inner=a, outer=b), circuit=Network([Winding("A", "a", "0"), R("r", "a", "0", 1.0), Winding("B", "b", "0"), R("q", "b", "0", 1.0)]))
    with pytest.raises(ValueError, match="give turn_length"):  # since 0.122.47 an insulated coil may stand beside a ladder; in the plane it needs its lengths
        Magnet([replace(a, contact=1e-8, turn_length=1.0), b])
    with pytest.raises(ValueError, match="'separate'"):
        Magnet([a, b], circuit="parallel")
    with pytest.raises(ValueError, match="field is odd"):  # the turns are not what the symmetry says
        Magnet([a, b], symmetry=(-1, -1))
    m = Magnet([a, b], circuit="separate")
    with pytest.raises(NotSupported, match="no network"):
        m.network(m.model(ne=2))
    with pytest.raises(ValueError, match="per metre"):
        m.model(ne=2, length=1.0)
    with pytest.raises(ValueError, match="no supply"):
        m.scale_current(dict(outer=2.0))
    # sections put several coils in one winding; a network of one winding holds all coils
    net = Network([Winding("magnet", "a", "0"), R("r", "a", "0", 1.0)])
    assert Magnet(dict(inner=a, outer=b), circuit=net).supplies == dict(magnet=["inner", "outer"])
    two = Network([Winding("A", "a", "0"), R("r", "a", "0", 1.0), Winding("B", "b", "0"), R("q", "b", "0", 1.0)])
    assert Magnet(dict(inner=a, outer=b), circuit=two, sections=dict(A="outer", B=["inner"])).supplies == dict(A=["outer"], B=["inner"])


def test_the_static_field_of_two_supplies_is_the_sum_of_the_coils():
    """Without a yoke the harmonics of the magnet are those of its coils at their own currents."""
    law = PowerLaw(KcConst(100.0 / W), n=25.0)
    a, b = tape_coil("inner", law, 60.0), tape_coil("outer", law, 40.0)
    m = Magnet(dict(inner=a, outer=b), circuit="separate").scale_current(dict(inner=0.5, outer=2.0))
    assert m.factor == dict(inner=0.5, outer=2.0) and m.state is None
    ref = 0.5 * a.harmonics(0.01) + 2.0 * b.harmonics(0.01)
    assert np.abs(m.harmonics(0.01) - ref).max() < 1e-13 * np.abs(ref).max()
    assert np.array_equal(m.scale_current(1.0).harmonics(0.01), m.coil.harmonics(0.01)) and m.factor == 1.0


@pytest.fixture(scope="module")
def invented():
    pytest.importorskip("roxieapi")
    from rebco_ai.io.roxie import read_coil

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")


def split(coil, current_b=None):
    """The coil read from a file as two cross-sections: its block 3, and the others (at ``current_b`` if given)."""
    part = lambda blocks, cur: CrossSection([t for t in coil.turns[: coil.primary] if t.group in blocks] + [t for t in coil.turns[coil.primary :] if t.group in blocks],
                                            sum(t.group in blocks for t in coil.turns[: coil.primary]), {g: coil.current[g] if cur is None else cur for g in blocks},
                                            {g: coil.n[g] for g in blocks}, {g: coil.conductor[g] for g in blocks}, symmetry=coil.symmetry)  # fmt: skip
    return part({3}, None), part(set(coil.current) - {3}, current_b)


def test_strand_coils_in_a_network_are_the_coil_with_its_sections(invented):
    """A CLIQ unit across one of two coils: the magnet fills in which turns each winding feeds. The same discharge as
    the one coil with ``sections`` written out, to round-off of a different order of the turns (1e-9 of the current)."""
    coil = invented
    A, B = split(coil)
    I0, kw = 5000.0, dict(length=2.0, strands=(1, 6), tau=2e-3)
    net = lambda: cliq(0.02, 300.0, 0.0, I0, R_cliq=1e-3, R_crowbar=1e-4)
    m = Magnet(dict(A=A, B=B), circuit=net())
    assert m.coil.symmetry == coil.symmetry and len(m.turns) < len(m.coil.turns)
    t = np.linspace(0.0, 0.02, 21)
    out = m.dynamics(**kw).run(t, order=2)
    a_ = [k for k, q in enumerate(coil.turns) if q.group == 3]
    ref = coil.dynamics(net(), sections=dict(A=a_, B=[k for k in range(len(coil.turns)) if k not in a_]), **kw).run(t, order=2)
    I, Ir = np.array([o["Iw"] for o in out]), np.array([o["Iw"] for o in ref])
    assert np.abs(I[:, 0] - I[:, 1]).max() > 0.05 * I0 and np.abs(I - Ir).max() < 1e-9 * I0
    assert m.model(**kw).N == m.dynamics(**kw).N  # model() of a magnet of strands is dynamics() with its network
    with pytest.raises(NotSupported, match="one factor"):
        Magnet(dict(A=A, B=B), circuit="separate").dynamics(lambda t: 1.0)


def test_an_ampere_in_a_winding_is_an_ampere_in_its_own_supply(invented):
    """Two coils whose input currents differ, each in its own winding: the field of one ampere in a winding is that
    of one ampere in its coil's turns. (As one coil with ``sections`` the second coil's ampere would be the ratio of
    the two input currents: the unit there is the largest block current of the whole coil.)"""
    coil = invented
    A, B = split(coil, current_b=0.25 * max(coil.current.values()))
    net = Network([Winding("A", "a", "0"), R("ra", "a", "0", 1.0), Winding("B", "b", "0"), R("rb", "b", "0", 1.0)])
    sd = Magnet(dict(A=A, B=B), circuit=net).dynamics(length=1.0, strands=(1, 6))
    for k, coil_blocks in enumerate(([1], [g for g in sd.coil.current if g != 1])):
        one = np.where(np.isin(sd.block, coil_blocks), sd.currents0 / np.array([abs(sd.coil.current[g]) for g in sd.block]), 0.0)
        ref = sd.ops.B_of_i(one)
        assert np.abs(sd.units[k][0] - ref).max() < 1e-12 * np.abs(ref).max()


def test_two_coils_in_a_yoke_are_the_one_coil_in_it(invented):
    """The yoke is the magnet's: the split coil in it has the field of the whole coil in it, also at another current
    of one of its supplies, which is the whole coil with that block's current changed."""
    pytest.importorskip("gmsh")
    coil = invented
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=6e-3, per_element=4, half_circles="in")
    mesh, laws, kw = whole._iron
    A, B = split(coil)
    m = Magnet(dict(A=A, B=B), mesh, laws, circuit="separate", **kw)
    ref = whole.harmonics(0.017)
    assert np.abs(m.harmonics(0.017) - ref).max() < 1e-9 * np.abs(ref).max()
    other = replace(coil, current={g: (0.5 if g == 3 else 1.0) * v for g, v in coil.current.items()})
    ref = Magnet(other, mesh, laws, **kw).harmonics(0.017)
    assert np.abs(m.scale_current(dict(A=0.5)).harmonics(0.017) - ref).max() < 1e-9 * np.abs(ref).max()
    assert np.abs(m.reaction([[0.0, 0.0]])[1]).max() > 0.0


def test_tape_coils_in_a_yoke_have_it_in_their_model():
    """The model of a magnet with a yoke carries a yoke of its own (an ``Iron`` serves one model): the same answer
    as the model by hand with that iron, in the field energy of two currents with the iron's reaction. The static
    magnet, whose sources are the coils' lines as sheets of uniform current, has the same reaction field to 1e-6."""
    from rebco_ai.em2d.iron import BHCurve, Iron, sector_mesh

    law = PowerLaw(KcConst(100.0 / W), n=25.0)
    mesh = lambda: sector_mesh(0.06, 0.10, np.pi, nr=4, nt=24, theta0=-0.5 * np.pi, cut=False, hold="ab")
    m = Magnet(dict(inner=tape_coil("inner", law, 60.0), outer=tape_coil("outer", law, 40.0)), mesh(), BHCurve.linear(800.0), circuit="separate")
    model = m.model(ne=6)
    assert model.iron is not None and model.iron is not m.iron
    with pytest.raises(ValueError, match="the magnet's"):
        m.model(iron=m.iron)
    sheets, groups = [], []
    for c, (x0, n) in enumerate(PLACES.values()):
        for k in range(n):
            groups.append(dict(circuit=c, weight=1.0))
            sheets.append(Sheet((x0 + 3e-4 * k, -W / 2), (x0 + 3e-4 * k, W / 2), law, len(groups) - 1, ne=6))
    ref = Model2D(sheets, groups, images=Images([(1, 1, 1.0), (-1, 1, -1.0)]), iron=Iron(mesh(), BHCurve.linear(800.0)))
    x = model.uniform_state(m.I0)
    st, sr = model.iron_state(x), ref.iron_state(x)
    w, wr = model.energy_total(x, st), ref.energy_total(x, sr)
    assert w > 1.05 * model.energy(x) and abs(w - wr) < 1e-12 * wr
    at = np.array([[0.0, 0.0], [0.01, 0.005]])
    b_model = np.array(model.iron.B_points(st, at[:, 0].copy(), at[:, 1].copy()))
    assert np.abs(np.array(m.reaction(at)) - b_model).max() < 1e-6 * np.abs(b_model).max()
