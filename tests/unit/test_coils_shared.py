"""The critical current and the margins of tapes whose current is free to move (``coils.shared``, DECISIONS D90):
the four definitions and the five margins, in three dimensions (``WindingField.tape_margins``) and in the plane
(``CrossSection.tape_margins``), each against what it states of itself and the two against each other. The numbers
in the docstrings are measured (ARM, 2027-01-02)."""

from dataclasses import replace

import numpy as np
import pytest

from rebco_ai.coils import CableEnvelope, CrossSection, Straight, Turn, WindingField
from rebco_ai.coils.shared import line_pairs, near_operator, segment_pairs
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.kernels.segments import segment_B

W, GAP, T0 = 4e-3, 0.01, 20.0


def kim(Bt, Bn, T=None):
    T = T0 if T is None else T
    return 6.0e4 * (1.0 - np.asarray(T) / 90.0) / (1.0 + np.hypot(0.3 * np.asarray(Bt), np.asarray(Bn)) / 0.05)


class Layup:
    """An enthalpy to test with: h = 3 T^2 J/m^3."""

    t = 1e-4

    def h(self, T):
        return 3.0 * np.asarray(T) ** 2


def pair(conductor, current, n_along=40, length=200.0, **part):
    """A go and a return conductor, straight along z and GAP apart in y, the width along x."""
    go = Straight((0.0, 0.0, -0.5 * length), (0.0, 0.0, 0.5 * length), across=(1.0, 0.0, 0.0))
    back = Straight((0.0, GAP, 0.5 * length), (0.0, GAP, -0.5 * length), across=(1.0, 0.0, 0.0))
    return WindingField([dict(path=go, conductor=conductor, current=current, **part), dict(path=back, conductor=conductor, current=current, **part)], n_along=n_along)


def lines_2d(xy, I, at, skip_own):
    """(Bx, By) at the points of long lines along +z; a point's own line (the same index) left out if asked."""
    d = at[:, None, :] - xy[None, :, :]
    r2 = np.sum(d * d, axis=2)
    w = 2e-7 * I[None, :] / np.where(r2 > 0.0, r2, 1.0)
    if skip_own:
        w[np.arange(len(at)), np.arange(len(at))] = 0.0
    return -np.sum(w * d[:, :, 1], axis=1), np.sum(w * d[:, :, 0], axis=1)


def test_the_pair_kernels_are_the_fields_they_stand_for():
    """``segment_pairs`` is ``kernels.segments.segment_B`` pair by pair (1e-15 of the largest), ``line_pairs`` the
    long line's field; an operator built on near pairs only and one on all pairs give the same field of currents
    that are near (1e-15)."""
    rng = np.random.default_rng(5)
    S0 = rng.normal(size=(30, 3))
    S1 = S0 + 0.3 * rng.normal(size=(30, 3))
    X = rng.normal(size=(7, 3))
    ii, jj = (v.ravel() for v in np.meshgrid(np.arange(7), np.arange(30), indexing="ij"))
    I = rng.normal(size=30)
    B = np.zeros((7, 3))
    np.add.at(B, ii, segment_pairs(S0, S1, X, ii, jj) * I[jj][:, None])
    ref = segment_B(S0, S1, I, X, np.full(7, -1, np.int64))
    np.testing.assert_allclose(B, ref, rtol=0.0, atol=1e-13 * np.abs(ref).max())
    P = np.column_stack([rng.normal(size=(30, 2)), np.zeros(30)])
    B = np.zeros((7, 3))
    np.add.at(B, ii, line_pairs(P, X, ii, jj) * I[jj][:, None])
    bx, by = lines_2d(P[:, :2], I, X[:, :2], False)
    np.testing.assert_allclose(B[:, :2], np.column_stack([bx, by]), rtol=0.0, atol=1e-13 * np.abs(by).max())
    assert np.all(B[:, 2] == 0.0)
    Y = np.column_stack([rng.uniform(size=(40, 2)), np.zeros(40)])
    term = [(Y, lambda a, b: line_pairs(Y, Y, a, b), True)]
    dense, near = near_operator(Y, term, 10.0, dense=100), near_operator(Y, term, 10.0, dense=0)
    c = rng.normal(size=40)
    assert dense.dense and not near.dense and dense.pairs == near.pairs == 40 * 39
    np.testing.assert_allclose(near.apply(c), dense.apply(c), rtol=0.0, atol=1e-13 * np.abs(dense.apply(c)).max())


@pytest.mark.parametrize("self_field", ["own", "none"])
def test_the_four_definitions_on_a_pair_of_tapes(self_field):
    """A tape of 4 mm going and one returning 10 mm away, 100 A, 20 K, a Kim law with B0 = 50 mT (so that the
    tape's own field counts), at the middle of 200 m.

    - "shared" is the tape's integral of Kc in the design field: ``margins``' ``Ic_tape`` and ``load_line_tape``
      (1e-12). "uniform" is the worst of ``margins``' points: its largest load line, its least dT (1e-9).
      "perpendicular" is "uniform" with the field along the normal alone, so never more critical.
    - "self-consistent" is a fixed point: with the returned K as line currents, the field of long lines gives
      back Kc, the use K / Kc is the same number P at all eight lines (1e-8) and the K add up to 100 A. With the
      tape's own field counted the current moves to the middle (K 21 % higher than at the edges); without, the
      state is "shared" to 8e-8, since nothing of the tape's own changes the field it is judged in.
    - Its load line: the same pair at the current divided by the fraction of the load line in use has P = 1
      (1.3e-5: the march in steps of 5 % with its interpolation).
    - dT, B_factor and dh of every definition state what they are: at T_cs the unit carries exactly its current
      (1e-9), at B_factor times the field too, and dh is the layup's enthalpy between T and T_cs.
    - Ic - I = dI, margin = 1 - load_line, fraction = I / Ic."""
    tape = Tape(PowerLaw(kim), Layup(), width=W)
    wf = pair(tape, 100.0, T=T0)
    old = wf.margins(self_field)
    res = {c: wf.tape_margins(c, self_field=self_field) for c in ("self-consistent", "shared", "uniform", "perpendicular")}
    go = (old["piece"] == 20) & (old["part"] == 0)
    np.testing.assert_allclose(res["shared"]["Ic"], old["Ic_tape"], rtol=1e-12)
    np.testing.assert_allclose(res["shared"]["load_line"], old["load_line_tape"], rtol=1e-12)
    assert res["uniform"]["load_line"][go][0] == pytest.approx(old["load_line"][go].max(), rel=1e-9)
    assert res["uniform"]["dT"][go][0] == pytest.approx(old["dT"][go].min(), rel=1e-9)
    assert res["perpendicular"]["fraction"][go][0] <= res["uniform"]["fraction"][go][0]
    assert res["shared"]["fraction"][go][0] < res["uniform"]["fraction"][go][0]

    sc = res["self-consistent"]
    x = wf.parts[0]["layout"]["x"]
    xy = np.concatenate([np.column_stack([x, 0.0 * x]), np.column_stack([x, GAP + 0.0 * x])])
    K = sc["K"][go]
    cur = np.concatenate([K, -K]) * W / 8
    assert np.sum(K) * W / 8 == pytest.approx(100.0, rel=1e-12)
    if self_field == "own":
        bx, by = lines_2d(xy, cur, xy[:8], True)
        assert K[3] / K[0] == pytest.approx(1.21, abs=0.01)
    else:
        bx, by = lines_2d(xy[8:], cur[8:], xy[:8], False)
        assert sc["fraction"][go][0] == pytest.approx(res["shared"]["fraction"][go][0], rel=1e-4)
    np.testing.assert_allclose(K / kim(bx, by, T0), sc["fraction"][go], rtol=1e-6)
    np.testing.assert_allclose(sc["use"][go], sc["fraction"][go], rtol=1e-12)
    up = pair(tape, 100.0 / sc["load_line"][go][0], T=T0).tape_margins("self-consistent", self_field=self_field)
    assert up["fraction"][go][0] == pytest.approx(1.0, abs=2e-4)

    for name, r in res.items():
        B, u = r["B"][old["slices"][0]][go[old["slices"][0]]], {k: v[go][0] for k, v in r.items() if isinstance(v, np.ndarray) and v.shape == go.shape}
        Bn, Bt = B[:, 1], np.hypot(B[:, 0], B[:, 2]) * (name != "perpendicular")
        carry = (lambda kc: np.sum(kc) * W / 8) if name in ("self-consistent", "shared") else (lambda kc: np.min(kc) * W)
        assert carry(kim(Bt, Bn, T0)) == pytest.approx(u["Ic"], rel=1e-10)
        assert carry(kim(Bt, Bn, u["T_cs"])) == pytest.approx(100.0, rel=1e-9)
        assert carry(kim(u["B_factor"] * Bt, u["B_factor"] * Bn, T0)) == pytest.approx(100.0, rel=1e-9)
        assert u["dB"] == pytest.approx((u["B_factor"] - 1.0) * np.linalg.norm(B, axis=1).max(), rel=1e-12)
        assert u["dh"] == pytest.approx(3.0 * (u["T_cs"] ** 2 - T0**2), rel=1e-12) and u["dT"] == pytest.approx(u["T_cs"] - T0, rel=1e-12)
        assert u["dI"] == pytest.approx(u["Ic"] - 100.0, rel=1e-12) and u["margin"] == pytest.approx(1.0 - u["load_line"], rel=1e-12)
        assert u["fraction"] == pytest.approx(100.0 / u["Ic"], rel=1e-12) and 0.0 < u["fraction"] < u["load_line"] < 1.0
        assert r["peak"]["load_line"] == pytest.approx(np.nanmax(r["load_line"]), rel=1e-12) and r["peak"]["dT"] == pytest.approx(np.nanmin(r["dT"]), rel=1e-12)


def test_a_law_without_field_a_tape_without_temperature_and_what_is_refused():
    """With a constant Kc all four definitions are the same: fraction = load line = K / Kc, no factor on the field
    ever makes the tape critical (inf), and without a temperature the temperature margins are nan. A stack that
    shares as a cable has one P on both tapes and carries the cable's current; as tapes, each half of it."""
    const = Tape(PowerLaw(lambda Bt, Bn, T=None: 5.0e4 + 0.0 * np.asarray(Bn)), width=W)
    wf = pair(const, 100.0, n_along=8)
    for c in ("self-consistent", "shared", "uniform", "perpendicular"):
        r = wf.tape_margins(c, self_field="own")
        np.testing.assert_allclose(r["fraction"], 0.5, rtol=1e-12)
        np.testing.assert_allclose(r["load_line"], 0.5, rtol=1e-9)
        assert np.all(np.isinf(r["B_factor"])) and np.all(np.isnan(r["dT"])) and np.all(np.isnan(r["dh"]))
    stack = Stack(Tape(PowerLaw(kim), width=W), 2, 0.2e-3)
    ws = pair(stack, 200.0, n_along=8, T=T0)
    cable, tapes = ws.tape_margins(share="cable", self_field="own"), ws.tape_margins(share="tape", self_field="own")
    one = (cable["piece"] == 4) & (cable["part"] == 0)
    assert len(np.unique(cable["use"][one])) == 1 or np.ptp(cable["use"][one]) < 1e-12
    assert np.sum(cable["K"][one]) * W / 8 == pytest.approx(200.0, rel=1e-12)
    for layer in (0, 1):
        assert np.sum(tapes["K"][one & (tapes["layer"] == layer)]) * W / 8 == pytest.approx(100.0, rel=1e-12)
    assert cable["Ic"][one][0] == pytest.approx(2.0 * tapes["Ic"][one][0], rel=2e-2)
    _nodes, tris, vals = ws.surface(cable, "load_line")
    assert len(vals) == len(tris) and np.all(np.isfinite(vals))
    with pytest.raises(ValueError, match="criterion"):
        wf.tape_margins("worst")
    with pytest.raises(ValueError, match="share"):
        wf.tape_margins(share="turn")


def section(current=150.0, parallel="all", symmetric=True):
    """Two turns of a stack of three tapes (4 mm wide, upright, 0.3 mm apart) in the first quadrant of a common coil,
    odd under both mirrors."""
    env = CableEnvelope(W, 0.9e-3, 0.9e-3, 0.1e-3, 0.1e-3)
    turns = [Turn(env, 0.004 + 0.002 * k, 0.003, np.pi / 2, 1, 1.0) for k in range(2)]
    stack = Stack(Tape(PowerLaw(kim), Layup(), width=W), 3, 0.3e-3, parallel=parallel)
    return CrossSection.symmetric(turns, {1: current}, {1: (3, 8)}, {1: stack}, (-1, -1))


def test_a_cross_section_on_its_symmetric_part_written_out_and_with_near_pairs_only():
    """Two turns of three tapes and their mirror images (odd, odd), 150 A per turn, 20 K.

    - The symmetric part with the images in the operator is the whole cross-section written out (1e-10): 48 lines
      against 192.
    - The operator of near pairs with a reach beyond the cross-section is the dense one (1e-10); with the default
      reach (the tape's width) the fraction differs by 5e-4 here, where everything is within two widths.
    - The tapes of a turn that are joined share: one P per turn, 150 A per turn; tapes that are not carry 50 A
      each, and the turn's critical current is lower for it.
    - "shared" is the integral of Kc in the field of the uniform currents, written out here with long lines."""
    cs = section()
    sym = cs.tape_margins(T=T0, self_field="own")
    full = replace(cs, symmetry=(0, 0)).tape_margins(T=T0, self_field="own")
    assert sym["lines"] == 48 and full["lines"] == 192
    first = np.isin(full["turn"], np.unique(sym["turn"]))
    for key in ("fraction", "load_line", "dT", "B_factor", "dh", "K"):
        np.testing.assert_allclose(full[key][first], sym[key], rtol=1e-8)
    far = cs.tape_margins(T=T0, self_field="own", dense=0, reach=1.0)
    near = cs.tape_margins(T=T0, self_field="own", dense=0)
    assert not far["operator"]["dense"] and near["operator"]["pairs"] < far["operator"]["pairs"]
    np.testing.assert_allclose(far["fraction"], sym["fraction"], rtol=1e-10)
    assert np.abs(near["fraction"] / sym["fraction"] - 1.0).max() < 5e-3
    for t in np.unique(sym["turn"]):
        one = sym["turn"] == t
        assert np.ptp(sym["use"][one]) < 1e-12 and np.sum(sym["K"][one]) * W / 8 == pytest.approx(150.0, rel=1e-12)
    ins = section(parallel=None).tape_margins(T=T0, self_field="own")
    for t in np.unique(ins["turn"]):
        for j in range(3):
            assert np.sum(ins["K"][(ins["turn"] == t) & (ins["tape"] == j)]) * W / 8 == pytest.approx(50.0, rel=1e-12)
    assert ins["limits"]["fraction"] > sym["limits"]["fraction"]
    sh = cs.tape_margins("shared", T=T0, self_field="own")
    xy, I = np.column_stack([sh["x"], sh["y"]]), np.full(48, 150.0 / 24)
    allxy = np.concatenate([xy * s for s in ((1, 1), (-1, 1), (1, -1), (-1, -1))])
    allI = np.concatenate([I, -I, -I, I])
    bx, by = lines_2d(allxy, allI, allxy, True)
    kc = kim(np.abs(by[:48]), bx[:48], T0)  # upright tapes: the normal is along x
    for t in np.unique(sh["turn"]):
        one = sh["turn"] == t
        assert sh["Ic"][one][0] == pytest.approx(np.sum(kc[one]) * W / 8, rel=1e-10)


def test_the_plane_and_three_dimensions_agree_on_a_long_pair():
    """The pair of tapes of the first test as a cross-section (two turns of one tape, no symmetry) and as 200 m of
    winding: the self-consistent fraction, load line, dT and field factor at the middle agree (1e-6; the
    winding's ends are 100 m away)."""
    tape = Tape(PowerLaw(kim), width=W)
    env = CableEnvelope(W, 1e-4, 1e-4, 0.0, 0.0)
    turns = [Turn(env, -0.5 * W, 0.0, 0.0, 1, 1.0), Turn(env, -0.5 * W, GAP, 0.0, 1, -1.0)]
    cs = CrossSection(turns, 2, {1: 100.0}, {1: (1, 8)}, {1: tape})
    flat = cs.tape_margins(T=T0, self_field="own")
    wound = pair(tape, 100.0, T=T0).tape_margins(self_field="own")
    go = (wound["piece"] == 20) & (wound["part"] == 0)
    for key in ("fraction", "load_line", "dT", "B_factor"):
        assert flat[key][0] == pytest.approx(wound[key][go][0], rel=1e-5), key
    with pytest.raises(NotImplementedError, match="cartesian"):
        replace(cs, metric="axi").tape_margins()
