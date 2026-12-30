"""Joints between the windings of a ``coils.Magnet`` (``Magnet(windings, joints=[...])``, ``coils.magnet3d``): a lap
joint, where the tapes of two windings face each other, and a piece at one potential over two ends that do not.
Each against the line model of resistive strips, which is a closed form here: a strip of resistance r per length
fed through a layer of conductance g per length over the length l has the resistance r lam coth(l / lam),
lam = 1 / sqrt(r g), and two equal strips that overlap over Lo, the current arriving in one and leaving in the
other at the far end, r Lo / 2 + (r / k) coth(k Lo / 2) with k = sqrt(2 r g). The numbers in the docstrings are
measured (ARM, 2026-12-30)."""

import numpy as np
import pytest

from rebco_ai.circuits import Network, R, V
from rebco_ai.circuits import Winding as Branch
from rebco_ai.coils import Magnet, NotSupported, Pancake, Straight, Winding
from rebco_ai.conductors.sheet import Ohmic

W, PITCH, RS, RHO, I0 = 4e-3, 0.3e-3, 1e-5, 2e-9, 50.0  # width, pitch, sheet resistance, terminal layer, current
R1 = RS / W  # the tape's resistance per length
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
fed_over = lambda length, rho: R1 * np.sqrt(rho / RS) / np.tanh(length / np.sqrt(rho / RS))  # a strip fed through a layer over its end
IN, OUT = dict(name="in", rho=RHO), dict(name="out", rho=RHO, ground=True)


def lap(Lo, rho):
    k = np.sqrt(2.0 * RS / rho)
    return R1 * (0.5 * Lo + 1.0 / (k * np.tanh(0.5 * k * Lo)))


def steady(m, T=0.05):
    cur = lambda t: np.array([I0 * min(t / 5e-3, 1.0)] + [0.0] * (m.nc - 1))
    return m.run(None, T, breakpoints=[5e-3], record=[T], dt_max=5e-3, electrode_currents=cur, scheme="euler")[-1]


def turn(r_in, k):
    """Length of turn k of a pancake's spiral, which starts half a pitch outside r_in (``spiral_winding``)."""
    th = np.linspace(0.0, 2.0 * np.pi, 4001)
    return float(np.trapezoid(np.hypot(r_in + PITCH * (0.5 + k + th / (2.0 * np.pi)), PITCH / (2.0 * np.pi)), th))


def straights(L=0.04, Lo=0.02, T=5e-3, G=0.1e-3, n=40):
    a = Winding(Straight((0.0, 0.0, 0.0), (L, 0.0, 0.0), terminal=T), Ohmic(RS), height=W, n_along=n, n_across=4, terminals=[dict(IN, end="start")])
    b = Winding(Straight((L - Lo, G, 0.0), (2.0 * L - Lo, G, 0.0), terminal=T), Ohmic(RS), height=W, n_along=n, n_across=4, terminals=[dict(OUT, end="end")])
    return a, b


@pytest.mark.parametrize("rho_j", [4e-10, 5e-11])
def test_lap_joint_of_two_straight_tapes_against_the_line_model(rho_j):
    """Two tapes of 40 mm that overlap over 20 mm, 0.1 mm apart; the current into the free end of one and out of
    the free end of the other, each through a terminal over 5 mm. The contact's area is the overlap (round-off),
    all of the current crosses it, and the terminal voltage is the line model's to -2.9e-4 and -4.0e-4 (transfer
    lengths 1 / k of 4.5 and 1.6 mm, 1 mm elements; -0.6e-4 and -0.9e-4 with 0.5 mm: second order; 1e-3 asked)."""
    L, Lo, T, G = 0.04, 0.02, 5e-3, 0.1e-3
    mag = Magnet(dict(zip("ab", straights(L, Lo, T, G), strict=True)), joints=[dict(between=("a", "b"), rho=rho_j, gap=G)])
    assert mag.groups == [["a", "b"]] and mag.inlet == dict(a="a: in")
    (j,) = mag.joints
    assert j["kind"] == "lap" and j["regions"] == [(0, 1)] and j["area"] == pytest.approx(W * Lo, rel=1e-12)
    m = mag.model()
    assert m.circuit_names == ["a: in"] and m.contacts[0]["area"] == pytest.approx(W * Lo, rel=1e-12)
    r = m.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=mag.currents(lambda t: I0 * min(t / 5e-3, 1.0)), scheme="euler")[-1]
    Rline = 2.0 * fed_over(T, RHO) + 2.0 * R1 * (L - Lo - T) + lap(Lo, rho_j)
    assert r["electrode_potential"]["a: in"] == pytest.approx(I0 * Rline, rel=1e-3)
    assert r["contact_net_current"][0] == pytest.approx(I0, rel=1e-9) and abs(balance(r)) < 1e-8


def test_double_pancake_joined_at_its_inner_turns():
    """Two pancakes of three turns side by side, wound in opposite senses, their inner turns under one piece: the
    current enters at the outer turn of one and leaves at the outer turn of the other. The model is the one of a
    single winding of two paths with a terminal without current over both inner turns (the same unknowns, equal).
    The steady terminal voltage is the line model's of the outer turns under their terminals, the middle turns and
    the inner turns under the piece: -5.6e-4 and -7.5e-4 with 48 elements per turn (rho of the joint 1e-8 and
    1e-9 ohm m^2), where the chords are 7.1e-4 shorter than the arcs ((pi / 48)^2 / 6; 2e-3 asked). The joint's
    own part, the difference of the two voltages, is the line model's to +4.2e-4 (2e-3 asked)."""
    path = lambda **kw: Pancake(14e-3, PITCH, 3, **kw)
    kw = dict(height=W, n_along=48, n_across=2)
    U = {}
    for rho_j in (1e-8, 1e-9):
        a = Winding(path(), Ohmic(RS), terminals=[dict(IN, end="outer")], **kw)
        b = Winding(path(z0=6e-3, ccw=False), Ohmic(RS), terminals=[dict(OUT, end="outer")], **kw)
        mag = Magnet(dict(a=a, b=b), joints=[dict(name="mid", between=("a", "b"), ends=("inner", "inner"), rho=rho_j)])
        m = mag.model()
        assert m.circuit_names == ["a: in", "joint: mid"] and mag.joints[0]["kind"] == "piece"
        np.testing.assert_array_equal(mag.currents(lambda t: 3.0)(0.0), [3.0, 0.0])  # the piece carries none
        r = steady(m)
        l0, l1, l2 = (turn(14e-3, k) for k in range(3))
        np.testing.assert_allclose(mag.joints[0]["area"], [W * l0, W * l0], rtol=1e-3)  # chords: -7.1e-4
        Rline = 2.0 * (fed_over(l2, RHO) + R1 * l1 + fed_over(l0, rho_j))
        U[rho_j] = r["electrode_potential"]["a: in"], I0 * Rline
        assert U[rho_j][0] == pytest.approx(U[rho_j][1], rel=2e-3) and abs(balance(r)) < 1e-6
        assert r["electrode_potential"]["joint: mid"] == pytest.approx(0.5 * U[rho_j][0], rel=1e-9)  # by symmetry
        both = Winding([path(), path(z0=6e-3, ccw=False)], Ohmic(RS), **kw,
                       terminals=[dict(IN, end="outer", paths=[0]), dict(name="mid", end="inner", rho=rho_j), dict(OUT, end="outer", paths=[1])])  # fmt: skip
        np.testing.assert_array_equal(steady(both.model())["x"], r["x"])
    assert U[1e-8][0] - U[1e-9][0] == pytest.approx(U[1e-8][1] - U[1e-9][1], rel=2e-3)


def test_lap_joint_on_curved_faces_of_two_nested_pancakes():
    """A pancake of two turns inside another, the inner turn of the outer one 0.1 mm outside the outer turn of the
    inner one all the way round: the current enters at the innermost turn and leaves at the outermost. The joint's
    area is the tape's width times the length of the spiral between the two (-9.1e-4 with 48 elements per turn: the
    chords; 2e-3 asked), and the terminal voltage the line model's of the two terminals and of a lap over one
    turn (measured -5.4e-4; 2e-3 asked). Twice the gap apart the two do not face (the end of one spiral passes
    the start of the other there, over 4e-6 of a turn's area, which is no face): refused."""
    G, rho_j = 0.1e-3, 1e-8
    kw = dict(height=W, n_along=48, n_across=2)
    a = Winding(Pancake(14e-3, PITCH, 2), Ohmic(RS), terminals=[dict(IN, end="inner")], **kw)
    outer = lambda gap: Winding(Pancake(14e-3 + PITCH + gap, PITCH, 2), Ohmic(RS), terminals=[dict(OUT, end="outer")], **kw)
    mag = Magnet(dict(a=a, b=outer(G)), joints=[dict(between=("a", "b"), rho=rho_j, gap=G)])
    Lo = turn(14e-3 + 0.5 * G, 1)
    assert mag.joints[0]["area"] == pytest.approx(W * Lo, rel=2e-3)
    r = steady(mag.model())
    Rline = fed_over(turn(14e-3, 0), RHO) + lap(Lo, rho_j) + fed_over(turn(14e-3 + PITCH + G, 1), RHO)
    assert r["electrode_potential"]["a: in"] == pytest.approx(I0 * Rline, rel=2e-3)
    assert r["contact_net_current"][0] == pytest.approx(I0, rel=1e-9) and abs(balance(r)) < 1e-6
    with pytest.raises(ValueError, match="no tape of 'a' faces one of 'b'"):
        Magnet(dict(a=a, b=outer(2.0 * G)), joints=[dict(between=("a", "b"), rho=rho_j, gap=G)])


def test_joined_coils_are_one_supply_and_what_is_refused():
    """Joined coils take one supply: a group of them is named "a+b" under separate supplies and in a network, and
    a third coil keeps its own. On a voltage source behind a resistor the joined pair settles at V0 / (R + its own
    resistance), the one of the run at a prescribed current (to 7e-11; 1e-6 asked: the same model at rest)."""
    a, b = straights()
    c = Winding(Straight((0.0, 0.0, 0.02), (0.04, 0.0, 0.02), terminal=5e-3), Ohmic(RS), height=W, n_along=40, n_across=4, terminals=[dict(IN, end="start"), dict(OUT, end="end")])
    joint = dict(between=("a", "b"), rho=4e-10, gap=0.1e-3)
    apart = Magnet(dict(a=a, b=b, c=c), circuit="separate", joints=[joint])
    assert apart.groups == [["a", "b"], ["c"]] and apart.supplies == {"a+b": ["a", "b"], "c": ["c"]} and apart.inlet == {"a": "a: in", "c": "c: in"}
    np.testing.assert_array_equal(apart.currents(lambda t: np.array([1.0, 2.0]))(0.0), [1.0, 2.0])
    assert apart.info()["joints"][0]["kind"] == "lap" and apart.info()["joints"][0]["area_m2"] == pytest.approx(W * 0.02, rel=1e-12)
    V0, Rext = 1e-3, 1e-3
    net = Network([Branch("a+b", "p", "0"), R("lead", "p", "s", Rext), V("source", "s", "0", V0)])
    mag = Magnet(dict(a=a, b=b), circuit=net, joints=[joint])
    m = mag.model()
    late = m.run(None, 0.05, record=[0.05], dt_max=5e-3, network=mag.network(m), scheme="euler")[-1]
    Rpair = steady(Magnet(dict(a=a, b=b), joints=[joint]).model())["electrode_potential"]["a: in"] / I0
    assert late["circuit_current"][0] == pytest.approx(V0 / (Rext + Rpair), rel=1e-6)
    with pytest.raises(ValueError, match="are not the coils"):
        Magnet(dict(a=a, b=b), circuit=Network([Branch("a", "p", "0"), Branch("b", "q", "0"), R("r", "p", "q", 1.0)]), joints=[joint])
    with pytest.raises(ValueError, match="the joined coils"):  # nowhere for the current to leave
        Magnet(dict(a=a, b=straights()[0]), joints=[dict(between=("a", "b"), rho=1e-9, ends=("end", "end"))]).currents(lambda t: 1.0)
    with pytest.raises(ValueError, match="a joint is"):
        Magnet(dict(a=a, b=b), joints=[dict(between=("a", "b"), rho=1e-9)])
    with pytest.raises(ValueError, match="a joint is"):
        Magnet(dict(a=a, b=b), joints=[dict(between=("a", "b"), rho=1e-9, gap=1e-4, ends=("end", "start"))])
    with pytest.raises(ValueError, match="two different coils"):
        Magnet(dict(a=a, b=b), joints=[dict(between=("a", "x"), rho=1e-9, gap=1e-4)])
    with pytest.raises(ValueError, match="an end is"):
        Magnet(dict(a=a, b=b), joints=[dict(between=("a", "b"), rho=1e-9, ends=("end", "middle"))])
    with pytest.raises(NotSupported, match="joined already"):
        Magnet(dict(a=a, b=b), joints=[joint, dict(between=("b", "a"), rho=1e-9, ends=("end", "start"))])

