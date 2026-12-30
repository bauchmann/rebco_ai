"""A cable whose tapes change places along a winding's path (``coils.cable_path``; ``Winding(path, Roebel(...))``,
``T2``, ``Helical``). Against what does not come from the mapping: the straight generator's own mesh, the closed
form of a strand's length, the symmetry of a transposition (on a bend every strand is as long as the others), and
the line model of resistive strips for the terminal voltage. The numbers in the docstrings are measured (ARM,
2026-12-30)."""

import numpy as np
import pytest
from scipy.special import ellipe

from rebco_ai.coils import Magnet, Pancake, Spline, Straight, Winding
from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import T2, Helical, MeanderPair, Roebel, crossover_length

RS, RHO, I0 = 1e-5, 2e-9, 50.0  # sheet resistance, terminal layer, current
W, G, D, RB, LV, GAP = 2e-3, 0.2e-3, 0.1e-3, 5e-3, 1e-3, 0.5e-3  # the Roebel cable: strand width, gap between the columns, level, bend radius, settling length, clearance
LC = crossover_length(W, G, RB)
TAPE = Tape(Ohmic(RS), width=W)
ENDS = [dict(name="in", end="start", rho=RHO), dict(name="out", end="end", rho=RHO, ground=True)]
balance = lambda r: (r["Wsrc"] - r["Q"] - r["Qc"] - r["W"] - r["Dnum"]) / r["Wsrc"]
roebel = lambda ns=8, nu=4, **kw: Roebel(TAPE, N=3, g=G, d=D, r=RB, Lv=LV, gap=GAP, ns_per_move=ns, nu=nu, **kw)


class Arc:
    """A path of this file: a circular arc of radius rho in the plane z = 0, the tape's width along z. What a cable
    asks of a path: ``frame``, ``length``, ``turns`` = 1."""

    wraps, turns, pitch = False, 1, np.inf

    def __init__(self, rho, length):
        self.rho, self.length, self.terminal_turns = rho, length, 0.1

    def frame(self, L):
        a = np.asarray(L, float) / self.rho
        z, o = np.zeros_like(a), np.ones_like(a)
        return self.rho * np.column_stack([np.cos(a), np.sin(a), z]), np.column_stack([-np.sin(a), np.cos(a), z]), np.column_stack([z, z, o])

    def info(self):
        return dict(type="Arc", radius=self.rho, length_m=self.length)


def strand_lengths(w, cable, nu):
    """Length of every strand's middle line in the winding of a ribbon cable (``ribbon_strands`` numbers its nodes
    strand by strand, station by station; every period but the last is without its last station, the seam)."""
    N, Nu, nper = cable.tapes, nu + 1, w.sheets[0]["periods"]
    nzp = cable.mesh.N // (N * Nu)
    lines, at = [[] for _ in range(N)], 0
    for k in range(nper):
        rows = nzp if k == nper - 1 else nzp - 1
        block = w.mesh.p[at : at + N * rows * Nu].reshape(N, rows, Nu, 3)
        at += N * rows * Nu
        for j in range(N):
            lines[j].append(block[j][:, [0, -1]].mean(axis=1))
    return np.array([np.linalg.norm(np.diff(np.vstack(c), axis=0), axis=1).sum() for c in lines])


def quarter(a):
    """The cubic Bezier that stands for a quarter circle of radius a in the plane z = 0."""
    k = 4.0 / 3.0 * (np.sqrt(2.0) - 1.0)
    return np.array([[0.0, 0.0, 0.0], [k * a, 0.0, 0.0], [a, (1.0 - k) * a, 0.0], [a, a, 0.0]])


@pytest.mark.parametrize("make", [lambda: roebel(), lambda: Roebel(TAPE, N=4, ns_per_move=4, nu=2), lambda: T2(Tape(Ohmic(RS), width=4e-3), N=3, nu=2, dz_coarse=2e-3, dz_fine=0.3e-3),
                                  lambda: Helical(Tape(Ohmic(RS), width=3e-3), 3e-3, 20e-3, [3, 3], ns=24, cf=2)], ids=["Roebel 3", "Roebel 4", "T2", "helical"])  # fmt: skip
def test_on_a_straight_path_the_winding_is_the_straight_cable(make):
    """Along z with the width along x the map is the identity but for the shift of the cable's middle onto the path:
    every triangle of every period is the generator's, moved by the period (5e-18 m measured, the sum k * period;
    1e-15 of the period asked), with its region, its tape and its direction. The seam is gone: the nodes at the
    end of a period are the first of the next, every tape is one sheet from the start to the end, and nothing is
    merged."""
    cable = make()
    c, Lp = cable.mesh, cable.period
    for nper in (1, 3):
        w = Winding(Straight((0.0, 0.0, 0.0), (0.0, 0.0, nper * Lp), across=(1.0, 0.0, 0.0)), cable)
        m, rec = w.mesh, w.sheets[0]
        assert rec["periods"] == nper and m.Ne == nper * c.Ne and m.N == nper * c.N - (nper - 1) * len(c.merge) and len(m.merge) == 0
        assert m.n_sheets == cable.tapes and m.n_holes == 0
        shift = np.array([*rec["centre"], 0.0])
        for k in range(nper):
            on = slice(k * c.Ne, (k + 1) * c.Ne)
            np.testing.assert_allclose(m.p[m.t[on]], c.p[c.t] - shift + [0.0, 0.0, k * Lp], rtol=0, atol=1e-15 * Lp)
            np.testing.assert_allclose(w.direction[on], cable.direction, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(w.tape_of_tri[on], cable.info_mesh["tape_of_tri"])
            np.testing.assert_array_equal(np.array(rec["regions"])[m.region[on]], c.region)
        np.testing.assert_allclose(w.s_tri, m.cent[:, 2] / (nper * Lp), rtol=0, atol=1e-14)
        assert w.regions_of_path == [list(range(len(rec["regions"])))] and len(w.laws()) == len(rec["regions"])


def test_strand_lengths_the_period_and_the_transposition_on_a_bend():
    """Three strands: the period is six events of settling, crossover and clearance. A strand passes two crossovers
    and two settling steps per period, each a half cosine wave, so its length is the period and four complete
    elliptic integrals: 1.97 % more than the cable. The mesh's middle lines give it to -8.6e-6 with 64 stations per
    event (-4.6e-4 with 8: second order; 3e-5 asked). On a circular arc of 50 mm radius the strands are as long as
    each other to round-off over one period and over two (3e-16 measured; 1e-13 asked), which is what the
    transposition is for: three tapes stacked there differ by 2 d / radius = 4e-3."""
    cable = roebel(ns=64, nu=2)
    Lp = cable.period
    assert Lp == pytest.approx(6.0 * (LV + LC + GAP), rel=1e-14)
    excess = lambda L, shift: L * (2.0 / np.pi * ellipe(-((0.5 * np.pi * shift / L) ** 2)) - 1.0)
    closed = Lp + 2.0 * excess(LC, W + G) + 2.0 * excess(LV, D)
    assert closed / Lp - 1.0 == pytest.approx(0.0197, abs=1e-4)
    w = Winding(Straight((0.0, 0.0, 0.0), (0.0, 0.0, 2.0 * Lp), across=(1.0, 0.0, 0.0)), cable)
    np.testing.assert_allclose(strand_lengths(w, cable, 2), 2.0 * closed, rtol=3e-5)
    for nper in (1, 2):
        bent = strand_lengths(Winding(Arc(0.05, nper * Lp), cable), cable, 2)
        assert np.ptp(bent) < 1e-13 * bent.mean() and bent.mean() == pytest.approx(nper * closed, rel=1e-4)


def test_a_roebel_cable_between_two_terminals():
    """One period of the cable of three ohmic strands, a terminal over a sixth of it at each end. Insulated strands:
    the terminal voltage is that of three strips in parallel, each fed through the terminals' layers, with the
    resistance per length of a strip that runs askew, (1 + X'^2 + Y'^2) Rs / w: -6.0e-4 with 8 stations per event
    and 4 elements across (+3.1e-4 with 16 and 8; 2e-3 asked. Without the askew part the line model is 1.4 % low,
    so the crossovers' resistance is seen). With a contact between the strands the contacts are the straight
    cable's own, area for area (equal), and the voltage moves by less than 1e-4: the strands are at the same
    potential all along. In a magnet the winding's regions are the cable's."""
    lam, r1 = np.sqrt(RHO / RS), RS / W
    askew = lambda L, shift: 0.5 * (0.5 * np.pi * shift / L) ** 2 * L  # the integral of X'^2 over a half cosine wave
    U = {}
    for contact in (None, 1e-8):
        cable = roebel(contact=contact)
        Lp = cable.period
        T = Lp / 6.0
        w = Winding(Straight((0.0, 0.0, 0.0), (0.0, 0.0, Lp), across=(1.0, 0.0, 0.0), terminal=T), cable, terminals=ENDS)
        m = w.model()
        assert [len(e["triangles"]) for e in m.electrodes] == [3 * 8 * 4 * 2, 3 * 8 * 4 * 2]  # every strand under both terminals: one event of 8 stations
        r = m.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
        U[contact] = r["electrode_potential"]["in"]
        assert abs(balance(r)) < 1e-8
        if contact is None:
            free = (Lp - 2.0 * T) * (1.0 + (2.0 * askew(LC, W + G) + 2.0 * askew(LV, D)) / Lp)
            assert m.contacts == [] and U[None] == pytest.approx(I0 * r1 / 3.0 * (2.0 * lam / np.tanh(T / lam) + free), rel=2e-3)
        else:
            own = cable.model(images=0)
            assert [c["regions"] for c in m.contacts] == [c["regions"] for c in own.contacts] == [(0, 1), (0, 2), (1, 2)]
            np.testing.assert_allclose([c["area"] for c in m.contacts], [c["area"] for c in own.contacts], rtol=1e-12)
            assert Magnet(dict(lead=w)).regions_of == dict(lead=[0, 1, 2])
    assert U[1e-8] == pytest.approx(U[None], rel=1e-4)


def test_cables_on_a_spline_and_what_is_refused():
    """A quarter circle of 30 mm radius as a Bezier spline, the cable's clearance chosen so that one period is the
    spline's length: the terminal voltage is the straight cable's of the same period to +7.0e-6 (1e-4 asked; the
    bend changes the strands' lengths by d / radius at most and by nothing on average), the contacts' areas to
    -1.5e-4 (5e-4 asked), energy balanced (3e-10). Two periods of helical tapes in two layers with a contact
    between the layers run too (balance 3e-11; 1e-8 asked). Refused: a
    path that is not a whole number of periods, a path without a frame, a cable without a period along z, and a
    cross-section."""
    sp_terminal = 7.8e-3
    sp = Spline(quarter(0.03), across=(0.0, 0.0, 1.0), terminal=sp_terminal)
    gap = sp.length / 6.0 - LV - LC
    run = lambda m: m.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([I0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
    cable = Roebel(TAPE, N=3, g=G, d=D, r=RB, Lv=LV, gap=gap, ns_per_move=8, nu=4, contact=1e-8)
    assert cable.period == pytest.approx(sp.length, rel=1e-12)
    bent = Winding(sp, cable, terminals=ENDS).model()
    flat = Winding(Straight((0.0, 0.0, 0.0), (0.0, 0.0, sp.length), across=(1.0, 0.0, 0.0), terminal=sp_terminal), cable, terminals=ENDS).model()
    rb, rf = run(bent), run(flat)
    assert rb["electrode_potential"]["in"] == pytest.approx(rf["electrode_potential"]["in"], rel=1e-4) and abs(balance(rb)) < 1e-8
    np.testing.assert_allclose([c["area"] for c in bent.contacts], [c["area"] for c in flat.contacts], rtol=5e-4)
    hel = Helical(Tape(Ohmic(RS), width=3e-3), 3e-3, 20e-3, [3, 3], ns=24, cf=2, contact=1e-8)
    wh = Winding(Straight((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), across=(1.0, 0.0, 0.0), terminal=5e-3), hel, terminals=ENDS)
    rh = run(wh.model())
    assert wh.sheets[0]["periods"] == 2 and wh.regions_of_path == [[0, 1]] and abs(balance(rh)) < 1e-8 and rh["contact_current"][0] > 0.0
    with pytest.raises(ValueError, match="laid in whole periods and is not stretched"):
        Winding(Straight((0.0, 0.0, 0.0), (1.5 * cable.period, 0.0, 0.0)), cable)
    with pytest.raises(NotImplementedError, match="change places along the cable"):
        Winding(Pancake(14e-3, 5e-3, 2), cable)
    with pytest.raises(NotImplementedError, match="one period along z"):
        Winding(Straight((0.0, 0.0, 0.0), (0.02, 0.0, 0.0)), MeanderPair(Tape(Ohmic(RS), width=4e-3), 0.02, [-1e-3, 1e-3], 1e-3, 0.2e-3, 5e-3, 1e-4, ns=8))
    with pytest.raises(NotImplementedError, match="no single cross-section"):
        Winding(Straight((0.0, 0.0, 0.0), (cable.period, 0.0, 0.0)), cable).cross_section()
