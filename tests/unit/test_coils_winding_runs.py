"""What ``coils.Magnet3D`` and a ``Stack`` along a winding's path were built to do and had not been run through
(0.122.46 listed it as not verified): a magnet with a mirror image and with the compressed operator against the
plain model, the heat model of a wound stack and of a magnet in a coupled run with its book, and a stack along a
racetrack with its contacts in a run. Nothing was found wrong; these are the runs."""

import numpy as np
import pytest

from rebco_ai.coils import Magnet, Pancake, Racetrack, Winding
from rebco_ai.conductors.sheet import Ohmic
from rebco_ai.conductors.tape import Tape
from rebco_ai.conductors.tape_cables import Stack
from rebco_ai.linalg.hmat_point import mirror_images
from rebco_ai.materials import thermal

H, RS, RHO = 4e-3, 1e-5, 1e-8
ENDS = [dict(name="in", end="outer", rho=RHO), dict(name="out", end="inner", rho=RHO, ground=True)]


@pytest.mark.parametrize("contact", [None, RHO])
def test_a_magnet_with_a_mirror_image_and_compressed_is_the_plain_magnet(contact):
    """Two equal pancakes 2 mm apart about the plane z = 0, in series, ramped to 10 A: both meshed, against one of
    them with its image (s = -1: the stream function is odd, the currents in the plane the same in both), and each
    of the two with the compressed operator. The terminal's potential agrees to 2e-7 (image) and 5e-8
    (compressed), the loss in the sheets and in the contacts of the half is half the whole's to 3e-6; asserted
    2e-5 (the far-field rule runs over other pairs, and the compressed operator's tolerance is 1e-6)."""
    coil = lambda z0: Winding(Pancake(14e-3, 0.3e-3, 3, z0=z0), Ohmic(RS), height=H, n_along=16, n_across=3, terminals=ENDS, contact=contact)
    full, half = Magnet([coil(1e-3), coil(-5e-3)]), Magnet(coil(1e-3), images=mirror_images("z", signs=[-1.0]))
    cur = lambda t: 10.0 * min(t / 2e-3, 1.0)

    def run(mag, **kw):
        m = mag.model(**kw)
        r = m.run(None, 4e-3, breakpoints=[2e-3], record=[4e-3], dt_max=2e-4, electrode_currents=mag.currents(cur), scheme="euler")[-1]
        return m, next(iter(r["electrode_potential"].values())), r["Q"], r["Qc"], r["W"]

    mf, Vf, Qf, Qcf, Wf = run(full)
    mh, Vh, Qh, Qch, Wh = run(half)
    assert mh.images.n == 2 and mh.N == mf.N // 2 and (len(mh.contacts) == 1) == (contact is not None)
    assert Vh == pytest.approx(Vf, rel=2e-5)
    assert (Qh, Qch, Wh) == pytest.approx((0.5 * Qf, 0.5 * Qcf, 0.5 * Wf), rel=2e-5)
    for mag, ref in ((full, (Vf, Qf, Qcf, Wf)), (half, (Vh, Qh, Qch, Wh))):
        mc, *got = run(mag, compress={})
        assert mc.compressed and got == pytest.approx(ref, rel=2e-5)


def _layered_tape():
    return Tape(Ohmic(RS), layup=thermal.Layup([(10e-6, thermal.Copper(50.0)), (50e-6, thermal.Hastelloy())]), width=H)


def test_the_heat_of_a_wound_stack_and_of_a_magnet_in_a_coupled_run():
    """A pancake of a two-tape stack with both contacts, and a magnet of it with a pancake of one tape, ramped to
    50 A in 2 ms and held to 20 ms with the heat model beside (``Winding.heat``, ``Magnet3D.heat``).
    The book: what the heat model was given plus what it could not place (the terminals' halves of their contact
    layers' loss; no heat node was named for them) is the loss in the sheets and in all contacts, and what it was
    given is stored (no cooling). Both to rounding (measured 1e-15 and 1e-12; asserted 1e-10 and 1e-9, the
    tolerance of the heat model's Newton iteration). With the layers between the tapes and between the turns the
    temperatures lie closer together (20.17 to 20.25 K against 20.05 to 20.57 K)."""
    tape, steel = _layered_tape(), (20e-6, thermal.SS316())
    cur = lambda t: 50.0 * min(t / 2e-3, 1.0)
    stack = lambda z0=0.0: Winding(Pancake(14e-3, 0.5e-3, 2, z0=z0), Stack(tape, 2, 0.1e-3, contact=RHO), contact=RHO, n_along=12, n_across=2, terminals=ENDS)

    def book(m, th, currents):
        r = m.run(None, 20e-3, breakpoints=[2e-3], record=[20e-3], dt_max=2e-3, electrode_currents=currents, thermal=th, scheme="euler")[-1]
        e = th.energy
        assert e["source"] + e["unheated"] == pytest.approx(r["Q"] + r["Qc"], rel=1e-10)
        assert e["stored"] == pytest.approx(e["source"], rel=1e-9) and e["unheated"] > 0.0 and e["robin"] == 0.0
        assert e["unheated"] < 0.5 * r["Qc"] + 1e-12 * r["Qc"]  # at most the half of the contacts' loss that is the terminals' side
        return r["temperature"]

    w = stack()
    spread = {}
    for layers in (True, False):
        m = w.model()
        T = book(m, w.heat(m, 20.0, **(dict(between=steel, inside=steel) if layers else {})), lambda t: np.array([cur(t)]))
        spread[layers] = float(T.max() - T.min())
        assert T.min() > 20.0
    assert spread[True] < 0.3 * spread[False]
    one = Winding(Pancake(14e-3, 0.5e-3, 2), tape, contact=RHO, n_along=12, n_across=2, terminals=ENDS)
    mag = Magnet(dict(lower=one, upper=stack(6e-3)))
    m = mag.model()
    th = mag.heat(m, 20.0, between=steel, inside=steel)
    assert [f.name for f in th.heat.ifaces] == ["lower: path 0 turn to turn", "upper: path 0 contact 0 in the cable", "upper: path 0 turn to turn"]
    T = book(m, th, mag.currents(cur))
    assert T.shape == (m.mesh.Ne,) and T.min() > 20.0


def test_a_stack_along_a_racetrack_with_its_contacts():
    """Three turns of a racetrack, two and three tapes 0.1 mm apart. The contact faces: between two tapes of a turn
    the whole length of the line between them, between a turn and the next the length of two turns on the line half
    a pitch outside the first; against sum over the turns of 2 straight + 2 pi rho, to 0.5 % (measured +0.1 to
    +0.2 %: the mesh's stations creep along the straights). Then the run, 10 A held:
    - two insulated tapes under one pair of terminals have half the resistance of one (measured to 5e-6; 1e-3);
    - their currents in the free middle turn add up to the current (1e-9) and the inner, shorter tape carries
      more, by less than the ratio of the two lengths (measured 1.0033 of 1.0049: the terminals' layers are the
      same for both);
    - with the cable's contact the tapes share the terminals' layers, and the ratio comes to that of the lengths
      (measured 1.0046)."""
    R_IN, LS, PITCH, D, turns = 10e-3, 30e-3, 0.5e-3, 0.1e-3, 3
    tape = Tape(Ohmic(RS), width=H)
    line = lambda q0, q1, off: sum(2 * LS + 2 * np.pi * (R_IN + 0.5 * PITCH + off + PITCH * (k + 0.5)) for k in range(q0, q1))
    for ccw in (True, False):
        for N in (2, 3):
            w = Winding(Racetrack(R_IN, LS, PITCH, turns, ccw=ccw), Stack(tape, N, D, contact=4 * RHO), contact=RHO, n_along=(12, 6), n_across=2, terminals=ENDS)
            con = w.model().contacts
            assert [k for k, _, _ in w._contacts()] == ["cable"] * (N - 1) + ["turn"]
            for j in range(N - 1):
                assert set(con[j]["regions"]) == {j, j + 1} and con[j]["area"] == pytest.approx(H * line(0, turns, (j + 0.5 - 0.5 * (N - 1)) * D), rel=5e-3)
            assert set(con[-1]["regions"]) == {0, N - 1} and con[-1]["area"] == pytest.approx(H * line(0, turns - 1, 0.5 * PITCH), rel=5e-3)
            assert all(set(w.tape_of_tri[el["sheet_triangles"]]) == set(range(N)) for el in w.electrodes())

    def run(conductor):
        w = Winding(Racetrack(R_IN, LS, PITCH, turns), conductor, n_along=(12, 6), n_across=2, terminals=ENDS)
        m = w.model()
        r = m.run(None, 0.05, breakpoints=[5e-3], record=[0.05], dt_max=5e-3, electrode_currents=lambda t: np.array([10.0 * min(t / 5e-3, 1.0)]), scheme="euler")[-1]
        free = np.abs(w.s_tri - 1.5) < 0.3  # the middle turn, clear of both terminals
        cur = [float(np.average(r["K"][free & (w.tape_of_tri == j)], weights=m.mesh.area[free & (w.tape_of_tri == j)]) * H) for j in sorted(set(w.tape_of_tri))]
        return r["electrode_potential"]["in"] / 10.0, cur

    R1, I1 = run(tape)
    assert I1[0] == pytest.approx(10.0, rel=1e-9)  # the measure of a tape's current: its mean sheet current times its height
    lengths = (2 * LS + 2 * np.pi * (R_IN + 2.0 * PITCH + 0.5 * D)) / (2 * LS + 2 * np.pi * (R_IN + 2.0 * PITCH - 0.5 * D))  # of the middle turn, outer over inner tape
    R2, I2 = run(Stack(tape, 2, D))
    assert R2 == pytest.approx(0.5 * R1, rel=1e-3) and sum(I2) == pytest.approx(10.0, rel=1e-9)
    assert 1.001 < I2[0] / I2[1] < lengths
    R3, I3 = run(Stack(tape, 2, D, contact=RHO))
    assert R3 == pytest.approx(0.5 * R1, rel=1e-3) and I3[0] / I3[1] == pytest.approx(lengths, rel=1e-3) and I3[0] / I3[1] > I2[0] / I2[1]
