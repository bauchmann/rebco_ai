"""3D iron beside sheets with electrodes and contacts (``Model3D(iron=, contacts=, electrodes=)``, 0.122.51), in the
two combinations that 0.122.51 built and did not run: with a mirror image (``Model3D(images=)`` and
``Iron3D(images=)``), and with a network on the electrodes (``Model3D.run(network=)``).

References: the half with its mirror image against the whole arrangement written out; a run on a network against
the run at that network's current, prescribed; the same strip fed through a terminal; the energy balance."""

import warnings

import numpy as np
import pytest

from rebco_ai.circuits import Diagonal, Network, R, V
from rebco_ai.circuits import Winding as Branch
from rebco_ai.coils import Magnet, Pancake, Winding
from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import Model3D, join_meshes, rect_mesh
from rebco_ai.em3d.iron import Iron3D
from rebco_ai.em3d.volume import box_tets
from rebco_ai.linalg.hmat_point import mirror_images
from rebco_ai.materials.bh import BHCurve
from rebco_ai.materials.critical_current import KcKim

_B, _H = np.array([0.0, 0.6, 1.2, 1.5, 1.7, 1.9, 2.05, 2.2]), np.array([0.0, 100, 300, 1000, 3000, 1e4, 3e4, 1e5])
STEEL = BHCurve(_B, _H, source="made up for the test: a saturating curve")
# the same curve at a hundredth of its fields: a block beside a strip at 72 A stays below 0.05 T, which is the linear
# part of STEEL and past the knee of this one
SOFT = BHCurve(_B / 100.0, _H / 100.0, source="made up for the test: saturates at 0.02 T")
L, RS = 24e-3, 1e-5
XE = np.linspace(1e-3, 5e-3, 5)  # a strip of 4 mm, 1 mm from the mirror plane x = 0
HALF_BLOCK = (np.linspace(0.0, 6e-3, 4), np.linspace(6e-3, 18e-3, 7), np.linspace(1e-3, 5e-3, 3))  # the part x > 0 of a block 1 mm above the strips


def written_out(p, t, images):
    """The whole body from its part: a copy per image, coinciding nodes merged."""
    P = np.vstack([p @ np.asarray(Rm).T + tt for Rm, tt, _ in images])
    _, first, inv = np.unique(np.round(P / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return P[first], np.asarray(inv).ravel()[np.vstack([t + k * len(p) for k in range(len(images))])]


def ends(side, tag=""):
    """Electrodes on the two ends of the strips on one side of the plane x = 0: the current in at y = 0, out at y = L."""
    return [dict(name="in" + tag, sheet_nodes=lambda q: (q[:, 1] < 1e-9) & (side * q[:, 0] > 0)),
            dict(name="out" + tag, sheet_nodes=lambda q: (q[:, 1] > L - 1e-9) & (side * q[:, 0] > 0), ground=True)]  # fmt: skip


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_lap_joint_under_a_block_with_a_mirror(sign):
    """Two ohmic strips that overlap by 4 mm, 0.1 mm apart, joined by a contact of 1e-8 ohm m^2 and fed through
    electrodes at their far ends, under an iron block; the same again on the other side of the plane x = 0, with
    the block across the plane. The current is ramped to 72 A in 50 ms and held. One joint and half the block with
    the mirror image against both joints and the whole block. The image sign +1 is the second joint with the
    current reversed (a go-and-return pair; the iron's potential is even), -1 with the same current (the potential
    is held at zero on the plane). The block is driven past its knee (0.015 and 0.032 T in a steel that saturates
    at 0.02 T) and adds 22 % and 19 % to the inductive voltage of the ramp.

    Half against whole, measured: the inductive voltage 6e-11 and 2.3e-10, the sheet loss, the contact loss, the
    energy and the work of the iron's field 4e-11 at most. Asserted 1e-6: both models iterate sheets and iron to
    1e-4 of the iron's flux, and a pass more in one of them on another machine is allowed for. Held, the voltage
    is the joint's resistance with the block and without (5e-9; asserted 1e-7)."""
    lap = lambda xe: [rect_mesh(xe, np.linspace(0.0, 14e-3, 15)), rect_mesh(xe, np.linspace(10e-3, L, 15), transform=lambda q: q + np.array([0.0, 0.0, 0.1e-3]))]
    images = mirror_images("x", signs=[sign])
    p, t = box_tets(*HALF_BLOCK)
    cur = lambda tt: 72.0 * min(tt / 0.05, 1.0)
    kw = dict(breakpoints=[0.05], record=[0.05, 0.1], dt_max=0.01)
    one = lambda iron: Model3D(join_meshes(lap(XE), regions="part"), {k: Ohmic(RS) for k in range(2)}, images=images, contacts=[(0, 1, 1e-8)], electrodes=ends(1), iron=iron)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = one(Iron3D(p, t, SOFT, images=images))
        rh = half.run(None, 0.1, electrode_currents=lambda tt: np.array([cur(tt)]), **kw)
        air = one(None).run(None, 0.1, electrode_currents=lambda tt: np.array([cur(tt)]), **kw)
        whole = Model3D(join_meshes(lap(XE) + lap(-XE[::-1]), regions="part"), {k: Ohmic(RS) for k in range(4)}, contacts=[(0, 1, 1e-8), (2, 3, 1e-8)],
                        electrodes=ends(1) + ends(-1, "2"), iron=Iron3D(*written_out(p, t, images), SOFT))  # fmt: skip
        rf = whole.run(None, 0.1, electrode_currents=lambda tt: np.array([cur(tt), -sign * cur(tt)]), **kw)
    assert half.npsi > 0 and len(half.contacts) == 1 and (len(half.iron.held) > 0) == (sign < 0)
    assert rh[0]["contact_net_current"][0] == pytest.approx(72.0, rel=1e-9)  # all of the current crosses the joint
    assert np.linalg.norm(half.iron.B_iron(rh[0]["iron"]), axis=1).max() > 0.012  # past the knee of SOFT
    Vres = rh[1]["electrode_potential"]["in"]  # held: the joint's resistance alone
    assert air[1]["electrode_potential"]["in"] == pytest.approx(Vres, rel=1e-7) and rf[1]["electrode_potential"]["in"] == pytest.approx(Vres, rel=1e-7)
    ind = lambda r: r["electrode_potential"]["in"] - Vres
    assert ind(rh[0]) > 1.15 * ind(air[0]) > 0.0  # the block's share of the ramp's voltage
    assert ind(rh[0]) == pytest.approx(ind(rf[0]), rel=1e-6)
    assert rf[0]["electrode_potential"]["in2"] == pytest.approx(-sign * rf[0]["electrode_potential"]["in"], rel=1e-9)
    for a, b in zip(rh, rf, strict=True):  # the half model's books are those of its half
        for q in ("Qtr", "Qctr", "W", "Wirontr"):
            assert 2.0 * a[q] == pytest.approx(b[q], rel=1e-6), q


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_superconducting_strips_fed_through_electrodes_with_a_mirror(sign):
    """A superconducting strip with Kc(B) (100 A at zero field, n = 25) fed through electrodes at its ends and
    ramped to 60 A in 50 ms, under half an iron block, with its mirror image; against two strips under the block.
    The field of the strips and of the iron is in Kc (0.81 to 0.97 of its value at zero field), so the iron's
    field at the triangles has to have the image's symmetry too. The block (linear here: 0.017 and 0.034 T)
    raises the voltage at the end of the ramp by 20 % with the image of the other sign (+1: go and return) and by
    34 % with the same current (-1), and the loss by factors 1.56 and 2.96.

    Half against whole, measured: the voltage 9e-9, the loss 4e-7 at most, the energy 6e-9, the
    work of the iron's field 4e-8, Kc 1.2e-6 of its largest value. Asserted 1e-5: the two models are solved
    separately, their Newton iterations stop at a tolerance (Kc to 1e-4 within a step) and the iron's at 1e-4 of
    its flux. No step was rejected."""
    law = lambda: PowerLaw(KcKim(1.25e10, 0.05), n=25.0)  # Kc = 2.5e4 A/m at zero field: 100 A in 4 mm
    xe, ye = np.linspace(1e-3, 5e-3, 7), np.linspace(0.0, L, 13)
    images = mirror_images("x", signs=[sign])
    p, t = box_tets(HALF_BLOCK[0], np.linspace(6e-3, 18e-3, 5), HALF_BLOCK[2])
    cur = lambda tt: 60.0 * min(tt / 0.05, 1.0)
    kw = dict(breakpoints=[0.05], record=[0.05, 0.06], dt_max=0.01)
    one = lambda iron: Model3D(rect_mesh(xe, ye), law(), images=images, electrodes=ends(1), iron=iron)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        half = one(Iron3D(p, t, STEEL, images=images))
        rh = half.run(None, 0.06, electrode_currents=lambda tt: np.array([cur(tt)]), **kw)
        air = one(None).run(None, 0.06, electrode_currents=lambda tt: np.array([cur(tt)]), **kw)
        whole = Model3D(join_meshes([rect_mesh(xe, ye), rect_mesh(-xe[::-1], ye)], regions=[0, 0]), law(), electrodes=ends(1) + ends(-1, "2"), iron=Iron3D(*written_out(p, t, images), STEEL))
        rf = whole.run(None, 0.06, electrode_currents=lambda tt: np.array([cur(tt), -sign * cur(tt)]), **kw)
    v = lambda r, name="in": r["electrode_potential"][name]
    assert half.nrej == whole.nrej == 0 and half.self_field
    assert v(rh[0]) > 1.15 * v(air[0]) > 0.0 and rh[1]["Qtr"] > 1.4 * air[1]["Qtr"] > 0.0  # the block matters
    assert rh[0]["kc"].min() < 0.9 * 2.5e4  # and so does the field in Kc
    assert v(rh[0]) == pytest.approx(v(rf[0]), rel=1e-5) and v(rf[0], "in2") == pytest.approx(-sign * v(rf[0]), rel=1e-5)
    assert np.abs(rh[0]["kc"] - rf[0]["kc"][: len(rh[0]["kc"])]).max() < 1e-5 * 2.5e4
    for a, b in zip(rh, rf, strict=True):
        for q in ("Qtr", "W", "Wirontr"):
            assert 2.0 * a[q] == pytest.approx(b[q], rel=1e-5), q


H, PITCH, RHO = 4e-3, 0.3e-3, 1e-8
TERMINALS = [dict(name="in", end="outer", rho=RHO), dict(name="out", end="inner", rho=RHO, ground=True)]
HALF_CORE = (np.linspace(-8e-3, 8e-3, 5), np.linspace(-8e-3, 8e-3, 5), np.linspace(0.0, 6e-3, 4))  # the part z > 0 of a core in the bore


def pancake(z0, **kw):
    """Two turns of 14 mm inner radius and 4 mm height, the lower edge at z0, with a terminal on each end."""
    return Winding(Pancake(14e-3, PITCH, 2, z0=z0), Ohmic(RS), height=H, n_along=12, n_across=2, terminals=TERMINALS, **kw)


@pytest.mark.parametrize("contact, sign, gain", [(None, -1.0, 1.05), (None, 1.0, 1.004), (RHO, -1.0, 1.002)])
def test_a_pancake_with_terminals_and_its_mirror_image_round_a_core(contact, sign, gain):
    """``coils.Magnet(winding, iron=, images=)``: a pancake of two ohmic turns from z = 2 to 6 mm with terminals
    over its end turns (electrodes behind a contact layer), with and without a turn-to-turn contact, and the upper
    half of a core of mu_r = 500 in its bore, mirrored in z = 0; against the magnet of two pancakes round the
    whole core. The image sign -1 is the second pancake with the same current (a solenoid; the core then raises
    the terminal voltage halfway up a ramp of 1 ms by 6.2 %, with the turns in contact by 0.4 %), +1 with the
    current reversed (0.6 %).

    Half against whole, measured: the terminal voltage 7e-8, 4e-10 and 7e-9 in the three cases, the sheet loss,
    the contact loss, the energy and the work of the iron's field 9e-7 at most. Asserted 1e-6 and 1e-5 (the
    iteration of sheets and iron stops at 1e-4 of the iron's flux)."""
    images = mirror_images("z", signs=[sign])
    p, t = box_tets(*HALF_CORE)
    bh = BHCurve.linear(500.0)
    cur = lambda tt: 10.0 * min(tt / 1e-3, 1.0)
    kw = dict(record=[0.5e-3], dt_max=1e-4, scheme="euler")
    one = lambda iron: Magnet(pancake(2e-3, contact=contact), iron=iron, images=images).model()
    half = one(Iron3D(p, t, bh, images=images))
    rh = half.run(None, 0.5e-3, electrode_currents=lambda tt: np.array([cur(tt)]), **kw)[-1]
    air = one(None).run(None, 0.5e-3, electrode_currents=lambda tt: np.array([cur(tt)]), **kw)[-1]
    whole = Magnet(dict(upper=pancake(2e-3, contact=contact), lower=pancake(-6e-3, contact=contact)), iron=Iron3D(*written_out(p, t, images), bh), circuit="separate").model()
    rf = whole.run(None, 0.5e-3, electrode_currents=lambda tt: np.array([cur(tt), -sign * cur(tt)]), **kw)[-1]
    assert half.npsi > 0 and len(half.contacts) == (contact is not None) and rh["iron"].converged
    vh, v = rh["electrode_potential"]["coil: in"], rf["electrode_potential"]
    assert vh > gain * air["electrode_potential"]["coil: in"] > 0.0
    assert vh == pytest.approx(v["upper: in"], rel=1e-6) and v["lower: in"] == pytest.approx(-sign * v["upper: in"], rel=1e-9)
    for q in ("Q", "Qc", "W", "Wiron"):
        assert 2.0 * rh[q] == pytest.approx(rf[q], rel=1e-5), q


def test_a_strip_under_a_block_on_a_voltage_source():
    """An ohmic strip of 40 mm between two electrodes, an iron block 1 mm above its middle, on a voltage source
    behind a resistor (``run(network=)``): twelve implicit-Euler steps of 10 us, in which the current rises to
    44 A of the 72 A it will settle at and the block reaches the knee of its curve (0.012 T in a steel that
    saturates at 0.02 T). The block slows the charge: 19.4 A after four steps against 24.1 A without it.

    - The network's row V + R I = V0 holds at every step (1.6e-16 of V0; asserted 1e-12).
    - The same model at the network run's current, prescribed (``electrode_currents=``, the step without a
      network): its electrode potential is the network run's circuit voltage to 4.6e-5 of the largest, the state to
      6e-7. Asserted 5e-4 and 1e-5: the two runs iterate sheets and iron separately, to 1e-4 of the iron's flux.
    - The energy balance of implicit Euler, Wnet + Wiron = Q + W + Dnum: 2.2e-5 of Wnet (without iron it is exact;
      the rest is the iron iteration's tolerance). Asserted 2e-4. The work of the iron's field is -0.34 W.
    - The same strip fed through a terminal (its current closed, the iron entering as a flux) on the same network:
      the current is 0.23 % lower after the first step and 0.14 % after the last. The two feeds differ by how the
      iron's part of the voltage is taken (KNOWN_ISSUES 0.122.51: 1.1 % of the iron's part on this block). Asserted
      5e-3."""
    Wd, Ls = 4e-3, 40e-3
    Rstrip, Rext = RS * Ls / Wd, 2e-4
    V0, T, n = 72.0 * (Rext + Rstrip), 1.2e-4, 12
    el = [dict(name="in", sheet_nodes=lambda q: q[:, 1] < 1e-9), dict(name="out", sheet_nodes=lambda q: q[:, 1] > Ls - 1e-9, ground=True)]
    fe = lambda: Iron3D(*box_tets(np.linspace(-4e-3, 8e-3, 7), np.linspace(8e-3, 32e-3, 9), np.linspace(1e-3, 7e-3, 4)), SOFT)
    fed = lambda iron: Model3D(rect_mesh(np.linspace(0, Wd, 5), np.linspace(0, Ls, 41)), Ohmic(RS), electrodes=el, iron=iron)
    kw = dict(dt_max=T / n, record_all=True, scheme="euler", dt_corner=False)
    on = lambda m: m.run(None, T, network=Diagonal({0: (1.0, Rext, -V0)}, m.nc), **kw)
    m = fed(fe())
    out, air = on(m), on(fed(None))
    assert len(out) == n + 1 and m.nrej == 0 and m.circuit_names == ["in"]
    ts, cur = np.array([r["t"] for r in out]), np.array([r["circuit_current"][0] for r in out])
    assert np.all(np.diff(cur) > 0.0) and cur[4] < 0.85 * air[4]["circuit_current"][0] and cur[-1] < 0.9 * air[-1]["circuit_current"][0]
    assert np.linalg.norm(m.iron.B_iron(out[-1]["iron"]), axis=1).max() > 0.012
    for r in out[1:]:
        assert r["circuit_voltage"][0] + Rext * r["circuit_current"][0] - V0 == pytest.approx(0.0, abs=1e-12 * V0)
        assert r["circuit_voltage"][0] == pytest.approx(r["electrode_potential"]["in"], rel=1e-12)
    again = fed(fe()).run(None, T, electrode_currents=lambda tt: np.array([np.interp(tt, ts, cur)]), **kw)
    vmax = max(abs(r["circuit_voltage"][0]) for r in out)
    assert max(abs(a["electrode_potential"]["in"] - b["circuit_voltage"][0]) for a, b in zip(again, out, strict=True)) < 5e-4 * vmax
    assert np.abs(again[-1]["x"] - out[-1]["x"]).max() < 1e-5 * np.abs(out[-1]["x"]).max()
    r = out[-1]
    assert r["Wnet"] + r["Wiron"] == pytest.approx(r["Q"] + r["W"] + r["Dnum"], rel=2e-4) and r["Wiron"] < -0.25 * r["W"]
    term = on(Model3D(rect_mesh(np.linspace(0, Wd, 5), np.linspace(0, Ls, 41), open_ends=True), Ohmic(RS), iron=fe()))
    np.testing.assert_allclose([q["circuit_current"][0] for q in term[1:]], cur[1:], rtol=5e-3)


def test_a_pancake_its_image_and_a_core_on_a_network_are_two_pancakes_in_series():
    """Everything at once: a pancake with terminals, its mirror image in z = 0 and half a core of mu_r = 500, on a
    network (``Magnet(..., iron=, images=, circuit=Network)``, ``magnet.network(model, mult=2)``), against two
    pancakes round the whole core in series on a source of 1 mV behind 1 mohm. In 3D the network of a model with
    an image is the network of ONE copy: ``mult`` multiplies the books of the network's elements and nothing in
    its equations, so the half model takes half the source and half the lead (with the whole source and lead on
    the half model the current came out 21 % off the series circuit's).

    Twenty implicit-Euler steps of 10 us, measured: the current 9.5e-8 of its last value at every step; twice the
    half model's books against the whole model's: Wnet 8e-9, sheet loss 5e-8, terminal layers 6e-8, energy 6e-7,
    work of the iron's field 1.1e-6. Asserted 1e-6 and 1e-5 (the iron iteration's tolerance). The balance
    Wnet + Wiron = Q + Qc + W + Dnum closes to 1.7e-6 of Wnet in both (asserted 1e-4). The core slows the
    charge by 2.3 % at the fifth step. In the whole model the two coils carry one current (5e-16)."""
    images = mirror_images("z", signs=[-1.0])
    p, t = box_tets(*HALF_CORE)
    bh = BHCurve.linear(500.0)
    V0, Rext, T, n = 1e-3, 1e-3, 2e-4, 20
    kw = dict(record_all=True, dt_max=T / n, scheme="euler", dt_corner=False)
    per_copy = Network([Branch("coil", "a", "0"), R("lead", "a", "s", 0.5 * Rext), V("source", "s", "0", 0.5 * V0)])

    def half_run(iron):
        mag = Magnet(dict(coil=pancake(2e-3)), iron=iron, images=images, circuit=per_copy)
        m = mag.model()
        return m.run(None, T, network=mag.network(m, mult=2), **kw)

    oh, air = half_run(Iron3D(p, t, bh, images=images)), half_run(None)
    series = Network([Branch("upper", "a", "b"), Branch("lower", "b", "0"), R("lead", "a", "s", Rext), V("source", "s", "0", V0)])
    mag = Magnet(dict(upper=pancake(2e-3), lower=pancake(-6e-3)), iron=Iron3D(*written_out(p, t, images), bh), circuit=series)
    mf = mag.model()
    of = mf.run(None, T, network=mag.network(mf), **kw)
    Ih, If, Ia = (np.array([r["circuit_current"] for r in o]) for o in (oh, of, air))
    assert 0.0 < Ih[5, 0] < 0.99 * Ia[5, 0] and np.all(np.diff(Ih[:, 0]) > 0.0)  # the core slows the charge
    assert np.abs(If[:, 0] - If[:, 1]).max() < 1e-12 * If[-1, 0]  # in series
    assert np.abs(Ih[:, 0] - If[:, 0]).max() < 1e-6 * If[-1, 0]
    a, b = oh[-1], of[-1]
    for q in ("Wnet", "Q", "Qc", "W", "Wiron"):  # the half model's books are those of its half
        assert 2.0 * a[q] == pytest.approx(b[q], rel=1e-5), q
    for r in (a, b):
        assert r["Wnet"] + r["Wiron"] == pytest.approx(r["Q"] + r["Qc"] + r["W"] + r["Dnum"], rel=1e-4)
