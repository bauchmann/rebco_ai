"""Tapes and round strands in one ``coils.Magnet`` (``docs/dev/COIL_INTERFACE.md`` step 5): the model is the tape
coils', with the coils of round strands as its applied field, every strand a line current. One way: the strands'
current is prescribed."""

import numpy as np
import pytest

from rebco_ai.coils import CableEnvelope, CrossSection, Magnet, NotSupported, Turn
from rebco_ai.coils.coil import LineSources
from rebco_ai.conductors.rutherford import copper_wire
from rebco_ai.conductors.sheet import PowerLaw
from rebco_ai.conductors.tape import Tape
from rebco_ai.em2d import Model2D, Sheet
from rebco_ai.kernels.log2d import Images
from rebco_ai.materials.critical_current import KcConst

W = 4e-3
LAW = PowerLaw(KcConst(100.0 / W), n=25.0)
Y_TAPES = 3e-4 * np.arange(3)


def tapes(current=60.0):
    """Three tapes lying flat from x = 20 to 24 mm, one above the other, and their return at -x: the field of wires
    further out on the x axis is across their faces."""
    env = CableEnvelope(W, 1e-4, 1e-4, 0.0, 0.0)
    return CrossSection.symmetric([Turn(env, 0.02, y, 0.0, 1, 1.0) for y in Y_TAPES], {1: current}, {1: (1, 4)}, {1: Tape(LAW, width=W)}, (-1, 0))


def wires(x, current=1000.0, n=2):
    """A coil of copper wire: turns upright at x and their return at -x."""
    wire = copper_wire("wire", 2e-3, 1e-3)
    return CrossSection.symmetric([Turn(wire.cable, x + 1.5e-3 * k, -1e-3, np.pi / 2, 1, 1.0) for k in range(n)], {1: current}, {1: (1, 1)}, {1: wire}, (-1, 0))


def hand_model(ne, **kw):
    sheets = [Sheet((0.02, y), (0.02 + W, y), LAW, k, ne=ne) for k, y in enumerate(Y_TAPES)]
    return Model2D(sheets, [dict(circuit=0, weight=1.0) for _ in Y_TAPES], images=Images([(1, 1, 1.0), (-1, 1, -1.0)]), **kw)


def test_the_strands_are_the_tapes_applied_field():
    """Against the model by hand whose applied potential is written out here: -mu0 I / (2 pi) ln r of every wire and
    of its return. The same sheets and the same potential up to the order of a sum: 1e-12 on the state of a run."""
    mag = Magnet(dict(insert=tapes(), outsert=wires(0.05)), circuit="separate")
    ramp = lambda t: 1000.0 * min(t, 1.0)
    m = mag.model(ne=8, sources=dict(outsert=ramp))
    assert m.nc == 1 and m.tape_supplies == ["insert"] and len(m.sheets) == 3 and isinstance(m.applied, LineSources)

    xs = 0.05 + 1.5e-3 * np.arange(2)

    def potential(t, x, y):  # each wire's centre: half its width up from y = -1 mm
        A = np.zeros(len(x))
        for sgn in (1.0, -1.0):
            for xw in xs:
                A += -2e-7 * sgn * ramp(t) * np.log(np.hypot(x - sgn * xw, y - 0.0))
        return A

    np.testing.assert_allclose(m.applied(0.7, m.xc, m.yc), potential(0.7, m.xc, m.yc), rtol=1e-12)
    ref = hand_model(8, aext=potential)
    hold = lambda t: np.zeros(1)
    a = m.run(hold, 2.0, breakpoints=[1.0], dt_max=0.1, record=[2.0])[-1]
    b = ref.run(hold, 2.0, breakpoints=[1.0], dt_max=0.1, record=[2.0])[-1]
    assert np.abs(a["x"]).max() > 0.0 and a["Qtr"] > 0.0  # the tapes screen the outsert's field, at no net current
    np.testing.assert_allclose(a["x"], b["x"], rtol=1e-9, atol=1e-12 * np.abs(b["x"]).max())
    np.testing.assert_allclose(a["Qtr"], b["Qtr"], rtol=1e-9)
    # the flux density that Kc(B) sees is the curl of that potential (central differences: 1e-6 at a step of 1e-6 m)
    h, x, y = 1e-6, m.xc, m.yc
    Bx, By = m.applied.B(0.7, x, y)
    np.testing.assert_allclose(Bx, (m.applied(0.7, x, y + h) - m.applied(0.7, x, y - h)) / (2 * h), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(By, -(m.applied(0.7, x + h, y) - m.applied(0.7, x - h, y)) / (2 * h), rtol=1e-6, atol=1e-9)


def test_far_wires_are_a_uniform_field():
    """A wire at 1 m and its return at -1 m give -mu0 I / (pi D) along y at the tapes, uniform to (x / D)^2 = 4e-4
    over the tapes at 2 cm. The loss of a ramp, which goes with the third to fourth power of the field at this
    amplitude, agrees with the model in that uniform field to 3e-3 (measured 1.5e-3, at 16 mT)."""
    D, I = 1.0, 4.0e4
    mag = Magnet(dict(insert=tapes(), far=wires(D, current=I, n=1)), circuit="separate")
    ramp = lambda t: min(t, 1.0)
    m = mag.model(ne=12, sources=dict(far=lambda t: I * ramp(t)))
    ref = hand_model(12)
    ref.Bext = lambda t: (0.0, -4e-7 * I * ramp(t) / D)
    hold = lambda t: np.zeros(1)
    a = m.run(hold, 1.0, dt_max=0.05, record=[1.0])[-1]
    b = ref.run(hold, 1.0, dt_max=0.05, record=[1.0])[-1]
    assert b["Qtr"] > 0.0
    np.testing.assert_allclose(a["Qtr"], b["Qtr"], rtol=3e-3)


def test_the_default_source_is_the_input_current_and_what_is_refused():
    mag = Magnet(dict(insert=tapes(), outsert=wires(0.05)), circuit="separate")
    m = mag.model(ne=4)
    np.testing.assert_allclose(m.applied.at(0.0).sum(), 0.0, atol=1e-12)  # the wires and their returns
    np.testing.assert_allclose(np.abs(m.applied.at(5.0)).sum(), 4 * 1000.0)
    np.testing.assert_allclose(mag.currents(0.5, of=m.tape_supplies)(0.0), [30.0])
    scaled = Magnet(dict(insert=tapes(), outsert=wires(0.05)), circuit="separate").scale_current(dict(outsert=0.5)).model(ne=4)
    np.testing.assert_allclose(np.abs(scaled.applied.at(0.0)).sum(), 2 * 1000.0)
    with pytest.raises(NotSupported, match="in series on one supply"):
        Magnet(dict(insert=tapes(), outsert=wires(0.05))).model(ne=4)
    with pytest.raises(ValueError, match="no supplies of strands"):
        mag.model(ne=4, sources=dict(insert=lambda t: 0.0))
    with pytest.raises(NotSupported, match="one Newton system of both"):
        mag.dynamics(lambda t: 1.0)
    with pytest.raises(ValueError, match="no iron=, aext=, length="):
        mag.model(ne=4, length=1.0)


def test_the_yoke_sees_the_strands():
    """With a yoke the strands' potential reaches the iron (``Model2D._iron_applied``): at no tape current the iron's
    reaction at the origin is that of the static magnet with only the outsert powered, whose sources are the wires
    as sheets of uniform current, to 1e-6 (a wire as a line against a wire as a 2 mm sheet, 30 mm from the iron:
    measured equal to nine digits)."""
    from rebco_ai.em2d.iron import BHCurve, sector_mesh

    mesh = sector_mesh(0.08, 0.12, np.pi, nr=4, nt=24, theta0=-0.5 * np.pi, cut=False, hold="ab")
    mag = Magnet(dict(insert=tapes(), outsert=wires(0.05)), mesh, BHCurve.linear(800.0), circuit="separate").scale_current(dict(insert=0.0))
    m = mag.model(ne=4)
    st = m.iron_state(np.zeros(m.N), 0.0)
    at = np.array([[0.0, 0.0]])
    b = np.array(m.iron.B_points(st, at[:, 0].copy(), at[:, 1].copy()))
    ref = np.array(mag.reaction(at))
    assert np.abs(ref).max() > 0.0
    np.testing.assert_allclose(b, ref, rtol=1e-6, atol=1e-12)
