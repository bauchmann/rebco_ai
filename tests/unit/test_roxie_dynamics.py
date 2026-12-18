"""A ROXIE input's coil as coupled strands (``RoxieCoil.dynamics``, ``RoxieMagnet.dynamics``): symmetry, and the yoke in
the loop (``em2d.strands.IronCoupling``) on the invented magnet of ``test_roxie_iron``."""

import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("roxieapi")
from rebco_ai.roxie import read_coil
from rebco_ai.roxie.read import _dynamics, _symmetric_part

DATA = Path(__file__).parent / "data" / "roxie"
KW = dict(tau=0.01, twist_pitch=0.1, Rc=50e-6, Ra=10e-6)


def ramp(t):
    return min(t, 1.0)


@pytest.fixture(scope="module")
def coil():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_coil(DATA / "yoke.data", DATA / "invented.cadata", jc_data="raw")


def test_a_quadrant_with_images_is_the_whole_coil(coil):
    """2112 strands against 528 and their images, in a ramp, 10 steps. Interfilament loss: equal (1e-5 asked, 4e-7
    measured: the dense solves). Interstrand loss: 0.5 % apart, 1 % asked, and that is physics, not error: the mirror
    image of a cable is twisted the other way, and a real coil's cables are all twisted the same way. With the twist's
    handedness averaged out of T the two agree to rounding (checked when this was written)."""
    ts = np.linspace(0, 1, 11)
    quad, im = _symmetric_part(coil)
    assert 4 * len(quad) == len(coil.turns)
    for reduced, tol in ((True, 0.01), (False, 0.01)):
        a = coil.dynamics(ramp, reduced=reduced, **KW).run(ts)[-1]
        b = _dynamics(coil, quad, im, ramp, reduced=reduced, **KW).run(ts)[-1]
        assert abs(4 * b["P_if"].sum() / a["P_if"].sum() - 1) < 1e-5
        assert abs(4 * b["P_is"].sum() / a["P_is"].sum() - 1) < tol
        assert a["P_is"].sum() > 0.5 * a["P_if"].sum()  # both matter in this case


def test_the_yoke_in_the_loop(coil):
    """Without coupling currents the stepped state is the static magnet's (the same iron solve: rounding). With them, the
    yoke's linearised answer to a change of the strands' moments and currents against a centred difference of its
    nonlinear solve, the change 1 % of the state: 1e-2 asked (4e-4 measured; the factorisation is the last Newton
    iteration's, not the converged state's)."""
    pytest.importorskip("gmsh")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = coil.with_iron(DATA / "yoke.iron", DATA / "yoke.bhdata", h=6e-3, per_element=4, half_circles="in")
    sd = m.dynamics(ramp, rtol=1e-9)
    st = sd.run([0.0, 1.0])[-1]
    B = m.reaction(sd.ops.xy)
    ref = np.c_[B[0], B[1]] + sd.ops.B_of_i(sd.currents0)
    assert np.abs(st["B"] - ref).max() < 1e-9 * np.abs(ref).max()
    sd = m.dynamics(ramp, rtol=1e-8, **KW)
    st = sd.run(np.linspace(0, 1, 6))[-1]
    assert sd.stats["gmres_fail"] == 0 and st["P_if"].sum() > 0 and st["P_is"].sum() > 0
    ic, rng = sd.iron, np.random.default_rng(0)
    mm, ii = st["m_if"], st["i"]
    dm, di = 1e-2 * np.abs(mm).max() * rng.normal(size=mm.shape), 1e-2 * np.abs(ii).max() * rng.normal(size=ii.shape)
    ic.solve(1.0, mm, ii)
    aged, _ = ic.tangent(dm, di)  # from the factorisation the iron has kept through the run
    ic.refresh()
    tB, tA = ic.tangent(dm, di)
    (B1, A1), (B2, A2) = ic.solve(1.0, mm + dm, ii + di), ic.solve(1.0, mm - dm, ii - di)
    assert np.abs(tB - 0.5 * (B1 - B2)).max() < 1e-2 * np.abs(tB).max()
    # the kept factorisation is only the preconditioner of the iron's own solves and the quasi-tangent of the strands'
    # Newton: within 15 % here (5 % measured), which costs iterations, not accuracy
    assert np.abs(aged - tB).max() < 0.15 * np.abs(tB).max()
    assert ic.chord > 5 * ic.full  # the iron is corrected with the factorisation it has; its own damped Newton is the exception
    assert np.abs(tA - 0.5 * (A1 - A2)).max() < 1e-2 * np.abs(tA).max()


def test_fewer_points_than_strands_keep_losses_and_inductance(coil):
    """The invented coil with every strand, and with 1 x 4 points per cable, in a ramp with all three effects. Losses
    of each kind within 3 %, the inductance per metre from the flux linkage within 0.5 % (with the cells' own
    inductance in place of the strands'). A model with cells much
    wider than the cable is thick is refused."""
    from rebco_ai.roxie import RoxieNotSupported

    quad, im = _symmetric_part(coil)
    ts = np.linspace(0, 1, 21)
    res = {}
    for name, st in (("all", None), ("few", (1, 4))):
        sd = _dynamics(coil, quad, im, ramp, strands=st, pc=True, **KW)
        out = sd.run(ts, order=2)
        L = (sd.linkage(out[-1]) - sd.linkage(out[10])) / (0.5 * sd.I0)
        res[name] = (out[-1]["E_if"], out[-1]["E_is"], out[-1]["E_pc"], L, sd)
    for k in range(3):
        assert abs(res["few"][k] / res["all"][k] - 1) < 0.03
    assert abs(res["few"][3] / res["all"][3] - 1) < 5e-3 and res["all"][3] > 0
    with pytest.raises(RoxieNotSupported):
        _dynamics(coil, quad, im, ramp, strands=(1, 1), **KW)
