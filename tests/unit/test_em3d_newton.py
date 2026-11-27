"""The Newton iteration of the 3D model: where it starts from, the hybrid primal-dual linearisation, and the
floor of the linear solves.

What is asserted. The solution must not depend on any of these choices (they change the path, not the root):
1e-9 of the stream function between them, where Newton itself stops at 1e-8 of Kc in the sheet current density.
The iteration counts are compared loosely (measured ratios in the comments): they are what the choices are for,
and they are platform-independent only to a few iterations.
"""

import numpy as np
import pytest

from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.linalg.pdnewton import DualState, dapply
from rebco_ai.materials.critical_current import KcConst
from rebco_ai.materials.sheet import Ohmic, PowerLaw

LAW = PowerLaw(KcConst(1.0), n=25.0, Ec=MU0)
XE, YE = np.sin(0.5 * np.pi * np.linspace(-1, 1, 13)), np.linspace(-3.0, 3.0, 25)
CASES = {
    # name: applied field (units of mu0 Kc), end, step, transport current
    "ramp": (lambda t: 2.0 * t, 0.6, 0.02, None),
    "ac": (lambda t: 0.8 * np.sin(2 * np.pi * t), 1.0, 0.02, None),
    "ac_large_coarse": (lambda t: 2.0 * np.sin(2 * np.pi * t), 1.0, 0.05, None),
    "transport": (lambda t: 0.0, 1.0, 0.025, lambda t: np.array([1.8 * np.sin(2 * np.pi * t)])),  # 0.9 Ic
}


def run(case, newton="primal", fractions=(1.0, 0.5, 0.25, 0.0), law=LAW, **kw):
    h, t_end, dt, cur = CASES[case]
    mesh = rect_mesh(XE, YE, periodic=cur is not None)
    m = Model3D(mesh, law, images=periodic_images(6.0, 3, axis=1) if cur is not None else None, **kw)
    m.newton, m.predictor_fractions = newton, fractions
    out = m.run(
        lambda t: np.array([0.0, 0.0, MU0 * h(t)]),
        t_end,
        record=[t_end],
        dt_max=dt,
        **({} if cur is None else dict(currents=cur)),
        scheme="euler",
    )[-1]
    return m, out


@pytest.mark.parametrize("case", list(CASES))
def test_start_and_linearisation_do_not_change_the_solution(case):
    """Measured Newton iterations (full extrapolation / safeguarded start / primal-dual / both):
    ramp 182 / 141 / 163 / 134, ac 458 / 303 / 335 / 311, ac_large_coarse 326 / 187 / 163 / 155,
    transport 468 / 467 / 327 / 326."""
    ref, o_ref = run(case, fractions=())
    safe, o_safe = run(case)
    pd, o_pd = run(case, newton="pd")
    scale = np.abs(o_ref["T"]).max()
    for o in (o_safe, o_pd):
        assert np.max(np.abs(o["T"] - o_ref["T"])) < 1e-9 * scale
        assert o["Q"] == pytest.approx(o_ref["Q"], rel=1e-9)
    assert ref.nrej == safe.nrej == pd.nrej == 0
    assert safe.stats["newton"] <= ref.stats["newton"] + 3  # never worse than the full extrapolation
    if (
        case != "transport"
    ):  # with a transport current the overshoot comes from the terminal, not the predictor
        assert safe.stats["newton"] < 0.85 * ref.stats["newton"]
    if case in ("ac_large_coarse", "transport"):  # heavy steps: the dual linearisation pays
        assert pd.stats["newton"] < 0.9 * safe.stats["newton"]
        assert pd.stats["dual_elements"] > 0


def test_inverse_law_and_the_dual_model():
    """K(E(K)) = K for a power law and for a law without a closed inverse; the dual model is the true law at
    its own linearisation point and linear around it."""
    mesh = rect_mesh(XE, YE, region=(np.arange(12) >= 6).astype(int))
    m = Model3D(mesh, {0: LAW, 1: Ohmic(3e-7)})
    rng = np.random.default_rng(3)
    g = rng.normal(size=(mesh.Ne, 3)) * rng.uniform(0.2, 1.6, mesh.Ne)[:, None]
    E, a, b, e = m.law(g)
    gi, ai, bi, _ = m.inverse(E)
    assert np.max(np.abs(gi - g)) < 1e-10
    np.testing.assert_allclose(ai, a, rtol=1e-8)
    np.testing.assert_allclose(bi, b, rtol=1e-8, atol=1e-20)
    assert list(np.unique(m.stiff[mesh.region == 1])) == [False]  # the ohmic region is never dual
    eps = 1e-6 * rng.normal(size=g.shape)
    np.testing.assert_allclose(
        m.law(g + eps)[0] - E, dapply(a, b, e, eps), rtol=2e-3, atol=1e-12 * np.abs(E).max()
    )
    ds = DualState(m, g, 1.1)
    assert np.array_equal(ds.dm, m.stiff & (np.linalg.norm(g, axis=1) > 1.1))
    Em = ds.model(g)[0]
    np.testing.assert_allclose(Em, E, rtol=1e-12, atol=0.0)
    Em2 = ds.model(g + 0.3 * g)[0]  # linear in the dual elements, the true law elsewhere
    np.testing.assert_allclose(Em2[ds.dm], (E + dapply(a, b, e, 0.3 * g))[ds.dm], rtol=1e-12)
    np.testing.assert_allclose(Em2[~ds.dm], m.law(1.3 * g)[0][~ds.dm], rtol=1e-12)


def test_compressed_solves_have_a_floor_on_a_flat_top():
    """Field ramped, then held: on the flat top the Newton residual starts near zero, and a purely relative
    target for GMRES is below the rounding of the products. With the floor (scaled to the terms of the
    residual) no solve fails and the result is the dense one."""
    xe, ye = np.sin(0.5 * np.pi * np.linspace(-1, 1, 17)), np.linspace(-3.0, 3.0, 49)
    B = lambda t: np.array([0.0, 0.0, MU0 * 2.0 * min(t, 0.2)])
    kw = dict(record=[0.2, 0.6], breakpoints=[0.0, 0.2], dt_max=0.02)
    dense = Model3D(rect_mesh(xe, ye), LAW)
    od = dense.run(B, 0.6, **kw, scheme="euler")
    comp = Model3D(rect_mesh(xe, ye), LAW, compress=dict(tol=1e-8))
    for newton in ("primal", "pd"):
        comp.newton = newton
        comp.stats.update(gmres_failures=0)
        oc = comp.run(B, 0.6, **kw, scheme="euler")
        assert comp.stats["gmres_failures"] == 0 and comp.nrej == 0
        for a, b in zip(oc, od, strict=True):
            assert np.max(np.abs(a["T"] - b["T"])) < 2e-7 * np.abs(b["T"]).max()
            assert a["Q"] == pytest.approx(b["Q"], rel=1e-6)
