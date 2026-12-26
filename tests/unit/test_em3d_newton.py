"""The Newton iteration of the 3D model: where it starts from, the hybrid primal-dual linearisation, and the
floor of the linear solves.

What is asserted. The solution must not depend on any of these choices (they change the path, not the root):
1e-9 of the stream function between them, where Newton itself stops at 1e-8 of Kc in the sheet current density.
The iteration counts are compared loosely (measured ratios in the comments): they are what the choices are for,
and they are platform-independent only to a few iterations.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import Ohmic, PowerLaw
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.linalg.pdnewton import DualState, dapply
from rebco_ai.materials.critical_current import KcConst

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


# ---- a Kc that falls under the state (0.55.3): a defect switched on, a quench, a Kc set from outside between steps


def _ramp_then_weaken(mesh, weaken, newton, old=False, compress=None, pre=15, post=1, maxit=60):
    """A strip ramped for ``pre`` steps to partial penetration, then ``post`` steps before each of which
    ``weaken(model, x, k)`` lowers Kc in some elements. old=True: the iteration as it was until 0.55.2 (no hand-over
    of the primal iteration, the dual start at the elements' own E, every update cut to 2 Kc of each element from a
    linear system solved to the forcing tolerance). Returns the model, the state, and per weakened step (ok, Newton
    iterations)."""
    m = Model3D(mesh, LAW, compress=compress)
    m.newton = newton
    if old:
        m.pd_overshoot, m.pd_full = None, None
    B = lambda k: np.array([0.0, 0.0, MU0 * 2.0 * 0.02 * k])
    x, log = np.zeros(m.N + m.nt), []
    for k in range(pre + post):
        if k >= pre:
            weaken(m, x, k)
        xn, info = m.step(x, B(k), B(k + 1), 0.02, x_last=x, maxit=maxit)
        if k >= pre:
            log.append((info["ok"], info["newton"]))
        if not info["ok"]:
            break
        x = xn
    return m, x, log


@pytest.mark.parametrize("weak", [0.1, 0.01])
def test_kc_lowered_under_the_most_loaded_elements(weak):
    """The four triangles that carry the most lose all but ``weak`` of their Kc between two steps, so the step
    starts with them at 10 and 100 times Kc. From K = x Kc the primal iteration needs about n ln(x) iterations
    (33 at x = 10; at x = 100 it did not arrive in 60, and halving the time step changes nothing about the
    start), and the primal-dual one, with its update cut to 2 Kc of each element, about x / 2 (8 and 55). Now
    the primal iteration hands such a step to the primal-dual one, which starts those elements at the threshold
    and takes an update that is far out in full: 9 and 5 iterations for either. The root is the primal iteration's
    own, given the iterations it needs: 1e-7 of the stream function (both stop at 1e-8 of each element's Kc in
    the sheet current density)."""

    chosen = []

    def weaken(m, x, k):
        if not chosen:  # once, for every run: the strip is symmetric, and rounding decides between equal currents
            chosen.extend(np.argsort(-np.linalg.norm(m.g(x), axis=1))[:4])
        m.kc[chosen] = weak

    mesh = rect_mesh(XE, YE)
    _, x_ref, log_ref = _ramp_then_weaken(mesh, weaken, "primal", old=True, maxit=400)
    assert log_ref[0][0] and log_ref[0][1] > 25
    old_pd = _ramp_then_weaken(mesh, weaken, "pd", old=True)[2]
    scale = np.abs(x_ref).max()
    for newton in ("primal", "pd"):
        m, x, log = _ramp_then_weaken(mesh, weaken, newton)
        assert log[0][0] and log[0][1] <= 15
        assert m.stats.get("pd_starts", 0) == (1 if newton == "primal" else 0)
        assert np.max(np.abs(x - x_ref)) < 1e-7 * scale
        assert weak > 0.05 or old_pd[0][1] > 4 * log[0][1]  # measured 55 against 5 (at 0.1: 8 against 9)


def test_narrow_elements_and_a_kc_that_falls_in_every_step():
    """What stopped the cable project's T2 cable (roadmap N9), in small: three columns of triangles a hundred
    times narrower than the rest (the walls of a notch), and before each of two steps a tenth of all triangles,
    chosen at random, at 5 % of the others' Kc. A narrow triangle below Kc has neither inductance nor resistance,
    so the linearised system sends many Kc through it. Until 0.55.2 the update was then cut to 2 Kc of that
    triangle, a few percent of the step, and only that one triangle was corrected per iteration; and on the
    compressed path the linear systems were solved to a forcing tolerance that follows a model residual which
    jumps, so that the iteration decided on wrong currents which elements are critical. Both iterations then
    failed in the first such step on the compressed path (60 iterations; on the dense path 33 to 58).
    Now an update beyond 10 Kc somewhere is taken in full, from a linear system solved to 1e-4. Measured 18 to
    22 iterations per step, dense 18 to 21.
    The compressed state against the dense one: 1e-5 of the stream function (the operator's tolerance is 1e-8,
    amplified by the stiff law)."""

    def weaken(m, x, k):
        m.kc[:] = 1.0
        m.kc[np.random.default_rng(k).choice(m.mesh.Ne, m.mesh.Ne // 10, replace=False)] = 0.05

    w = np.ones(12)
    w[[3, 4, 8]] = 1e-2
    xe = np.concatenate([[0.0], np.cumsum(w)])
    mesh = lambda: rect_mesh(2.0 * xe / xe[-1] - 1.0, YE)
    _, x_dense, log_dense = _ramp_then_weaken(mesh(), weaken, "pd", post=2)
    assert all(ok for ok, _ in log_dense)
    comp = dict(tol=1e-8)
    for newton in ("primal", "pd"):
        m, x, log = _ramp_then_weaken(mesh(), weaken, newton, compress=comp, post=2)
        assert all(ok and it <= 50 for ok, it in log), log
        assert m.stats["gmres_failures"] == 0
        assert np.max(np.abs(x - x_dense)) < 1e-5 * np.abs(x_dense).max()
    log_old = _ramp_then_weaken(mesh(), weaken, "pd", old=True, compress=comp, post=2)[2]
    assert not log_old[0][0]  # the iteration of 0.55.2 does not arrive in 60
