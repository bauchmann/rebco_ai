"""The reduced-order interface of the 3D model (``em3d.reduced.Projection``, ``Model3D.kc_on``, ``law_on``):
asked for by the cable project (its request 10) for projection-based reduced models.

What is asserted: the projected operators ARE the model's own quantities of the state W q (they are linear in it),
to rounding (1e-12 relative: sums of the same products in another order); Kc and the law on a subset are the
entries of what ``update_kc`` and ``law`` give for all triangles, bit for bit in Kc (the same routine) and to
rounding in the law; and a reduced model built from them alone, with a complete basis, reproduces a step of the
full model to Newton's tolerance.
"""

import numpy as np
import pytest

from rebco_ai.conductors.sheet import KcFromFit, PowerLaw
from rebco_ai.em3d import MU0, Model3D, rect_mesh
from rebco_ai.em3d.reduced import Projection
from rebco_ai.linalg.hmat_point import periodic_images
from rebco_ai.materials import senatore
from rebco_ai.materials.critical_current import KcKim

L = 2e-3


def strip(nx=6, ny=4):
    return rect_mesh(np.linspace(-2e-3, 2e-3, nx + 1), np.linspace(0.0, L, ny + 1), periodic=True)


def model(**kw):
    return Model3D(strip(), PowerLaw(KcKim(), n=25.0), images=periodic_images(L, 5, axis=1), **kw)


def basis(m, r, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((m.N + m.nt, r + m.nt))
    W[: m.N, :r] = rng.standard_normal((m.N, r))
    W[m.N :, r:] = np.eye(m.nt)  # one column per terminal: a unit transport current
    return W


def test_the_projected_operators_are_the_models_own():
    m = model()
    assert m.nt == 1
    W = basis(m, 5)
    P = Projection(m, W, periodic_axis=1)
    q = np.random.default_rng(1).standard_normal(P.r) * 100.0
    x = P.state(q)
    np.testing.assert_allclose(x, W @ q)
    assert 0.5 * q @ P.L @ q == pytest.approx(m.energy(x), rel=1e-12)
    np.testing.assert_allclose(P.L @ q, W.T @ m.Mv(x), rtol=1e-11, atol=1e-13 * np.abs(P.L @ q).max())
    B = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(P.b @ B, W.T @ (m.b_all @ B), rtol=1e-12, atol=1e-25)
    np.testing.assert_allclose(P.g(q), m.g(x), rtol=1e-12, atol=1e-12 * np.abs(m.g(x)).max())
    np.testing.assert_allclose(P.field(q), m.self_field_at_centroids(x), rtol=1e-11, atol=1e-13 * np.abs(P.field(q)).max())
    np.testing.assert_allclose(q @ P.m, m.moment_periodic(x, axis=1), rtol=1e-12, atol=1e-25)
    np.testing.assert_allclose(q @ Projection(m, W, field=False).m, m.moment(x), rtol=1e-12, atol=1e-25)
    el = np.array([3, 0, 17, 8])
    np.testing.assert_array_equal(P.g(q, el), P.g(q)[el])
    np.testing.assert_array_equal(P.field(q, el), P.field(q)[el])
    # the law's contribution: W^T F and its Jacobian, against the model's own
    m.update_kc(B, x=x)
    F, J, _, _ = m.resistive(x)
    E, a, b, e = m.law(m.g(x))
    Fr, Jr = P.forces(E, tangent=(a, b, e))
    np.testing.assert_allclose(Fr, W.T @ F, rtol=1e-11, atol=1e-13 * np.abs(Fr).max())
    np.testing.assert_allclose(Jr, W.T @ (J @ W), rtol=1e-10, atol=1e-12 * np.abs(Jr).max())
    with pytest.raises(ValueError, match="field=False"):
        Projection(m, W, field=False).field(q)
    with pytest.raises(ValueError, match="rows"):
        Projection(m, W[:-3])
    assert Projection(m, W[: m.N, :5], field=False).W.shape == (m.N + m.nt, 5)  # columns without terminal currents


def test_the_compressed_model_projects_the_same_inductance():
    """By r products with the compressed operator (tol 1e-9): the dense one's to that accuracy."""
    md, mc = model(), model(compress=dict(tol=1e-9))
    W = basis(md, 4)
    Ld, Lc = Projection(md, W, field=False).L, Projection(mc, W, field=False).L
    assert np.max(np.abs(Lc - Ld)) < 1e-7 * np.abs(Ld).max()


@pytest.mark.parametrize("plane", ["tangent", "transverse"])
def test_kc_and_the_law_on_a_subset(plane):
    """A signed fit and a field with every component, so that the sign logic is exercised; the subset in an
    order of its own. ``kc_on`` does not touch the model."""
    law = PowerLaw(KcFromFit(senatore.superox(15.0, self_field="corrected"), signed=True), n=25.0)
    m = Model3D(strip(), law, images=periodic_images(L, 5, axis=1), tape_direction=np.array([0.0, -1.0, 0.0]), angle_plane=plane)
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.standard_normal(m.N), [3.0]])
    B = np.array([0.4, 0.3, -0.7])
    Bs = 0.2 * rng.standard_normal((m.mesh.Ne, 3))  # as a state's own field: any field per triangle
    m.update_kc(B, self_field=Bs)
    kc_all, E_all = m.kc.copy(), m.law(m.g(x))
    el = np.array([5, 1, 20, 13, 2])
    m.update_kc(np.zeros(3))  # the model now holds another Kc: kc_on must not read it, nor change it
    held = m.kc.copy()
    kc = m.kc_on(el, B, self_field=Bs[el])
    np.testing.assert_array_equal(kc, kc_all[el])
    np.testing.assert_array_equal(m.kc, held)
    assert len(np.unique(np.round(kc, 6))) > 1  # the field does differ between them
    for got, ref in zip(m.law_on(el, m.g(x)[el], kc), E_all, strict=True):
        np.testing.assert_allclose(got, ref[el], rtol=1e-13)


def test_a_reduced_step_with_a_complete_basis_is_the_models_step():
    """The reduced equations W^T [M (x - x_old) / dt + F + b dB / dt] = 0 solved by Newton from the projection
    alone (Kc held, as the model's ``step`` holds it), with W the identity on the unknowns and the transport
    current given: the model's own step. Newton stops at 1e-8 of Kc in the model, hence 1e-6 of the state."""
    m = model(self_field=False)
    dt, I1 = 0.05, 0.0
    B0, B1 = np.zeros(3), np.array([0.0, 0.0, 0.4 * MU0 * m.kc.max()])
    m.update_kc(B1)
    x_ref, info = m.step(np.zeros(m.N + m.nt), B0, B1, dt, I_new=np.array([I1]))
    assert info["ok"]
    P = Projection(m, np.eye(m.N), field=False)
    el = np.arange(m.mesh.Ne)
    kc = m.kc_on(el, B1)
    q = np.zeros(P.r)
    for _ in range(40):
        E, a, b, e = m.law_on(el, P.g(q), kc)
        F, J = P.forces(E, tangent=(a, b, e))
        r = P.L @ q / dt + F + P.b @ (B1 - B0) / dt
        dq = np.linalg.solve(P.L / dt + J, -r)
        q += dq
        if np.max(np.abs(P.g(dq))) < 1e-10 * kc.max():
            break
    assert np.max(np.abs(q - x_ref[: m.N])) < 1e-6 * np.abs(x_ref).max()
