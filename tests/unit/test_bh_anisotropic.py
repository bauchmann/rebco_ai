"""The homogenised laws of iron mixed with something non-magnetic (``materials.bh``): the mixing rules, the
separable law ``AnisotropicBH`` and the exact law of a stack of plates ``LaminatedBH``, as functions. Their use
in the solvers is in ``test_em2d_iron_anisotropic`` and ``test_em3d_iron_anisotropic``."""

import numpy as np
import pytest

from rebco_ai.materials.bh import MU0, NU0, AnisotropicBH, BHCurve, LaminatedBH, parallel, rods_across, series

# a smooth saturating curve, dense up to 20 T: the laws are compared with each other well above the knee, where a
# sparse table's interpolant between its last points would be what is compared
HD = np.concatenate([[0.0], np.logspace(0.5, 7.2, 90)])
STEEL = BHCurve(MU0 * HD + 2.0 * (2 / np.pi) * np.arctan(np.pi * 2000 * MU0 * HD / 4.0), HD, source="made up for the test: smooth, saturating at 2 T")


def test_mixing_rules():
    """parallel is the packing factor; series adds the reluctances at one B; across rods the Maxwell-Garnett
    value, 3 at f = 0.5 for rods of infinite permeability. Linear iron gives the closed forms. A curve that is
    already a mixture, or has a packing factor, is refused: f would be applied twice."""
    f = 0.78
    B = np.array([0.3, 1.0, 1.7])
    np.testing.assert_allclose(parallel(STEEL, f).H_of_B(B), BHCurve(*STEEL.points, pack=f).H_of_B(B), rtol=1e-14)
    np.testing.assert_allclose(series(STEEL, f).H_of_B(B), f * STEEL.H_of_B(B) + (1 - f) * NU0 * B, rtol=1e-9)  # the table's own points are 90: its interpolant
    lin = BHCurve.linear(1000.0)
    assert parallel(lin, f).linear_mu_r == pytest.approx(f * 1000 + 1 - f) and series(lin, f).linear_mu_r == pytest.approx(1 / (f / 1000 + 1 - f))
    assert rods_across(0.5).linear_mu_r == pytest.approx(3.0) and rods_across(0.5, mu_r=1.0).linear_mu_r == pytest.approx(1.0)
    assert rods_across(0.5, mu_r=100.0).linear_mu_r == pytest.approx((1.5 * 100 + 0.5) / (0.5 * 100 + 1.5))
    assert series(STEEL, f).info()["mixing"]["iron_fraction"] == f and "series" in series(STEEL, f).info()["mixing"]["rule"]
    for bad in (parallel(STEEL, f), BHCurve(*STEEL.points, pack=0.98)):
        with pytest.raises(ValueError, match="SOLID"):
            series(bad, f)
    with pytest.raises(ValueError, match="fraction"):
        parallel(STEEL, 1.2)


def test_axis_as_a_vector_a_function_and_a_point():
    X = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 0.0, 4.0]])
    lin = BHCurve.linear(10.0)
    np.testing.assert_allclose(AnisotropicBH(lin, lin, (0, 0, 2.0)).axes(X), np.tile([0, 0, 1.0], (3, 1)))
    np.testing.assert_allclose(AnisotropicBH(lin, lin, {"from_point": (0, 0, 0)}).axes(X), X / np.linalg.norm(X, axis=1)[:, None])
    np.testing.assert_allclose(AnisotropicBH(lin, lin, lambda x: 5.0 * x).axes(X), X / np.linalg.norm(X, axis=1)[:, None])
    np.testing.assert_allclose(AnisotropicBH(lin, lin, {"from_point": (0, 0)}).axes(X[:, :2] + [0.0, 1.0])[0], [np.sqrt(0.5), np.sqrt(0.5)])
    with pytest.raises(ValueError, match="model plane"):
        AnisotropicBH(lin, lin, (0, 0, 1.0)).axes(X[:, :2])  # an axis out of the plane of a 2D model
    with pytest.raises(ValueError, match="vanishes"):
        AnisotropicBH(lin, lin, {"from_point": (1.0, 0, 0)}).axes(X)
    with pytest.raises(TypeError, match="BHCurve"):
        AnisotropicBH(lin, 3.0, (0, 0, 1.0))
    info = AnisotropicBH.rods(STEEL, 0.5, {"from_point": (0, 0, 0)}).info()
    assert info["axis"] == dict(from_point=[0.0, 0.0, 0.0]) and info["structure"]["iron_fraction"] == 0.5 and info["across"]["mu_r"] == pytest.approx(3.0)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("kind", ["separable", "rods", "laminated"])
def test_laws_are_gradients_of_an_energy(kind, d):
    """What the solvers rely on, at 400 random inductions from 10 mT to above saturation: H = S B with the
    secant tensor; B(H(B)) = B (the 2D and the 3D solver hold the same law); the tangent is the derivative of H
    (central differences: the median to 1e-8 and 98 of 100 points to 1e-5; a point whose difference straddles one
    of the table's 90 breakpoints, where the slope jumps, is off by up to 3e-3 and is not the tangent's error), is
    symmetric to rounding and positive definite, and is the inverse of the other form's tangent; and H is the
    gradient of ``w_of``."""
    axis = [0.3, 1.0] if d == 2 else [0.3, 1.0, -0.4]
    law = {"separable": lambda: AnisotropicBH.laminated(STEEL, 0.78, axis, coupled=False), "rods": lambda: AnisotropicBH.rods(STEEL, 0.5, axis),
           "laminated": lambda: LaminatedBH(STEEL, 0.78, axis)}[kind]()  # fmt: skip
    rng = np.random.default_rng(1)
    n = 400
    B = rng.standard_normal((n, d)) * rng.choice([0.01, 0.5, 1.5, 3.0], n)[:, None]
    e = law.axes(np.zeros((n, d)))
    H, S, D = law.H_of_B(B, e)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", S, B), H, rtol=1e-12, atol=1e-12 * np.abs(H).max())
    B2, D2 = law.B_of_H(H, e)
    np.testing.assert_allclose(B2, B, atol=1e-11)
    assert np.abs(np.einsum("nij,njk->nik", D2, D) - np.eye(d)).max() < 1e-9
    assert np.abs(D - D.transpose(0, 2, 1)).max() <= 1e-15 * np.abs(D).max()
    assert np.linalg.eigvalsh(D).min() > 0.0
    v, h = rng.standard_normal((n, d)), 1e-6
    fd = (law.H_of_B(B + h * v, e)[0] - law.H_of_B(B - h * v, e)[0]) / (2 * h)
    err = np.linalg.norm(np.einsum("nij,nj->ni", D, v) - fd, axis=1) / np.linalg.norm(fd, axis=1)
    assert np.median(err) < 1e-8 and np.quantile(err, 0.98) < 1e-5
    wfd = (law.w_of(B + h * v, e) - law.w_of(B - h * v, e)) / (2 * h)
    np.testing.assert_allclose(np.einsum("ni,ni->n", H, v), wfd, rtol=1e-6, atol=1e-7 * np.abs(wfd).max())


def test_the_stack_of_plates_is_series_across_parallel_along_and_shares_its_saturation_in_between():
    """``LaminatedBH`` against the separable law with the same two curves: the same for flux purely across the
    plates (to rounding) and purely along them (to 1e-5: the parallel curve is a table of its own); the same at
    low field at any angle (2e-3 at 50 mT); and at 45 degrees with 1.2 T in each direction, where every plate
    carries both components, the separable law's H along the plates is 6 times too low (1332 against 8004 A/m,
    asserted at 4: either direction alone is below the knee of its own curve, the iron at 1.9 T is not)."""
    f, n = 0.78, np.array([[0.0, 1.0]])
    lam, sep = LaminatedBH(STEEL, f, n[0]), AnisotropicBH.laminated(STEEL, f, n[0], coupled=False)
    assert isinstance(AnisotropicBH.laminated(STEEL, f, n[0]), LaminatedBH)
    for Bv, tol in (([0.0, 1.2], 1e-12), ([1.2, 0.0], 1e-5), ([0.035, 0.035], 2e-3)):
        np.testing.assert_allclose(lam.H_of_B(np.array([Bv]), n)[0], sep.H_of_B(np.array([Bv]), n)[0], rtol=tol, atol=1e-9)
    Bq = np.array([[1.2, 1.2]])
    Hl, Hs = lam.H_of_B(Bq, n)[0][0], sep.H_of_B(Bq, n)[0][0]
    assert Hs[0] < 0.25 * Hl[0] and Hl[1] == pytest.approx(Hs[1], rel=0.05)  # across, the gaps carry H either way
    assert lam.is_linear is False and LaminatedBH(BHCurve.linear(500.0), f, n[0]).is_linear
    lin = LaminatedBH(BHCurve.linear(500.0), f, n[0]).H_of_B(Bq, n)[0][0]
    np.testing.assert_allclose(lin, [Bq[0, 0] * NU0 / (f * 500 + 1 - f), Bq[0, 1] * NU0 * (f / 500 + 1 - f)], rtol=1e-12)
