"""Flexible GMRES (linalg.gmres): against dense solves, and its behaviour with a preconditioner that is exact,
held in single precision, absent, or useless."""

import numpy as np

from rebco_ai.linalg.gmres import fgmres


def _system(n=60, cond=1e3, seed=0):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (U * np.geomspace(1.0, 1.0 / cond, n)) @ V.T  # non-symmetric, singular values 1 .. 1/cond
    return A, rng.standard_normal(n)


def test_exact_preconditioner_converges_in_one_iteration():
    A, b = _system()
    P = np.linalg.inv(A)
    y, its, ok, res = fgmres(lambda v: A @ v, lambda v: P @ v, b, eta=1e-10)
    assert ok and its == 1 and res < 1e-10
    np.testing.assert_allclose(y, np.linalg.solve(A, b), rtol=1e-9)


def test_single_precision_inverse_as_preconditioner():
    """The case it was written for: the reported residual is the true one, two or three iterations give six
    digits when the inverse is good to ~1e-4, and the accuracy reached is not limited by the precision of the
    preconditioner (the flexible variant stores what the preconditioner returned)."""
    A, b = _system(cond=1e3)
    P = np.linalg.inv(A.astype(np.float32))
    y, its, ok, res = fgmres(lambda v: A @ v, lambda v: P @ v.astype(np.float32), b, eta=1e-6)
    true = np.linalg.norm(b - A @ y) / np.linalg.norm(b)
    assert ok and its <= 3 and true <= 1e-6
    assert abs(res - true) < 1e-12  # recursive residual == true residual although P is applied in single precision
    y, its, ok, res = fgmres(lambda v: A @ v, lambda v: P @ v.astype(np.float32), b, eta=1e-13)
    assert ok and its <= 8 and np.linalg.norm(b - A @ y) / np.linalg.norm(b) < 2e-13  # far below 6e-8
    np.testing.assert_allclose(y, np.linalg.solve(A, b), rtol=1e-3)  # error <= cond * residual


def test_no_preconditioner_is_plain_gmres():
    A, b = _system(n=30, cond=10.0)
    y, its, ok, _ = fgmres(lambda v: A @ v, lambda v: v, b, eta=1e-12, m=30)
    assert ok and its <= 30
    np.testing.assert_allclose(y, np.linalg.solve(A, b), rtol=1e-9)


def test_failure_is_reported_not_hidden():
    """A preconditioner unrelated to the matrix: no convergence in m iterations must come back as
    ``converged == False`` together with the residual actually reached."""
    A, b = _system(n=80, cond=1e8)
    rng = np.random.default_rng(5)
    P = rng.standard_normal((80, 80))
    y, its, ok, res = fgmres(lambda v: A @ v, lambda v: P @ v, b, eta=1e-6, m=10)
    assert not ok and its == 10 and res > 1e-6
    assert res == np.float64(res) and abs(res - np.linalg.norm(b - A @ y) / np.linalg.norm(b)) < 1e-8


def test_degenerate_right_hand_sides():
    A, _ = _system(n=20, cond=10.0)
    y, its, ok, res = fgmres(lambda v: A @ v, lambda v: v, np.zeros(20))
    assert ok and its == 0 and res == 0.0 and not y.any()
    b = np.ones(20)
    b[3] = np.nan
    y, its, ok, _ = fgmres(lambda v: A @ v, lambda v: v, b)
    assert not ok and np.isnan(y).all()
    y, its, ok, _ = fgmres(lambda v: 0.0 * v, lambda v: v, np.ones(20))  # singular operator
    assert not ok and its == 0 and not y.any()
