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


def _complex_system(n=80, w=3.0, seed=1):
    """R + i w M with R, M symmetric positive definite: the form of every frequency-domain solve of the package."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    M = (Q * np.geomspace(1.0, 1e-3, n)) @ Q.T
    R = np.diag(rng.uniform(0.5, 2.0, n))
    return R + 1j * w * M, R, M, rng.standard_normal(n) + 1j * rng.standard_normal(n)


def test_complex_system_against_a_dense_solve():
    """Complex vectors (since 0.122.1): the true residual is still what is reported, with no preconditioner and with a
    real one applied to both parts, which is how the volume conductor's frequency solve preconditions."""
    A, R, M, b = _complex_system()
    x = np.linalg.solve(A, b)
    y, its, ok, res = fgmres(lambda v: A @ v, lambda v: v, b, eta=1e-11, m=80)
    assert ok and abs(res - np.linalg.norm(b - A @ y) / np.linalg.norm(b)) < 1e-13
    np.testing.assert_allclose(y, x, rtol=1e-8)
    P = np.linalg.inv(R + 3.0 * M)  # real, the wrong phase on purpose
    y2, its2, ok2, res2 = fgmres(lambda v: A @ v, lambda v: P @ v.real + 1j * (P @ v.imag), b, eta=1e-11, m=80)
    assert ok2 and res2 < 1e-11 and its2 < its and np.linalg.norm(b - A @ y2) / np.linalg.norm(b) < 1.1e-11
    np.testing.assert_allclose(y2, x, rtol=1e-8)
    Pc = np.linalg.inv(A)
    _, its3, ok3, _ = fgmres(lambda v: A @ v, lambda v: Pc @ v, b, eta=1e-11)
    assert ok3 and its3 == 1


def test_complex_right_hand_side_real_operator_and_zero():
    A, _, _, b = _complex_system()
    y, _, ok, _ = fgmres(lambda v: A.real @ v, lambda v: v, b, eta=1e-11, m=80)
    np.testing.assert_allclose(y, np.linalg.solve(A.real, b), rtol=1e-8)
    z, its, ok, _ = fgmres(lambda v: A @ v, lambda v: v, np.zeros(80, complex))
    assert ok and its == 0 and z.dtype == complex and not z.any()


def test_fewer_iterations_than_a_restarted_gmres():
    """Why there is no restart: on a system whose slow directions need a long basis, scipy's GMRES restarted at 20
    needs several times the products of the unrestarted iteration for the same residual."""
    import scipy.sparse.linalg as spla

    A, b = _system(n=120, cond=1e4, seed=3)
    _, its, ok, _ = fgmres(lambda v: A @ v, lambda v: v, b, eta=1e-8, m=120)
    count = [0]
    _, info = spla.gmres(spla.LinearOperator(A.shape, matvec=lambda v: A @ v, dtype=float), b, rtol=1e-8, atol=0.0, restart=20, maxiter=60,
                         callback=lambda _: count.__setitem__(0, count[0] + 1), callback_type="pr_norm")  # fmt: skip
    assert ok and its <= 120
    assert info != 0 or count[0] > 3 * its, (its, count[0], info)


def test_start_value_goes_on_where_a_short_basis_stopped():
    """x0: the caller's continuation. The target is measured on b, so two passes of a basis that is too short reach
    what one long pass reaches, and a start value that already solves the system costs one product and no iteration."""
    rng = np.random.default_rng(2)  # eigenvalues in a disc about 1: a short basis makes progress. On ``_system``,
    A = np.eye(60) + 0.5 * rng.standard_normal((60, 60)) / np.sqrt(60)  # whose spectrum surrounds 0, 40 passes do not
    b = rng.standard_normal(60)
    op, pre = (lambda v: A @ v), (lambda v: v)
    y1, its1, ok1, _ = fgmres(op, pre, b, eta=1e-9, m=12)
    assert not ok1 and its1 == 12
    y, its, n = y1, its1, 1
    while n < 40:
        y, k, ok, res = fgmres(op, pre, b, eta=1e-9, m=12, x0=y)
        its, n = its + k, n + 1
        assert abs(res - np.linalg.norm(b - A @ y) / np.linalg.norm(b)) < 1e-12
        if ok:
            break
    assert ok and np.linalg.norm(b - A @ y) <= 1e-9 * np.linalg.norm(b) * (1 + 1e-6)
    x = np.linalg.solve(A, b)
    y0, its0, ok0, res0 = fgmres(op, pre, b, eta=1e-9, m=12, x0=x)
    assert ok0 and its0 == 0 and res0 < 1e-12
    np.testing.assert_allclose(y0, x)
