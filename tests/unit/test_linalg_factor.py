"""The shared factorisation (linalg.factor): which route it takes, and that both routes solve the same system, before
and after the dense one forms its inverse, for SPD, non-symmetric, indefinite and complex matrices."""

import numpy as np
import pytest
import scipy.sparse as sp

from rebco_ai.linalg import factor as F


@pytest.fixture(autouse=True)
def _auto(monkeypatch):
    monkeypatch.setenv("REBCO_AI_DENSE_FACTOR", "auto")  # whatever the shell running the tests has set


def _spd(n, dens, seed=0):
    X = sp.random(n, n, dens / 2.0, random_state=seed)
    S = X + X.T
    return (S + sp.diags(np.asarray(abs(S).sum(axis=1)).ravel() + 1.0)).tocsc()


def _check(f, A, k=2 * F.INVERT_AFTER + 1, seed=1):
    rng = np.random.default_rng(seed)
    for i in range(k):  # past INVERT_AFTER: the inverse is used
        b = rng.standard_normal(A.shape[0])
        if i % 2:
            b = b + 1j * rng.standard_normal(A.shape[0])
        x = f.solve(b)
        assert np.linalg.norm(A @ x - b) <= 1e-11 * np.linalg.norm(b)
    B = rng.standard_normal((A.shape[0], 3))
    assert np.linalg.norm(A @ f.solve(B) - B) <= 1e-11 * np.linalg.norm(B)


@pytest.mark.parametrize("kind", ["spd", "nonsymmetric", "indefinite", "complex"])
def test_dense_route_solves(kind):
    n = 500
    A = _spd(n, 0.2)
    if kind == "nonsymmetric":
        A = (A + sp.random(n, n, 0.05, random_state=3)).tocsc()
    elif kind == "indefinite":
        A = (A - 2.0 * sp.diags(np.where(np.arange(n) < n // 3, A.diagonal(), 0.0))).tocsc()  # quasi-definite: no Cholesky
    elif kind == "complex":
        A = (A + 1j * _spd(n, 0.1, seed=5)).tocsc()
    f = F.factorize(A, spd=True)
    assert isinstance(f, F.DenseFactor)
    assert f.kind == ("cholesky" if kind == "spd" else "lu")  # Cholesky only where it is symmetric and definite
    _check(f, A)
    assert f._inv is not None


def test_route_follows_density_and_memory(monkeypatch):
    n = 2000
    called = []
    sparse = lambda: called.append(1) or F.spla.splu(A)
    A = _spd(n, 0.5 * F.DENSE_FRACTION)
    assert not isinstance(F.factorize(A, sparse, spd=True), F.DenseFactor) and called  # too sparse: the caller's own
    A = _spd(n, 3.0 * F.DENSE_FRACTION)
    assert isinstance(F.factorize(A, sparse, spd=True), F.DenseFactor)
    monkeypatch.setattr(F, "DENSE_BYTES", 8.0 * n * n - 1.0)  # does not fit: sparse whatever the density
    assert not isinstance(F.factorize(A, spd=True), F.DenseFactor)
    monkeypatch.setattr(F, "DENSE_BYTES", 1e9)
    monkeypatch.setenv("REBCO_AI_DENSE_FACTOR", "off")
    assert not isinstance(F.factorize(A, spd=True), F.DenseFactor)
    monkeypatch.setenv("REBCO_AI_DENSE_FACTOR", "on")
    assert isinstance(F.factorize(_spd(n, 0.001), spd=True), F.DenseFactor)


def test_routes_agree_and_count_work():
    A = _spd(800, 0.1)
    d, s = F.DenseFactor(A, spd=True), F.spla.splu(A)
    b = np.random.default_rng(2).standard_normal(800)
    assert np.linalg.norm(d.solve(b) - s.solve(b)) <= 1e-12 * np.linalg.norm(s.solve(b))
    wd, nd = F.factor_work(d)
    ws, ns = F.factor_work(s)
    assert wd == F.BLAS3_WEIGHT * 800**3 / 2.0 and nd == 800**2 / 2.0
    assert 0.0 < ws < 800**3 / 3.0 and ns == s.L.nnz + s.U.nnz


def test_cholmod_route_for_sparse_spd():
    """D40: CHOLMOD (cholespy) on the sparse route for an spd matrix when asked, the same solution as SuperLU; the
    caller's factorisation for one that is not positive definite, or when not asked, or when switched off."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from rebco_ai.linalg import factor

    if not factor.have_cholmod():
        pytest.skip("cholespy not installed")
    n = 30
    L1 = sp.diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    A = (sp.kron(L1, sp.eye(n)) + sp.kron(sp.eye(n), L1)).tocsc()  # 900 unknowns, 0.5 % dense: the sparse route
    b = np.random.default_rng(0).standard_normal((A.shape[0], 2)) + 1j
    ref = spla.splu(A).solve(b.real) + 1j * spla.splu(A).solve(b.imag)
    f = factor.factorize(A, spd=True, cholmod=True)
    assert isinstance(f, factor.CholmodFactor)
    assert np.linalg.norm(f.solve(b) - ref) < 1e-12 * np.linalg.norm(ref)
    assert np.linalg.norm(f.solve(b[:, 0]) - ref[:, 0]) < 1e-12 * np.linalg.norm(ref[:, 0])
    assert not isinstance(factor.factorize(A, spd=True), factor.CholmodFactor)  # not asked
    indef = (A - 3.7 * sp.eye(A.shape[0])).tocsc()  # symmetric, not positive definite
    g = factor.factorize(indef, spd=True, cholmod=True)
    assert not isinstance(g, factor.CholmodFactor)
    assert np.linalg.norm(indef @ g.solve(b.real) - b.real) < 1e-10 * np.linalg.norm(b.real)
    with pytest.raises(TypeError):
        factor.factor_work(f)


def _laplacian(n=12):
    import scipy.sparse as sp

    e = np.ones(n)
    T = sp.diags([-e[:-1], 2.0 * e, -e[:-1]], [-1, 0, 1])
    return (sp.kron(sp.eye(n), T) + sp.kron(T, sp.eye(n)) + 0.1 * sp.eye(n * n)).tocsc()


def test_sparse_factorisations_through_one_door():
    """``splu``, ``splu_symmetric``, ``factor_solve`` and ``PermutedLU`` (0.122.2: SuperLU is called here and nowhere
    else in the package) against a dense solve, and the symmetric ordering's point: less fill than COLAMD on a
    matrix with a symmetric pattern, here a 2D Laplacian with a wide range on its diagonal."""
    import scipy.sparse as sp

    from rebco_ai.linalg.factor import PermutedLU, ScaledLU, factor_solve, factor_work, splu, splu_symmetric

    A = _laplacian()
    d = np.geomspace(1.0, 1e6, A.shape[0])
    A = (sp.diags(np.sqrt(d)) @ A @ sp.diags(np.sqrt(d))).tocsc()  # symmetric positive definite, badly scaled
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    x = np.linalg.solve(A.toarray(), b)
    general, sym, plain = splu(A), splu_symmetric(A), splu_symmetric(A, scale=False, pivot=0.01)
    assert isinstance(sym, ScaledLU)
    for f in (general, sym, plain, splu(A.tocsr(), permc_spec="MMD_AT_PLUS_A")):
        np.testing.assert_allclose(f.solve(b), x, rtol=1e-9)
    assert factor_work(sym)[1] < factor_work(general)[1]  # the entries of the factors
    lu, y = factor_solve(A, b)
    np.testing.assert_allclose(y, x, rtol=1e-9)
    np.testing.assert_allclose(lu.solve(b), y, rtol=1e-12)
    p = np.random.default_rng(1).permutation(A.shape[0])
    np.testing.assert_allclose(PermutedLU(A, p).solve(b), x, rtol=1e-9)


def test_factor_solve_falls_back_where_the_diagonal_cannot_carry_the_pivots():
    """A zero diagonal with a symmetric pattern: without pivoting off the diagonal SuperLU stops or returns nonsense;
    ``factor_solve`` then gives the general factorisation's answer, and ``splu_symmetric`` alone is not to be trusted
    there (it raises, or its solve does not satisfy the system)."""
    import scipy.sparse as sp

    from rebco_ai.linalg.factor import factor_solve, splu_symmetric

    n = 40
    rng = np.random.default_rng(2)
    B = sp.random(n, n, density=0.2, random_state=3, format="csc")
    A = (B + B.T).tolil()
    A.setdiag(0.0)
    A = (A.tocsc() + sp.diags(np.r_[np.zeros(n // 2), 1e-14 * np.ones(n - n // 2)])).tocsc()
    b = rng.standard_normal(n)
    x = np.linalg.solve(A.toarray(), b)
    _, y = factor_solve(A, b)
    np.testing.assert_allclose(y, x, rtol=1e-7, atol=1e-9 * np.abs(x).max())
    try:
        bad = splu_symmetric(A, scale=False, pivot=0.0).solve(b)
        assert not np.all(np.isfinite(bad)) or np.abs(A @ bad - b).max() > 1e-8 * np.abs(b).max()
    except RuntimeError:
        pass


def test_equilibrated_lu_of_a_block_in_mixed_units():
    """Rows and columns many decades apart (volts beside amperes): the scaled LU solves to rounding where the
    matrix as it stands is at the limit of double precision; an empty block solves to nothing."""
    from rebco_ai.linalg.factor import EquilibratedLU

    rng = np.random.default_rng(5)
    n = 12
    A = rng.standard_normal((n, n)) + 4.0 * np.eye(n)
    r, c = 10.0 ** rng.uniform(-8, 8, n), 10.0 ** rng.uniform(-8, 8, n)
    S = r[:, None] * A * c[None, :]
    x = rng.standard_normal(n) / c
    f = EquilibratedLU(S)
    np.testing.assert_allclose(f.solve(S @ x), x, rtol=1e-10)  # cond(A) ~ 10: the scaling takes the 32 decades out
    assert np.abs(f.r[:, None] * S * f.c[None, :]).max() < 2.0  # equilibrated: every row and column near 1
    e = EquilibratedLU(np.zeros((0, 0)))
    assert e.solve(np.zeros(0)).shape == (0,)
