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
