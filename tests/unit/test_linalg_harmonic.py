"""The one frequency-domain solve of the compressed models (``linalg.harmonic.harmonic_solve``)."""

import numpy as np
import pytest
import scipy.sparse as sp

from rebco_ai.linalg.harmonic import harmonic_solve


def test_both_preconditioners_give_the_dense_answer():
    """(R + i w L) x = rhs with L symmetric positive definite and a banded near part: the real preconditioner
    (R + w L_near for both parts) and the complex one (R + i w L_near) reach the dense solution; a factorisation
    of the caller's is used for the real one where given."""
    rng = np.random.default_rng(3)
    n = 120
    d = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    L = 1.0 / (1.0 + d) ** 2  # decays with distance; diagonally dominant
    near = sp.csr_matrix(np.where(d <= 4, L, 0.0))
    R = sp.diags(rng.uniform(0.5, 2.0, n)).tocsr()
    rhs = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    apply_L = lambda v: L @ v
    for w in (0.1, 3.0, 300.0):
        exact = np.linalg.solve(R.toarray() + 1j * w * L, rhs)
        its = {}
        for pre in ("real", "complex"):
            x, its[pre], ok, res = harmonic_solve(R, near, apply_L, w, rhs, tol=1e-11, pre=pre)
            assert ok and res <= 1e-11
            np.testing.assert_allclose(x, exact, rtol=1e-9, atol=1e-9 * np.abs(exact).max())  # residual 1e-11, condition below 1e2
        assert max(its.values()) < 40
    calls = []

    def mine(P):
        calls.append(P.shape)
        return sp.linalg.splu(P)

    x, _, ok, _ = harmonic_solve(R, near, apply_L, 3.0, rhs, tol=1e-11, pre="real", real_factor=mine)
    assert ok and calls == [(n, n)]
    with pytest.raises(ValueError, match="real"):
        harmonic_solve(R, near, apply_L, 3.0, rhs, pre="left")
