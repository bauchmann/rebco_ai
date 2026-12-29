"""``linalg.aca``: the one compiled ACA and its three guards against dead rows, on matrices given entry by entry.
That the three operators' factors are bit for bit those of the loops it replaced was checked when it replaced
them (55 arrays of the point, 2D and boundary-element operators, 3.6 million numbers; 0.122.45); what is tested
here is what each guard does, so that the choice between them stays a visible one."""

import numba as nb
import numpy as np
import pytest

from rebco_ai.linalg.aca import CHECK, PROBE, STOP, aca_into, guard_for


@nb.njit(nogil=True)
def _dense(args, i, j):
    return args[0][i, j]


def _aca(A, tol, guard, kmax=None):
    m, n = A.shape
    kmax = min(m, n) if kmax is None else kmax
    U, V = np.zeros((m, kmax)), np.zeros((n, kmax))
    k = aca_into(_dense, (np.ascontiguousarray(A),), 0, m, 0, n, tol, kmax, U, V, guard)
    kk = k if k >= 0 else -k - 1
    return k, U[:, :kk] @ V[:, :kk].T


def _low_rank(rng, m, n, r):
    return rng.standard_normal((m, r)) @ rng.standard_normal((r, n))


def test_a_block_without_dead_rows_is_the_same_under_every_guard_but_check_may_add_crosses():
    rng = np.random.default_rng(0)
    x, y = np.sort(rng.uniform(0.0, 1.0, 60)), np.sort(rng.uniform(3.0, 4.0, 50))
    A = 1.0 / np.abs(x[:, None] - y[None, :])
    (k0, B0), (k1, B1), (k2, B2) = (_aca(A, 1e-8, g) for g in (STOP, PROBE, CHECK))
    assert 0 < k0 == k1 <= k2 <= k0 + 2 and np.array_equal(B0, B1)
    for B in (B0, B2):
        assert np.linalg.norm(B - A) < 1e-7 * np.linalg.norm(A)


def test_dead_rows_at_the_start():
    """Six rows on which the block vanishes, then rank 3: STOP gives the block up at once (its caller stores it
    exactly), PROBE and CHECK find a live row and its crosses (one more than the rank: the cross that shows nothing is left)."""
    rng = np.random.default_rng(1)
    A = np.vstack([np.zeros((6, 40)), _low_rank(rng, 30, 40, 3)])
    assert _aca(A, 1e-10, STOP)[0] == -1
    for g in (PROBE, CHECK):
        k, B = _aca(A, 1e-10, g)
        assert 3 <= k <= 4 and np.linalg.norm(B - A) < 1e-9 * np.linalg.norm(A)
    for g in (PROBE, CHECK):  # a block that is zero altogether is done with no cross
        assert _aca(np.zeros((12, 9)), 1e-10, g)[0] == 0


def test_a_sub_block_that_partial_pivoting_never_visits_is_found_by_check_alone():
    """Two sub-blocks that share no row and no column (the double layer between two pairs of flat faces): the
    pivots stay in the one the first row lies in, its crosses meet the stopping test, and the other is left out
    whole. CHECK looks at 16 unused rows in full before it accepts, and goes on."""
    rng = np.random.default_rng(2)
    A = np.zeros((64, 64))
    A[:32, :32], A[32:, 32:] = _low_rank(rng, 32, 32, 2), _low_rank(rng, 32, 32, 2)
    k, B = _aca(A, 1e-10, PROBE)
    assert 2 <= k <= 3 and np.linalg.norm(B - A) > 0.3 * np.linalg.norm(A)  # half the block is missing, and it says converged
    k, B = _aca(A, 1e-10, CHECK)
    assert 4 <= k <= 6 and np.linalg.norm(B - A) < 1e-9 * np.linalg.norm(A)


def test_not_converged_is_told_with_the_crosses_taken():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((20, 20))
    k, B = _aca(A, 1e-12, PROBE, kmax=5)
    assert k == -6 and np.linalg.matrix_rank(B) == 5


def test_the_switch_of_the_measurement(monkeypatch):
    monkeypatch.delenv("REBCO_AI_ACA_GUARD", raising=False)
    assert guard_for(STOP) == STOP and guard_for(CHECK) == CHECK
    monkeypatch.setenv("REBCO_AI_ACA_GUARD", "check")
    assert guard_for(STOP) == CHECK and guard_for(PROBE) == CHECK
    monkeypatch.setenv("REBCO_AI_ACA_GUARD", "strongest")
    with pytest.raises(ValueError, match="stop, probe or check"):
        guard_for(STOP)
