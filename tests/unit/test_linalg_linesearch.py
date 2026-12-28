"""The one backtracking line search (``linalg.linesearch``; ALGORITHMS.md dup. 19)."""

from rebco_ai.linalg.linesearch import backtrack


def test_halves_until_the_test_is_met():
    tried = []
    f = lambda lam: tried.append(lam) or (lam - 0.2) ** 2
    lam, val, ok = backtrack(f, lambda lam, v: v < 0.01, 1.0, 12)
    assert (lam, ok) == (0.25, True) and tried == [1.0, 0.5, 0.25] and val == (0.25 - 0.2) ** 2


def test_the_last_length_tried_is_returned_when_none_is_accepted():
    """After ``halvings`` trials, or at the first length below ``lam_min``: the value is that of the length
    returned, never of one that was not tried (two of the seven copies this replaced applied half of it)."""
    tried = []
    f = lambda lam: tried.append(lam) or lam
    lam, val, ok = backtrack(f, lambda lam, v: False, 1.0, 4)
    assert (lam, val, ok) == (0.125, 0.125, False) and len(tried) == 4
    tried.clear()
    lam, val, ok = backtrack(f, lambda lam, v: False, 1.0, 64, lam_min=0.02)
    assert (lam, val, ok) == (1.0 / 64, 1.0 / 64, False) and len(tried) == 7  # 1/64 is the first below 0.02
    assert backtrack(f, lambda lam, v: True, 0.3, 12) == (0.3, 0.3, True)  # a start that is not 1: the cut against Kc
