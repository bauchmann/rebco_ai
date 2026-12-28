"""``linalg.fixedpoint.alternate``: the one loop behind the three couplings of field and heat (ALGORITHMS dup. 32)."""

import numpy as np

from rebco_ai.linalg.fixedpoint import alternate


def test_the_three_ways_an_alternation_ends():
    """x = cos(x) by alternation: agreed after the passes a contraction of 0.67 needs for 1e-6 (34), with
    the value the fixed point; too few passes are reported as "not agreed" with the last answer, never decided
    here; a first solver that fails ends the loop with the value it was given."""
    calls = []

    def step(x):
        calls.append(x)
        return ("result", len(calls)), float(np.cos(x))

    close = lambda new, old: abs(new - old) < 1e-6
    res, x, passes, state = alternate(1.0, step, close, 100)
    assert state == "agreed" and abs(x - 0.7390851332) < 2e-6 and passes == len(calls) == 34 and res == ("result", 34)
    res, x4, passes, state = alternate(1.0, step, close, 4)
    assert state == "not agreed" and passes == 4 and x4 == np.cos(np.cos(np.cos(np.cos(1.0))))
    res, x, passes, state = alternate(1.0, lambda x: ("broken", None), close, 4)
    assert (res, x, passes, state) == ("broken", 1.0, 1, "failed")
