"""``linalg.stall.Stall``: the one rule for a Newton iteration that has stopped falling near its tolerance, with the
constants of its two users (the strands' and the striated sheet's), which must stop where their own lines did."""

import warnings

import pytest

from rebco_ai.linalg.stall import Stall, StalledWarning


def test_the_strands_rule_after_four_iterations_within_ten_times_the_tolerance():
    stats = dict(stalled=0)
    s = Stall(below=10.0, rate=0.5, after=4, what="StrandDynamics", stats=stats)
    assert not s.stalled(3, 3.0, 3.1)  # too early
    assert not s.stalled(4, 12.0, 12.5)  # not within ten times the tolerance
    assert not s.stalled(5, 3.0, 7.0)  # still falling: more than halved
    with pytest.warns(StalledWarning, match="StrandDynamics.*stats\\['stalled'\\]"):
        assert s.stalled(6, 3.0, 3.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # said once per model
        assert s.stalled(4, 9.9, 10.5)
    assert stats["stalled"] == s.count == 2


def test_the_striated_sheets_rule_twice_in_a_row_below_a_level_or_with_no_step_length():
    stats = {}
    s = Stall(below=1e-6, rate=0.7, patience=2, what="StriatedSheet", stats=stats)
    s.start()
    assert not s.stalled(0, 0.9e-7, 1e-7, level=1e-7)  # slow once
    assert not s.stalled(1, 0.5e-7, 0.9e-7, level=0.9e-7)  # fell: the count starts again
    assert not s.stalled(2, 0.45e-7, 0.5e-7, level=0.5e-7)
    with pytest.warns(StalledWarning):
        assert s.stalled(3, 1e-9, 0.45e-7, level=0.45e-7, forced=True)  # no step length counts as slow whatever the fall
    s.start()
    assert not s.stalled(0, 0.99e-5, 1e-5, level=1e-5) and not s.stalled(1, 0.99e-5, 1e-5, level=1e-5)  # above the level: never
    assert stats == dict(stalled=1)
