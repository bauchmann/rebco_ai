"""The kept preconditioner and its replacement rule (``linalg.precond.KeptPreconditioner``): the scheme, and each
option that carries a model's own rule, on scripted iteration counts. That the models behave as before with it is
checked by their own tests; here the rule itself is pinned, constant by constant."""

import pytest

from rebco_ai.linalg.precond import KeptPreconditioner


class Script:
    """build() numbers the preconditioners; run() returns the next scripted (iterations, converged)."""

    def __init__(self, counts, cost=0.0, it_cost=0.0):
        self.counts, self.n, self.cost, self.it_cost, self.used, self.starts = list(counts), 0, cost, it_cost, [], []

    def build(self):
        self.n += 1
        return self.n, self.cost, self.it_cost

    def run(self, P, x0):
        its, ok = self.counts.pop(0)
        self.used.append(P)
        self.starts.append(x0)
        return ("y", P), its, ok


def drive(kept, script, keys, m=200):
    out = []
    for key in keys:
        _, its, ok = kept.solve(key, script.build, script.run, m)
        out.append((its, ok))
    return out


def test_aged_on_count_and_ratio_lazily():
    """Compressed 2D: retired once a solve needs more than max(refresh, drift x baseline), at the NEXT system."""
    s = Script([(10, True), (15, True), (39, True), (41, True), (12, True)])
    k = KeptPreconditioner(refresh=40, drift=1.6, baseline="converged", when="lazy")
    drive(k, s, [1.0] * 5)
    assert s.used == [1, 1, 1, 1, 2] and k.base == 12  # 39 > 16 but not > 40: kept; 41: aged, replaced before the next
    s = Script([(50, True), (70, True), (81, True), (50, True)])
    k = KeptPreconditioner(refresh=40, drift=1.6, baseline="converged", when="lazy")
    drive(k, s, [1.0] * 4)
    assert s.used == [1, 1, 1, 2]  # one that needs 50 when new is not retired at 70 (the striated sheet's 104 useless ones)


def test_key_change_and_its_two_ratios():
    s = Script([(5, True)] * 4)
    k = KeptPreconditioner(key_change=0.3)
    drive(k, s, [1.0, 1.29, 1.31, 1.0])
    assert s.used == [1, 1, 2, 2]  # 1.0 / 1.31 - 1 = -0.24: kept
    s = Script([(5, True)] * 3)
    k = KeptPreconditioner(key_change=0.2, key_ratio="old/new")
    drive(k, s, [1.0, 1.24, 0.8])
    assert s.used == [1, 1, 2]  # old/new: 1/1.24 - 1 = -0.19 kept; 1/0.8 - 1 = 0.25 replaced


def test_baseline_first_or_converged_and_the_floor():
    s = Script([(200, False), (200, False), (30, True), (60, True)])
    k = KeptPreconditioner(baseline="first", base_floor=3, when="eager", refresh=15)
    out = drive(k, s, [1.0, 1.0, 1.0])
    # a new one that fails is a failure and is kept, with a baseline of 200; the next failure replaces it and solves again
    assert out == [(200, False), (230, True), (60, True)] and s.used == [1, 1, 2, 2] and k.failed == 1
    assert k.built == 3 and k.base is None  # 60 > max(15, 1.6 x 30): aged, and replaced at once (eager)
    s = Script([(1, True), (4, True), (2, True)])
    k = KeptPreconditioner(baseline="converged", base_floor=3, refresh=0, drift=1.0)
    drive(k, s, [1.0] * 3)
    assert k.base == 3 and s.used == [1, 1, 2]  # floor 3: 4 > 3 has aged


def test_gate_keeps_an_aged_one_until_it_has_cost_a_new_one():
    """Compressed 3D: counted work. A factorisation worth 100 iterations is not replaced for a change of step or
    for drift until the extra iterations add up to it."""
    s = Script([(10, True), (40, True), (40, True), (40, True), (40, True), (10, True)], cost=100.0, it_cost=1.0)
    k = KeptPreconditioner(baseline="first", when="eager", gate=True, refresh=15, patience=1.0)
    drive(k, s, [1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    assert s.used == [1, 1, 1, 1, 1, 2]  # waste 30, 60, 90, 120: replaced (at once) after the fifth solve
    s = Script([(10, True), (40, True), (10, True)], cost=100.0, it_cost=1.0)
    k = KeptPreconditioner(baseline="first", when="eager", gate=True, refresh=15, patience=0.0)
    drive(k, s, [1.0, 1.0, 1.0])
    assert s.used == [1, 1, 2]  # patience 0: the rule without a cost model


def test_waste_rule_and_the_switch_for_good():
    """Hierarchical 2D: aged by counted waste; one system that alone wastes a factorisation switches keeping off."""
    s = Script([(2, True), (3, True), (3, True), (2, True), (9, True), (2, True), (2, True)], cost=1.5, it_cost=1.0)
    k = KeptPreconditioner(baseline="converged", base_floor=1, waste_rule=True)
    drive(k, s, [1.0] * 7)
    assert s.used == [1, 1, 1, 2, 2, 3, 4] and k.eager_for_good  # waste 1, 2 -> new; 7 at once -> a new one every time


def test_failure_retry_from_zero_and_one_that_never_converged():
    s = Script([(8, True), (200, False), (9, True)])
    k = KeptPreconditioner(on_fail="retry")
    out = drive(k, s, [1.0, 1.0])
    assert out[1] == (209, True) and s.used == [1, 1, 2] and s.starts == [None, None, None] and k.failed == 0
    s = Script([(200, False), (200, False), (200, False)])
    k = KeptPreconditioner(on_fail="retry", retry_needs_good=True)
    out = drive(k, s, [1.0, 1.0, 1.0])
    assert s.used == [1, 1, 1] and k.failed == 3 and k.built == 1  # never converged: not factorised again


def test_failure_continue_from_the_iterate():
    """Striated sheet: GMRES goes on from where it stopped, with a new one only if the old was not of this state."""
    s = Script([(200, False), (40, True), (30, True), (200, False), (25, True), (20, True)])
    k = KeptPreconditioner(on_fail="continue", baseline="first", base_floor=0, when="eager", refresh=60)
    out = drive(k, s, [1.0, 1.0, 1.0, 1.0])
    assert out == [(240, True), (30, True), (225, True), (20, True)]
    assert s.used == [1, 1, 1, 1, 2, 2] and s.starts[1] == ("y", 1) and s.starts[4] == ("y", 1)
    assert k.continued == 2 and k.failed == 0 and k.base == 25  # after a new one in a continuation: its count


def test_always_force_reset_and_bad_options():
    s = Script([(5, True)] * 5)
    k = KeptPreconditioner(always=True)
    drive(k, s, [1.0] * 2)
    assert s.used == [1, 2]
    k.always = False
    k.solve(1.0, s.build, s.run, 200, force=True)
    k.reset()
    k.solve(1.0, s.build, s.run, 200)
    assert s.used == [1, 2, 3, 4] and k.built == 4
    with pytest.raises(ValueError):
        KeptPreconditioner(when="sometimes")


def test_a_build_that_fails_leaves_the_old_one():
    s = Script([(5, True), (5, True)])
    k = KeptPreconditioner()
    k.solve(1.0, s.build, s.run, 200)

    def broken():
        raise RuntimeError("singular")

    with pytest.raises(RuntimeError):
        k.solve(2.0, broken, s.run, 200)
    assert k.P == 1 and k.key == 1.0


def test_the_options_do_not_depend_on_each_other():
    """0.122.4. The baseline at the first converged solve together with the cost gate and the eager replacement (the
    compressed 3D model's rule since then): where no solve fails it is the rule with the baseline at the first solve,
    solve for solve; and a new preconditioner whose first solve FAILS no longer gets a baseline of the whole basis,
    which had switched the drift rule off for it."""
    counts = [(10, True), (40, True), (40, True), (40, True), (40, True), (10, True)]
    used = []
    for baseline in ("first", "converged"):
        s = Script(counts, cost=100.0, it_cost=1.0)
        k = KeptPreconditioner(baseline=baseline, when="eager", gate=True, refresh=15)
        drive(k, s, [1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
        used.append(s.used)
    assert used[0] == used[1] == [1, 1, 1, 1, 1, 2]
    counts = [(200, False), (20, True), (50, True), (20, True)]
    s = Script(counts)
    k = KeptPreconditioner(baseline="first", base_floor=3, when="eager", refresh=15)
    drive(k, s, [1.0] * 4)
    assert s.used == [1, 1, 1, 1] and k.base == 200  # 50 is not above 1.6 x 200: kept for ever
    s = Script(counts)
    k = KeptPreconditioner(baseline="converged", base_floor=3, when="eager", refresh=15)
    drive(k, s, [1.0] * 4)
    assert s.used == [1, 1, 1, 2]  # baseline 20 from the first converged solve: 50 has aged


def test_direct_for_an_exact_factorisation():
    """The dense models: a P made for this matrix solves it directly; GMRES runs with a P of an earlier state, which
    has aged above ``refresh`` iterations whatever it needed before, and a failure is solved directly by a new one."""
    s = Script([(4, True), (11, True), (3, True), (200, False), (2, True)])
    k = KeptPreconditioner(refresh=10.0, drift=0.0, key_change=float("inf"), base_floor=0, when="eager")
    direct = lambda P: ("direct", P)
    out = [k.solve(1.0, s.build, s.run, 30, direct=direct) for _ in range(6)]
    assert [o[0] for o in out] == [("direct", 1), ("y", 1), ("y", 1), ("y", 2), ("direct", 3), ("y", 3)]
    assert [o[1] for o in out] == [0, 4, 11, 3, 200, 2] and all(o[2] for o in out)
    assert s.used == [1, 1, 2, 2, 3] and k.built == 3 and k.failed == 0  # 11 > 10: a new one at once, used by GMRES next


def test_a_budget_of_iterations_and_no_rule_on_the_key():
    """Dense 2D: the waste rule in iterations (cost = the budget, one iteration = 1), without its "for good"
    part and without a rule on the key: kept until it has cost the budget more than when new, replaced lazily."""
    opts = dict(refresh=0.0, drift=0.0, key_change=float("inf"), baseline="converged", base_floor=0, when="lazy", waste_rule=True, for_good=False)
    s = Script([(2, True), (22, True), (2, True), (31, True), (3, True), (9, True)], cost=50.0, it_cost=1.0)
    k = KeptPreconditioner(**opts)
    drive(k, s, [1.0, 5.0, 0.01, 1.0, 1.0, 1.0])  # the key moves by factors: no matter
    assert s.used == [1, 1, 1, 1, 1, 2] and k.base == 9  # 20 + 0 + 29 = 49 < 50: kept; + 1 = 50: replaced before the next
    s = Script([(2, True), (22, True), (32, True), (3, True)], cost=50.0, it_cost=1.0)
    k = KeptPreconditioner(**opts)
    drive(k, s, [1.0] * 4)
    assert s.used == [1, 1, 1, 2]  # 20 + 30 = 50 >= 50: replaced before the next system
    # one system that costs the whole budget does not switch to a new one per system (for_good=False) ...
    s = Script([(2, True), (60, True), (2, True), (3, True), (3, True)], cost=50.0, it_cost=1.0)
    k = KeptPreconditioner(**opts)
    drive(k, s, [1.0] * 5)
    assert s.used == [1, 1, 2, 2, 2] and not k.eager_for_good
    # ... as it does with the hierarchical preconditioner's rule
    s = Script([(2, True), (60, True), (2, True), (3, True), (3, True)], cost=50.0, it_cost=1.0)
    k = KeptPreconditioner(**{**opts, "for_good": True})
    drive(k, s, [1.0] * 5)
    assert s.used == [1, 1, 2, 3, 4]


def test_a_new_one_that_is_not_trusted_is_dropped():
    """Dense 2D: a new single-precision inverse that fails, or needs more than ``trust`` iterations, is dropped and
    the solve returns as not converged (the caller solves directly); an aged one that fails is replaced first."""
    s = Script([(9, True), (8, True), (40, False), (3, True), (40, False), (12, True)])
    k = KeptPreconditioner(on_fail="retry", trust=8, base_floor=0, key_change=float("inf"), refresh=1000)
    out = drive(k, s, [1.0] * 4)
    # 9 > 8: dropped; a new one at 8 is kept; it fails later: a new one, from zero, accepted at 3;
    # it fails: a new one needs 12 > 8 and is dropped as well
    assert out == [(9, False), (8, True), (43, True), (52, False)]
    assert s.used == [1, 2, 2, 3, 3, 4] and s.starts == [None] * 6 and k.P is None and k.failed == 2 and k.built == 4

    class NoInverse(Script):
        def build(self):
            self.n += 1
            return None, 0.0, 0.0

        def run(self, P, x0):
            assert P is None
            return None, 0, False

    s = NoInverse([])
    k = KeptPreconditioner(on_fail="retry", trust=8)
    assert k.solve(1.0, s.build, s.run, 40) == (None, 0, False) and k.P is None and k.failed == 1


def test_a_new_one_is_judged_too_where_asked():
    """Heat conduction: aged above 25 iterations whether new or not; a new one made after a failure as well."""
    opts = dict(refresh=25.0, drift=0.0, key_change=float("inf"), base_floor=0, when="lazy", on_fail="retry")
    s = Script([(30, True), (30, True), (5, True), (60, False), (26, True), (4, True)])
    k = KeptPreconditioner(judge_new=True, **opts)
    out = drive(k, s, [1.0] * 5)
    # 30 > 25 when new: replaced before the next; again; 5: kept; it fails: a new one, 26 > 25: replaced again
    assert s.used == [1, 2, 3, 3, 4, 5] and out[3] == (86, True) and k.built == 5
    s = Script([(30, True), (30, True), (5, True), (60, False), (26, True), (4, True)])
    k = KeptPreconditioner(judge_new=False, **opts)
    drive(k, s, [1.0] * 5)
    assert s.used == [1, 1, 2, 2, 3, 3]  # a new one's count is its baseline, no verdict: 30 is judged at its second solve
