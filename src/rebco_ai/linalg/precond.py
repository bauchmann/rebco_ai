"""A preconditioner that is kept across Newton iterations and time steps, and the rule that replaces it.

Every model of the package solves its Newton systems by GMRES with the factorisation of an EARLIER matrix, and each
had its own code for when that factorisation has aged (``docs/dev/PRECONDITIONER_RULES.md`` lists thirteen rules as
they stood in 0.122.2, with the reason and the measurement behind every constant). This class is that code once.
What the rules have in common is the scheme below; where they differ, the difference is an option with a name, so
that it can be seen, measured against the others on the same case, and removed if it earns nothing
(DECISIONS D59, D67; ``docs/dev/ALGORITHMS.md`` section 10 records each such step).

The scheme. A preconditioner P is built for a key (the time step, or the scheme's coefficient). Before a system is
solved, P is replaced if there is none, if the key has moved by more than ``key_change``, or if it was marked as
aged. The system is solved; the iteration count of P's first solve is its baseline. P has aged when a solve needs
more than max(``refresh``, ``drift`` x baseline) iterations: a count alone would retire a factorisation that needs
that many when new (the striated sheet with rows paid 104 useless factorisations in 140 steps that way, 0.119.1),
and a ratio alone retires one that went from 3 to 5. A solve that fails with an aged P is repeated with a new one;
a solve that fails with a new P is a failure, which the caller must count and report: factorising the same matrix
again cannot help ("a current LU is never refactored", the research code's costliest lesson), and an unconverged
correction that goes back to Newton unnoticed costs more than it saves.

What is deliberately NOT a criterion: the resistive term of the Jacobian. It swings by seventy decades through a
ramp, and replacing on it bought 2 % fewer iterations for four times the factorisations (the parent repository's
notes); in the shielded limit only the step size makes P stale. The drift rule is what catches a resistive state.

The options, and whose rule each is. They do not depend on each other (any combination is a rule):

``baseline``    "converged" (every model since 0.122.4): the count of the first CONVERGED solve. "first": of the
                first solve, converged or not (compressed 3D and the striated sheet until 0.122.3). A first solve
                that fails then leaves a baseline of the whole basis, and the drift rule cannot fire for that P:
                on a 3D ramp with a basis cut to 6 vectors, 686 iterations and 10 failures against 644 and 7 with
                "converged"; where no solve fails the two are the same rule, solve for solve.
``base_floor``  least baseline: 3 (2D and 3D with the near field), 1 (hierarchical), 0 (striated).
``when``        "lazy": an aged P is replaced before the NEXT system, at that system's state (compressed 2D:
                this solve has converged, and the next state is the one worth factorising). "eager": at once, at
                the state just solved (3D, striated).
``gate``        True: an aged P, and one whose key has moved, is replaced only once the iterations it has cost
                beyond its baseline add up to ``patience`` times the work of a new one, in counted multiply-adds
                (compressed 3D since 0.37.0: with a volume conductor a factorisation costs as much as 130
                iterations, and replacing on every change of step was 25 of 31 s of a ramp).
``waste_rule``  True: no drift ratio at all; P has aged once its counted waste reaches the cost of a new one, and
                if ONE system alone wastes that much every later system gets a new P (hierarchical 2D: a
                factorisation costs about one iteration; 349 iterations and 20 s against 528 and 27 s).
``on_fail``     "continue" (every model since 0.122.5): GMRES goes on from the iterate, with a new P where the old
                one was not of this state, and where P was new it goes on once with the same P. The iterations
                already done are not thrown away (striated sheet since 0.119.1: 1971 GMRES and 2 factorisations
                against 9748 and 36 on ten plateau steps, with the two other repairs of that release). "retry":
                with a new P the system is solved again from zero, and a new P that fails is a failure at once
                (compressed 2D and 3D until 0.122.4). On a 3D ramp with failures forced by a short basis or a
                weak preconditioner: 566 iterations and no failure against 644 and 7; 545 and 1 against 750 and
                53; 1322 and 1 against 1740 and 46; where nothing fails the two are the same.
``direct``      (an argument of ``solve``) the dense models, whose new P is the exact factorisation of the matrix
                it is first used for: that system and one after a failure are solved directly. Dense 3D since
                0.21.0 ("the research code's scheme, with the true residual as the stopping test"): aged above
                ``refresh`` = 10 iterations with no ratio (``drift`` = 0) and no rule on the step, which shows
                only as iterations; 19.0 s became 2.9 s at 3117 unknowns when the LU was kept at all (0.37.0).
``retry_needs_good``  True: a P that has never converged is not replaced after a failure (compressed 2D); it is
                kept until the key moves.
"""

__all__ = ["KeptPreconditioner"]


class KeptPreconditioner:
    """See the module text. ``solve(key, build, run, m)`` does one linear solve:

    build() -> (P, cost, iteration_cost): a new preconditioner at the present state, the counted work of making it
    and of one iteration with it (0, 0 where there is no cost model). It may raise; the exception is the caller's.
    run(P, x0) -> (y, iterations, converged): GMRES with P, from zero (x0 None) or from the iterate x0.
    Returns (y, iterations in all, converged). ``built``, ``continued`` and ``failed`` count for the caller's
    statistics; ``new`` says whether the last solve began with a P that had not been used."""

    def __init__(self, refresh=40.0, drift=1.6, key_change=0.3, key_ratio="new/old", baseline="converged", base_floor=3,
                 when="lazy", gate=False, patience=1.0, waste_rule=False, on_fail="retry", retry_needs_good=False, always=False):  # fmt: skip
        if baseline not in ("converged", "first") or when not in ("lazy", "eager") or on_fail not in ("retry", "continue") or key_ratio not in ("new/old", "old/new"):
            raise ValueError("KeptPreconditioner: baseline 'converged' or 'first', when 'lazy' or 'eager', on_fail 'retry' or 'continue', key_ratio 'new/old' or 'old/new'")
        self.refresh, self.drift, self.key_change, self.key_ratio = refresh, drift, key_change, key_ratio
        self.baseline, self.base_floor, self.when, self.gate, self.patience = baseline, base_floor, when, gate, patience
        self.waste_rule, self.on_fail, self.retry_needs_good, self.always = waste_rule, on_fail, retry_needs_good, always
        self.built = self.continued = self.failed = 0
        self.eager_for_good = False  # waste_rule: one system alone has cost a new P
        self.new = False
        self.reset()

    def reset(self):
        """Forget the preconditioner (the model's matrices have changed)."""
        self.P, self.key, self.base, self.used, self.good = None, None, None, 0, 0
        self.cost = self.it_cost = self.waste = 0.0
        self.tired = False

    def worn(self):
        """Whether the iterations beyond the baseline have cost as much as a new preconditioner."""
        return self.waste >= self.patience * self.cost

    def due(self, key):
        """Whether a new preconditioner is made before the next solve."""
        if self.P is None or self.always or self.tired or self.eager_for_good:
            return True
        ratio = key / self.key if self.key_ratio == "new/old" else self.key / key
        return abs(ratio - 1.0) > self.key_change and (self.worn() if self.gate else True)

    def make(self, key, build):
        P, self.cost, self.it_cost = build()
        self.P, self.key, self.base, self.used, self.good, self.waste, self.tired = P, key, None, 0, 0, 0.0, False
        self.built += 1

    def _aged(self, its):
        return its > max(self.refresh, self.drift * self.base)

    def solve(self, key, build, run, m, force=False, direct=None):
        """force: a reason of the caller's to make a new one first (its size changed).
        direct(P) -> y: for a P that is the exact factorisation of the system's own matrix when it is new (the
        dense models). A new P then solves its system directly, without GMRES, and so does the new P made after a
        failure; GMRES runs only with a P of an earlier state."""
        made_now = force or self.due(key)
        if made_now:
            self.make(key, build)
        new = self.new = self.used == 0
        if direct is not None:
            if self.base is None:
                self.base = self.base_floor  # an exact factorisation needs no iteration when new: that is its baseline
            if made_now:  # made for this very matrix (one made at once after an aged solve is of the state before)
                self.used += 1
                return direct(self.P), 0, True
        y, its, ok = run(self.P, None)
        total = its
        self.used += 1
        set_now = self._baseline(its, ok, new)
        if ok:
            self.good += 1
            if not set_now and self.base is not None:
                extra = max(its - self.base, 0) * self.it_cost
                self.waste += extra
                if self.waste_rule:
                    aged = self.waste >= self.cost
                    self.eager_for_good = self.eager_for_good or extra >= self.cost
                else:
                    aged = self._aged(its) and (self.worn() if self.gate else True)
                if aged and self.when == "eager":
                    self.make(key, build)
                elif aged:
                    self.tired = True
            return y, total, True
        # not converged
        if direct is not None:  # the exact factorisation of this matrix
            self.make(key, build)
            self.used, self.base = 1, self.base_floor
            return direct(self.P), total, True
        if self.on_fail == "continue":
            renew = not new and (self.good > 0 or not self.retry_needs_good)
            if renew:
                self.make(key, build)
            y, k, ok = run(self.P, y)
            total += k
            self.continued += int(k > 0 or not ok)
            if renew:  # the new one's baseline is the count of the continuation: there is no whole solve with it yet
                self.used = 1
                self.base = (k if ok else m) if self.baseline == "first" else (max(k, self.base_floor) if ok else None)
                self.good = int(ok)
        elif not new and (self.good > 0 or not self.retry_needs_good):
            self.make(key, build)
            y, k, ok = run(self.P, None)
            total += k
            self.used = 1
            self._baseline(k, ok, True)
            self.good = int(ok)
        if not ok:
            self.failed += 1
        return y, total, bool(ok)

    def _baseline(self, its, ok, new):
        """Set the baseline where this solve is the one that defines it; says whether it did."""
        if self.baseline == "first":
            if new:
                self.base = max(its, self.base_floor)
            return new
        if ok and self.base is None:
            self.base = max(its, self.base_floor)
            return True
        return False
