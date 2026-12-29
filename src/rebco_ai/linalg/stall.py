"""One rule for a Newton iteration that has stopped falling near its tolerance (REORGANISATION dup. 27).

Two iterations accept an iterate that is not converged by their own test: the strands' (the magnetisation law's
slope is a difference of two evaluations and its kinks are real, so the residual stops within a few times the
tolerance) and the striated sheet's (what is left of a small residual is the rounding of the cells' own solves
in a macro residual whose large terms cancel). Each had its own lines for it; one counted in silence. The rule
is the same with different numbers, and it lives here so that it is counted and said in one way:

    an iteration has stalled when, ``patience`` times in a row, the measure it stops on is at most ``below``
    and has not fallen under ``rate`` times its value one iteration before (or the caller says the step could
    not be taken: ``forced``), not counting the first ``after`` iterations.

``Model2D`` and ``Model3D`` have no such rule on purpose: they stop on the size of the update, and a step whose
iteration does not converge is redone with a shorter time step, which is always available to them. The two
models here have states for which no shorter step helps (a kink of the law, a rounding floor).
"""

import warnings


class StalledWarning(UserWarning):
    """A Newton iteration was accepted without reaching its tolerance (``linalg.stall.Stall``)."""


class Stall:
    """below, rate, patience, after: see the module's text. ``what``: the model, for the warning. The first
    stall of an object warns (``StalledWarning``, with the measure and the bound); every one is counted in
    ``count`` and, where ``stats`` is given, in ``stats["stalled"]``."""

    def __init__(self, below, rate, patience=1, after=0, what="Newton", stats=None):
        self.below, self.rate, self.patience, self.after, self.what, self.stats = float(below), float(rate), int(patience), int(after), what, stats
        self.count, self._slow = 0, 0

    def start(self):
        """At the start of an iteration."""
        self._slow = 0

    def stalled(self, it, size, last, level=None, forced=False):
        """True when the iteration has stalled at iteration ``it`` (from 0): ``size`` the measure now, ``last`` one
        iteration before, ``level`` the value compared with ``below`` (default ``size``)."""
        level = size if level is None else level
        slow = it >= self.after and level <= self.below and (forced or size > self.rate * last)
        self._slow = self._slow + 1 if slow else 0
        if self._slow < self.patience:
            return False
        self.count += 1
        if self.stats is not None:
            self.stats["stalled"] = self.stats.get("stalled", 0) + 1
        if self.count == 1:
            warnings.warn(f"{self.what}: a Newton iteration stopped falling at {size:.3g} (accepted at or below {self.below:g}; converged is "
                          "stated with the model) and its iterate was accepted. Every such step is counted in stats['stalled']; this is said once per model.",
                          StalledWarning, stacklevel=3)  # fmt: skip
        return True
