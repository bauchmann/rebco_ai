"""The fixed point between two solvers that each need the other's answer: a field step that needs the temperatures
and a heat step that needs the field step's losses (ALGORITHMS N12, N15; dup. 32).

Until 0.122.25 the loop was written three times, in ``Model2D._coupled``, ``Model3D._coupled`` and
``quench.strands.StrandQuench.step``, with "no hook in common": the same passes, and three answers to what happens
when they do not agree (2D: accepted and not counted; 3D: accepted and counted; strands: an error). The loop is here
once; what a model does with a fixed point that did not converge stays the model's own rule, because the three
rules belong to three tolerances (0.05 K absolute on sheets, whose step control then limits the temperature's move
per step; 1e-3 relative on the cables of a magnet, where a wrong temperature at the onset of a quench is a wrong
quench), and it is reported to the caller, never decided here."""

__all__ = ["alternate"]


def alternate(guess, step, agree, max_iter):
    """Alternate until the second solver's answer agrees with what the first was given.

    guess: the first value handed to the first solver (the predicted temperatures).
    step(value) -> (result, new_value): one pass, the first solver at ``value`` and then the second on its result.
        new_value None: the first solver failed; the loop ends at once.
    agree(new_value, value) -> bool.
    Returns (result, value, passes, state): state is "agreed", "not agreed" (max_iter passes made; ``value`` is the
    last answer) or "failed" (``value`` is what the failed pass was given)."""
    value, result = guess, None
    for k in range(max_iter):
        result, new = step(value)
        if new is None:
            return result, value, k + 1, "failed"
        done = agree(new, value)
        value = new
        if done:
            return result, value, k + 1, "agreed"
    return result, value, max_iter, "not agreed"
