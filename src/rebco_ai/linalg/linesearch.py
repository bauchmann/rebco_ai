"""The one backtracking line search of the Newton iterations: halve the step until a test is met.

Seven Newton loops each wrote these four lines out (``docs/dev/ALGORITHMS.md`` dup. 19): the sheets in 2D with
prescribed currents and with a circuit, the sheets in 3D, the striated sheet, the iron in 2D and in 3D, the heat
model, the round strands. They differ in what they test and in how far they go, and each of those differences
has a reason that stays with its caller:

- the sheets (2D, 3D) and the iron in 2D ask for a SUFFICIENT decrease of the residual norm, (1 - 1e-4 lam) f0,
  and the 2D ones take the last trial whatever it gives after 12 (10) halvings; the 3D sheets instead report that no
  step length lowers the residual, which there means that the direction is no descent direction with Kc following
  (the Jacobian leaves dKc/dx out) and sends the step back to passes with Kc held;
- the 2D sheets with a circuit accept the first trial while the circuit's linear constraints are open: the search
  watches the field equations only and would cut a step that the constraints need whole;
- the iron in 3D, the heat model and the round strands ask for ANY decrease (the heat model: not above the old
  residual, or below its tolerance), and stop at a smallest step (1e-3, 0.02) rather than after a count;
- the striated sheet measures the trial with the ITERATE's scales, since the residuals' own scales move with the
  state, and goes down to 1e-4.

So the test is an argument, and so are the number of halvings and the smallest step. What is shared is the loop
and its two ends, which the copies had begun to get differently wrong: after the last halving two of them applied a
step length that had never been tried (they still do, by ``lam *= 0.5`` at the caller, where it is visible).
"""

__all__ = ["backtrack"]


def backtrack(trial, accept, lam=1.0, halvings=12, lam_min=0.0):
    """Try the step lengths lam, lam / 2, lam / 4, ... until one is accepted.

    trial: lam -> anything (the state and residual at x + lam dx, or just a norm); accept: (lam, that) -> bool.
    At most ``halvings`` trials; none below ``lam_min`` (a trial AT a length below it is the last).
    Returns (lam, the last trial's value, accepted). Not accepted means that the value is that of the last length
    tried, which is the one returned: the caller decides whether to take it, as most do, or to do something else."""
    val = None
    for k in range(int(halvings)):
        val = trial(lam)
        if accept(lam, val):
            return lam, val, True
        if k == halvings - 1 or lam < lam_min:
            break
        lam *= 0.5
    return lam, val, False
