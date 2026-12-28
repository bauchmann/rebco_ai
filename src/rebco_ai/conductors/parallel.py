"""A superconductor with a normal conductor in parallel: the one law of every stabilised conductor.

    |J| = Jc e^(1/n) + g Ec e,      E = Ec e sign J

J is the current in the conductor's own measure (A/m of width for a tape, A for a strand or a cable), Jc its
critical current in the same measure, g the conductance of the metal beside the superconductor per that measure
(S for a sheet: thickness / resistivity; S m for a strand: copper area / resistivity). The first term is what the
superconductor carries at the field E, the second what the metal carries.

Until 0.122.13 this equation was solved in two places with two methods and two conventions: by Newton in ln e in
the sheets' ``PowerLawCu`` and ``Stabilised`` (signed, Ec = 1e-4 V/m), and by 60 bisections in the strands'
``current_sharing`` (of |I|, Ec = 1e-5 V/m). It is the first step of the conductor interface
(``docs/dev/CONDUCTOR_INTERFACE.md``, DECISIONS D70): one solve, signed, with Ec an argument, because Ec belongs to
the definition of the fit's critical current and differs between the two families on purpose.
"""

import numpy as np

__all__ = ["parallel_law"]


def parallel_law(J, Jc, g, n, Ec):
    """(E, dE/dJ, share): the field (V/m, with the sign of J), its slope, and the share of |J| that the
    superconductor carries (1 below Jc, falling to 0 as the metal takes over; what a cut of a Newton update against
    Jc has to measure). Arrays broadcast. Jc = 0 (above Tc) leaves the metal alone; g = 0 the bare power law.

    Newton on ln e from the smaller of the two one-term solutions, at most 40 iterations with the step clipped to 5
    (the sheets' solve since 0.3x, unchanged to the last bit); at J = 0 the field is 0 and so is the slope, the
    superconductor's own slope being infinite there."""
    J, Jc, g = np.broadcast_arrays(np.asarray(J, float), np.asarray(Jc, float), np.asarray(g, float))
    s = g * Ec
    a = np.maximum(np.abs(J), 1e-300)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        e = np.minimum((a / Jc) ** n, a / np.maximum(s, 1e-300))
        le = np.log(np.maximum(e, 1e-300))
        for _ in range(40):
            ee = np.exp(le)
            f = Jc * ee ** (1 / n) + s * ee - a
            df = np.maximum(Jc / n * ee ** (1 / n) + s * ee, 1e-300)
            st = np.clip(f / df, -5, 5)
            le -= st
            if np.max(np.abs(st), initial=0.0) < 1e-12:
                break
        ee = np.exp(le)
        E, dE, share = Ec * np.sign(J) * ee, Ec / (Jc / n * ee ** (1 / n - 1) + s), np.clip(Jc * ee ** (1 / n) / a, 0.0, 1.0)
        gone = (Jc <= 0.0) & (g > 0.0)  # no superconductor left: the metal alone, exactly (not through exp(ln e))
        if np.any(gone):
            E, dE, share = np.where(gone, J / np.where(gone, g, 1.0), E), np.where(gone, 1.0 / np.where(gone, g, 1.0), dE), np.where(gone, 0.0, share)
        return E, dE, share
