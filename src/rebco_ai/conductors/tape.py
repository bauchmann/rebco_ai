"""A coated-conductor tape as one object: the first conductor type of the conductor interface.

``docs/dev/CONDUCTOR_INTERFACE.md`` (agreed, DECISIONS D70): a model is given conductors and asks each the same
questions, so that it need not know which superconductor it holds. ``Tape`` answers them for a tape from what the
package already has: a sheet law (``conductors.sheet``) for the critical current and the electric field, and a layup
(``materials.thermal.Layup``) for heat. It holds no new physics and changes no number: a model given a ``Tape`` works
with the tape's law exactly as if it had been given the law.

Units are the tape's own measure: the sheet current density K in A/m of width, the critical one Kc likewise, the
conductance of the metal in parallel in S. The field is given in the tape's frame, ``Bt`` along its face and ``Bn``
normal to it (T); ``T`` is an array per element, or None for the law's own temperature, and never an attribute.
"""

import numpy as np

from . import sheet as _sheet
from .parallel import parallel_law

__all__ = ["Tape", "heat_of", "law_of"]


class Tape:
    """law: a sheet law (``PowerLaw``, ``PowerLawCu``, ``Stabilised``, ``PowerLawFitN``, or ``Ohmic`` / ``OhmicT`` for a
    tape without superconductor). layup: its ``materials.thermal.Layup``, for the heat model (optional: a field
    model alone does not ask). width (m) and name: for reports and for the cables that will hold tapes."""

    def __init__(self, law, layup=None, width=None, name="tape"):
        self.law, self.layup, self.width, self.name = law, layup, width, name

    # 1. the critical current
    def critical(self, Bt, Bn, T=None):
        """Kc (A/m of width) at the field and temperature."""
        return self.law.kc(Bt, Bn, T)

    @property
    def n(self):
        """The exponent of the power law, None for a tape without superconductor or with an n that follows the field."""
        return getattr(self.law, "n", None)

    @property
    def Ec(self):
        """The electric-field criterion of the tape's critical current (V/m); None without superconductor."""
        return getattr(self.law, "Ec", None)

    # 2. the electric field
    def electric_field(self, K, Bt, Bn, T=None):
        """(E, dE/dK, share): the field along the tape (V/m), its slope, and the share of K that the superconductor
        carries (1 without metal in parallel, 0 for a tape without superconductor)."""
        K = np.asarray(K, float)
        law = self.law
        kc = law.kc(Bt, Bn, T)
        aux = law.aux(Bt, Bn, T) if hasattr(law, "aux") else None
        E, dE = law.E(K, kc, aux)
        if not isinstance(law, _sheet.PowerLaw):
            return E, dE, np.zeros(np.shape(K))
        g = _sheet.parallel_conductance(law, aux)
        if np.all(np.asarray(g) == 0.0) or getattr(law, "n", None) is None:
            return E, dE, np.ones(np.shape(K))
        return E, dE, parallel_law(K, kc, g, law.n, law.Ec)[2]

    # 3. magnetisation
    def magnetisation(self):
        """None: a tape's screening currents are what the sheet model solves for, not a law of the conductor."""
        return

    # 4. heat
    def heat(self):
        """The layup's law for the heat model (cv, h, T_of_h, k, k_perp)."""
        if self.layup is None:
            raise ValueError(f"{self.name}: no layup was given, so the tape has no heat capacity or conduction to offer")
        return self.layup

    # 6. in a cross-section (D75)
    def in_cross_section(self):
        """One line of sheet across the turn."""
        from .section import SheetLines

        return SheetLines(self, 1, True)

    def depends_on_field(self):
        return _sheet.depends_on_field(self.law)

    def info(self):
        d = dict(type="Tape", name=self.name, width=self.width, law=self.law.info() if hasattr(self.law, "info") else type(self.law).__name__)
        if self.layup is not None:
            d["layup"] = getattr(self.layup, "name", type(self.layup).__name__)
        return d


def heat_of(conductor, what="the sheet"):
    """(thermal law, thickness in m) of a conductor that brings its own layup: what a quench model takes where no
    thermal law was given beside it (DECISIONS D70: the conductor answers for its heat)."""
    if not isinstance(conductor, Tape) or conductor.layup is None:
        raise ValueError(f"{what} was given as a bare law or as a Tape without a layup: give the thermal law and the thickness, or Tape(law, layup)")
    return conductor.layup, float(conductor.layup.t)


def law_of(conductor):
    """The sheet law a field model computes with: the tape's, or the object itself where a bare law was given (the
    smallest conductor, which every script written before the interface uses and which stays valid)."""
    return conductor.law if isinstance(conductor, Tape) else conductor
