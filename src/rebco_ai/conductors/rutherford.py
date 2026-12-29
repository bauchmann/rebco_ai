"""A Rutherford cable as the models see it: its envelope, its strands and their composition, its critical surface.

``Conductor`` is what a coil keeps per block; ``copper_wire`` is the same for a normal-conducting winding. Until
0.121.0 both lived in the reader of ROXIE's files (``roxie.read``), which fills them from a ``.cadata`` file
(``io.roxie.read_cadata``)."""

from dataclasses import dataclass

import numpy as np

from ..coils.cross_section import CableEnvelope

__all__ = ["Conductor", "cable_network", "copper_wire"]


@dataclass(frozen=True)
class Conductor:
    """One row of the CONDUCTOR table with the rows it refers to. Lengths in m."""

    name: str
    cable: CableEnvelope
    strands: int
    strand_diameter: float
    cu_sc: float
    filament_diameter: float
    T: float
    jc: object  # a law of ``materials.lts``, the cable's degradation included; None without a fit
    degradation: float  # fraction
    rrr: float | None = None  # of this conductor's copper, where it is not the coil's
    # The cable's own network (DECISIONS D70, question 4): stored with the cable since 0.122.18, where they were
    # arguments of every ``Coil.dynamics`` call. ROXIE's conductor table does not hold them, so a coil read from an
    # input has None here until ``Coil.with_cable`` sets them; an argument of ``dynamics`` still overrides.
    twist_pitch: float | None = None  # the strands' transposition pitch (m)
    Rc: float | None = None  # crossing contact resistance (ohm); None or 0: no interstrand currents
    Ra: float | None = None  # adjacent contact resistance (ohm)
    # The material fits this conductor is to be computed with, {(material, property): source} of ``materials.cryo``;
    # None: the package's defaults. A conductor read from a ROXIE cable database carries ROXIE's (0.122.31): the
    # default copper of the package is not ROXIE's, and a ROXIE input is to give ROXIE's numbers.
    sources: dict | None = None

    def in_cross_section(self):
        """Points in the turn, the cable's strands (D75)."""
        from .section import StrandPoints

        return StrandPoints(self)

    @property
    def normal(self):
        """No superconductor in it: a copper wire (cu_sc infinite)."""
        return not np.isfinite(self.cu_sc)

    @property
    def area_sc(self):
        """Superconductor in the cable (m^2)."""
        return 0.0 if self.normal else self.strands * 0.25 * np.pi * self.strand_diameter**2 / (1.0 + self.cu_sc)

    @property
    def area_cu(self):
        """Copper in the cable (m^2)."""
        return self.strands * 0.25 * np.pi * self.strand_diameter**2 - self.area_sc


def cable_network(conductor, strands=None):
    """The conductances between the strands of the cable per metre (S m, ``em2d.strands.band_conductance``) from
    the cable's own twist pitch, Rc and Ra; None for a cable without Rc. strands: their number where the model's
    differs from the cable's (a model with fewer points per layer)."""
    from .strand_cables import Rutherford

    return Rutherford.of(conductor).network(strands)


def copper_wire(name, width, thickness, insulation=0.0, T=1.9, rrr=100.0):
    """A solid rectangular copper wire as a ``Conductor``, for normal-conducting windings beside a coil (the coils of an
    ESC discharge): ``width`` x ``thickness`` bare (m), ``insulation`` on every face. One point of a strand model, a
    round wire of the same area to the field model; no superconductor, so it is resistive at any current."""
    d = float(np.sqrt(4.0 * width * thickness / np.pi))
    return Conductor(name, CableEnvelope(float(width), float(thickness), float(thickness), float(insulation), float(insulation)), 1, d, np.inf, 0.0, float(T), None, 0.0, float(rrr))
