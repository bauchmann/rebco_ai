"""A Rutherford cable as the models see it: its envelope, its strands and their composition, its critical surface.

``Conductor`` is what a coil keeps per block; ``copper_wire`` is the same for a normal-conducting winding. Until
0.121.0 both lived in the reader of ROXIE's files (``roxie.read``), which fills them from a ``.cadata`` file
(``io.roxie.read_cadata``)."""

from dataclasses import dataclass

import numpy as np

from ..coils.cross_section import CableEnvelope

__all__ = ["Conductor", "copper_wire"]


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


def copper_wire(name, width, thickness, insulation=0.0, T=1.9, rrr=100.0):
    """A solid rectangular copper wire as a ``Conductor``, for normal-conducting windings beside a coil (the coils of an
    ESC discharge): ``width`` x ``thickness`` bare (m), ``insulation`` on every face. One point of a strand model, a
    round wire of the same area to the field model; no superconductor, so it is resistive at any current."""
    d = float(np.sqrt(4.0 * width * thickness / np.pi))
    return Conductor(name, CableEnvelope(float(width), float(thickness), float(thickness), float(insulation), float(insulation)), 1, d, np.inf, 0.0, float(T), None, 0.0, float(rrr))
