"""Coil geometry, whatever the cable is made of: the envelope of a cable, and where the turns of a coil put it."""

from .coil import Coil, CrossSection, Magnet, NotSupported
from .cross_section import (
    CableEnvelope,
    Turn,
    arc_layer,
    cos_theta_block,
    line_field,
    line_harmonics,
    sheets_of,
)
from .magnet3d import Magnet3D
from .paths import CantedCosTheta, FlaredRacetrack, Spline, Straight
from .winding import Pancake, Racetrack, Winding

__all__ = ["CableEnvelope", "CantedCosTheta", "Coil", "CrossSection", "FlaredRacetrack", "Magnet", "Magnet3D", "NotSupported", "Pancake", "Racetrack", "Spline", "Straight", "Turn", "Winding", "arc_layer", "cos_theta_block", "line_field", "line_harmonics", "sheets_of"]
