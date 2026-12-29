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
from .winding import Pancake, Racetrack, Winding

__all__ = ["CableEnvelope", "Coil", "CrossSection", "Magnet", "NotSupported", "Pancake", "Racetrack", "Turn", "Winding", "arc_layer", "cos_theta_block", "line_field", "line_harmonics", "sheets_of"]
