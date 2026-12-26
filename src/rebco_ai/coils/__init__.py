"""Coil geometry, whatever the cable is made of: the envelope of a cable, and where the turns of a coil put it."""

from .coil import Coil, Magnet, NotSupported
from .cross_section import (
    CableEnvelope,
    Turn,
    arc_layer,
    cos_theta_block,
    line_field,
    line_harmonics,
    sheets_of,
)

__all__ = ["CableEnvelope", "Coil", "Magnet", "NotSupported", "Turn", "arc_layer", "cos_theta_block", "line_field", "line_harmonics", "sheets_of"]
