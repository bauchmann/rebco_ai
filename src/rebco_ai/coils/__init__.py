"""Coil geometry, whatever the cable is made of: the envelope of a cable, and where the turns of a coil put it."""

from .cct import CCT, cct_amplitudes, elliptic_amplitudes, elliptic_transfer, perpendicular_radius
from .coil import Coil, CrossSection, Magnet, NotSupported
from .cos_theta import CosThetaEnd, CosThetaTurn, cos_theta_block_end, cos_theta_end
from .cross_section import (
    CableEnvelope,
    Turn,
    arc_layer,
    cos_theta_block,
    line_field,
    line_harmonics,
    sheets_of,
)
from .field3d import WindingField
from .joined import Joined, Reversed, cloverleaf
from .magnet3d import Magnet3D
from .mandrel import CylinderCurve, optimise_end, strain_measure, u_turn, uni_layer, uni_layer_angles
from .paths import CantedCosTheta, FlaredRacetrack, Route, Spline, Straight
from .strip import BezierStrip, bezier_between, bezier_elevate, strip_frame
from .winding import Pancake, Racetrack, Winding

__all__ = ["CCT", "BezierStrip", "CableEnvelope", "CantedCosTheta", "Coil", "CosThetaEnd", "CosThetaTurn", "CrossSection", "CylinderCurve", "FlaredRacetrack", "Joined", "Magnet", "Magnet3D", "NotSupported", "Pancake", "Racetrack", "Reversed", "Route", "Spline", "Straight", "Turn", "Winding", "WindingField", "arc_layer", "bezier_between", "bezier_elevate", "cct_amplitudes", "cloverleaf", "cos_theta_block", "cos_theta_block_end", "cos_theta_end", "elliptic_amplitudes", "elliptic_transfer", "line_field", "line_harmonics", "optimise_end", "perpendicular_radius", "sheets_of", "strain_measure", "strip_frame", "u_turn", "uni_layer", "uni_layer_angles"]
