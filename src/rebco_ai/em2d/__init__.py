"""Thin-sheet screening-current solver in a 2D cross-section (``model.Model2D``), Cartesian or axisymmetric,
dense, with prescribed circuit currents (``Model2D.run``) or with a circuit network closing the terminals
(``em2d.circuit``, ``Model2D.run_circuit``), and nonlinear iron by FEM-BEM (``em2d.iron``). Compression of
the research code follows (docs/dev/MIGRATION_MAP.md)."""

from .model import MU0, Axisymmetric, Cartesian, Model2D, Sheet

__all__ = ["MU0", "Axisymmetric", "Cartesian", "Model2D", "Sheet"]
