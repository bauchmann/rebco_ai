"""Thin-sheet screening-current solver in a 2D cross-section (``model.Model2D``). Cartesian, dense; the
axisymmetric metric, iron, circuits and compression of the research code follow (docs/dev/MIGRATION_MAP.md)."""

from .model import MU0, Model2D, Sheet

__all__ = ["MU0", "Model2D", "Sheet"]
